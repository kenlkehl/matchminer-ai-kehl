"""PDF and CSV downloads of the matching results (user, 2026-12-11): Clinical trial management's Find patients (one
row per patient) and Patient-centric search's Trials (one row per trial).

A file holds the rows the page shows (after the match requirements, the filters and "hide failing"), in the page's
order. The routes (``routes.patients``) gather everything else from the app's own state: the browser posts only the
IDs with their similarity, the scorer, the requirements, filter labels and counts, so a summary never round-trips
through it. The builders here take those plain dicts and touch no state:

- every context: ``real``, ``banner`` (real mode's confidentiality text), ``generated_at``, ``scorer`` ("model" or
  "llm") and ``scorer_label``, ``requirements`` (the six booleans), ``filters`` (labels), ``counts`` (``retrieved``,
  ``searched``, ``hidden``, ``unscored``), ``noun`` (what was searched);
- each row: ``similarity`` and the scorer's answers, ``scores`` (the decision model's cached ``PairScores``) or
  ``llm`` (the session's LLM answers, ``LLMDecisions.lookup``);
- Find patients: ``cohort`` (``cohort_detail``), ``records`` (the records screen's engine and store, or None) and rows
  with the patient's header fields, ``key``, ``boilerplate``, ``new_treatment`` and ``records`` (None: not screened;
  ``{"held": False}``: no records; else ``checked``, ``lines`` and the ``failed`` lines);
- Trials: ``patient`` (header fields, ``key``, ``boilerplate``, ``new_treatment``), ``pi_label`` and rows with
  ``cohort`` (``cohort_row``) and ``open_slots``.

The labels mirror the page's (``score-view.tsx``, ``llm-score-view.tsx``, ``match-requirements.tsx``). In real mode
the files hold patient information: every PDF page carries the banner and the file names begin with ``phi-``. Nothing
here is logged or kept.
"""
from __future__ import annotations

import csv
from io import BytesIO, StringIO
import re
import time

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import CondPageBreak, HRFlowable, Paragraph, SimpleDocTemplate, Spacer

from .pdf_style import (BODY, CELL, CELL_RIGHT, GRID, H2, H3, MARGIN, MUTED, SMALL, banner_height, headers, num, p,
                        page_decorator, pdf_text, stamp, table)

PAGE = letter
WIDTH = PAGE[0] - 2 * MARGIN

#: The match requirements as the sidebar labels them (match-requirements.tsx), in its order.
REQUIREMENT_LABELS = {"reasonableness": "Reasonable consideration", "boilerplate": "No likely common exclusion",
                      "cancer_type": "Cancer type", "burden": "Disease extent", "treatment_history": "Treatment history",
                      "biomarker": "Biomarker"}
#: The four specificity questions ("Matches based on"), with the CSV's column names.
SPECIFIC = (("cancer_type", "Cancer type", "cancer_type"), ("burden", "Disease extent", "disease_extent"),
            ("treatment_history", "Treatment history", "treatment_history"), ("biomarker", "Biomarker", "biomarker"))
#: The LLM's five match questions as its answer dialog labels them.
LLM_QUESTIONS = (("reasonableness", "Reasonable candidate (no clear failure of the key criteria)", "reasonableness"),
                 ("cancer_type", "Cancer type: required by the cohort and met", "cancer_type"),
                 ("burden", "Disease extent: required by the cohort and met", "disease_extent"),
                 ("treatment_history", "Treatment history: required by the cohort and met", "treatment_history"),
                 ("biomarker", "Biomarker: required by the cohort and met (2 points)", "biomarker"))
FOOTER = "For research use; matches are screening signals for review, not eligibility determinations."
RESEARCH_USE = ("For research use. MatchMiner-AI ranks candidates for human review: its scores are screening signals, "
                "not eligibility determinations or treatment recommendations. Check every result against the complete, "
                "current protocol.")
#: Real mode's banner when the site config gives no confidentiality text.
DEFAULT_BANNER = "Confidential: contains protected health information. Do not share it outside your institution."
MODEL_RANKING = ("Ranked by the decision model's composite match score (0-1), then TrialSpace similarity; results not "
                 "scored yet follow by similarity.")
LLM_RANKING = ("Ranked by the LLM's 0-6 match score (its five yes/no answers, not a probability), then TrialSpace "
               "similarity; results the LLM has not scored follow by similarity.")

#: A table cell cannot break across pages, so an LLM reason longer than this is cut there (the CSV has it whole).
REASON_CHARS = 2000
TONES = {"good": "#166534", "fair": "#92400e", "poor": "#4b5563", "none": "#92400e", "unscored": "#6b7280"}
DOC_TITLE = ParagraphStyle("doc_title", parent=BODY, fontName="Helvetica-Bold", fontSize=16, leading=20, spaceAfter=2)
DOC_SUBTITLE = ParagraphStyle("doc_subtitle", parent=BODY, fontSize=10.5, leading=14, textColor=MUTED, spaceAfter=8)
TEXT = ParagraphStyle("text", parent=BODY, fontSize=8, leading=10.5)
LABEL = ParagraphStyle("label", parent=TEXT, fontName="Helvetica-Bold", textColor=colors.HexColor("#374151"),
                       spaceBefore=4, spaceAfter=1)
LINE = ParagraphStyle("line", parent=TEXT, leftIndent=14, firstLineIndent=-14, spaceAfter=1)
META_LABEL = ParagraphStyle("meta_label", parent=CELL, fontName="Helvetica-Bold", textColor=MUTED)
ROW_TITLE = ParagraphStyle("row_title", parent=H3, spaceBefore=10, keepWithNext=1)


# --------------------------------------------------------------------------- the page's labels


def safe_cell(value):
    """A spreadsheet cell that cannot run as a formula: text starting with = + - @ or a tab/CR gets a leading '."""
    return ("'" + value if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r"))
            else value)


def model_view(scores: dict | None) -> dict:
    """A pair's decision-model answers as the page shows them (MatchBadge, Requirements, ExclusionLine)."""
    match = (scores or {}).get("match")
    boilerplate = (scores or {}).get("boilerplate")
    if match:
        r = match.get("reasonableness") or 0.0
        verdict, tone = (("Possible match", "good") if r >= 0.5 else ("Equivocal match", "fair") if r >= 0.2
                         else ("Unlikely match", "poor"))
    else:
        verdict, tone = "Not scored", "unscored"
    if boilerplate is None:
        exclusion, short = "Common exclusions not checked.", "Not checked"
    elif "skipped" in boilerplate:
        exclusion, short = "The cohort has no common exclusion criteria.", "None in cohort"
    elif boilerplate.get("pass"):
        exclusion, short = "No evidence that the patient meets common exclusion criteria.", "No evidence"
    else:
        exclusion, short = "The patient may meet one or more common exclusion criteria.", "May meet one"
    return {"verdict": verdict, "tone": tone, "score": match.get("score") if match else None,
            "score_text": num(match.get("score"), 2) if match else "–",
            "p": {key: match.get(key) for key in ("reasonableness", *(k for k, _, _ in SPECIFIC))} if match else {},
            "based_on": [label for key, label, _ in SPECIFIC if match and (match.get(key) or 0) >= 0.5],
            "exclusion": exclusion, "exclusion_short": short,
            "p_no_exclusion": boilerplate.get("p") if boilerplate and "skipped" not in boilerplate else None,
            "answers": None, "excluded_answer": None}


def llm_view(result: dict | None) -> dict:
    """A pair's LLM answers as the page shows them (LLMMatchBadge, LLMRequirements, LLMExclusionLine)."""
    match = (result or {}).get("match")
    boilerplate = (result or {}).get("boilerplate")
    answers = (match or {}).get("answers") or {}
    if not match:
        verdict, tone = "Not scored by the LLM", "unscored"
    elif match.get("score") is None:
        verdict, tone = "LLM: no valid answer", "none"
    else:
        verdict, tone = ("Possible match (LLM)", "good") if match.get("reasonable") else ("Unlikely match (LLM)", "poor")
    score = match.get("score") if match else None
    if boilerplate is None:
        exclusion, short = "Common exclusions not checked by the LLM.", "Not checked"
    elif "skipped" in boilerplate:
        exclusion, short = "The cohort has no common exclusion criteria.", "None in cohort"
    elif boilerplate.get("excluded") is None:
        exclusion, short = "LLM: no valid answer on common exclusions.", "No valid answer"
    elif boilerplate["excluded"]:
        exclusion, short = "LLM: the patient may be clearly excluded by a common exclusion criterion.", "May be excluded"
    else:
        exclusion, short = "LLM: not clearly excluded by the common exclusion criteria.", "Not excluded"
    return {"verdict": verdict, "tone": tone, "score": score,
            "score_text": f"{score}/{match.get('max', 6)}" if score is not None else "–", "p": {},
            "based_on": [label for key, label, _ in SPECIFIC
                         if match and match.get("reasonable") and (answers.get(key) or {}).get("answer") == "yes"],
            "exclusion": exclusion, "exclusion_short": short, "p_no_exclusion": None, "answers": answers,
            "excluded_answer": (boilerplate or {}).get("answer") if boilerplate and "skipped" not in boilerplate
            else None}


def view(context: dict, row: dict) -> dict:
    return llm_view(row.get("llm")) if context["scorer"] == "llm" else model_view(row.get("scores"))


def patient_line(patient: dict) -> str:
    """'62 M · Lung cancer · Adenocarcinoma', as the page's card titles."""
    age = re.sub(r"\s*years?( old)?", "", str(patient.get("age") or ""), flags=re.I).strip()
    sex = str(patient.get("sex") or "")[:1].upper()
    who = " ".join(v for v in (age, sex) if v)
    what = " · ".join(str(v) for v in (patient.get("cancer_type"), patient.get("histology")) if v)
    return " · ".join(v for v in (who, what) if v)


def new_treatment_text(value: dict | None) -> str:
    """The New treatment reasonable section as the page shows it: 'Yes as of 2026-01-02: reason'."""
    if not value or not str(value.get("text") or "").strip():
        return ""
    text = str(value["text"]).strip()
    answer = None if value.get("answer") is None else ("Yes" if value["answer"] else "No")
    reason = re.sub(r"^\W*(yes|no)\b\s*[:.,;-]?\s*", "", text, flags=re.I) if answer else text
    lead = " ".join(v for v in (answer, f"as of {value['as_of']}" if value.get("as_of") else None) if v)
    return f"{lead}: {reason}" if lead else reason


def unit_label(cohort: dict) -> str:
    """What the matched cohort is, as the trial card says."""
    unit = cohort.get("unit") or {}
    parent = unit.get("parent_name")
    if unit.get("kind") == "subcohort":
        return f"Subcohort of {parent}" if parent else "Subcohort"
    if unit.get("kind") == "original":
        return f"Original cohort of {parent}" if parent else "Original cohort"
    return "Most relevant trial cohort"


def slots_text(row: dict) -> str:
    cohort_id = row["cohort"]["cohort_id"]
    return "; ".join(str(s.get("available")) if s.get("id") == cohort_id else
                     f"{s.get('available')} ({'subcohort' if s.get('kind') == 'subcohort' else 'original cohort'} "
                     f"{s.get('name') or s.get('id')})" for s in row.get("open_slots") or [])


def records_text(records: dict | None) -> str:
    """The records screen in a table cell: 'No records', or '1 of 5 fail' (criteria failed of those checkable)."""
    if records is None:
        return ""
    if not records.get("held"):
        return "No records"
    return f"{len(records.get('failed') or [])} of {records.get('checked', 0)} fail"


def requirements_text(requirements: dict) -> str:
    chosen = [label for key, label in REQUIREMENT_LABELS.items() if requirements.get(key)]
    return "; ".join(chosen) if chosen else "None (every retrieved result shows)"


def results_text(context: dict, shown: int) -> str:
    """How many rows show and what was left out."""
    counts, noun = context["counts"], context["noun"]
    retrieved, searched = int(counts.get("retrieved") or 0), int(counts.get("searched") or 0)
    hidden, unscored = int(counts.get("hidden") or 0), int(counts.get("unscored") or 0)
    parts = [f"{shown:,} shown of {retrieved:,} retrieved ({searched:,} {noun} searched)"]
    if any(context["requirements"].values()):
        parts.append(f"{hidden:,} hidden for not meeting the match requirements")
        parts.append(f"{unscored:,} hidden while not scored yet")
        filtered = max(0, retrieved - shown - hidden - unscored)
    else:
        parts.append(f"{unscored:,} of those shown not scored yet")
        filtered = max(0, retrieved - shown)
    if filtered:
        parts.append(f"{filtered:,} hidden by the filters")
    return "; ".join(parts)


def clip(value, limit: int = REASON_CHARS) -> str:
    text = str(value or "")
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def phase_text(value) -> str | None:
    """'Phase II' from OnCore's 'II'; ClinicalTrials.gov's 'Phase 3' as it is."""
    text = str(value or "").strip()
    return None if not text else text if text.lower().startswith(("phase", "early")) else f"Phase {text}"


def stamp_of(context: dict) -> str:
    return time.strftime("%Y%m%d-%H%M", time.localtime(context["generated_at"]))


def slug(value, limit: int = 60) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(value or "")).strip("-.")[:limit] or "unnamed"


def file_name(kind: str, context: dict, extension: str) -> str:
    """``[phi-]patients-<protocol>-cohort<n>-<stamp>`` or ``[phi-]trials-<patient or entered>-<stamp>``; a real
    patient's ID (an MRN) is never in a name (``phi-trials-<stamp>``)."""
    prefix = "phi-" if context["real"] else ""
    if kind == "patients":
        cohort = context["cohort"]
        trial = cohort.get("trial") or {}
        protocol = slug(trial.get("protocol_no") or trial.get("nct_id") or trial.get("id"))
        return f"{prefix}patients-{protocol}-cohort{cohort.get('number')}-{stamp_of(context)}.{extension}"
    if context["real"]:
        return f"phi-trials-{stamp_of(context)}.{extension}"
    patient = context["patient"]
    return f"trials-{'entered' if patient.get('custom') else slug(patient.get('id'))}-{stamp_of(context)}.{extension}"


# --------------------------------------------------------------------------- PDF parts


def text_lines(text: str, style=TEXT) -> list:
    """A summary's text, one paragraph per line (so a long summary breaks across pages between lines)."""
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    return [Paragraph(pdf_text(line), style) for line in lines] or [Paragraph("<i>(none)</i>", style)]


def meta_block(rows: list[tuple[str, str]]) -> list:
    data = [[p(pdf_text(label), META_LABEL), p(pdf_text(clip(value, 3000)))] for label, value in rows if value]
    return [table(data, [96, WIDTH - 96], header=0)]


def title_block(context: dict, title: str, subtitle: str, extra: list[tuple[str, str]], shown: int) -> list:
    llm = context["scorer"] == "llm"
    rows = [("Generated", stamp(context["generated_at"])),
            ("Data", "Real patients (protected health information)" if context["real"]
             else "Synthetic patients (no protected health information)"),
            ("Scored by", context["scorer_label"]), ("Ranking", LLM_RANKING if llm else MODEL_RANKING),
            ("Match requirements", requirements_text(context["requirements"])),
            ("Filters", "; ".join(context["filters"]) or "None"), ("Results", results_text(context, shown)), *extra]
    return [Paragraph(pdf_text(title), DOC_TITLE), Paragraph(pdf_text(subtitle), DOC_SUBTITLE), *meta_block(rows),
            Spacer(1, 4), Paragraph(pdf_text(RESEARCH_USE), SMALL)]


def verdict_cell(v: dict) -> Paragraph:
    """The badge: the verdict and, under it, the score (composite 0-1, or the LLM's n/6)."""
    score = f"<br/><b>{pdf_text(v['score_text'])}</b>" if v["score"] is not None else ""
    return p(f"<font color='{TONES[v['tone']]}'><b>{pdf_text(v['verdict'])}</b></font>{score}")


def based_on_cell(v: dict) -> Paragraph:
    return p("<br/>".join(pdf_text(label) for label in v["based_on"]) or "–")


def separator() -> HRFlowable:
    return HRFlowable(width="100%", thickness=0.4, color=GRID, spaceBefore=8, spaceAfter=0)


def scores_line(context: dict, row: dict, v: dict) -> list:
    """A row's answers in its section: verdict, scores, similarity, "Matches based on", the exclusion sentence."""
    facts = [f"<font color='{TONES[v['tone']]}'><b>{pdf_text(v['verdict'])}</b></font>"]
    if v["score"] is not None:
        facts.append(f"{'LLM match score' if context['scorer'] == 'llm' else 'match score'} {pdf_text(v['score_text'])}")
    if v["p"].get("reasonableness") is not None:
        facts.append(f"P(reasonable) {num(v['p']['reasonableness'], 2)}")
    if row.get("similarity") is not None:
        facts.append(f"similarity {num(row['similarity'], 3)}")
    out = [Paragraph(" · ".join(facts), TEXT)]
    if v["based_on"]:
        out.append(Paragraph(f"Matches based on{' (LLM)' if context['scorer'] == 'llm' else ''}: "
                             f"{pdf_text(', '.join(v['based_on']))}", TEXT))
    out.append(Paragraph(pdf_text(v["exclusion"]), TEXT))
    if v["answers"]:
        data = [headers(["Question", "Answer", "Reason"])]
        for key, label, _ in LLM_QUESTIONS:
            answer = v["answers"].get(key)
            if answer:
                status = str(answer.get("evidence_status") or "").replace("_", " ")
                data.append([p(pdf_text(label)), p(f"{pdf_text(answer.get('answer'))}<br/><font color='#6b7280'>"
                                                   f"{pdf_text(status)}</font>"), p(pdf_text(clip(answer.get("reason"))))])
        out += [Spacer(1, 3), table(data, [150, 62, WIDTH - 212])]
    if v["excluded_answer"]:
        out.append(Paragraph('"Is this patient clearly excluded from this cohort?" (common criteria): '
                             f"<b>{pdf_text(v['excluded_answer'])}</b>", TEXT))
    return out


def criteria_block(items: list[dict]) -> list:
    """The cohort's criteria under Inclusion and Exclusion (as the page's list), common lines marked."""
    out = []
    for kind in ("inclusion", "exclusion"):
        found = [i for i in items if (i.get("criterion_type") or ("exclusion" if str(i.get("heading") or "").lower()
                                                                  .startswith("excl") else "inclusion")) == kind]
        if not found:
            continue
        out.append(Paragraph(f"{kind.capitalize()} criteria", LABEL))
        for item in found:
            common = " <font color='#6b7280'>(common)</font>" if item.get("boilerplate") else ""
            out.append(Paragraph(f"{item.get('number')}.&nbsp;{pdf_text(item.get('text'))}{common}", LINE))
    return out


def summary_block(patient: dict) -> list:
    out = [Paragraph("Cancer summary", LABEL), *text_lines(patient.get("key")),
           Paragraph("Other relevant history", LABEL), *text_lines(patient.get("boilerplate"))]
    treatment = new_treatment_text(patient.get("new_treatment"))
    if treatment:
        out += [Paragraph("New treatment reasonable", LABEL), Paragraph(pdf_text(treatment), TEXT)]
    return out


def results_table(columns: list[tuple[str, float, bool]], data: list[list]) -> list:
    """``columns``: (header, width or 0 for the rest, right-aligned)."""
    rest = WIDTH - sum(w for _, w, _ in columns)
    widths = [w or rest for _, w, _ in columns]
    right = [i for i, (_, _, r) in enumerate(columns) if r]
    return [table([headers([c for c, _, _ in columns], right), *data], widths, right=right, zebra=True)]


def build_pdf(context: dict, story: list, *, title: str, header_left: str) -> bytes:
    buffer = BytesIO()
    drop = banner_height(context["banner"], PAGE)
    doc = SimpleDocTemplate(buffer, pagesize=PAGE, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=36 + drop,
                            bottomMargin=34, title=title, author="MatchMiner-AI", subject=title,
                            creator="MatchMiner-AI dashboard")
    decorate = page_decorator(PAGE, header_left=clip(header_left, 95),
                              header_right=f"Generated {stamp(context['generated_at'])}",
                              footer=FOOTER, banner=context["banner"])
    doc.build(story, onFirstPage=decorate, onLaterPages=decorate)
    return buffer.getvalue()


# --------------------------------------------------------------------------- Find patients


def cohort_heading(cohort: dict) -> str:
    trial = cohort.get("trial") or {}
    return f"{trial.get('protocol_no') or trial.get('nct_id') or trial.get('id')} cohort {cohort.get('number')}"


def patients_pdf(context: dict) -> bytes:
    cohort, rows, llm = context["cohort"], context["rows"], context["scorer"] == "llm"
    trial = cohort.get("trial") or {}
    records = context.get("records")
    extra = [("Records screen", " · ".join(v for v in (records.get("engine"), records.get("store")) if v)
              or "Structured records")] if records else []
    story = title_block(context, "Matched patients", f"{cohort.get('name')} · {trial.get('short_title') or ''}",
                        extra, len(rows))
    # The cohort searched for.
    unit = cohort.get("unit") or {}
    story += [Paragraph("Cohort searched for", H2), Paragraph(f"<b>{pdf_text(cohort.get('name'))}</b>", TEXT)]
    if unit.get("kind") in ("subcohort", "original"):
        story.append(Paragraph(pdf_text(unit_label(cohort)), TEXT))
    if unit.get("edited"):
        story.append(Paragraph("Criteria edited on Trial management", TEXT))
    story.append(Paragraph(pdf_text(trial.get("short_title")), TEXT))
    facts = [trial.get("protocol_no"), trial.get("nct_id"), phase_text(trial.get("phase")),
             f"{context.get('pi_label') or 'Site PI'}: {trial['site_pi']}" if trial.get("site_pi") else None,
             trial.get("center"),
             "Protocol cohort" if cohort.get("version") == "protocol" else "CT.gov cohort"]
    story.append(Paragraph(pdf_text(" · ".join(str(f) for f in facts if f)), SMALL))
    # The results table (before the criteria, which can run to pages).
    screened = records is not None
    columns = [("#", 18, True), ("Patient", 0, False), ("Match", 72, False),
               *([] if llm else [("P(reasonable)", 56, True)]), ("Matches based on", 76, False),
               ("Common exclusions", 64, False), ("Similarity", 40, True), *([("Records", 50, False)] if screened else [])]
    data = []
    for i, row in enumerate(rows, 1):
        v = view(context, row)
        line = patient_line(row)
        data.append([p(str(i), CELL_RIGHT), p(f"<b>{pdf_text(row['id'])}</b>" + (f"<br/>{pdf_text(line)}" if line else "")),
                     verdict_cell(v), *([] if llm else [p(num(v["p"].get("reasonableness"), 2), CELL_RIGHT)]),
                     based_on_cell(v), p(pdf_text(v["exclusion_short"])), p(num(row.get("similarity"), 3), CELL_RIGHT),
                     *([p(pdf_text(records_text(row.get("records"))))] if screened else [])])
    story += [CondPageBreak(120), Paragraph("Results", H2)]
    story += results_table(columns, data) if data else [Paragraph("No results are shown.", TEXT)]
    # The cohort's criteria.
    if cohort.get("items"):
        story += [CondPageBreak(120), Paragraph("Cohort criteria", H2), *criteria_block(cohort["items"])]
    # A section per patient.
    if rows:
        story.append(Paragraph("Patients in detail", H2))
    for i, row in enumerate(rows, 1):
        v = view(context, row)
        line = patient_line(row)
        story += [CondPageBreak(110), separator(),
                  Paragraph(f"{i}. {pdf_text(row['id'])}" + (f" · {pdf_text(line)}" if line else ""), ROW_TITLE),
                  *scores_line(context, row, v)]
        found = row.get("records") if screened else None
        if found is not None:
            failed = found.get("failed") or []
            if not found.get("held"):
                story.append(Paragraph("Records: no structured records for this patient.", TEXT))
            elif failed:
                story.append(Paragraph(f"Records: {len(failed)} of {found.get('checked', 0)} checkable criteria fail "
                                       "by the structured records:", TEXT))
                story += [Paragraph(f"{f.get('number')}.&nbsp;{pdf_text(f.get('text'))}", LINE) for f in failed]
            else:
                story.append(Paragraph(f"Records: no criterion fails ({found.get('checked', 0)} checkable).", TEXT))
        story += summary_block(row)
    return build_pdf(context, story, title=f"Matched patients: {cohort_heading(cohort)}",
                     header_left=f"Find patients · {cohort_heading(cohort)} · {cohort.get('name')}")


def llm_columns(context: dict) -> list[str]:
    if context["scorer"] != "llm":
        return []
    return [*(name for _, _, column in LLM_QUESTIONS for name in (f"llm_{column}", f"llm_{column}_reason")),
            "llm_common_exclusion"]


def llm_values(context: dict, v: dict) -> list:
    if context["scorer"] != "llm":
        return []
    answers = v["answers"] or {}
    return [*(value for key, _, _ in LLM_QUESTIONS
              for value in ((answers.get(key) or {}).get("answer"), (answers.get(key) or {}).get("reason"))),
            v["excluded_answer"]]


def score_values(context: dict, row: dict, v: dict) -> list:
    """scorer, verdict, match_score, the five probabilities, matches_based_on, common_exclusion,
    p_no_common_exclusion, similarity."""
    def rounded(value, digits=4):
        return value if value is None or isinstance(value, int) else round(float(value), digits)  # the LLM's 0-6: int

    return [context["scorer_label"], v["verdict"], rounded(v["score"]), rounded(v["p"].get("reasonableness")),
            *(rounded(v["p"].get(key)) for key, _, _ in SPECIFIC), "; ".join(v["based_on"]), v["exclusion"],
            rounded(v["p_no_exclusion"]), rounded(row.get("similarity"), 5)]


SCORE_COLUMNS = ["scorer", "verdict", "match_score", "p_reasonable", *(f"p_{c}" for _, _, c in SPECIFIC),
                 "matches_based_on", "common_exclusion", "p_no_common_exclusion", "similarity"]


def write_csv(header: list[str], rows: list[list]) -> bytes:
    """UTF-8 with a byte-order mark (so Excel reads it as UTF-8), every cell formula-safe."""
    buffer = StringIO()
    writer = csv.writer(buffer)
    writer.writerow(header)
    for row in rows:
        writer.writerow([safe_cell(value) for value in row])
    return ("\ufeff" + buffer.getvalue()).encode("utf-8")


def patients_csv(context: dict) -> bytes:
    header = ["rank", "patient_id", "age", "sex", "cancer_type", "histology", *SCORE_COLUMNS, "records_failed_count",
              "records_failed_lines", "cancer_history_summary", "other_relevant_history", "new_treatment_reasonable",
              *llm_columns(context)]
    out = []
    for i, row in enumerate(context["rows"], 1):
        v = view(context, row)
        found = row.get("records") if context.get("records") is not None else None
        failed = (found or {}).get("failed") or []
        out.append([i, row["id"], row.get("age"), row.get("sex"), row.get("cancer_type"), row.get("histology"),
                    *score_values(context, row, v),
                    len(failed) if found and found.get("held") else None,
                    ("no records" if found is not None and not found.get("held")
                     else " | ".join(f"{f.get('number')}. {f.get('text')}" for f in failed)),
                    row.get("key"), row.get("boilerplate"), new_treatment_text(row.get("new_treatment")),
                    *llm_values(context, v)])
    return write_csv(header, out)


# --------------------------------------------------------------------------- Patient-centric Trials


def patient_heading(patient: dict) -> str:
    return "Entered summary" if patient.get("custom") else str(patient.get("id"))


def trials_pdf(context: dict) -> bytes:
    patient, rows, llm = context["patient"], context["rows"], context["scorer"] == "llm"
    pi_label = context.get("pi_label") or "Site PI"
    line = patient_line(patient)
    story = title_block(context, "Matched clinical trials",
                        " · ".join(v for v in (patient_heading(patient), line) if v), [], len(rows))
    story += [Paragraph("Patient searched for", H2),
              Paragraph(f"<b>{pdf_text(patient_heading(patient))}</b>" + (f" · {pdf_text(line)}" if line else ""), TEXT),
              *summary_block(patient)]
    columns = [("#", 16, True), ("Trial", 0, False), ("Cohort", 84, False), ("Match", 66, False),
               *([] if llm else [("P(reason-<br/>able)", 46, True)]), ("Matches based on", 66, False),
               ("Common exclusions", 58, False), ("Open slots", 30, True), ("Similarity", 40, True)]
    data = []
    for i, row in enumerate(rows, 1):
        v, cohort = view(context, row), row["cohort"]
        trial = cohort.get("trial") or {}
        ids = " · ".join(str(x) for x in (trial.get("protocol_no"), trial.get("nct_id"),
                                          phase_text(trial.get("phase"))) if x)
        pi = trial.get("site_pi") or trial.get("overall_pi")
        data.append([p(str(i), CELL_RIGHT),
                     p(f"<b>{pdf_text(trial.get('short_title'))}</b><br/>{pdf_text(ids)}"
                       + (f"<br/>{pdf_text(pi_label if trial.get('site_pi') else 'Overall PI')}: {pdf_text(pi)}"
                          if pi else "")),
                     p(pdf_text(cohort.get("name"))), verdict_cell(v),
                     *([] if llm else [p(num(v["p"].get("reasonableness"), 2), CELL_RIGHT)]),
                     based_on_cell(v), p(pdf_text(v["exclusion_short"])),
                     p(pdf_text(slots_text(row) or "–"), CELL_RIGHT), p(num(row.get("similarity"), 3), CELL_RIGHT)])
    story += [CondPageBreak(120), Paragraph("Results", H2)]
    story += results_table(columns, data) if data else [Paragraph("No results are shown.", TEXT)]
    if rows:
        story.append(Paragraph("Trials in detail", H2))
    for i, row in enumerate(rows, 1):
        v, cohort = view(context, row), row["cohort"]
        trial = cohort.get("trial") or {}
        facts = [f"Protocol {trial['protocol_no']}" if trial.get("protocol_no") else None, trial.get("nct_id"),
                 phase_text(trial.get("phase")), trial.get("status"),
                 f"Managed by {trial['center']}" if trial.get("center") else None,
                 f"{pi_label}: {trial['site_pi']}" if trial.get("site_pi") else
                 f"Overall PI: {trial['overall_pi']}" if trial.get("overall_pi") else None]
        story += [CondPageBreak(110), separator(), Paragraph(f"{i}. {pdf_text(trial.get('short_title'))}", ROW_TITLE),
                  Paragraph(pdf_text(" · ".join(str(f) for f in facts if f)), SMALL)]
        if trial.get("sites"):
            story.append(Paragraph(f"Locations: {pdf_text(', '.join(trial['sites']))}", SMALL))
        story.append(Paragraph(f"{pdf_text(unit_label(cohort))}: <b>{pdf_text(cohort.get('name'))}</b>", TEXT))
        if slots_text(row):
            story.append(Paragraph(f"Open slots: {pdf_text(slots_text(row))}", TEXT))
        story += scores_line(context, row, v)
        for label, key in (("Key inclusion criteria", "key_inclusion"), ("Key exclusion criteria", "key_exclusion")):
            if cohort.get(key):
                story += [Paragraph(label, LABEL),
                          *(Paragraph(f"•&nbsp;{pdf_text(text)}", LINE) for text in cohort[key])]
    title = "Matched clinical trials" + ("" if context["real"] else f": {patient_heading(patient)}")
    return build_pdf(context, story, title=title, header_left=f"Patient-centric trials · {patient_heading(patient)}")


def trials_csv(context: dict) -> bytes:
    header = ["rank", "trial_id", "nct_id", "protocol_no", "short_title", "phase", "status", "center", "site_pi",
              "cohort_id", "cohort_name", "cohort_kind", "open_slots", *SCORE_COLUMNS, "key_inclusion",
              "key_exclusion", *llm_columns(context)]
    out = []
    for i, row in enumerate(context["rows"], 1):
        v, cohort = view(context, row), row["cohort"]
        trial = cohort.get("trial") or {}
        out.append([i, trial.get("id"), trial.get("nct_id"), trial.get("protocol_no"), trial.get("short_title"),
                    trial.get("phase"), trial.get("status"), trial.get("center"), trial.get("site_pi"),
                    cohort.get("cohort_id"), cohort.get("name"), (cohort.get("unit") or {}).get("kind") or "merged",
                    slots_text(row), *score_values(context, row, v), "\n".join(cohort.get("key_inclusion") or []),
                    "\n".join(cohort.get("key_exclusion") or []), *llm_values(context, v)])
    return write_csv(header, out)


__all__ = ["file_name", "patients_csv", "patients_pdf", "safe_cell", "trials_csv", "trials_pdf"]
