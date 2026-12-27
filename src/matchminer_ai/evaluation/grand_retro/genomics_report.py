"""The analysis report's companion study: MatchMiner-AI and MatchMiner-Genomics on the same patients (v16: one
section, its methods followed by its results).

A separate, smaller comparison from its own folder, named in the run folder's ``run_notes.json`` under
``companions.matchminer_genomics``. That folder's ``results/summary.json`` (its metrics) and ``results/design.json``
(its design facts and counts) are all this module reads; every number it prints comes from them. Without the pointer
or the files, the sections are left out.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

KEY = "matchminer_genomics"
LISTS = {"mmai": "MatchMiner-AI", "mmai_no_ccti_phase1": "MatchMiner-AI, filtered (sensitivity)",
         "mmg": "MatchMiner-Genomics"}
ENDPOINTS = {"reasonableness": "Reasonable consideration", "cancer_type_specificity": "Cancer type specified",
             "burden_specificity": "Stage or burden specified and met",
             "prior_treatment_specificity": "Prior treatment specified and met",
             "biomarker_specificity": "Biomarker required and present"}


def folder(root) -> Path | None:
    """The companion study's folder from the run notes, or None."""
    path = Path(root) / "run_notes.json"
    if not path.exists():
        return None
    value = (json.loads(path.read_text()).get("companions") or {}).get(KEY)
    return Path(value) if value else None


def _files(root):
    base = folder(root)
    if base is None:
        return None
    files = {"summary": base / "results" / "summary.json", "design": base / "results" / "design.json"}
    return files if all(p.exists() for p in files.values()) else None


def fingerprint(root) -> dict:
    """SHA-256 of the files the report reads, for the analysis identity (empty without the study)."""
    files = _files(root)
    return {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()} if files else {}


def load(root) -> dict:
    """``ctx["genomics"]``: the study's metrics, design and folder, or {}."""
    files = _files(root)
    if not files:
        return {}
    return {"summary": json.loads(files["summary"].read_text()), "design": json.loads(files["design"].read_text()),
            "folder": str(folder(root))}


def _rate(cell) -> str:
    if not cell or cell.get("of") in (None, 0):
        return "-"
    return f"{cell['count']:,}/{cell['of']:,} ({cell['count'] / cell['of']:.1%})"


def _judges(ds) -> list[tuple[str, str]]:
    return [(j["key"], j["name"]) for j in ds.get("judges") or []] + [("both", "Both judges")]


# ------------------------------------------------------------------------------------------------- methods


def _methods(gx) -> list[str]:
    from .report import sec

    ds, s = gx["design"], gx["summary"]
    p, t, mg, ma = ds.get("patients", {}), ds.get("trials", {}), ds.get("mmg", {}), ds.get("mmai", {})
    judges = " and ".join(f"{j['name']} ({j['service']})" for j in ds.get("judges") or [])
    june = ds.get("june") or {}
    return [
        f"A separate, smaller comparison (run {ds.get('run_date', '-')}) of MatchMiner-AI with MatchMiner-Genomics, "
        "the cancer center's existing trial-matching system, which matches a patient's tumor sequencing (NGS) results "
        "to hand-curated trial eligibility rules, on the same patients and trials. It is a rerun with the current "
        f"pipeline of a June 2026 comparison, and it is not part of the study cohort ({sec('cohort')}).", "",
        f"- **Patients:** {p.get('set', '-')} ({p.get('summarized', '-')} summarized), with their notes through "
        f"{p.get('notes_through', '-')} and their NGS reports added as notes. Each was summarized once by "
        f"{ds.get('summary_model', '-')}, and both lists were judged against that one summary. The denominator is "
        f"{p.get('denominator_rule', '-')}: {s.get('patients', '-')} patients.",
        f"- **Trials:** the {t.get('denominator_trials', '-')} trials open at the cancer center on "
        f"{t.get('pull_date', '-')} that the June comparison searched, plus the {t.get('mmg_extra_trials', '-')} "
        "trials MatchMiner-Genomics matched outside them. Their cohorts were extracted again with the current trial "
        f"pipeline ({sec('trials')}) from the ClinicalTrials.gov listing of that day (the extra trials from their "
        f"current listing): {t.get('trials_with_cohorts', '-')} of {t.get('trials', '-')} trials had cohorts "
        f"({t.get('not_cancer_treatment', '-')} were judged not cancer treatment trials), {t.get('cohorts', '-')} "
        "cohorts in all.",
        f"- **MatchMiner-Genomics list:** its pull of {mg.get('pull_date', '-')}, unchanged: "
        f"{mg.get('suggestions', '-')} patient-trial suggestions on {mg.get('trials', '-')} trials for "
        f"{mg.get('patients', '-')} of the {s.get('patients', '-')} patients. Each suggestion was judged on every "
        f"cohort of its trial ({mg.get('cohort_pairs', '-')} patient-cohort pairs), and its best cohort counts.",
        f"- **MatchMiner-AI list:** what the dashboard's patient-centric view shows by default. TrialSpace's "
        f"{ma.get('candidates_k', '-')} most similar cohorts among the {t.get('denominator_trials', '-')} trials "
        "(one cohort per trial); those MatchEval calls a reasonable consideration (P >= 0.5) with no likely common "
        f"exclusion; ordered by the composite match score ({sec('matching')}); the first "
        f"{ma.get('shown', '-')}: suggestions on {ma.get('trials', '-')} trials. Models: "
        f"{(ds.get('models') or {}).get('trialspace', '-')} and {(ds.get('models') or {}).get('matcheval', '-')}. "
        f"Sensitivity analysis: the same after the dashboard's default filter \"{ma.get('sensitivity_filter', '-')}\" "
        f"({ma.get('trials_sensitivity', '-')} trials); MatchMiner-Genomics has no such filter.",
        f"- **Judges:** {judges}, each blind to the list, scored every distinct patient-cohort pair in any list "
        f"({ds.get('judged_pairs', '-')}) with the June comparison's 0-5 rubric: 1 point when the trial is a "
        "reasonable consideration for the patient (otherwise the score is 0), plus 1 point each when the trial "
        "specifies the patient's cancer type (not any solid tumor), specifies a stage or burden the patient's "
        "disease matches, has prior-treatment requirements the patient's history meets, and requires a biomarker "
        "the patient is known to have. Each judge answered all five components, components 2 to 5 even when the "
        "trial is not a reasonable consideration. The judges read the trial's title, the cohort's name and key "
        "criteria, and the summary's Cancer history section (what MatchEval reads). *Both judges*: a point, or "
        "yes, only when both give it.",
        "- **Metrics:** (A) patients with at least one suggestion scored above 0, of the denominator; (B) "
        "suggestions scored above 0 (a suggestion is a patient-trial pair, scored on its best cohort); the share "
        "of suggestions with each component yes; MatchEval's five match answers on the same suggestions; and judge "
        "agreement (percent agreement and Cohen's kappa) over all judged pairs. The June comparison's (A) and (B) "
        f"({june.get('judge', '-')} as judge, {june.get('pipeline', '-')}) are shown for reference.", ""]


# ------------------------------------------------------------------------------------------------- results


def _results(gx) -> list[str]:
    from .report import _table

    ds, s = gx["design"], gx["summary"]
    lists = {k: v for k, v in LISTS.items() if k in (s.get("lists") or {})}
    judges = _judges(ds)
    lines = [f"The {s.get('patients', '-')} patients with an NGS profile. Suggestions are patient-trial "
             "pairs; each is scored on its best cohort. (A) is out of all "
             f"{s.get('patients', '-')} patients. (B), the score distribution and the component shares are out of the "
             "suggestions the judge scored (*Scored*): a suggestion none of whose cohorts the judge could answer is "
             "left out of that judge's and the both-judges rows, so *Scored* can be smaller than the list's "
             "*Suggestions*.", "",
             "**Patients and suggestions scored above 0** (the June comparison's metrics), by list and judge:", ""]
    rows = []
    for key, label in lists.items():
        entry = s["lists"][key]
        for jk, jn in judges:
            j = entry["judges"][jk]
            dist = j.get("best_score_distribution") or {}
            unjudged = j.get("suggestions_unjudged")
            scored = "-" if unjudged is None else f"{entry['suggestions'] - unjudged:,}"
            rows.append((label, f"{entry['suggestions']:,}", jn, scored, _rate(j["A_patients_with_positive_trial"]),
                         _rate(j["B_suggestions_positive"]),
                         " / ".join(f"{int(dist.get(str(k), dist.get(k, 0))):,}" for k in range(6))))
    lines += _table(["List", "Suggestions", "Judge", "Scored", "(A) Patients with a suggestion scored > 0",
                     "(B) Suggestions scored > 0", "Best score 0 / 1 / 2 / 3 / 4 / 5"], rows)
    june = s.get("june") or {}
    if june:
        jd = ds.get("june") or {}
        lines += [f"June 2026 ({jd.get('judge', '-')}, {jd.get('pipeline', '-')}): "
                  + "; ".join(f"{LISTS.get(k, k)} (A) {v.get('patients', '-')}, (B) {v.get('suggestions', '-')}"
                              for k, v in june.items()) + ".", ""]
    lines += ["**Each rubric component** (share of the suggestions each judge scored with the component yes; "
              "MatchEval's answer, over every suggestion of the list, is P(yes) >= 0.5 on the suggestion's best "
              "cohort by the composite score). MatchEval's reasonable share "
              "for the MatchMiner-AI lists is 100% by construction, since those lists keep only the cohorts it calls "
              "reasonable:", ""]
    rows = []
    for key, label in lists.items():
        entry = s["lists"][key]
        dm = entry.get("decision_model") or {}
        for e, text in ENDPOINTS.items():
            rows.append((label, text, *[_rate(entry["judges"][jk]["endpoints_yes"].get(e)) for jk, _ in judges],
                         _rate((dm.get(e) or {}).get("share_p_ge_0_5")),
                         f"{(dm.get(e) or {}).get('mean_p_yes', float('nan')):.3f}" if dm.get(e) else "-"))
    lines += _table(["List", "Component", *[jn for _, jn in judges], "MatchEval P >= 0.5", "MatchEval mean P"], rows)
    rows = []
    for key, label in lists.items():
        both = s["lists"][key]["judges"].get("both") or {}
        among = both.get("endpoints_yes_among_reasonable") or {}
        if among:
            rows.append((label, _rate(both["endpoints_yes"].get("reasonableness")),
                         *[_rate(among.get(e)) for e in list(ENDPOINTS)[1:]]))
    if rows:
        lines += ["**Components among the suggestions both judges call a reasonable consideration** (the "
                  "*Reasonable* column's count is each other column's denominator):", ""]
        lines += _table(["List", "Reasonable", *list(ENDPOINTS.values())[1:]], rows)
    agreement = s.get("agreement") or {}
    if agreement:
        total = ds.get("judged_pairs")
        lines += ["**Judge agreement** (every judged patient-cohort pair both judges answered"
                  + (f", of the {total:,} judged" if isinstance(total, int) else "") + "):", ""]
        lines += _table(["Component", "Pairs", "Agreement", "Kappa"],
                        [(ENDPOINTS.get(e, e), f"{a['pairs']:,}", f"{a['percent_agree']:.1f}%",
                          "-" if a.get("kappa") is None else f"{a['kappa']:.2f}") for e, a in agreement.items()])
    missing = s.get("missing") or {}
    if missing:
        names = dict(judges)
        lines += ["Pairs a judge could not answer (left out of that judge's and both judges' rows): "
                  + "; ".join(f"{names.get(k, k)}: {v}" for k, v in missing.items()) + ".", ""]
    return lines


def analysis(ctx) -> list[str]:
    from .report import analysis_section

    gx = ctx.get("genomics") or {}
    if not gx:
        return []
    return analysis_section(
        2, "genomics", "Companion study: MatchMiner-AI and MatchMiner-Genomics on the same patients",
        "For patients with a tumor sequencing (NGS) report, are MatchMiner-AI's trial suggestions as often reasonable "
        "considerations, and as specific to the patient, as those of the rule-based genomic matching system the "
        "cancer center already uses?", _methods(gx), _results(gx))


def key_results(ctx) -> list[str]:
    from .report import sec

    gx = ctx.get("genomics") or {}
    if not gx:
        return []
    s = gx["summary"]
    ai, mg = (s.get("lists") or {}).get("mmai"), (s.get("lists") or {}).get("mmg")
    if not ai or not mg:
        return []
    a, g = ai["judges"]["both"], mg["judges"]["both"]
    bio = "biomarker_specificity"
    return [f"- **MatchMiner-AI vs MatchMiner-Genomics** (companion study, {s.get('patients', '-')} patients with an "
            f"NGS profile, both judges, {sec('genomics')}; suggestions are patient-trial pairs, out of those both judges "
            "scored): patients with at least one suggestion scored above 0, "
            f"{_rate(a['A_patients_with_positive_trial'])} vs {_rate(g['A_patients_with_positive_trial'])}; "
            f"suggestions scored above 0, {_rate(a['B_suggestions_positive'])} vs "
            f"{_rate(g['B_suggestions_positive'])}; "
            f"suggestions requiring a biomarker the patient has, {_rate(a['endpoints_yes'][bio])} vs "
            f"{_rate(g['endpoints_yes'][bio])}."]


def caveats(ctx) -> list[str]:
    from .report import sec

    gx = ctx.get("genomics") or {}
    if not gx:
        return []
    return [f"- The MatchMiner-Genomics comparison ({sec('genomics')}) is small (one summary per patient, a few "
            "hundred suggestions) and judged by language models from the summary's Cancer history section, not by "
            "clinicians from the full record. The lists differ in kind: MatchMiner-AI shows up to 20 trials per "
            "patient from every open trial, MatchMiner-Genomics only the trials its genomic rules match, and its "
            "suggestions are scored on their best cohort among all of the trial's cohorts."]


def provenance(ctx) -> list[str]:
    from .report import sec

    gx = ctx.get("genomics") or {}
    if not gx:
        return []
    return [f"Companion study ({sec('genomics')}): folder `{gx['folder']}` (`results/summary.json`, "
            "`results/design.json`).", ""]
