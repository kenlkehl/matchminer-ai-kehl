"""Patient postprocessing helpers."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
import re

import pandas as pd

if TYPE_CHECKING:
    from matchminer_ai.config import MMAIConfig


logger = logging.getLogger(__name__)


OTHER_HISTORY_HEADING = "Other relevant history:"
_HISTORY_HEADING = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]+)?(?:\*\*)?"
    r"(?:Other relevant history|Boilerplate(?: conditions)?)"
    r"(?:\*\*)?[ \t]*:?[ \t]*(?:\*\*)?[ \t]*",
    re.IGNORECASE | re.MULTILINE,
)


#: The third section: whether considering a new anti-cancer treatment is reasonable as of the most recent note
#: (Yes/No and a one-sentence reason). It is neither key nor boilerplate text: no model reads it, so the key and
#: boilerplate sections that TrialSpace and the decision model read stay as they were trained.
NEW_TREATMENT_HEADING = "New treatment reasonable:"
_NEW_TREATMENT_HEADING = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]+)?(?:\*\*)?New treatment reasonable(?:\*\*)?[ \t]*:[ \t]*(?:\*\*)?[ \t]*",
    re.IGNORECASE | re.MULTILINE,
)
_NEW_TREATMENT_ANSWER = re.compile(r"^\W*(yes|no)\b", re.IGNORECASE)


def _take_new_treatment(value: str) -> tuple[str, str]:
    """``value`` without its New treatment reasonable section(s), and the section's text ("" if none).

    A section runs from its heading to the next ``Other relevant history`` heading or the end, so a section
    written before the other history (or twice) is still taken out whole; the last one written is kept. A heading
    written twice in a row (as Nemotron 3.5 Super sometimes writes it) counts once."""
    texts: list[str] = []
    while (match := _NEW_TREATMENT_HEADING.search(value)) is not None:
        following = _HISTORY_HEADING.search(value, match.end())
        end = following.start() if following else len(value)
        text = value[match.end():end].strip()
        while (repeated := _NEW_TREATMENT_HEADING.match(text)) is not None:
            text = text[repeated.end():].strip()
        texts.append(text)
        value = (value[:match.start()].rstrip() + "\n\n" + value[end:].lstrip()).strip()
    return value, next((text for text in reversed(texts) if text), "")


def normalize_patient_summary(text: str, other_history: str | None = None) -> str:
    """One complete summary; accept historical headings without losing content.

    Missing history is marked undocumented, never inferred to be negative.
    Empty/failed summaries stay empty/failed for upstream validation. A New treatment reasonable section, when
    written, is kept last; a summary without one gets none.
    """
    value = text.strip()
    if not value or value.startswith("ERROR:"):
        return value
    value, new_treatment = _take_new_treatment(value)
    match = _HISTORY_HEADING.search(value)
    cancer = value[:match.start()].strip() if match else value
    history = value[match.end():].strip() if match else ""
    extra = other_history.strip() if isinstance(other_history, str) else ""
    if extra and extra != history:
        history = "\n".join(part for part in (history, extra) if part)
    summary = cancer + "\n\n" + OTHER_HISTORY_HEADING + "\n" + (history or "Not documented.")
    if new_treatment:
        summary += "\n\n" + NEW_TREATMENT_HEADING + "\n" + new_treatment
    return summary


def split_patient_summary_sections(text: str) -> tuple[str, str, str | None]:
    """A summary's key section, boilerplate section and New treatment reasonable section (None if absent).

    See ``split_patient_summary`` for the first two; the third is never part of either."""
    value = normalize_patient_summary(text if isinstance(text, str) else "")
    if not value or value.startswith("ERROR:"):
        return value, value, None
    value, new_treatment = _take_new_treatment(value)
    key, _, boilerplate = value.partition("\n\n" + OTHER_HISTORY_HEADING + "\n")
    return key.strip(), boilerplate.strip() or "Not documented.", new_treatment or None


def split_patient_summary(text: str) -> tuple[str, str]:
    """Return a summary's key section and its boilerplate section.

    The key section is the cancer history (cancer type, histology, extent,
    treatment, biomarkers) that TrialSpace retrieval and the decision model's match questions read; the
    boilerplate section is the text after ``Other relevant history:``
    (comorbidities, performance status, organ function, other cancers and other
    general-eligibility evidence) that the decision model's boilerplate question reads. Historical
    headings are accepted, and a missing section is ``Not documented.``. The New treatment reasonable
    section is in neither (``split_patient_summary_sections``).
    """
    key, boilerplate, _ = split_patient_summary_sections(text)
    return key, boilerplate


def new_treatment_answer(section: str | None) -> bool | None:
    """True for a section that answers Yes, False for No, None for none or another answer."""
    match = _NEW_TREATMENT_ANSWER.match(section or "")
    return None if match is None else match.group(1).lower() == "yes"


def add_summary_sections(df: pd.DataFrame, column: str = "patient_summary") -> pd.DataFrame:
    """Add ``cancer_history_summary`` (key) and ``general_exclusion_criteria_evidence``
    (boilerplate) columns split from a complete ``patient_summary`` column, plus
    ``new_treatment_reasonable_text`` (the section, or None) and ``new_treatment_reasonable`` (its Yes/No as
    True/False, else None)."""
    df = df.copy()
    sections = [split_patient_summary_sections(text) for text in df[column].fillna("").astype(str)]
    df["cancer_history_summary"] = [key for key, _, _ in sections]
    df["general_exclusion_criteria_evidence"] = [boilerplate for _, boilerplate, _ in sections]
    df["new_treatment_reasonable_text"] = [new_treatment for _, _, new_treatment in sections]
    df["new_treatment_reasonable"] = [new_treatment_answer(new_treatment) for _, _, new_treatment in sections]
    return df


def clean_bad_data(
    df: pd.DataFrame,
    *,
    summary_column: str = "cancer_history_summary",
) -> tuple[pd.DataFrame, set[str]]:
    """Remove empty or non-informative summaries and return their patient IDs."""
    cleaned = df.copy()
    initial_patient_ids = set(cleaned["patient_id"].astype(str))
    cleaned[summary_column] = cleaned[summary_column].fillna("").astype(str)

    cleaned = cleaned[cleaned[summary_column] != ""]
    cleaned = cleaned[~cleaned[summary_column].str.startswith("No information")]

    retained_patient_ids = set(cleaned["patient_id"].astype(str))
    removed_patient_ids = initial_patient_ids - retained_patient_ids
    logger.info(
        "Filtered %d patient summary row(s) as non-informative.",
        len(removed_patient_ids),
    )
    return cleaned, removed_patient_ids


def postprocess_patient_summaries(
    df: pd.DataFrame,
    config: MMAIConfig,
    *,
    drop_noninformative: bool = True,
) -> tuple[pd.DataFrame, set[str]]:
    """Normalize patient summaries, add their key and boilerplate sections, and
    remove non-informative rows, returning the removed patient IDs.

    ``drop_noninformative=False`` keeps every row: for a supplied summary passed
    through unchanged, which this run did not write.
    """
    cleaned = df.copy()
    cleaned["patient_summary"] = cleaned["patient_answer_text"].fillna("").map(normalize_patient_summary)
    cleaned = add_summary_sections(cleaned)
    removed_patient_ids: set[str] = set()
    if drop_noninformative:
        cleaned, removed_patient_ids = clean_bad_data(
            cleaned, summary_column="cancer_history_summary"
        )
    if not config.debug_mode:
        cleaned = cleaned.drop(columns=["patient_answer_text"], errors="ignore")
    cleaned = cleaned.drop(columns=["finish_reason"], errors="ignore")
    return cleaned, removed_patient_ids
