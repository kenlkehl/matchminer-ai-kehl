"""Patient note preparation helpers for serial summarization."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_DATE_HEADER_RE = re.compile(r"=== Clinical Note dated (.+?) ===")

# Epic's Oncology History lists treatment episodes as "<start> - [<end>] Systemic Therapy ...", either from Beacon
# treatment plans ("Palliative; <PLAN NAME> <provider>") or written by a clinician. Their dates are the plan's, so a plan
# opened and closed without a dose reads as treatment given; each entry is labeled so the summarizer can tell.
EPIC_TREATMENT_PLAN_TAG = (
    "Epic treatment plan header, which may describe either planned treatment or actually administered treatment: "
)
_EPIC_TREATMENT_PLAN_RE = re.compile(
    r"(?<!actually administered treatment: )(?<![\w/])(?:\d{1,2}/){0,2}\d{4}\s*-\s*(?:(?:\d{1,2}/){0,2}\d{4}\s+)?"
    r"Systemic\s+Therapy\b"
)


def tag_epic_treatment_plan_entries(text: str) -> str:
    """Label each Epic Oncology History treatment entry (idempotent; text without one is unchanged)."""
    return _EPIC_TREATMENT_PLAN_RE.sub(lambda m: EPIC_TREATMENT_PLAN_TAG + m.group(0), text)


def validate_note_inputs(
    notes: pd.DataFrame,
) -> pd.DataFrame:
    """Validate and normalize note-level patient inputs; Epic treatment plan entries are labeled."""
    required_columns = ["patient_id", "note_text", "note_date"]
    missing = [column for column in required_columns if column not in notes.columns]
    if missing:
        raise ValueError(
            "patient note input must include columns "
            "'patient_id', 'note_text', and 'note_date'. Missing: "
            f"{', '.join(missing)}"
        )

    normalized = notes.copy()
    normalized = normalized[normalized["note_text"].notna()].copy()
    normalized["note_text"] = normalized["note_text"].astype(str).map(tag_epic_treatment_plan_entries)
    normalized["patient_id"] = normalized["patient_id"].astype(str)
    return normalized


def deduplicate_patient_notes(
    notes: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """
    Remove duplicate sentences across a patient's notes, keeping first occurrence.
    """
    seen: set[str] = set()
    deduped_notes: list[tuple[str, str]] = []
    for date_str, note_text in notes:
        sentences = _SENTENCE_SPLIT_RE.split(note_text)
        kept_sentences: list[str] = []
        for sentence in sentences:
            normalized = sentence.strip()
            if not normalized:
                continue
            if normalized in seen:
                continue
            seen.add(normalized)
            kept_sentences.append(normalized)
        if kept_sentences:
            deduped_notes.append((date_str, " ".join(kept_sentences)))
    return deduped_notes


def concatenate_and_chunk_notes(
    notes: list[tuple[str, str]],
    tokenizer: Any,
    *,
    chunk_size: int = 10000,
    chunk_overlap: int = 500,
) -> list[tuple[str, str, str]]:
    """
    Concatenate chronologically ordered notes and chunk them by token length.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be less than chunk_size")
    if not notes:
        return []

    blocks = [
        f"=== Clinical Note dated {date_str} ===\n{note_text}\n"
        for date_str, note_text in notes
    ]
    full_text = "\n".join(blocks)
    all_dates = [date_str for date_str, _ in notes]
    all_tokens = tokenizer(full_text, add_special_tokens=False).input_ids

    if len(all_tokens) <= chunk_size:
        return [(full_text, all_dates[0], all_dates[-1])]

    chunks: list[tuple[str, str, str]] = []
    stride = chunk_size - chunk_overlap
    start = 0

    while start < len(all_tokens):
        end = min(start + chunk_size, len(all_tokens))
        chunk_tokens = all_tokens[start:end]
        chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)

        found_dates = _DATE_HEADER_RE.findall(chunk_text)
        if found_dates:
            first_date = found_dates[0]
            last_date = found_dates[-1]
        elif chunks:
            first_date = chunks[-1][2]
            last_date = first_date
        else:
            first_date = all_dates[0]
            last_date = all_dates[0]

        chunks.append((chunk_text, first_date, last_date))
        if end >= len(all_tokens):
            break
        start += stride

    return chunks


def prepare_patient_notes(
    notes: pd.DataFrame,
    tokenizer: Any,
    *,
    chunk_size: int = 10000,
    chunk_overlap: int = 500,
) -> pd.DataFrame:
    """Build token-bounded chunks, sorting notes chronologically.

    Date values retain their string representation in prompts; missing dates
    use ``unknown date``. Dates are parsed only for sorting.
    """
    normalized = validate_note_inputs(notes)
    normalized = normalized.sort_values(
        ["patient_id", "note_date"],
        key=lambda column: (
            pd.to_datetime(column) if column.name == "note_date" else column
        ),
        kind="mergesort",
        na_position="last",
    ).reset_index(drop=True)

    chunk_rows: list[dict[str, object]] = []

    for patient_id, group in normalized.groupby("patient_id", sort=False):
        patient_notes = [
            (
                str(row["note_date"]) if pd.notna(row["note_date"]) else "unknown date",
                str(row["note_text"]),
            )
            for _, row in group.iterrows()
        ]
        patient_notes = deduplicate_patient_notes(patient_notes)

        if not patient_notes:
            continue

        patient_chunks = concatenate_and_chunk_notes(
            patient_notes,
            tokenizer,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for chunk_index, (chunk_text, first_date, last_date) in enumerate(
            patient_chunks
        ):
            chunk_rows.append(
                {
                    "patient_id": str(patient_id),
                    "chunk_index": chunk_index,
                    "first_date": first_date,
                    "last_date": last_date,
                    "chunk_text": chunk_text,
                }
            )

    return pd.DataFrame(
        chunk_rows,
        columns=[
            "patient_id",
            "chunk_index",
            "first_date",
            "last_date",
            "chunk_text",
        ],
    )


__all__ = [
    "concatenate_and_chunk_notes",
    "deduplicate_patient_notes",
    "prepare_patient_notes",
    "tag_epic_treatment_plan_entries",
    "validate_note_inputs",
]
