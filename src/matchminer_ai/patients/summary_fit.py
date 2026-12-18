"""Fit a patient summary into an encoder's input limit by shortening it in the middle of its long sections.

TrialSpace reads at most ``embedding.max_seq_length`` tokens (its prompt included) and cuts a longer text at its
end. A summary's key section ends with its Treatment history, oldest regimen first, so that cut drops the most
recent treatment. Instead, a summary over the limit is shortened in three steps, each taking the fewest lines or
words that make it fit:

1. its Treatment history section(s) lose middle lines, replaced by one ``<history truncated>`` line, keeping at
   least each section's first and last regimen;
2. when that is not enough, the whole history is kept and the Current extent section(s) lose middle words instead,
   replaced by ``<extent truncated>``, keeping at least its first and last words (``EXTENT_KEPT_WORDS``; where a
   long running account of scans and tumor markers usually sits, between the overall extent and the latest values);
3. when even that is not enough, the extent is kept at that minimum and the history loses middle lines as well.

Several sections of a kind (a summary of more than one cancer) are shortened longest first. Only a summary that does
not fit after all three (eg one whose bulk is elsewhere) is left to the encoder's own cut, shortened as far as these
steps go.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import NamedTuple

#: The line that takes the place of a treatment history's removed middle lines.
HISTORY_TRUNCATED = "<history truncated>"
#: The words that take the place of a current extent's removed middle words.
EXTENT_TRUNCATED = "<extent truncated>"
#: Words a shortened Current extent section keeps at least: half from its start, half from its end.
EXTENT_KEPT_WORDS = 64
#: Names these rules wherever the text an encoder read is identified (stage identities, reports).
FIT_RULE = "history-then-extent-middle-v2"

_HEADING = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]+|[-*][ \t]+)?(?:\*\*)?"
    r"(?P<field>Age|Sex|Cancer type|Histology|Current extent|Biomarkers|Treatment history|"
    r"Other relevant history|New treatment reasonable|Boilerplate(?: conditions)?)"
    r"(?:\*\*)?[ \t]*:",
    re.IGNORECASE,
)
_PIECES = re.compile(r"\S+|\s+")


class FittedText(NamedTuple):
    text: str
    removed_lines: int
    removed_words: int
    fits: bool


def _sections(lines: list[str], field: str) -> list[tuple[int, int]]:
    """Each ``field`` section as ``(heading, end)`` line indices: its heading line, then the lines up to the next
    heading or blank line."""
    sections = []
    i = 0
    while i < len(lines):
        match = _HEADING.match(lines[i])
        if match and match["field"].lower() == field:
            end = i + 1
            while end < len(lines) and lines[end].strip() and not _HEADING.match(lines[end]):
                end += 1
            sections.append((i, end))
            i = end
        else:
            i += 1
    return sections


def history_sections(lines: list[str]) -> list[tuple[int, int]]:
    """Each Treatment history section's body as ``(start, end)`` line indices: the lines after its heading up to
    the next heading or blank line (a heading's own text stays)."""
    return [(heading + 1, end) for heading, end in _sections(lines, "treatment history")]


def extent_sections(lines: list[str]) -> list[tuple[int, int]]:
    """Each Current extent section as ``(heading, end)`` line indices: its words are those after the heading."""
    return _sections(lines, "current extent")


def _extent_text(lines: list[str], section: tuple[int, int]) -> tuple[str, list[str]]:
    """A Current extent section's heading (up to its colon) and the pieces (words and whitespace) after it."""
    text = "\n".join(lines[section[0]:section[1]])
    cut = _HEADING.match(text).end()
    return text[:cut], _PIECES.findall(text[cut:])


def _extent_words(lines: list[str], section: tuple[int, int]) -> int:
    return sum(1 for piece in _extent_text(lines, section)[1] if not piece.isspace())


def _shortened_history(body: list[str], count: int) -> list[str]:
    """``body`` with ``count`` middle lines replaced by HISTORY_TRUNCATED: the kept lines split evenly between its
    start and end, one more at the end (the most recent) when odd."""
    kept = len(body) - count
    tail = (kept + 1) // 2
    return [*body[:kept - tail], HISTORY_TRUNCATED, *body[len(body) - tail:]]


def _shortened_extent(lines: list[str], section: tuple[int, int], count: int) -> list[str]:
    """A Current extent section with ``count`` middle words replaced by EXTENT_TRUNCATED (split as above)."""
    heading, pieces = _extent_text(lines, section)
    words = [i for i, piece in enumerate(pieces) if not piece.isspace()]
    kept = len(words) - count
    tail = (kept + 1) // 2
    head = kept - tail
    before = "".join(pieces[:words[head - 1] + 1]) if head else "".join(pieces[:words[0]])
    after = "".join(pieces[words[len(words) - tail]:]) if tail else ""
    return (heading + before.rstrip() + " " + EXTENT_TRUNCATED + (" " + after if after else "")).split("\n")


def _render(lines: list[str], histories: dict, extents: dict) -> str:
    """``lines`` with ``histories[section]`` middle lines and ``extents[section]`` middle words removed."""
    replace = {}
    for (start, end), count in histories.items():
        if count > 0:
            replace[start] = (end, _shortened_history(lines[start:end], count))
    for (start, end), count in extents.items():
        if count > 0:
            replace[start] = (end, _shortened_extent(lines, (start, end), count))
    out: list[str] = []
    i = 0
    while i < len(lines):
        if i in replace:
            i, new = replace[i]
            out += new
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out)


def fit_patient_summary(text: str, count: Callable[[str], int], limit: int) -> FittedText:
    """``text`` shortened to ``count(text) <= limit`` in the module's three steps, each taking the fewest middle
    lines (Treatment history) or words (Current extent) that fit. Returns the text, the lines and words removed,
    and whether it fits (when it does not, the text is the shortest these steps give). ``count``: the encoder's
    token count of a text (its prompt and special tokens included)."""
    if count(text) <= limit:
        return FittedText(text, 0, 0, True)
    lines = text.split("\n")
    histories = sorted(((s, s[1] - s[0] - 2) for s in history_sections(lines) if s[1] - s[0] >= 3),
                       key=lambda item: -item[1])                  # (section, most lines removable: keep 2)
    extents = sorted(((s, _extent_words(lines, s) - EXTENT_KEPT_WORDS) for s in extent_sections(lines)),
                     key=lambda item: -item[1])                    # (section, most words removable)
    extents = [(s, most) for s, most in extents if most > 0]

    def fits(h: dict, e: dict) -> bool:
        return count(_render(lines, h, e)) <= limit

    def fewest(fixed_h: dict, fixed_e: dict, sections, kind: str) -> tuple[dict, dict] | None:
        """Shorten ``sections`` (one ``kind``) in order on top of the fixed edits: each at most until one fits,
        then the fewest for that one. None when even all of them at most do not fit."""
        h, e = dict(fixed_h), dict(fixed_e)
        edits = h if kind == "history" else e
        for section, most in sections:
            edits[section] = most
            if not fits(h, e):
                continue
            low, high = 1, most                                   # removing more never adds tokens
            while low < high:
                middle = (low + high) // 2
                edits[section] = middle
                if fits(h, e):
                    high = middle
                else:
                    low = middle + 1
            edits[section] = low
            return h, e
        return None

    found = (fewest({}, {}, histories, "history")                                    # 1. the history alone
             or fewest({}, {}, extents, "extent")                                    # 2. the extent alone
             or fewest({}, {s: most for s, most in extents}, histories, "history"))  # 3. both
    h, e = found or ({s: most for s, most in histories}, {s: most for s, most in extents})
    shortened = _render(lines, h, e)
    return FittedText(shortened, sum(h.values()), sum(e.values()), count(shortened) <= limit)

