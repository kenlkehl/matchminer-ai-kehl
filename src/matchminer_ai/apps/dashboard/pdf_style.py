"""The dashboard's PDF look, shared by Benchmarking's fidelity report (``fidelity_report``) and the matching results'
downloads (``results_export``): colours, paragraph styles, cell and table helpers, the text sanitizer and the page
decorator.

The PDFs use reportlab's built-in Helvetica only, whose WinAnsi encoding lacks many characters clinical text has
(≥, →, Greek letters). ``pdf_text`` maps those to ASCII words before escaping the text for ``Paragraph`` markup;
``winansi`` does the mapping alone, for text drawn straight on the canvas.
"""
from __future__ import annotations

import re
import time
import unicodedata
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import simpleSplit
from reportlab.platypus import Paragraph, Table, TableStyle

MARK = colors.HexColor("#00629b")
GRID = colors.HexColor("#e5e7eb")
AXIS = colors.HexColor("#d1d5db")
MUTED = colors.HexColor("#6b7280")
INK = colors.HexColor("#111827")
SURFACE = colors.white
BANNER_FILL = colors.HexColor("#fef2f2")
BANNER_INK = colors.HexColor("#991b1b")
MARGIN = 40

BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=9, leading=12, textColor=INK)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=7.5, leading=9.5, textColor=MUTED)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=7.5, leading=9)
CELL_RIGHT = ParagraphStyle("cell_right", parent=CELL, alignment=TA_RIGHT)
HEAD = ParagraphStyle("head", parent=CELL, fontName="Helvetica-Bold", textColor=MUTED)
HEAD_RIGHT = ParagraphStyle("head_right", parent=HEAD, alignment=TA_RIGHT)
TITLE = ParagraphStyle("title", parent=BODY, fontName="Helvetica-Bold", fontSize=22, leading=27, spaceAfter=4)
SUBTITLE = ParagraphStyle("subtitle", parent=BODY, fontSize=13, leading=17, textColor=MUTED, spaceAfter=14)
H1 = ParagraphStyle("h1", parent=BODY, fontName="Helvetica-Bold", fontSize=14, leading=18, spaceBefore=4,
                    spaceAfter=6)
H2 = ParagraphStyle("h2", parent=BODY, fontName="Helvetica-Bold", fontSize=10.5, leading=14, spaceBefore=8,
                    spaceAfter=4)
H3 = ParagraphStyle("h3", parent=BODY, fontName="Helvetica-Bold", fontSize=9, leading=12, spaceBefore=6,
                    spaceAfter=3, textColor=colors.HexColor("#374151"))
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=2)


# --------------------------------------------------------------------------- text

#: Characters Helvetica's WinAnsi set lacks that clinical text uses, as ASCII (Greek letters: their names).
REPLACEMENTS = {
    "≥": ">=", "≤": "<=", "≧": ">=", "≦": "<=", "⩾": ">=", "⩽": "<=", "≠": "!=", "≈": "~", "∼": "~", "≅": "~",
    "→": "->", "←": "<-", "↔": "<->", "⇒": "=>", "⇐": "<=", "↑": "up", "↓": "down", "−": "-", "‐": "-",
    "‑": "-", "‒": "-", "―": "-", "′": "'", "″": '"', "∞": "infinity", "√": "sqrt", "∙": "·", "⋅": "·",
    "✓": "yes", "✔": "yes", "✗": "no", "✘": "no",
    # thin and narrow spaces; zero-width characters and the byte-order mark
    "\u2007": " ", "\u2009": " ", "\u200a": " ", "\u202f": " ", "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "",
    # superscripts WinAnsi lacks (it has ¹ ² ³): "10⁹/L" -> "10^9/L", not "109/L"
    **{s: f"^{d}" for s, d in zip("⁰⁴⁵⁶⁷⁸⁹⁺⁻", "0456789+-")},
}


def _greek(ch: str) -> str | None:
    """A Greek letter's name ("GREEK SMALL LETTER BETA" -> "beta", capital -> "Beta"), else None."""
    if not "Ͱ" <= ch <= "Ͽ":
        return None
    words = unicodedata.name(ch, "").split()
    if "LETTER" not in words or words.index("LETTER") + 1 >= len(words):
        return None
    name = words[words.index("LETTER") + 1]
    if name == "FINAL":  # final sigma
        name = words[-1]
    return name.capitalize() if "CAPITAL" in words else name.lower()


def _encodable(ch: str) -> bool:
    try:
        ch.encode("cp1252")
    except UnicodeEncodeError:
        return False
    return True


def winansi(value) -> str:
    """``value`` as text Helvetica can draw: characters outside its WinAnsi set mapped to ASCII words
    (``REPLACEMENTS``, Greek letters by name), else to their NFKD decomposition's drawable characters, else "?".
    Control characters other than newlines and tabs are dropped."""
    text = "" if value is None else str(value)
    out = []
    for ch in text:
        if ch in "\n\t" or (ch >= " " and ch != "\x7f" and _encodable(ch)):
            out.append(ch)
        elif ch in REPLACEMENTS:
            out.append(REPLACEMENTS[ch])
        elif (name := _greek(ch)) is not None:
            out.append(name)
        elif unicodedata.category(ch).startswith("C"):
            continue
        else:
            decomposed = "".join(c for c in unicodedata.normalize("NFKD", ch) if c >= " " and _encodable(c)
                                 and not unicodedata.combining(c))
            out.append(decomposed or "?")
    return "".join(out)


# A Markdown escape before punctuation (ClinicalTrials.gov's criteria arrive as "\\>= 18"): printed without it.
MARKDOWN_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!<>=|~])")


def pdf_text(value, *, breaks: bool = False) -> str:
    """Free text for ``Paragraph`` markup: Markdown escapes before punctuation dropped, drawable (``winansi``), then
    escaped; ``breaks`` keeps its line breaks."""
    text = escape(winansi(MARKDOWN_ESCAPE.sub(r"\1", str(value if value is not None else ""))))
    return text.replace("\r\n", "\n").replace("\n", "<br/>") if breaks else text


# --------------------------------------------------------------------------- formatting


def num(value, digits=3) -> str:
    if value is None or not isinstance(value, (int, float)) or value != value:
        return "–"
    return f"{value:.{digits}f}"


def count(value) -> str:
    return "–" if value is None else f"{int(value):,}"


def stamp(value) -> str:
    """Seconds since the epoch or an ISO string, in the server's local time, as '2026-11-23 06:26 EST'."""
    from datetime import datetime
    if value in (None, ""):
        return ""
    try:
        moment = (datetime.fromtimestamp(value) if isinstance(value, (int, float))
                  else datetime.fromisoformat(str(value)))
    except ValueError:
        return str(value)
    if moment.tzinfo is not None:
        moment = moment.astimezone()
    return moment.strftime("%Y-%m-%d %H:%M ") + (time.strftime("%Z") if moment.tzinfo is None else moment.strftime("%Z"))


def p(text: str, style=CELL) -> Paragraph:
    return Paragraph(text, style)


def headers(names, right=()) -> list:
    return [p(name, HEAD_RIGHT if i in right else HEAD) for i, name in enumerate(names)]


def table(rows, widths, *, header=1, right=(), spans=(), zebra=False, section_rows=()) -> Table:
    out = Table(rows, colWidths=widths, repeatRows=header, hAlign="LEFT")
    style = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
             ("FONTSIZE", (0, 0), (-1, -1), 7.5), ("TEXTCOLOR", (0, 0), (-1, -1), INK),
             ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
             ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
             ("LINEBELOW", (0, header - 1), (-1, header - 1), 0.75, AXIS),
             ("LINEBELOW", (0, header), (-1, -1), 0.4, GRID)]
    if header:
        style += [("FONTNAME", (0, 0), (-1, header - 1), "Helvetica-Bold"),
                  ("TEXTCOLOR", (0, 0), (-1, header - 1), MUTED)]
    for column in right:
        style.append(("ALIGN", (column, 0), (column, -1), "RIGHT"))
    for span in spans:
        style.append(("SPAN", *span))
    for row in section_rows:  # a section's title stays with its first row
        style += [("FONTNAME", (0, row), (-1, row), "Helvetica-Bold"), ("TOPPADDING", (0, row), (-1, row), 6),
                  ("NOSPLIT", (0, row), (-1, min(row + 1, len(rows) - 1)))]
    if zebra:
        style.append(("ROWBACKGROUNDS", (0, header), (-1, -1), [colors.white, colors.HexColor("#f9fafb")]))
    out.setStyle(TableStyle(style))
    return out


# --------------------------------------------------------------------------- pages

BANNER_SIZE, BANNER_LEADING = 7.5, 9.5


def banner_lines(banner: str, page) -> list[str]:
    """The banner's lines at the page's width (none without a banner)."""
    text = winansi(banner).strip()
    return simpleSplit(text, "Helvetica-Bold", BANNER_SIZE, page[0] - 2 * MARGIN) if text else []


def banner_height(banner: str, page) -> float:
    """The room the banner takes at the top of each page (0 without one)."""
    lines = banner_lines(banner, page)
    return len(lines) * BANNER_LEADING + 8 if lines else 0


def page_decorator(page, *, header_left: str, header_right: str = "", footer: str, banner: str = "",
                   margin: float = MARGIN):
    """``onPage`` for every page: a header line (left and right), a footer line with the page number, and an optional
    banner across the top (real mode's confidentiality text), whose height the document's top margin must allow
    (``banner_height``)."""
    lines = banner_lines(banner, page)
    drop = banner_height(banner, page)
    left, right, bottom = winansi(header_left), winansi(header_right), winansi(footer)

    def decorate(canvas, doc):
        canvas.saveState()
        if lines:
            canvas.setFillColor(BANNER_FILL)
            canvas.rect(0, page[1] - drop, page[0], drop, stroke=0, fill=1)
            canvas.setFillColor(BANNER_INK)
            canvas.setFont("Helvetica-Bold", BANNER_SIZE)
            for i, line in enumerate(lines):
                canvas.drawCentredString(page[0] / 2, page[1] - 4 - BANNER_SIZE - i * BANNER_LEADING, line)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(MUTED)
        canvas.drawString(margin, page[1] - 24 - drop, left)
        canvas.drawRightString(page[0] - margin, page[1] - 24 - drop, right)
        canvas.drawString(margin, 20, bottom)
        canvas.drawRightString(page[0] - margin, 20, f"Page {doc.page}")
        canvas.restoreState()

    return decorate
