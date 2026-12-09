"""Pure-CPU Zero-GT Render-Back Visual Table Verifier & VisualTableTopology Engine.

Provides ultra-fast (< 15 ms per candidate table), deterministic, 100% zero-oracle
visual alignment and structural topology verification between a cropped table image
and candidate HTML ``<table>...</table>`` predictions.

Dependencies: Pure CPU NumPy + Pillow ONLY (zero browser, zero Playwright/WeasyPrint,
zero GPU, zero OpenCV/SciPy, zero external font or dataset dependencies).
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, Literal

from PIL import Image, ImageDraw

try:
    import numpy as np
except ImportError:  # pragma: no cover - core 1-pass install without [hybrid]
    np = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Public Prompt & Cell-Math Trigger Constants
# ---------------------------------------------------------------------------

CELLMATH_TABLE_PROMPT = (
    "Parse the table in this cropped image into a single valid HTML <table>...</table> "
    "preserving every row, column, header, colspan, and rowspan. "
    "Pay special attention to mathematical expressions inside <td> and <th> cells: "
    "format inline math, fractions, Greek letters, operators, and subscripts/superscripts as valid inline LaTeX ($...$), "
    "and preserve every sign, decimal digit, exponent, scientific notation, and physical unit with exact numeric precision. "
    "Output only the HTML table."
)

_TABLE_RE = re.compile(r"<table\b[^>]*>[\s\S]*?</table>", re.IGNORECASE)
_CELL_EXTRACT_RE = re.compile(r"<t[dh]\b[^>]*>([\s\S]*?)</t[dh]>", re.IGNORECASE)
_HTML_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_NUMERIC_CELL_RE = re.compile(r"^[\s(+-]*[$¥€£]?\s*\d[\d,]*(?:\.\d+)?\s*%?\)?\s*$")

_TEX_CMD_RE = re.compile(
    r"\\(?:frac|dfrac|tfrac|sqrt|sum|prod|int|oint|lim|log|ln|exp|sin|cos|tan|cot|sec|csc|"
    r"alpha|beta|gamma|delta|epsilon|varepsilon|zeta|eta|theta|vartheta|iota|kappa|lambda|mu|nu|xi|"
    r"pi|rho|sigma|tau|upsilon|phi|varphi|chi|psi|omega|"
    r"Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Upsilon|Phi|Psi|Omega|"
    r"pm|mp|times|cdot|div|ast|star|circ|bullet|oplus|otimes|"
    r"leq|le|geq|ge|neq|ne|approx|equiv|sim|simeq|cong|propto|ll|gg|"
    r"infty|partial|nabla|forall|exists|in|notin|subset|subseteq|supset|cup|cap|emptyset|"
    r"to|rightarrow|leftarrow|leftrightarrow|Rightarrow|Leftarrow|Leftrightarrow|mapsto|"
    r"mathrm|mathbf|mathit|mathcal|mathbb|mathsf|operatorname|text|textbf|textit|"
    r"bar|hat|tilde|vec|dot|ddot|overline|underline|widehat|widetilde|degree|angle|perp|parallel)\b"
)
_INLINE_DOLLAR_PAIR_RE = re.compile(r"\$([^$<>\n]{1,120})\$")
_CURRENCY_TOKEN_RE = re.compile(
    r"^\s*[-+(]?\s*\d[\d,\.]*\s*(?:[kKmMbBtT%]|million|billion|thousand|usd|rmb|cny|eur)?\s*\)?\s*$",
    re.IGNORECASE,
)
_CURRENCY_RANGE_OR_PROSE_RE = re.compile(
    r"^\s*\d[\d,\.]*\s*(?:[-–—~]|to|and|or|in|for|per|million|billion|thousand|of)\b",
    re.IGNORECASE,
)
_HTML_SUB_SUP_RE = re.compile(r"<\s*(?:sub|sup)\b[^>]*>", re.IGNORECASE)
_UNICODE_SUB_SUP_RE = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓ]")
_TEX_SUB_SUP_RE = re.compile(
    r"(?:[_^]\{[^{}]+\}|(?<![A-Za-z0-9_])[A-Za-z0-9)\]]\^[+-]?\d+(?![A-Za-z])|"
    r"(?<![A-Za-z0-9_])[A-Za-z]\^\{?[A-Za-z0-9+-]+\}?|"
    r"(?<![A-Za-z0-9_])[A-Za-z]_(?:\d+|[a-zA-Z])(?![A-Za-z0-9_]))"
)
_GREEK_OR_MATH_SYM_RE = re.compile(r"[α-ωΑ-Ωµμ±∓×÷≤≥≠≈≡∝∑∏∫∮√∞∂∇∈∉⊂⊆⊃∪∩∀∃→←↔⇒⇔°∠⊥∥]")
_SCI_NOTATION_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*[eE][+-]\d+\b|"
    r"\b\d+(?:\.\d+)?\s*[×xX*]\s*10\s*(?:\^\{?[+-]?\d+\}?|[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+|\s+[+-]?\d+)\b)"
)
_PHYS_UNIT_RE = re.compile(
    r"(?:\b(?:mg|ug|μg|µg|ng|pg|kg|mmol|umol|μmol|mol|mEq|IU|kJ|kcal|mL|dL|uL|μL|µL|cm|mm|nm|μm|µm|km|kPa|MPa|GPa|mmHg|Hz|kHz|MHz|GHz|eV|keV|MeV|GeV|mW|kW|MW|mV|kV|mA|μA|ppm|ppb)"
    r"\s*/\s*(?:mL|dL|L|kg|g|m|cm|mm|s|min|h|hr|day|mol|m2|m3|cm2|cm3|m²|m³|cm²|cm³)\b|"
    r"\b(?:m/s\^?2|m/s²|g/cm\^?3|g/cm³|kg/m\^?3|kg/m³|W/m\^?2|W/m²|J/mol|kJ/mol|°[CFK]|℃|℉)\b)"
)
_STAT_OR_EQ_RE = re.compile(
    r"(?:\b[pPrRFtTzZ]\s*(?:<=|>=|!=|[<>]=?|=)\s*[-+]?\d*\.?\d+|\bR\s*(?:\^2|²|2\s*=)|"
    r"\b(?:log|ln|exp|sin|cos|tan|sqrt|argmax|argmin|lim)\s*\(|\+/-\s*\d|(?:<=|>=|!=)\s*[-+]?\d)"
)
_CURRENCY_DOLLAR_RE = re.compile(r"\$\s*[-+(]?\s*\d[\d,\.]*")

_SUP_MAP = str.maketrans("0123456789+-=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ")
_SUB_MAP = str.maketrans("0123456789+-=()aeox", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓ")
_INLINE_TEX_SUBS: tuple[tuple[str, str], ...] = (
    (r"\alpha", "α"),
    (r"\beta", "β"),
    (r"\gamma", "γ"),
    (r"\delta", "δ"),
    (r"\epsilon", "ε"),
    (r"\theta", "θ"),
    (r"\lambda", "λ"),
    (r"\mu", "μ"),
    (r"\pi", "π"),
    (r"\rho", "ρ"),
    (r"\sigma", "σ"),
    (r"\tau", "τ"),
    (r"\phi", "φ"),
    (r"\omega", "ω"),
    (r"\Delta", "Δ"),
    (r"\Sigma", "Σ"),
    (r"\Omega", "Ω"),
    (r"\times", "×"),
    (r"\div", "÷"),
    (r"\pm", "±"),
    (r"\leq", "≤"),
    (r"\le", "≤"),
    (r"\geq", "≥"),
    (r"\ge", "≥"),
    (r"\neq", "≠"),
    (r"\approx", "≈"),
    (r"\cdot", "·"),
    (r"\infty", "∞"),
    (r"\sum", "∑"),
    (r"\int", "∫"),
    (r"\degree", "°"),
)


def _cell_has_inline_latex_dollar(cell_text: str) -> bool:
    if "$" not in cell_text:
        return False
    n = len(cell_text)
    for match in _INLINE_DOLLAR_PAIR_RE.finditer(cell_text):
        end_pos = match.end()
        if end_pos < n and cell_text[end_pos].isdigit():
            continue
        s = match.group(1).strip()
        if not s or _CURRENCY_TOKEN_RE.match(s) or _CURRENCY_RANGE_OR_PROSE_RE.match(s):
            continue
        if re.fullmatch(r"[-+(]?\s*\d[\d,\.]*\s*[-–—~]", s):
            continue
        if re.match(r"^\d[\d,\.]*\s+[a-zA-Z]{2,}\b", s) and not _TEX_CMD_RE.search(s):
            continue
        if (
            _TEX_CMD_RE.search(s)
            or "^" in s
            or "_" in s
            or _GREEK_OR_MATH_SYM_RE.search(s)
            or re.search(r"[=<>+\-*/]", s)
            or re.fullmatch(r"[A-Za-z](?:\s*[\(\[][A-Za-z0-9,\s]+[\)\]])?", s)
        ):
            return True
    return False


def _cell_has_unbalanced_math_delimiters(cell_text: str) -> bool:
    if "$" in cell_text:
        stripped = _CURRENCY_DOLLAR_RE.sub("", cell_text)
        if stripped.count("$") % 2 == 1 and (
            re.search(r"\$(?:\s*[\\_^a-zA-Zα-ωΑ-Ω{(]|[^{}\s]*[\\_^=<>±×])", stripped)
            or re.search(r"[\\_^α-ωΑ-Ω=<>±×]\s*\$", stripped)
        ):
            return True
    return ("{" in cell_text or "}" in cell_text) and (
        cell_text.count("{") != cell_text.count("}") and ("\\" in cell_text or "^" in cell_text or "_" in cell_text)
    )


def table_needs_cellmath_view(html: str) -> bool:
    """Zero-oracle trigger detecting tables with mathematical cells (excluding plain currency)."""
    raw = (html or "").strip()
    if not raw or "<t" not in raw.lower():
        return False
    for cell_html in _CELL_EXTRACT_RE.findall(raw):
        if not cell_html or not cell_html.strip():
            continue
        if _HTML_SUB_SUP_RE.search(cell_html):
            return True
        plain = _HTML_TAG_STRIP_RE.sub(" ", cell_html)
        plain = " ".join(
            plain.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&").replace("&nbsp;", " ").split()
        )
        if plain and (
            _TEX_CMD_RE.search(plain)
            or _GREEK_OR_MATH_SYM_RE.search(plain)
            or _UNICODE_SUB_SUP_RE.search(plain)
            or _SCI_NOTATION_RE.search(plain)
            or _PHYS_UNIT_RE.search(plain)
            or _STAT_OR_EQ_RE.search(plain)
            or _cell_has_inline_latex_dollar(plain)
            or _TEX_SUB_SUP_RE.search(plain)
            or _cell_has_unbalanced_math_delimiters(plain)
        ):
            return True
    return False


# ---------------------------------------------------------------------------
# Lenient Colspan/Rowspan-Aware HTML Table Parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TableCell:
    row: int
    col: int
    rowspan: int
    colspan: int
    text: str
    is_header: bool
    align: Literal["left", "center", "right", "auto"] = "auto"


@dataclass
class ParsedHtmlTable:
    n_rows: int
    n_cols: int
    cells: list[TableCell]
    has_span: bool
    is_ragged: bool
    span_overlap: bool
    has_empty_tr: bool
    unbalanced_table_tag: bool


class _LenientHTMLTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.cells: list[TableCell] = []
        self.occupied: set[tuple[int, int]] = set()
        self.in_head = False
        self.in_row = False
        self.row = -1
        self.cur_row_cells = 0
        self.has_empty_tr = False
        self.span_overlap = False
        self.active: tuple[int, int, int, int, bool, str, list[str]] | None = None

    @staticmethod
    def _parse_span(raw: str | None) -> int:
        if raw:
            digits = re.sub(r"[^\d]", "", raw)
            if digits:
                return max(1, min(64, int(digits)))
        return 1

    def _flush_active(self) -> None:
        if self.active is None:
            return
        r, c, rs, cs, is_hdr, align, buf = self.active
        lines = [" ".join(ln.split()) for ln in "".join(buf).split("\n")]
        text = "\n".join(ln for ln in lines if ln).strip()
        align_norm: Literal["left", "center", "right", "auto"]
        if align == "left":
            align_norm = "left"
        elif align == "center":
            align_norm = "center"
        elif align == "right":
            align_norm = "right"
        else:
            align_norm = "auto"
        self.cells.append(TableCell(r, c, rs, cs, text, is_hdr, align_norm))
        self.active = None

    def _finish_row(self) -> None:
        self._flush_active()
        if self.in_row:
            if self.cur_row_cells == 0 and sum(1 for (rr, _) in self.occupied if rr == self.row) == 0:
                self.has_empty_tr = True
            self.in_row = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "thead":
            self.in_head = True
        elif t == "tr":
            if self.in_row:
                self._finish_row()
            self.in_row = True
            self.row += 1
            self.cur_row_cells = 0
        elif t in ("td", "th"):
            self._flush_active()
            if not self.in_row:
                self.in_row = True
                self.row += 1
                self.cur_row_cells = 0
            amap = {k.lower(): v for k, v in attrs}
            rs = self._parse_span(amap.get("rowspan"))
            cs = self._parse_span(amap.get("colspan"))
            col = 0
            while (self.row, col) in self.occupied:
                col += 1
            for dr in range(rs):
                for dc in range(cs):
                    pos = (self.row + dr, col + dc)
                    if pos in self.occupied:
                        self.span_overlap = True
                    self.occupied.add(pos)
            self.cur_row_cells += 1
            is_hdr = self.in_head or t == "th"
            align = (amap.get("align") or "auto").strip().lower()
            self.active = (self.row, col, rs, cs, is_hdr, align, [])
        elif t == "br" and self.active is not None:
            self.active[6].append("\n")
        elif t in ("p", "div") and self.active is not None and self.active[6]:
            self.active[6].append("\n")

    def handle_data(self, data: str) -> None:
        if self.active is not None:
            self.active[6].append(data)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th"):
            self._flush_active()
        elif t == "tr":
            self._finish_row()
        elif t == "thead":
            self.in_head = False
        elif t == "table":
            self._finish_row()

    def close(self) -> None:
        self._finish_row()
        super().close()


def parse_html_table(html: str) -> ParsedHtmlTable | None:
    """Parse an HTML ``<table>`` into a structured grid with ``colspan``/``rowspan`` coordinates."""
    raw = (html or "").strip()
    if not raw or not re.search(r"<(?:table|tr|td|th)\b", raw, re.IGNORECASE):
        return None
    m = _TABLE_RE.search(raw)
    snippet = m.group(0) if m else raw

    parser = _LenientHTMLTableParser()
    parser.feed(snippet)
    parser.close()
    if not parser.cells:
        return None

    n_rows = max(c.row + c.rowspan for c in parser.cells)
    n_cols = max(c.col + c.colspan for c in parser.cells)
    has_span = any(c.rowspan > 1 or c.colspan > 1 for c in parser.cells)

    eff_widths = [
        max(cc + 1 for (rr, cc) in parser.occupied if rr == r)
        for r in range(n_rows)
        if any(rr == r for (rr, _) in parser.occupied)
    ]
    is_ragged = len(set(eff_widths)) > 1 if len(eff_widths) >= 2 else False
    low = raw.lower()
    unbalanced = ("<table" in low) and (low.count("<table") != low.count("</table"))
    return ParsedHtmlTable(
        n_rows=n_rows,
        n_cols=n_cols,
        cells=parser.cells,
        has_span=has_span,
        is_ragged=is_ragged,
        span_overlap=parser.span_overlap,
        has_empty_tr=parser.has_empty_tr,
        unbalanced_table_tag=unbalanced,
    )


# ---------------------------------------------------------------------------
# Pure-Pillow Structural + Word-Density Table Renderer (< 1 ms)
# ---------------------------------------------------------------------------


def _format_cell_text_for_render(text: str) -> str:
    s = text or ""
    if "$" not in s and "\\" not in s:
        return s
    if not _TEX_CMD_RE.search(s) and not _cell_has_inline_latex_dollar(s):
        return s
    s = s.replace("$$", "").replace("$", "")
    s = re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", s)
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"√(\1)", s)
    s = re.sub(r"\\(?:text|mathrm|mathbf|mathit|textbf|operatorname)\{([^{}]+)\}", r"\1", s)
    for cmd, sym in _INLINE_TEX_SUBS:
        if cmd in s:
            s = re.sub(rf"{re.escape(cmd)}(?![a-zA-Z])", sym, s)
    s = re.sub(r"\\([a-zA-Z]+)", r"\1", s)
    s = re.sub(r"\^\{([^{}]+)\}", lambda m: m.group(1).translate(_SUP_MAP), s)
    s = re.sub(r"_\{([^{}]+)\}", lambda m: m.group(1).translate(_SUB_MAP), s)
    s = re.sub(r"\^([0-9+-ni])", lambda m: m.group(1).translate(_SUP_MAP), s)
    s = re.sub(r"_([0-9+-aeox])", lambda m: m.group(1).translate(_SUB_MAP), s)
    s = s.replace("{", "").replace("}", "")
    return " ".join(s.split()) if "\n" not in s else s


def _est_text_width_px(text: str, char_px: float) -> int:
    if not text:
        return 0
    w = 0.0
    for ch in text:
        o = ord(ch)
        if o >= 0x2E80:
            w += 1.65 * char_px
        elif ch in "ilI1.,:;|!'\" ":
            w += 0.55 * char_px
        elif ch in "WMm@%":
            w += 1.25 * char_px
        else:
            w += 0.92 * char_px
    return int(w + 0.999)


def _fast_wrap_lines(text: str, max_w: int, char_px: float) -> list[str]:
    if not text:
        return [""]
    max_w = max(int(2 * char_px), max_w)
    out: list[str] = []
    for para in text.split("\n"):
        if not para:
            out.append("")
            continue
        est = _est_text_width_px(para, char_px)
        if est <= max_w:
            out.append(para)
            continue
        approx_chars = max(2, int(len(para) * max_w / max(est, 1)))
        words = para.split(" ")
        if len(words) > 1:
            cur = ""
            for wd in words:
                cand = wd if not cur else f"{cur} {wd}"
                if _est_text_width_px(cand, char_px) <= max_w:
                    cur = cand
                else:
                    if cur:
                        out.append(cur)
                    while len(wd) > approx_chars and _est_text_width_px(wd, char_px) > max_w:
                        out.append(wd[:approx_chars])
                        wd = wd[approx_chars:]
                    cur = wd
            if cur:
                out.append(cur)
        else:
            for i in range(0, len(para), approx_chars):
                out.append(para[i : i + approx_chars])
    return out[:6] or [""]


@dataclass
class _RenderedTableLayout:
    gray_with_grid: Any
    text_ink: Any
    nat_aspect: float
    row_bands_norm: list[tuple[float, float]]
    col_bands_norm: list[tuple[float, float]]
    cell_norm_boxes: list[tuple[float, float, float, float]]
    cell_text_present: list[bool]


def _compute_grid_geometry(
    parsed: ParsedHtmlTable,
    cell_texts: list[str],
    *,
    char_px: float = 5.6,
    pad_x: int = 5,
    pad_y: int = 2,
    line_h: int = 10,
    line_gap: int = 2,
) -> tuple[list[int], list[int], list[list[str]], list[int]]:
    n_rows, n_cols = parsed.n_rows, parsed.n_cols
    max_col_w = max(72, min(200, int(760 / max(1, min(n_cols, 10)))))
    col_widths = [18 for _ in range(n_cols)]

    for cell, txt in zip(parsed.cells, cell_texts, strict=True):
        if cell.colspan == 1 and cell.col < n_cols:
            max_lw = max((_est_text_width_px(ln, char_px) for ln in txt.split("\n")), default=0)
            col_widths[cell.col] = max(col_widths[cell.col], min(max_col_w, max_lw + 2 * pad_x))

    for cell, txt in zip(parsed.cells, cell_texts, strict=True):
        if cell.colspan > 1:
            c0, c1 = cell.col, min(n_cols, cell.col + cell.colspan)
            if c1 <= c0:
                continue
            max_lw = max((_est_text_width_px(ln, char_px) for ln in txt.split("\n")), default=0)
            req = min(max_col_w * (c1 - c0), max_lw + 2 * pad_x)
            cur = sum(col_widths[c0:c1])
            if req > cur:
                extra = req - cur
                per, rem = divmod(extra, c1 - c0)
                for idx in range(c0, c1):
                    col_widths[idx] += per + (1 if (idx - c0) < rem else 0)

    wrapped: list[list[str]] = []
    row_heights = [line_h + 2 * pad_y for _ in range(n_rows)]
    row_max_lines = [1 for _ in range(n_rows)]
    for cell, txt in zip(parsed.cells, cell_texts, strict=True):
        c0, c1 = cell.col, min(n_cols, cell.col + cell.colspan)
        lines = _fast_wrap_lines(txt, sum(col_widths[c0:c1]) - 2 * pad_x, char_px)
        wrapped.append(lines)
        req_h = len(lines) * line_h + max(0, len(lines) - 1) * line_gap + 2 * pad_y
        if cell.rowspan == 1 and cell.row < n_rows:
            row_heights[cell.row] = max(row_heights[cell.row], req_h)
            row_max_lines[cell.row] = max(row_max_lines[cell.row], len(lines))

    for i, cell in enumerate(parsed.cells):
        if cell.rowspan > 1:
            r0, r1 = cell.row, min(n_rows, cell.row + cell.rowspan)
            if r1 <= r0:
                continue
            lines = wrapped[i]
            req_h = len(lines) * line_h + max(0, len(lines) - 1) * line_gap + 2 * pad_y
            cur = sum(row_heights[r0:r1])
            if req_h > cur:
                extra = req_h - cur
                per, rem = divmod(extra, r1 - r0)
                for r_idx in range(r0, r1):
                    row_heights[r_idx] += per + (1 if (r_idx - r0) < rem else 0)

    return col_widths, row_heights, wrapped, row_max_lines


def _render_parsed_table(
    parsed: ParsedHtmlTable,
    *,
    target_size: tuple[int, int] | None = None,
    draw_subtle_grid: bool = True,
) -> _RenderedTableLayout:
    assert np is not None
    char_px, pad_x, pad_y, line_h, line_gap = 5.6, 5, 2, 10, 2
    cell_texts = [_format_cell_text_for_render(c.text) for c in parsed.cells]
    col_widths, row_heights, wrapped, row_max_lines = _compute_grid_geometry(
        parsed, cell_texts, char_px=char_px, pad_x=pad_x, pad_y=pad_y, line_h=line_h, line_gap=line_gap
    )

    x_off = [0]
    for w in col_widths:
        x_off.append(x_off[-1] + w)
    y_off = [0]
    for h in row_heights:
        y_off.append(y_off[-1] + h)
    grid_w, grid_h = max(1, x_off[-1]), max(1, y_off[-1])
    nat_aspect = float(grid_w) / float(grid_h)

    if target_size is not None:
        canvas_w, canvas_h = max(16, int(target_size[0])), max(16, int(target_size[1]))
    else:
        sc = min(1.0, 360.0 / float(max(grid_w, grid_h)))
        canvas_w, canvas_h = max(16, int(round(grid_w * sc))), max(16, int(round(grid_h * sc)))

    sx, sy = float(canvas_w) / float(grid_w), float(canvas_h) / float(grid_h)
    text_img = Image.new("L", (canvas_w, canvas_h), 255)
    tdraw = ImageDraw.Draw(text_img)

    row_bands_norm: list[tuple[float, float]] = []
    for r in range(parsed.n_rows):
        ry0, ry1 = y_off[r], y_off[r + 1]
        nl = max(1, row_max_lines[r])
        step_h = max(1.0, float(ry1 - ry0 - 2 * pad_y)) / float(nl)
        for li in range(nl):
            b0 = float(np.clip((ry0 + pad_y + li * step_h + 0.12 * step_h) / float(grid_h), 0.0, 1.0))
            b1 = float(np.clip(max(b0 + 1e-4, (ry0 + pad_y + (li + 1) * step_h - 0.12 * step_h) / float(grid_h)), 0.0, 1.0))
            row_bands_norm.append((b0, b1))

    col_bands_norm: list[tuple[float, float]] = []
    for c in range(parsed.n_cols):
        cx0, cx1 = x_off[c], x_off[c + 1]
        b0 = float(np.clip((cx0 + min(pad_x, 0.25 * (cx1 - cx0))) / float(grid_w), 0.0, 1.0))
        b1 = float(np.clip(max(b0 + 1e-4, (cx1 - min(pad_x, 0.25 * (cx1 - cx0))) / float(grid_w)), 0.0, 1.0))
        col_bands_norm.append((b0, b1))

    x_norm = [v / float(grid_w) for v in x_off]
    y_norm = [v / float(grid_h) for v in y_off]
    cell_norm_boxes: list[tuple[float, float, float, float]] = []
    cell_present: list[bool] = []
    space_px = max(1.0, 0.55 * char_px * sx)

    for i, (cell, txt) in enumerate(zip(parsed.cells, cell_texts, strict=True)):
        c0, c1 = min(parsed.n_cols - 1, cell.col), min(parsed.n_cols, cell.col + cell.colspan)
        r0, r1 = min(parsed.n_rows - 1, cell.row), min(parsed.n_rows, cell.row + cell.rowspan)
        cell_norm_boxes.append((x_norm[c0], y_norm[r0], x_norm[c1], y_norm[r1]))
        has_txt = bool(txt.strip())
        cell_present.append(has_txt)
        if not has_txt:
            continue

        px0, px1 = int(round(x_off[c0] * sx)), int(round(x_off[c1] * sx))
        py0, py1 = int(round(y_off[r0] * sy)), int(round(y_off[r1] * sy))
        if px1 <= px0 + 1 or py1 <= py0 + 1:
            continue

        spad_x, spad_y = max(1, int(round(pad_x * sx))), max(1, int(round(pad_y * sy)))
        inner_w = max(1, (px1 - px0) - 2 * spad_x)
        lines = wrapped[i]
        s_lh, s_lg = max(2.0, line_h * sy), max(1.0, line_gap * sy)
        block_h = len(lines) * s_lh + max(0, len(lines) - 1) * s_lg
        cur_y = py0 + max(float(spad_y), 0.5 * ((py1 - py0) - block_h))

        align = cell.align
        if align == "auto":
            align = "center" if (cell.is_header or cell.colspan > 1) else ("right" if _NUMERIC_CELL_RE.match(txt) else "left")

        ink_val = 25 if cell.is_header else 45
        bar_h = max(1, int(round(s_lh * 0.62)))
        for ln in lines:
            if ln:
                lw = min(inner_w, max(2, int(round(_est_text_width_px(ln, char_px) * sx))))
                if align == "center":
                    tx = float(px0 + spad_x) + 0.5 * max(0, inner_w - lw)
                elif align == "right":
                    tx = float(max(px0 + spad_x, px1 - spad_x - lw))
                else:
                    tx = float(px0 + spad_x)
                by0 = max(py0, int(round(cur_y + 0.16 * s_lh)))
                if by0 < py1:
                    by1 = min(py1 - 1, max(by0, by0 + bar_h))
                    words = ln.split(" ")
                    if len(words) == 1 or lw <= 12:
                        bx0 = max(px0, min(px1 - 1, int(round(tx))))
                        tdraw.rectangle([bx0, by0, min(px1 - 1, max(bx0, bx0 + lw)), by1], fill=ink_val)
                    else:
                        raw_ws = [max(1.5, _est_text_width_px(wd, char_px) * sx) for wd in words if wd]
                        tot_w = sum(raw_ws) + space_px * max(0, len(raw_ws) - 1)
                        fit = min(1.0, float(inner_w) / max(tot_w, 1.0))
                        wx = tx
                        for ww in raw_ws:
                            w_sc = max(1.0, ww * fit)
                            bx0 = max(px0, int(round(wx)))
                            if bx0 < px1:
                                tdraw.rectangle([bx0, by0, min(px1 - 1, max(bx0, int(round(wx + w_sc)))), by1], fill=ink_val)
                            wx += w_sc + space_px * fit
            cur_y += s_lh + s_lg

    text_ink = np.clip((255.0 - np.asarray(text_img, dtype=np.float32)) / 255.0, 0.0, 1.0).astype(np.float32)
    if draw_subtle_grid:
        grid_img = text_img.copy()
        gdraw = ImageDraw.Draw(grid_img)
        for cell in parsed.cells:
            c0, c1 = min(parsed.n_cols - 1, cell.col), min(parsed.n_cols, cell.col + cell.colspan)
            r0, r1 = min(parsed.n_rows - 1, cell.row), min(parsed.n_rows, cell.row + cell.rowspan)
            px0, px1 = min(canvas_w - 1, max(0, int(round(x_off[c0] * sx)))), min(canvas_w - 1, max(0, int(round(x_off[c1] * sx))))
            py0, py1 = min(canvas_h - 1, max(0, int(round(y_off[r0] * sy)))), min(canvas_h - 1, max(0, int(round(y_off[r1] * sy))))
            gdraw.rectangle([px0, py0, max(px0, px1), max(py0, py1)], outline=200, width=1)
        gray_with_grid = np.asarray(grid_img, dtype=np.uint8)
    else:
        gray_with_grid = np.asarray(text_img, dtype=np.uint8)

    return _RenderedTableLayout(
        gray_with_grid=gray_with_grid,
        text_ink=text_ink,
        nat_aspect=nat_aspect,
        row_bands_norm=row_bands_norm,
        col_bands_norm=col_bands_norm,
        cell_norm_boxes=cell_norm_boxes,
        cell_text_present=cell_present,
    )


def render_html_table_grid_image(html: str, target_size: tuple[int, int]) -> Any:
    """Render an HTML ``<table>`` (``colspan``/``rowspan`` aware) into a grayscale ``uint8`` image."""
    assert np is not None
    tw, th = max(1, int(target_size[0])), max(1, int(target_size[1]))
    parsed = parse_html_table(html)
    if parsed is None:
        return np.full((th, tw), 255, dtype=np.uint8)
    return _render_parsed_table(parsed, target_size=(tw, th), draw_subtle_grid=True).gray_with_grid


# ---------------------------------------------------------------------------
# Fast Pure-NumPy Crop Ink Extraction & Ruling-Line Stripping
# ---------------------------------------------------------------------------


@dataclass
class _ExtractedCropView:
    text_ink: Any
    row_bands: list[tuple[int, int]]
    col_bands: list[tuple[int, int]]
    row_bands_norm: list[tuple[float, float]]
    col_bands_norm: list[tuple[float, float]]
    aspect: float
    ruling_style: Literal["full_grid", "three_line", "borderless"]
    has_ink: bool


def _otsu_threshold_u8(dark_u8: Any) -> float:
    assert np is not None
    hist = np.bincount(dark_u8.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 0.5
    bins = np.arange(256, dtype=np.float64)
    w_bg = np.cumsum(hist)
    w_fg = total - w_bg
    sum_total = float(np.dot(hist, bins))
    sum_bg = np.cumsum(hist * bins)
    valid = (w_bg > 0) & (w_fg > 0)
    if not np.any(valid):
        return 0.5
    m_bg = np.zeros(256, dtype=np.float64)
    m_fg = np.zeros(256, dtype=np.float64)
    m_bg[valid] = sum_bg[valid] / w_bg[valid]
    m_fg[valid] = (sum_total - sum_bg[valid]) / w_fg[valid]
    return float(np.argmax(w_bg * w_fg * (m_bg - m_fg) ** 2)) / 255.0


def _to_red_suppressed_gray(img: Image.Image) -> Any:
    assert np is not None
    if img.mode == "L":
        return np.asarray(img, dtype=np.float32)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        rgb = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba).convert("RGB")
    else:
        rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    is_red = ((r - np.maximum(g, b)) > 28.0) & (r > 90.0)
    return np.where(is_red, 0.85 * r + 0.15 * g, luma).astype(np.float32)


def _estimate_paper_bg_fast(gray: Any, global_p92: float) -> Any:
    assert np is not None
    h, w = gray.shape
    if h < 48 or w < 48:
        return max(global_p92, 32.0)
    gh, gw = min(4, max(2, h // 48)), min(4, max(2, w // 48))
    ys, xs = np.linspace(0, h, gh + 1, dtype=int), np.linspace(0, w, gw + 1, dtype=int)
    patch = np.empty((gh, gw), dtype=np.float32)
    for gy in range(gh):
        for gx in range(gw):
            blk = gray[int(ys[gy]) : int(ys[gy + 1]) : 2, int(xs[gx]) : int(xs[gx + 1]) : 2]
            patch[gy, gx] = float(np.percentile(blk, 88)) if blk.size else global_p92
    if float(patch.max() - patch.min()) < 18.0:
        return max(global_p92, 32.0)
    surf = Image.fromarray(patch, mode="F").resize((w, h), Image.Resampling.BILINEAR)
    return np.maximum(np.asarray(surf, dtype=np.float32), 32.0)


def _count_rule_bands(occ: Any, *, thresh: float, max_gap: int = 2) -> int:
    assert np is not None
    idx = np.nonzero(occ >= thresh)[0]
    if idx.size == 0:
        return 0
    bands, prev = 1, int(idx[0])
    for cur in idx[1:]:
        ci = int(cur)
        if ci - prev > max_gap + 1:
            bands += 1
        prev = ci
    return bands


def _thin_rule_mask_1d(flags: Any, *, max_thick: int = 4) -> Any:
    assert np is not None
    out = np.zeros(int(flags.shape[0]), dtype=bool)
    idx = np.nonzero(flags)[0]
    if idx.size == 0:
        return out
    start = prev = int(idx[0])
    for cur in idx[1:]:
        ci = int(cur)
        if ci > prev + 1:
            if prev - start + 1 <= max_thick:
                out[start : prev + 1] = True
            start = ci
        prev = ci
    if prev - start + 1 <= max_thick:
        out[start : prev + 1] = True
    return out


def _strip_ruling_lines_fast(ink: Any) -> tuple[Any, Literal["full_grid", "three_line", "borderless"]]:
    assert np is not None
    h, w = ink.shape
    mask = ink >= 0.18
    if int(mask.sum()) < 20 or h < 12 or w < 12:
        return ink, "borderless"

    rocc, cocc = mask.mean(axis=1), mask.mean(axis=0)
    r_trans = np.sum(mask[:, 1:] != mask[:, :-1], axis=1)
    c_trans = np.sum(mask[1:, :] != mask[:-1, :], axis=0)

    h_raw = (rocc > 0.56) & (r_trans <= max(14, int(0.05 * w)))
    v_raw = (cocc > 0.56) & (c_trans <= max(14, int(0.05 * h)))
    h_glob = _thin_rule_mask_1d(h_raw, max_thick=4)
    v_glob = _thin_rule_mask_1d(v_raw, max_thick=4)

    h_cnt = _count_rule_bands(h_glob.astype(np.float32), thresh=0.5)
    v_cnt = _count_rule_bands(v_glob.astype(np.float32), thresh=0.5)
    ruling_style: Literal["full_grid", "three_line", "borderless"] = (
        "full_grid" if v_cnt >= 2 else ("three_line" if h_cnt >= 2 else "borderless")
    )

    strip = np.zeros_like(mask)
    if np.any(h_glob):
        strip[h_glob, :] = True
        if h > 2:
            strip[1:, :] |= h_glob[:-1, None] & mask[1:, :] & (rocc[1:, None] >= 0.35) & ~h_raw[1:, None]
            strip[:-1, :] |= h_glob[1:, None] & mask[:-1, :] & (rocc[:-1, None] >= 0.35) & ~h_raw[:-1, None]
    if np.any(v_glob):
        strip[:, v_glob] = True
        if w > 2:
            strip[:, 1:] |= v_glob[None, :-1] & mask[:, 1:] & (cocc[None, 1:] >= 0.35) & ~v_raw[None, 1:]
            strip[:, :-1] |= v_glob[None, 1:] & mask[:, :-1] & (cocc[None, :-1] >= 0.35) & ~v_raw[None, :-1]

    cand_h = np.nonzero((rocc > 0.18) & ~h_glob & (r_trans <= max(12, int(0.05 * w))))[0]
    len_h = max(20, min(52, int(round(0.14 * w))))
    if cand_h.size > 0 and w > len_h + 4:
        sub = mask[cand_h, :].astype(np.int16)
        cs_h = np.cumsum(np.pad(sub, ((0, 0), (1, 0)), mode="constant"), axis=1)
        h_seed = (cs_h[:, len_h:] - cs_h[:, :-len_h]) >= int(round(0.92 * len_h))
        if np.any(h_seed):
            x_idx = np.arange(w)
            right = np.minimum(h_seed.shape[1] - 1, x_idx)
            left = np.maximum(0, x_idx - len_h + 1)
            cs_s = np.cumsum(np.pad(h_seed.astype(np.int16), ((0, 0), (1, 0)), mode="constant"), axis=1)
            h_line = (cs_s[:, right + 1] - cs_s[:, left]) > 0
            v_thick = np.zeros_like(sub)
            for row_i, y_pos in enumerate(cand_h):
                v_thick[row_i] = mask[max(0, int(y_pos) - 2) : min(h, int(y_pos) + 3), :].sum(axis=0)
            strip[cand_h, :] |= h_line & mask[cand_h, :] & (v_thick <= 4)

    if not np.any(strip):
        return ink, ruling_style
    out = np.where(strip, 0.0, ink).astype(np.float32)
    return (ink, ruling_style) if int((out >= 0.18).sum()) < 16 else (out, ruling_style)


def _contiguous_runs(active: Any, *, min_gap: int, min_len: int) -> list[tuple[int, int]]:
    assert np is not None
    idx = np.nonzero(active)[0]
    if idx.size == 0:
        return []
    segs: list[tuple[int, int]] = []
    start = prev = int(idx[0])
    for cur in idx[1:]:
        ci = int(cur)
        if ci - prev > min_gap + 1:
            if prev - start + 1 >= min_len:
                segs.append((start, prev + 1))
            start = ci
        prev = ci
    if prev - start + 1 >= min_len:
        segs.append((start, prev + 1))
    return segs


def _split_row_bands_at_valleys(
    bands: list[tuple[int, int]],
    prof: Any,
    *,
    min_line_h: int = 3,
    valley_ratio: float = 0.45,
) -> list[tuple[int, int]]:
    assert np is not None
    if not bands:
        return bands
    heights = [b - a for a, b in bands]
    med_h = float(np.median(heights))
    split_thresh = 11 if (len(bands) <= 4 and max(heights) >= 30) else max(12, int(round(1.85 * max(med_h, 5.0))))
    out: list[tuple[int, int]] = []
    for a0, b0 in bands:
        stack = [(a0, b0)]
        res: list[tuple[int, int]] = []
        while stack:
            a, b = stack.pop()
            span = b - a
            if span < split_thresh:
                res.append((a, b))
                continue
            sp = prof[a:b]
            best_v: int | None = None
            best_depth = 0.0
            for k in range(min_line_h, span - min_line_h):
                if sp[k] <= sp[k - 1] and sp[k] <= sp[k + 1]:
                    ref_v = min(float(sp[max(0, k - 8) : k].max()), float(sp[k + 1 : min(span, k + 9)].max()))
                    if ref_v > 1e-4 and sp[k] <= valley_ratio * ref_v and (ref_v - float(sp[k])) > best_depth:
                        best_depth = ref_v - float(sp[k])
                        best_v = a + k
            if best_v is not None:
                stack.append((best_v + 1, b))
                stack.append((a, best_v))
            else:
                res.append((a, b))
        res.sort()
        out.extend(res)
    return out


def _segment_bands_fast(text_ink: Any) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    assert np is not None
    h, w = text_ink.shape
    if h < 6 or w < 6 or float(text_ink.max()) < 0.05:
        return [(0, max(1, h))], [(0, max(1, w))]

    rp = text_ink.mean(axis=1)
    p = np.pad(rp, (1, 1), mode="edge")
    rps = 0.15 * p[:-2] + 0.70 * p[1:-1] + 0.15 * p[2:]
    nz = rps[rps > 0]
    r_th = max(0.008, 0.14 * float(np.percentile(nz, 85))) if nz.size > 0 else 0.008
    raw_r = _contiguous_runs(rps >= r_th, min_gap=0, min_len=2)
    med_rh = float(np.median([b - a for a, b in raw_r])) if raw_r else 8.0
    row_bands = _contiguous_runs(
        rps >= r_th,
        min_gap=0 if med_rh < 10.0 else 1,
        min_len=max(2, int(round(0.28 * min(med_rh, 16.0)))),
    )
    row_bands = _split_row_bands_at_valleys(row_bands, rp, min_line_h=3, valley_ratio=0.45) or [(0, h)]

    med_rh = float(np.median([b - a for a, b in row_bands])) if row_bands else 8.0
    min_cl = max(3, int(round(0.42 * min(med_rh, 14.0))))
    if len(row_bands) >= 3:
        occ = np.zeros((len(row_bands), w), dtype=np.float32)
        rad = max(1, min(3, int(round(0.18 * min(med_rh, 14.0)))))
        kw = 2 * rad + 1
        for idx, (y0, y1) in enumerate(row_bands):
            b_bin = (text_ink[y0:y1, :] >= 0.15).any(axis=0).astype(np.float32)
            cs = np.cumsum(np.pad(b_bin, (rad + 1, rad), mode="constant"))
            occ[idx, :] = ((cs[kw:] - cs[:-kw]) > 0).astype(np.float32)[:w]
        col_frac = occ.mean(axis=0)
        cp = (text_ink >= 0.15).mean(axis=0)
        comb = np.clip(
            0.65 * (col_frac / max(float(np.percentile(col_frac, 90)), 1e-4))
            + 0.35 * (cp / max(float(np.percentile(cp, 90)), 1e-4)),
            0.0,
            1.5,
        )
        nz_c = comb[comb > 0]
        g_th = max(0.16, 0.22 * float(np.percentile(nz_c, 80))) if nz_c.size > 0 else 0.16
        col_bands = _contiguous_runs(comb > g_th, min_gap=max(1, min(4, int(round(0.24 * min(med_rh, 14.0))))), min_len=min_cl)
    else:
        cp = (text_ink >= 0.15).mean(axis=0)
        col_bands = _contiguous_runs(cp > 0.03, min_gap=max(1, min(4, int(round(0.24 * min(med_rh, 14.0))))), min_len=min_cl)
    return row_bands, col_bands or [(0, w)]


def _extract_crop_view(crop_img: Image.Image, *, max_work_dim: int = 320) -> _ExtractedCropView:
    assert np is not None
    w, h = crop_img.size
    if w <= 2 or h <= 2:
        return _ExtractedCropView(np.zeros((16, 16), dtype=np.float32), [], [], [], [], 1.0, "borderless", False)

    work = crop_img
    if max(w, h) > max_work_dim:
        sc = max_work_dim / float(max(w, h))
        work = crop_img.resize((max(16, int(round(w * sc))), max(16, int(round(h * sc)))), Image.Resampling.BILINEAR)

    gray = _to_red_suppressed_gray(work)
    gs = gray[::2, ::2] if gray.size > 20000 else gray
    p92, med = float(np.percentile(gs, 92)), float(np.median(gs))
    if med < 90.0 and p92 < 125.0:
        gray = 255.0 - gray
        p92 = float(np.percentile(gray[::2, ::2] if gray.size > 20000 else gray, 92))

    bg = _estimate_paper_bg_fast(gray, p92)
    dark = np.clip((bg - gray) / bg, 0.0, 1.0)
    max_dark = float(dark.max())
    if max_dark < 0.08:
        return _ExtractedCropView(np.zeros((16, 16), dtype=np.float32), [], [], [], [], float(w) / float(h), "borderless", False)

    t_otsu = _otsu_threshold_u8(np.clip(dark * 255.0, 0.0, 255.0).astype(np.uint8))
    ds = dark[::2, ::2] if dark.size > 20000 else dark
    p70, p75 = float(np.percentile(ds, 70)), float(np.percentile(ds, 75))
    bg_s = ds[ds <= p75 + 1e-6]
    bg_std = float(np.std(bg_s)) if bg_s.size > 0 else 0.02
    thresh = float(np.clip(max(t_otsu * 0.85, p70 + 3.5 * max(bg_std, 0.015), 0.14), 0.14, min(0.55, max_dark * 0.85)))

    mask = dark >= thresh
    if int(mask.sum()) < 4:
        thresh = max(0.08, max_dark * 0.45)
        mask = dark >= thresh
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return _ExtractedCropView(np.zeros((16, 16), dtype=np.float32), [], [], [], [], float(w) / float(h), "borderless", False)

    cd = dark[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    floor = thresh * 0.45
    ink = np.where(cd >= thresh * 0.65, np.clip((cd - floor) / max(1.0 - floor, 1e-3), 0.0, 1.0), 0.0).astype(np.float32)

    stripped, ruling_style = _strip_ruling_lines_fast(ink)
    ys2, xs2 = np.nonzero(stripped >= 0.16)
    if ys2.size > 0:
        stripped = stripped[int(ys2.min()) : int(ys2.max()) + 1, int(xs2.min()) : int(xs2.max()) + 1]

    row_bands, col_bands = _segment_bands_fast(stripped)
    if row_bands and col_bands:
        by0, by1, bx0, bx1 = row_bands[0][0], row_bands[-1][1], col_bands[0][0], col_bands[-1][1]
        if by1 > by0 + 2 and bx1 > bx0 + 2:
            stripped = stripped[by0:by1, bx0:bx1]
            row_bands = [(a - by0, b - by0) for a, b in row_bands]
            col_bands = [(a - bx0, b - bx0) for a, b in col_bands]

    ih, iw = stripped.shape
    return _ExtractedCropView(
        text_ink=stripped,
        row_bands=row_bands,
        col_bands=col_bands,
        row_bands_norm=[(a / float(max(1, ih)), b / float(max(1, ih))) for a, b in row_bands],
        col_bands_norm=[(a / float(max(1, iw)), b / float(max(1, iw))) for a, b in col_bands],
        aspect=float(iw) / float(max(1, ih)),
        ruling_style=ruling_style,
        has_ink=True,
    )


# ---------------------------------------------------------------------------
# Profile Correlation, 1D DP Band F1 & Cell Ink-Occupancy Scoring
# ---------------------------------------------------------------------------


def _resample_1d(vec: Any, target_len: int) -> Any:
    assert np is not None
    n = int(vec.shape[0])
    if n == 0:
        return np.zeros(target_len, dtype=np.float32)
    if n == target_len:
        return vec.astype(np.float32, copy=False)
    return np.interp(np.linspace(0.0, 1.0, target_len, dtype=np.float32), np.linspace(0.0, 1.0, n, dtype=np.float32), vec).astype(np.float32)


def _smooth_1d(vec: Any, passes: int = 2) -> Any:
    assert np is not None
    out = vec.astype(np.float32, copy=True)
    if out.size < 3:
        return out
    for _ in range(passes):
        p = np.pad(out, (1, 1), mode="edge")
        out = 0.25 * p[:-2] + 0.50 * p[1:-1] + 0.25 * p[2:]
    return out


def _pearson_01(a: Any, b: Any) -> float:
    assert np is not None
    if a.size == 0 or b.size == 0:
        return 0.0
    af, bf = a.astype(np.float64), b.astype(np.float64)
    if float(np.std(af)) < 1e-7 or float(np.std(bf)) < 1e-7:
        na, nb = float(np.linalg.norm(af)), float(np.linalg.norm(bf))
        if na < 1e-7 and nb < 1e-7:
            return 1.0
        return 0.0 if (na < 1e-7 or nb < 1e-7) else float(np.clip(np.dot(af, bf) / (na * nb), 0.0, 1.0))
    am, bm = af - af.mean(), bf - bf.mean()
    return float(np.clip(np.dot(am, bm) / (np.linalg.norm(am) * np.linalg.norm(bm) + 1e-12), 0.0, 1.0))


def _shift_tolerant_pearson_01(a: Any, b: Any, max_lag: int = 3) -> float:
    best = _pearson_01(a, b)
    n = int(a.shape[0])
    if max_lag <= 0 or n < 2 * max_lag + 8:
        return best
    for lag in range(1, max_lag + 1):
        best = max(best, _pearson_01(a[lag:], b[:-lag]), _pearson_01(a[:-lag], b[lag:]))
    return best


def _cosine_01(a: Any, b: Any) -> float:
    assert np is not None
    af, bf = a.astype(np.float64), b.astype(np.float64)
    na, nb = float(np.linalg.norm(af)), float(np.linalg.norm(bf))
    if na < 1e-8 and nb < 1e-8:
        return 1.0
    return 0.0 if (na < 1e-8 or nb < 1e-8) else float(np.clip(np.dot(af, bf) / (na * nb), 0.0, 1.0))


def _band_alignment_f1_with_matches(
    bands_a: Sequence[tuple[float, float]],
    bands_b: Sequence[tuple[float, float]],
) -> tuple[float, list[tuple[int, int, float]]]:
    assert np is not None
    m, n = len(bands_a), len(bands_b)
    if m == 0 and n == 0:
        return 1.0, []
    if m == 0 or n == 0:
        return 0.0, []
    pitch = 1.0 / float(max(m, n, 1))
    a_arr = np.asarray(bands_a, dtype=np.float64)
    b_arr = np.asarray(bands_b, dtype=np.float64)
    a0, a1 = a_arr[:, 0:1], a_arr[:, 1:2]
    b0, b1 = b_arr[None, :, 0], b_arr[None, :, 1]
    inter = np.maximum(0.0, np.minimum(a1, b1) - np.maximum(a0, b0))
    union = np.maximum(a1, b1) - np.minimum(a0, b0)
    iou = inter / (union + 1e-8)
    dist = np.abs(0.5 * (a0 + a1) - 0.5 * (b0 + b1))
    wa, wb = np.maximum(1e-4, a1 - a0), np.maximum(1e-4, b1 - b0)
    csim = np.exp(-((dist / np.maximum(0.35 * pitch, 0.25 * (wa + wb))) ** 2))
    sim = np.where(iou > 0.0, 0.70 * iou + 0.30 * csim, np.where(dist > np.maximum(1.05 * pitch, 0.65 * (wa + wb)), 0.0, 0.40 * csim))

    dp = np.zeros((m + 1, n + 1), dtype=np.float64)
    choice = np.zeros((m + 1, n + 1), dtype=np.int8)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            vm, vo, vr = dp[i - 1, j - 1] + sim[i - 1, j - 1], dp[i - 1, j], dp[i, j - 1]
            if vm >= vo and vm >= vr:
                dp[i, j], choice[i, j] = vm, 1
            elif vo >= vr:
                dp[i, j], choice[i, j] = vo, 2
            else:
                dp[i, j], choice[i, j] = vr, 3

    matches: list[tuple[int, int, float]] = []
    i, j = m, n
    while i > 0 and j > 0:
        ch = int(choice[i, j])
        if ch == 1:
            if sim[i - 1, j - 1] > 0.08:
                matches.append((i - 1, j - 1, float(sim[i - 1, j - 1])))
            i -= 1
            j -= 1
        elif ch == 2:
            i -= 1
        else:
            j -= 1
    matches.reverse()
    matched = float(dp[m, n])
    prec, rec = matched / float(n), matched / float(m)
    return float(np.clip((2.0 * prec * rec) / (prec + rec + 1e-8), 0.0, 1.0)), matches


def _integral_image(arr: Any) -> Any:
    assert np is not None
    h, w = arr.shape
    sat = np.zeros((h + 1, w + 1), dtype=np.float64)
    np.cumsum(arr, axis=0, out=sat[1:, 1:])
    np.cumsum(sat[1:, 1:], axis=1, out=sat[1:, 1:])
    return sat


def _box_means_from_sat(sat: Any, y0: Any, y1: Any, x0: Any, x1: Any) -> Any:
    assert np is not None
    sums = sat[y1, x1] - sat[y0, x1] - sat[y1, x0] + sat[y0, x0]
    areas = np.maximum(1.0, (y1 - y0).astype(np.float64) * (x1 - x0).astype(np.float64))
    return sums / areas


def _per_row_col_occupancy_profile(ink: Any, row_bands: Sequence[tuple[int, int]]) -> Any:
    assert np is not None
    w = ink.shape[1]
    if not row_bands or w == 0:
        return (ink >= 0.14).mean(axis=0).astype(np.float32)
    acc = np.zeros(w, dtype=np.float32)
    for y0, y1 in row_bands:
        if y1 > y0:
            acc += (ink[y0:y1, :] >= 0.14).any(axis=0).astype(np.float32)
    return acc / float(len(row_bands))


def _downsample_grid_2d(ink: Any, grid_h: int, grid_w: int) -> Any:
    assert np is not None
    h, w = ink.shape
    ys, xs = np.linspace(0, h, grid_h + 1, dtype=int), np.linspace(0, w, grid_w + 1, dtype=int)
    out = np.zeros((grid_h, grid_w), dtype=np.float32)
    for r in range(grid_h):
        y0, y1 = int(ys[r]), min(h, max(int(ys[r]) + 1, int(ys[r + 1])))
        for c in range(grid_w):
            x0, x1 = int(xs[c]), min(w, max(int(xs[c]) + 1, int(xs[c + 1])))
            if y1 > y0 and x1 > x0:
                out[r, c] = float(ink[y0:y1, x0:x1].mean())
    return out


def _count_ratio_sim(a: int, b: int) -> float:
    if a <= 0 and b <= 0:
        return 1.0
    return 0.0 if (a <= 0 or b <= 0) else float(min(a, b)) / float(max(a, b))


def _bands_to_partition_bounds(bands: Sequence[tuple[int, int]], total_len: int) -> list[tuple[int, int]]:
    if not bands:
        return [(0, max(1, total_len))]
    mids = [0]
    for idx in range(len(bands) - 1):
        mid = (bands[idx][1] + bands[idx + 1][0]) // 2
        mids.append(max(mids[-1] + 1, min(total_len - 1, mid)))
    mids.append(max(mids[-1] + 1, total_len))
    return [(mids[k], mids[k + 1]) for k in range(len(mids) - 1)]


def _cell_feature_vector(patch: Any, total_ink: float) -> Any:
    assert np is not None
    if patch.size == 0:
        return np.zeros(6, dtype=np.float64)
    rel_mass = float(patch.sum()) / max(total_ink, 1e-6)
    pw = patch.shape[1]
    if pw >= 3:
        t1, t2 = max(1, pw // 3), max(max(1, pw // 3) + 1, (2 * pw) // 3)
        l_fill, c_fill, r_fill = float(patch[:, :t1].mean()), float(patch[:, t1:t2].mean()), float(patch[:, t2:].mean())
    else:
        l_fill = c_fill = r_fill = float(patch.mean())
    max_sub = max(l_fill, c_fill, r_fill, 1e-6)
    ink_cols = np.nonzero((patch >= 0.16).any(axis=0))[0]
    span_ratio = float(ink_cols[-1] - ink_cols[0] + 1) / float(max(1, pw)) if ink_cols.size > 0 else 0.0
    active = 1.0 if float((patch >= 0.16).mean()) >= 0.025 else 0.0
    return np.array(
        [
            rel_mass * 32.0,
            0.32 * (l_fill / max_sub) * active,
            0.32 * (c_fill / max_sub) * active,
            0.32 * (r_fill / max_sub) * active,
            0.38 * span_ratio * active,
            0.22 * active,
        ],
        dtype=np.float64,
    )


def _compute_grid_cell_occupancy_iou(
    orig_ink: Any,
    orig_rb: Sequence[tuple[int, int]],
    orig_cb: Sequence[tuple[int, int]],
    ren_ink: Any,
    ren_rb: Sequence[tuple[int, int]],
    ren_cb: Sequence[tuple[int, int]],
    row_matches: Sequence[tuple[int, int, float]],
    col_matches: Sequence[tuple[int, int, float]],
) -> float:
    assert np is not None
    if not orig_rb or not orig_cb or not ren_rb or not ren_cb:
        return 0.0
    oh, ow = orig_ink.shape
    rh, rw = ren_ink.shape
    o_rp, o_cp = _bands_to_partition_bounds(orig_rb, oh), _bands_to_partition_bounds(orig_cb, ow)
    r_rp, r_cp = _bands_to_partition_bounds(ren_rb, rh), _bands_to_partition_bounds(ren_cb, rw)
    o_tot, r_tot = max(float(orig_ink.sum()), 1e-6), max(float(ren_ink.sum()), 1e-6)

    inter_sp = union_sp = 0.0
    for oy0, oy1 in o_rp:
        ry0 = max(0, min(rh - 1, int(round((oy0 / float(max(1, oh))) * rh))))
        ry1 = max(ry0 + 1, min(rh, int(round((oy1 / float(max(1, oh))) * rh))))
        for ox0, ox1 in o_cp:
            rx0 = max(0, min(rw - 1, int(round((ox0 / float(max(1, ow))) * rw))))
            rx1 = max(rx0 + 1, min(rw, int(round((ox1 / float(max(1, ow))) * rw))))
            vo = _cell_feature_vector(orig_ink[oy0:oy1, ox0:ox1], o_tot)
            vr = _cell_feature_vector(ren_ink[ry0:ry1, rx0:rx1], r_tot)
            inter_sp += float(np.sum(np.minimum(vo, vr)))
            union_sp += float(np.sum(np.maximum(vo, vr)))
    spatial_iou = inter_sp / max(union_sp, 1e-8)

    r_map = {ri: rj for ri, rj, _ in row_matches}
    c_map = {ci: cj for ci, cj, _ in col_matches}
    matched_r, matched_c = {rj for _, rj, _ in row_matches}, {cj for _, cj, _ in col_matches}
    inter_al = union_al = 0.0
    for ri, (oy0, oy1) in enumerate(o_rp):
        rj = r_map.get(ri)
        for ci, (ox0, ox1) in enumerate(o_cp):
            vo = _cell_feature_vector(orig_ink[oy0:oy1, ox0:ox1], o_tot)
            cj = c_map.get(ci)
            if rj is not None and cj is not None:
                ry0, ry1 = r_rp[rj]
                rx0, rx1 = r_cp[cj]
                vr = _cell_feature_vector(ren_ink[ry0:ry1, rx0:rx1], r_tot)
            else:
                vr = np.zeros_like(vo)
            inter_al += float(np.sum(np.minimum(vo, vr)))
            union_al += float(np.sum(np.maximum(vo, vr)))

    for rj, (ry0, ry1) in enumerate(r_rp):
        for cj, (rx0, rx1) in enumerate(r_cp):
            if rj in matched_r and cj in matched_c:
                continue
            union_al += float(np.sum(_cell_feature_vector(ren_ink[ry0:ry1, rx0:rx1], r_tot)))

    aligned_iou = inter_al / max(union_al, 1e-8)
    return float(np.clip(0.55 * aligned_iou + 0.45 * spatial_iou, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Public Render-Back + VisualTableTopology Scorers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TableTopologyMetrics:
    """Zero-GT VisualTableTopology verification metrics."""

    topology_score: float
    hybrid_table_r_vis: float
    row_band_f1: float
    col_band_f1: float
    grid_cell_occupancy_iou: float
    markup_grid_consistency: float
    col_collapse: bool
    span_balance_ok: bool


def _empty_score_dict(
    crop: _ExtractedCropView | None,
    parsed: ParsedHtmlTable | None,
    t0: float,
) -> dict[str, Any]:
    return {
        "has_ink": bool(crop.has_ink) if crop is not None else False,
        "visual_align_score": 0.0,
        "row_proj_corr": 0.0,
        "col_proj_corr": 0.0,
        "cell_occ_corr": 0.0,
        "aspect_consistency": 0.0,
        "row_band_f1": 0.0,
        "col_band_f1": 0.0,
        "cell_binary_f1": 0.0,
        "cell_mass_corr": 0.0,
        "grid_2d_corr": 0.0,
        "struct_factor": 0.0,
        "topology_score": 0.0,
        "hybrid_table_r_vis": 0.0,
        "col_collapse": False,
        "span_balance_ok": False,
        "n_rows_html": parsed.n_rows if parsed else 0,
        "n_cols_html": parsed.n_cols if parsed else 0,
        "n_rows_vis": len(crop.row_bands) if crop is not None else 0,
        "n_cols_vis": len(crop.col_bands) if crop is not None else 0,
        "has_span": bool(parsed.has_span) if parsed else False,
        "is_ragged": bool(parsed.is_ragged) if parsed else False,
        "span_overlap": bool(parsed.span_overlap) if parsed else False,
        "ruling_style": crop.ruling_style if crop is not None else "borderless",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def _score_candidate_against_crop(crop: _ExtractedCropView, html: str, *, t0: float) -> dict[str, Any]:
    assert np is not None
    parsed = parse_html_table(html)
    if parsed is None or not crop.has_ink:
        return _empty_score_dict(crop, parsed, t0)

    ch_px, cw_px = crop.text_ink.shape
    layout = _render_parsed_table(parsed, target_size=(max(48, cw_px), max(32, ch_px)), draw_subtle_grid=False)
    ren_ink_full = layout.text_ink
    rh_full, rw_full = ren_ink_full.shape
    rys, rxs = np.nonzero(ren_ink_full >= 0.14)
    if rys.size == 0:
        return _empty_score_dict(crop, parsed, t0)

    ry0_t, ry1_t, rx0_t, rx1_t = int(rys.min()), int(rys.max()) + 1, int(rxs.min()), int(rxs.max()) + 1
    ren_ink = ren_ink_full[ry0_t:ry1_t, rx0_t:rx1_t]
    rh, rw = ren_ink.shape
    ren_row_norm, ren_col_norm = layout.row_bands_norm, layout.col_bands_norm
    ren_row_px = [(max(0, min(rh - 1, int(round(a * rh)))), max(1, min(rh, int(round(b * rh))))) for a, b in ren_row_norm]
    ren_col_px = [(max(0, min(rw - 1, int(round(a * rw)))), max(1, min(rw, int(round(b * rw))))) for a, b in ren_col_norm]

    # 1. Row-projection correlation + DP row-band F1
    h_eval = min(144, max(48, ch_px))
    rp_crop = _smooth_1d(_resample_1d(crop.text_ink.mean(axis=1), h_eval), passes=1)
    rp_ren = _smooth_1d(_resample_1d(ren_ink.mean(axis=1), h_eval), passes=1)
    row_prof_p = _shift_tolerant_pearson_01(rp_crop, rp_ren, max_lag=3)
    row_band_f1, row_matches = _band_alignment_f1_with_matches(crop.row_bands_norm, ren_row_norm)
    row_cnt_sim = max(_count_ratio_sim(len(crop.row_bands), len(ren_row_norm)), _count_ratio_sim(len(crop.row_bands), parsed.n_rows))
    row_proj_corr = float(np.clip(0.30 * row_prof_p + 0.35 * row_band_f1 + 0.35 * row_cnt_sim, 0.0, 1.0))

    # 2. Column-projection correlation + DP col-band F1
    w_eval = min(144, max(48, cw_px))
    cp_crop = _smooth_1d(_resample_1d(crop.text_ink.mean(axis=0), w_eval), passes=2)
    cp_ren = _smooth_1d(_resample_1d(ren_ink.mean(axis=0), w_eval), passes=2)
    co_crop = _smooth_1d(_resample_1d(_per_row_col_occupancy_profile(crop.text_ink, crop.row_bands), w_eval), passes=2)
    co_ren = _smooth_1d(_resample_1d(_per_row_col_occupancy_profile(ren_ink, ren_row_px), w_eval), passes=2)
    col_prof_p = 0.50 * _shift_tolerant_pearson_01(cp_crop, cp_ren, max_lag=2) + 0.50 * _shift_tolerant_pearson_01(co_crop, co_ren, max_lag=2)
    col_band_f1, col_matches = _band_alignment_f1_with_matches(crop.col_bands_norm, ren_col_norm)
    col_cnt_sim = _count_ratio_sim(len(crop.col_bands), parsed.n_cols)
    col_proj_corr = float(np.clip(0.40 * col_prof_p + 0.30 * col_band_f1 + 0.30 * col_cnt_sim, 0.0, 1.0))

    # 3. Cell ink-occupancy correlation
    tx0, tx1 = rx0_t / float(max(1, rw_full)), rx1_t / float(max(1, rw_full))
    ty0, ty1 = ry0_t / float(max(1, rh_full)), ry1_t / float(max(1, rh_full))
    tw_sp, th_sp = max(1e-4, tx1 - tx0), max(1e-4, ty1 - ty0)
    boxes = np.asarray(layout.cell_norm_boxes, dtype=np.float64)
    ux0, uy0 = np.clip((boxes[:, 0] - tx0) / tw_sp, 0.0, 1.0), np.clip((boxes[:, 1] - ty0) / th_sp, 0.0, 1.0)
    ux1, uy1 = np.clip((boxes[:, 2] - tx0) / tw_sp, 0.0, 1.0), np.clip((boxes[:, 3] - ty0) / th_sp, 0.0, 1.0)

    cy0 = np.clip(np.rint(uy0 * ch_px).astype(np.int64), 0, ch_px - 1)
    cy1 = np.clip(np.maximum(cy0 + 1, np.rint(uy1 * ch_px).astype(np.int64)), 1, ch_px)
    cx0 = np.clip(np.rint(ux0 * cw_px).astype(np.int64), 0, cw_px - 1)
    cx1 = np.clip(np.maximum(cx0 + 1, np.rint(ux1 * cw_px).astype(np.int64)), 1, cw_px)
    ry0_c = np.clip(np.rint(uy0 * rh).astype(np.int64), 0, rh - 1)
    ry1_c = np.clip(np.maximum(ry0_c + 1, np.rint(uy1 * rh).astype(np.int64)), 1, rh)
    rx0_c = np.clip(np.rint(ux0 * rw).astype(np.int64), 0, rw - 1)
    rx1_c = np.clip(np.maximum(rx0_c + 1, np.rint(ux1 * rw).astype(np.int64)), 1, rw)

    cm_arr = _box_means_from_sat(_integral_image(crop.text_ink), cy0, cy1, cx0, cx1)
    hm_arr = _box_means_from_sat(_integral_image(ren_ink), ry0_c, ry1_c, rx0_c, rx1_c)
    cf_arr = _box_means_from_sat(_integral_image((crop.text_ink >= 0.16).astype(np.float32)), cy0, cy1, cx0, cx1) >= 0.012
    hf_arr = np.asarray(layout.cell_text_present, dtype=bool)

    tp, fp = int(np.sum(hf_arr & cf_arr)), int(np.sum(hf_arr & ~cf_arr))
    fn, tn = int(np.sum(~hf_arr & cf_arr)), int(np.sum(~hf_arr & ~cf_arr))
    f1_filled = (2.0 * tp) / float(max(1, 2 * tp + fp + fn))
    if (tn + fp + fn) > 0 and (tn + fn) > 0 and (tn + fp) > 0:
        cell_binary_f1 = 0.65 * f1_filled + 0.35 * ((2.0 * tn) / float(max(1, 2 * tn + fp + fn)))
    elif (tn + fp + fn) > 0:
        cell_binary_f1 = 0.60 * f1_filled + 0.40 * ((tp + tn) / float(max(1, tp + tn + fp + fn)))
    else:
        cell_binary_f1 = f1_filled

    cell_mass_corr = 0.60 * _pearson_01(hm_arr, cm_arr) + 0.40 * _cosine_01(hm_arr, cm_arr)
    gh, gw = min(14, max(4, max(parsed.n_rows, len(crop.row_bands)))), min(12, max(4, max(parsed.n_cols, len(crop.col_bands))))
    g_crop, g_ren = _downsample_grid_2d(crop.text_ink, gh, gw).ravel(), _downsample_grid_2d(ren_ink, gh, gw).ravel()
    grid_2d_corr = 0.65 * _pearson_01(g_crop, g_ren) + 0.35 * _cosine_01(g_crop, g_ren)
    cell_occ_corr = float(np.clip(0.35 * cell_binary_f1 + 0.35 * cell_mass_corr + 0.30 * grid_2d_corr, 0.0, 1.0))

    # 4. Structural factor & visual alignment composite
    a_ratio = min(crop.aspect, layout.nat_aspect) / max(crop.aspect, layout.nat_aspect, 1e-6)
    aspect_consistency = float(np.clip(a_ratio**0.55, 0.0, 1.0))
    struct_factor = 1.0
    if parsed.is_ragged:
        struct_factor *= 0.88
    if parsed.span_overlap:
        struct_factor *= 0.85
    if parsed.has_empty_tr:
        struct_factor *= 0.90
    if parsed.unbalanced_table_tag:
        struct_factor *= 0.85
    if parsed.n_cols <= 1 and len(crop.col_bands) >= 2:
        struct_factor *= 0.70

    visual_align_score = float(np.clip((0.33 * row_proj_corr + 0.30 * col_proj_corr + 0.37 * cell_occ_corr) * struct_factor, 0.0, 1.0))

    # 5. VisualTableTopology metrics (zero extra render!)
    o_ih, r_ih = max(1, ch_px), max(1, rh)
    o_rpart = [(a / float(o_ih), b / float(o_ih)) for a, b in _bands_to_partition_bounds(crop.row_bands, o_ih)]
    r_rpart = [(a / float(r_ih), b / float(r_ih)) for a, b in _bands_to_partition_bounds(ren_row_px, r_ih)]
    row_band_f1_part, _ = _band_alignment_f1_with_matches(o_rpart, r_rpart)
    topo_row_f1 = float(np.clip(0.45 * row_band_f1 + 0.55 * row_band_f1_part, 0.0, 1.0))
    cell_occ_iou = _compute_grid_cell_occupancy_iou(crop.text_ink, crop.row_bands, crop.col_bands, ren_ink, ren_row_px, ren_col_px, row_matches, col_matches)

    n_cols_vis, n_rows_vis = len(crop.col_bands), len(crop.row_bands)
    span_balance_ok = (not parsed.span_overlap) and (not parsed.unbalanced_table_tag)
    is_1col_collapse = parsed.n_rows >= 2 and parsed.n_cols <= 1 and (n_cols_vis >= 2 or crop.aspect >= 1.15)
    col_collapse = bool(
        is_1col_collapse
        or (n_cols_vis >= 4 and 0 < parsed.n_cols <= max(2, n_cols_vis // 2) and col_band_f1 < 0.72)
        or (n_cols_vis >= 3 and len(ren_col_norm) <= 1)
    )
    col_agree = _count_ratio_sim(parsed.n_cols, n_cols_vis) if n_cols_vis > 0 else 1.0
    row_agree = _count_ratio_sim(parsed.n_rows, n_rows_vis) if n_rows_vis > 0 else 1.0
    v_mult = (0.60 if not span_balance_ok else 1.0) * (0.75 if parsed.is_ragged else 1.0) * (0.15 if is_1col_collapse else 1.0)
    markup_cons = float(np.clip((0.55 * col_agree + 0.45 * row_agree) * v_mult, 0.0, 1.0))
    topo_raw = 0.28 * topo_row_f1 + 0.30 * col_band_f1 + 0.24 * cell_occ_iou + 0.18 * markup_cons
    topology_score = float(np.clip(topo_raw * (0.35 if col_collapse else 1.0), 0.0, 1.0))
    hybrid_r_vis = float(np.clip(0.65 * visual_align_score + 0.35 * topology_score, 0.0, 1.0))

    return {
        "has_ink": True,
        "visual_align_score": round(visual_align_score, 6),
        "row_proj_corr": round(row_proj_corr, 6),
        "col_proj_corr": round(col_proj_corr, 6),
        "cell_occ_corr": round(cell_occ_corr, 6),
        "aspect_consistency": round(aspect_consistency, 6),
        "row_band_f1": round(topo_row_f1, 6),
        "col_band_f1": round(col_band_f1, 6),
        "cell_binary_f1": round(cell_binary_f1, 6),
        "cell_mass_corr": round(cell_mass_corr, 6),
        "grid_2d_corr": round(grid_2d_corr, 6),
        "grid_cell_occupancy_iou": round(cell_occ_iou, 6),
        "markup_grid_consistency": round(markup_cons, 6),
        "struct_factor": round(struct_factor, 6),
        "topology_score": round(topology_score, 6),
        "hybrid_table_r_vis": round(hybrid_r_vis, 6),
        "col_collapse": col_collapse,
        "span_balance_ok": span_balance_ok,
        "n_rows_html": parsed.n_rows,
        "n_cols_html": parsed.n_cols,
        "n_rows_vis": n_rows_vis,
        "n_cols_vis": n_cols_vis,
        "has_span": parsed.has_span,
        "is_ragged": parsed.is_ragged,
        "span_overlap": parsed.span_overlap,
        "ruling_style": crop.ruling_style,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def score_table_visual_alignment(crop_img: Image.Image, html: str) -> dict[str, Any]:
    """Compute zero-GT Render-Back + VisualTableTopology agreement for one ``(crop, html)`` pair."""
    t0 = time.perf_counter()
    if np is None:
        return _empty_score_dict(None, parse_html_table(html), t0)
    crop_view = _extract_crop_view(crop_img)
    return _score_candidate_against_crop(crop_view, html, t0=t0)


def rank_table_candidates_visually(crop_img: Image.Image, candidates: Sequence[str]) -> list[dict[str, Any]]:
    """Score multiple HTML candidates against one table crop, extracting crop features only once."""
    if not candidates:
        return []
    if np is None:
        t0 = time.perf_counter()
        return [dict(_empty_score_dict(None, parse_html_table(c), t0), candidate_index=i) for i, c in enumerate(candidates)]
    crop_view = _extract_crop_view(crop_img)
    results: list[dict[str, Any]] = []
    for idx, cand_html in enumerate(candidates):
        res = _score_candidate_against_crop(crop_view, cand_html, t0=time.perf_counter())
        res["candidate_index"] = idx
        results.append(res)
    return results


def score_table_candidates_batch(
    rb_crop: Image.Image,
    v1_p9c: str,
    cand_htmls: Sequence[str],
) -> list[dict[str, Any]]:
    """Batch-score ``[v1_p9c, cand_0, ...]`` returning Render-Back + VisualTableTopology deltas."""
    n_c = len(cand_htmls)
    if n_c == 0:
        return []
    if np is None:
        return [{"rb_available": False, "topo_available": False} for _ in range(n_c)]
    scored = rank_table_candidates_visually(rb_crop, [v1_p9c, *cand_htmls])
    v1_r = scored[0]
    if not v1_r.get("has_ink"):
        return [{"rb_available": False, "topo_available": False} for _ in range(n_c)]

    v1_rb = float(v1_r["visual_align_score"])
    v1_sf = float(v1_r.get("struct_factor", 1.0))
    v1_tp = float(v1_r["topology_score"])
    v1_hyb = float(v1_r["hybrid_table_r_vis"])
    v1_cc = bool(v1_r["col_collapse"])

    # Compute canonical ruling-stripped PIL table topology (exact parity with visual column-collapse & band F1)
    canon_v1_vt: Any | None = None
    canon_cand_vts: list[Any | None] = [None] * n_c
    try:
        from uzhi_ocr_luma.table_topology import (
            extract_ruling_stripped_ink,
            render_table_to_pil_image,
            verify_table_topology,
        )

        orig_rgb = rb_crop.convert("RGB")
        cached_ink = extract_ruling_stripped_ink(orig_rgb, deskew=True)
        ren_v1 = render_table_to_pil_image(v1_p9c, border_style="full_grid")
        if ren_v1 is not None:
            canon_v1_vt = verify_table_topology(
                orig_rgb, ren_v1, v1_p9c, r_vis_v3=v1_rb, _cached_orig_extracted=cached_ink
            )
            for i, ch in enumerate(cand_htmls):
                if ch == v1_p9c:
                    canon_cand_vts[i] = canon_v1_vt
                    continue
                ren_c = render_table_to_pil_image(ch, border_style="full_grid")
                if ren_c is not None:
                    c_rb_i = float(scored[i + 1]["visual_align_score"])
                    canon_cand_vts[i] = verify_table_topology(
                        orig_rgb, ren_c, ch, r_vis_v3=c_rb_i, _cached_orig_extracted=cached_ink
                    )
    except Exception:
        canon_v1_vt = None

    out: list[dict[str, Any]] = []
    for i in range(n_c):
        cr = scored[i + 1]
        c_rb = float(cr["visual_align_score"])
        c_sf = float(cr.get("struct_factor", 1.0))
        c_tp = float(cr["topology_score"])
        eff_v1_tp = float(canon_v1_vt.topology_score) if canon_v1_vt is not None else v1_tp
        eff_v1_hyb = float(canon_v1_vt.hybrid_table_r_vis) if canon_v1_vt is not None else v1_hyb
        eff_v1_cc = bool(canon_v1_vt.col_collapse) if canon_v1_vt is not None else v1_cc
        vt_c = canon_cand_vts[i]
        eff_c_tp = float(vt_c.topology_score) if vt_c is not None else c_tp
        eff_c_hyb = float(vt_c.hybrid_table_r_vis) if vt_c is not None else float(cr["hybrid_table_r_vis"])
        eff_c_cc = bool(vt_c.col_collapse) if vt_c is not None else bool(cr["col_collapse"])
        eff_span_ok = bool(vt_c.span_balance_ok) if vt_c is not None else bool(cr["span_balance_ok"])
        raw_rb_delta = round((c_rb / max(0.5, c_sf)) - (v1_rb / max(0.5, v1_sf)), 6)
        out.append(
            {
                "rb_available": True,
                "v1_rb": round(v1_rb, 6),
                "cand_rb": round(c_rb, 6),
                "rb_delta": round(c_rb - v1_rb, 6),
                "raw_rb_delta": raw_rb_delta,
                "v1_struct_factor": round(v1_sf, 6),
                "cand_struct_factor": round(c_sf, 6),
                "topo_available": True,
                "v1_topo": round(eff_v1_tp, 5),
                "cand_topo": round(eff_c_tp, 5),
                "delta_topo": round(eff_c_tp - eff_v1_tp, 5),
                "v1_hyb": round(eff_v1_hyb, 5),
                "cand_hyb": round(eff_c_hyb, 5),
                "v1_col_collapse": eff_v1_cc,
                "cand_col_collapse": eff_c_cc,
                "cand_span_balance_ok": eff_span_ok,
            }
        )
    return out


__all__ = [
    "CELLMATH_TABLE_PROMPT",
    "ParsedHtmlTable",
    "TableCell",
    "TableTopologyMetrics",
    "parse_html_table",
    "rank_table_candidates_visually",
    "render_html_table_grid_image",
    "score_table_candidates_batch",
    "score_table_visual_alignment",
    "table_needs_cellmath_view",
]
