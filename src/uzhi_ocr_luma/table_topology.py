"""Zero-label visual table-topology & cell-band verifier (pure CPU: NumPy + PIL).

Compares an original table crop against a deterministically rendered PIL table image
using ruling-line-stripped visual band extraction, optimal 1D DP band alignment F1,
coarse ``R x C`` cell-grid ink occupancy IoU, and markup grid consistency checks
without requiring ground-truth labels, OpenCV, SciPy, or GPU resources.
"""

from __future__ import annotations

import os
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from html import escape
from html.parser import HTMLParser
from typing import Any, Literal

from PIL import Image, ImageDraw, ImageFont

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional dependency guard
    np = None  # type: ignore[assignment]

_HTML_TABLE_MARKER_RE = re.compile(r"<(?:table|tr|td|th)\b", re.IGNORECASE)
_NUMERIC_CELL_RE = re.compile(r"^[\s¥$€£￥+\-−(]*\d[\d,\s.]*[%％)）]?$")

_FONT_LOCK = threading.Lock()
_FONT_PATHS_CACHE: tuple[tuple[str, int] | None, tuple[str, int] | None] | None = None
_FONT_OBJ_CACHE: dict[tuple[bool, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

_SUP_MAP = str.maketrans("0123456789+-=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ")
_SUB_MAP = str.maketrans("0123456789+-=()aeox", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓ")
_INLINE_TEX_SYMBOLS: tuple[tuple[str, str], ...] = (
    (r"\alpha", "α"),
    (r"\beta", "β"),
    (r"\gamma", "γ"),
    (r"\delta", "δ"),
    (r"\epsilon", "ε"),
    (r"\varepsilon", "ε"),
    (r"\zeta", "ζ"),
    (r"\eta", "η"),
    (r"\theta", "θ"),
    (r"\lambda", "λ"),
    (r"\mu", "μ"),
    (r"\nu", "ν"),
    (r"\xi", "ξ"),
    (r"\pi", "π"),
    (r"\rho", "ρ"),
    (r"\sigma", "σ"),
    (r"\tau", "τ"),
    (r"\phi", "φ"),
    (r"\chi", "χ"),
    (r"\psi", "ψ"),
    (r"\omega", "ω"),
    (r"\Delta", "Δ"),
    (r"\Sigma", "Σ"),
    (r"\Omega", "Ω"),
    (r"\Gamma", "Γ"),
    (r"\Lambda", "Λ"),
    (r"\Phi", "Φ"),
    (r"\Psi", "Ψ"),
    (r"\times", "×"),
    (r"\div", "÷"),
    (r"\pm", "±"),
    (r"\mp", "∓"),
    (r"\leq", "≤"),
    (r"\le", "≤"),
    (r"\geq", "≥"),
    (r"\ge", "≥"),
    (r"\neq", "≠"),
    (r"\ne", "≠"),
    (r"\approx", "≈"),
    (r"\cdot", "·"),
    (r"\infty", "∞"),
    (r"\sum", "∑"),
    (r"\prod", "∏"),
    (r"\int", "∫"),
    (r"\partial", "∂"),
    (r"\nabla", "∇"),
    (r"\rightarrow", "→"),
    (r"\to", "→"),
    (r"\leftarrow", "←"),
    (r"\leftrightarrow", "↔"),
    (r"\in", "∈"),
    (r"\notin", "∉"),
    (r"\subset", "⊂"),
    (r"\subseteq", "⊆"),
    (r"\cup", "∪"),
    (r"\cap", "∩"),
    (r"\forall", "∀"),
    (r"\exists", "∃"),
    (r"\degree", "°"),
    (r"\%", "%"),
)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class _TableCell:
    row: int
    col: int
    rowspan: int
    colspan: int
    text: str
    is_header: bool = False
    align: Literal["left", "center", "right", "auto"] = "auto"


@dataclass
class _TableGrid:
    n_rows: int
    n_cols: int
    cells: list[_TableCell]
    source_format: str  # "html" | "markdown"
    canonical_html: str
    syntax_ok: bool = True
    syntax_note: str = ""


@dataclass
class ExtractedTableInk:
    """Ruling-line-stripped text-ink representation and visual band segmentation."""

    text_ink: Any  # (H, W) float32 ndarray in [0, 1]
    text_mask: Any  # (H, W) bool ndarray
    row_bands: list[tuple[int, int]]
    col_bands: list[tuple[int, int]]
    row_bands_norm: list[tuple[float, float]]
    col_bands_norm: list[tuple[float, float]]
    ruling_style: Literal["full_grid", "three_line", "borderless"]
    aspect_ratio: float
    skew_deg_est: float
    has_ink: bool


@dataclass
class MarkupGridAssessment:
    """Structural grid and span-balance assessment of HTML/Markdown table markup."""

    markup_format: Literal["html", "markdown", "invalid"]
    parse_ok: bool
    n_rows_markup: int
    n_cols_markup: int
    n_cells: int
    span_balance_ok: bool
    row_widths_consistent: bool
    is_1col_collapse: bool
    consistency_score: float
    issues: list[str] = field(default_factory=list)


@dataclass
class VisualTableTopologyResult:
    """Zero-ground-truth visual table topology and cell-band verification result."""

    topology_score: float
    r_vis_v3: float
    hybrid_table_r_vis: float
    row_band_f1: float
    col_band_f1: float
    grid_cell_occupancy_iou: float
    markup_grid_consistency: float
    n_rows_orig_vis: int
    n_rows_ren_vis: int
    n_cols_orig_vis: int
    n_cols_ren_vis: int
    n_rows_markup: int
    n_cols_markup: int
    markup_format: str
    span_balance_ok: bool
    ruling_style_orig: str
    row_count_mismatch: bool
    col_drift_detected: bool
    col_collapse: bool
    cell_occupancy_shift: bool
    diagnostic_flags: dict[str, bool] = field(default_factory=dict)
    mismatch_cues: list[str] = field(default_factory=list)
    best_rotation_deg: float = 0.0
    skew_deg_est: float = 0.0
    elapsed_ms: float = 0.0
    extra_meta: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Deterministic PIL Table Renderer (pure PIL + NumPy)
# ---------------------------------------------------------------------------


def _find_ttc_sc_index(path: str) -> int:
    for idx in range(6):
        try:
            ft = ImageFont.truetype(path, 16, index=idx)
            family, _ = ft.getname()
            if family and "SC" in family.upper():
                return idx
        except Exception:
            break
    return 0


def _detect_font_paths() -> tuple[tuple[str, int] | None, tuple[str, int] | None]:
    global _FONT_PATHS_CACHE
    with _FONT_LOCK:
        if _FONT_PATHS_CACHE is not None:
            return _FONT_PATHS_CACHE

        regular_candidates = (
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        )
        bold_candidates = (
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        )

        reg_found: tuple[str, int] | None = None
        for p in regular_candidates:
            if os.path.isfile(p):
                reg_found = (p, _find_ttc_sc_index(p) if p.endswith(".ttc") else 0)
                break

        bold_found: tuple[str, int] | None = None
        for p in bold_candidates:
            if os.path.isfile(p):
                bold_found = (p, _find_ttc_sc_index(p) if p.endswith(".ttc") else 0)
                break

        if reg_found is None and os.path.isdir("/usr/share/fonts"):
            for root, _, files in os.walk("/usr/share/fonts"):
                for fn in sorted(files):
                    low = fn.lower()
                    if any(k in low for k in ("notosanscjk", "wqy", "droidsansfallback", "dejavusans")):
                        full = os.path.join(root, fn)
                        idx = _find_ttc_sc_index(full) if low.endswith(".ttc") else 0
                        if "bold" in low and bold_found is None:
                            bold_found = (full, idx)
                        elif "bold" not in low and reg_found is None:
                            reg_found = (full, idx)
                if reg_found is not None and bold_found is not None:
                    break

        if bold_found is None:
            bold_found = reg_found
        if reg_found is None:
            reg_found = bold_found

        _FONT_PATHS_CACHE = (reg_found, bold_found)
        return _FONT_PATHS_CACHE


def _get_system_font(size: int = 16, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = max(8, min(96, int(size)))
    key = (bold, size)
    with _FONT_LOCK:
        cached = _FONT_OBJ_CACHE.get(key)
        if cached is not None:
            return cached

    reg_spec, bold_spec = _detect_font_paths()
    spec = bold_spec if bold else reg_spec
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont
    if spec is not None:
        try:
            font = ImageFont.truetype(spec[0], size=size, index=spec[1])
        except Exception:
            font = ImageFont.load_default()
    else:
        font = ImageFont.load_default()

    with _FONT_LOCK:
        _FONT_OBJ_CACHE[key] = font
    return font


def _tight_crop_white_bg(img: Image.Image, *, margin: int = 8, white_thresh: int = 248) -> Image.Image:
    rgb = img.convert("RGB")
    if np is None:
        return rgb
    arr = np.asarray(rgb, dtype=np.uint8)
    ink_mask = np.any(arr < white_thresh, axis=2)
    ys, xs = np.nonzero(ink_mask)
    if ys.size == 0:
        return rgb
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    cropped = rgb.crop((x0, y0, x1, y1))
    if margin <= 0:
        return cropped
    cw, ch = cropped.size
    out = Image.new("RGB", (cw + 2 * margin, ch + 2 * margin), (255, 255, 255))
    out.paste(cropped, (margin, margin))
    return out


def _extract_braced_arg(s: str, start: int) -> tuple[str, int] | None:
    n = len(s)
    while start < n and s[start].isspace():
        start += 1
    if start >= n or s[start] != "{":
        return None
    depth = 0
    i = start
    while i < n:
        ch = s[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start + 1 : i], i + 1
        i += 1
    return None


def _replace_cmd_with_arg(s: str, cmd: str, fn: Callable[[str], str]) -> str:
    pattern = re.compile(rf"\\{re.escape(cmd)}(?![a-zA-Z])\*?")
    out: list[str] = []
    pos = 0
    while True:
        m = pattern.search(s, pos)
        if not m:
            out.append(s[pos:])
            break
        out.append(s[pos : m.start()])
        extracted = _extract_braced_arg(s, m.end())
        if extracted is None:
            out.append(m.group(0))
            pos = m.end()
        else:
            arg, end_pos = extracted
            out.append(fn(arg))
            pos = end_pos
    return "".join(out)


def _replace_cmd_two_args(s: str, cmd: str, fn: Callable[[str, str], str]) -> str:
    pattern = re.compile(rf"\\{re.escape(cmd)}(?![a-zA-Z])")
    out: list[str] = []
    pos = 0
    while True:
        m = pattern.search(s, pos)
        if not m:
            out.append(s[pos:])
            break
        out.append(s[pos : m.start()])
        ex1 = _extract_braced_arg(s, m.end())
        if ex1 is None:
            out.append(m.group(0))
            pos = m.end()
            continue
        arg1, p1 = ex1
        ex2 = _extract_braced_arg(s, p1)
        if ex2 is None:
            out.append(m.group(0))
            pos = m.end()
            continue
        arg2, p2 = ex2
        out.append(fn(arg1, arg2))
        pos = p2
    return "".join(out)


def _format_cell_inline_math(text: str) -> str:
    s = text or ""
    if "$" not in s and "\\" not in s and "^" not in s and "_" not in s:
        return s
    if ("$" not in s) and (not re.search(r"\\[a-zA-Z]+", s)):
        return s
    s = s.replace("$$", "").replace("$", "")
    s = s.replace(r"\(", "").replace(r"\)", "").replace(r"\[", "").replace(r"\]", "")
    s = _replace_cmd_two_args(
        s, "frac", lambda a, b: f"({a})/({b})" if (" " in a or "+" in a or "-" in a) else f"{a}/{b}"
    )
    s = _replace_cmd_two_args(s, "dfrac", lambda a, b: f"{a}/{b}")
    s = _replace_cmd_two_args(s, "tfrac", lambda a, b: f"{a}/{b}")
    s = _replace_cmd_with_arg(s, "sqrt", lambda a: f"√({a})")
    for txt_cmd in ("text", "mathrm", "mathbf", "mathit", "operatorname", "textbf"):
        s = _replace_cmd_with_arg(s, txt_cmd, lambda a: a)
    for cmd, sym in _INLINE_TEX_SYMBOLS:
        s = re.sub(rf"{re.escape(cmd)}(?![a-zA-Z])", sym, s)
    s = re.sub(r"\\([a-zA-Z]+)", r"\1", s)
    s = re.sub(r"\^\{([^{}]+)\}", lambda m: m.group(1).translate(_SUP_MAP), s)
    s = re.sub(r"_\{([^{}]+)\}", lambda m: m.group(1).translate(_SUB_MAP), s)
    s = re.sub(r"\^([0-9+-ni])", lambda m: m.group(1).translate(_SUP_MAP), s)
    s = re.sub(r"_([0-9+-aeox])", lambda m: m.group(1).translate(_SUB_MAP), s)
    s = s.replace("{", "").replace("}", "")
    return " ".join(s.split()) if "\n" not in s else s


class _LenientHTMLTableParser(HTMLParser):
    """Fault-tolerant HTML table parser preserving rowspan/colspan/headers/alignment."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.cells: list[_TableCell] = []
        self.occupied: set[tuple[int, int]] = set()
        self.in_table = False
        self.saw_table_tag = False
        self.in_head = False
        self.in_row = False
        self.row = -1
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
        joined = "".join(buf)
        lines = [" ".join(ln.split()) for ln in joined.split("\n")]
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
        self.cells.append(_TableCell(r, c, rs, cs, text, is_hdr, align_norm))
        self.active = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "table":
            self.in_table = True
            self.saw_table_tag = True
        elif tag == "thead":
            self.in_head = True
        elif tag == "tr":
            self._flush_active()
            self.in_table = True
            self.in_row = True
            self.row += 1
        elif tag in ("td", "th"):
            self._flush_active()
            if not self.in_row:
                self.in_table = True
                self.in_row = True
                self.row += 1
            amap = {k.lower(): v for k, v in attrs}
            rs = self._parse_span(amap.get("rowspan"))
            cs = self._parse_span(amap.get("colspan"))
            col = 0
            while (self.row, col) in self.occupied:
                col += 1
            for dr in range(rs):
                for dc in range(cs):
                    self.occupied.add((self.row + dr, col + dc))
            is_hdr = self.in_head or tag == "th"
            align = (amap.get("align") or "auto").strip().lower()
            self.active = (self.row, col, rs, cs, is_hdr, align, [])
        elif tag == "br" and self.active is not None:
            self.active[6].append("\n")
        elif tag in ("p", "div") and self.active is not None:
            if self.active[6]:
                self.active[6].append("\n")

    def handle_data(self, data: str) -> None:
        if self.active is not None:
            self.active[6].append(data)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in ("td", "th"):
            self._flush_active()
        elif tag == "tr":
            self._flush_active()
            self.in_row = False
        elif tag == "thead":
            self.in_head = False
        elif tag == "table":
            self._flush_active()
            self.in_row = False
            self.in_table = False

    def close(self) -> None:
        self._flush_active()
        super().close()


def _parse_markdown_table(text: str) -> _TableGrid | None:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    pipe_lines = [ln for ln in lines if "|" in ln]
    if len(pipe_lines) < 2:
        return None

    def _split_row(line: str) -> list[str]:
        s = line.strip()
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|") and not s.endswith(r"\|"):
            s = s[:-1]
        cols = re.split(r"(?<!\\)\|", s)
        return [c.replace(r"\|", "|").strip() for c in cols]

    sep_re = re.compile(r"^:?-{2,}:?$")
    sep_idx = -1
    alignments: list[Literal["left", "center", "right", "auto"]] = []
    for idx, ln in enumerate(pipe_lines[:4]):
        cols = _split_row(ln)
        if cols and all(sep_re.match(c.replace(" ", "")) for c in cols):
            sep_idx = idx
            for c in cols:
                cs = c.replace(" ", "")
                if cs.startswith(":") and cs.endswith(":"):
                    alignments.append("center")
                elif cs.endswith(":"):
                    alignments.append("right")
                elif cs.startswith(":"):
                    alignments.append("left")
                else:
                    alignments.append("auto")
            break

    data_rows: list[tuple[list[str], bool]] = []
    for idx, ln in enumerate(pipe_lines):
        if idx == sep_idx:
            continue
        data_rows.append((_split_row(ln), sep_idx > 0 and idx < sep_idx))
    if not data_rows:
        return None

    n_rows = len(data_rows)
    n_cols = max(len(r[0]) for r in data_rows)
    if n_cols <= 0:
        return None

    cells: list[_TableCell] = []
    html_rows: list[str] = []
    for r_idx, (cols, is_hdr) in enumerate(data_rows):
        row_html: list[str] = []
        for c_idx in range(n_cols):
            val = cols[c_idx] if c_idx < len(cols) else ""
            align: Literal["left", "center", "right", "auto"] = (
                alignments[c_idx] if c_idx < len(alignments) else "auto"
            )
            cells.append(_TableCell(r_idx, c_idx, 1, 1, val, is_hdr, align))
            tag = "th" if is_hdr else "td"
            row_html.append(f"<{tag}>{escape(val, quote=False)}</{tag}>")
        html_rows.append("<tr>" + "".join(row_html) + "</tr>")

    return _TableGrid(
        n_rows=n_rows,
        n_cols=n_cols,
        cells=cells,
        source_format="markdown",
        canonical_html="<table>" + "".join(html_rows) + "</table>",
        syntax_ok=True,
    )


def _parse_table_input(table_text: str) -> _TableGrid | None:
    raw = (table_text or "").strip()
    if not raw:
        return None
    if _HTML_TABLE_MARKER_RE.search(raw):
        parser = _LenientHTMLTableParser()
        parser.feed(raw)
        parser.close()
        if not parser.cells:
            return None
        n_rows = max(c.row + c.rowspan for c in parser.cells)
        n_cols = max(c.col + c.colspan for c in parser.cells)
        low = raw.lower()
        balanced = (low.count("<table") == low.count("</table")) if "<table" in low else True
        canonical = raw if "<table" in low else f"<table>{raw}</table>"
        return _TableGrid(
            n_rows=n_rows,
            n_cols=n_cols,
            cells=parser.cells,
            source_format="html",
            canonical_html=canonical,
            syntax_ok=balanced,
            syntax_note="" if balanced else "unbalanced_table_tag",
        )
    if "|" in raw:
        return _parse_markdown_table(raw)
    return None


def _measure_text_width(text: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> int:
    if not text:
        return 0
    try:
        return int(np.ceil(font.getlength(text))) if np is not None else int(font.getlength(text) + 0.999)
    except Exception:
        bbox = font.getbbox(text)
        return max(0, int(bbox[2] - bbox[0]))


def _wrap_cell_text(
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    if not text:
        return [""]
    max_width = max(24, max_width)
    out_lines: list[str] = []
    for para in text.split("\n"):
        if not para:
            out_lines.append("")
            continue
        if _measure_text_width(para, font) <= max_width:
            out_lines.append(para)
            continue
        cur = ""
        tokens = re.findall(r"[\u3400-\u9fff\uf900-\ufaff]|[^\s\u3400-\u9fff\uf900-\ufaff]+|\s+", para)
        for tok in tokens:
            cand = (cur + tok).lstrip() if not cur else cur + tok
            if _measure_text_width(cand, font) <= max_width:
                cur = cand
            else:
                if cur.strip():
                    out_lines.append(cur.rstrip())
                    cur = tok.lstrip()
                    while _measure_text_width(cur, font) > max_width and len(cur) > 1:
                        cut = max(1, int(len(cur) * max_width / max(_measure_text_width(cur, font), 1)))
                        while cut > 1 and _measure_text_width(cur[:cut], font) > max_width:
                            cut -= 1
                        out_lines.append(cur[:cut])
                        cur = cur[cut:]
                else:
                    rem = tok.lstrip()
                    while _measure_text_width(rem, font) > max_width and len(rem) > 1:
                        cut = max(1, int(len(rem) * max_width / max(_measure_text_width(rem, font), 1)))
                        while cut > 1 and _measure_text_width(rem[:cut], font) > max_width:
                            cut -= 1
                        out_lines.append(rem[:cut])
                        rem = rem[cut:]
                    cur = rem
        if cur.strip() or not out_lines:
            out_lines.append(cur.rstrip())
    return out_lines or [""]


def render_table_to_pil_image(
    table_text: str,
    *,
    font_size: int = 16,
    border_style: Literal["full_grid", "three_line", "borderless"] = "full_grid",
) -> Image.Image | None:
    """Deterministically render an HTML/Markdown table into a clean white-background RGB PIL image."""
    grid = _parse_table_input(table_text)
    if grid is None or grid.n_rows <= 0 or grid.n_cols <= 0:
        return None
    n_rows, n_cols = grid.n_rows, grid.n_cols
    font_reg = _get_system_font(font_size, bold=False)
    font_bold = _get_system_font(font_size, bold=True)
    cell_texts = [_format_cell_inline_math(c.text) for c in grid.cells]

    is_wide = n_cols >= 8
    is_tall = n_rows >= 14
    pad_x = 7 if is_wide else 10
    pad_y = 4 if is_tall else 6
    line_gap = 2 if is_tall else 4
    line_h = max(int(round(font_size * (1.24 if is_tall else 1.32))), 16 if is_tall else 18)
    min_col_w = max(22 if is_wide else 36, int(round(font_size * (1.4 if is_wide else 2.4))))
    max_single_col_w = max(140, min(320, int(1300 / max(1, min(n_cols, 10)))))

    col_widths = [min_col_w for _ in range(n_cols)]
    for cell, c_txt in zip(grid.cells, cell_texts, strict=True):
        if cell.colspan == 1 and cell.col < n_cols:
            ft = font_bold if cell.is_header else font_reg
            max_line_w = max((_measure_text_width(ln, ft) for ln in c_txt.split("\n")), default=0)
            req = min(max_single_col_w, max_line_w + 2 * pad_x)
            if req > col_widths[cell.col]:
                col_widths[cell.col] = req

    for cell, c_txt in zip(grid.cells, cell_texts, strict=True):
        if cell.colspan > 1:
            c0 = cell.col
            c1 = min(n_cols, cell.col + cell.colspan)
            if c1 <= c0:
                continue
            ft = font_bold if cell.is_header else font_reg
            max_line_w = max((_measure_text_width(ln, ft) for ln in c_txt.split("\n")), default=0)
            req = min(max_single_col_w * (c1 - c0), max_line_w + 2 * pad_x)
            cur_sum = sum(col_widths[c0:c1])
            if req > cur_sum:
                extra = req - cur_sum
                per = extra // (c1 - c0)
                rem = extra % (c1 - c0)
                for idx in range(c0, c1):
                    col_widths[idx] += per + (1 if (idx - c0) < rem else 0)

    wrapped_map: dict[int, list[str]] = {}
    row_heights = [line_h + 2 * pad_y for _ in range(n_rows)]
    for i, (cell, c_txt) in enumerate(zip(grid.cells, cell_texts, strict=True)):
        c0 = cell.col
        c1 = min(n_cols, cell.col + cell.colspan)
        cell_w = sum(col_widths[c0:c1])
        ft = font_bold if cell.is_header else font_reg
        lines = _wrap_cell_text(c_txt, ft, cell_w - 2 * pad_x)
        wrapped_map[i] = lines
        req_h = len(lines) * line_h + max(0, len(lines) - 1) * line_gap + 2 * pad_y
        if cell.rowspan == 1 and cell.row < n_rows and req_h > row_heights[cell.row]:
            row_heights[cell.row] = req_h

    for i, cell in enumerate(grid.cells):
        if cell.rowspan > 1:
            r0 = cell.row
            r1 = min(n_rows, cell.row + cell.rowspan)
            if r1 <= r0:
                continue
            lines = wrapped_map[i]
            req_h = len(lines) * line_h + max(0, len(lines) - 1) * line_gap + 2 * pad_y
            cur_sum = sum(row_heights[r0:r1])
            if req_h > cur_sum:
                extra = req_h - cur_sum
                per = extra // (r1 - r0)
                rem = extra % (r1 - r0)
                for r_idx in range(r0, r1):
                    row_heights[r_idx] += per + (1 if (r_idx - r0) < rem else 0)

    x_offsets = [0]
    for w in col_widths:
        x_offsets.append(x_offsets[-1] + w)
    y_offsets = [0]
    for h in row_heights:
        y_offsets.append(y_offsets[-1] + h)

    margin = 10
    total_w = x_offsets[-1] + 2 * margin + 1
    total_h = y_offsets[-1] + 2 * margin + 1
    if total_w > 12000 or total_h > 16000:
        return None
    img = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    border_color = (34, 34, 34)
    header_bg = (246, 247, 249) if border_style == "full_grid" else (255, 255, 255)
    text_color = (0, 0, 0)
    max_hdr_row = max((c.row + c.rowspan - 1 for c in grid.cells if c.is_header), default=0)

    for i, (cell, c_txt) in enumerate(zip(grid.cells, cell_texts, strict=True)):
        c0 = min(n_cols - 1, cell.col)
        c1 = min(n_cols, cell.col + cell.colspan)
        r0 = min(n_rows - 1, cell.row)
        r1 = min(n_rows, cell.row + cell.rowspan)
        x0, x1 = margin + x_offsets[c0], margin + x_offsets[c1]
        y0, y1 = margin + y_offsets[r0], margin + y_offsets[r1]

        fill = header_bg if cell.is_header else (255, 255, 255)
        if border_style == "full_grid":
            draw.rectangle([x0, y0, x1, y1], fill=fill, outline=border_color, width=1)
            if cell.is_header:
                draw.line([(x0, y1), (x1, y1)], fill=border_color, width=2)
        elif border_style == "three_line":
            draw.rectangle([x0, y0, x1, y1], fill=fill)
            if cell.is_header and cell.colspan > 1 and (r1 - 1) < max_hdr_row:
                draw.line([(x0 + 4, y1), (x1 - 4, y1)], fill=border_color, width=1)

        lines = wrapped_map[i]
        ft = font_bold if cell.is_header else font_reg
        text_block_h = len(lines) * line_h + max(0, len(lines) - 1) * line_gap
        cur_y = y0 + max(pad_y, (y1 - y0 - text_block_h) // 2)

        align = cell.align
        if align == "auto":
            if cell.is_header or cell.colspan > 1:
                align = "center"
            elif c_txt and _NUMERIC_CELL_RE.match(c_txt):
                align = "right"
            else:
                align = "left"

        inner_w = max(1, (x1 - x0) - 2 * pad_x)
        for ln in lines:
            if ln:
                lw = _measure_text_width(ln, ft)
                if align == "center":
                    tx = x0 + pad_x + max(0, (inner_w - lw) // 2)
                elif align == "right":
                    tx = x1 - pad_x - lw
                else:
                    tx = x0 + pad_x
                draw.text((tx, cur_y), ln, fill=text_color, font=ft)
            cur_y += line_h + line_gap

    if border_style == "full_grid":
        draw.rectangle(
            [margin, margin, margin + x_offsets[-1], margin + y_offsets[-1]],
            outline=border_color,
            width=2,
        )
    elif border_style == "three_line":
        x_left, x_right = margin, margin + x_offsets[-1]
        y_top = margin
        y_hdr = margin + y_offsets[min(len(y_offsets) - 1, max_hdr_row + 1)]
        y_bot = margin + y_offsets[-1]
        draw.line([(x_left, y_top), (x_right, y_top)], fill=border_color, width=2)
        if y_top < y_hdr < y_bot:
            draw.line([(x_left, y_hdr), (x_right, y_hdr)], fill=border_color, width=2)
        draw.line([(x_left, y_bot), (x_right, y_bot)], fill=border_color, width=2)
    return _tight_crop_white_bg(img, margin=8)


# ---------------------------------------------------------------------------
# 1. Ruling-Line-Stripped Band Extractor (Pure NumPy + PIL)
# ---------------------------------------------------------------------------


def _otsu_threshold_u8(gray_u8: Any) -> float:
    hist = np.bincount(gray_u8.ravel(), minlength=256).astype(np.float64)
    total = float(hist.sum())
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
    between = w_bg * w_fg * (m_bg - m_fg) ** 2
    return int(np.argmax(between)) / 255.0


def _estimate_local_paper_bg(gray: Any, global_p92: float) -> Any:
    h, w = gray.shape
    if h < 32 or w < 32:
        return max(global_p92, 32.0)

    gh = min(8, max(2, h // 24))
    gw = min(8, max(2, w // 24))
    ys = np.linspace(0, h, gh + 1, dtype=int)
    xs = np.linspace(0, w, gw + 1, dtype=int)
    patch_bg = np.empty((gh, gw), dtype=np.float32)
    for gy in range(gh):
        y0, y1 = int(ys[gy]), int(ys[gy + 1])
        for gx in range(gw):
            x0, x1 = int(xs[gx]), int(xs[gx + 1])
            blk = gray[y0:y1, x0:x1]
            if blk.size > 2500:
                step = max(2, int(np.sqrt(blk.size / 2000.0)))
                blk = blk[::step, ::step]
            patch_bg[gy, gx] = float(np.percentile(blk, 88)) if blk.size else global_p92

    if float(patch_bg.max() - patch_bg.min()) < 18.0:
        return max(global_p92, 32.0)
    surf_im = Image.fromarray(patch_bg, mode="F").resize((w, h), Image.Resampling.BILINEAR)
    return np.maximum(np.asarray(surf_im, dtype=np.float32), 32.0)


def _suppress_red_seal_to_gray(rgb_img: Image.Image) -> Any:
    if rgb_img.mode in ("RGBA", "LA") or (rgb_img.mode == "P" and "transparency" in rgb_img.info):
        rgba = rgb_img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(bg, rgba).convert("RGB")
    else:
        rgb = rgb_img.convert("RGB")

    arr = np.asarray(rgb, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    is_red = ((r - np.maximum(g, b)) > 28.0) & (r > 90.0)
    return np.where(is_red, 0.85 * r + 0.15 * g, luma).astype(np.float32)


def _extract_normalized_darkness(img: Image.Image) -> tuple[Any, float, bool]:
    w, h = img.size
    if w <= 0 or h <= 0:
        return np.zeros((16, 16), dtype=np.float32), 1.0, False

    work = img
    if min(w, h) < 420 and max(w, h) < 1100:
        scale = min(2.0, 1400.0 / max(w, h, 1), 600.0 / max(min(w, h), 1))
        if scale > 1.15:
            work = img.convert("RGB").resize(
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                Image.Resampling.BICUBIC,
            )
    elif max(w, h) > 1400:
        work = img.copy()
        work.thumbnail((1400, 1400), Image.Resampling.BILINEAR)

    gray = _suppress_red_seal_to_gray(work)
    if gray.size == 0 or gray.shape[0] < 4 or gray.shape[1] < 4:
        return np.zeros((16, 16), dtype=np.float32), 1.0, False

    gs = gray[::2, ::2] if gray.size > 65536 else gray
    p92 = float(np.percentile(gs, 92))
    med = float(np.median(gs))
    if med < 90.0 and p92 < 125.0:
        gray = 255.0 - gray
        gs = 255.0 - gs
        p92 = float(np.percentile(gs, 92))

    bg = _estimate_local_paper_bg(gray, p92)
    dark = np.clip((bg - gray) / bg, 0.0, 1.0)
    max_dark = float(dark.max())
    if max_dark < 0.08:
        return np.zeros((16, 16), dtype=np.float32), 1.0, False

    dark_u8 = np.clip(dark * 255.0, 0.0, 255.0).astype(np.uint8)
    t_otsu = _otsu_threshold_u8(dark_u8)

    ds = dark[::2, ::2] if dark.size > 65536 else dark
    p70 = float(np.percentile(ds, 70))
    p75 = float(np.percentile(ds, 75))
    bg_samples = ds[ds <= p75 + 1e-6]
    bg_std = float(np.std(bg_samples)) if bg_samples.size > 0 else 0.02
    noise_floor = p70 + 3.5 * max(bg_std, 0.015)

    thresh = float(np.clip(max(t_otsu * 0.85, noise_floor, 0.14), 0.14, min(0.55, max_dark * 0.85)))
    mask = dark >= thresh
    if int(mask.sum()) < 2:
        thresh = max(0.08, max_dark * 0.45)
        mask = dark >= thresh

    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.zeros((16, 16), dtype=np.float32), 1.0, False

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    cd = dark[y0:y1, x0:x1]

    floor = thresh * 0.45
    ink = np.clip((cd - floor) / max(1.0 - floor, 1e-3), 0.0, 1.0).astype(np.float32)
    ink = np.where(cd >= thresh * 0.65, ink, 0.0).astype(np.float32)
    aspect = float(ink.shape[1]) / max(float(ink.shape[0]), 1.0)
    return ink, aspect, True


def _deskew_ink_map(ink: Any) -> tuple[Any, float]:
    sh, sw = ink.shape
    if sh < 40 or sw < 40:
        return ink, 0.0

    sc = min(1.0, 320.0 / max(sh, sw))
    sm_w = max(24, int(round(sw * sc)))
    sm_h = max(24, int(round(sh * sc)))
    sm = Image.fromarray(np.clip(ink * 255.0, 0.0, 255.0).astype(np.uint8), mode="L").resize(
        (sm_w, sm_h), Image.Resampling.BILINEAR
    )
    arr0 = np.asarray(sm, dtype=np.float32) / 255.0
    base_score = float(np.var(arr0.mean(axis=1))) + 0.5 * float(np.var(arr0.mean(axis=0)))
    best_sc = base_score * 1.08
    best_ang = 0.0

    for ang in (-8.0, -6.0, -4.0, -2.0, 2.0, 4.0, 6.0, 8.0):
        rot = sm.rotate(ang, resample=Image.Resampling.BILINEAR, fillcolor=0)
        ra = np.asarray(rot, dtype=np.float32) / 255.0
        sc_v = float(np.var(ra.mean(axis=1))) + 0.5 * float(np.var(ra.mean(axis=0)))
        if sc_v > best_sc:
            best_sc = sc_v
            best_ang = ang

    if best_ang == 0.0:
        return ink, 0.0

    coarse = best_ang
    for da in (-1.0, -0.5, 0.5, 1.0):
        ang = coarse + da
        rot = sm.rotate(ang, resample=Image.Resampling.BILINEAR, fillcolor=0)
        ra = np.asarray(rot, dtype=np.float32) / 255.0
        sc_v = float(np.var(ra.mean(axis=1))) + 0.5 * float(np.var(ra.mean(axis=0)))
        if sc_v > best_sc:
            best_sc = sc_v
            best_ang = ang

    ink_u8 = np.clip(ink * 255.0, 0.0, 255.0).astype(np.uint8)
    rot_full = Image.fromarray(ink_u8, mode="L").rotate(
        best_ang, resample=Image.Resampling.BILINEAR, expand=True, fillcolor=0
    )
    return np.asarray(rot_full, dtype=np.float32) / 255.0, float(best_ang)


def _count_rule_bands(occ_1d: Any, *, thresh: float, max_gap: int = 2) -> int:
    idx = np.nonzero(occ_1d >= thresh)[0]
    if idx.size == 0:
        return 0
    bands = 1
    prev = int(idx[0])
    for cur in idx[1:]:
        ci = int(cur)
        if ci - prev > max_gap + 1:
            bands += 1
        prev = ci
    return bands


def _detect_ruling_style_from_ink(ink: Any) -> Literal["full_grid", "three_line", "borderless"]:
    h, w = ink.shape
    mask = ink >= 0.18
    if h < 12 or w < 12 or int(mask.sum()) < 20:
        return "borderless"

    m_v3 = mask.copy()
    if h >= 3:
        m_v3[1:, :] |= mask[:-1, :]
        m_v3[:-1, :] |= mask[1:, :]
    m_h3 = mask.copy()
    if w >= 3:
        m_h3[:, 1:] |= mask[:, :-1]
        m_h3[:, :-1] |= mask[:, 1:]

    rocc = np.maximum(mask.mean(axis=1), m_v3.mean(axis=1) * 0.90)
    cocc = np.maximum(mask.mean(axis=0), m_h3.mean(axis=0) * 0.90)
    r_trans = np.sum(mask[:, 1:] != mask[:, :-1], axis=1)
    c_trans = np.sum(mask[1:, :] != mask[:-1, :], axis=0)

    h_strict = _count_rule_bands(np.where(r_trans <= max(20, int(0.08 * w)), rocc, 0.0), thresh=0.60)
    v_strict = _count_rule_bands(np.where(c_trans <= max(20, int(0.08 * h)), cocc, 0.0), thresh=0.60)
    h_loose = _count_rule_bands(np.where(r_trans <= max(22, int(0.09 * w)), rocc, 0.0), thresh=0.48)
    v_loose = _count_rule_bands(np.where(c_trans <= max(22, int(0.09 * h)), cocc, 0.0), thresh=0.48)

    if v_strict >= 2 or (v_loose >= 2 and h_strict >= 2):
        return "full_grid"
    if h_strict >= 2 or (h_strict == 1 and float(rocc.max()) >= 0.70 and h_loose >= 2):
        return "three_line"
    return "borderless"


def strip_table_ruling_lines(ink: Any, *, span_thresh: float = 0.60) -> tuple[Any, bool]:
    """Strip long and locally-continuous thin horizontal/vertical ruling lines while protecting dense text."""
    h, w = ink.shape
    mask = ink >= 0.18
    if int(mask.sum()) < 25 or h < 12 or w < 12:
        return ink, False

    rocc = mask.mean(axis=1)
    cocc = mask.mean(axis=0)
    r_trans = np.sum(mask[:, 1:] != mask[:, :-1], axis=1)
    c_trans = np.sum(mask[1:, :] != mask[:-1, :], axis=0)

    h_glob = (rocc > span_thresh) & (r_trans <= max(18, int(0.06 * w)))
    v_glob = (cocc > span_thresh) & (c_trans <= max(18, int(0.06 * h)))

    m_v3 = mask.copy()
    if h >= 3:
        m_v3[1:, :] |= mask[:-1, :]
        m_v3[:-1, :] |= mask[1:, :]
    len_h = max(28, min(90, int(round(0.06 * w))))
    if w > len_h + 4:
        cs_h = np.cumsum(np.pad(m_v3.astype(np.int32), ((0, 0), (1, 0)), mode="constant"), axis=1)
        h_seed = (cs_h[:, len_h:] - cs_h[:, :-len_h]) >= int(round(0.90 * len_h))
        x_idx = np.arange(w)
        right = np.minimum(h_seed.shape[1] - 1, x_idx)
        left = np.maximum(0, x_idx - len_h + 1)
        cs_seed = np.cumsum(np.pad(h_seed.astype(np.int32), ((0, 0), (1, 0)), mode="constant"), axis=1)
        h_line = (cs_seed[:, right + 1] - cs_seed[:, left]) > 0
        th_win = 9
        pad_t = th_win // 2
        cs_vt = np.cumsum(np.pad(mask.astype(np.int32), ((pad_t + 1, pad_t), (0, 0)), mode="constant"), axis=0)
        v_thick = cs_vt[th_win : th_win + h, :] - cs_vt[:h, :]
        h_line_mask = h_line & m_v3 & (v_thick <= 6)
    else:
        h_line_mask = np.zeros_like(mask)

    m_h3 = mask.copy()
    if w >= 3:
        m_h3[:, 1:] |= mask[:, :-1]
        m_h3[:, :-1] |= mask[:, 1:]
    len_v = max(24, min(90, int(round(0.06 * h))))
    if h > len_v + 4:
        cs_v = np.cumsum(np.pad(m_h3.astype(np.int32), ((1, 0), (0, 0)), mode="constant"), axis=0)
        v_seed = (cs_v[len_v:, :] - cs_v[:-len_v, :]) >= int(round(0.90 * len_v))
        y_idx = np.arange(h)
        bot = np.minimum(v_seed.shape[0] - 1, y_idx)
        top = np.maximum(0, y_idx - len_v + 1)
        cs_vseed = np.cumsum(np.pad(v_seed.astype(np.int32), ((1, 0), (0, 0)), mode="constant"), axis=0)
        v_line = (cs_vseed[bot + 1, :] - cs_vseed[top, :]) > 0
        th_win = 9
        pad_t = th_win // 2
        cs_ht = np.cumsum(np.pad(mask.astype(np.int32), ((0, 0), (pad_t + 1, pad_t)), mode="constant"), axis=1)
        h_thick = cs_ht[:, th_win : th_win + w] - cs_ht[:, :w]
        v_line_mask = v_line & m_h3 & (h_thick <= 6)
    else:
        v_line_mask = np.zeros_like(mask)

    strip = h_line_mask | v_line_mask
    if np.any(h_glob):
        strip[h_glob, :] = True
        if h > 2:
            strip[1:, :] |= h_glob[:-1, None] & (mask[1:, :] & (rocc[1:, None] >= 0.30))
            strip[:-1, :] |= h_glob[1:, None] & (mask[:-1, :] & (rocc[:-1, None] >= 0.30))
    if np.any(v_glob):
        strip[:, v_glob] = True
        if w > 2:
            strip[:, 1:] |= v_glob[None, :-1] & (mask[:, 1:] & (cocc[None, 1:] >= 0.30))
            strip[:, :-1] |= v_glob[None, 1:] & (mask[:, :-1] & (cocc[None, :-1] >= 0.30))

    if not np.any(strip):
        return ink, False

    out = np.where(strip, 0.0, ink).astype(np.float32)
    if int((out >= 0.18).sum()) < 20:
        return ink, False
    return out, True


def _extract_contiguous_runs(active: Any, *, min_gap: int, min_len: int) -> list[tuple[int, int]]:
    idx = np.nonzero(active)[0]
    if idx.size == 0:
        return []
    segs: list[tuple[int, int]] = []
    start = int(idx[0])
    prev = int(idx[0])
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


def _split_bands_by_valleys(
    segs: list[tuple[int, int]],
    prof: Any,
    *,
    min_len: int,
    valley_ratio: float,
    min_width_to_split: int,
    aux_prof: Any | None = None,
    aux_max_at_valley: float | None = None,
) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in segs:
        stack = [(s, e)]
        res: list[tuple[int, int]] = []
        while stack:
            a, b = stack.pop(0)
            if b - a < min_width_to_split:
                res.append((a, b))
                continue
            sp = prof[a:b]
            best_v: int | None = None
            best_depth = 0.0
            for k in range(min_len, (b - a) - min_len):
                l_max = float(sp[:k].max())
                r_max = float(sp[k + 1 :].max())
                ref = min(l_max, r_max)
                if ref <= 1e-5 or sp[k] > valley_ratio * ref:
                    continue
                if aux_prof is not None and aux_max_at_valley is not None:
                    if float(aux_prof[a + k]) > aux_max_at_valley:
                        continue
                depth = ref - float(sp[k])
                if depth > best_depth:
                    best_depth = depth
                    best_v = a + k
            if best_v is not None:
                l_end = best_v
                r_start = best_v + 1
                thr = (valley_ratio + 0.06) * min(float(prof[a:best_v].max()), float(prof[best_v + 1 : b].max()))
                while l_end > a + min_len and prof[l_end - 1] <= thr:
                    l_end -= 1
                while r_start < b - min_len and prof[r_start] <= thr:
                    r_start += 1
                stack.insert(0, (r_start, b))
                stack.insert(0, (a, l_end))
            else:
                res.append((a, b))
        res.sort()
        out.extend(res)
    return out


def segment_visual_bands(text_ink: Any) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Segment a ruling-stripped text-ink map into visual ``(row_bands, col_bands)`` pixel intervals."""
    h, w = text_ink.shape
    if h < 6 or w < 6 or float(text_ink.max()) < 0.05:
        return [(0, max(1, h))], [(0, max(1, w))]

    rp = text_ink.mean(axis=1)
    p = np.pad(rp, (1, 1), mode="edge")
    rps = 0.25 * p[:-2] + 0.50 * p[1:-1] + 0.25 * p[2:]
    nz = rps[rps > 0]
    r_th = max(0.010, 0.11 * float(np.percentile(nz, 85))) if nz.size > 0 else 0.01
    act_r = rps >= r_th

    raw_r = _extract_contiguous_runs(act_r, min_gap=1, min_len=2)
    med_rh = float(np.median([b - a for a, b in raw_r])) if raw_r else 14.0
    min_rl = max(3, int(round(0.30 * med_rh)))
    row_bands = _extract_contiguous_runs(act_r, min_gap=max(1, min(2, int(round(0.12 * med_rh)))), min_len=min_rl)
    row_bands = _split_bands_by_valleys(
        row_bands, rps, min_len=min_rl, valley_ratio=0.32, min_width_to_split=max(10, int(round(1.9 * med_rh)))
    )
    if not row_bands:
        row_bands = [(0, h)]

    med_rh = float(np.median([b - a for a, b in row_bands])) if row_bands else 14.0
    min_cl = max(5, int(round(0.55 * med_rh)))
    if len(row_bands) >= 3:
        occ_mat = np.zeros((len(row_bands), w), dtype=np.float32)
        rad = max(2, min(4, int(round(0.22 * med_rh))))
        k_w = 2 * rad + 1
        for idx, (y0, y1) in enumerate(row_bands):
            band_bin = (text_ink[y0:y1, :] >= 0.16).any(axis=0).astype(np.float32)
            cs = np.cumsum(np.pad(band_bin, (rad + 1, rad), mode="constant"))
            occ_mat[idx, :] = ((cs[k_w:] - cs[:-k_w]) > 0).astype(np.float32)[:w]

        col_row_frac = occ_mat.mean(axis=0)
        q = np.pad(col_row_frac, (1, 1), mode="edge")
        col_s = 0.25 * q[:-2] + 0.50 * q[1:-1] + 0.25 * q[2:]

        cp = (text_ink >= 0.16).mean(axis=0)
        cp_pad = np.pad(cp, (1, 1), mode="edge")
        cp_s = 0.25 * cp_pad[:-2] + 0.50 * cp + 0.25 * cp_pad[2:]

        p90_s = max(float(np.percentile(col_s, 90)), 1e-4)
        p90_d = max(float(np.percentile(cp_s, 90)), 1e-4)
        c_comb = np.clip(0.65 * (col_s / p90_s) + 0.35 * (cp_s / p90_d), 0.0, 1.5)
        nz_c = c_comb[c_comb > 0]
        g_th = max(0.16, 0.22 * float(np.percentile(nz_c, 80))) if nz_c.size > 0 else 0.16
        act_c = c_comb > g_th

        col_bands = _extract_contiguous_runs(
            act_c, min_gap=max(1, min(5, int(round(0.28 * med_rh)))), min_len=min_cl
        )
        col_bands = _split_bands_by_valleys(
            col_bands,
            c_comb,
            min_len=max(min_cl, int(round(0.70 * med_rh))),
            valley_ratio=0.20,
            min_width_to_split=max(24, int(round(2.4 * med_rh))),
            aux_prof=col_s,
            aux_max_at_valley=0.16 if len(row_bands) >= 5 else 0.24,
        )
    else:
        cp = (text_ink >= 0.16).mean(axis=0)
        col_bands = _extract_contiguous_runs(
            cp > 0.03, min_gap=max(1, min(5, int(round(0.28 * med_rh)))), min_len=min_cl
        )

    if not col_bands:
        col_bands = [(0, w)]
    return row_bands, col_bands


def extract_ruling_stripped_ink(img: Image.Image, *, deskew: bool = True) -> ExtractedTableInk:
    """Extract ruling-line-stripped text ink and visual row/column bands from a table crop."""
    ink, aspect, has_ink = _extract_normalized_darkness(img)
    if not has_ink:
        empty_f = np.zeros((16, 16), dtype=np.float32)
        empty_b = np.zeros((16, 16), dtype=bool)
        return ExtractedTableInk(
            text_ink=empty_f,
            text_mask=empty_b,
            row_bands=[],
            col_bands=[],
            row_bands_norm=[],
            col_bands_norm=[],
            ruling_style="borderless",
            aspect_ratio=aspect,
            skew_deg_est=0.0,
            has_ink=False,
        )

    skew_deg = 0.0
    if deskew:
        ink, skew_deg = _deskew_ink_map(ink)
        pre_cm = ink >= 0.18
        pys, pxs = np.nonzero(pre_cm)
        if pys.size > 0:
            ink = ink[int(pys.min()) : int(pys.max()) + 1, int(pxs.min()) : int(pxs.max()) + 1]

    ruling_style = _detect_ruling_style_from_ink(ink)

    pre_mask = ink >= 0.18
    pre_h, pre_w = ink.shape
    if pre_h >= 40 and pre_w >= 40:
        m_v3 = pre_mask.copy()
        m_v3[1:, :] |= pre_mask[:-1, :]
        m_v3[:-1, :] |= pre_mask[1:, :]
        rocc_pre = np.maximum(pre_mask.mean(axis=1), m_v3.mean(axis=1) * 0.90)
        cocc_pre = pre_mask.mean(axis=0)
        r_tr = np.sum(pre_mask[:, 1:] != pre_mask[:, :-1], axis=1)
        h_rule_ys = np.nonzero((rocc_pre > 0.52) & (r_tr <= max(20, int(0.08 * pre_w))))[0]
        if h_rule_ys.size >= 2:
            top_rule_y = int(h_rule_ys[0])
            bot_rule_y = int(h_rule_ys[-1])
            if 0.03 * pre_h <= top_rule_y <= 0.22 * pre_h and bot_rule_y > top_rule_y + 20:
                v_cols = np.nonzero(cocc_pre > 0.50)[0]
                v_above = bool(pre_mask[: top_rule_y - 3, v_cols].mean() > 0.35) if (v_cols.size > 0 and top_rule_y > 6) else False
                if not v_above:
                    above_ink = ink[: max(0, top_rule_y - 2), :]
                    above_rows = np.nonzero((above_ink >= 0.18).mean(axis=1) > 0.01)[0]
                    if above_rows.size > 0 and int(above_rows[-1] - above_rows[0] + 1) <= max(28, int(0.10 * pre_h)):
                        ink[:top_rule_y, :] = 0.0

    stripped, _ = strip_table_ruling_lines(ink, span_thresh=0.60)
    cm = stripped >= 0.18
    ys, xs = np.nonzero(cm)
    if ys.size > 0:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        stripped = stripped[y0:y1, x0:x1]
        cm = cm[y0:y1, x0:x1]

    row_bands, col_bands = segment_visual_bands(stripped)
    if row_bands and col_bands:
        by0, by1 = row_bands[0][0], row_bands[-1][1]
        bx0, bx1 = col_bands[0][0], col_bands[-1][1]
        if by1 > by0 + 2 and bx1 > bx0 + 2:
            stripped = stripped[by0:by1, bx0:bx1]
            cm = cm[by0:by1, bx0:bx1]
            row_bands = [(a - by0, b - by0) for a, b in row_bands]
            col_bands = [(a - bx0, b - bx0) for a, b in col_bands]

    ih, iw = stripped.shape
    row_norm = [(round(a / float(max(1, ih)), 6), round(b / float(max(1, ih)), 6)) for a, b in row_bands]
    col_norm = [(round(a / float(max(1, iw)), 6), round(b / float(max(1, iw)), 6)) for a, b in col_bands]

    return ExtractedTableInk(
        text_ink=stripped,
        text_mask=cm,
        row_bands=row_bands,
        col_bands=col_bands,
        row_bands_norm=row_norm,
        col_bands_norm=col_norm,
        ruling_style=ruling_style,
        aspect_ratio=float(iw) / max(float(ih), 1.0),
        skew_deg_est=round(skew_deg, 2),
        has_ink=True,
    )


# ---------------------------------------------------------------------------
# 2. Optimal 1D Band Alignment F1 & R x C Grid Cell Occupancy IoU
# ---------------------------------------------------------------------------


def _band_pair_sim(a: tuple[float, float], b: tuple[float, float], pitch: float) -> float:
    a0, a1 = a
    b0, b1 = b
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    iou = inter / (union + 1e-8)

    ca = 0.5 * (a0 + a1)
    cb = 0.5 * (b0 + b1)
    wa = max(1e-4, a1 - a0)
    wb = max(1e-4, b1 - b0)
    dist = abs(ca - cb)
    if iou <= 0.0 and dist > max(1.10 * pitch, 0.70 * (wa + wb)):
        return 0.0

    scale = max(0.35 * pitch, 0.25 * (wa + wb))
    center_sim = float(np.exp(-((dist / scale) ** 2)))
    if iou <= 0.0:
        return 0.45 * center_sim
    return float(np.clip(0.70 * iou + 0.30 * center_sim, 0.0, 1.0))


def compute_band_alignment_f1(
    bands_orig: Sequence[tuple[float, float]],
    bands_ren: Sequence[tuple[float, float]],
) -> tuple[float, list[tuple[int, int, float]]]:
    m, n = len(bands_orig), len(bands_ren)
    if m == 0 and n == 0:
        return 1.0, []
    if m == 0 or n == 0:
        return 0.0, []

    pitch = 1.0 / float(max(m, n, 1))
    sim = np.zeros((m, n), dtype=np.float64)
    for i in range(m):
        for j in range(n):
            sim[i, j] = _band_pair_sim(bands_orig[i], bands_ren[j], pitch)

    dp = np.zeros((m + 1, n + 1), dtype=np.float64)
    choice = np.zeros((m + 1, n + 1), dtype=np.int8)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            v_match = dp[i - 1, j - 1] + sim[i - 1, j - 1]
            v_skip_o = dp[i - 1, j]
            v_skip_r = dp[i, j - 1]
            if v_match >= v_skip_o and v_match >= v_skip_r:
                dp[i, j] = v_match
                choice[i, j] = 1
            elif v_skip_o >= v_skip_r:
                dp[i, j] = v_skip_o
                choice[i, j] = 2
            else:
                dp[i, j] = v_skip_r
                choice[i, j] = 3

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

    matched_sum = sum(sc for _, _, sc in matches)
    prec = matched_sum / float(n)
    rec = matched_sum / float(m)
    return float(np.clip((2.0 * prec * rec) / (prec + rec + 1e-8), 0.0, 1.0)), matches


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
    if patch.size == 0:
        return np.zeros(6, dtype=np.float64)
    rel_mass = float(patch.sum()) / max(total_ink, 1e-6)
    pw = patch.shape[1]
    if pw >= 3:
        t1 = max(1, pw // 3)
        t2 = max(t1 + 1, (2 * pw) // 3)
        l_fill = float(patch[:, :t1].mean())
        c_fill = float(patch[:, t1:t2].mean())
        r_fill = float(patch[:, t2:].mean())
    else:
        m_val = float(patch.mean())
        l_fill = c_fill = r_fill = m_val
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


def compute_grid_cell_occupancy_iou(
    orig: ExtractedTableInk,
    ren: ExtractedTableInk,
    row_matches: Sequence[tuple[int, int, float]],
    col_matches: Sequence[tuple[int, int, float]],
) -> float:
    if not orig.has_ink or not ren.has_ink:
        return 0.0
    ro, co = len(orig.row_bands), len(orig.col_bands)
    rr, cr = len(ren.row_bands), len(ren.col_bands)
    if ro == 0 or co == 0 or rr == 0 or cr == 0:
        return 0.0

    oh, ow = orig.text_ink.shape
    rh, rw = ren.text_ink.shape
    o_row_parts = _bands_to_partition_bounds(orig.row_bands, oh)
    o_col_parts = _bands_to_partition_bounds(orig.col_bands, ow)
    r_row_parts = _bands_to_partition_bounds(ren.row_bands, rh)
    r_col_parts = _bands_to_partition_bounds(ren.col_bands, rw)

    o_total = max(float(orig.text_ink.sum()), 1e-6)
    r_total = max(float(ren.text_ink.sum()), 1e-6)

    inter_sp = 0.0
    union_sp = 0.0
    for oy0, oy1 in o_row_parts:
        ny0, ny1 = oy0 / float(max(1, oh)), oy1 / float(max(1, oh))
        ry0 = max(0, min(rh - 1, int(round(ny0 * rh))))
        ry1 = max(ry0 + 1, min(rh, int(round(ny1 * rh))))
        for ox0, ox1 in o_col_parts:
            nx0, nx1 = ox0 / float(max(1, ow)), ox1 / float(max(1, ow))
            rx0 = max(0, min(rw - 1, int(round(nx0 * rw))))
            rx1 = max(rx0 + 1, min(rw, int(round(nx1 * rw))))
            vo = _cell_feature_vector(orig.text_ink[oy0:oy1, ox0:ox1], o_total)
            vr = _cell_feature_vector(ren.text_ink[ry0:ry1, rx0:rx1], r_total)
            inter_sp += float(np.sum(np.minimum(vo, vr)))
            union_sp += float(np.sum(np.maximum(vo, vr)))
    spatial_iou = inter_sp / max(union_sp, 1e-8)

    r_map = {ri: rj for ri, rj, _ in row_matches}
    c_map = {ci: cj for ci, cj, _ in col_matches}
    matched_r_ren = {rj for _, rj, _ in row_matches}
    matched_c_ren = {cj for _, cj, _ in col_matches}

    inter_al = 0.0
    union_al = 0.0
    for ri in range(ro):
        oy0, oy1 = o_row_parts[ri]
        rj = r_map.get(ri)
        for ci in range(co):
            ox0, ox1 = o_col_parts[ci]
            vo = _cell_feature_vector(orig.text_ink[oy0:oy1, ox0:ox1], o_total)
            cj = c_map.get(ci)
            if rj is not None and cj is not None:
                ry0, ry1 = r_row_parts[rj]
                rx0, rx1 = r_col_parts[cj]
                vr = _cell_feature_vector(ren.text_ink[ry0:ry1, rx0:rx1], r_total)
            else:
                vr = np.zeros_like(vo)
            inter_al += float(np.sum(np.minimum(vo, vr)))
            union_al += float(np.sum(np.maximum(vo, vr)))

    for rj in range(rr):
        ry0, ry1 = r_row_parts[rj]
        for cj in range(cr):
            if rj in matched_r_ren and cj in matched_c_ren:
                continue
            rx0, rx1 = r_col_parts[cj]
            union_al += float(np.sum(_cell_feature_vector(ren.text_ink[ry0:ry1, rx0:rx1], r_total)))

    aligned_iou = inter_al / max(union_al, 1e-8)
    return float(np.clip(0.55 * aligned_iou + 0.45 * spatial_iou, 0.0, 1.0))


# ---------------------------------------------------------------------------
# 3. Markup Grid Structural Consistency Checker
# ---------------------------------------------------------------------------


class _HTMLSpanCheckParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.occupied: set[tuple[int, int]] = set()
        self.row = -1
        self.in_row = False
        self.row_max_cols: list[int] = []
        self.cur_row_end = 0
        self.overlap_detected = False
        self.n_cells = 0
        self.unbalanced_tags = False
        self._stack: list[str] = []

    @staticmethod
    def _span_int(raw: str | None) -> int:
        if not raw:
            return 1
        digits = re.sub(r"[^\d]", "", raw)
        return max(1, min(64, int(digits))) if digits else 1

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in ("table", "tr", "td", "th"):
            self._stack.append(t)
        if t == "tr":
            if self.in_row:
                self.row_max_cols.append(self.cur_row_end)
            self.in_row = True
            self.row += 1
            self.cur_row_end = 0
        elif t in ("td", "th"):
            if not self.in_row:
                self.in_row = True
                self.row += 1
                self.cur_row_end = 0
            amap = {k.lower(): v for k, v in attrs}
            rs = self._span_int(amap.get("rowspan"))
            cs = self._span_int(amap.get("colspan"))
            col = 0
            while (self.row, col) in self.occupied:
                col += 1
            for dr in range(rs):
                for dc in range(cs):
                    pos = (self.row + dr, col + dc)
                    if pos in self.occupied:
                        self.overlap_detected = True
                    self.occupied.add(pos)
            self.cur_row_end = max(self.cur_row_end, col + cs)
            self.n_cells += 1

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("table", "tr", "td", "th"):
            if self._stack and self._stack[-1] == t:
                self._stack.pop()
            elif t in self._stack:
                self.unbalanced_tags = True
                idx = len(self._stack) - 1 - self._stack[::-1].index(t)
                self._stack.pop(idx)
            else:
                self.unbalanced_tags = True
        if t == "tr" and self.in_row:
            self.row_max_cols.append(self.cur_row_end)
            self.in_row = False

    def close(self) -> None:
        if self.in_row:
            self.row_max_cols.append(self.cur_row_end)
            self.in_row = False
        if self._stack:
            self.unbalanced_tags = True
        super().close()


def assess_markup_grid_consistency(
    predicted_table_markup: str,
    *,
    n_rows_orig_vis: int,
    n_cols_orig_vis: int,
    n_rows_ren_vis: int = 0,
    n_cols_ren_vis: int = 0,
    orig_aspect: float = 1.0,
) -> MarkupGridAssessment:
    cleaned = (predicted_table_markup or "").strip()
    issues: list[str] = []
    if not cleaned:
        return MarkupGridAssessment("invalid", False, 0, 0, 0, False, False, False, 0.0, ["empty_markup"])

    grid = _parse_table_input(cleaned)
    if grid is None:
        return MarkupGridAssessment("invalid", False, 0, 0, 0, False, False, False, 0.0, ["unparseable_table_markup"])

    fmt: Literal["html", "markdown", "invalid"]
    if grid.source_format == "html":
        fmt = "html"
    elif grid.source_format == "markdown":
        fmt = "markdown"
    else:
        fmt = "invalid"
    n_rows_m = int(grid.n_rows)
    n_cols_m = int(grid.n_cols)
    n_cells = len(grid.cells)
    span_balance_ok = bool(grid.syntax_ok or not grid.syntax_note)
    row_widths_consistent = True

    if fmt == "html" and _HTML_TABLE_MARKER_RE.search(cleaned):
        hp = _HTMLSpanCheckParser()
        hp.feed(cleaned)
        hp.close()
        if hp.overlap_detected:
            span_balance_ok = False
            issues.append("html_span_overlap")
        if hp.unbalanced_tags:
            span_balance_ok = False
            issues.append("html_unbalanced_tags")
        if hp.row_max_cols:
            max_c, min_c = max(hp.row_max_cols), min(hp.row_max_cols)
            if max_c - min_c > 1 or (max_c > 1 and min_c == 0):
                row_widths_consistent = False
                issues.append(f"html_jagged_row_widths:{min_c}..{max_c}")
    elif fmt == "markdown":
        pipe_lines = [
            ln.strip()
            for ln in cleaned.splitlines()
            if "|" in ln and not re.match(r"^\s*\|?[\s:\-|]+\|?\s*$", ln)
        ]
        counts = [len(ln.strip("|").split("|")) for ln in pipe_lines]
        if counts and (max(counts) - min(counts) > 1):
            row_widths_consistent = False
            issues.append("markdown_jagged_pipe_cols")

    is_1col_collapse = n_rows_m >= 2 and n_cols_m <= 1 and (n_cols_orig_vis >= 2 or orig_aspect >= 1.15)
    if is_1col_collapse:
        issues.append("1col_collapse")

    col_agree = 1.0
    if n_cols_orig_vis > 0:
        col_agree = min(n_cols_m, n_cols_orig_vis) / float(max(n_cols_m, n_cols_orig_vis, 1))
        if n_cols_ren_vis > 0 and n_cols_ren_vis == n_cols_m and abs(n_cols_m - n_cols_orig_vis) == 1 and n_cols_m >= 5:
            col_agree = max(col_agree, 0.92)

    row_agree = 1.0
    if n_rows_orig_vis > 0:
        row_agree = min(n_rows_m, n_rows_orig_vis) / float(max(n_rows_m, n_rows_orig_vis, 1))
        if n_rows_ren_vis > 0 and n_rows_orig_vis > n_rows_m and n_rows_m >= 0.85 * n_rows_orig_vis:
            ren_vs_orig = min(n_rows_ren_vis, n_rows_orig_vis) / float(max(n_rows_ren_vis, n_rows_orig_vis, 1))
            if ren_vs_orig >= 0.88:
                row_agree = max(row_agree, 0.92 * ren_vs_orig)

    validity_mult = 1.0
    if not span_balance_ok:
        validity_mult *= 0.60
    if not row_widths_consistent:
        validity_mult *= 0.75
    if is_1col_collapse:
        validity_mult *= 0.15

    consistency = float(np.clip((0.55 * col_agree + 0.45 * row_agree) * validity_mult, 0.0, 1.0))
    return MarkupGridAssessment(
        markup_format=fmt,
        parse_ok=True,
        n_rows_markup=n_rows_m,
        n_cols_markup=n_cols_m,
        n_cells=n_cells,
        span_balance_ok=span_balance_ok,
        row_widths_consistent=row_widths_consistent,
        is_1col_collapse=is_1col_collapse,
        consistency_score=round(consistency, 6),
        issues=issues,
    )


# ---------------------------------------------------------------------------
# 4. Main Visual Table-Topology Verifier
# ---------------------------------------------------------------------------


def verify_table_topology(
    orig_table_img: Image.Image,
    rendered_table_img: Image.Image | None,
    predicted_table_markup: str,
    *,
    r_vis_v3: float | None = None,
    _cached_orig_extracted: ExtractedTableInk | None = None,
) -> VisualTableTopologyResult:
    """Zero-label visual table topology verification for ``(orig_crop, rendered_img, markup)``."""
    t0 = time.perf_counter()
    orig_rgb = orig_table_img.convert("RGB")
    ext_orig = _cached_orig_extracted if _cached_orig_extracted is not None else extract_ruling_stripped_ink(orig_rgb, deskew=True)

    n_rows_orig_vis = len(ext_orig.row_bands)
    n_cols_orig_vis = len(ext_orig.col_bands)
    eff_r_vis_v3 = max(0.0, min(1.0, float(r_vis_v3 or 0.0)))

    if rendered_table_img is None or not ext_orig.has_ink:
        markup_assess = assess_markup_grid_consistency(
            predicted_table_markup,
            n_rows_orig_vis=n_rows_orig_vis,
            n_cols_orig_vis=n_cols_orig_vis,
            orig_aspect=ext_orig.aspect_ratio,
        )
        flags = {
            "row_count_mismatch": True,
            "col_drift_detected": True,
            "col_collapse": bool(markup_assess.is_1col_collapse),
            "cell_occupancy_shift": True,
        }
        return VisualTableTopologyResult(
            topology_score=0.0,
            r_vis_v3=round(eff_r_vis_v3, 6),
            hybrid_table_r_vis=round(0.65 * eff_r_vis_v3, 6),
            row_band_f1=0.0,
            col_band_f1=0.0,
            grid_cell_occupancy_iou=0.0,
            markup_grid_consistency=markup_assess.consistency_score,
            n_rows_orig_vis=n_rows_orig_vis,
            n_rows_ren_vis=0,
            n_cols_orig_vis=n_cols_orig_vis,
            n_cols_ren_vis=0,
            n_rows_markup=markup_assess.n_rows_markup,
            n_cols_markup=markup_assess.n_cols_markup,
            markup_format=markup_assess.markup_format,
            span_balance_ok=markup_assess.span_balance_ok,
            ruling_style_orig=ext_orig.ruling_style,
            row_count_mismatch=flags["row_count_mismatch"],
            col_drift_detected=flags["col_drift_detected"],
            col_collapse=flags["col_collapse"],
            cell_occupancy_shift=flags["cell_occupancy_shift"],
            diagnostic_flags=flags,
            mismatch_cues=["Missing rendered table image or empty original ink"],
            skew_deg_est=ext_orig.skew_deg_est,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    ren_rgb = rendered_table_img.convert("RGB")
    ext_ren = extract_ruling_stripped_ink(ren_rgb, deskew=False)
    n_rows_ren_vis = len(ext_ren.row_bands)
    n_cols_ren_vis = len(ext_ren.col_bands)

    row_band_f1_tight, row_matches = compute_band_alignment_f1(ext_orig.row_bands_norm, ext_ren.row_bands_norm)
    o_ih = max(1, ext_orig.text_ink.shape[0])
    r_ih = max(1, ext_ren.text_ink.shape[0])
    o_rpart_norm = [(a / float(o_ih), b / float(o_ih)) for a, b in _bands_to_partition_bounds(ext_orig.row_bands, o_ih)]
    r_rpart_norm = [(a / float(r_ih), b / float(r_ih)) for a, b in _bands_to_partition_bounds(ext_ren.row_bands, r_ih)]
    row_band_f1_part, _ = compute_band_alignment_f1(o_rpart_norm, r_rpart_norm)
    row_band_f1 = float(np.clip(0.45 * row_band_f1_tight + 0.55 * row_band_f1_part, 0.0, 1.0))

    col_band_f1, col_matches = compute_band_alignment_f1(ext_orig.col_bands_norm, ext_ren.col_bands_norm)
    cell_occ_iou = compute_grid_cell_occupancy_iou(ext_orig, ext_ren, row_matches, col_matches)

    markup_assess = assess_markup_grid_consistency(
        predicted_table_markup,
        n_rows_orig_vis=n_rows_orig_vis,
        n_cols_orig_vis=n_cols_orig_vis,
        n_rows_ren_vis=n_rows_ren_vis,
        n_cols_ren_vis=n_cols_ren_vis,
        orig_aspect=ext_orig.aspect_ratio,
    )

    col_collapse = bool(
        markup_assess.is_1col_collapse
        or (
            n_cols_orig_vis >= 4
            and 0 < markup_assess.n_cols_markup <= max(2, n_cols_orig_vis // 2)
            and col_band_f1 < 0.72
        )
        or (n_cols_orig_vis >= 3 and n_cols_ren_vis <= 1)
    )

    topo_raw = (
        0.28 * row_band_f1
        + 0.30 * col_band_f1
        + 0.24 * cell_occ_iou
        + 0.18 * markup_assess.consistency_score
    )
    if col_collapse:
        topo_raw *= 0.35
    topology_score = float(np.clip(topo_raw, 0.0, 1.0))
    hybrid = float(np.clip(0.65 * eff_r_vis_v3 + 0.35 * topology_score, 0.0, 1.0))

    row_diff_m = abs(markup_assess.n_rows_markup - n_rows_orig_vis) if markup_assess.n_rows_markup > 0 else n_rows_orig_vis
    row_diff_v = abs(n_rows_ren_vis - n_rows_orig_vis)
    row_count_mismatch = bool(
        (n_rows_orig_vis > 0 and row_diff_m >= max(2, int(round(0.20 * n_rows_orig_vis))))
        or (row_diff_v >= 1 and row_band_f1 < 0.84)
        or row_band_f1 < 0.72
    )
    col_diff_m = abs(markup_assess.n_cols_markup - n_cols_orig_vis) if markup_assess.n_cols_markup > 0 else n_cols_orig_vis
    col_diff_v = abs(n_cols_ren_vis - n_cols_orig_vis)
    col_drift_detected = bool(
        col_collapse
        or col_band_f1 < 0.78
        or (col_diff_m >= 1 and col_band_f1 < 0.88)
        or (col_diff_v >= 1 and col_band_f1 < 0.86)
    )
    cell_occupancy_shift = bool(cell_occ_iou < 0.68)

    flags = {
        "row_count_mismatch": row_count_mismatch,
        "col_drift_detected": col_drift_detected,
        "col_collapse": col_collapse,
        "cell_occupancy_shift": cell_occupancy_shift,
    }
    return VisualTableTopologyResult(
        topology_score=round(topology_score, 6),
        r_vis_v3=round(eff_r_vis_v3, 6),
        hybrid_table_r_vis=round(hybrid, 6),
        row_band_f1=round(row_band_f1, 6),
        col_band_f1=round(col_band_f1, 6),
        grid_cell_occupancy_iou=round(cell_occ_iou, 6),
        markup_grid_consistency=round(markup_assess.consistency_score, 6),
        n_rows_orig_vis=n_rows_orig_vis,
        n_rows_ren_vis=n_rows_ren_vis,
        n_cols_orig_vis=n_cols_orig_vis,
        n_cols_ren_vis=n_cols_ren_vis,
        n_rows_markup=markup_assess.n_rows_markup,
        n_cols_markup=markup_assess.n_cols_markup,
        markup_format=markup_assess.markup_format,
        span_balance_ok=markup_assess.span_balance_ok,
        ruling_style_orig=ext_orig.ruling_style,
        row_count_mismatch=row_count_mismatch,
        col_drift_detected=col_drift_detected,
        col_collapse=col_collapse,
        cell_occupancy_shift=cell_occupancy_shift,
        diagnostic_flags=flags,
        skew_deg_est=ext_orig.skew_deg_est,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        extra_meta={"row_matches": float(len(row_matches)), "col_matches": float(len(col_matches))},
    )


__all__ = [
    "ExtractedTableInk",
    "MarkupGridAssessment",
    "VisualTableTopologyResult",
    "assess_markup_grid_consistency",
    "compute_band_alignment_f1",
    "compute_grid_cell_occupancy_iou",
    "extract_ruling_stripped_ink",
    "render_table_to_pil_image",
    "segment_visual_bands",
    "strip_table_ruling_lines",
    "verify_table_topology",
]
