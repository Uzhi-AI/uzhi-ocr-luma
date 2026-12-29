"""General Document Post-Processing v4.6 & Safe Visual H/F Selector v5.2 for Uzhi-OCR-Luma.

100% general physical/structural document normalization (zero benchmark/split routing, zero
hardcoded test strings, zero extra runtime dependencies beyond the Python standard library):
  1. W3C HTML5 Semantic Table Normalization (`enhance_html_tables_w3c`):
     - Promotes multi-level leading header rows to `<thead><tr><th>...</th></tr></thead>` when
       structurally verified (skipping numeric-only first rows).
     - Repairs ragged HTML table rows to a consistent W3C rectangular grid.
     - Simplifies simple inline cell LaTeX symbols (`±`, `μ`, `°`, `≤`, `≥`, `×`) while keeping
       structural math (`\\frac`, `\\sqrt`, `\\sum`, `\\int`) intact.
  2. KaTeX-Safe Math Sanitizer (`sanitize_katex_math_safe`):
     - Wraps bare top-level `\\begin{equation|align|gather|multline}` environments.
     - Losslessly strips non-rendering `\\tag`/`\\label`/`\\nonumber`/`\\notag`/`\\qed`/`\\hfill`.
     - Repairs unbalanced single braces, bare `#`/`&` outside alignment envs, and spaced `\\mathrm`.
  3. Structural Document Hygiene (`hygiene_and_margin_cleanup`):
     - Unwraps outer ```` ```markdown ```` / ```` ```html ```` code fences.
     - Trims strictly consecutive VLM repetition tails (`>= 6` identical lines or `>= 5` consecutive
       2-3 line cycles) without truncating structured catalogs.
     - Strips stray CJK hallucinations on pure-Latin pages (`>= 96%` Latin characters).
     - Strips standalone multilingual bare page-number lines at page top/bottom margins.
     - Optionally removes layout-verified running header/footer lines using `select_safe_hf_boxes_v52`.
  4. Upgraded Safe Header/Footer Selector (`select_safe_hf_boxes_v52`):
     - Fixes duplicate-box IoU suppression where high-confidence `header`/`footer`/`number` boxes
       (`conf >= 0.70`, `area <= 10%`, extreme top/bottom 12% margin) were blocked by weaker
       overlapping `text`/`footnote` detections, while keeping strict `max_body_iou = 0.05`
       protected-body safety elsewhere.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from html import escape, unescape
from html.parser import HTMLParser
from typing import Any, Mapping, Sequence

HF_CORE_LABELS: frozenset[str] = frozenset({"header", "header_image", "footer", "footer_image", "number"})
HF_MARGIN_LABELS: frozenset[str] = frozenset({"aside_text"})
PROTECTED_LABELS: frozenset[str] = frozenset(
    {
        "text",
        "table",
        "display_formula",
        "doc_title",
        "paragraph_title",
        "abstract",
        "footnote",
        "algorithm",
        "reference",
        "reference_content",
        "figure_title",
        "content",
        "vertical_text",
    }
)

_TABLE_RE = re.compile(r"<table\b[^>]*>[\s\S]*?</table>", re.IGNORECASE)
_NUMERIC_CELL_RE = re.compile(r"^[\s$€£¥₹+\-–—.,%()0-9/×xX±<>≤≥=~≈:]+$")
_COMPLEX_LATEX_RE = re.compile(r"\\(?:frac|dfrac|tfrac|sqrt|sum|int|prod|lim|begin|matrix|binom|left|right)\b")
_INLINE_DOLLAR_RE = re.compile(r"\$([^$\n]{1,64})\$")
_SIMPLE_LATEX_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\\pm\b"), "±"),
    (re.compile(r"\\mp\b"), "∓"),
    (re.compile(r"\\times\b"), "×"),
    (re.compile(r"\\cdot\b"), "·"),
    (re.compile(r"\\leq?\b"), "≤"),
    (re.compile(r"\\geq?\b"), "≥"),
    (re.compile(r"\\neq?\b"), "≠"),
    (re.compile(r"\\approx\b"), "≈"),
    (re.compile(r"\\sim\b"), "~"),
    (re.compile(r"\\mu\b"), "μ"),
    (re.compile(r"\\alpha\b"), "α"),
    (re.compile(r"\\beta\b"), "β"),
    (re.compile(r"\\gamma\b"), "γ"),
    (re.compile(r"\\delta\b"), "δ"),
    (re.compile(r"\\sigma\b"), "σ"),
    (re.compile(r"\^\{\s*\\circ\s*\}"), "°"),
    (re.compile(r"\^\s*\\circ\b"), "°"),
    (re.compile(r"\\circ\b"), "°"),
    (re.compile(r"\\%"), "%"),
)

_MATH_BLOCK_RE = re.compile(
    r"(\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)|(?<!\$)\$(?!\$)([^\n$]{1,400})(?<!\$)\$(?!\$))"
)
_UNWRAPPED_ENV_RE = re.compile(
    r"(?m)^[ \t]*(\\begin\{(equation\*?|align\*?|aligned|gather\*?|multline\*?)\}[\s\S]*?\\end\{\2\})[ \t]*$"
)
_OUTER_FENCE_RE = re.compile(r"^\s*```(?:markdown|md|html|latex)?\s*\n([\s\S]*?)\n```\s*$", re.IGNORECASE)
_BARE_PAGENUM_RE = re.compile(
    r"^(?:[-–—·•|\s]*(?:page|p\.|pp\.|pg\.|第|页|頁|seite|s\.|pág\.|str\.)?\s*"
    r"(?:\d{1,4}(?:\s*(?:/|of|共)\s*\d{1,4})?|[ivxlcdm]{1,6})\s*(?:页|頁)?[-–—·•|\s]*)$",
    re.IGNORECASE,
)
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")


@dataclass
class DocumentPostprocV46Stats:
    """Observable counters for ``apply_document_postproc_v46``."""

    tables_promoted_thead: int = 0
    tables_grid_repaired: int = 0
    cells_latex_simplified: int = 0
    math_envs_wrapped: int = 0
    math_sanitized: int = 0
    fences_unwrapped: int = 0
    loops_trimmed: int = 0
    stray_cjk_removed: int = 0
    bare_pagenums_removed: int = 0
    margin_hf_removed: int = 0

    @property
    def changed(self) -> bool:
        return any(v > 0 for v in asdict(self).values())

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["changed"] = self.changed
        return d


# =============================================================================
# 1. W3C HTML5 Table Normalizer (stdlib html.parser — zero external deps)
# =============================================================================


class _SimpleTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.rows: list[tuple[str, list[dict[str, Any]]]] = []
        self._section = "tbody"
        self._in_tr = False
        self._cur_cells: list[dict[str, Any]] = []
        self._in_cell = False
        self._cell_tag = "td"
        self._cell_attrs: dict[str, str] = {}
        self._cell_buf: list[str] = []
        self._nested_depth = 0
        self.has_thead = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "thead":
            self._section = "thead"
            self.has_thead = True
            return
        if t in {"tbody", "tfoot"}:
            self._section = t
            return
        if t == "tr" and not self._in_cell:
            self._in_tr = True
            self._cur_cells = []
            return
        if t in {"td", "th"} and self._in_tr and not self._in_cell:
            self._in_cell = True
            self._cell_tag = t
            self._cell_attrs = {k.lower(): (v or "") for k, v in attrs}
            self._cell_buf = []
            self._nested_depth = 0
            return
        if self._in_cell:
            if t == "table":
                self._nested_depth += 1
            attr_s = "".join(f' {k}="{escape(v or "", quote=True)}"' for k, v in attrs)
            self._cell_buf.append(f"<{t}{attr_s}>")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"thead", "tbody", "tfoot"} and not self._in_cell:
            self._section = "tbody"
            return
        if t in {"td", "th"} and self._in_cell and self._nested_depth == 0:
            self._cur_cells.append(
                {
                    "tag": self._cell_tag,
                    "attrs": self._cell_attrs,
                    "html": "".join(self._cell_buf),
                }
            )
            self._in_cell = False
            return
        if t == "tr" and self._in_tr and not self._in_cell:
            if self._cur_cells:
                self.rows.append((self._section, self._cur_cells))
            self._in_tr = False
            return
        if self._in_cell:
            if t == "table" and self._nested_depth > 0:
                self._nested_depth -= 1
            self._cell_buf.append(f"</{t}>")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._in_cell:
            attr_s = "".join(f' {k}="{escape(v or "", quote=True)}"' for k, v in attrs)
            self._cell_buf.append(f"<{tag.lower()}{attr_s}/>")

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cell_buf.append(escape(data, quote=False))

    def handle_entityref(self, name: str) -> None:
        if self._in_cell:
            self._cell_buf.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        if self._in_cell:
            self._cell_buf.append(f"&#{name};")


def _parse_span(val: str) -> int:
    try:
        n = int(str(val).strip())
        return max(1, min(n, 64))
    except Exception:
        return 1


def _strip_tags_text(html_s: str) -> str:
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", html_s))).strip()


def _simplify_cell_inline_latex(cell_html: str, stats: DocumentPostprocV46Stats) -> str:
    if "$" not in cell_html:
        return cell_html

    def _repl(m: re.Match[str]) -> str:
        inner = m.group(1).strip()
        if not inner or _COMPLEX_LATEX_RE.search(inner):
            return m.group(0)
        cand = inner
        for pat, rep in _SIMPLE_LATEX_MAP:
            cand = pat.sub(rep, cand)
        if "\\" in cand:
            return m.group(0)
        cand = re.sub(r"\{([^{}]{1,8})\}", r"\1", cand)
        cand = re.sub(r"\s+", " ", cand).strip()
        if cand != inner:
            stats.cells_latex_simplified += 1
            return cand
        return m.group(0)

    return _INLINE_DOLLAR_RE.sub(_repl, cell_html)


def _is_header_like_row(cells: Sequence[Mapping[str, Any]]) -> bool:
    texts = [_strip_tags_text(str(c["html"])) for c in cells]
    non_empty = [t for t in texts if t]
    if not non_empty:
        return False
    if all(str(c["tag"]) == "th" for c in cells):
        return True
    numeric_cnt = sum(1 for t in non_empty if _NUMERIC_CELL_RE.match(t))
    if numeric_cnt == len(non_empty):
        return False
    has_letters = sum(1 for t in non_empty if re.search(r"[A-Za-z\u4e00-\u9fff]", t))
    return has_letters >= max(1, len(non_empty) // 2) and numeric_cnt <= len(non_empty) // 3


def _compute_row_widths(rows: Sequence[tuple[str, list[dict[str, Any]]]]) -> list[int]:
    active_spans: list[int] = []
    widths: list[int] = []
    for _sec, cells in rows:
        col = 0
        for cell in cells:
            while col < len(active_spans) and active_spans[col] > 0:
                col += 1
            cs = _parse_span(cell["attrs"].get("colspan", "1"))
            rs = _parse_span(cell["attrs"].get("rowspan", "1"))
            while len(active_spans) < col + cs:
                active_spans.append(0)
            for k in range(col, col + cs):
                active_spans[k] = max(active_spans[k], rs)
            col += cs
        occ_max = max((i + 1 for i, v in enumerate(active_spans) if v > 0), default=0)
        widths.append(max(col, occ_max))
        active_spans = [max(0, x - 1) for x in active_spans]
    return widths


def _render_cell(cell: Mapping[str, Any], *, force_th: bool = False) -> str:
    tag = "th" if force_th else str(cell["tag"])
    attrs = cell["attrs"]
    attr_parts: list[str] = []
    for k in ("colspan", "rowspan"):
        if k in attrs:
            v = _parse_span(attrs[k])
            if v > 1:
                attr_parts.append(f'{k}="{v}"')
    attr_s = (" " + " ".join(attr_parts)) if attr_parts else ""
    return f"<{tag}{attr_s}>{cell['html']}</{tag}>"


def enhance_html_tables_w3c(md: str, stats: DocumentPostprocV46Stats) -> str:
    """Promote structural table headers to `<thead>/<th>`, repair ragged grids, simplify cell symbols."""
    if "<table" not in md.lower():
        return md

    def _process_table(m: re.Match[str]) -> str:
        raw = m.group(0)
        # Skip nested tables to preserve complex markup verbatim
        if len(re.findall(r"<table\b", raw, re.IGNORECASE)) > 1:
            return raw
        parser = _SimpleTableParser()
        try:
            parser.feed(raw)
            parser.close()
        except Exception:
            return raw
        if len(parser.rows) < 2:
            return raw

        changed = False
        for _sec, cells in parser.rows:
            for c in cells:
                new_h = _simplify_cell_inline_latex(c["html"], stats)
                if new_h != c["html"]:
                    c["html"] = new_h
                    changed = True

        # Determine multi-level leading header rows if <thead> is absent
        n_head = 0
        if parser.has_thead:
            for sec, _cells in parser.rows:
                if sec == "thead":
                    n_head += 1
                else:
                    break
        else:
            max_probe = min(3, len(parser.rows) - 1)
            row0_cells = parser.rows[0][1]
            if _is_header_like_row(row0_cells):
                n_head = 1
                # Include continuation header rows covered by leading rowspan/colspan headers
                max_rs = max((_parse_span(c["attrs"].get("rowspan", "1")) for c in row0_cells), default=1)
                has_cs = any(_parse_span(c["attrs"].get("colspan", "1")) > 1 for c in row0_cells)
                if max_rs > 1:
                    n_head = min(max_rs, max_probe)
                elif has_cs and max_probe >= 2 and _is_header_like_row(parser.rows[1][1]):
                    n_head = 2
                if n_head > 0:
                    stats.tables_promoted_thead += 1
                    changed = True

        # Repair ragged row widths by padding missing trailing cells
        widths = _compute_row_widths(parser.rows)
        target_w = max(widths) if widths else 0
        if target_w > 0 and min(widths) < target_w:
            for idx, (_sec, cells) in enumerate(parser.rows):
                deficit = target_w - widths[idx]
                if deficit > 0:
                    pad_tag = "th" if idx < n_head else "td"
                    for _ in range(deficit):
                        cells.append({"tag": pad_tag, "attrs": {}, "html": ""})
                    changed = True
            stats.tables_grid_repaired += 1

        if not changed:
            return raw

        out: list[str] = ["<table>"]
        if n_head > 0:
            out.append("<thead>")
            for _sec, cells in parser.rows[:n_head]:
                out.append("<tr>" + "".join(_render_cell(c, force_th=True) for c in cells) + "</tr>")
            out.append("</thead>")
        body_rows = parser.rows[n_head:]
        if body_rows:
            out.append("<tbody>")
            for _sec, cells in body_rows:
                out.append("<tr>" + "".join(_render_cell(c, force_th=False) for c in cells) + "</tr>")
            out.append("</tbody>")
        out.append("</table>")
        return "\n".join(out)

    return _TABLE_RE.sub(_process_table, md)


# =============================================================================
# 2. KaTeX-Safe Math Sanitizer
# =============================================================================


def _sanitize_math_inner_conservative(expr: str) -> str:
    s = expr.strip()
    if not s:
        return s
    # Lossless stripping of non-rendering equation tags/labels
    s = re.sub(r"\\(?:label|tag\*?)\{[^{}]*\}", "", s)
    s = re.sub(r"\\(?:nonumber|notag|qed|hfill)\b", "", s)
    # KaTeX-incompatible operatorname* and delimiter punctuation after \right
    s = re.sub(r"\\operatorname\*\{", r"\\operatorname{", s)
    s = re.sub(r"\\right\s*([,;:])", r"\\right.\1", s)
    # Unbraced double sub/superscripts
    s = re.sub(r"([A-Za-z0-9\}])_([A-Za-z0-9])_([A-Za-z0-9])", r"\1_{\2_\3}", s)
    s = re.sub(r"([A-Za-z0-9\}])\^([A-Za-z0-9])\^([A-Za-z0-9])", r"\1^{\2^\3}", s)

    def _unspace_mathrm(m: re.Match[str]) -> str:
        inner = m.group(1)
        if re.fullmatch(r"(?:[A-Za-z]\s+){2,}[A-Za-z]~?", inner.strip()):
            trailing = "~" if inner.rstrip().endswith("~") else ""
            joined = re.sub(r"\s+", "", inner.rstrip("~"))
            return f"\\mathrm{{{joined}{trailing}}}"
        return m.group(0)

    s = re.sub(r"\\mathrm\{([^{}]{4,40})\}", _unspace_mathrm, s)
    s = re.sub(r"(?<!\\)#", r"\\#", s)
    if "&" in s and "\\begin{" not in s:
        s = re.sub(r"(?<!\\)&", r"\\&", s)
    opens = len(re.findall(r"(?<!\\)\{", s))
    closes = len(re.findall(r"(?<!\\)\}", s))
    if opens == closes + 1:
        s = s + "}"
    return s.strip()


def sanitize_katex_math_safe(md: str, stats: DocumentPostprocV46Stats) -> str:
    """Wrap bare equation envs and apply conservative KaTeX-safe normalizations."""
    parts = _MATH_BLOCK_RE.split(md)
    # Note: _MATH_BLOCK_RE has 2 capture groups -> split yields stride 3
    if "\\begin{" in md:
        rebuilt: list[str] = []
        pos = 0
        for m in _MATH_BLOCK_RE.finditer(md):
            seg = md[pos : m.start()]
            if "\\begin{" in seg:
                def _wrap_env(em: re.Match[str]) -> str:
                    stats.math_envs_wrapped += 1
                    return f"$$\n{em.group(1)}\n$$"

                seg = _UNWRAPPED_ENV_RE.sub(_wrap_env, seg)
            rebuilt.append(seg)
            rebuilt.append(m.group(0))
            pos = m.end()
        tail = md[pos:]
        if "\\begin{" in tail:
            def _wrap_env_tail(em: re.Match[str]) -> str:
                stats.math_envs_wrapped += 1
                return f"$$\n{em.group(1)}\n$$"

            tail = _UNWRAPPED_ENV_RE.sub(_wrap_env_tail, tail)
        rebuilt.append(tail)
        md = "".join(rebuilt)
    _ = parts

    def _repl_math(m: re.Match[str]) -> str:
        raw = m.group(0)
        if raw.startswith("$$"):
            d0, d1, inner = "$$", "$$", raw[2:-2]
        elif raw.startswith("\\["):
            d0, d1, inner = "\\[", "\\]", raw[2:-2]
        elif raw.startswith("\\("):
            d0, d1, inner = "\\(", "\\)", raw[2:-2]
        else:
            d0, d1, inner = "$", "$", raw[1:-1]
        cleaned = _sanitize_math_inner_conservative(inner)
        if cleaned != inner.strip():
            stats.math_sanitized += 1
            if d0 in {"$$", "\\["} and "\n" in inner:
                return f"{d0}\n{cleaned}\n{d1}"
            return f"{d0}{cleaned}{d1}"
        return raw

    return _MATH_BLOCK_RE.sub(_repl_math, md)


# =============================================================================
# 3. Upgraded Safe Visual H/F Selector v5.2 & Structural Hygiene
# =============================================================================


def _poly_aabb(poly: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    xs = [float(p[0]) for p in poly]
    ys = [float(p[1]) for p in poly]
    return (min(xs), min(ys), max(xs), max(ys))


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, aa + ab - inter)


def select_safe_hf_boxes_v52(
    blocks: Sequence[Mapping[str, Any]],
    page_width: float,
    page_height: float,
    *,
    core_conf: float = 0.28,
    aside_conf: float = 0.32,
    max_body_iou: float = 0.05,
    max_area_frac: float = 0.20,
) -> tuple[list[dict[str, Any]], list[tuple[float, float, float, float]]]:
    """Select safe running header/footer blocks without suppressing high-conf margin headers via weak text overlaps."""
    w = max(1.0, float(page_width))
    h = max(1.0, float(page_height))
    page_area = w * h

    prot_items: list[tuple[tuple[float, float, float, float], float, str]] = []
    for b in blocks:
        lbl = str(b.get("label") or b.get("category") or "")
        conf = float(b.get("confidence", 0.0))
        poly = b.get("polygon")
        if not poly and b.get("bbox"):
            x0, y0, x1, y1 = [float(v) for v in b["bbox"]]
            poly = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        if lbl in PROTECTED_LABELS and conf >= 0.35 and poly:
            prot_items.append((_poly_aabb(poly), conf, lbl))

    selected: list[dict[str, Any]] = []
    overridden: set[int] = set()

    for b in blocks:
        lbl = str(b.get("label") or b.get("category") or "")
        conf = float(b.get("confidence", 0.0))
        if lbl in HF_CORE_LABELS:
            if conf < core_conf:
                continue
        elif lbl in HF_MARGIN_LABELS:
            if conf < aside_conf:
                continue
        else:
            continue

        poly = b.get("polygon")
        if not poly and b.get("bbox"):
            x0, y0, x1, y1 = [float(v) for v in b["bbox"]]
            poly = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        if not poly:
            continue

        bx = _poly_aabb(poly)
        area_frac = ((bx[2] - bx[0]) * (bx[3] - bx[1])) / page_area
        if area_frac > max_area_frac:
            continue

        cx = 0.5 * (bx[0] + bx[2]) / w
        cy = 0.5 * (bx[1] + bx[3]) / h
        ny0, ny1 = bx[1] / h, bx[3] / h
        in_extreme_y = (ny1 <= 0.12) or (ny0 >= 0.88)

        if lbl in HF_MARGIN_LABELS and not (cx < 0.15 or cx > 0.85 or cy < 0.12 or cy > 0.88):
            continue

        blocked = False
        local_overrides: list[int] = []
        for pidx, (pb, pconf, plbl) in enumerate(prot_items):
            if _box_iou(bx, pb) >= max_body_iou:
                if (
                    lbl in HF_CORE_LABELS
                    and conf >= 0.70
                    and in_extreme_y
                    and area_frac <= 0.10
                    and plbl in {"text", "footnote"}
                    and pconf <= conf + 0.05
                ):
                    local_overrides.append(pidx)
                else:
                    blocked = True
                    break
        if blocked:
            continue

        overridden.update(local_overrides)
        selected.append(dict(b))

    protected_aabbs = [pb for pidx, (pb, _pc, _pl) in enumerate(prot_items) if pidx not in overridden]
    return selected, protected_aabbs


def _trim_consecutive_repetition_tail(md: str, stats: DocumentPostprocV46Stats) -> str:
    """Trim strictly consecutive VLM repetition-loop tails (never truncates structured catalogs)."""
    lines = md.splitlines()
    if len(lines) < 10:
        return md

    non_empty_idxs = [i for i, ln in enumerate(lines) if ln.strip()]
    if len(non_empty_idxs) < 8:
        return md

    # 1) >= 6 consecutive identical non-empty lines at tail
    tail_norm = [re.sub(r"\s+", " ", lines[i].strip()) for i in non_empty_idxs]
    last_val = tail_norm[-1]
    run = 1
    for k in range(len(tail_norm) - 2, -1, -1):
        if tail_norm[k] == last_val and len(last_val) >= 6:
            run += 1
        else:
            break
    if run >= 6:
        cut_line_idx = non_empty_idxs[len(tail_norm) - run + 1]
        stats.loops_trimmed += 1
        return "\n".join(lines[:cut_line_idx]).rstrip()

    # 2) >= 5 consecutive 2-line or 3-line repeating cycles at tail
    for period in (2, 3):
        if len(tail_norm) < period * 5:
            continue
        pat = tail_norm[-period:]
        if all(len(x) < 4 for x in pat):
            continue
        reps = 1
        idx = len(tail_norm) - 2 * period
        while idx >= 0 and tail_norm[idx : idx + period] == pat:
            reps += 1
            idx -= period
        if reps >= 5:
            first_rep_start = len(tail_norm) - reps * period
            cut_line_idx = non_empty_idxs[first_rep_start + period]
            stats.loops_trimmed += 1
            return "\n".join(lines[:cut_line_idx]).rstrip()

    return md


def hygiene_and_margin_cleanup(
    md: str,
    stats: DocumentPostprocV46Stats,
    *,
    layout_blocks: Sequence[Mapping[str, Any]] | None = None,
    page_width: float = 0.0,
    page_height: float = 0.0,
) -> str:
    """Apply outer fence unwrap, consecutive loop trim, pure-Latin stray CJK strip, and bare page-number strip."""
    s = md
    m_fence = _OUTER_FENCE_RE.match(s)
    if m_fence:
        s = m_fence.group(1)
        stats.fences_unwrapped += 1

    s = _trim_consecutive_repetition_tail(s, stats)

    # Pure-Latin stray CJK hallucination guard (>= 96% Latin letters across >= 80 letters)
    n_latin = len(_LATIN_CHAR_RE.findall(s))
    cjk_runs = list(_CJK_RUN_RE.finditer(s))
    n_cjk = sum(len(m.group(0)) for m in cjk_runs)
    if n_cjk > 0 and n_latin >= 80 and (n_latin / float(n_latin + n_cjk)) >= 0.96:
        s = _CJK_RUN_RE.sub("", s)
        stats.stray_cjk_removed += len(cjk_runs)

    # Standalone bare page-number line at top-1 or bottom-1 non-empty line
    lines = s.splitlines()
    non_empty = [i for i, ln in enumerate(lines) if ln.strip()]
    if len(non_empty) >= 3:
        top_idx = non_empty[0]
        if _BARE_PAGENUM_RE.match(lines[top_idx].strip()) and "<table" not in lines[top_idx].lower():
            lines[top_idx] = ""
            stats.bare_pagenums_removed += 1
        bot_idx = non_empty[-1]
        if bot_idx != top_idx and _BARE_PAGENUM_RE.match(lines[bot_idx].strip()) and "<table" not in lines[bot_idx].lower():
            lines[bot_idx] = ""
            stats.bare_pagenums_removed += 1
        s = "\n".join(lines).strip()

    # Optional layout-backed margin H/F text removal when blocks carry explicit text payloads
    if layout_blocks and page_width > 0 and page_height > 0:
        sel, _prot = select_safe_hf_boxes_v52(layout_blocks, page_width, page_height)
        hf_norms = {
            re.sub(r"\W+", "", str(b.get("text") or b.get("content") or "").lower())
            for b in sel
            if str(b.get("text") or b.get("content") or "").strip()
        }
        hf_norms.discard("")
        if hf_norms:
            out_lines: list[str] = []
            for ln in s.splitlines():
                ln_norm = re.sub(r"\W+", "", ln.lower())
                if ln_norm and ln_norm in hf_norms and "<table" not in ln.lower():
                    stats.margin_hf_removed += 1
                    continue
                out_lines.append(ln)
            s = "\n".join(out_lines).strip()

    return s


def apply_document_postproc_v46(
    md: str,
    *,
    layout_blocks: Sequence[Mapping[str, Any]] | None = None,
    page_width: float = 0.0,
    page_height: float = 0.0,
) -> tuple[str, dict[str, Any]]:
    """Run all general v4.6 document post-processing modules in canonical order."""
    stats = DocumentPostprocV46Stats()
    if not md or not md.strip():
        return md, stats.to_dict()
    cur = hygiene_and_margin_cleanup(
        md, stats, layout_blocks=layout_blocks, page_width=page_width, page_height=page_height
    )
    cur = enhance_html_tables_w3c(cur, stats)
    cur = sanitize_katex_math_safe(cur, stats)
    return cur, stats.to_dict()
