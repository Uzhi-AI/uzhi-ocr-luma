#!/usr/bin/env python3
"""Zero-LoRA Pure-Stdlib Document Refiner, P9c HTML Normalizer & Consensus Engine.

100% zero-overfitting, 100% pure Python stdlib (zero numpy/PIL/lxml/torch/external deps),
zero filename/dataset heuristics, zero GT peeking. Designed to drop directly onto ANY
single-weight zero-LoRA VLM OCR checkpoint and generalize across diverse document layouts.

Modules:
  - Module A: Strict Prose/RO Byte-Lock Wrapper (`apply_span_locked_refinement`,
    `splice_refined_spans_with_byte_lock`, `verify_prose_byte_lock`,
    `should_allow_stage0_geometry_mutation`). Guarantees 0 byte diff outside exact matched
    `<table>...</table>` and display-formula `$$...$$`/`\\[...\\]` spans.
  - Module B: `P9c` Universal Table HTML Grid & Hygiene Normalizer (`normalize_table_html_p9c`)
    + Display-Formula Span-Locked Hygiene (`normalize_display_formula_p9c`). Pure HTML5 DOM
    repairs (empty body/trailing `<tr></tr>` rowspan collapse, out-of-bounds rowspan clamping,
    single-banner header colspan deficit repair, trailing blank-filler row padding, malformed
    tag/attribute hygiene) with strict zero-text-deletion and idempotence guarantees.
  - Module C: Zero-LoRA High-Coverage Multi-Scale Table Consensus
    (`evaluate_zero_lora_v14plus_table_consensus`, `gate_cached_table_upgrade_zero_lora`,
    `check_zero_lora_table_safety`). Strictly bans blind single-crop `PA_v3` when
    `table_crop_lora_name == ""`, enforces H3 (row inflation <= 1.25x) + H4 (anti-empty-cell
    explosion) + H5 (no row drop on healthy v1) + H6 (LaTeX-invariant visible-text
    non-shrinkage) + H7 (anti same-scale crop echo), keeps Clean Single-Table Anti-Drift
    Guard, and safely unlocks damaged-v1 multi-view rescue, high-agreement cross-modal
    `v2h + v3/v3s` consensus, and strictly guarded dense-page content rescues.
"""

from __future__ import annotations

import collections
import difflib
import html as html_lib
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Compiled Regular Expressions (Pure Stdlib)
# ---------------------------------------------------------------------------

TABLE_RE = re.compile(r"<table\b[^>]*>[\s\S]*?</table>", re.IGNORECASE)
DISP_FORMULA_RE = re.compile(r"\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]")
RAW_TR_RE = re.compile(r"<tr\b", re.IGNORECASE)
EMPTY_TR_RE = re.compile(r"<tr\b[^>]*>\s*</tr>", re.IGNORECASE)
TAG_TOKEN_RE = re.compile(r"<(/?)([a-zA-Z][a-zA-Z0-9]*)\b([^>]*?)(/?)>", re.DOTALL)
ATTR_PAIR_RE = re.compile(
    r'([a-zA-Z_:][-a-zA-Z0-9_:.]*)(?:\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s"\'=<>`/]+)))?'
)
BBOX_IMG_RE = re.compile(r'<img\b[^>]*src\s*=\s*["\']?images/bbox_[^"\'>\s]+["\']?[^>]*/?>', re.IGNORECASE)
LITERAL_BS_N_RE = re.compile(
    r"\\n(?!(?:eq|e\b|u\b|abla|eg|i\b|ot|otin|atural|ormalsize|ewline|mid|leq|geq|less|gtr|"
    r"parallel|shortparallel|sim|cong|approx|vdash|Vdash|vDash|VDash|leftarrow|rightarrow|"
    r"leftrightarrow|Leftarrow|Rightarrow|Leftrightarrow|warrow|earrow|onumber|olimits|orm|icefrac)(?![a-zA-Z]))"
)
SPAN_ATTR_RAW_RE = re.compile(
    r'(\s+)(colspan|rowspan)\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s>"\']+))',
    re.IGNORECASE,
)
NUMERIC_SIG_STAR_CELL_RE = re.compile(
    r"(<t[dh]\b[^>]*>\s*)\$\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*\^\{\s*(\*{1,3})\s*\}\s*\$(\s*</t[dh]>)",
    re.IGNORECASE,
)
HTML_TAG_STRIP_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")
LATEX_TEXT_WRAPPER_RE = re.compile(
    r"\\(?:text|mathrm|mathbf|mathit|mathsf|mathtt|operatorname\*?|boldsymbol|rm|bf)\s*\{([^{}]*)\}"
)
LATEX_ENV_RE = re.compile(r"\\(begin|end)\{([^}]+)\}")
LATEX_LR_RE = re.compile(r"\\(left|right)(?![a-zA-Z])")
NUM_TOKEN_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?")
WORD_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9]+")

_TABLE_PLACEHOLDER = "\x00__LOCKED_TABLE__\x00"
_FORMULA_PLACEHOLDER = "\x00__LOCKED_FORMULA__\x00"
_ARROW_ALIASES: tuple[tuple[str, str], ...] = (
    (r"\larr", r"\leftarrow"),
    (r"\rarr", r"\rightarrow"),
    (r"\harr", r"\leftrightarrow"),
    (r"\lArr", r"\Leftarrow"),
    (r"\rArr", r"\Rightarrow"),
)

# ---------------------------------------------------------------------------
# Module A: Strict Prose/RO Byte-Lock Wrapper
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MarkdownSpan:
    """Character span for a table or outside-table display formula in Markdown."""

    kind: str  # "table" or "formula"
    index: int  # 0-based index within its kind
    start: int
    end: int
    text: str


def extract_locked_spans(md_text: str) -> tuple[list[MarkdownSpan], list[MarkdownSpan], list[MarkdownSpan]]:
    """Extract non-overlapping `<table>...</table>` spans and outside-table display-formula spans.

    Returns `(table_spans, formula_spans, all_spans_sorted)`.
    Display formulas embedded inside `<td>` cells belong to their enclosing table span,
    preventing double-mutation or overlap corruption.
    """
    if not md_text:
        return [], [], []
    table_spans: list[MarkdownSpan] = []
    for idx, m in enumerate(TABLE_RE.finditer(md_text)):
        table_spans.append(MarkdownSpan("table", idx, m.start(), m.end(), m.group(0)))

    formula_spans: list[MarkdownSpan] = []
    t_ptr = 0
    n_tbl = len(table_spans)
    f_idx = 0
    for m in DISP_FORMULA_RE.finditer(md_text):
        fs, fe = m.start(), m.end()
        while t_ptr < n_tbl and table_spans[t_ptr].end <= fs:
            t_ptr += 1
        if t_ptr < n_tbl and table_spans[t_ptr].start < fe and fs < table_spans[t_ptr].end:
            # Inside an HTML table cell -> governed by table span, not standalone formula span
            continue
        formula_spans.append(MarkdownSpan("formula", f_idx, fs, fe, m.group(0)))
        f_idx += 1

    all_spans = sorted([*table_spans, *formula_spans], key=lambda s: s.start)
    return table_spans, formula_spans, all_spans


def strip_tables_and_display_formulas(md_text: str) -> str:
    """Replace all table and outside-table display-formula spans with fixed sentinels.

    Two Markdown documents have identical prose, headings, lists, inline math, image tags,
    whitespace, and reading order IF AND ONLY IF their stripped forms are byte-equal.
    """
    if not md_text:
        return ""
    _, _, all_spans = extract_locked_spans(md_text)
    if not all_spans:
        return md_text
    out: list[str] = []
    cur = 0
    for sp in all_spans:
        out.append(md_text[cur : sp.start])
        out.append(_TABLE_PLACEHOLDER if sp.kind == "table" else _FORMULA_PLACEHOLDER)
        cur = sp.end
    out.append(md_text[cur:])
    return "".join(out)


def verify_prose_byte_lock(base_md: str, refined_md: str) -> bool:
    """Return True iff `refined_md` has ZERO byte differences vs `base_md` outside tables/display formulas."""
    return strip_tables_and_display_formulas(base_md) == strip_tables_and_display_formulas(refined_md)


def apply_span_locked_refinement(
    base_md: str,
    *,
    table_replacements: Mapping[int, str] | None = None,
    formula_replacements: Mapping[int, str] | None = None,
    table_transform: Callable[[int, str], str] | None = None,
    formula_transform: Callable[[int, str], str] | None = None,
    strict_verify: bool = True,
) -> str:
    """Apply table and display-formula updates strictly in-place with Prose/RO Byte-Lock.

    Any candidate replacement that would break the span delimiter structure (e.g., an empty
    string or nested/unclosed `<table>` / `$$` that alters downstream span count) is rejected
    in favor of the original span so the Prose/RO Byte-Lock invariant NEVER breaks.
    """
    if not base_md:
        return base_md
    _, _, all_spans = extract_locked_spans(base_md)
    if not all_spans:
        return base_md

    t_repl = table_replacements or {}
    f_repl = formula_replacements or {}

    out: list[str] = []
    cur = 0
    changed = False
    for sp in all_spans:
        out.append(base_md[cur : sp.start])
        cand = sp.text
        if sp.kind == "table":
            if sp.index in t_repl and t_repl[sp.index]:
                cand = t_repl[sp.index]
            if table_transform is not None:
                cand = table_transform(sp.index, cand)
            # Guard: replacement must remain a single valid <table>...</table> span
            if not cand or len(TABLE_RE.findall(cand)) != 1 or not TABLE_RE.fullmatch(cand.strip()):
                cand = sp.text
            else:
                cand = cand.strip()
        else:
            if sp.index in f_repl and f_repl[sp.index]:
                cand = f_repl[sp.index]
            if formula_transform is not None:
                cand = formula_transform(sp.index, cand)
            # Guard: replacement must remain a single valid display-formula span
            if not cand or len(DISP_FORMULA_RE.findall(cand)) != 1 or not DISP_FORMULA_RE.fullmatch(cand.strip()):
                cand = sp.text
            else:
                cand = cand.strip()
        if cand != sp.text:
            changed = True
        out.append(cand)
        cur = sp.end
    out.append(base_md[cur:])

    if not changed:
        return base_md
    rebuilt = "".join(out)
    if strict_verify and not verify_prose_byte_lock(base_md, rebuilt):
        return base_md
    return rebuilt


def splice_refined_spans_with_byte_lock(
    base_v1_md: str,
    refined_md: str,
    *,
    accept_table_fn: Callable[[int, str, str], str] | None = None,
    accept_formula_fn: Callable[[int, str, str], str] | None = None,
    apply_p9c_tables: bool = True,
    apply_formula_hygiene: bool = True,
) -> tuple[str, dict[str, int]]:
    """Splice table & display-formula upgrades from `refined_md` onto `base_v1_md` under Byte-Lock.

    Guarantees 100% prose and reading-order bit-exact preservation relative to `base_v1_md`.
    If table counts differ between `base_v1_md` and `refined_md`, tables are left untouched
    (or only P9c-normalized) rather than risking misaligned splicing; likewise for formulas.
    """
    stats: dict[str, int] = {
        "tables_upgraded": 0,
        "tables_p9c_fixed": 0,
        "formulas_upgraded": 0,
        "formulas_hygiene_fixed": 0,
    }
    base_tbls, base_fms, _ = extract_locked_spans(base_v1_md)
    ref_tbls, ref_fms, _ = extract_locked_spans(refined_md)

    table_repl: dict[int, str] = {}
    if len(base_tbls) == len(ref_tbls):
        for i, (bt, rt) in enumerate(zip(base_tbls, ref_tbls, strict=True)):
            if rt.text != bt.text:
                chosen = accept_table_fn(i, bt.text, rt.text) if accept_table_fn is not None else rt.text
                if chosen != bt.text:
                    table_repl[i] = chosen
                    stats["tables_upgraded"] += 1

    formula_repl: dict[int, str] = {}
    if len(base_fms) == len(ref_fms):
        for i, (bf, rf) in enumerate(zip(base_fms, ref_fms, strict=True)):
            if rf.text != bf.text:
                chosen = accept_formula_fn(i, bf.text, rf.text) if accept_formula_fn is not None else rf.text
                if chosen != bf.text:
                    formula_repl[i] = chosen
                    stats["formulas_upgraded"] += 1

    def _tbl_xform(_idx: int, tbl_html: str) -> str:
        if not apply_p9c_tables:
            return tbl_html
        fixed, rules = normalize_table_html_p9c(tbl_html)
        if rules and fixed != tbl_html:
            stats["tables_p9c_fixed"] += 1
        return fixed

    def _fm_xform(_idx: int, fm_span: str) -> str:
        if not apply_formula_hygiene:
            return fm_span
        fixed, rules = normalize_display_formula_p9c(fm_span)
        if rules and fixed != fm_span:
            stats["formulas_hygiene_fixed"] += 1
        return fixed

    out_md = apply_span_locked_refinement(
        base_v1_md,
        table_replacements=table_repl,
        formula_replacements=formula_repl,
        table_transform=_tbl_xform if apply_p9c_tables else None,
        formula_transform=_fm_xform if apply_formula_hygiene else None,
        strict_verify=True,
    )
    return out_md, stats


def should_allow_stage0_geometry_mutation(
    *,
    is_digital_clean_flag: bool,
    med_sat: float = 0.0,
    rgb_p50: float = 255.0,
    bg_range: float = 0.0,
    max_slide_sat: float = 15.0,
) -> tuple[bool, str]:
    """Live-engine Stage-0 guard preventing UVDoc/flat-field corruption on colored digital slides.

    Root cause:
      - Colored presentation slides (e.g. `rgb_p50=144, bg_range=104, med_sat=33.0`) triggered
        `uvdoc` + `stage0b_flat_field_shadow`, corrupting headings and prose on clean digital pages.
    """
    if is_digital_clean_flag:
        return False, "digital_clean_protected"
    if float(med_sat) >= float(max_slide_sat):
        return False, "colored_slide_or_poster_protected"
    if float(rgb_p50) >= 245.0 and float(bg_range) <= 35.0:
        return False, "uniform_bright_digital_page"
    return True, "allow_camera_restore"


def should_accept_table_free_lowres_p6_upgrade(
    v1_md: str,
    cand_md: str,
    *,
    width: int,
    height: int,
    n_pp_tables: int = 0,
    uvdoc_applied: bool = False,
    med_sat: float = 0.0,
    max_pixels: int = 620_000,
    max_med_sat: float = 15.0,
) -> tuple[bool, str]:
    """Guarded acceptance of 3x-upscaled P6 re-reads ONLY on table-free low-res pages.

    Universal zero-GT invariants (never touches table pages, colored slides, or UVDoc-warped pages):
      1. Strictly low-res (`0 < width * height < max_pixels`), un-warped, non-colored (`med_sat < max_med_sat`);
      2. Strictly table-free (`n_pp_tables == 0`, zero `<table>` in both `v1_md` and `cand_md`);
      3. Zero `<img src="images/bbox_..."/>` drops (`cand_imgs >= v1_imgs`);
      4. Zero display-formula count loss & preserves strict LaTeX balance;
      5. Non-collapsing visible text (`0.90 <= len_ratio <= 1.25`) AND genuine gain
         (either recovers additional display formula(s) OR non-shrinking visible text).
    """
    px = int(width) * int(height)
    if px <= 0 or px >= int(max_pixels):
        return False, "not_lowres"
    if uvdoc_applied:
        return False, "uvdoc_applied"
    if float(med_sat) >= float(max_med_sat):
        return False, "colored_slide_protected"
    if int(n_pp_tables) > 0 or TABLE_RE.search(v1_md or "") or TABLE_RE.search(cand_md or ""):
        return False, "has_tables"
    if not (cand_md or "").strip() or cand_md == v1_md:
        return False, "empty_or_identical"

    # Never drop valid inline bbox_ image tags
    if len(BBOX_IMG_RE.findall(cand_md)) < len(BBOX_IMG_RE.findall(v1_md)):
        return False, "bbox_img_drop"

    # Never drop display formulas or introduce unbalanced LaTeX
    v1_fms = DISP_FORMULA_RE.findall(v1_md)
    cand_fms = DISP_FORMULA_RE.findall(cand_md)
    if len(cand_fms) < len(v1_fms):
        return False, "display_formula_drop"
    v1_all_bal = all(is_strictly_balanced_latex_pure(f[2:-2]) for f in v1_fms)
    cand_all_bal = all(is_strictly_balanced_latex_pure(f[2:-2]) for f in cand_fms)
    if v1_all_bal and not cand_all_bal:
        return False, "display_formula_unbalanced"

    v1_chars = len(WS_RE.sub("", v1_md))
    cand_chars = len(WS_RE.sub("", cand_md))
    ratio = float(cand_chars) / float(max(1, v1_chars))
    max_ratio = 1.60 if len(cand_fms) > len(v1_fms) else 1.25
    if not (0.90 <= ratio <= max_ratio):
        return False, "text_ratio_drift"

    if len(cand_fms) > len(v1_fms):
        return True, "accept_table_free_lowres_p6_formula_recovery"
    if cand_chars >= v1_chars:
        return True, "accept_table_free_lowres_p6_text_recovery"
    return False, "lowres_p6_shrink_no_formula_gain"


# ---------------------------------------------------------------------------
# Module B: P9c Universal Table HTML Grid & Hygiene Normalizer (Pure Stdlib)
# ---------------------------------------------------------------------------


@dataclass
class _DomCell:
    tag: str
    attrs: list[tuple[str, str]]
    inner_html: str
    cs: int
    rs: int


@dataclass(frozen=True)
class TableDomHealth:
    """Pure-stdlib HTML5 table DOM structural health report (100% zero-GT)."""

    parseable: bool
    num_rows: int
    mode_cols: int
    min_cols: int
    max_cols: int
    is_ragged: bool
    has_empty_tr: bool
    has_body_or_trailing_empty_tr: bool
    has_rowspan_overflow: bool
    has_unclosed_tags: bool
    total_cells: int
    empty_cells: int
    nonempty_cells: int
    col_collapsed: bool
    is_healthy: bool
    failure_reasons: tuple[str, ...] = ()
    rowspan_count: int = 0
    colspan_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_attrs_raw(attr_str: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for m in ATTR_PAIR_RE.finditer(attr_str or ""):
        k = m.group(1).lower()
        v = (
            m.group(2)
            if m.group(2) is not None
            else (m.group(3) if m.group(3) is not None else (m.group(4) or ""))
        )
        out.append((k, v))
    return out


def _parse_span_value(val: str | None) -> int:
    if val is None:
        return 1
    m = re.search(r"\d+", str(val))
    if not m:
        return 1
    iv = int(m.group(0))
    return max(1, min(iv, 64))


def _cell_visible_text(inner_html: str) -> str:
    txt = html_lib.unescape(HTML_TAG_STRIP_RE.sub(" ", inner_html or ""))
    txt = txt.replace("\xa0", " ").replace("\u200b", "")
    return WS_RE.sub(" ", txt).strip()


def _table_visible_text_strict(table_html: str) -> str:
    txt = html_lib.unescape(HTML_TAG_STRIP_RE.sub("", table_html or ""))
    txt = txt.replace("\xa0", "").replace("\u200b", "")
    return WS_RE.sub("", txt)


def _cell_is_blank(cell: _DomCell) -> bool:
    return not _cell_visible_text(cell.inner_html)


def _parse_table_dom_lossless(table_html: str) -> tuple[str, list[list[_DomCell]], str] | None:
    """Losslessly parse a single flat `<table>...</table>` preserving exact inner cell HTML.

    Supports optional `<thead>`/`<tbody>`/`<tfoot>` wrappers (skipping wrapper tags while
    parsing `<tr>`/`<td>`/`<th>`), and returns `None` on nested tables or unclosed/malformed
    row/cell nesting so we NEVER corrupt complex/broken markup.
    """
    s = (table_html or "").strip()
    low = s.lower()
    if low.count("<table") != 1 or low.count("</table>") != 1:
        return None
    m_open = re.match(r"^\s*(<table\b[^>]*>)([\s\S]*)(</table>)\s*$", s, re.IGNORECASE)
    if not m_open:
        return None
    open_tag, body, close_tag = m_open.group(1), m_open.group(2), m_open.group(3)
    if re.search(r"</?(?:colgroup|caption)\b", body, re.IGNORECASE):
        return None

    rows: list[list[_DomCell]] = []
    cur_row: list[_DomCell] | None = None
    in_cell: tuple[str, list[tuple[str, str]], int] | None = None

    for m in TAG_TOKEN_RE.finditer(body):
        is_end = bool(m.group(1))
        t = m.group(2).lower()
        is_self_close = bool(m.group(4))
        if t in ("thead", "tbody", "tfoot"):
            continue
        if not is_end and t == "tr":
            if in_cell is not None or cur_row is not None:
                return None
            cur_row = []
        elif is_end and t == "tr":
            if in_cell is not None or cur_row is None:
                return None
            rows.append(cur_row)
            cur_row = None
        elif not is_end and t in ("td", "th"):
            if cur_row is None or in_cell is not None:
                return None
            attrs = _parse_attrs_raw(m.group(3))
            if is_self_close:
                ad = dict(attrs)
                cur_row.append(_DomCell(t, attrs, "", _parse_span_value(ad.get("colspan")), _parse_span_value(ad.get("rowspan"))))
            else:
                in_cell = (t, attrs, m.end())
        elif is_end and t in ("td", "th"):
            if in_cell is None or in_cell[0] != t or cur_row is None:
                return None
            ctag, attrs, cstart = in_cell
            inner = body[cstart : m.start()]
            ad = dict(attrs)
            cs = _parse_span_value(ad.get("colspan"))
            rs = _parse_span_value(ad.get("rowspan"))
            cur_row.append(_DomCell(ctag, attrs, inner, cs, rs))
            in_cell = None

    if cur_row is not None or in_cell is not None:
        return None
    return open_tag, rows, close_tag


def _build_occupancy_grid(
    rows: Sequence[Sequence[_DomCell]],
) -> tuple[dict[tuple[int, int], bool], list[int], list[int], bool]:
    """Compute HTML5 table occupancy grid `(occ, widths, occ_from_above, has_rowspan_overflow)`."""
    occ: dict[tuple[int, int], bool] = {}
    widths: list[int] = []
    occ_from_above: list[int] = []
    has_rs_overflow = False
    n_rows = len(rows)

    for ri, row in enumerate(rows):
        above_cnt = sum(1 for (rr, _cc) in occ if rr == ri)
        occ_from_above.append(above_cnt)
        col = 0
        row_end = 0
        for cell in row:
            while occ.get((ri, col)):
                col += 1
            if ri + cell.rs > n_rows:
                has_rs_overflow = True
            for dr in range(cell.rs):
                for dc in range(cell.cs):
                    occ[(ri + dr, col + dc)] = True
            col += cell.cs
            row_end = max(row_end, col)
        max_occ_c = max((cc + 1 for (rr, cc) in occ if rr == ri), default=0)
        widths.append(max(row_end, max_occ_c))

    return occ, widths, occ_from_above, has_rs_overflow


def _render_table_dom(open_tag: str, rows: Sequence[Sequence[_DomCell]], close_tag: str) -> str:
    row_parts: list[str] = []
    for row in rows:
        cell_parts: list[str] = []
        for cell in row:
            other = [(k, v) for k, v in cell.attrs if k not in ("colspan", "rowspan")]
            if cell.cs > 1:
                other.append(("colspan", str(cell.cs)))
            if cell.rs > 1:
                other.append(("rowspan", str(cell.rs)))
            attr_s = "".join(f' {k}="{html_lib.escape(v, quote=True)}"' for k, v in other)
            cell_parts.append(f"<{cell.tag}{attr_s}>{cell.inner_html}</{cell.tag}>")
        row_parts.append(f"<tr>{''.join(cell_parts)}</tr>")
    return f"{open_tag}{''.join(row_parts)}{close_tag}"


def analyze_table_html_dom(table_html: str) -> TableDomHealth:
    """Analyze HTML5 structural health of a single `<table>...</table>` (100% pure stdlib)."""
    s = (table_html or "").strip()
    low = s.lower()
    tr_o = len(RAW_TR_RE.findall(low))
    tr_c = low.count("</tr>")
    td_o = len(re.findall(r"<t[dh]\b", low))
    td_c = len(re.findall(r"</t[dh]>", low))
    tbl_o = len(re.findall(r"<table\b", low))
    tbl_c = low.count("</table>")
    unclosed = (tbl_o != tbl_c) or (tr_o != tr_c) or (td_o != td_c) or tbl_o == 0

    parsed = _parse_table_dom_lossless(s)
    if parsed is None:
        return TableDomHealth(
            parseable=False,
            num_rows=tr_o,
            mode_cols=0,
            min_cols=0,
            max_cols=0,
            is_ragged=True,
            has_empty_tr=bool(EMPTY_TR_RE.search(s)),
            has_body_or_trailing_empty_tr=bool(EMPTY_TR_RE.search(s)),
            has_rowspan_overflow=False,
            has_unclosed_tags=unclosed,
            total_cells=td_o,
            empty_cells=0,
            nonempty_cells=0,
            col_collapsed=False,
            is_healthy=False,
            failure_reasons=("unparseable_or_unclosed_html",),
        )

    _, rows, _ = parsed
    n_rows = len(rows)
    occ, widths, _occ_above, has_rs_overflow = _build_occupancy_grid(rows)
    nz = [w for w in widths if w > 0]
    mode_cols = collections.Counter(nz).most_common(1)[0][0] if nz else 0
    min_cols = min(nz) if nz else 0
    max_cols = max(nz) if nz else 0
    is_ragged = bool(nz and len(set(nz)) > 1)

    empty_row_idxs = [ri for ri, r in enumerate(rows) if len(r) == 0]
    has_empty = bool(empty_row_idxs)
    has_body_empty = any(
        (ri == n_rows - 1) or (ri >= 2) or (not any(occ.get((ri, cc)) for cc in range(max_cols + 1)))
        for ri in empty_row_idxs
    )

    total_cells = sum(len(r) for r in rows)
    empty_cells = sum(1 for r in rows for c in r if _cell_is_blank(c))
    nonempty_cells = total_cells - empty_cells
    rowspan_count = sum(1 for r in rows for c in r if c.rs > 1)
    colspan_count = sum(1 for r in rows for c in r if c.cs > 1)
    col_collapsed = bool(n_rows >= 4 and mode_cols <= 1 and max_cols <= 1)

    reasons: list[str] = []
    if unclosed:
        reasons.append("unclosed_tags")
    if is_ragged:
        reasons.append("ragged_grid")
    if has_empty:
        reasons.append("empty_tr")
    if has_rs_overflow:
        reasons.append("rowspan_overflow")
    if col_collapsed:
        reasons.append("col_collapsed")
    if n_rows < 2 or mode_cols < 2 or nonempty_cells < 4:
        reasons.append("small_grid")

    return TableDomHealth(
        parseable=True,
        num_rows=n_rows,
        mode_cols=mode_cols,
        min_cols=min_cols,
        max_cols=max_cols,
        is_ragged=is_ragged,
        has_empty_tr=has_empty,
        has_body_or_trailing_empty_tr=has_body_empty,
        has_rowspan_overflow=has_rs_overflow,
        has_unclosed_tags=unclosed,
        total_cells=total_cells,
        empty_cells=empty_cells,
        nonempty_cells=nonempty_cells,
        col_collapsed=col_collapsed,
        is_healthy=(len(reasons) == 0),
        failure_reasons=tuple(reasons),
        rowspan_count=rowspan_count,
        colspan_count=colspan_count,
    )


def has_table_repetition_loop_pure(table_html: str) -> bool:
    """Pure-stdlib detector for degenerate VLM table row/cell repetition loops."""
    parsed = _parse_table_dom_lossless(table_html or "")
    if parsed is None:
        return False
    _, rows, _ = parsed
    if not rows:
        return False

    # 1. Consecutive identical non-empty normalized rows (>= 6 in a row, >= 8 visible chars)
    row_sigs: list[str] = []
    for row in rows:
        sig = "|".join(_cell_visible_text(c.inner_html).lower() for c in row).strip("|")
        row_sigs.append(sig)

    run_len = 1
    for i in range(1, len(row_sigs)):
        if row_sigs[i] and len(row_sigs[i].replace("|", "")) >= 8 and row_sigs[i] == row_sigs[i - 1]:
            run_len += 1
            if run_len >= 6:
                return True
        else:
            run_len = 1

    # 2. Repeating 2-row cycle (>= 4 consecutive identical 2-row blocks, >= 10 chars)
    if len(row_sigs) >= 8:
        for start in range(len(row_sigs) - 7):
            b0 = row_sigs[start] + "\n" + row_sigs[start + 1]
            if len(b0.replace("|", "").replace("\n", "")) < 10:
                continue
            reps = 1
            k = start + 2
            while k + 1 < len(row_sigs) and (row_sigs[k] + "\n" + row_sigs[k + 1]) == b0:
                reps += 1
                if reps >= 4:
                    return True
                k += 2

    # 3. Single-cell long-token runaway repetition (>= 6 consecutive repeats of >= 12-char chunk)
    for row in rows:
        for cell in row:
            vis = _cell_visible_text(cell.inner_html)
            if len(vis) >= 72 and re.search(r"(.{12,48}?)\1{5,}", vis):
                return True
    return False


def _sanitize_span_attr_match(m: re.Match[str]) -> str:
    ws, attr = m.group(1), m.group(2).lower()
    raw_val = (m.group(3) or m.group(4) or m.group(5) or "").strip()
    m_int = re.search(r"\d+", raw_val)
    if not m_int:
        return ""
    val = int(m_int.group(0))
    if val <= 1:
        return ""
    clamped = min(val, 64)
    return f'{ws}{attr}="{clamped}"'


def normalize_table_html_p9c(table_html: str) -> tuple[str, list[str]]:
    """`P9c` Universal Pure-Stdlib Table HTML Grid & Hygiene Normalizer.

    Applies ONLY provably valid, 100% general HTML5 DOM structural repairs with:
      - Zero text deletion (strictly verified against input visible text);
      - 100% idempotence (`normalize_table_html_p9c(out) == (out, [])`);
      - Minimal invasiveness (already-clean tables are returned byte-for-byte unchanged).

    Rules:
      - P9c-5: Unclosed `</table>`, stray `images/bbox_` `<img>`, malformed/redundant span
        attrs (`colspan="1"`, `<=0`, `>64`), literal `\\n` (not LaTeX) inside cells.
      - P9c-1: Collapse unspanned, trailing (`r == n_rows - 1`), or body (`r >= 2`) empty
        `<tr></tr>` rows by decrementing covering `rowspan`s and removing the ghost `<tr></tr>`
        (deliberately preserving row-0/row-1 all-rowspan header `<tr></tr>` per `empty_tr_row_drop`).
      - P9c-2: Clamp out-of-bounds `rowspan` exceeding table bottom (`r + rowspan <= n_rows`).
      - P9c-3a: Single trailing banner-cell `colspan` deficit (`mode_w >= 3`, `max_w == mode_w`,
        `>= 75%` rows at `mode_w`, row has 1 spanning cell at last position with `rowspan == 1`
        and deficit `1` or `2` when `colspan >= 3`).
      - P9c-3b: Single-cell full-row top/banner `colspan` repair (`len(row) == 1`, `ri == 0`
        or `cs >= 2`, `rs == 1`, zero coverage from above, non-empty text -> `cs = mode_w`).
      - P9c-4: Trailing blank-filler row padding (`n_rows >= 4`, `mode_w >= 3`, `>= 80%` rows
        at `mode_w`, `max_w == mode_w`, short row `w == mode_w - 1` ending in `>= 2` consecutive
        single-span blank `<td></td>` cells -> append 1 `<td></td>`).
    """
    orig = (table_html or "").strip()
    if not orig or "<table" not in orig.lower():
        return table_html, []

    rules: list[str] = []
    cur = orig

    # --- P9c-5a: Close missing trailing </table> when table body has closed rows ---
    low = cur.lower()
    if "<table" in low and "</table>" not in low and "</tr>" in low:
        cur = cur.rstrip() + "</table>"
        rules.append("p9c_close_missing_table_tag")

    # --- P9c-5b: Strip illegal images/bbox_ <img> inside <table> ---
    if "images/bbox_" in cur:
        nxt = BBOX_IMG_RE.sub("", cur)
        if nxt != cur:
            cur = nxt
            rules.append("p9c_strip_bbox_img_in_table")

    # --- P9c-5c: Normalize malformed / redundant colspan="1" / rowspan="1" / >64 spans ---
    if "span" in cur.lower():
        nxt = SPAN_ATTR_RAW_RE.sub(_sanitize_span_attr_match, cur)
        if nxt != cur:
            cur = nxt
            rules.append("p9c_sanitize_span_attrs")

    # --- P9c-5d: Replace stray literal \n (not LaTeX command like \neq/\nu/\nabla) ---
    if "\\n" in cur and LITERAL_BS_N_RE.search(cur):
        nxt = LITERAL_BS_N_RE.sub(" ", cur)
        if nxt != cur:
            cur = nxt
            rules.append("p9c_fix_literal_backslash_n")

    # --- P9c-5e: Unescape unnecessary apostrophe HTML entities (&#x27; / &#39;) in cell text ---
    if "&#x27;" in cur or "&#39;" in cur:
        nxt = cur.replace("&#x27;", "'").replace("&#39;", "'")
        if nxt != cur:
            cur = nxt
            rules.append("p9c_unescape_apostrophe_entity")

    # --- P9c-5f: Unwrap LaTeX significance-star superscripts on plain numeric cells ($1.110^{***}$ -> 1.110***) ---
    if "^" in cur and "*" in cur and "$" in cur:
        star_matches = NUMERIC_SIG_STAR_CELL_RE.findall(cur)
        if len(star_matches) >= 4:
            nxt = NUMERIC_SIG_STAR_CELL_RE.sub(r"\1\2\3\4", cur)
            if nxt != cur:
                cur = nxt
                rules.append("p9c_unwrap_numeric_significance_stars")

    # --- P9c-5i: Unescape &lt;/&gt; entities strictly inside $ ... $ inline math inside table cells ---
    if "$" in cur and ("&lt;" in cur or "&gt;" in cur):
        def _unesc_math_lt_gt(m: re.Match[str]) -> str:
            inner = m.group(1)
            return "$" + inner.replace("&lt;", "<").replace("&gt;", ">") + "$"

        nxt = re.sub(r"\$([^$\n]{1,240})\$", _unesc_math_lt_gt, cur)
        if nxt != cur:
            cur = nxt
            rules.append("p9c_unescape_math_lt_gt_entity")

    # --- P9c-5j: Unwrap redundant double braces {{...}} inside $ ... $ math inside table cells ---
    if "$" in cur and "{{" in cur and "}}" in cur:
        def _unwrap_math_dbrace(m: re.Match[str]) -> str:
            inner = m.group(1)
            while True:
                ninner = re.sub(r"\{\{([^{}$]{1,80})\}\}", r"{\1}", inner)
                if ninner == inner:
                    break
                inner = ninner
            return "$" + inner + "$"

        nxt = re.sub(r"\$([^$\n]{1,240})\$", _unwrap_math_dbrace, cur)
        if nxt != cur:
            cur = nxt
            rules.append("p9c_unwrap_table_math_double_braces")

    expected_visible = _table_visible_text_strict(cur)

    # --- DOM-level structural grid repairs (P9c-1 .. P9c-4) ---
    parsed = _parse_table_dom_lossless(cur)
    if parsed is None:
        return (cur, list(dict.fromkeys(rules))) if rules else (table_html, [])

    open_tag, rows, close_tag = parsed
    if not rows:
        return (cur, list(dict.fromkeys(rules))) if rules else (table_html, [])

    dom_changed = False

    # P9c-1: Collapse unspanned, trailing (r == n_rows - 1), or body (r >= 2) empty <tr></tr>
    while True:
        occ, _widths, occ_above, _ = _build_occupancy_grid(rows)
        n_rows = len(rows)
        target_empty: int | None = None
        for ri, row in enumerate(rows):
            if len(row) != 0:
                continue
            is_unspanned = occ_above[ri] == 0
            is_trailing = ri == n_rows - 1
            is_body_row = ri >= 2
            if is_unspanned or is_trailing or is_body_row:
                target_empty = ri
                break
        if target_empty is None:
            break
        for ri in range(target_empty):
            for cell in rows[ri]:
                if ri + cell.rs > target_empty:
                    cell.rs = max(1, cell.rs - 1)
        rows.pop(target_empty)
        dom_changed = True
        rules.append("p9c_empty_tr_collapse")

    # P9c-2: Clamp out-of-bounds rowspan exceeding bottom of table
    n_rows = len(rows)
    for ri, row in enumerate(rows):
        max_rs = n_rows - ri
        for cell in row:
            if cell.rs > max_rs:
                cell.rs = max(1, max_rs)
                dom_changed = True
                rules.append("p9c_rowspan_clamp")

    # P9c-3a & P9c-3b: Banner header colspan deficit repairs
    occ, widths, occ_above, _ = _build_occupancy_grid(rows)
    nz = [w for w in widths if w > 0]
    if n_rows >= 3 and nz and len(set(nz)) > 1:
        cnt = collections.Counter(nz)
        mode_w, mode_cnt = cnt.most_common(1)[0]
        max_w = max(nz)
        if mode_w >= 2 and max_w == mode_w and mode_cnt >= max(2, int(0.75 * n_rows)):
            for ri, row in enumerate(rows):
                w_r = widths[ri]
                delta = mode_w - w_r
                if delta <= 0 or not row:
                    continue
                # P9c-3b: Single-cell full-width top/banner row
                if (
                    len(row) == 1
                    and occ_above[ri] == 0
                    and row[0].rs == 1
                    and (ri == 0 or row[0].cs >= 2)
                    and not _cell_is_blank(row[0])
                ):
                    row[0].cs = mode_w
                    dom_changed = True
                    rules.append("p9c_single_cell_banner_colspan_fix")
                    continue
                # P9c-3a: Single trailing banner cell with colspan >= 2 short by 1 (or 2 if cs >= 3)
                if mode_w >= 3:
                    span_idxs = [ci for ci, c in enumerate(row) if c.cs >= 2]
                    if len(span_idxs) == 1 and span_idxs[0] == len(row) - 1:
                        last_c = row[-1]
                        if (
                            last_c.rs == 1
                            and (delta == 1 or (delta == 2 and last_c.cs >= 3))
                            and not any(occ.get((ri, cc)) for cc in range(w_r, mode_w))
                        ):
                            last_c.cs += delta
                            dom_changed = True
                            rules.append("p9c_single_banner_colspan_fix")

    # P9c-4: Trailing blank-filler row padding on flat rows (occ_above == 0, all rs == 1,
    # short by 1 with >=2 trailing blank single-span cells; skips rows inside vertical rowspans!)
    occ, widths, occ_above, _ = _build_occupancy_grid(rows)
    nz = [w for w in widths if w > 0]
    if n_rows >= 4 and nz and len(set(nz)) > 1:
        cnt = collections.Counter(nz)
        mode_w, mode_cnt = cnt.most_common(1)[0]
        max_w = max(nz)
        if mode_w >= 3 and max_w == mode_w and mode_cnt >= max(3, int(0.80 * n_rows)):
            for ri, row in enumerate(rows):
                if (
                    widths[ri] == mode_w - 1
                    and occ_above[ri] == 0
                    and len(row) >= 3
                    and all(c.rs == 1 for c in row)
                    and row[-1].cs == 1
                    and _cell_is_blank(row[-1])
                    and row[-2].cs == 1
                    and _cell_is_blank(row[-2])
                    and not occ.get((ri, mode_w - 1))
                ):
                    row.append(_DomCell(row[-1].tag, [], "", 1, 1))
                    dom_changed = True
                    rules.append("p9c_trailing_blank_filler_pad")

    # P9c-5g: Tighten spurious OCR spaces inside standalone formatted numeric cells
    # (e.g. `187, 981, 372. 95` -> `187,981,372.95`), strictly limited to single-number cells
    # with zero HTML tags or LaTeX so prose and comma-separated lists are never mutated.
    _spaced_num_cell_re = re.compile(
        r"^(\s*[-+(]?\s*[$¥€£]?\s*)(\d{1,3}(?:,\s*\d{3})+(?:\.\s*\d+)?|\d+\.\s+\d+)(\s*%?\)?\s*)$"
    )
    for row in rows:
        for cell in row:
            raw_inner = cell.inner_html
            if ("<" in raw_inner) or ("$" in raw_inner and raw_inner.count("$") >= 2) or ("\\" in raw_inner):
                continue
            if (", " not in raw_inner) and (". " not in raw_inner):
                continue
            m_num = _spaced_num_cell_re.match(raw_inner)
            if m_num is not None:
                compact_num = re.sub(r"([,\.])\s+(?=\d)", r"\1", m_num.group(2))
                new_inner = f"{m_num.group(1)}{compact_num}{m_num.group(3)}"
                if new_inner != raw_inner:
                    cell.inner_html = new_inner
                    dom_changed = True
                    rules.append("p9c_numeric_cell_spacing_fix")

    # P9c-5h: Universal financial thousands-separator & decimal hygiene.
    # Targets standalone 2-decimal accounting numbers where OCR misread thousands commas as
    # dots and/or whitespace (e.g. `5 694 613 345.14` -> `5,694,613,345.14`,
    # `5,694 613.345.14` -> `5,694,613,345.14`, `1.029,191,174.67` -> `1,029,191,174.67`,
    # `37.099.364.73` -> `37,099,364.73`). Normalizes every inner 3-digit-group separator
    # to `,` while preserving the final `.\d{2}` decimal, and strictly skipping dates,
    # version numbers, section numbers, IP addresses, formulas, HTML tags, and prose.
    _financial_thousands_re = re.compile(
        r"^(\s*[-+(]?\s*[$¥€£]?\s*)(\d{1,3}(?:(?:,\s*|\.\s*|\s+)\d{3})+\.\d{2})(\s*%?\)?\s*)$"
    )
    _financial_sep_re = re.compile(r",\s*|\.\s*|\s+")
    p9c_5h_dots_to_commas = 0
    p9c_5h_spaces_to_commas = 0
    for row in rows:
        for cell in row:
            raw_inner = cell.inner_html
            if ("<" in raw_inner) or ("$" in raw_inner and raw_inner.count("$") >= 2) or ("\\" in raw_inner):
                continue
            if "." not in raw_inner:
                continue
            m_fin = _financial_thousands_re.match(raw_inner)
            if m_fin is not None:
                core = m_fin.group(2)
                int_part, frac_part = core.rsplit(".", 1)
                if not re.search(r"[.\s]", int_part):
                    continue
                seps = _financial_sep_re.findall(int_part)
                dots_in_int = sum(1 for sep in seps if sep.startswith("."))
                spaces_in_int = sum(1 for sep in seps if not sep.startswith(",") and not sep.startswith("."))
                if dots_in_int == 0 and spaces_in_int == 0:
                    continue
                fixed_int = _financial_sep_re.sub(",", int_part)
                fixed_core = f"{fixed_int}.{frac_part}"
                new_inner = f"{m_fin.group(1)}{fixed_core}{m_fin.group(3)}"
                if new_inner != raw_inner:
                    cell.inner_html = new_inner
                    p9c_5h_dots_to_commas += dots_in_int
                    p9c_5h_spaces_to_commas += spaces_in_int
                    dom_changed = True
                    rules.append("p9c_financial_thousands_dot_fix")

    if not dom_changed and not rules:
        return table_html, []

    out = _render_table_dom(open_tag, rows, close_tag) if dom_changed else cur

    # Hard zero-text-deletion invariant check (preserving exact character/digit sequence
    # while accounting for provably valid `.`/space -> `,` thousands-separator fixes in P9c-5h).
    out_visible = _table_visible_text_strict(out)
    if p9c_5h_dots_to_commas > 0 or p9c_5h_spaces_to_commas > 0:
        vis_ok = (
            out_visible.replace(",", "").replace(".", "") == expected_visible.replace(",", "").replace(".", "")
            and len(out_visible) == len(expected_visible) + p9c_5h_spaces_to_commas
            and out_visible.count(",") == expected_visible.count(",") + p9c_5h_dots_to_commas + p9c_5h_spaces_to_commas
            and expected_visible.count(".") == out_visible.count(".") + p9c_5h_dots_to_commas
            and (
                p9c_5h_spaces_to_commas > 0
                or out_visible.replace(",", ".") == expected_visible.replace(",", ".")
            )
        )
    else:
        vis_ok = out_visible == expected_visible
    if not vis_ok:
        return (
            (
                cur,
                [
                    r
                    for r in dict.fromkeys(rules)
                    if not r.startswith("p9c_empty")
                    and "colspan" not in r
                    and "pad" not in r
                    and "clamp" not in r
                    and r != "p9c_financial_thousands_dot_fix"
                ],
            )
            if cur != orig
            else (table_html, [])
        )

    return out, list(dict.fromkeys(rules))


# ---------------------------------------------------------------------------
# Module B2: Pure-Stdlib Display-Formula Span-Locked Compile Hygiene
# ---------------------------------------------------------------------------


def is_strictly_balanced_latex_pure(latex: str) -> bool:
    """Pure-stdlib strict LaTeX balance check (braces, LIFO envs, ordered `\\left/\\right`)."""
    s = (latex or "").strip()
    if not s:
        return False
    # Braces (escape-aware)
    depth = 0
    i = 0
    n = len(s)
    while i < n:
        if s[i] == "\\":
            i += 2
            continue
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth < 0:
                return False
        i += 1
    if depth != 0:
        return False
    # LIFO begin/end environments
    env_stack: list[str] = []
    for m in LATEX_ENV_RE.finditer(s):
        kind, env = m.group(1), m.group(2).strip()
        if kind == "begin":
            env_stack.append(env)
        else:
            if not env_stack or env_stack[-1] != env:
                return False
            env_stack.pop()
    if env_stack:
        return False
    # Ordered and TeX-scope-aware \left / \right balance
    lr_depth = 0
    for m in LATEX_LR_RE.finditer(s):
        lr_depth += 1 if m.group(1) == "left" else -1
        if lr_depth < 0:
            return False
    if lr_depth != 0:
        return False
    if (r"\left" in s or r"\right" in s) and _has_lr_depth_mismatch_tex(s):
        return False
    return True


_OPT_ARG_FONT_ATOM_RE = re.compile(
    r"(\\(?:sqrt|xrightarrow|xleftarrow|overset|underset)\s*\[[^\]]*\])\s*"
    r"(\\(?:mathrm|mathbf|mathsf|mathit|mathtt|mathnormal|mathbb|mathcal|mathfrak|"
    r"vec|bar|hat|tilde|dot|ddot|widehat|widetilde|overline)\{[A-Za-z0-9]\})"
)
_SINGLE_ATOM_OVERARROW_RE = re.compile(r"\\overrightarrow\s*\{\s*([A-Za-z])\s*\}")
_BOX_CMD_RE = re.compile(r"\\Box(?![A-Za-z])")
_TRIPLE_BRACE_CELL_RE = re.compile(r"\{\{\{([^{}]+(?:\{[^{}]*\}[^{}]*)*)\}\}\}")
_WRAPPED_HLINE_RE = re.compile(r"\{\s*\\hline\s+([^{}]+?)\}")
_TEX_LENGTH_OPT_RE = re.compile(
    r"^\[\s*[-+]?(?:\d+(?:\.\d*)?|\.\d+)\s*(?:pt|pc|in|bp|cm|mm|dd|cc|sp|em|ex|mu)\s*\]"
)
_PREMATURE_BRACE_DELIM_RE = re.compile(
    r"(?<!\\)\}\s*(\\(?:big|Big|bigg|Bigg|bigr|Bigr|biggr|Biggr|right)\s*"
    r"(?:[)\]|.]|\\\}|\\rangle|\\rceil|\\rfloor|\\rvert|\\rVert|\\rbrack|\\rbrace))\s*(?<!\\)\}"
)
_CROSSING_RIGHT_BRACE_RE = re.compile(
    r"(?<!\\)\}\s*(\\right\s*(?:[)\]|.]|\\\}|\\rangle|\\rceil|\\rfloor|\\rvert|\\rVert|\\rbrack|\\rbrace))"
)
_DOUBLE_SCRIPT_RE = re.compile(
    r"(?<![\\{])([A-Za-z0-9]|\\[A-Za-z]+)([\^_])(\{[^{}]+\}|[A-Za-z0-9])\2(\{[^{}]+\}|[A-Za-z0-9])"
)
_TEXT_LIKE_MACROS: frozenset[str] = frozenset(
    {
        "text",
        "textrm",
        "textbf",
        "textit",
        "textsf",
        "texttt",
        "textnormal",
        "mbox",
        "hbox",
        "operatorname",
        "tag",
        "label",
    }
)
_AMP_ALLOWED_ENVS: frozenset[str] = frozenset(
    {
        "aligned",
        "align",
        "align*",
        "alignedat",
        "alignat",
        "alignat*",
        "flalign",
        "flalign*",
        "xalignat",
        "xalignat*",
        "xxalignat",
        "eqnarray",
        "eqnarray*",
        "split",
        "array",
        "tabular",
        "matrix",
        "pmatrix",
        "bmatrix",
        "Bmatrix",
        "vmatrix",
        "Vmatrix",
        "matrix*",
        "pmatrix*",
        "bmatrix*",
        "Bmatrix*",
        "vmatrix*",
        "Vmatrix*",
        "smallmatrix",
        "cases",
        "dcases",
        "rcases",
        "drcases",
        "cases*",
        "dcases*",
        "subarray",
        "CD",
    }
)
_VALID_LR_DELIMS: frozenset[str] = frozenset(
    {
        "(",
        ")",
        "[",
        "]",
        "|",
        ".",
        "/",
        r"\{",
        r"\}",
        r"\|",
        r"\langle",
        r"\rangle",
        r"\lfloor",
        r"\rfloor",
        r"\lceil",
        r"\rceil",
        r"\lvert",
        r"\rvert",
        r"\lVert",
        r"\rVert",
        r"\vert",
        r"\Vert",
        r"\lbrack",
        r"\rbrack",
        r"\lbrace",
        r"\rbrace",
        r"\uparrow",
        r"\downarrow",
        r"\updownarrow",
        r"\Uparrow",
        r"\Downarrow",
        r"\Updownarrow",
        r"\backslash",
    }
)
_TALL_MATH_TOKENS: frozenset[str] = frozenset(
    {
        r"\frac",
        r"\dfrac",
        r"\tfrac",
        r"\cfrac",
        r"\sum",
        r"\prod",
        r"\coprod",
        r"\int",
        r"\iint",
        r"\iiint",
        r"\oint",
        r"\lim",
        r"\sqrt",
        r"\binom",
        r"\dbinom",
        r"\tbinom",
        r"\begin",
        r"\end",
        r"\substack",
        r"\overset",
        r"\underset",
        r"\stackrel",
        r"\middle",
        r"\displaystyle",
        r"\over",
        r"\choose",
        r"\cases",
        r"\matrix",
        r"\pmatrix",
        r"\bmatrix",
        r"\vmatrix",
        r"\big",
        r"\Big",
        r"\bigg",
        r"\Bigg",
        r"\bigl",
        r"\bigr",
        r"\Bigl",
        r"\Bigr",
        r"\biggl",
        r"\biggr",
        r"\Biggl",
        r"\Biggr",
        r"\\",
    }
)
_ALIGN_REL_AFTER_AMP_RE = re.compile(
    r"^\s*&\s*(?:[=<>+\-]|\\(?:leq?|geq?|leqslant|geqslant|approx|equiv|neq?|sim|simeq|"
    r"cong|propto|to|Rightarrow|implies|iff|in|subset|subseteq)\b)"
)


def _find_matching_brace_tex(s: str, open_pos: int) -> int:
    if open_pos < 0 or open_pos >= len(s) or s[open_pos] != "{":
        return -1
    depth = 0
    i = open_pos
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _find_text_macro_spans_tex(s: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] == "\\":
            m = re.match(r"\\([A-Za-z]+)", s[i:])
            if m and m.group(1) in _TEXT_LIKE_MACROS:
                j = i + len(m.group(0))
                while j < n and s[j].isspace():
                    j += 1
                if j < n and s[j] == "{":
                    end = _find_matching_brace_tex(s, j)
                    if end != -1:
                        spans.append((i, end + 1))
                        i = end + 1
                        continue
            i += 2 if i + 1 < n else 1
            continue
        i += 1
    return spans


def _pos_in_spans_tex(pos: int, spans: Sequence[tuple[int, int]]) -> bool:
    return any(a <= pos < b for a, b in spans)


def _scan_brace_balance_tex(s: str) -> tuple[int, int]:
    depth = 0
    min_depth = 0
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < min_depth:
                min_depth = depth
        i += 1
    return depth, min_depth


def _read_lr_delim_tex(s: str, pos: int) -> tuple[str, int]:
    n = len(s)
    j = pos
    while j < n and s[j].isspace():
        j += 1
    if j >= n:
        return "", j
    if s[j] == "\\":
        m = re.match(r"\\(?:[A-Za-z]+|.)", s[j:])
        if m:
            return m.group(0), j + len(m.group(0))
    return s[j], j + 1


_LR_ENV_BOUNDARY_RE = re.compile(r"\\(begin|end)\s*\{([A-Za-z*]+)\}")


def _scan_lr_tokens_tex(s: str) -> list[dict[str, Any]]:
    tokens: list[dict[str, Any]] = []
    # Track exact TeX math group scopes: brace `{...}`, `\begin{...}...\end{...}`,
    # alignment cells (`&` / `\\` inside environments), and `\begingroup...\endgroup`.
    scope_stack: list[list[Any]] = [["root", 0, 0]]
    scope_ends: dict[tuple[tuple[str, int, int], ...], int] = {}
    next_id = 1
    depth = 0
    i = 0
    n = len(s)

    def _cur_scope() -> tuple[tuple[str, int, int], ...]:
        return tuple((str(f[0]), int(f[1]), int(f[2])) for f in scope_stack)

    while i < n:
        ch = s[i]
        if ch == "\\":
            em = _LR_ENV_BOUNDARY_RE.match(s, i)
            if em:
                if em.group(1) == "begin":
                    scope_stack.append(["env", next_id, 0])
                    next_id += 1
                else:
                    while len(scope_stack) > 1 and scope_stack[-1][0] != "env":
                        scope_ends.setdefault(_cur_scope(), i)
                        scope_stack.pop()
                    if len(scope_stack) > 1 and scope_stack[-1][0] == "env":
                        scope_ends.setdefault(_cur_scope(), i)
                        scope_stack.pop()
                i = em.end()
                continue
            if i + 1 < n and s[i + 1] == "\\":
                if scope_stack[-1][0] == "env":
                    scope_ends.setdefault(_cur_scope(), i)
                    scope_stack[-1][2] += 1
                i += 2
                continue
            m = re.match(r"\\([A-Za-z]+|.)", s[i:])
            if m:
                cmd = m.group(0)
                if cmd == r"\begingroup":
                    scope_stack.append(["group", next_id, 0])
                    next_id += 1
                    i += len(cmd)
                    continue
                if cmd == r"\endgroup":
                    if len(scope_stack) > 1 and scope_stack[-1][0] == "group":
                        scope_ends.setdefault(_cur_scope(), i)
                        scope_stack.pop()
                    i += len(cmd)
                    continue
                if cmd in (r"\left", r"\right"):
                    delim, delim_end = _read_lr_delim_tex(s, i + len(cmd))
                    tokens.append(
                        {
                            "kind": "left" if cmd == r"\left" else "right",
                            "start": i,
                            "cmd_end": i + len(cmd),
                            "delim": delim,
                            "delim_end": delim_end,
                            "depth": depth,
                            "scope": _cur_scope(),
                            "valid_delim": delim in _VALID_LR_DELIMS,
                        }
                    )
                    i = delim_end
                    continue
                i += len(cmd)
                continue
        if ch == "{":
            depth += 1
            scope_stack.append(["brace", next_id, 0])
            next_id += 1
        elif ch == "}":
            depth -= 1
            if len(scope_stack) > 1 and scope_stack[-1][0] == "brace":
                scope_ends.setdefault(_cur_scope(), i)
                scope_stack.pop()
        elif ch == "&":
            if scope_stack[-1][0] == "env":
                scope_ends.setdefault(_cur_scope(), i)
                scope_stack[-1][2] += 1
        i += 1

    for tok in tokens:
        tok["scope_end"] = scope_ends.get(tok["scope"], n)
    return tokens


def _has_tall_construct_tex(fragment: str) -> bool:
    if "&" in fragment or r"\\" in fragment:
        return True
    for tok in re.findall(r"\\[A-Za-z]+|\\\\", fragment):
        if tok in _TALL_MATH_TOKENS:
            return True
    if "^" in fragment and "_" in fragment:
        return True
    return bool(re.search(r"[\^_]\{[^}]{4,}\}", fragment))


def _has_lr_depth_mismatch_tex(s: str) -> bool:
    stacks: dict[tuple[tuple[str, int, int], ...], int] = {}
    for tok in _scan_lr_tokens_tex(s):
        sc = tok["scope"]
        if tok["kind"] == "left":
            stacks[sc] = stacks.get(sc, 0) + 1
        else:
            cnt = stacks.get(sc, 0)
            if cnt <= 0:
                return True
            if cnt == 1:
                del stacks[sc]
            else:
                stacks[sc] = cnt - 1
    return bool(stacks)


def _fix_rowbreak_delim_collisions_tex(body: str) -> tuple[str, bool]:
    if r"\\" not in body:
        return body, False
    text_spans = _find_text_macro_spans_tex(body)
    out: list[str] = []
    changed = False
    i = 0
    n = len(body)
    while i < n:
        if _pos_in_spans_tex(i, text_spans):
            out.append(body[i])
            i += 1
            continue
        if body[i] == "\\" and i + 1 < n and body[i + 1] == "\\":
            bs = 0
            k = i - 1
            while k >= 0 and body[k] == "\\":
                bs += 1
                k -= 1
            if (bs % 2) == 0 and i + 2 < n:
                if body[i + 2] == "(":
                    out.append(r"\\ (")
                    i += 3
                    changed = True
                    continue
                if body[i + 2] == "[" and not _TEX_LENGTH_OPT_RE.match(body[i + 2 :]):
                    out.append(r"\\ {}[")
                    i += 3
                    changed = True
                    continue
            out.append(r"\\")
            i += 2
            continue
        out.append(body[i])
        i += 1
    return "".join(out), changed


def _normalize_and_balance_lr_tex(body: str) -> tuple[str, list[str]]:
    rules: list[str] = []
    out = re.sub(r"\\left\s*\\lbrack\b", r"\\left[", body)
    out = re.sub(r"\\right\s*\\rbrack\b", r"\\right]", out)
    if out != body:
        rules.append("fm_normalize_lbrack_rbrack")

    toks = _scan_lr_tokens_tex(out)
    bad_spans = [(int(t["start"]), int(t["cmd_end"])) for t in toks if not t["valid_delim"]]
    if bad_spans:
        for a, b in reversed(bad_spans):
            out = out[:a] + out[b:]
        rules.append("fm_strip_invalid_lr_delim")

    # Repair unbalanced \left / \right per TeX group scope (brace, env, alignment cell)
    toks = _scan_lr_tokens_tex(out)
    stacks_by_scope: dict[tuple[tuple[str, int, int], ...], list[dict[str, Any]]] = {}
    unmatched_rights: list[dict[str, Any]] = []
    for t in toks:
        sc = t["scope"]
        if t["kind"] == "left":
            stacks_by_scope.setdefault(sc, []).append(t)
        elif stacks_by_scope.get(sc):
            stacks_by_scope[sc].pop()
        else:
            unmatched_rights.append(t)

    if unmatched_rights:
        edits: list[tuple[int, int, str]] = [
            (int(t["start"]), int(t["delim_end"]) if t["delim"] == "." else int(t["cmd_end"]), "")
            for t in unmatched_rights
        ]
        for a, b, rep in reversed(edits):
            out = out[:a] + rep + out[b:]
        rules.append("fm_remove_orphan_right")
        toks = _scan_lr_tokens_tex(out)
        stacks_by_scope = {}
        for t in toks:
            sc = t["scope"]
            if t["kind"] == "left":
                stacks_by_scope.setdefault(sc, []).append(t)
            elif stacks_by_scope.get(sc):
                stacks_by_scope[sc].pop()

    unmatched_lefts = sorted(
        (t for st in stacks_by_scope.values() for t in st),
        key=lambda t: int(t["start"]),
    )
    if unmatched_lefts:
        close_pair = {"(": ")", "[": "]", r"\{": r"\}"}
        edits_l: list[tuple[int, int, str]] = []
        inserts_by_pos: dict[int, int] = {}
        append_dots = 0
        for t in unmatched_lefts:
            exp_close = close_pair.get(str(t["delim"]))
            scope_end = int(t["scope_end"])
            repaired_local = False
            if exp_close:
                rel_d = 0
                rel_env = 0
                k = int(t["delim_end"])
                while k < scope_end:
                    if out[k] == "\\":
                        em = _LR_ENV_BOUNDARY_RE.match(out, k)
                        if em:
                            rel_env += 1 if em.group(1) == "begin" else -1
                            if rel_env < 0:
                                break
                            k = em.end()
                            continue
                        if (
                            exp_close.startswith("\\")
                            and out.startswith(exp_close, k)
                            and rel_d == 0
                            and rel_env == 0
                        ):
                            inner = out[int(t["delim_end"]) : k]
                            edits_l.append(
                                (int(t["start"]), int(t["cmd_end"]), "")
                                if not _has_tall_construct_tex(inner)
                                else (k, k, r"\right")
                            )
                            repaired_local = True
                            break
                        k += 2
                        continue
                    if out[k] == "{":
                        rel_d += 1
                    elif out[k] == "}":
                        rel_d -= 1
                        if rel_d < 0:
                            break
                    elif not exp_close.startswith("\\") and out[k] == exp_close and rel_d == 0 and rel_env == 0:
                        inner = out[int(t["delim_end"]) : k]
                        edits_l.append(
                            (int(t["start"]), int(t["cmd_end"]), "")
                            if not _has_tall_construct_tex(inner)
                            else (k, k, r"\right")
                        )
                        repaired_local = True
                        break
                    k += 1
            if not repaired_local:
                if t["delim"] == ".":
                    edits_l.append((int(t["start"]), int(t["delim_end"]), ""))
                elif scope_end < len(out):
                    inner_scope = out[int(t["delim_end"]) : scope_end]
                    if not _has_tall_construct_tex(inner_scope):
                        edits_l.append((int(t["start"]), int(t["cmd_end"]), ""))
                    else:
                        inserts_by_pos[scope_end] = inserts_by_pos.get(scope_end, 0) + 1
                else:
                    append_dots += 1
        all_left_edits: list[tuple[int, int, str]] = list(edits_l)
        for pos, cnt in inserts_by_pos.items():
            pad = "" if (pos > 0 and out[pos - 1].isspace()) else " "
            all_left_edits.append((pos, pos, pad + (r"\right." * cnt) + " "))
        if all_left_edits:
            for a, b, rep in sorted(all_left_edits, key=lambda x: (x[0], x[1]), reverse=True):
                out = out[:a] + rep + out[b:]
            rules.append("fm_balance_unmatched_left")
        if append_dots > 0:
            out = out.rstrip() + (" " + r"\right." * append_dots)
            rules.append("fm_append_missing_right_dot")

    # Simplify redundant flat `\left(`...`\right)` / `\left[`...`\right]` without tall constructs
    toks = _scan_lr_tokens_tex(out)
    stacks_f: dict[tuple[tuple[str, int, int], ...], list[dict[str, Any]]] = {}
    strip_edits: list[tuple[int, int, str]] = []
    for t in toks:
        sc = t["scope"]
        if t["kind"] == "left":
            stacks_f.setdefault(sc, []).append(t)
        elif stacks_f.get(sc):
            l_tok = stacks_f[sc].pop()
            if (l_tok["delim"], t["delim"]) in {("(", ")"), ("[", "]")}:
                inner = out[int(l_tok["delim_end"]) : int(t["start"])]
                if not _has_tall_construct_tex(inner):
                    l_after = int(l_tok["delim_end"])
                    while l_after < int(t["start"]) and out[l_after] == " ":
                        l_after += 1
                    r_before = int(t["start"])
                    while r_before > l_after and out[r_before - 1] == " ":
                        r_before -= 1
                    strip_edits.append((int(l_tok["start"]), l_after, str(l_tok["delim"])))
                    strip_edits.append((r_before, int(t["delim_end"]), str(t["delim"])))
    if strip_edits:
        for a, b, rep in sorted(strip_edits, key=lambda x: x[0], reverse=True):
            out = out[:a] + rep + out[b:]
        rules.append("fm_simplify_flat_left_right")
    return out, rules


def _fix_crossing_braces_tex(body: str) -> tuple[str, list[str]]:
    rules: list[str] = []
    cur = body
    end_d, min_d = _scan_brace_balance_tex(cur)
    if end_d < 0 or min_d < 0:
        for _ in range(6):
            cur_end, cur_min = _scan_brace_balance_tex(cur)
            if cur_end >= 0 and cur_min >= 0:
                break
            repaired = False
            for m in _PREMATURE_BRACE_DELIM_RE.finditer(cur):
                cand = cur[: m.start()] + m.group(1) + "}" + cur[m.end() :]
                cand_end, cand_min = _scan_brace_balance_tex(cand)
                if (abs(cand_end) + abs(min(0, cand_min))) < (abs(cur_end) + abs(min(0, cur_min))) and cand_min >= cur_min:
                    cur = cand
                    rules.append("fm_fix_crossing_delim_braces")
                    repaired = True
                    break
            if not repaired:
                break

    if r"\right" in cur:
        end_d, min_d = _scan_brace_balance_tex(cur)
        if end_d == 0 and min_d >= 0 and _has_lr_depth_mismatch_tex(cur):
            for _ in range(4):
                if not _has_lr_depth_mismatch_tex(cur):
                    break
                swapped = False
                for m in _CROSSING_RIGHT_BRACE_RE.finditer(cur):
                    cand = cur[: m.start()] + m.group(1) + "}" + cur[m.end() :]
                    c_end, c_min = _scan_brace_balance_tex(cand)
                    if c_end == 0 and c_min >= 0 and not _has_lr_depth_mismatch_tex(cand):
                        cur = cand
                        rules.append("fm_fix_crossing_lr_brace")
                        swapped = True
                        break
                if not swapped:
                    break
    return cur, rules


def _strip_stray_amp_outside_env_tex(body: str) -> tuple[str, bool]:
    if "&" not in body:
        return body, False
    text_spans = _find_text_macro_spans_tex(body)
    envs: list[str] = []
    stray_amps: list[tuple[int, int]] = []
    has_toplevel_rowbreak = False
    depth = 0
    i = 0
    n = len(body)
    while i < n:
        if _pos_in_spans_tex(i, text_spans):
            i += 1
            continue
        em = re.match(r"\\(begin|end)\s*\{([A-Za-z*]+)\}", body[i:])
        if em:
            if em.group(1) == "begin":
                envs.append(em.group(2))
            elif envs and envs[-1] == em.group(2):
                envs.pop()
            i += len(em.group(0))
            continue
        if body[i] == "\\":
            if i + 1 < n and body[i + 1] == "\\" and not envs and depth == 0:
                has_toplevel_rowbreak = True
            i += 2
            continue
        if body[i] == "{":
            depth += 1
        elif body[i] == "}":
            depth = max(0, depth - 1)
        elif body[i] == "&" and not any(e in _AMP_ALLOWED_ENVS for e in envs):
            stray_amps.append((i, depth))
        i += 1

    if not stray_amps:
        return body, False
    if not has_toplevel_rowbreak:
        drops = {p for p, _ in stray_amps}
        cleaned = "".join(ch for idx, ch in enumerate(body) if idx not in drops).strip()
        return cleaned, cleaned != body

    braced_drops = {p for p, d in stray_amps if d > 0}
    cur = "".join(ch for idx, ch in enumerate(body) if idx not in braced_drops) if braced_drops else body
    if any(d == 0 for _, d in stray_amps) and not re.search(
        r"\\begin\s*\{(?:align|align\*|aligned|eqnarray|flalign|alignat)", cur
    ):
        cur = r"\begin{aligned} " + cur.strip() + r" \end{aligned}"
    return cur.strip(), cur.strip() != body


def _repair_array_colspecs_tex(body: str) -> tuple[str, list[str]]:
    if r"\begin" not in body or "array" not in body:
        return body, []
    rules: list[str] = []
    out = body
    pos = 0
    while pos < len(out):
        bm = re.search(r"\\begin\s*\{array\}", out[pos:])
        if not bm:
            break
        b_end = pos + bm.end()
        depth = 1
        scan = b_end
        e_start = -1
        while scan < len(out):
            nm = re.search(r"\\(begin|end)\s*\{array\}", out[scan:])
            if not nm:
                break
            depth += 1 if nm.group(1) == "begin" else -1
            if depth == 0:
                e_start = scan + nm.start()
                break
            scan += nm.end()
        if e_start == -1:
            pos = b_end
            continue

        cur_p = b_end
        while cur_p < e_start and out[cur_p].isspace():
            cur_p += 1
        if cur_p < e_start and out[cur_p] == "[" and cur_p + 2 < e_start and out[cur_p + 2] == "]":
            cur_p += 3
            while cur_p < e_start and out[cur_p].isspace():
                cur_p += 1

        spec_end = _find_matching_brace_tex(out, cur_p) if (cur_p < e_start and out[cur_p] == "{") else -1
        arr_body = out[spec_end + 1 : e_start] if (spec_end != -1 and spec_end < e_start) else out[cur_p:e_start]
        # Count max direct columns in arr_body
        d, cur_amps, max_amps = 0, 0, 0
        envs_inner: list[str] = []
        k = 0
        while k < len(arr_body):
            em = re.match(r"\\(begin|end)\s*\{([A-Za-z*]+)\}", arr_body[k:])
            if em:
                if em.group(1) == "begin":
                    envs_inner.append(em.group(2))
                elif envs_inner and envs_inner[-1] == em.group(2):
                    envs_inner.pop()
                k += len(em.group(0))
                continue
            if arr_body[k] == "\\":
                if arr_body[k : k + 2] == r"\\" and d == 0 and not envs_inner:
                    max_amps = max(max_amps, cur_amps)
                    cur_amps = 0
                k += 2
                continue
            if arr_body[k] == "{":
                d += 1
            elif arr_body[k] == "}":
                d = max(0, d - 1)
            elif arr_body[k] == "&" and d == 0 and not envs_inner:
                cur_amps += 1
            k += 1
        max_cols = max(max_amps, cur_amps) + 1

        if spec_end != -1 and spec_end < e_start:
            raw_spec = out[cur_p + 1 : spec_end]
            expanded = re.sub(
                r"\*\{(\d+)\}\{([^{}]+)\}", lambda m: m.group(2) * min(40, int(m.group(1))), raw_spec
            )
            cleaned_s = re.sub(r"[@!><]\{[^{}]*\}", "", expanded)
            col_cnt = len(re.findall(r"[pmb]\{[^{}]*\}", cleaned_s)) + sum(
                1 for ch in re.sub(r"[pmb]\{[^{}]*\}", "", cleaned_s) if ch in "lcrLCR"
            )
            new_spec = raw_spec
            if col_cnt == 0:
                new_spec = ("l" if "=" in arr_body else "c") * max(1, max_cols)
            elif col_cnt < max_cols:
                last_align = next((ch for ch in reversed(raw_spec) if ch in "lcr"), "c")
                new_spec = raw_spec + last_align * (max_cols - col_cnt)
            if new_spec != raw_spec:
                out = out[: cur_p + 1] + new_spec + out[spec_end:]
                rules.append("fm_repair_array_colspec")
                pos = cur_p + 1 + len(new_spec) + 1
            else:
                pos = spec_end + 1
        else:
            inferred = "{" + (("l" if "=" in arr_body else "c") * max(1, max_cols)) + "}"
            out = out[:b_end] + inferred + out[b_end:]
            rules.append("fm_insert_missing_array_colspec")
            pos = b_end + len(inferred)
    return out, rules


def normalize_display_formula_p9c(formula_span: str) -> tuple[str, list[str]]:
    """Apply conservative, syntax-verified compile hygiene strictly inside one `$$...$$` / `\\[...\\]` span."""
    raw = (formula_span or "").strip()
    if not raw:
        return formula_span, []
    if raw.startswith("$$") and raw.endswith("$$") and len(raw) >= 4:
        open_d, close_d, inner = "$$", "$$", raw[2:-2]
    elif raw.startswith(r"\[") and raw.endswith(r"\]") and len(raw) >= 4:
        open_d, close_d, inner = r"\[", r"\]", raw[2:-2]
    else:
        return formula_span, []

    body = inner.strip()
    if not body:
        return formula_span, []

    was_balanced = is_strictly_balanced_latex_pure(body)
    cur = body
    rules: list[str] = []

    # 1. Normalize non-standard KaTeX/HTML arrow aliases to standard LaTeX
    for short_cmd, std_cmd in _ARROW_ALIASES:
        if short_cmd in cur:
            def _arrow_sub(_m: re.Match[str], rep: str = std_cmd) -> str:
                return rep

            nxt = re.sub(re.escape(short_cmd) + r"(?![A-Za-z])", _arrow_sub, cur)
            if nxt != cur:
                cur = nxt
                rules.append("fm_normalize_arrow_alias")

    # 2. Remove dangling single trailing backslash at end of display formula (invalid LaTeX)
    if re.search(r"(?<!\\)\\$", cur):
        nxt = cur[:-1].rstrip()
        if nxt:
            cur = nxt
            rules.append("fm_strip_trailing_single_backslash")

    # 3. Escape bare unescaped `%` inside math mode (prevents XeLaTeX/pdflatex comment truncation)
    if "%" in cur and re.search(r"(?<!\\)%", cur):
        nxt = re.sub(r"(?<!\\)%", r"\\%", cur)
        if nxt != cur:
            cur = nxt
            rules.append("fm_escape_bare_percent")

    # 4. Canonical symbols & compile-safe delimiters (100% general TeX hygiene)
    nxt = _OPT_ARG_FONT_ATOM_RE.sub(r"\1{\2}", cur)
    if nxt != cur:
        cur = nxt
        rules.append("fm_fix_opt_arg_font_braces")

    # Canonical derivative primes: x^{\prime} -> x', x^{\prime\prime} -> x''
    if r"\prime" in cur:
        def _repl_prime(m: re.Match[str]) -> str:
            cnt = m.group(1).count(r"\prime")
            return "'" * cnt

        nxt = re.sub(
            r"(?<=[A-Za-z0-9)\]}])\s*\^\s*\{\s*((?:\\prime\s*){1,4})\}(?!\s*\^)",
            _repl_prime,
            cur,
        )
        if nxt != cur:
            cur = nxt
            rules.append("fm_canonical_prime")

    # Unwrap nested math-font braces (\mathrm{{Cl}} -> \mathrm{Cl})
    nxt = re.sub(
        r"(\\(?:mathrm|mathbf|mathsf|mathtt|mathit|mathnormal|mathcal|mathbb|mathfrak))\{\{+([A-Za-z0-9]+)\}\}+",
        r"\1{\2}",
        cur,
    )
    if nxt != cur:
        cur = nxt
        rules.append("fm_unwrap_nested_font_braces")

    # Canonicalize legacy TeX 2.09 single-atom bold `{\bf x}` -> `\mathbf{x}`
    if r"\bf" in cur:
        nxt = re.sub(
            r"\{\s*\\bf\s+([A-Za-z0-9]{1,8}|\\[A-Za-z]+)\s*\}",
            r"\\mathbf{\1}",
            cur,
        )
        if nxt != cur:
            cur = nxt
            rules.append("fm_legacy_bf_to_mathbf")

    # Upgrade >10-column or ragged matrix environments to array (amsmath MaxMatrixCols=10 & ragged-row safety)
    if r"\begin{matrix}" in cur:
        def _upgrade_wide_or_ragged_matrix(m: re.Match[str]) -> str:
            body_m = m.group(1)
            if r"\begin{" in body_m:
                return m.group(0)
            row_cols = [
                len(re.findall(r"(?<!\\)&", row)) + 1
                for row in re.split(r"\\\\", body_m)
                if row.strip()
            ]
            if not row_cols:
                return m.group(0)
            max_cols = max(row_cols)
            min_cols = min(row_cols)
            if max_cols > 10 or (max_cols > min_cols and max_cols >= 2):
                return r"\begin{array}{" + ("c" * max_cols) + "}" + body_m + r"\end{array}"
            return m.group(0)

        nxt = re.sub(r"\\begin\{matrix\}([\s\S]*?)\\end\{matrix\}", _upgrade_wide_or_ragged_matrix, cur)
        if nxt != cur:
            cur = nxt
            rules.append("fm_wide_matrix_to_array")

    nxt = _SINGLE_ATOM_OVERARROW_RE.sub(r"\\vec{\1}", cur)
    if nxt != cur:
        cur = nxt
        rules.append("fm_canonical_single_atom_vec")

    nxt = _BOX_CMD_RE.sub(r"\\square", cur)
    if nxt != cur:
        cur = nxt
        rules.append("fm_box_to_square")

    if "∴" in cur or "∵" in cur:
        cur = cur.replace("∴", r"\therefore ").replace("∵", r"\because ")
        rules.append("fm_unicode_therefore_because")

    if "{{{" in cur:
        prev_tb = cur
        for _ in range(3):
            nxt_tb = _TRIPLE_BRACE_CELL_RE.sub(r"{\1}", cur)
            if nxt_tb == cur:
                break
            cur = nxt_tb
        if cur != prev_tb:
            rules.append("fm_unwrap_triple_braces")

    if re.search(r"\{\s*\\hline", cur):
        prev_hl = cur
        cur = _WRAPPED_HLINE_RE.sub(r"\\hline \1", cur)
        cur = re.sub(r"\{\s*(\\hline\b[^&\\}]*)\}", r"\1", cur)
        if cur != prev_hl:
            rules.append("fm_unwrap_braced_hline")

    # 5. Row-break delimiter collisions (`\\(` -> `\\ (`, non-length `\\[` -> `\\ {}[`)
    cur, rb_ch = _fix_rowbreak_delim_collisions_tex(cur)
    if rb_ch:
        rules.append("fm_fix_rowbreak_delim_collision")

    # 6. Double superscript/subscript traps (`x^a^b` -> `{x^a}^b`)
    prev_ds = cur
    for _ in range(3):
        nxt_ds = _DOUBLE_SCRIPT_RE.sub(r"{\1\2\3}\2\4", cur)
        if nxt_ds == cur:
            break
        cur = nxt_ds
    if cur != prev_ds:
        rules.append("fm_fix_double_scripts")

    # 7. Crossing delimiter/left-right braces & unbalanced/flat `\left`/`\right` repair
    cur, cb_rules = _fix_crossing_braces_tex(cur)
    rules.extend(cb_rules)

    if r"\left" in cur or r"\right" in cur:
        cur, lr_rules = _normalize_and_balance_lr_tex(cur)
        rules.extend(lr_rules)

    # 8. Stray `&` outside alignment envs & missing/undersized `\begin{array}` column specs
    cur, amp_ch = _strip_stray_amp_outside_env_tex(cur)
    if amp_ch:
        rules.append("fm_strip_stray_amp_outside_env")

    cur, arr_rules = _repair_array_colspecs_tex(cur)
    rules.extend(arr_rules)

    # 9. Normalize single-column braced equation systems (`\left\{\begin{array}{l}...\end{array}\right.`)
    # without column `&` separators into standard AMS-LaTeX `\left\{\begin{aligned}...\end{aligned}\right.`.
    if r"\begin{array}" in cur and r"\left\{" in cur and r"\\" in cur:
        _braced_arr_re = re.compile(
            r"(\\left\\\{\s*)\\begin\{array\}\{[lcr]\}([\s\S]*?)\\end\{array\}(\s*\\right\.)"
        )

        def _repl_braced_arr(m: re.Match[str]) -> str:
            arr_body = m.group(2)
            if (r"\\" not in arr_body) or ("&" in arr_body) or (r"\begin{" in arr_body):
                return m.group(0)
            return f"{m.group(1)}\\begin{{aligned}}{arr_body}\\end{{aligned}}{m.group(3)}"

        nxt = _braced_arr_re.sub(_repl_braced_arr, cur)
        if nxt != cur:
            cur = nxt
            rules.append("fm_normalize_braced_array_to_aligned")

    # 10. Unwrap a 2-row bordered array misread as a fraction of two 1-row `\left|\begin{array}...\right|` blocks:
    # `\frac{\left|\begin{array}{cccc} r0 \end{array}\right|}{label\left|\begin{array}{cccc} r1 \end{array}\right|}`
    # A 1-row matrix has no mathematical determinant, so identical column-spec 1-row arrays over a fraction bar
    # unambiguously represent a bordered array `\begin{array}{c|spec} & r0 \\ \hline label & r1 \end{array}`.
    if r"\frac" in cur and r"\begin{array}" in cur and r"\left|" in cur:
        _paired_bordered_arr_re = re.compile(
            r"\\frac\s*\{\s*\\left\|\s*\\begin\{array\}\s*\{([lcr\s]+)\}([\s\S]*?)\\end\{array\}\s*\\right\|\s*\}"
            r"\s*\{\s*([^{}\\]+(?:\{[^{}]*\}[^{}\\]*)*?)\s*\\left\|\s*\\begin\{array\}\s*\{([lcr\s]+)\}([\s\S]*?)\\end\{array\}\s*\\right\|\s*\}"
        )

        def _repl_paired_bordered_arr(m: re.Match[str]) -> str:
            spec1 = re.sub(r"\s+", "", m.group(1))
            row0 = m.group(2).strip()
            lbl = m.group(3).strip()
            spec2 = re.sub(r"\s+", "", m.group(4))
            row1 = m.group(5).strip()
            if (
                len(spec1) < 2
                or spec1 != spec2
                or not lbl
                or len(lbl) > 24
                or r"\begin{" in lbl
                or r"\\" in row0
                or r"\\" in row1
                or r"\begin{" in row0
                or r"\begin{" in row1
            ):
                return m.group(0)
            c0 = len(re.findall(r"(?<!\\)&", row0))
            c1 = len(re.findall(r"(?<!\\)&", row1))
            if c0 < 1 or c0 != c1:
                return m.group(0)
            return rf"\begin{{array}}{{c|{spec1}}} & {row0} \\ \hline {lbl} & {row1} \end{{array}}"

        nxt = _paired_bordered_arr_re.sub(_repl_paired_bordered_arr, cur)
        if nxt != cur:
            cur = nxt
            rules.append("fm_unwrap_bordered_array_pair")

    cur = cur.strip()
    if not rules or not cur or cur == body:
        return formula_span, []

    # Strict non-regression guard: never turn a balanced formula into an unbalanced one
    if was_balanced and not is_strictly_balanced_latex_pure(cur):
        return formula_span, []

    lead = inner[: len(inner) - len(inner.lstrip())]
    trail = inner[len(inner.rstrip()) :]
    return f"{open_d}{lead}{cur}{trail}{close_d}", list(dict.fromkeys(rules))


# ---------------------------------------------------------------------------
# Module C: Zero-LoRA High-Coverage Multi-Scale Table Consensus
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TablePairObservables:
    """100% zero-GT observable deltas comparing `v1_html` vs `cand_html`."""

    v1_health: TableDomHealth
    cand_health: TableDomHealth
    orig_tr: int
    cand_tr: int
    tr_ratio: float
    orig_vis_chars: int
    cand_vis_chars: int
    vis_char_delta: int
    vis_char_ratio: float
    char_pres: float
    num_pres: float
    orig_num_count: int
    delta_empty_cells: int
    delta_nonempty_cells: int
    nonempty_cell_ratio: float
    canonical_sim: float
    cand_has_loop: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _visible_text_spaced_latex_invariant(table_html: str) -> str:
    """Extract space-separated visible cell text invariant to cosmetic LaTeX wrappers."""
    txt = html_lib.unescape(HTML_TAG_STRIP_RE.sub(" ", table_html or ""))
    for _ in range(3):
        txt = LATEX_TEXT_WRAPPER_RE.sub(r"\1", txt)
    txt = txt.replace("$", " ").replace("{", "").replace("}", "")
    txt = txt.replace("\xa0", " ").replace("\u200b", "")
    return WS_RE.sub(" ", txt).strip()


def _visible_text_latex_invariant(table_html: str) -> str:
    """Extract compact visible cell text invariant to cosmetic LaTeX wrappers (`\\text{}`, `\\mathrm{}`)."""
    return WS_RE.sub("", _visible_text_spaced_latex_invariant(table_html))


def _multiset_recall(ref_items: Sequence[str], cand_items: Sequence[str]) -> float:
    if not ref_items:
        return 1.0
    c_ref = collections.Counter(ref_items)
    c_cand = collections.Counter(cand_items)
    inter = sum(min(cnt, c_cand.get(k, 0)) for k, cnt in c_ref.items())
    return float(inter) / float(len(ref_items))


def _canonical_table_for_sim(table_html: str) -> str:
    parsed = _parse_table_dom_lossless(table_html)
    if parsed is None:
        return WS_RE.sub(" ", (table_html or "").strip())
    _, rows, _ = parsed
    parts: list[str] = ["<table>"]
    for row in rows:
        parts.append("<tr>")
        for c in row:
            ab = []
            if c.cs > 1:
                ab.append(f'colspan="{c.cs}"')
            if c.rs > 1:
                ab.append(f'rowspan="{c.rs}"')
            a_s = (" " + " ".join(ab)) if ab else ""
            parts.append(f"<td{a_s}>{_cell_visible_text(c.inner_html)}</td>")
        parts.append("</tr>")
    parts.append("</table>")
    return "".join(parts)


def compute_table_observable_metrics(v1_html: str, cand_html: str) -> TablePairObservables:
    """Compute pure-stdlib zero-GT structural and fidelity observables between `v1` and `cand`."""
    h1 = analyze_table_html_dom(v1_html)
    hc = analyze_table_html_dom(cand_html)
    orig_tr = len(RAW_TR_RE.findall(v1_html or ""))
    cand_tr = len(RAW_TR_RE.findall(cand_html or ""))
    tr_ratio = float(cand_tr) / float(max(1, orig_tr))

    vis1_sp = _visible_text_spaced_latex_invariant(v1_html)
    visc_sp = _visible_text_spaced_latex_invariant(cand_html)
    vis1 = WS_RE.sub("", vis1_sp)
    visc = WS_RE.sub("", visc_sp)
    char_pres = _multiset_recall(list(vis1.lower()), list(visc.lower()))

    nums1 = [x.replace(",", "") for x in NUM_TOKEN_RE.findall(vis1_sp)]
    numsc = [x.replace(",", "") for x in NUM_TOKEN_RE.findall(visc_sp)]
    num_pres = _multiset_recall(nums1, numsc)

    c1 = _canonical_table_for_sim(v1_html)
    cc = _canonical_table_for_sim(cand_html)
    csim = float(difflib.SequenceMatcher(None, c1[:4000], cc[:4000], autojunk=False).ratio()) if (c1 and cc) else 0.0

    return TablePairObservables(
        v1_health=h1,
        cand_health=hc,
        orig_tr=orig_tr,
        cand_tr=cand_tr,
        tr_ratio=round(tr_ratio, 4),
        orig_vis_chars=len(vis1),
        cand_vis_chars=len(visc),
        vis_char_delta=len(visc) - len(vis1),
        vis_char_ratio=round(float(len(visc)) / float(max(1, len(vis1))), 4),
        char_pres=round(char_pres, 4),
        num_pres=round(num_pres, 4),
        orig_num_count=len(nums1),
        delta_empty_cells=hc.empty_cells - h1.empty_cells,
        delta_nonempty_cells=hc.nonempty_cells - h1.nonempty_cells,
        nonempty_cell_ratio=round(float(hc.nonempty_cells) / float(max(1, h1.nonempty_cells)), 4),
        canonical_sim=round(csim, 4),
        cand_has_loop=has_table_repetition_loop_pure(cand_html),
    )


def check_zero_lora_table_safety(
    obs: TablePairObservables,
    *,
    h3_max_tr_ratio: float = 1.25,
    min_char_pres: float = 0.96,
    min_num_pres: float = 0.95,
    allow_row_drop_if_v1_broken: bool = False,
    allow_num_relax_on_major_col_rescue: bool = True,
    max_empty_cell_gain: int = 8,
    max_empty_cell_gain_zero_text: int = 5,
    require_non_shrinking_vis_chars: bool = True,
) -> tuple[bool, str]:
    """Enforce universal Zero-LoRA anti-regression locks (H3 + H4 + H5 + H6 + loop) on any table upgrade."""
    h1, hc = obs.v1_health, obs.cand_health
    if not hc.parseable or hc.has_unclosed_tags:
        return False, "cand_unparseable"
    if obs.cand_has_loop:
        return False, "cand_repetition_loop"
    if hc.col_collapsed and not h1.col_collapsed:
        return False, "cand_col_collapse"
    if (not h1.is_ragged) and hc.is_ragged:
        return False, "cand_introduces_raggedness"
    if (not h1.has_empty_tr) and hc.has_empty_tr:
        return False, "cand_introduces_empty_tr"
    if h1.has_empty_tr and (not h1.has_body_or_trailing_empty_tr) and obs.cand_tr < obs.orig_tr:
        return False, "empty_tr_header_row_drop"

    # H3: Universal Row-Inflation Guard
    if obs.orig_tr >= 3 and obs.cand_tr > int(round(float(h3_max_tr_ratio) * obs.orig_tr)):
        return False, "h3_row_inflation"

    # H5: No-Row-Drop Guard on structurally balanced v1
    v1_struct_ok = h1.parseable and (not h1.is_ragged) and (not h1.has_empty_tr) and (not h1.has_unclosed_tags)
    if (
        v1_struct_ok
        and (not h1.col_collapsed)
        and obs.orig_tr == 2
        and obs.cand_tr > obs.orig_tr
        and h1.empty_cells == 0
        and obs.delta_empty_cells >= 1
        and obs.vis_char_delta <= 5
    ):
        return False, "h3_2row_zero_text_empty_cell_split"
    if v1_struct_ok and obs.cand_tr < obs.orig_tr:
        return False, "h5_row_drop"
    if (not v1_struct_ok) and (not allow_row_drop_if_v1_broken) and obs.cand_tr < obs.orig_tr:
        return False, "h5_row_drop_broken"

    # H4: Universal Anti-Empty-Cell-Explosion Guard
    if obs.delta_empty_cells >= max_empty_cell_gain and obs.delta_empty_cells > int(
        0.5 * max(1, obs.delta_nonempty_cells)
    ):
        return False, "h4_empty_cell_explosion"
    if (
        v1_struct_ok
        and obs.delta_empty_cells >= max_empty_cell_gain_zero_text
        and obs.vis_char_delta <= 2
    ):
        return False, "h4_empty_cell_stylistic_churn"

    # H6: Visible-Text & Numeric Fidelity Guards (LaTeX-wrapper invariant)
    if obs.char_pres < min_char_pres:
        return False, "h6_low_char_pres"
    if require_non_shrinking_vis_chars and v1_struct_ok and obs.vis_char_delta < -2:
        return False, "h6_visible_text_shrink"
    if obs.orig_num_count >= 4 and obs.num_pres < min_num_pres:
        major_col_rescue = (
            allow_num_relax_on_major_col_rescue
            and obs.char_pres >= 0.98
            and obs.vis_char_ratio >= 1.10
            and obs.nonempty_cell_ratio >= 1.15
            and obs.num_pres >= 0.85
        )
        if not major_col_rescue:
            return False, "h6_low_num_pres"

    return True, "ok"


def _qualifies_dense_zero_lora_rescue(
    obs: TablePairObservables,
    *,
    n_pp_tables: int,
    n_md_tables: int,
    dense_min_tables: int = 4,
    h3_max_tr_ratio: float = 1.25,
    v1_html: str = "",
    cand_html: str = "",
) -> tuple[bool, str]:
    """Strict zero-LoRA replacement for blind `PA_v3` on dense `>=4`-table pages.

    Rejects ALL blind single-crop text/digit/row-drop/empty-column/loop corruptions and
    uncorroborated `ZL_dense_major_content_rescue` while keeping ONLY provably high-value
    dense-page upgrades:
      (C1) Severe Collapsed/Truncated `v1` Rescue (`v1` <= ~55% of clean non-looping `cand`:
           `vis_char_ratio >= 1.80`, `nonempty_cell_ratio >= 1.80`, `delta_nonempty_cells >= 6`,
           bounded `tr_ratio <= 4.0`, `char_pres >= 0.85`, `num_pres >= 0.85`, low empty ratio);
      (C2) Structurally Broken/Ragged/Collapsed-Column `v1` Repaired cleanly (`char_pres >= 0.92`,
           `num_pres >= 0.92`, `tr_ratio <= 2.5`, non-shrinking visible text);
      (B) Exact-Fidelity Header/Colspan-Consolidation Rescue: `char_pres >= 0.995` AND
          `num_pres >= 0.995`, zero dropped rows/chars, and either adds a missing header row
          (`cand_tr == orig_tr + 1` with `>= +3` visible chars) OR consolidates `>= 10`
          empty filler cells (`delta_empty_cells <= -10`) OR adds missing title text
          (`vis_char_delta >= 3` on identical clean grid).
    """
    if n_pp_tables < dense_min_tables and n_md_tables < dense_min_tables:
        return False, "not_dense"

    h1, hc = obs.v1_health, obs.cand_health
    cand_strict_clean = (
        hc.parseable
        and (not hc.has_unclosed_tags)
        and (not hc.is_ragged)
        and (not hc.has_empty_tr)
        and (not hc.col_collapsed)
        and (not obs.cand_has_loop)
        and hc.num_rows >= 2
        and hc.mode_cols >= 2
        and hc.nonempty_cells >= 6
    )
    cand_empty_ratio = float(hc.empty_cells) / float(max(1, hc.total_cells))
    cand_h4_clean = cand_empty_ratio <= 0.35 and obs.delta_empty_cells <= max(
        6, int(0.4 * max(1, obs.delta_nonempty_cells))
    )

    # (C1) Rule 1a: Severe Collapsed / Truncated v1 Rescue on Dense Multi-Table Pages
    if (
        cand_strict_clean
        and cand_h4_clean
        and obs.vis_char_ratio >= 1.80
        and obs.nonempty_cell_ratio >= 1.80
        and obs.delta_nonempty_cells >= 6
        and obs.cand_tr >= obs.orig_tr
        and hc.mode_cols >= h1.mode_cols
        and obs.tr_ratio <= 4.0
        and obs.char_pres >= 0.85
        and (obs.orig_num_count < 4 or obs.num_pres >= 0.85)
    ):
        return True, "ZL_dense_collapsed_v1_rescue"

    # (C2) Rule 1a: Structurally Broken / Ragged / Column-Collapsed v1 Rescue on Dense Pages
    v1_struct_broken = (not h1.parseable) or h1.is_ragged or h1.col_collapsed or h1.has_unclosed_tags
    if (
        v1_struct_broken
        and cand_strict_clean
        and cand_h4_clean
        and obs.cand_tr >= obs.orig_tr
        and hc.mode_cols >= h1.mode_cols
        and obs.tr_ratio <= 2.5
        and obs.vis_char_delta >= 0
        and obs.char_pres >= 0.92
        and (obs.orig_num_count < 4 or obs.num_pres >= 0.92)
    ):
        return True, "ZL_dense_damaged_v1_rescue"

    ok, why = check_zero_lora_table_safety(
        obs,
        h3_max_tr_ratio=h3_max_tr_ratio,
        min_char_pres=0.985,
        min_num_pres=0.95,
        allow_row_drop_if_v1_broken=False,
        allow_num_relax_on_major_col_rescue=True,
        require_non_shrinking_vis_chars=True,
    )
    if not ok:
        return False, why

    # (B) Exact-Fidelity Same-Column-Grid Header / Empty-Filler Consolidation / Title Rescue
    # Uncorroborated `ZL_dense_major_content_rescue` is disabled;
    # require identical `mode_cols` so column-splitting/collapsing candidates cannot fall through.
    if (
        obs.char_pres >= 0.995
        and (obs.orig_num_count < 4 or obs.num_pres >= 0.995)
        and obs.vis_char_delta >= 0
        and obs.cand_health.mode_cols == obs.v1_health.mode_cols
    ):
        if (
            obs.delta_empty_cells <= -10
            and obs.cand_tr in (obs.orig_tr, obs.orig_tr + 1)
            and obs.cand_health.colspan_count > obs.v1_health.colspan_count
            and obs.cand_health.rowspan_count <= obs.v1_health.rowspan_count
        ):
            return True, "ZL_dense_colspan_consolidation"
        if obs.cand_tr == obs.orig_tr + 1 and obs.vis_char_delta >= 3 and obs.delta_empty_cells <= 1:
            # Guard: do NOT pull an external single-cell full-width caption banner as row 0
            # when v1 row 0 is already a multi-cell column header.
            _tr_m = re.findall(r"<tr\b[^>]*>(.*?)</tr>", cand_html, flags=re.I | re.S) if cand_html else []
            _v1_tr_m = re.findall(r"<tr\b[^>]*>(.*?)</tr>", v1_html, flags=re.I | re.S) if v1_html else []
            _c0_cells = re.findall(r"<t[dh]\b([^>]*)>", _tr_m[0], flags=re.I) if _tr_m else []
            _v0_cells = re.findall(r"<t[dh]\b([^>]*)>", _v1_tr_m[0], flags=re.I) if _v1_tr_m else []
            _is_ext_banner = (
                len(_c0_cells) == 1
                and ("colspan" in _c0_cells[0].lower())
                and len(_v0_cells) >= 2
            )
            if not _is_ext_banner:
                return True, "ZL_dense_header_row_rescue"
        if obs.delta_empty_cells <= -10 and obs.cand_tr == obs.orig_tr:
            return True, "ZL_dense_colspan_consolidation"
        if obs.vis_char_delta >= 3 and obs.cand_tr == obs.orig_tr and obs.delta_empty_cells <= 0:
            return True, "ZL_dense_title_text_rescue"

    return False, "zl_dense_no_proven_gain"


def _qualifies_damaged_v1_multiview_rescue(
    obs: TablePairObservables,
    *,
    h3_max_tr_ratio: float = 1.25,
) -> tuple[bool, str]:
    """Unlock multi-view consensus ONLY when `v1` remains structurally damaged AFTER P9c."""
    h1, hc = obs.v1_health, obs.cand_health
    v1_damaged = (not h1.parseable) or h1.is_ragged or h1.has_body_or_trailing_empty_tr or h1.has_unclosed_tags or h1.col_collapsed
    if not v1_damaged:
        return False, "v1_not_damaged"
    cand_clean = hc.parseable and (not hc.is_ragged) and (not hc.has_body_or_trailing_empty_tr) and (not hc.has_unclosed_tags) and (not hc.col_collapsed)
    if not cand_clean:
        return False, "cand_not_structurally_cleaner"

    ok, why = check_zero_lora_table_safety(
        obs,
        h3_max_tr_ratio=h3_max_tr_ratio,
        min_char_pres=0.98,
        min_num_pres=0.98,
        allow_row_drop_if_v1_broken=h1.has_body_or_trailing_empty_tr,
        max_empty_cell_gain=4,
        require_non_shrinking_vis_chars=True,
    )
    if not ok:
        return False, why
    if obs.vis_char_delta < -2:
        return False, "damaged_rescue_vis_shrink"
    return True, "ZL_damaged_v1_structural_rescue"


def _qualifies_high_agreement_crossmodal_upgrade(
    obs: TablePairObservables,
    *,
    h3_max_tr_ratio: float = 1.25,
    allow_structural_consolidation: bool = True,
) -> tuple[bool, str]:
    """Verify observable structural/visible-content gain for high-agreement `v2h + v3/v3s` upgrades."""
    ok, why = check_zero_lora_table_safety(
        obs,
        h3_max_tr_ratio=h3_max_tr_ratio,
        min_char_pres=0.99,
        min_num_pres=0.99,
        allow_row_drop_if_v1_broken=False,
        max_empty_cell_gain=4,
        max_empty_cell_gain_zero_text=2,
        require_non_shrinking_vis_chars=True,
    )
    if not ok:
        return False, why

    # Must deliver genuine visible-content gain or corroborated structural repair (NEVER stylistic churn!)
    if obs.v1_health.is_ragged and not obs.cand_health.is_ragged:
        return True, "ZL_crossmodal_ragged_repair"
    if obs.vis_char_ratio >= 1.05 and obs.vis_char_delta >= 8 and obs.delta_nonempty_cells >= 2:
        return True, "ZL_crossmodal_content_gain"

    # Pure horizontal colspan section-banner consolidation ONLY
    # (strictly bans vertical rowspan hallucinations & zero-text column splitting on clean v1!)
    if (
        allow_structural_consolidation
        and obs.char_pres >= 0.995
        and (obs.orig_num_count < 4 or obs.num_pres >= 0.995)
        and obs.vis_char_delta >= 0
        and obs.cand_tr == obs.orig_tr
        and obs.delta_empty_cells <= -5
        and obs.cand_health.mode_cols == obs.v1_health.mode_cols
        and obs.delta_nonempty_cells == 0
        and obs.cand_health.colspan_count > obs.v1_health.colspan_count
        and obs.cand_health.rowspan_count <= obs.v1_health.rowspan_count
    ):
        return True, "ZL_crossmodal_colspan_consolidation"

    return False, "zl_crossmodal_stylistic_churn_blocked"


def gate_cached_table_upgrade_zero_lora(
    v1_html: str,
    cand_html: str,
    *,
    decision_reason: str,
    n_pp_tables: int = 1,
    n_md_tables: int = 1,
    table_crop_lora_name: str = "",
    h3_max_tr_ratio: float = 1.25,
) -> tuple[bool, str]:
    """Deterministic Zero-LoRA decision gate for offline replay or cached-view verification.

    Evaluates `v1_html` AFTER deterministic `P9c` normalization so already-repairable
    DOM defects (e.g., off-by-1 banner colspan) never trigger risky multi-view swaps!
    """
    if not cand_html or not v1_html or cand_html == v1_html:
        return False, "identical_or_empty"

    # Run P9c on v1 first so we judge true residual damage, not trivial DOM defects
    v1_p9c, _ = normalize_table_html_p9c(v1_html)
    cand_p9c, _ = normalize_table_html_p9c(cand_html)
    if _canonical_table_for_sim(v1_p9c) == _canonical_table_for_sim(cand_p9c):
        return False, "cosmetic_tag_only_diff"

    obs = compute_table_observable_metrics(v1_p9c, cand_p9c)
    reason = (decision_reason or "").strip()
    is_zero_lora = not bool((table_crop_lora_name or "").strip())

    # Tier 1: 3-view unanimous / severe collapse (and cross-scale v3+v3s ONLY in LoRA specialist mode)
    tier1_prefixes: tuple[str, ...] = (
        ("MBR_3view_unanimous", "MBR_severe_collapse")
        if is_zero_lora
        else ("MBR_3view_unanimous", "MBR_severe_collapse", "MBR_v3_v3s")
    )
    if reason.startswith(tier1_prefixes):
        ok, why = check_zero_lora_table_safety(
            obs,
            h3_max_tr_ratio=h3_max_tr_ratio,
            min_char_pres=0.95,
            min_num_pres=0.95,
            allow_row_drop_if_v1_broken=reason.startswith("MBR_severe_collapse"),
            require_non_shrinking_vis_chars=True,
        )
        return (True, f"KEEP_{reason}") if ok else (False, f"BLOCK_{reason}:{why}")

    # Tier 2: PA_* single-crop decisions
    if reason.startswith("PA_") or "PA_v3" in reason or reason.startswith("pillar_a"):
        if not is_zero_lora:
            return True, f"KEEP_LORA_{reason}"
        # Zero-LoRA: Strictly ban blind PA_v3; allow ONLY provably safe dense rescues
        return _qualifies_dense_zero_lora_rescue(
            obs,
            n_pp_tables=n_pp_tables,
            n_md_tables=n_md_tables,
            h3_max_tr_ratio=h3_max_tr_ratio,
        )

    # Tier 3: ALL crop-only echo pairs (v2c+v3, v2c+v3s, v3+v3s) without full-page corroboration -> BANNED in Zero-LoRA
    if is_zero_lora and reason.startswith(("MBR_v2c_v3", "MBR_v3_v2c", "MBR_v3s_v2c")):
        return False, "H7_block_same_scale_crop_echo"
    if is_zero_lora and reason.startswith(("MBR_v3_v3s", "MBR_v3s_v3")):
        return False, "H7_block_crop_only_echo"

    # Tier 4: Full-page / cross-modal 2-view decisions (MBR_iso_*, MBR_v2h_v3_*)
    if reason.startswith(("MBR_iso_", "MBR_v2h_v3", "MBR_v2h_v3s")):
        ok_dmg, why_dmg = _qualifies_damaged_v1_multiview_rescue(obs, h3_max_tr_ratio=h3_max_tr_ratio)
        if ok_dmg:
            return True, f"{why_dmg}:{reason}"
        is_crossmodal = reason.startswith(("MBR_v2h_v3", "MBR_v2h_v3s"))
        ok_cm, why_cm = _qualifies_high_agreement_crossmodal_upgrade(
            obs,
            h3_max_tr_ratio=h3_max_tr_ratio,
            allow_structural_consolidation=is_crossmodal,
        )
        if ok_cm:
            return True, f"{why_cm}:{reason}"
        return False, f"BLOCK_2VIEW_{reason}:{why_cm}"

    # Tier 5: Calibrated Stage-7 V-Judge upgrades (when specialist visual-judge scores are present)
    if reason.startswith(("S7_", "MBR_")) and "_VJ" in reason:
        ok, why = check_zero_lora_table_safety(
            obs,
            h3_max_tr_ratio=h3_max_tr_ratio,
            min_char_pres=0.96,
            min_num_pres=0.95,
            require_non_shrinking_vis_chars=True,
        )
        return (True, f"KEEP_{reason}") if ok else (False, f"BLOCK_{reason}:{why}")

    return False, f"BLOCK_UNKNOWN_{reason}"


# ---------------------------------------------------------------------------
# Module C2: Full Live Multi-View Consensus Engine (single-weight VLM checkpoints)
# ---------------------------------------------------------------------------


@dataclass
class ZeroLoraTableRecord:
    """Pure-stdlib multi-view table record compatible with `TableMbrRecord`."""

    v1_html: str
    views: dict[str, str] = field(default_factory=dict)  # subset of {"v2f","v2h","v2c","v3","v3s"}
    pair_sim: dict[str, float] = field(default_factory=dict)  # optional precomputed canonical TEDS
    table_idx: int = 0
    n_pp_tables: int = 1
    n_md_tables: int = 1


@dataclass(frozen=True)
class ZeroLoraTableDecision:
    """Decision returned by `evaluate_zero_lora_v14plus_table_consensus`."""

    upgraded: bool
    winner_view: str  # "v1" when kept, or view key ("v2f","v2h","v3","v3s")
    winner_html: str  # P9c-normalized final HTML
    reason: str
    p9c_rules_applied: tuple[str, ...] = ()


def _get_or_compute_pair_sim(rec: ZeroLoraTableRecord, a: str, b: str, norm_cache: dict[str, str]) -> float | None:
    if a == b:
        return 1.0
    for key in (f"{a}_{b}", f"{b}_{a}"):
        if key in rec.pair_sim:
            return float(rec.pair_sim[key])
    ha = norm_cache.get(a)
    hb = norm_cache.get(b)
    if not ha or not hb:
        return None
    ca = _canonical_table_for_sim(ha)
    cb = _canonical_table_for_sim(hb)
    if not ca or not cb:
        return 0.0
    return float(difflib.SequenceMatcher(None, ca[:4000], cb[:4000], autojunk=False).ratio())


def evaluate_zero_lora_v14plus_table_consensus(
    rec: ZeroLoraTableRecord,
    *,
    table_crop_lora_name: str = "",
    enable_clean_guard: bool = True,
    enable_p9c: bool = True,
    h3_max_tr_ratio: float = 1.25,
    crossmodal_min_agree: float = 0.96,
) -> ZeroLoraTableDecision:
    """Full live multi-view Zero-LoRA table consensus cascade (100% pure stdlib).

    Directly pluggable onto any single-weight VLM OCR checkpoint with views
    ``v1, v2f, v2h, v2c, v3, v3s``.
    """
    is_zero_lora = not bool((table_crop_lora_name or "").strip())

    # Step 0: Apply P9c to v1 first so trivial DOM errors are repaired cleanly without swap risk
    v1_base, v1_p9c_rules = normalize_table_html_p9c(rec.v1_html) if enable_p9c else (rec.v1_html, [])
    v1_health = analyze_table_html_dom(v1_base)

    norm_views: dict[str, str] = {"v1": v1_base}
    view_p9c_rules: dict[str, list[str]] = {"v1": v1_p9c_rules}
    for vk, vh in rec.views.items():
        if vh and vh.strip():
            nv, nr = normalize_table_html_p9c(vh) if enable_p9c else (vh, [])
            norm_views[vk] = nv
            view_p9c_rules[vk] = nr

    present = [vk for vk in ("v2f", "v2h", "v2c", "v3", "v3s") if vk in norm_views]
    if not present:
        return ZeroLoraTableDecision(
            upgraded=bool(v1_p9c_rules),
            winner_view="v1",
            winner_html=v1_base,
            reason="p9c_only" if v1_p9c_rules else "keep_v1",
            p9c_rules_applied=tuple(v1_p9c_rules),
        )

    def _sim(a: str, b: str) -> float | None:
        return _get_or_compute_pair_sim(rec, a, b, norm_views)

    # Clean Single-Table Anti-Drift Guard: active when v1 is healthy on <=2-table page & v2f agrees
    t1f = _sim("v1", "v2f")
    t1h = _sim("v1", "v2h")
    v1_is_damaged = (
        (not v1_health.parseable)
        or v1_health.is_ragged
        or v1_health.has_body_or_trailing_empty_tr
        or v1_health.has_unclosed_tags
        or v1_health.col_collapsed
    )
    clean_guard_active = bool(
        enable_clean_guard
        and (not v1_is_damaged)
        and v1_health.is_healthy
        and rec.n_pp_tables <= 2
        and 1 <= rec.n_md_tables <= 2
        and rec.n_md_tables >= rec.n_pp_tables
    )
    fp_unanimous_v1 = (t1f is not None and t1h is not None and min(t1f, t1h) >= 0.96)
    v2f_confirms_v1 = (t1f is not None and t1f >= 0.97)

    # Stage 1: 3-View Unanimous Consensus (v2f + v2h + v3)
    if all(k in norm_views for k in ("v2f", "v2h", "v3")):
        s_fh = _sim("v2f", "v2h") or 0.0
        s_f3 = _sim("v2f", "v3") or 0.0
        s_h3 = _sim("v2h", "v3") or 0.0
        s_1f = _sim("v1", "v2f") or 0.0
        s_1h = _sim("v1", "v2h") or 0.0
        s_13 = _sim("v1", "v3") or 0.0
        min_ag = min(s_fh, s_f3, s_h3)
        max_v1 = max(s_1f, s_1h, s_13)
        if min_ag >= 0.95 and min_ag >= max_v1 + 0.10:
            obs = compute_table_observable_metrics(v1_base, norm_views["v2f"])
            ok, _ = check_zero_lora_table_safety(obs, h3_max_tr_ratio=h3_max_tr_ratio, min_char_pres=0.95, min_num_pres=0.95)
            if ok:
                return ZeroLoraTableDecision(True, "v2f", norm_views["v2f"], "MBR_3view_unanimous_v2f", tuple(view_p9c_rules["v2f"]))
        # Severe collapse rescue (v1 < 0.70, 3 views agree >= 0.75)
        if max_v1 < 0.70 and min_ag >= 0.75:
            obs = compute_table_observable_metrics(v1_base, norm_views["v3"])
            ok, _ = check_zero_lora_table_safety(
                obs,
                h3_max_tr_ratio=h3_max_tr_ratio,
                min_char_pres=0.75,
                min_num_pres=0.75,
                allow_row_drop_if_v1_broken=True,
                require_non_shrinking_vis_chars=(not v1_is_damaged),
            )
            if ok:
                return ZeroLoraTableDecision(True, "v3", norm_views["v3"], "MBR_severe_collapse_v3", tuple(view_p9c_rules["v3"]))

    # Stage 2: Damaged-v1 Multi-View Structural Rescue (ONLY when v1 stays damaged AFTER P9c!)
    if v1_is_damaged:
        # Require full-page/cross-modal corroboration in Zero-LoRA (ban ALL crop-only pairs v2c+v3/v3+v3s!)
        candidate_pairs: list[tuple[str, str, str]] = [
            ("v2f", "v2h", "v2h"),
            ("v2h", "v3", "v2h"),
            ("v2h", "v3s", "v2h"),
        ]
        if not is_zero_lora:
            candidate_pairs.append(("v3", "v3s", "v3s"))
        for va, vb, pref in candidate_pairs:
            if va not in norm_views or vb not in norm_views:
                continue
            sab = _sim(va, vb) or 0.0
            s1a = _sim("v1", va) or 0.0
            s1b = _sim("v1", vb) or 0.0
            if sab >= 0.85 and sab > max(s1a, s1b) + 0.03:
                for wk in (pref, vb if pref == va else va):
                    obs = compute_table_observable_metrics(v1_base, norm_views[wk])
                    ok, why = _qualifies_damaged_v1_multiview_rescue(obs, h3_max_tr_ratio=h3_max_tr_ratio)
                    if ok:
                        return ZeroLoraTableDecision(
                            True, wk, norm_views[wk], f"{why}_{va}_{vb}_{wk}", tuple(view_p9c_rules[wk])
                        )

    # Stage 3: High-Agreement Cross-Modal (v2h + v3/v3s) with >= 2 views beating v1
    # Pure zero-loss colspan consolidation (v2h + crop >= 0.95) and 3-view cross-scale
    # span consensus (v2h + v3 + v3s >= 0.97) are allowed even when v2f echoes v1.
    for crop_k in ("v3s", "v3"):
        if "v2h" not in norm_views or crop_k not in norm_views:
            continue
        shc = _sim("v2h", crop_k) or 0.0
        s1h_v = _sim("v1", "v2h") or 0.0
        s1c_v = _sim("v1", crop_k) or 0.0
        if shc >= float(crossmodal_min_agree) and shc > max(s1h_v, s1c_v) + 0.02:
            for wk in ("v2h", crop_k):
                votes = 0
                for ov in present:
                    if ov == wk:
                        continue
                    t_co = _sim(wk, ov)
                    t_1o = _sim("v1", ov)
                    if t_co is not None and t_1o is not None and t_co > t_1o + 1e-4:
                        votes += 1
                obs = compute_table_observable_metrics(v1_base, norm_views[wk])
                ok, why = _qualifies_high_agreement_crossmodal_upgrade(obs, h3_max_tr_ratio=h3_max_tr_ratio)
                if not ok:
                    continue
                is_colspan_consol = why == "ZL_crossmodal_colspan_consolidation" and shc >= 0.95
                if (clean_guard_active and (fp_unanimous_v1 or v2f_confirms_v1)) and not is_colspan_consol:
                    continue
                min_votes = 1 if (is_colspan_consol or len(present) < 3) else 2
                if votes < min_votes:
                    continue
                return ZeroLoraTableDecision(
                    True, wk, norm_views[wk], f"{why}_v2h_{crop_k}_{wk}", tuple(view_p9c_rules[wk])
                )

    # Stage 3b: Cross-Scale 3-View Zero-Loss Span Consensus (v2h + v3 + v3s >= 0.97)
    # Catches subtle rowspan/colspan boundary fixes where full-page 1.55x + two independent 2.0x crops
    # unanimously agree on an identical-text, identical-grid structural correction.
    if all(k in norm_views for k in ("v2h", "v3", "v3s")):
        s_h3 = _sim("v2h", "v3") or 0.0
        s_h3s = _sim("v2h", "v3s") or 0.0
        s_33s = _sim("v3", "v3s") or 0.0
        min_cs = min(s_h3, s_h3s, s_33s)
        max_v1_cs = max(_sim("v1", "v2h") or 0.0, _sim("v1", "v3") or 0.0, _sim("v1", "v3s") or 0.0)
        if min_cs >= 0.97 and min_cs >= max_v1_cs + 0.05:
            for wk in ("v2h", "v3s", "v3"):
                obs = compute_table_observable_metrics(v1_base, norm_views[wk])
                ok_cs, _ = check_zero_lora_table_safety(
                    obs,
                    h3_max_tr_ratio=h3_max_tr_ratio,
                    min_char_pres=0.995,
                    min_num_pres=0.995,
                    allow_row_drop_if_v1_broken=False,
                    require_non_shrinking_vis_chars=True,
                )
                span_changed = (
                    obs.cand_health.rowspan_count != obs.v1_health.rowspan_count
                    or obs.cand_health.colspan_count != obs.v1_health.colspan_count
                    or _canonical_table_for_sim(norm_views[wk]) != _canonical_table_for_sim(v1_base)
                )
                if (
                    ok_cs
                    and span_changed
                    and obs.char_pres >= 0.995
                    and (obs.orig_num_count < 4 or obs.num_pres >= 0.995)
                    and obs.vis_char_delta >= 0
                    and obs.cand_tr == obs.orig_tr
                    and obs.cand_health.mode_cols == obs.v1_health.mode_cols
                    and obs.delta_empty_cells <= 0
                    and obs.delta_nonempty_cells == 0
                ):
                    return ZeroLoraTableDecision(
                        True, wk, norm_views[wk], f"ZL_crossscale_3view_span_consensus_{wk}", tuple(view_p9c_rules[wk])
                    )

    # Stage 4: Cross-Scale Crop Consensus (v3 1.0x + v3s 1.35x)
    # Banned in Zero-LoRA without full-page corroboration;
    # full-page corroborated v2h+v3/v3s & 3-view unanimous remain active in Stages 1–3!
    if (not is_zero_lora) and "v3" in norm_views and "v3s" in norm_views and not (clean_guard_active and fp_unanimous_v1):
        s33s = _sim("v3", "v3s") or 0.0
        s13 = _sim("v1", "v3") or 0.0
        s13s = _sim("v1", "v3s") or 0.0
        min_ag = 0.88 if clean_guard_active else 0.82
        margin = 0.06 if clean_guard_active else 0.05
        if s33s >= min_ag and s33s >= max(s13, s13s) + margin and min(s13, s13s) < 0.995:
            obs = compute_table_observable_metrics(v1_base, norm_views["v3s"])
            is_corroborated_collapse_rescue = (
                (not clean_guard_active)
                and s33s >= 0.85
                and obs.vis_char_ratio >= 1.80
                and obs.nonempty_cell_ratio >= 1.80
                and obs.delta_nonempty_cells >= 6
                and (not obs.cand_has_loop)
            )
            ok, _ = check_zero_lora_table_safety(
                obs,
                h3_max_tr_ratio=4.0 if is_corroborated_collapse_rescue else h3_max_tr_ratio,
                min_char_pres=0.85 if is_corroborated_collapse_rescue else (0.95 if clean_guard_active else 0.92),
                min_num_pres=0.85 if is_corroborated_collapse_rescue else 0.95,
                require_non_shrinking_vis_chars=True,
            )
            if ok:
                return ZeroLoraTableDecision(
                    True, "v3s", norm_views["v3s"], "MBR_v3_v3s_v3s", tuple(view_p9c_rules["v3s"])
                )

    # Stage 5: Dense >=4-table page guarded rescue (strictly replaces blind PA_v3 in Zero-LoRA!)
    if (rec.n_pp_tables >= 4 or rec.n_md_tables >= 4) and any(k in norm_views for k in ("v3", "v3s")):
        if not is_zero_lora:
            if "v3" in norm_views:
                # Multi-LoRA mode (f10 specialist present) can allow standard PA_v3 with H3+H4
                obs = compute_table_observable_metrics(v1_base, norm_views["v3"])
                ok, _ = check_zero_lora_table_safety(
                    obs,
                    h3_max_tr_ratio=h3_max_tr_ratio,
                    min_char_pres=0.85,
                    min_num_pres=0.85,
                    allow_row_drop_if_v1_broken=True,
                    require_non_shrinking_vis_chars=False,
                )
                if ok:
                    return ZeroLoraTableDecision(True, "v3", norm_views["v3"], "PA_v3_lora", tuple(view_p9c_rules["v3"]))
        else:
            # Zero-LoRA mode: blind PA_v3 BANNED; ONLY strict proven content/collapsed/header rescue allowed!
            # Evaluate both v3 and v3s and prefer structural/colspan consolidation over single-row header rescues.
            best_dense: tuple[int, str, str, tuple[str, ...]] | None = None
            _dense_priority = {
                "ZL_dense_collapsed_v1_rescue": 4,
                "ZL_dense_damaged_v1_rescue": 4,
                "ZL_dense_colspan_consolidation": 3,
                "ZL_dense_header_row_rescue": 2,
                "ZL_dense_title_text_rescue": 1,
            }
            for wk in ("v3", "v3s"):
                if wk not in norm_views:
                    continue
                obs = compute_table_observable_metrics(v1_base, norm_views[wk])
                ok, why = _qualifies_dense_zero_lora_rescue(
                    obs,
                    n_pp_tables=rec.n_pp_tables,
                    n_md_tables=rec.n_md_tables,
                    h3_max_tr_ratio=h3_max_tr_ratio,
                    v1_html=v1_base,
                    cand_html=norm_views[wk],
                )
                if ok:
                    prio = _dense_priority.get(why, 1)
                    if best_dense is None or prio > best_dense[0]:
                        best_dense = (prio, wk, why, tuple(view_p9c_rules[wk]))
            if best_dense is not None:
                _, wk, why, p9c_applied = best_dense
                return ZeroLoraTableDecision(True, wk, norm_views[wk], why, p9c_applied)

    # Stage 5b: Pure horizontal empty-filler colspan banner consolidation on 2..3-table pages
    # (strict zero-text-loss & zero-rowspan-inflation guard: char_pres>=0.995, num_pres>=0.995,
    #  delta_nonempty_cells==0, cand_tr==orig_tr, delta_empty_cells<=-10, colspan increases)
    if is_zero_lora and any(k in norm_views for k in ("v3", "v3s")):
        for wk in ("v3", "v3s"):
            if wk not in norm_views:
                continue
            obs = compute_table_observable_metrics(v1_base, norm_views[wk])
            ok_safe, _ = check_zero_lora_table_safety(
                obs,
                h3_max_tr_ratio=h3_max_tr_ratio,
                min_char_pres=0.995,
                min_num_pres=0.995,
                allow_row_drop_if_v1_broken=False,
                require_non_shrinking_vis_chars=True,
            )
            if (
                ok_safe
                and obs.char_pres >= 0.995
                and (obs.orig_num_count < 4 or obs.num_pres >= 0.995)
                and obs.vis_char_delta >= 0
                and obs.cand_tr == obs.orig_tr
                and obs.cand_health.mode_cols == obs.v1_health.mode_cols
                and obs.delta_nonempty_cells == 0
                and obs.delta_empty_cells <= -10
                and obs.cand_health.colspan_count > obs.v1_health.colspan_count
                and obs.cand_health.rowspan_count <= obs.v1_health.rowspan_count
            ):
                return ZeroLoraTableDecision(
                    True, wk, norm_views[wk], "ZL_dense_colspan_consolidation", tuple(view_p9c_rules[wk])
                )

    return ZeroLoraTableDecision(
        upgraded=bool(v1_p9c_rules),
        winner_view="v1",
        winner_html=v1_base,
        reason="p9c_only" if v1_p9c_rules else "keep_v1",
        p9c_rules_applied=tuple(v1_p9c_rules),
    )


__all__ = [
    "TABLE_RE",
    "DISP_FORMULA_RE",
    "MarkdownSpan",
    "TableDomHealth",
    "TablePairObservables",
    "ZeroLoraTableRecord",
    "ZeroLoraTableDecision",
    "extract_locked_spans",
    "strip_tables_and_display_formulas",
    "verify_prose_byte_lock",
    "apply_span_locked_refinement",
    "splice_refined_spans_with_byte_lock",
    "should_allow_stage0_geometry_mutation",
    "should_accept_table_free_lowres_p6_upgrade",
    "analyze_table_html_dom",
    "has_table_repetition_loop_pure",
    "normalize_table_html_p9c",
    "is_strictly_balanced_latex_pure",
    "normalize_display_formula_p9c",
    "compute_table_observable_metrics",
    "check_zero_lora_table_safety",
    "gate_cached_table_upgrade_zero_lora",
    "evaluate_zero_lora_v14plus_table_consensus",
]
