"""Guarded Physical Blurry-Scan, Deterministic 2-Column De-Interleave & Multi-Column XY-Cut Rescue.

100% single-weight Zero-LoRA (same VLM weight + CPU layout sidecar geometry),
100% zero-GT & zero-overfitting (zero filename, dataset, or corpus heuristics).
Implements strictly general-purpose physical/layout and mathematical structure repairs
with production anti-regression guards:

  * **Pure-CPU Deterministic Two-Column De-Interleaving & Prose Hygiene (0-VLM)**:
      - ``stride_numbered_para_group`` & ``stride_numbered_multiline``: when layout detects
        ``>= 2`` vertical columns and a contiguous run of ``>= 6`` unique numbered items forms
        a stride-permuted or row-interleaved arithmetic progression (``d in {1, 2}``), reorders
        ONLY those items (keeping attached formulas/continuations atomic) under 100% byte-exact
        ``TableLock``, 100% display-formula multiset conservation, and 100% character preservation.
      - ``alpha_2col_deinterleave``: when layout detects ``>= 2`` vertical columns and
        ``>= 12`` short headword entries form two disjoint sorted alphabetical streams
        interleaved at stride 2, de-interleaves them cleanly into ``[col_left] + [col_right]``.
      - ``fix_escaped_closing_inline_dollar``: repairs unambiguous escaped closing ``\\$`` on
        unclosed inline-math lines strictly outside ``<table>`` and display-formula spans.
  * **Queue Q2 (Clean Non-Overlapping 2–3 Column XY-Cut Reading-Order Rescue)**:
      - Triggered purely from layout-sidecar column geometry (clean 2–3 column
        gutter collapse or localized 3-column horizontal bands with low overlap).
      - Hardened with three production anti-regression guards:
        1. Column-aware anti-fragmentation veto: ``block_growth <= 1.25 * n_cols``
           (``<= 2.50x`` for 2 columns, ``<= 3.75x`` for 3 columns, min ``orig_blocks + 6``);
        2. Zero CJK-inside-``$$`` display-math overwrap veto;
        3. 100% byte-exact ``TableLock`` + ``FormulaLock``.
  * **Queue Q1 (Single-Column Blurry / Aged-Paper Scan Optical Rescue)**:
      - ``Q1a`` (prose-only) & ``Q1b`` (table-locked prose splice).
      - Pure text-ROI Crété-Roffet PSF blur / Laplacian / contrast trigger with
        saturation cap (``med_sat <= 95.0``) and crisp born-digital PDF veto (0% FP).
      - Strictly locked to single-column (``n_cols <= 1``), display-formula-free
        (``n_v1_formulas == 0`` and ``n_cand_formulas == 0``), non-shrinking
        preservation (``1.00 <= len_ratio <= 1.25``, ``char_pres >= 0.96``,
        ``digit_pres >= 0.97`` when ``v1_digits >= 20``), single-column
        ``block_growth <= 1.25x`` (min ``orig_blocks + 6``), and 100% byte-exact
        ``TableLock`` + ``FormulaLock``.

Gracefully degrades to a zero-VLM-call no-op when OpenCV or layout boxes are unavailable.
"""

from __future__ import annotations

import asyncio
import collections
import difflib
import inspect
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageFilter, ImageOps

from uzhi_ocr_luma.prose_rejoin_v2 import (
    extract_display_formulas_verbatim,
    extract_tables_verbatim,
)
from uzhi_ocr_luma.runaway_guard import TRUNCATED_FINISH_REASONS, detect_semantic_or_structural_runaway
from uzhi_ocr_luma.zero_lora_v14plus_refiner import (
    BBOX_IMG_RE,
    TABLE_RE,
    extract_locked_spans,
    is_strictly_balanced_latex_pure,
)
from uzhi_ocr_luma.zero_lora_v150_weapons import verify_v150_markdown_locks

try:
    import numpy as np
except ImportError:  # pragma: no cover - core dep normally present
    np = None  # type: ignore[assignment]

try:
    import cv2  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional hybrid extra
    cv2 = None  # type: ignore[assignment]

TEXT_LAYOUT_LABELS: frozenset[str] = frozenset(
    {"text", "paragraph_title", "doc_title", "abstract", "reference_content", "figure_title"}
)
BODY_CONTENT_LABELS: frozenset[str] = frozenset(
    {
        "text",
        "paragraph_title",
        "doc_title",
        "abstract",
        "reference_content",
        "figure_title",
        "display_formula",
        "formula_number",
        "vertical_text",
        "footnote",
        "algorithm",
        "content",
    }
)

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
_RUNAWAY_SUBSTR_RE = re.compile(r"(.{15,90}?)\1{3,}")
_TABLE_SPLIT_RE = re.compile(r"(<table\b[^>]*>[\s\S]*?</table>)", re.IGNORECASE)
_DISP_FM_RE = re.compile(r"\$\$[\s\S]*?\$\$")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+\S")
_ITEM_NUM_RE = re.compile(r"^(?:0?(\d{1,3}))(?:\.(?=\s|$|\S)|[)、:]|\s+(?=\S))")
_POS_CONT_RE = re.compile(r"^(?:(?:vt|vi|adj|adv|prep|conj|pron|num|art|int|aux|pl|n|v|a|ad)\.|1[45]\.)\s*", re.I)
_WORD_HEAD_RE = re.compile(r"^([A-Za-z][A-Za-z\-]{2,})\b")
_INLINE_GLUED_ALPHA_2COL_RE = re.compile(
    r"^\s*([A-Za-z][A-Za-z'\-/]{1,28})\s+(.+?[\u4e00-\u9fff][^\n]*?)\s+([A-Za-z][A-Za-z'\-/]{1,28})\s+"
    r"((?:n\.|v\.|vt\.|vi\.|a\.|ad\.|adj\.|adv\.|prep\.|conj\.|pron\.|num\.|int\.|art\.|\d{1,2}\.?|\[|[\u4e00-\u9fff]).+)$"
)
_UNCLOSED_ESC_DOLLAR_RE = re.compile(r"^(\$[^$\n]*?(?:\\_|\\frac|\\sqrt|\\sum|\\int|[=^_])[^$\n]*?)\\\$\s*$")

VlmCallFn = Callable[..., str | Awaitable[str]]


# ---------------------------------------------------------------------------
# Typed Data Records
# ---------------------------------------------------------------------------


@dataclass
class LayoutBox:
    """Normalized layout bounding box with reading-order rank."""

    x0: float
    y0: float
    x1: float
    y1: float
    bw: float
    bh: float
    xc: float
    yc: float
    rank: int
    label: str
    conf: float


@dataclass
class ColumnLane:
    """Detected vertical column cluster of narrow layout blocks."""

    x0: float
    x1: float
    x0_med: float
    x1_med: float
    blocks: list[LayoutBox]


@dataclass
class CropBox:
    """Non-overlapping XY-Cut crop region ordered by layout reading-order rank."""

    kind: str  # "full_band" | "column_band" | "sbs_box"
    x0: float
    y0: float
    x1: float
    y1: float
    min_rank: int
    med_rank: float
    n_blocks: int


@dataclass
class LayoutSignals:
    """Pure layout-geometry and Markdown paragraph density signals."""

    n_cols: int
    col_blocks: int
    n_pp_text: int
    n_v1_paras: int
    para_to_pp_ratio: float
    row_aligned_pairs: int
    sbs3_blocks: int
    n_pp_tables: int
    n_v1_tables: int
    n_all_chars: int
    orig_w: int
    orig_h: int
    orig_px: int


@dataclass
class OpticalStats:
    """Pure text-ROI optical blur, contrast, saturation, and crisp-PDF signals."""

    w: int
    h: int
    min_side: int
    orig_px: int
    is_born_digital_crisp: bool
    med_sat: float
    exact_white_frac: float
    roi_ctr: float
    roi_bg_std: float
    roi_lap: float
    roi_blur_ratio: float
    med_pitch: float
    n_pp_text: int
    n_pp_tables: int


# ---------------------------------------------------------------------------
# VLM Adapter & Markdown Structural Helpers
# ---------------------------------------------------------------------------


async def _invoke_vlm(
    vlm_fn: VlmCallFn,
    image: Image.Image,
    prompt: str,
    max_tokens: int,
) -> str:
    """Invoke sync or async VLM callable cleanly while preserving ``_VLMText.finish_reason``."""
    res = vlm_fn(image, prompt, int(max_tokens))
    if inspect.isawaitable(res):
        res = await res
    if res is None:
        return ""
    return res if isinstance(res, str) else str(res)


def _clean_output_markdown(raw: str, *, strip_bbox_imgs: bool) -> str:
    txt = _THINK_RE.sub("", raw or "").strip()
    if strip_bbox_imgs:
        txt = BBOX_IMG_RE.sub("", txt).strip()
    return txt


def _non_ws_char_counter(text: str) -> collections.Counter[str]:
    return collections.Counter(_WS_RE.sub("", text or ""))


def _digit_counter(text: str) -> collections.Counter[str]:
    return collections.Counter(ch for ch in (text or "") if ch.isdigit())


def _multiset_preservation(orig: collections.Counter[str], cand: collections.Counter[str]) -> float:
    tot = sum(orig.values())
    if tot == 0:
        return 1.0
    kept = sum(min(cnt, cand.get(k, 0)) for k, cnt in orig.items())
    return float(kept) / float(tot)


def has_repetition_loop(text: str) -> bool:
    """Detect runaway prose repetition & semantic drift loops outside tables and display formulas."""
    if detect_semantic_or_structural_runaway(text or "")[0]:
        return True
    prose = _DISP_FM_RE.sub("\n\n", TABLE_RE.sub("\n\n", text or ""))
    if _RUNAWAY_SUBSTR_RE.search(prose):
        return True
    lines = [_WS_RE.sub(" ", ln).strip() for ln in prose.splitlines() if len(ln.strip()) >= 20]
    run = 1
    for i in range(1, len(lines)):
        if lines[i] == lines[i - 1]:
            run += 1
            if run >= 4:
                return True
        else:
            run = 1
    return False


def count_nonempty_markdown_blocks(md_text: str) -> int:
    """Count non-empty Markdown paragraph/block chunks separated by blank lines."""
    return len([blk for blk in re.split(r"\n\s*\n+", (md_text or "").strip()) if blk.strip()])


def max_allowed_block_count(orig_blocks: int, *, n_cols: int = 1) -> int:
    """Column-aware anti-fragmentation block ceiling: ``1.25 * max(1, n_cols)`` (min ``orig_blocks + 6``).

    - Single-column (Q1, ``n_cols <= 1``): ``<= 1.25x`` (at least ``orig_blocks + 6``).
    - Two-column (Q2, ``n_cols == 2``): ``<= 2.50x`` (permits separating glued 2-col paragraphs/glossaries
      while blocking catastrophic fragmentation).
    - Three-column (Q2, ``n_cols == 3``): ``<= 3.75x``.
    """
    eff_cols = max(1, int(n_cols))
    return max(orig_blocks + 6, int(1.25 * eff_cols * orig_blocks))


def has_new_cjk_in_display_math(v1_md: str, cand_md: str) -> bool:
    """Return True if ``cand_md`` introduces CJK characters inside ``$$...$$`` display math blocks."""
    orig_fms = extract_display_formulas_verbatim(v1_md)
    cand_fms = extract_display_formulas_verbatim(cand_md)
    orig_set = set(orig_fms)
    orig_cjk_total = sum(len(_CJK_CHAR_RE.findall(blk)) for blk in orig_fms)
    cand_cjk_total = sum(len(_CJK_CHAR_RE.findall(blk)) for blk in cand_fms)
    if cand_cjk_total > orig_cjk_total:
        return True
    return any((blk not in orig_set) and bool(_CJK_CHAR_RE.search(blk)) for blk in cand_fms)


def _extract_all_display_formula_spans(md_text: str) -> list[str]:
    _, fm_spans, _ = extract_locked_spans(md_text or "")
    return [sp.text for sp in fm_spans]


# ---------------------------------------------------------------------------
# Pure-CPU 0-VLM Deterministic Two-Column De-Interleaving & Prose Hygiene
# ---------------------------------------------------------------------------


def _split_top_blocks_locked(md: str) -> list[str]:
    """Split markdown into blank-line-separated blocks while keeping ``<table>`` and display formulas intact."""
    _, _, all_spans = extract_locked_spans(md or "")
    chunks: list[str] = []
    pos = 0
    for sp in all_spans:
        before = md[pos : sp.start]
        for p in re.split(r"\n[ \t]*\n+", before):
            if p.strip():
                chunks.append(p.strip("\n"))
        chunks.append(sp.text)
        pos = sp.end
    tail = md[pos:]
    for p in re.split(r"\n[ \t]*\n+", tail):
        if p.strip():
            chunks.append(p.strip("\n"))
    return chunks


def _is_table_block(blk: str) -> bool:
    return blk.lstrip().lower().startswith("<table")


def _is_display_formula_block(blk: str) -> bool:
    s = blk.lstrip()
    return s.startswith("$$") or s.startswith(r"\[")


def _extract_item_num(text: str) -> int | None:
    s = text.strip()
    if not s or _HEADING_RE.match(s) or _is_table_block(s) or _is_display_formula_block(s):
        return None
    m = _ITEM_NUM_RE.match(s)
    if not m:
        return None
    n = int(m.group(1))
    if 1 <= n <= 500:
        return n
    return None


def _is_stride_permuted_ap(nums: Sequence[int]) -> tuple[bool, int, int, int]:
    """Verify whether ``nums`` is a stride-permuted or row-interleaved arithmetic progression (``d in {1, 2}``)."""
    if len(nums) < 6:
        return False, 0, 0, 0
    uniq = sorted(set(nums))
    if len(uniq) < 6 or float(len(uniq)) / float(len(nums)) < 0.90:
        return False, 0, 0, 0
    diffs = [uniq[i + 1] - uniq[i] for i in range(len(uniq) - 1)]
    d_mode, _ = collections.Counter(diffs).most_common(1)[0]
    if d_mode not in (1, 2):
        return False, 0, 0, 0
    expected_span = (uniq[-1] - uniq[0]) // d_mode + 1
    if float(len(uniq)) / float(max(1, expected_span)) < 0.85:
        return False, 0, 0, 0

    invs = sum(1 for i in range(len(nums) - 1) if nums[i + 1] < nums[i])
    if invs == 0:
        return False, 0, 0, 0

    pos_diffs = [nums[i + 1] - nums[i] for i in range(len(nums) - 1) if nums[i + 1] > nums[i]]
    if pos_diffs:
        p_mode, p_freq = collections.Counter(pos_diffs).most_common(1)[0]
        if p_mode in (2 * d_mode, 3 * d_mode, 4 * d_mode, 5 * d_mode, 6 * d_mode):
            if p_freq >= 0.65 * len(pos_diffs) and 1 <= invs <= 6:
                return True, d_mode, p_mode, invs

    for k in (2, 3):
        buckets = [nums[j::k] for j in range(k)]
        if all(len(bk) >= 3 for bk in buckets):
            ok = sum(sum(1 for i in range(len(bk) - 1) if 0 < bk[i + 1] - bk[i] <= 2 * d_mode) for bk in buckets)
            tot = sum(len(bk) - 1 for bk in buckets)
            if ok / max(1, tot) >= 0.85 and invs >= 2:
                return True, d_mode, -k, invs
    return False, 0, 0, 0


def verify_deterministic_deinterleave_invariants(
    v1_md: str,
    cand_md: str,
    *,
    require_exact_char_multiset: bool,
) -> bool:
    """Verify 100% ordered ``TableLock``, 100% display-formula conservation, and exact char multiset."""
    if not (cand_md or "").strip():
        return False
    if "<think>" in cand_md or "</think>" in cand_md:
        return False
    if extract_tables_verbatim(cand_md) != extract_tables_verbatim(v1_md):
        return False
    v1_fms = _extract_all_display_formula_spans(v1_md)
    cand_fms = _extract_all_display_formula_spans(cand_md)
    if require_exact_char_multiset:
        if collections.Counter(cand_fms) != collections.Counter(v1_fms):
            return False
        if _non_ws_char_counter(cand_md) != _non_ws_char_counter(v1_md):
            return False
    else:
        if cand_fms != v1_fms:
            return False
    return True


def _try_reorder_multiline_numbered_section(blocks: Sequence[str]) -> tuple[list[str], dict[str, Any] | None]:
    """Reorder consecutive multi-line numbered paragraphs read in column-stride or interleaved order."""
    out = list(blocks)
    i = 0
    n = len(out)
    while i < n:
        j = i
        line_entries: list[tuple[int, str]] = []
        while j < n:
            blk = out[j]
            if _HEADING_RE.match(blk) or _is_table_block(blk) or _is_display_formula_block(blk):
                break
            sublines = [ln for ln in blk.splitlines() if ln.strip()]
            if len(sublines) >= 2 and all(_extract_item_num(ln) is not None for ln in sublines):
                for ln in sublines:
                    num = _extract_item_num(ln)
                    assert num is not None
                    line_entries.append((num, ln))
                j += 1
            else:
                break
        if j - i >= 2 and len(line_entries) >= 6:
            nums = [x[0] for x in line_entries]
            ok, d_mode, stride, invs = _is_stride_permuted_ap(nums)
            if ok:
                sorted_lines = [ln for _, ln in sorted(line_entries, key=lambda x: x[0])]
                out[i:j] = ["\n\n".join(sorted_lines)]
                return out, {
                    "rule": "stride_numbered_multiline",
                    "n_items": len(line_entries),
                    "d": d_mode,
                    "stride": stride,
                    "invs": invs,
                }
        i = max(i + 1, j)
    return list(blocks), None


def _try_reorder_paragraph_numbered_section(blocks: Sequence[str]) -> tuple[list[str], dict[str, Any] | None]:
    """Reorder stride-permuted numbered paragraph-groups within a single heading/table-bounded section."""
    units: list[tuple[int | None, list[str]]] = []
    i = 0
    n = len(blocks)
    while i < n:
        blk = blocks[i]
        if _HEADING_RE.match(blk) or _is_table_block(blk):
            units.append((None, [blk]))
            i += 1
            continue
        num = _extract_item_num(blk)
        if num is not None:
            grp = [blk]
            j = i + 1
            while j < n:
                nxt = blocks[j]
                if _HEADING_RE.match(nxt) or _is_table_block(nxt) or _extract_item_num(nxt) is not None:
                    break
                if len(nxt) > 260 and "$$" not in nxt and "$" not in nxt:
                    break
                grp.append(nxt)
                j += 1
            units.append((num, grp))
            i = j
        else:
            units.append((None, [blk]))
            i += 1

    best: tuple[int, int, int, int, int, int] | None = None
    u_len = len(units)
    a = 0
    while a < u_len:
        if units[a][0] is None:
            a += 1
            continue
        b = a
        while b < u_len and units[b][0] is not None:
            b += 1
        for s_idx in range(a, min(b, a + 4)):
            for e_idx in range(b, max(s_idx + 5, b - 4), -1):
                nums_clean = [int(u) for k in range(s_idx, e_idx) if (u := units[k][0]) is not None]
                ok, d_mode, stride, invs = _is_stride_permuted_ap(nums_clean)
                if ok:
                    cand = (e_idx - s_idx, s_idx, e_idx, d_mode, stride, invs)
                    if best is None or cand[0] > best[0]:
                        best = cand
                    break
        a = b

    if best is None:
        return list(blocks), None

    n_items, s_idx, e_idx, d_mode, stride, invs = best
    reordered_units = list(units)
    reordered_units[s_idx:e_idx] = sorted(units[s_idx:e_idx], key=lambda u: int(u[0] or 0))
    out_blocks = [blk for _, grp in reordered_units for blk in grp]
    return out_blocks, {
        "rule": "stride_numbered_para_group",
        "n_items": n_items,
        "d": d_mode,
        "stride": stride,
        "invs": invs,
    }


def reorder_stride_numbered_blocks(md: str, *, n_cols: int) -> tuple[str, dict[str, Any] | None]:
    """Pure-CPU deterministic stride-numbered multi-column block reorder (100% char & formula-multiset safe)."""
    if n_cols < 2 or not (md or "").strip():
        return md, None
    blocks = _split_top_blocks_locked(md)
    new_blocks, info = _try_reorder_multiline_numbered_section(blocks)
    if info is None:
        new_blocks, info = _try_reorder_paragraph_numbered_section(blocks)
    if info is None:
        return md, None
    cand = "\n\n".join(new_blocks)
    if not verify_deterministic_deinterleave_invariants(md, cand, require_exact_char_multiset=True):
        return md, None
    return cand, info


def deinterleave_alpha_two_column_glossary(md: str, *, n_cols: int) -> tuple[str, dict[str, Any] | None]:
    """Pure-CPU deterministic alternating 2-column alphabetical glossary de-interleaving.

    When layout sidecar detects ``n_cols >= 2``, uses standard statistical thresholds
    (``>= 12`` entries, ``in_rate >= 0.85``, ``raw_ok <= 0.60``, ``sep >= 0.85``).
    When a layout detector merges tightly-spaced 2-column glossaries into wide horizontal
    boxes (``n_cols < 2``), still applies under strictly stronger proof thresholds
    (``>= 16`` entries, ``in_rate >= 0.92``, ``raw_ok <= 0.55``, ``sep >= 0.95``)
    guarded by exact byte-for-byte non-whitespace character multiset conservation.
    """
    if not (md or "").strip():
        return md, None
    if extract_tables_verbatim(md) or _extract_all_display_formula_spans(md):
        return md, None

    strict_layoutless = n_cols < 2
    min_entries = 16 if strict_layoutless else 12
    min_in_rate = 0.92 if strict_layoutless else 0.85
    max_raw_ok = 0.55 if strict_layoutless else 0.60
    min_sep = 0.95 if strict_layoutless else 0.85

    blocks = _split_top_blocks_locked(md)
    units: list[tuple[str | None, list[str]]] = []
    i = 0
    n = len(blocks)
    while i < n:
        blk = blocks[i].strip()
        if _HEADING_RE.match(blk) or len(blk) > 140 or _POS_CONT_RE.match(blk):
            units.append((None, [blocks[i]]))
            i += 1
            continue
        m = _WORD_HEAD_RE.match(blk)
        if m:
            head = m.group(1).lower()
            grp = [blocks[i]]
            j = i + 1
            while j < n:
                nxt = blocks[j].strip()
                if len(nxt) <= 100 and (_POS_CONT_RE.match(nxt) or nxt in ("n", "v", "a", "adj", "adv", "vt", "vi")):
                    grp.append(blocks[j])
                    j += 1
                else:
                    break
            units.append((head, grp))
            i = j
        else:
            units.append((None, [blocks[i]]))
            i += 1

    u_len = len(units)
    a = 0
    while a < u_len:
        if units[a][0] is None:
            a += 1
            continue
        b = a
        while b < u_len and units[b][0] is not None:
            b += 1
        if b - a >= min_entries:
            for s_idx in range(a, min(b - (min_entries - 1), a + 5)):
                words = [str(units[k][0]) for k in range(s_idx, b)]
                ev = words[0::2]
                od = words[1::2]
                if len(ev) < 6 or len(od) < 6:
                    continue
                ok_ev = sum(1 for k in range(len(ev) - 1) if ev[k] <= ev[k + 1])
                ok_od = sum(1 for k in range(len(od) - 1) if od[k] <= od[k + 1])
                in_rate = float(ok_ev + ok_od) / float(max(1, (len(ev) - 1) + (len(od) - 1)))
                raw_ok = float(sum(1 for k in range(len(words) - 1) if words[k] <= words[k + 1])) / float(
                    max(1, len(words) - 1)
                )
                m_len = min(len(ev), len(od))
                lt_frac = float(sum(1 for k in range(m_len) if ev[k] < od[k])) / float(m_len)
                gt_frac = float(sum(1 for k in range(m_len) if od[k] < ev[k])) / float(m_len)
                sep = max(lt_frac, gt_frac)
                if in_rate >= min_in_rate and raw_ok <= max_raw_ok and sep >= min_sep:
                    seg = units[s_idx:b]
                    ev_u = seg[0::2]
                    od_u = seg[1::2]
                    ordered = (ev_u + od_u) if lt_frac >= gt_frac else (od_u + ev_u)
                    reordered = list(units)
                    reordered[s_idx:b] = ordered
                    cand = "\n\n".join(blk for _, grp in reordered for blk in grp)
                    if verify_deterministic_deinterleave_invariants(md, cand, require_exact_char_multiset=True):
                        return cand, {
                            "rule": "alpha_2col_deinterleave_layoutless" if strict_layoutless else "alpha_2col_deinterleave",
                            "n_entries": len(words),
                            "in_rate": round(in_rate, 3),
                            "raw_ok": round(raw_ok, 3),
                            "sep": round(sep, 3),
                        }
        a = b
    return md, None


def deinterleave_inline_glued_alpha_glossary(md: str) -> tuple[str, dict[str, Any] | None]:
    """Pure-CPU deterministic splitter for inline-glued 2-column alphabetical bilingual glossaries.

    Handles full-page VLM outputs where two side-by-side alphabetical vocabulary columns were
    glued onto the same line (e.g. ``wordA defA wordB defB``). Strictly requires zero tables,
    zero display formulas, ``>= 10`` contiguous matching single-line entries, both left and right
    columns ``>= 88%`` alphabetically monotonic, ``>= 95%`` strict ``left < right`` lexical
    separation, and 100% byte-exact non-whitespace character multiset conservation.
    """
    if not (md or "").strip():
        return md, None
    if extract_tables_verbatim(md) or _extract_all_display_formula_spans(md):
        return md, None

    blocks = _split_top_blocks_locked(md)
    parsed: list[tuple[str, str, str, str] | None] = []
    for blk in blocks:
        s = blk.strip()
        if not s or "\n" in s or len(s) > 160 or _HEADING_RE.match(s):
            parsed.append(None)
            continue
        m = _INLINE_GLUED_ALPHA_2COL_RE.match(s)
        if m:
            w1, d1, w2, d2 = m.group(1), m.group(2).strip(), m.group(3), m.group(4).strip()
            parsed.append((w1.lower(), w2.lower(), f"{w1} {d1}", f"{w2} {d2}"))
        else:
            parsed.append(None)

    n = len(blocks)
    a = 0
    while a < n:
        if parsed[a] is None:
            a += 1
            continue
        b = a
        while b < n and parsed[b] is not None:
            b += 1
        if b - a >= 10:
            run = [parsed[k] for k in range(a, b) if parsed[k] is not None]
            w1s = [r[0] for r in run]
            w2s = [r[1] for r in run]
            ok1 = float(sum(1 for k in range(len(w1s) - 1) if w1s[k] <= w1s[k + 1])) / float(max(1, len(w1s) - 1))
            ok2 = float(sum(1 for k in range(len(w2s) - 1) if w2s[k] <= w2s[k + 1])) / float(max(1, len(w2s) - 1))
            sep = float(sum(1 for r in run if r[0] < r[1])) / float(len(run))
            if ok1 >= 0.88 and ok2 >= 0.88 and sep >= 0.95:
                left_col = [r[2] for r in run]
                right_col = [r[3] for r in run]
                rebuilt = list(blocks[:a]) + left_col + right_col + list(blocks[b:])
                cand = "\n\n".join(rebuilt)
                if verify_deterministic_deinterleave_invariants(md, cand, require_exact_char_multiset=True):
                    return cand, {
                        "rule": "inline_glued_alpha_2col_deinterleave",
                        "n_pairs": len(run),
                        "ok1": round(ok1, 3),
                        "ok2": round(ok2, 3),
                        "sep": round(sep, 3),
                    }
        a = b
    return md, None


def _clean_prose_segment_deterministic(seg: str) -> tuple[str, list[str]]:
    """Apply zero-regression deterministic prose hygiene to a single non-table, non-display-formula segment."""
    applied: list[str] = []
    out = seg
    if "<think>" in out:
        nxt = _THINK_RE.sub("", out)
        if nxt != out:
            out = nxt
            applied.append("strip_think_leak")

    lines = out.splitlines(keepends=True)
    fixed_dollar = False
    for idx, ln in enumerate(lines):
        nl = "\n" if ln.endswith("\n") else ""
        core = ln[:-1] if nl else ln
        if core.startswith("$") and core.rstrip().endswith(r"\$"):
            unesc_cnt = len(re.findall(r"(?<!\\)\$", core))
            if unesc_cnt % 2 == 1 and _UNCLOSED_ESC_DOLLAR_RE.match(core):
                lines[idx] = _UNCLOSED_ESC_DOLLAR_RE.sub(r"\1$", core) + nl
                fixed_dollar = True
    if fixed_dollar:
        out = "".join(lines)
        applied.append("fix_escaped_closing_inline_dollar")

    if _RUNAWAY_SUBSTR_RE.search(out):
        nxt = _RUNAWAY_SUBSTR_RE.sub(r"\1", out)
        if nxt != out:
            out = nxt
            applied.append("collapse_runaway_substr_loop")

    raw_lines = out.splitlines()
    dedup_lines: list[str] = []
    run_len = 0
    prev_norm = ""
    collapsed_lines = False
    for ln in raw_lines:
        norm = _WS_RE.sub(" ", ln).strip()
        if len(norm) >= 20 and norm == prev_norm:
            run_len += 1
            if run_len >= 4:
                collapsed_lines = True
                continue
        else:
            run_len = 1
            prev_norm = norm
        dedup_lines.append(ln)
    if collapsed_lines:
        out = "\n".join(dedup_lines) + ("\n" if out.endswith("\n") else "")
        applied.append("collapse_runaway_line_loop")

    return out, applied


def apply_deterministic_prose_hygiene(md: str) -> tuple[str, list[str]]:
    """Apply deterministic inline-math/prose hygiene strictly outside ``<table>`` and display-formula spans."""
    if not (md or "").strip():
        return md, []
    _, _, all_spans = extract_locked_spans(md)
    parts: list[str] = []
    rules: list[str] = []
    pos = 0
    for sp in all_spans:
        seg, seg_rules = _clean_prose_segment_deterministic(md[pos : sp.start])
        parts.append(seg)
        rules.extend(seg_rules)
        parts.append(sp.text)
        pos = sp.end
    tail_seg, tail_rules = _clean_prose_segment_deterministic(md[pos:])
    parts.append(tail_seg)
    rules.extend(tail_rules)
    cand = "".join(parts)
    if cand == md:
        return md, []
    if not verify_deterministic_deinterleave_invariants(md, cand, require_exact_char_multiset=False):
        return md, []
    return cand, sorted(set(rules))


def run_deterministic_two_column_deinterleave(md: str, *, n_cols: int) -> tuple[str, dict[str, Any]]:
    """Run pure-CPU 0-VLM deterministic repairs under strict TableLock & Formula multiset conservation."""
    cur = md
    ro_info: dict[str, Any] | None = None
    cur, ro_info = reorder_stride_numbered_blocks(cur, n_cols=n_cols)
    if ro_info is None:
        cur, ro_info = deinterleave_alpha_two_column_glossary(cur, n_cols=n_cols)
    if ro_info is None:
        cur, ro_info = deinterleave_inline_glued_alpha_glossary(cur)
    cur, hyg_rules = apply_deterministic_prose_hygiene(cur)
    return cur, {
        "changed": cur != md,
        "ro_fixed": ro_info is not None,
        "ro_info": ro_info,
        "hygiene_rules": hyg_rules,
    }


# ---------------------------------------------------------------------------
# Layout Normalization & Multi-Column XY-Cut Geometry
# ---------------------------------------------------------------------------


def _poly_bbox(poly: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    xs = [float(p[0]) for p in poly]
    ys = [float(p[1]) for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def normalize_layout_blocks(
    layout_or_blocks: Any,
    img_w: int,
    img_h: int,
) -> list[dict[str, Any]]:
    """Convert ``LayoutPageResult``, ``PPDocLayoutV4Block`` list, or dict list into uniform dicts."""
    if layout_or_blocks is None:
        return []
    raw_blocks = getattr(layout_or_blocks, "blocks", layout_or_blocks)
    if not isinstance(raw_blocks, Sequence):
        return []
    out: list[dict[str, Any]] = []
    for blk in raw_blocks:
        if isinstance(blk, Mapping):
            lbl = str(blk.get("category") or blk.get("label") or "")
            conf = float(blk.get("confidence", blk.get("score", 0.0)))
            rank = int(blk.get("reading_order_rank", 0))
            poly = blk.get("polygon") or ()
            if len(poly) < 3 and "bbox" in blk:
                x0, y0, x1, y1 = [float(v) for v in blk["bbox"]]
                poly = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        else:
            lbl = str(getattr(blk, "category", None) or getattr(blk, "label", "") or "")
            conf = float(getattr(blk, "confidence", 0.0))
            rank = int(getattr(blk, "reading_order_rank", 0))
            poly = getattr(blk, "polygon", ()) or ()
            if len(poly) < 3 and hasattr(blk, "aabb"):
                x0, y0, x1, y1 = blk.aabb(img_w, img_h)
                poly = ((float(x0), float(y0)), (float(x1), float(y0)), (float(x1), float(y1)), (float(x0), float(y1)))
        if len(poly) < 3:
            continue
        out.append({"label": lbl, "confidence": conf, "polygon": poly, "reading_order_rank": rank})
    return out


def detect_vertical_columns(
    blocks: Sequence[Mapping[str, Any]],
    w: int,
    h: int,
    *,
    conf_min: float = 0.45,
) -> tuple[list[ColumnLane], list[LayoutBox]]:
    """Cluster narrow text blocks into verified side-by-side vertical column lanes."""
    tboxes: list[LayoutBox] = []
    for b in blocks:
        lbl = str(b.get("label") or "")
        conf = float(b.get("confidence", 0.0))
        if lbl not in TEXT_LAYOUT_LABELS or conf < conf_min:
            continue
        poly = b.get("polygon") or ()
        if len(poly) < 3:
            continue
        x0, y0, x1, y1 = _poly_bbox(poly)
        bw, bh = x1 - x0, y1 - y0
        if bw <= 4.0 or bh <= 4.0:
            continue
        tboxes.append(
            LayoutBox(
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                bw=bw,
                bh=bh,
                xc=0.5 * (x0 + x1),
                yc=0.5 * (y0 + y1),
                rank=int(b.get("reading_order_rank", 0)),
                label=lbl,
                conf=conf,
            )
        )
    narrow = [b for b in tboxes if b.bw < 0.58 * float(w)]
    if len(narrow) < 4:
        return [], tboxes

    clusters: list[ColumnLane] = []
    for box in sorted(narrow, key=lambda item: item.xc):
        best_c: ColumnLane | None = None
        best_ov = 0.0
        for c in clusters:
            ov = min(box.x1, c.x1_med) - max(box.x0, c.x0_med)
            denom = max(1.0, min(box.bw, c.x1_med - c.x0_med))
            if ov / denom >= 0.35 and ov / denom > best_ov:
                best_ov = ov / denom
                best_c = c
        if best_c is not None:
            best_c.blocks.append(box)
            xs0 = sorted(k.x0 for k in best_c.blocks)
            xs1 = sorted(k.x1 for k in best_c.blocks)
            best_c.x0_med, best_c.x1_med = xs0[len(xs0) // 2], xs1[len(xs1) // 2]
            best_c.x0, best_c.x1 = min(best_c.x0, box.x0), max(best_c.x1, box.x1)
        else:
            clusters.append(ColumnLane(x0=box.x0, x1=box.x1, x0_med=box.x0, x1_med=box.x1, blocks=[box]))

    valid = [
        c
        for c in clusters
        if len(c.blocks) >= 2 and (max(b.y1 for b in c.blocks) - min(b.y0 for b in c.blocks)) >= 0.10 * float(h)
    ]
    valid.sort(key=lambda c: 0.5 * (c.x0_med + c.x1_med))

    merged: list[ColumnLane] = []
    for c in valid:
        if not merged:
            merged.append(c)
            continue
        prev = merged[-1]
        ov = min(c.x1_med, prev.x1_med) - max(c.x0_med, prev.x0_med)
        denom = max(1.0, min(c.x1_med - c.x0_med, prev.x1_med - prev.x0_med))
        if ov / denom >= 0.25:
            prev.blocks.extend(c.blocks)
            xs0 = sorted(k.x0 for k in prev.blocks)
            xs1 = sorted(k.x1 for k in prev.blocks)
            prev.x0_med, prev.x1_med = xs0[len(xs0) // 2], xs1[len(xs1) // 2]
            prev.x0, prev.x1 = min(prev.x0, c.x0), max(prev.x1, c.x1)
        else:
            merged.append(c)

    if len(merged) >= 2:
        has_side = False
        for i in range(len(merged)):
            yi0 = min(b.y0 for b in merged[i].blocks)
            yi1 = max(b.y1 for b in merged[i].blocks)
            for j in range(i + 1, len(merged)):
                yj0 = min(b.y0 for b in merged[j].blocks)
                yj1 = max(b.y1 for b in merged[j].blocks)
                y_ov = min(yi1, yj1) - max(yi0, yj0)
                if y_ov >= 0.15 * min(yi1 - yi0, yj1 - yj0) and y_ov >= 0.08 * float(h):
                    has_side = True
                    break
            if has_side:
                break
        if not has_side:
            return [], tboxes
    return merged, tboxes


def _count_sbs3_blocks(tboxes: Sequence[LayoutBox], w: int) -> int:
    narrow = [b for b in tboxes if b.bw < 0.45 * float(w) and b.bh >= 12.0]
    cnt = 0
    for i, a in enumerate(narrow):
        mates = sum(
            1
            for j, b in enumerate(narrow)
            if i != j
            and (min(a.y1, b.y1) - max(a.y0, b.y0)) >= 0.50 * min(a.bh, b.bh)
            and (min(a.x1, b.x1) - max(a.x0, b.x0)) <= 0.0
        )
        if mates >= 2:
            cnt += 1
    return cnt


def compute_layout_signals(
    md: str,
    blocks: Sequence[Mapping[str, Any]],
    w: int,
    h: int,
) -> tuple[LayoutSignals, list[ColumnLane]]:
    """Compute multi-column geometry and Markdown paragraph density signals."""
    cols, tboxes = detect_vertical_columns(blocks, w, h)
    n_cols = len(cols)
    col_blocks = sum(len(c.blocks) for c in cols)
    n_pp_tables = sum(1 for b in blocks if b.get("label") == "table" and float(b.get("confidence", 0.0)) >= 0.45)
    n_v1_tables = len(extract_tables_verbatim(md))
    prose = _DISP_FM_RE.sub("\n\n", TABLE_RE.sub("\n\n", md or ""))
    v1_paras = [p.strip() for p in re.split(r"\n\s*\n+", prose) if p.strip() and not p.strip().startswith("<img ")]
    para_ratio = float(len(v1_paras)) / float(max(1, len(tboxes)))

    row_aligned = 0
    if n_cols >= 2:
        for ci in range(n_cols - 1):
            for a in cols[ci].blocks:
                for b in cols[ci + 1].blocks:
                    if min(a.y1, b.y1) - max(a.y0, b.y0) >= 0.55 * min(a.bh, b.bh):
                        row_aligned += 1
                        break

    sig = LayoutSignals(
        n_cols=n_cols,
        col_blocks=col_blocks,
        n_pp_text=len(tboxes),
        n_v1_paras=len(v1_paras),
        para_to_pp_ratio=round(para_ratio, 4),
        row_aligned_pairs=row_aligned,
        sbs3_blocks=_count_sbs3_blocks(tboxes, w),
        n_pp_tables=n_pp_tables,
        n_v1_tables=n_v1_tables,
        n_all_chars=len(_WS_RE.sub("", md or "")),
        orig_w=int(w),
        orig_h=int(h),
        orig_px=int(w) * int(h),
    )
    return sig, cols


def build_xycut_crop_plan(
    blocks: Sequence[Mapping[str, Any]],
    cols: Sequence[ColumnLane],
    w: int,
    h: int,
    *,
    conf_min: float = 0.40,
) -> list[CropBox]:
    """Build non-duplicating XY-Cut band + column crops sorted strictly by layout reading-order rank."""
    body: list[LayoutBox] = []
    for b in blocks:
        lbl = str(b.get("label") or "")
        conf = float(b.get("confidence", 0.0))
        if lbl not in BODY_CONTENT_LABELS or conf < conf_min:
            continue
        poly = b.get("polygon") or ()
        if len(poly) < 3:
            continue
        x0, y0, x1, y1 = _poly_bbox(poly)
        if x1 - x0 <= 4.0 or y1 - y0 <= 4.0:
            continue
        body.append(
            LayoutBox(
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                bw=x1 - x0,
                bh=y1 - y0,
                xc=0.5 * (x0 + x1),
                yc=0.5 * (y0 + y1),
                rank=int(b.get("reading_order_rank", 0)),
                label=lbl,
                conf=conf,
            )
        )
    if not body:
        return []

    full_spans = sorted([b for b in body if b.bw >= 0.58 * float(w)], key=lambda b: b.y0)
    narrow_body = [b for b in body if b.bw < 0.58 * float(w)]

    col_centers: list[float]
    if len(cols) >= 2:
        col_centers = [0.5 * (c.x0_med + c.x1_med) for c in cols]
    else:
        lanes: list[list[LayoutBox]] = []
        for nb in sorted(narrow_body, key=lambda b: b.xc):
            placed = False
            for ln in lanes:
                lx0 = min(k.x0 for k in ln)
                lx1 = max(k.x1 for k in ln)
                ov = min(nb.x1, lx1) - max(nb.x0, lx0)
                if ov >= 0.25 * min(nb.bw, lx1 - lx0):
                    ln.append(nb)
                    placed = True
                    break
            if not placed:
                lanes.append([nb])
        if len(lanes) < 2:
            return []
        col_centers = sorted(sum(k.xc for k in ln) / len(ln) for ln in lanes)

    cut_intervals: list[tuple[float, float, list[LayoutBox]]] = []
    for sp in full_spans:
        if cut_intervals and sp.y0 <= cut_intervals[-1][1] + 0.02 * float(h):
            py0, py1, pblks = cut_intervals[-1]
            pblks.append(sp)
            cut_intervals[-1] = (min(py0, sp.y0), max(py1, sp.y1), pblks)
        else:
            cut_intervals.append((sp.y0, sp.y1, [sp]))

    regions: list[CropBox] = []
    y_cursor = 0.0
    col_bands: list[tuple[float, float]] = []
    for sp_y0, sp_y1, sp_blks in cut_intervals:
        if sp_y0 > y_cursor + 8.0:
            col_bands.append((y_cursor, sp_y0))
        ranks = sorted(b.rank for b in sp_blks)
        regions.append(
            CropBox(
                kind="full_band",
                x0=min(b.x0 for b in sp_blks),
                y0=min(b.y0 for b in sp_blks),
                x1=max(b.x1 for b in sp_blks),
                y1=max(b.y1 for b in sp_blks),
                min_rank=ranks[0],
                med_rank=float(ranks[len(ranks) // 2]),
                n_blocks=len(sp_blks),
            )
        )
        y_cursor = sp_y1
    if float(h) > y_cursor + 8.0:
        col_bands.append((y_cursor, float(h)))

    for by0, by1 in col_bands:
        band_blks = [b for b in narrow_body if by0 - 4.0 <= b.yc <= by1 + 4.0]
        if not band_blks:
            continue
        by_col: dict[int, list[LayoutBox]] = collections.defaultdict(list)
        for box in band_blks:
            best_ci = min(range(len(col_centers)), key=lambda ci: abs(box.xc - col_centers[ci]))
            by_col[best_ci].append(box)
        if len(by_col) == 1:
            only_blks = next(iter(by_col.values()))
            ranks = sorted(b.rank for b in only_blks)
            regions.append(
                CropBox(
                    kind="full_band",
                    x0=min(b.x0 for b in only_blks),
                    y0=min(b.y0 for b in only_blks),
                    x1=max(b.x1 for b in only_blks),
                    y1=max(b.y1 for b in only_blks),
                    min_rank=ranks[0],
                    med_rank=float(ranks[len(ranks) // 2]),
                    n_blocks=len(only_blks),
                )
            )
            continue

        ordered_cis = sorted(by_col.keys(), key=lambda ci: col_centers[ci])
        for pos_idx, ci in enumerate(ordered_cis):
            cblks = by_col[ci]
            ranks = sorted(b.rank for b in cblks)
            rx0 = min(b.x0 for b in cblks)
            rx1 = max(b.x1 for b in cblks)
            if pos_idx > 0:
                prev_blks = by_col[ordered_cis[pos_idx - 1]]
                prev_x1_med = sorted(b.x1 for b in prev_blks)[len(prev_blks) // 2]
                cur_x0_med = sorted(b.x0 for b in cblks)[len(cblks) // 2]
                if cur_x0_med > prev_x1_med:
                    rx0 = max(rx0, 0.5 * (prev_x1_med + cur_x0_med))
            if pos_idx + 1 < len(ordered_cis):
                nxt_blks = by_col[ordered_cis[pos_idx + 1]]
                cur_x1_med = sorted(b.x1 for b in cblks)[len(cblks) // 2]
                nxt_x0_med = sorted(b.x0 for b in nxt_blks)[len(nxt_blks) // 2]
                if nxt_x0_med > cur_x1_med:
                    rx1 = min(rx1, 0.5 * (cur_x1_med + nxt_x0_med))
            if rx1 <= rx0 + 8.0:
                rx0 = min(b.x0 for b in cblks)
                rx1 = max(b.x1 for b in cblks)
            regions.append(
                CropBox(
                    kind="column_band" if len(cols) >= 2 else "sbs_box",
                    x0=rx0,
                    y0=min(b.y0 for b in cblks),
                    x1=rx1,
                    y1=max(b.y1 for b in cblks),
                    min_rank=ranks[0],
                    med_rank=float(ranks[len(ranks) // 2]),
                    n_blocks=len(cblks),
                )
            )

    regions.sort(key=lambda r: (r.med_rank, r.min_rank, r.x0, r.y0))
    merged: list[CropBox] = []
    for reg in regions:
        if merged and merged[-1].kind == "full_band" and reg.kind == "full_band":
            prev = merged[-1]
            merged[-1] = CropBox(
                kind="full_band",
                x0=min(prev.x0, reg.x0),
                y0=min(prev.y0, reg.y0),
                x1=max(prev.x1, reg.x1),
                y1=max(prev.y1, reg.y1),
                min_rank=min(prev.min_rank, reg.min_rank),
                med_rank=min(prev.med_rank, reg.med_rank),
                n_blocks=prev.n_blocks + reg.n_blocks,
            )
        else:
            merged.append(reg)
    return merged


def max_crop_overlap_fraction(regions: Sequence[CropBox]) -> float:
    """Return maximum pairwise area overlap fraction relative to the smaller crop box."""
    max_ov = 0.0
    for i in range(len(regions)):
        a = regions[i]
        area_a = max(1.0, (a.x1 - a.x0) * (a.y1 - a.y0))
        for j in range(i + 1, len(regions)):
            b = regions[j]
            ix0, iy0 = max(a.x0, b.x0), max(a.y0, b.y0)
            ix1, iy1 = min(a.x1, b.x1), min(a.y1, b.y1)
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            if inter > 0.0:
                area_b = max(1.0, (b.x1 - b.x0) * (b.y1 - b.y0))
                max_ov = max(max_ov, inter / min(area_a, area_b))
    return max_ov


def render_region_crop(
    rgb: Image.Image,
    reg: CropBox,
    *,
    pad_px: int = 14,
    border_px: int = 24,
    max_pixels: int = 3_500_000,
) -> Image.Image:
    """Crop a planned XY-Cut region with bounded upscaling and clean white padding."""
    w, h = rgb.size
    ix0 = max(0, int(round(reg.x0)) - pad_px)
    iy0 = max(0, int(round(reg.y0)) - pad_px)
    ix1 = min(w, int(round(reg.x1)) + pad_px)
    iy1 = min(h, int(round(reg.y1)) + pad_px)
    crop = rgb.crop((ix0, iy0, max(ix0 + 16, ix1), max(iy0 + 16, iy1)))
    cw, ch = crop.size
    scale = 1.5 if min(cw, ch) < 750 else 1.0
    if scale > 1.0:
        nw, nh = int(round(cw * scale)), int(round(ch * scale))
        if nw * nh > max_pixels:
            f = (float(max_pixels) / float(max(1, nw * nh))) ** 0.5
            nw, nh = max(32, int(round(nw * f))), max(32, int(round(nh * f)))
        resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)
        crop.close()
        crop = resized
    elif cw * ch > max_pixels:
        f = (float(max_pixels) / float(max(1, cw * ch))) ** 0.5
        resized = crop.resize((max(32, int(round(cw * f))), max(32, int(round(ch * f)))), Image.Resampling.LANCZOS)
        crop.close()
        crop = resized
    if border_px > 0:
        padded = ImageOps.expand(crop, border=border_px, fill=(255, 255, 255))
        crop.close()
        crop = padded
    return crop


def stitch_crop_outputs(crop_texts: Sequence[str], *, strip_bbox_imgs: bool) -> str:
    """Stitch sequential XY-Cut crop transcriptions while deduplicating boundary overlap lines."""
    parts: list[str] = []
    seen_tail: set[str] = set()
    for raw in crop_texts:
        txt = _clean_output_markdown(raw, strip_bbox_imgs=strip_bbox_imgs)
        lines = txt.splitlines()
        out_lines: list[str] = []
        for idx, ln in enumerate(lines):
            norm = _WS_RE.sub(" ", ln).strip()
            if idx < 2 and len(norm) >= 24 and norm in seen_tail:
                continue
            out_lines.append(ln)
        seg = "\n".join(out_lines).strip()
        if seg:
            parts.append(seg)
            seen_tail.update(_WS_RE.sub(" ", ln).strip() for ln in out_lines[-3:] if len(ln.strip()) >= 24)
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Pure Text-ROI Optical Blur, Contrast & Aged-Paper Analyzer
# ---------------------------------------------------------------------------


def _laplacian_var(roi: Any) -> float:
    assert np is not None
    if cv2 is not None:
        return float(cv2.Laplacian(roi, cv2.CV_32F).var())
    arr = roi.astype(np.float32)
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0
    lap = -4.0 * arr[1:-1, 1:-1] + arr[:-2, 1:-1] + arr[2:, 1:-1] + arr[1:-1, :-2] + arr[1:-1, 2:]
    return float(lap.var())


def _blur3(roi: Any) -> Any:
    assert np is not None
    if cv2 is not None:
        return cv2.GaussianBlur(roi, (3, 3), 1.0)
    return np.asarray(Image.fromarray(roi, mode="L").filter(ImageFilter.GaussianBlur(radius=1.0)), dtype=np.uint8)


def _median_sat(rgb_arr: Any) -> float:
    assert np is not None
    if cv2 is not None:
        return float(np.median(cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2HSV)[:, :, 1]))
    mx = rgb_arr.max(axis=2).astype(np.float32)
    mn = rgb_arr.min(axis=2).astype(np.float32)
    return float(np.median(np.where(mx > 0, (mx - mn) / np.maximum(mx, 1.0) * 255.0, 0.0)))


def compute_optical_stats(rgb_arr: Any, blocks: Sequence[Mapping[str, Any]]) -> OpticalStats:
    """Measure pure text-ROI Crété-Roffet PSF blur ratio, Laplacian sharpness, contrast, and crisp-PDF cues."""
    assert np is not None
    h, w = int(rgb_arr.shape[0]), int(rgb_arr.shape[1])
    min_side = min(w, h)
    orig_px = w * h
    med_sat = _median_sat(rgb_arr)
    if cv2 is not None:
        gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY)
    else:
        gray = (
            0.299 * rgb_arr[:, :, 0].astype(np.float32)
            + 0.587 * rgb_arr[:, :, 1].astype(np.float32)
            + 0.114 * rgb_arr[:, :, 2].astype(np.float32)
        ).astype(np.uint8)

    exact_white_frac = float((gray >= 253).mean())
    ctrs: list[float] = []
    bg_stds: list[float] = []
    laps: list[float] = []
    blurs: list[float] = []
    pitches: list[float] = []
    bhs: list[float] = []
    n_tbl = 0

    for b in blocks:
        lbl = str(b.get("label") or "")
        conf = float(b.get("confidence", 0.0))
        if conf < 0.40:
            continue
        if lbl == "table":
            n_tbl += 1
            continue
        if lbl not in TEXT_LAYOUT_LABELS:
            continue
        poly = b.get("polygon") or ()
        if len(poly) < 3:
            continue
        x0, y0, x1, y1 = _poly_bbox(poly)
        bhs.append(max(1.0, y1 - y0))
        if conf < 0.45:
            continue
        ix0, iy0 = max(0, int(x0)), max(0, int(y0))
        ix1, iy1 = min(w, int(x1)), min(h, int(y1))
        if ix1 - ix0 < 24 or iy1 - iy0 < 14:
            continue
        roi = gray[iy0:iy1, ix0:ix1]
        rp05, rp50, rp95 = np.percentile(roi, [5, 50, 95])
        ctrs.append(float(rp95 - rp05))
        bg = roi[roi >= rp50]
        if bg.size >= 20:
            bg_stds.append(float(np.std(bg)))
        lv = _laplacian_var(roi)
        laps.append(lv)
        blurs.append(lv / max(1.0, _laplacian_var(_blur3(roi))))
        if iy1 - iy0 >= 24:
            thr = max(10.0, float(rp50) - 20.0)
            above = (roi < thr).mean(axis=1) > 0.03
            starts = int(np.sum(above[1:] & (~above[:-1])) + (1 if above[0] else 0))
            if starts >= 1:
                pitch = float(iy1 - iy0) / float(starts)
                if 6.0 <= pitch <= 120.0:
                    pitches.append(pitch)

    def _med(vals: Sequence[float], default: float) -> float:
        return float(np.median(vals)) if vals else default

    med_bh = _med(bhs, 0.0)
    roi_ctr = _med(ctrs, 255.0)
    roi_bg_std = _med(bg_stds, 0.0)
    roi_lap = _med(laps, _laplacian_var(gray))
    roi_blur = _med(blurs, 10.0)
    med_pitch = _med(pitches, med_bh if 6.0 <= med_bh <= 80.0 else 0.0)
    is_crisp = exact_white_frac >= 0.70 and roi_bg_std <= 1.0 and roi_blur >= 8.0 and min_side >= 1500

    return OpticalStats(
        w=w,
        h=h,
        min_side=min_side,
        orig_px=orig_px,
        is_born_digital_crisp=is_crisp,
        med_sat=round(med_sat, 2),
        exact_white_frac=round(exact_white_frac, 4),
        roi_ctr=round(roi_ctr, 1),
        roi_bg_std=round(roi_bg_std, 2),
        roi_lap=round(roi_lap, 1),
        roi_blur_ratio=round(roi_blur, 2),
        med_pitch=round(med_pitch, 1),
        n_pp_text=len(bhs),
        n_pp_tables=n_tbl,
    )


def restore_blurry_scan(
    rgb: Image.Image,
    *,
    apply_clahe: bool,
    upscale: float = 1.5,
    max_pixels: int = 6_000_000,
) -> Image.Image:
    """Apply gentle LAB-CLAHE contrast restoration, bounded Lanczos upscaling, and mild unsharp mask."""
    work = rgb
    owns_work = False
    if apply_clahe and cv2 is not None and np is not None:
        arr = np.asarray(rgb, dtype=np.uint8)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        merged = cv2.merge([clahe.apply(l_ch), a_ch, b_ch])
        work = Image.fromarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB), mode="RGB")
        owns_work = True
    try:
        w, h = work.size
        nw, nh = max(32, int(round(w * upscale))), max(32, int(round(h * upscale)))
        if nw * nh > max_pixels:
            f = (float(max_pixels) / float(max(1, nw * nh))) ** 0.5
            nw, nh = max(32, int(round(nw * f))), max(32, int(round(nh * f)))
        up = work.resize((nw, nh), Image.Resampling.LANCZOS)
        try:
            return up.filter(ImageFilter.UnsharpMask(radius=1.2, percent=95, threshold=4))
        finally:
            up.close()
    finally:
        if owns_work:
            work.close()


# ---------------------------------------------------------------------------
# Pure Zero-GT Queue Classifiers (Q1a/Q1b + Q2 ONLY)
# ---------------------------------------------------------------------------


def classify_q1_blurry_scan(
    opt: OpticalStats,
    *,
    n_v1_tables: int,
    n_cols: int = 0,
    n_v1_formulas: int = 0,
) -> tuple[bool, str]:
    """Classify Q1a (prose-only) & Q1b (table-locked prose splice): 0% crisp-PDF FP, 1-col & 0-formula locked."""
    if n_cols >= 2:
        return False, "multicol_ro_protection_veto"
    if n_v1_formulas > 0:
        return False, "display_formula_lock_veto"
    if opt.is_born_digital_crisp:
        return False, "crisp_born_digital_veto"
    if opt.med_sat > 95.0:
        return False, "vivid_colored_slide_veto"

    has_tbl = opt.n_pp_tables > 0 or n_v1_tables > 0
    if not has_tbl:
        if opt.orig_px < 620_000:
            return False, "p6_lowres_owned"
        if opt.orig_px > 6_000_000:
            return False, "ultra_highres_skip"
        if opt.n_pp_text >= 1 and opt.roi_blur_ratio < 4.5 and opt.roi_lap < 1400.0:
            return True, "q1a_severe_blur_or_aged_scan"
        if opt.n_pp_text >= 2 and opt.roi_blur_ratio < 5.5 and (opt.roi_lap < 2200.0 or opt.roi_ctr < 145.0):
            return True, "q1a_soft_or_lowcontrast_scan"
        return False, "optical_clean"

    if n_v1_tables < 1 or opt.n_pp_text < 2 or opt.orig_px < 620_000:
        return False, "table_prose_splice_unanchored"
    if opt.orig_px <= 6_000_000 and opt.roi_blur_ratio < 5.8 and (opt.roi_lap < 2000.0 or opt.roi_ctr < 145.0):
        return True, "q1b_blurry_table_prose_splice"
    return False, "table_page_optical_clean"


def classify_q2_multicol(
    sig: LayoutSignals,
    *,
    n_crops: int,
    max_overlap: float,
    tier: str = "core",
) -> tuple[bool, str]:
    """Classify clean non-overlapping 2–3 column & localized 3-column band reading-order rescues."""
    if sig.n_pp_tables > 0 or sig.n_v1_tables > 0:
        return False, "table_lock_skip"
    if not (2 <= n_crops <= 5):
        return False, f"crop_count_out_of_bounds({n_crops})"
    if max_overlap > 0.08:
        return False, f"overlapping_crop_plan({max_overlap:.2f})"

    if 2 <= sig.n_cols <= 3 and sig.col_blocks >= 20 and sig.para_to_pp_ratio <= 0.68:
        return True, "cross_column_gutter_collapse"
    if sig.n_cols <= 3 and sig.sbs3_blocks >= 3 and sig.para_to_pp_ratio <= 0.72 and sig.n_pp_text >= 15:
        return True, "localized_3col_band_collapse"
    if tier == "extended":
        if (
            2 <= sig.n_cols <= 3
            and n_crops <= 4
            and sig.orig_px >= 10_000_000
            and sig.col_blocks >= 15
            and sig.n_all_chars >= 3500
        ):
            return True, "ultra_highres_clean_2_3col"
    return False, "multicol_clean"


# ---------------------------------------------------------------------------
# Hardened Zero-Regression Acceptance Gates & TableLock Splicing
# ---------------------------------------------------------------------------


def splice_prose_with_table_lock(v1_md: str, cand_md: str) -> tuple[str | None, str]:
    """Splice candidate prose around ``v1_md``'s exact byte-identical ``<table>...</table>`` spans."""
    v1_parts = _TABLE_SPLIT_RE.split(v1_md or "")
    cand_parts = _TABLE_SPLIT_RE.split(cand_md or "")
    v1_tables = v1_parts[1::2]
    cand_tables = cand_parts[1::2]
    if not v1_tables or len(cand_tables) != len(v1_tables):
        return None, f"table_slot_mismatch({len(cand_tables)}!={len(v1_tables)})"

    out_chunks: list[str] = []
    for idx in range(len(v1_tables)):
        out_chunks.append(cand_parts[2 * idx])
        out_chunks.append(v1_tables[idx])
    out_chunks.append(cand_parts[2 * len(v1_tables)])
    spliced = "".join(out_chunks).strip()
    if extract_tables_verbatim(spliced) != extract_tables_verbatim(v1_md):
        return None, "table_lock_assert_fail"
    return spliced, "spliced_ok"


async def _gather_cancel_on_error(*coros: Any) -> list[Any]:
    """Run coroutines concurrently and cancel/drain siblings on first error before PIL cleanup."""
    tasks = [asyncio.create_task(c) for c in coros]
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def verify_q1_blurry_acceptance(
    v1_md: str,
    cand_md: str,
    *,
    finish_reason: str = "stop",
    second_view_md: str | None = None,
    allow_table_locked_splice: bool = False,
) -> tuple[bool, str, dict[str, float]]:
    """Verify Q1a/Q1b blurry-scan candidate with strict non-shrinking fidelity, ``1.25x`` block guard & locks."""
    fr = (finish_reason or "").strip().lower()
    if fr == "length":
        return False, "truncated_max_tokens", {}
    if fr == "loop_abort":
        return False, "truncated_loop_abort", {}
    if not (cand_md or "").strip() or cand_md == v1_md:
        return False, "empty_or_identical", {}
    if "<think>" in cand_md or "</think>" in cand_md:
        return False, "think_leak", {}
    if has_repetition_loop(cand_md):
        return False, "repetition_loop", {}
    if allow_table_locked_splice:
        if extract_tables_verbatim(cand_md) != extract_tables_verbatim(v1_md):
            return False, "table_lock_violation", {}
    elif extract_tables_verbatim(v1_md) or extract_tables_verbatim(cand_md):
        return False, "table_lock_violation", {}
    if len(BBOX_IMG_RE.findall(cand_md)) < len(BBOX_IMG_RE.findall(v1_md)):
        return False, "bbox_img_drop", {}

    if has_new_cjk_in_display_math(v1_md, cand_md):
        return False, "cjk_display_math_overwrap_veto", {}

    v1_fms = _extract_all_display_formula_spans(v1_md)
    cand_fms = _extract_all_display_formula_spans(cand_md)
    if v1_fms or cand_fms:
        return False, "display_formula_lock_violation", {}

    v1_prose = TABLE_RE.sub("\n\n", v1_md)
    cand_prose = TABLE_RE.sub("\n\n", cand_md)
    if cand_prose == v1_prose:
        return False, "empty_or_identical", {}

    orig_blocks = count_nonempty_markdown_blocks(v1_prose)
    cand_blocks = count_nonempty_markdown_blocks(cand_prose)
    max_allowed_blocks = max_allowed_block_count(orig_blocks, n_cols=1)

    v1_cc = _non_ws_char_counter(v1_prose)
    cand_cc = _non_ws_char_counter(cand_prose)
    v1_dc = _digit_counter(v1_prose)
    n_v1_digits = sum(v1_dc.values())
    c_pres = _multiset_preservation(v1_cc, cand_cc)
    d_pres = _multiset_preservation(v1_dc, _digit_counter(cand_prose))
    len_ratio = float(sum(cand_cc.values())) / float(max(1, sum(v1_cc.values())))
    metrics: dict[str, float] = {
        "char_pres": round(c_pres, 4),
        "digit_pres": round(d_pres, 4),
        "v1_digits": float(n_v1_digits),
        "len_ratio": round(len_ratio, 4),
        "orig_blocks": float(orig_blocks),
        "cand_blocks": float(cand_blocks),
        "max_allowed_blocks": float(max_allowed_blocks),
    }

    if orig_blocks > 0 and cand_blocks > max_allowed_blocks:
        return False, "block_fragmentation_veto", metrics

    if second_view_md is not None and second_view_md.strip():
        v_sim = difflib.SequenceMatcher(
            None, _WS_RE.sub("", cand_prose), _WS_RE.sub("", TABLE_RE.sub("\n\n", second_view_md))
        ).ratio()
        metrics["view_consensus"] = round(v_sim, 4)
        if v_sim < 0.94:
            return False, "two_view_disagreement", metrics

    if not (1.00 <= len_ratio <= 1.25):
        return False, "len_ratio_drift", metrics
    min_d_pres = 0.97 if n_v1_digits >= 20 else 0.85
    if c_pres < 0.96 or d_pres < min_d_pres:
        return False, "char_or_digit_drift", metrics
    return True, "accept_q1_non_shrinking", metrics


def verify_q2_multicol_acceptance(
    v1_md: str,
    cand_md: str,
    *,
    any_truncated: bool = False,
    is_collapse: bool = True,
    n_cols: int = 2,
) -> tuple[bool, str, dict[str, float]]:
    """Verify Q2 multi-column XY-Cut candidate with ``1.25 * n_cols`` block guard, CJK-in-``$$`` veto & locks."""
    if any_truncated:
        return False, "crop_truncated_max_tokens", {}
    if not (cand_md or "").strip() or cand_md == v1_md:
        return False, "empty_or_identical", {}
    if "<think>" in cand_md or "</think>" in cand_md:
        return False, "think_leak", {}
    if has_repetition_loop(cand_md):
        return False, "repetition_loop", {}
    if extract_tables_verbatim(v1_md) or extract_tables_verbatim(cand_md):
        return False, "table_lock_violation", {}

    eff_cols = max(2, int(n_cols))
    orig_blocks = count_nonempty_markdown_blocks(v1_md)
    cand_blocks = count_nonempty_markdown_blocks(cand_md)
    max_allowed_blocks = max_allowed_block_count(orig_blocks, n_cols=eff_cols)

    v1_cc = _non_ws_char_counter(v1_md)
    cand_cc = _non_ws_char_counter(cand_md)
    v1_dc = _digit_counter(v1_md)
    n_v1_digits = sum(v1_dc.values())
    c_pres = _multiset_preservation(v1_cc, cand_cc)
    d_pres = _multiset_preservation(v1_dc, _digit_counter(cand_md))
    len_ratio = float(sum(cand_cc.values())) / float(max(1, sum(v1_cc.values())))
    metrics: dict[str, float] = {
        "char_pres": round(c_pres, 4),
        "digit_pres": round(d_pres, 4),
        "v1_digits": float(n_v1_digits),
        "len_ratio": round(len_ratio, 4),
        "orig_blocks": float(orig_blocks),
        "cand_blocks": float(cand_blocks),
        "max_allowed_blocks": float(max_allowed_blocks),
        "n_cols": float(eff_cols),
    }

    # Guard 1: Column-aware anti-fragmentation veto (`<= 1.25 * n_cols`, min `orig_blocks + 6`)
    if orig_blocks > 0 and cand_blocks > max_allowed_blocks:
        return False, "block_fragmentation_veto", metrics

    # Guard 2: Zero CJK-inside-`$$` display-math overwrap veto
    if has_new_cjk_in_display_math(v1_md, cand_md):
        return False, "cjk_display_math_overwrap_veto", metrics

    # Guard 3: 100% byte-exact FormulaLock (every display formula preserved verbatim)
    v1_fms = _extract_all_display_formula_spans(v1_md)
    cand_fms = _extract_all_display_formula_spans(cand_md)
    if len(cand_fms) != len(v1_fms) or collections.Counter(cand_fms) != collections.Counter(v1_fms):
        return False, "formula_lock_violation", metrics
    if all(is_strictly_balanced_latex_pure(f[2:-2]) for f in v1_fms) and not all(
        is_strictly_balanced_latex_pure(f[2:-2]) for f in cand_fms
    ):
        return False, "display_formula_unbalanced", metrics

    digit_thresh_n = 20 if is_collapse else 10
    digit_ok_strict = (d_pres >= 0.985) if n_v1_digits >= digit_thresh_n else True
    digit_ok_recov = (d_pres >= 0.96) if n_v1_digits >= digit_thresh_n else True

    if c_pres >= 0.96 and digit_ok_strict and 0.95 <= len_ratio <= 1.25:
        return True, "accept_q2_pathA_strict_pres", metrics

    min_rat = 1.00 if is_collapse else 1.03
    max_rat = 3.20 if is_collapse else 2.20
    if min_rat <= len_ratio <= max_rat and c_pres >= 0.93 and digit_ok_recov:
        return True, "accept_q2_pathB_recovery", metrics

    return False, "pres_or_len_gate_reject", metrics


# ---------------------------------------------------------------------------
# Online Async Entrypoint for AdaptiveHybrid1p5Engine
# ---------------------------------------------------------------------------


async def run_text_precision_rescue(
    image: Image.Image,
    cur_md: str,
    layout: Any | None,
    vlm_fn: VlmCallFn,
    events: list[dict[str, Any]],
    *,
    default_prompt: str,
    max_tokens: int = 8192,
    crop_max_tokens: int = 6144,
    q1_two_view: bool = False,
    q2_tier: str = "core",
    enable_deterministic_deinterleave: bool = True,
) -> tuple[str, int]:
    """Run deterministic 2-col de-interleaving (0-VLM) + guarded Q2 (XY-Cut) & Q1a/Q1b (blurry-scan) rescue.

    Gracefully returns ``(cur_md, 0)`` with zero VLM calls if layout boxes are unavailable, and
    performs zero VLM calls when OpenCV/NumPy are unavailable.
    """
    if layout is None or not (cur_md or "").strip():
        return cur_md, 0

    w, h = image.size
    if w < 16 or h < 16:
        return cur_md, 0

    blocks = normalize_layout_blocks(layout, w, h)
    if not blocks:
        return cur_md, 0

    sig, cols = compute_layout_signals(cur_md, blocks, w, h)
    ro_already_fixed = False

    # Pure-CPU 0-VLM deterministic 2-column numbered/alphabetical de-interleaving & inline-dollar hygiene
    if enable_deterministic_deinterleave:
        det_md, det_info = run_deterministic_two_column_deinterleave(cur_md, n_cols=sig.n_cols)
        if det_info.get("changed"):
            cur_md = det_md
            ro_already_fixed = bool(det_info.get("ro_fixed"))
            events.append(
                {
                    "pillar": "text_precision_deterministic_deinterleave",
                    "accepted": True,
                    "ro_fixed": ro_already_fixed,
                    "ro_info": det_info.get("ro_info"),
                    "hygiene_rules": list(det_info.get("hygiene_rules") or ()),
                }
            )
            sig, cols = compute_layout_signals(cur_md, blocks, w, h)

    # VLM optical / XY-Cut rescue degrades cleanly to zero VLM calls if OpenCV or NumPy is absent
    if cv2 is None or np is None:
        return cur_md, 0

    strip_imgs = len(BBOX_IMG_RE.findall(cur_md)) == 0
    calls = 0

    # Queue Q2: Clean Non-Overlapping 2–3 Column / Localized 3-Col Band XY-Cut Rescue
    if (
        not ro_already_fixed
        and sig.n_pp_tables == 0
        and sig.n_v1_tables == 0
        and (sig.n_cols >= 2 or sig.sbs3_blocks >= 3)
    ):
        plan = build_xycut_crop_plan(blocks, cols, w, h)
        max_ov = max_crop_overlap_fraction(plan) if plan else 0.0
        q2_ok, q2_reason = classify_q2_multicol(sig, n_crops=len(plan), max_overlap=max_ov, tier=q2_tier)
        if q2_ok:
            rgb = image.convert("RGB") if image.mode != "RGB" else image
            owns_rgb = rgb is not image
            crop_texts: list[str] = []
            try:
                crop_ims = [render_region_crop(rgb, reg) for reg in plan]
                try:
                    crop_texts = list(
                        await _gather_cancel_on_error(
                            *(
                                _invoke_vlm(vlm_fn, cim, default_prompt, min(int(max_tokens), int(crop_max_tokens)))
                                for cim in crop_ims
                            )
                        )
                    )
                    calls += len(crop_ims)
                finally:
                    for cim in crop_ims:
                        cim.close()
            finally:
                if owns_rgb:
                    rgb.close()
            any_crop_truncated = any(
                str(getattr(raw, "finish_reason", "") or "").strip().lower() in TRUNCATED_FINISH_REASONS
                for raw in crop_texts
            )
            stitched = stitch_crop_outputs(crop_texts, strip_bbox_imgs=strip_imgs)
            is_col = q2_reason in ("cross_column_gutter_collapse", "localized_3col_band_collapse")
            eff_q2_cols = 3 if (q2_reason == "localized_3col_band_collapse" and sig.n_cols < 3) else max(2, sig.n_cols)
            ok, dec, metrics = verify_q2_multicol_acceptance(
                cur_md,
                stitched,
                any_truncated=any_crop_truncated,
                is_collapse=is_col,
                n_cols=eff_q2_cols,
            )
            events.append(
                {
                    "pillar": "text_precision_rescue_q2_multicol",
                    "trigger": q2_reason,
                    "n_crops": len(plan),
                    "accepted": ok,
                    "decision": dec,
                    "metrics": metrics,
                }
            )
            return (stitched if ok else cur_md), calls

    # Queue Q1a / Q1b: Single-Column, Formula-Free Blurry / Aged-Paper Scan Optical Rescue
    n_v1_fms = len(_extract_all_display_formula_spans(cur_md))
    if (
        sig.n_cols <= 1
        and n_v1_fms == 0
        and 620_000 <= sig.orig_px <= 6_000_000
        and sig.n_pp_text >= 1
        and ((sig.n_pp_tables == 0 and sig.n_v1_tables == 0) or sig.n_v1_tables >= 1)
    ):
        rgb = image.convert("RGB") if image.mode != "RGB" else image
        owns_rgb = rgb is not image
        try:
            rgb_arr = np.asarray(rgb, dtype=np.uint8)
            opt = await asyncio.to_thread(compute_optical_stats, rgb_arr, blocks)
            q1_ok, q1_reason = classify_q1_blurry_scan(
                opt,
                n_v1_tables=sig.n_v1_tables,
                n_cols=sig.n_cols,
                n_v1_formulas=n_v1_fms,
            )
            if not q1_ok:
                return cur_md, 0

            is_tbl_splice = q1_reason.startswith("q1b_")
            pillar = "text_precision_rescue_q1b_table_prose" if is_tbl_splice else "text_precision_rescue_q1a_blurry_scan"
            q1_max_tokens = min(int(max_tokens), 6144)
            need_clahe = (opt.roi_ctr < 155.0) or (opt.med_sat >= 15.0)
            cand_a_fr = "stop"
            if q1_two_view and not is_tbl_splice:
                img_a, img_b = await asyncio.gather(
                    asyncio.to_thread(restore_blurry_scan, rgb, apply_clahe=need_clahe, upscale=1.5),
                    asyncio.to_thread(restore_blurry_scan, rgb, apply_clahe=not need_clahe, upscale=1.5),
                )
                try:
                    raw_a, raw_b = await _gather_cancel_on_error(
                        _invoke_vlm(vlm_fn, img_a, default_prompt, q1_max_tokens),
                        _invoke_vlm(vlm_fn, img_b, default_prompt, q1_max_tokens),
                    )
                    calls += 2
                finally:
                    img_a.close()
                    img_b.close()
                cand_a_fr = str(getattr(raw_a, "finish_reason", "") or "stop").strip().lower()
                cand_a = _clean_output_markdown(raw_a, strip_bbox_imgs=strip_imgs)
                cand_b_fr = str(getattr(raw_b, "finish_reason", "") or "stop").strip().lower()
                cand_b: str | None = (
                    None
                    if cand_b_fr in TRUNCATED_FINISH_REASONS
                    else _clean_output_markdown(raw_b, strip_bbox_imgs=strip_imgs)
                )
            else:
                img_a = await asyncio.to_thread(restore_blurry_scan, rgb, apply_clahe=need_clahe, upscale=1.5)
                try:
                    raw_a = await _invoke_vlm(vlm_fn, img_a, default_prompt, q1_max_tokens)
                    calls += 1
                finally:
                    img_a.close()
                cand_a_fr = str(getattr(raw_a, "finish_reason", "") or "stop").strip().lower()
                cand_a = _clean_output_markdown(raw_a, strip_bbox_imgs=strip_imgs)

                if is_tbl_splice:
                    spliced_a, sp_reason = splice_prose_with_table_lock(cur_md, cand_a)
                    if spliced_a is None:
                        events.append(
                            {
                                "pillar": pillar,
                                "trigger": q1_reason,
                                "accepted": False,
                                "decision": sp_reason,
                                "metrics": {},
                            }
                        )
                        return cur_md, calls
                    cand_a = spliced_a

                cand_b = None
                if q1_two_view:
                    img_b = await asyncio.to_thread(restore_blurry_scan, rgb, apply_clahe=not need_clahe, upscale=1.5)
                    try:
                        raw_b = await _invoke_vlm(vlm_fn, img_b, default_prompt, q1_max_tokens)
                        calls += 1
                    finally:
                        img_b.close()
                    cand_b_fr = str(getattr(raw_b, "finish_reason", "") or "stop").strip().lower()
                    if cand_b_fr in TRUNCATED_FINISH_REASONS:
                        cand_b = None
                    else:
                        cand_b_clean = _clean_output_markdown(raw_b, strip_bbox_imgs=strip_imgs)
                        if is_tbl_splice:
                            cand_b, _ = splice_prose_with_table_lock(cur_md, cand_b_clean)
                        else:
                            cand_b = cand_b_clean
        finally:
            if owns_rgb:
                rgb.close()

        ok, dec, metrics = verify_q1_blurry_acceptance(
            cur_md,
            cand_a,
            finish_reason=cand_a_fr,
            second_view_md=cand_b,
            allow_table_locked_splice=is_tbl_splice,
        )
        if ok:
            lock_ok, lock_why = verify_v150_markdown_locks(
                cur_md, cand_a, lock_tables=True, lock_formulas=True, lock_prose=False
            )
            if not lock_ok:
                ok, dec = False, lock_why
        events.append(
            {
                "pillar": pillar,
                "trigger": q1_reason,
                "accepted": ok,
                "decision": dec,
                "metrics": metrics,
            }
        )
        return (cand_a if ok else cur_md), calls

    return cur_md, 0


__all__ = [
    "BODY_CONTENT_LABELS",
    "ColumnLane",
    "CropBox",
    "LayoutBox",
    "LayoutSignals",
    "OpticalStats",
    "TEXT_LAYOUT_LABELS",
    "apply_deterministic_prose_hygiene",
    "build_xycut_crop_plan",
    "classify_q1_blurry_scan",
    "classify_q2_multicol",
    "compute_layout_signals",
    "compute_optical_stats",
    "count_nonempty_markdown_blocks",
    "deinterleave_alpha_two_column_glossary",
    "deinterleave_inline_glued_alpha_glossary",
    "detect_vertical_columns",
    "has_new_cjk_in_display_math",
    "has_repetition_loop",
    "max_allowed_block_count",
    "max_crop_overlap_fraction",
    "normalize_layout_blocks",
    "render_region_crop",
    "reorder_stride_numbered_blocks",
    "restore_blurry_scan",
    "run_deterministic_two_column_deinterleave",
    "run_text_precision_rescue",
    "splice_prose_with_table_lock",
    "stitch_crop_outputs",
    "verify_deterministic_deinterleave_invariants",
    "verify_q1_blurry_acceptance",
    "verify_q2_multicol_acceptance",
]
