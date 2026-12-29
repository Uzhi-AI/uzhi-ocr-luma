"""General multi-table layout pairing, swap detection, leaked-caption stripping, and omitted-table recovery.

Pure-stdlib + layout-geometry helpers for Stage-4B table refinement. Strictly general and
document-agnostic: relies only on bbox overlap/size physics, token-F1 bipartite matching,
DOM health, and visual Render-Back + VisualTableTopology verification.
"""

from __future__ import annotations

import collections
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from uzhi_ocr_luma.prose_rejoin_v2 import extract_tables_verbatim
from uzhi_ocr_luma.zero_lora_v14plus_refiner import (
    TABLE_RE,
    analyze_table_html_dom,
    extract_locked_spans,
    has_table_repetition_loop_pure,
)

TABLE_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?|[\u4e00-\u9fff]", re.IGNORECASE)
_TOKEN_RE = TABLE_TOKEN_RE
_TR_BLOCK_RE = re.compile(r"<tr\b[^>]*>[\s\S]*?</tr>", re.IGNORECASE)
_CELL_OPEN_RE = re.compile(r"<t[dh]\b[^>]*>", re.IGNORECASE)
_CELL_FULL_RE = re.compile(r"<(t[dh])\b([^>]*)>([\s\S]*?)</\1>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9:-]*(?:\s+[^<>]*)?/?>|<!--[\s\S]*?-->")


@dataclass(frozen=True)
class BipartiteTableMatch:
    """Result of 1-to-1 content-verified matching between layout table boxes and Stage-1 table spans."""

    span_to_box: dict[int, int]
    box_to_span: dict[int, int]
    unmatched_box_idxs: list[int]
    unmatched_span_idxs: list[int]
    pair_f1s: dict[int, float]
    swap_count: int


def extract_table_tokens(text: str) -> collections.Counter[str]:
    """Extract normalized alphanumeric/decimal/CJK tokens from HTML table or Markdown text."""
    clean = " ".join(_HTML_TAG_RE.sub(" ", text or "").split()).lower()
    return collections.Counter(TABLE_TOKEN_RE.findall(clean))


_extract_tokens = extract_table_tokens


def _is_distinctive_token(tok: str) -> bool:
    """Return True for content-bearing tokens (3+ ASCII chars/numbers OR any CJK ideograph)."""
    return len(tok) >= 3 or (len(tok) == 1 and "\u4e00" <= tok <= "\u9fff")


def _token_f1_counters(c1: collections.Counter[str], c2: collections.Counter[str]) -> float:
    n1 = sum(c1.values())
    n2 = sum(c2.values())
    if n1 == 0 or n2 == 0:
        return 0.0
    return (2.0 * sum((c1 & c2).values())) / float(n1 + n2)


def _token_recall_counters(src: collections.Counter[str], ref: collections.Counter[str]) -> float:
    n_src = sum(src.values())
    if n_src == 0:
        return 0.0
    return float(sum((src & ref).values())) / float(n_src)


def block_aabb_and_conf(blk: Any, img_w: int, img_h: int) -> tuple[tuple[int, int, int, int], float]:
    """Return ``((x1, y1, x2, y2), confidence)`` for a layout block or dict."""
    raw_bb = blk.aabb(img_w, img_h) if hasattr(blk, "aabb") else tuple(int(round(x)) for x in blk["bbox"])
    bb: tuple[int, int, int, int] = (int(raw_bb[0]), int(raw_bb[1]), int(raw_bb[2]), int(raw_bb[3]))
    if isinstance(blk, dict):
        raw_conf = blk.get("confidence", blk.get("score", 1.0))
        conf = float(1.0 if raw_conf is None else raw_conf)
    else:
        raw_conf = getattr(blk, "confidence", getattr(blk, "score", 1.0))
        conf = float(1.0 if raw_conf is None else raw_conf)
    return bb, conf


def box_overlap_metrics(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
) -> tuple[float, float, float, float]:
    """Return ``(iou, inter/area_a, inter/area_b, inter/min_area)``."""
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    if inter <= 0 or area_a <= 0 or area_b <= 0:
        return 0.0, 0.0, 0.0, 0.0
    union = area_a + area_b - inter
    iou = float(inter) / float(union) if union > 0 else 0.0
    ioa_a = float(inter) / float(area_a)
    ioa_b = float(inter) / float(area_b)
    return iou, ioa_a, ioa_b, max(ioa_a, ioa_b)


def sorted_layout_table_blocks(
    blocks: Sequence[Any],
    *,
    img_w: int,
    img_h: int,
) -> list[tuple[Any, tuple[int, int, int, int]]]:
    """Sort layout blocks by ``(reading_order_rank, y1, x1)`` returning ``[(blk, bb), ...]``."""
    items: list[tuple[int, int, int, Any, tuple[int, int, int, int]]] = []
    for blk in blocks:
        bb, _ = block_aabb_and_conf(blk, img_w, img_h)
        rank = int(blk.get("reading_order_rank", 9999)) if isinstance(blk, dict) else int(getattr(blk, "reading_order_rank", 9999))
        items.append((rank, bb[1], bb[0], blk, bb))
    items.sort(key=lambda x: (x[0], x[1], x[2]))
    return [(it[3], it[4]) for it in items]


def dedup_overlapping_table_blocks(
    blocks: Sequence[Any],
    *,
    img_w: int,
    img_h: int,
    iou_thresh: float = 0.45,
    contain_thresh: float = 0.75,
) -> list[Any]:
    """Conservatively suppress overlapping/nested duplicate layout table detections."""
    if len(blocks) <= 1:
        return list(blocks)
    entries: list[tuple[int, Any, tuple[int, int, int, int], float, int]] = []
    for idx, blk in enumerate(blocks):
        bb, conf = block_aabb_and_conf(blk, img_w, img_h)
        area = max(0, bb[2] - bb[0]) * max(0, bb[3] - bb[1])
        entries.append((idx, blk, bb, conf, area))

    suppressed: set[int] = set()
    for i, (_i_orig, _ib, bb_i, conf_i, area_i) in enumerate(entries):
        if area_i <= 0:
            suppressed.add(i)
            continue
        for j, (_j_orig, _jb, bb_j, conf_j, area_j) in enumerate(entries):
            if i == j or area_j <= area_i * 1.15:
                continue
            _iou, ioa_i, _ioa_j, _ioa_min = box_overlap_metrics(bb_i, bb_j)
            if ioa_i >= contain_thresh and conf_j >= (conf_i - 0.12):
                suppressed.add(i)
                break

    survivors = [e for k, e in enumerate(entries) if k not in suppressed]
    survivors.sort(key=lambda e: (-e[3], -e[4], e[0]))
    kept: list[tuple[int, Any, tuple[int, int, int, int], float, int]] = []
    for cand in survivors:
        if any(
            (ov[0] >= iou_thresh or ov[3] >= contain_thresh)
            for ov in (box_overlap_metrics(cand[2], prev[2]) for prev in kept)
        ):
            continue
        kept.append(cand)
    kept.sort(key=lambda e: e[0])
    return [e[1] for e in kept]


def drop_tiny_degenerate_table_blocks(
    blocks: Sequence[Any],
    *,
    img_w: int,
    img_h: int,
    min_w_px: int = 32,
    min_h_px: int = 24,
    min_area_px: int = 2000,
    min_area_frac: float = 0.001,
    max_aspect: float = 35.0,
) -> list[Any]:
    """Drop physically degenerate or sliver layout table boxes."""
    if not blocks:
        return []
    img_area = max(1, int(img_w) * int(img_h))
    parsed = [(blk, block_aabb_and_conf(blk, img_w, img_h)[0]) for blk in blocks]
    areas = [max(0, bb[2] - bb[0]) * max(0, bb[3] - bb[1]) for _, bb in parsed]
    max_area = max(areas) if areas else 0
    out: list[Any] = []
    for (blk, bb), area in zip(parsed, areas, strict=True):
        w = max(0, bb[2] - bb[0])
        h = max(0, bb[3] - bb[1])
        if w < min_w_px or h < min_h_px or area < min_area_px:
            continue
        aspect = max(float(w) / float(max(1, h)), float(h) / float(max(1, w)))
        if aspect > max_aspect:
            continue
        if area < int(min_area_frac * img_area) and max_area > 0 and area < int(0.15 * max_area):
            continue
        out.append(blk)
    return out


def resolve_table_layout_pairs(
    tbl_spans: Sequence[Any],
    layout: Any,
    *,
    img_w: int,
    img_h: int,
    base_min_conf: float = 0.45,
    compact_grid_min_conf: float = 0.60,
    extra_conf_thresholds: Sequence[float] = (0.55, 0.65, 0.72, 0.80),
) -> tuple[list[tuple[Any, tuple[int, int, int, int]]], str]:
    """Conservative, general, order-preserving 1-to-1 pairing between Stage-1 tables and layout boxes.

    Never guesses partial subsets when counts remain genuinely ambiguous (callers may then invoke
    content-verified bipartite pairing).
    """
    n_spans = len(tbl_spans)
    if n_spans == 0 or layout is None:
        return [], "no_spans"

    pp_base = list(layout.blocks_by_category("table", min_conf=base_min_conf))
    if len(pp_base) == n_spans:
        return sorted_layout_table_blocks(pp_base, img_w=img_w, img_h=img_h), "exact_base"

    if len(pp_base) > n_spans:
        pp_dedup = dedup_overlapping_table_blocks(pp_base, img_w=img_w, img_h=img_h)
        if len(pp_dedup) == n_spans:
            return sorted_layout_table_blocks(pp_dedup, img_w=img_w, img_h=img_h), "dedup_overlap"

        pp_clean = drop_tiny_degenerate_table_blocks(pp_dedup, img_w=img_w, img_h=img_h)
        if len(pp_clean) == n_spans:
            return sorted_layout_table_blocks(pp_clean, img_w=img_w, img_h=img_h), "prune_tiny_degenerate"

        thresholds = sorted(
            {float(t) for t in (compact_grid_min_conf, *extra_conf_thresholds) if float(t) > float(base_min_conf)}
        )
        for thr in thresholds:
            pp_t = list(layout.blocks_by_category("table", min_conf=thr))
            pp_t_dedup = dedup_overlapping_table_blocks(pp_t, img_w=img_w, img_h=img_h)
            if len(pp_t_dedup) == n_spans:
                return sorted_layout_table_blocks(pp_t_dedup, img_w=img_w, img_h=img_h), f"conf_thresh_{thr:.2f}"
            pp_t_clean = drop_tiny_degenerate_table_blocks(pp_t_dedup, img_w=img_w, img_h=img_h)
            if len(pp_t_clean) == n_spans:
                return (
                    sorted_layout_table_blocks(pp_t_clean, img_w=img_w, img_h=img_h),
                    f"conf_thresh_{thr:.2f}_prune_tiny",
                )
            if len(pp_t_dedup) < n_spans:
                break
        return [], "count_mismatch_skip"

    pp_lo = list(layout.blocks_by_category("table", min_conf=min(0.35, float(base_min_conf))))
    if len(pp_lo) >= n_spans:
        pp_lo_dedup = dedup_overlapping_table_blocks(pp_lo, img_w=img_w, img_h=img_h)
        if len(pp_lo_dedup) == n_spans:
            return sorted_layout_table_blocks(pp_lo_dedup, img_w=img_w, img_h=img_h), "relaxed_conf_0.35"
        pp_lo_clean = drop_tiny_degenerate_table_blocks(pp_lo_dedup, img_w=img_w, img_h=img_h)
        if len(pp_lo_clean) == n_spans:
            return sorted_layout_table_blocks(pp_lo_clean, img_w=img_w, img_h=img_h), "relaxed_conf_0.35_prune_tiny"
    return [], "count_mismatch_skip"


def collect_bipartite_candidate_table_blocks(
    layout: Any,
    *,
    img_w: int,
    img_h: int,
    min_conf: float = 0.60,
    fallback_min_conf: float = 0.45,
    max_boxes: int = 24,
) -> list[tuple[Any, tuple[int, int, int, int]]]:
    """Return deduplicated, non-degenerate layout table boxes bounded by ``max_boxes``.

    Starts from ``fallback_min_conf`` (default ``0.45``) so mixed-confidence pages retain valid
    mid-confidence table detections; falls back to stricter ``min_conf`` (``0.60``) only if the
    broader set exceeds ``max_boxes``. Returns empty if still severely fragmented (``> max_boxes``).
    """
    if layout is None:
        return []
    for thr in (min(float(fallback_min_conf), float(min_conf)), float(min_conf)):
        raw = list(layout.blocks_by_category("table", min_conf=thr))
        if not raw:
            continue
        cleaned = drop_tiny_degenerate_table_blocks(
            dedup_overlapping_table_blocks(raw, img_w=img_w, img_h=img_h),
            img_w=img_w,
            img_h=img_h,
        )
        if cleaned and len(cleaned) <= int(max_boxes):
            return sorted_layout_table_blocks(cleaned, img_w=img_w, img_h=img_h)
    return []


def strip_leaked_caption_row0(v1_p9c: str, cand_html: str, ctx_before: str) -> str:
    """Strip an accidentally pulled single-cell caption row 0 when it already lives in ``ctx_before``."""
    if not cand_html or not (ctx_before or "").strip():
        return cand_html
    v1_trs = _TR_BLOCK_RE.findall(v1_p9c or "")
    if not v1_trs:
        return cand_html
    v1_r0_cells = _CELL_OPEN_RE.findall(v1_trs[0])
    if len(v1_r0_cells) < 2:
        return cand_html
    c_trs = _TR_BLOCK_RE.findall(cand_html)
    if len(c_trs) < len(v1_trs) + 1:
        return cand_html
    c0_cs = _CELL_FULL_RE.findall(c_trs[0])
    if len(c0_cs) != 1:
        return cand_html
    has_colspan = "colspan" in c0_cs[0][1].lower()
    norm_ctx = re.sub(r"[\s*_`#]+", "", ctx_before).lower()
    ban_txt = re.sub(r"[\s*_`#]+", "", _HTML_TAG_RE.sub("", c0_cs[0][2])).lower()
    v1_r0_txt = re.sub(r"[\s*_`#]+", "", _HTML_TAG_RE.sub("", v1_trs[0])).lower()
    min_len = 4 if has_colspan else 8
    if len(ban_txt) >= min_len and ban_txt in norm_ctx and ban_txt != v1_r0_txt:
        return cand_html.replace(c_trs[0], "", 1)
    return cand_html


def solve_bipartite_table_matching(
    box_htmls: Sequence[str],
    span_htmls: Sequence[str],
    *,
    min_f1: float = 0.40,
) -> BipartiteTableMatch:
    """Deterministic greedy max-weight 1-to-1 content matching between layout boxes and Stage-1 spans."""
    box_toks = [_extract_tokens(h) for h in box_htmls]
    span_toks = [_extract_tokens(h) for h in span_htmls]
    edges: list[tuple[float, int, int]] = []
    for bi, bt in enumerate(box_toks):
        if not bt:
            continue
        for si, st in enumerate(span_toks):
            if not st:
                continue
            f1 = _token_f1_counters(bt, st)
            if f1 >= float(min_f1):
                edges.append((f1, bi, si))
    edges.sort(key=lambda e: (-e[0], e[1], e[2]))

    span_to_box: dict[int, int] = {}
    box_to_span: dict[int, int] = {}
    pair_f1s: dict[int, float] = {}
    for f1, bi, si in edges:
        if bi in box_to_span or si in span_to_box:
            continue
        box_to_span[bi] = si
        span_to_box[si] = bi
        pair_f1s[si] = round(float(f1), 5)

    unmatched_boxes = [bi for bi in range(len(box_htmls)) if bi not in box_to_span]
    unmatched_spans = [si for si in range(len(span_htmls)) if si not in span_to_box]
    swap_count = sum(1 for si, bi in span_to_box.items() if si != bi)
    return BipartiteTableMatch(
        span_to_box=span_to_box,
        box_to_span=box_to_span,
        unmatched_box_idxs=unmatched_boxes,
        unmatched_span_idxs=unmatched_spans,
        pair_f1s=pair_f1s,
        swap_count=swap_count,
    )


def pair_residual_truncated_spans(
    match: BipartiteTableMatch,
    box_htmls: Sequence[str],
    span_htmls: Sequence[str],
    *,
    min_span_subset_recall: float = 0.65,
) -> BipartiteTableMatch:
    """Pair remaining unmatched (truncated/corrupted) Stage-1 spans to their residual layout boxes.

    Runs after primary token-F1 bipartite matching to ensure severely truncated Stage-1 tables
    (whose F1 vs. the full box falls below ``min_f1``) are rescued in-place rather than skipped
    and risking duplicate omitted-table emission:
      1. Greedily pairs any ``(unmatched_span, unmatched_box)`` where ``>= min_span_subset_recall``
         of the span's tokens already appear inside the box (handles both equal-count partial swaps
         and ``len(boxes) > len(spans)`` pages).
      2. On equal-count pages (``len(box_htmls) == len(span_htmls)``), pairs any remaining
         unmatched span ``si`` with the exact same positional slot ``bi == si`` if still unmatched.
    """
    if not match.unmatched_span_idxs or not match.unmatched_box_idxs:
        return match

    span_to_box = dict(match.span_to_box)
    box_to_span = dict(match.box_to_span)
    pair_f1s = dict(match.pair_f1s)

    box_toks = {bi: extract_table_tokens(box_htmls[bi]) for bi in match.unmatched_box_idxs}
    span_toks = {si: extract_table_tokens(span_htmls[si]) for si in match.unmatched_span_idxs}

    sub_edges: list[tuple[float, float, int, int, int]] = []
    for si in match.unmatched_span_idxs:
        st = span_toks[si]
        if sum(st.values()) < 2:
            continue
        for bi in match.unmatched_box_idxs:
            bt = box_toks[bi]
            if not bt:
                continue
            rec = _token_recall_counters(st, bt)
            if rec >= float(min_span_subset_recall):
                f1 = _token_f1_counters(bt, st)
                sub_edges.append((rec, f1, -abs(si - bi), bi, si))
    sub_edges.sort(key=lambda e: (-e[0], -e[1], -e[2], e[3], e[4]))
    for _rec, f1, _neg_dist, bi, si in sub_edges:
        if bi in box_to_span or si in span_to_box:
            continue
        box_to_span[bi] = si
        span_to_box[si] = bi
        pair_f1s[si] = round(float(f1), 5)

    if len(box_htmls) == len(span_htmls):
        matched_span_toks = [extract_table_tokens(span_htmls[ms]) for ms in span_to_box]
        for si in match.unmatched_span_idxs:
            if si not in span_to_box and si not in box_to_span and si < len(box_htmls):
                f1_slot = _token_f1_counters(box_toks[si], span_toks[si])
                is_dup_of_matched = bool(span_toks[si]) and any(
                    _token_f1_counters(span_toks[si], mt) >= 0.75 for mt in matched_span_toks
                )
                # Guard: on shifted multi-table pages (swap_count > 0) or when the unmatched span
                # is already a near-duplicate of a matched span, do NOT blindly pair unrelated
                # zero-overlap (box[si], span[si]) and suppress omitted-table recovery for box[si].
                if is_dup_of_matched or (match.swap_count > 0 and f1_slot < 0.10):
                    continue
                box_to_span[si] = si
                span_to_box[si] = si
                pair_f1s[si] = round(float(f1_slot), 5)

    unmatched_boxes = [bi for bi in range(len(box_htmls)) if bi not in box_to_span]
    unmatched_spans = [si for si in range(len(span_htmls)) if si not in span_to_box]
    swap_count = sum(1 for si, bi in span_to_box.items() if si != bi)
    return BipartiteTableMatch(
        span_to_box=span_to_box,
        box_to_span=box_to_span,
        unmatched_box_idxs=unmatched_boxes,
        unmatched_span_idxs=unmatched_spans,
        pair_f1s=pair_f1s,
        swap_count=swap_count,
    )


def should_accept_omitted_layout_table(
    cand_p9c: str,
    cur_md: str,
    existing_tables: Sequence[str],
    *,
    box_conf: float,
    box_area: int,
    vis_metrics: dict[str, Any] | None,
    min_conf: float = 0.85,
    min_area: int = 25_000,
    min_rows: int = 3,
    min_cols: int = 2,
    min_nonempty_cells: int = 10,
    max_tbl_f1: float = 0.25,
    max_tbl_recall: float = 0.40,
    max_distinctive_md_recall: float = 0.45,
    min_rb: float = 0.56,
    min_topo: float = 0.50,
) -> tuple[bool, str, dict[str, Any]]:
    """Zero-false-positive gate for recovering a high-confidence layout table omitted by Stage-1."""
    vm = vis_metrics or {}
    audit: dict[str, Any] = {
        "box_conf": round(float(box_conf), 4),
        "box_area": int(box_area),
    }
    if float(box_conf) < float(min_conf):
        return False, "reject_omitted_low_conf", audit
    if int(box_area) < int(min_area):
        return False, "reject_omitted_small_area", audit
    if not (cand_p9c or "").strip() or "<table" not in cand_p9c.lower():
        return False, "reject_omitted_empty", audit

    dom = analyze_table_html_dom(cand_p9c)
    audit["num_rows"] = dom.num_rows
    audit["mode_cols"] = dom.mode_cols
    audit["nonempty_cells"] = dom.nonempty_cells
    if (
        (not dom.parseable)
        or dom.has_unclosed_tags
        or dom.is_ragged
        or dom.has_empty_tr
        or dom.col_collapsed
        or dom.has_rowspan_overflow
        or dom.num_rows < int(min_rows)
        or dom.mode_cols < int(min_cols)
        or dom.nonempty_cells < int(min_nonempty_cells)
        or has_table_repetition_loop_pure(cand_p9c)
    ):
        return False, "reject_omitted_dom_unhealthy_or_small", audit

    cand_toks = _extract_tokens(cand_p9c)
    if sum(cand_toks.values()) < 8:
        return False, "reject_omitted_too_few_tokens", audit

    # Compute distinctive content tokens (len >= 3 or CJK ideographs, excluding ubiquitous header
    # tokens repeating across >=2 other tables on the same multi-table page).
    tbl_tok_counters = [_extract_tokens(t) for t in existing_tables]
    tok_doc_freq: collections.Counter[str] = collections.Counter()
    for tc in tbl_tok_counters:
        for tok in tc:
            tok_doc_freq[tok] += 1
    distinctive = collections.Counter(
        {t: c for t, c in cand_toks.items() if _is_distinctive_token(t) and tok_doc_freq[t] < 2}
    )
    eval_toks = distinctive if sum(distinctive.values()) >= 4 else cand_toks

    # Ensure the table does not duplicate, substantially overlap, or form a superset of any existing Stage-1 table.
    max_raw_f1 = max((_token_f1_counters(cand_toks, tc) for tc in tbl_tok_counters), default=0.0)
    max_dist_f1 = max((_token_f1_counters(eval_toks, tc) for tc in tbl_tok_counters), default=0.0)
    max_dist_rec = max((_token_recall_counters(eval_toks, tc) for tc in tbl_tok_counters), default=0.0)
    max_existing_sub_rec = 0.0
    for tc in tbl_tok_counters:
        if sum(tc.values()) < 2:
            continue
        tc_dist = collections.Counter(
            {t: c for t, c in tc.items() if _is_distinctive_token(t) and tok_doc_freq[t] < 2}
        )
        tc_eval = tc_dist if sum(tc_dist.values()) >= 2 else tc
        max_existing_sub_rec = max(max_existing_sub_rec, _token_recall_counters(tc_eval, cand_toks))
    audit["max_raw_tbl_f1"] = round(max_raw_f1, 4)
    audit["max_tbl_f1"] = round(max_dist_f1, 4)
    audit["max_tbl_recall"] = round(max_dist_rec, 4)
    audit["max_existing_sub_recall"] = round(max_existing_sub_rec, 4)
    if (
        max_raw_f1 >= 0.55
        or max_dist_f1 >= float(max_tbl_f1)
        or max_dist_rec >= float(max_tbl_recall)
        or max_existing_sub_rec >= 0.70
    ):
        return False, "reject_omitted_duplicates_existing_table", audit

    md_toks = _extract_tokens(cur_md)
    dist_md_recall = _token_recall_counters(eval_toks, md_toks)
    raw_md_recall = _token_recall_counters(cand_toks, md_toks)
    audit["distinctive_md_recall"] = round(dist_md_recall, 4)
    audit["raw_md_recall"] = round(raw_md_recall, 4)
    if dist_md_recall >= float(max_distinctive_md_recall) or raw_md_recall >= 0.70:
        return False, "reject_omitted_already_in_markdown", audit

    # Independent visual self-verification against the cropped layout box.
    if not vm.get("rb_available") or not vm.get("topo_available"):
        return False, "reject_omitted_vis_unavailable", audit
    cand_rb = float(vm.get("cand_rb", vm.get("v1_rb", 0.0)))
    cand_topo = float(vm.get("cand_topo", vm.get("v1_topo", 0.0)))
    cand_sf = float(vm.get("cand_struct_factor", vm.get("v1_struct_factor", 1.0)))
    span_ok = bool(vm.get("cand_span_balance_ok", True))
    col_collapse = bool(vm.get("cand_col_collapse", vm.get("v1_col_collapse", False)))
    audit["cand_rb"] = round(cand_rb, 4)
    audit["cand_topo"] = round(cand_topo, 4)
    audit["cand_struct_factor"] = round(cand_sf, 4)
    if (not span_ok) or col_collapse or cand_sf < 0.95:
        return False, "reject_omitted_visual_structure_fail", audit
    if cand_rb < float(min_rb) or cand_topo < float(min_topo):
        return False, "reject_omitted_low_visual_score", audit

    return True, "ACCEPT_V150_OMITTED_LAYOUT_TABLE_RECOVERY", audit


def _prose_and_formula_skeleton(md_text: str) -> str:
    """Return prose + outside-table display-formula skeleton with ``<table>`` spans collapsed to ``\\n``."""
    _, _, all_spans = extract_locked_spans(md_text)
    out: list[str] = []
    cur = 0
    for sp in all_spans:
        out.append(md_text[cur : sp.start])
        out.append("\n" if sp.kind == "table" else sp.text)
        cur = sp.end
    out.append(md_text[cur:])
    return re.sub(r"\n+", "\n", "".join(out)).strip()


def insert_omitted_tables_preserving_locks(
    cur_md: str,
    *,
    insertions: Sequence[tuple[int | None, str]],
) -> tuple[str, int]:
    """Insert recovered omitted ``<table>`` blocks at anchor span slots while verifying strict locks.

    Each item in ``insertions`` is ``(anchor_span_idx, table_html)``:
      - ``anchor_span_idx >= 0``: insert immediately after that existing ``<table>`` span.
      - ``anchor_span_idx == -1``: insert immediately before the first existing ``<table>`` span.
      - ``anchor_span_idx is None``: append cleanly at the end of ``cur_md``.

    Guarantees 100% byte-exact preservation of all outside-table display formulas, prose, and existing
    ``<table>`` blocks (tables containing inline/display ``$$...$$`` inside ``<td>`` cells are allowed).
    """
    if not insertions:
        return cur_md, 0
    orig_formulas = [sp.text for sp in extract_locked_spans(cur_md)[1]]
    orig_tables = extract_tables_verbatim(cur_md)
    orig_skeleton = _prose_and_formula_skeleton(cur_md)
    matches = list(TABLE_RE.finditer(cur_md))

    # Map each insertion to a safe character offset in cur_md.
    by_offset: dict[int, list[str]] = collections.defaultdict(list)
    for anchor_idx, tbl_html in insertions:
        clean_html = (tbl_html or "").strip()
        if (
            not clean_html
            or TABLE_RE.fullmatch(clean_html) is None
            or len(TABLE_RE.findall(clean_html)) != 1
        ):
            continue
        if anchor_idx is not None and anchor_idx >= 0 and anchor_idx < len(matches):
            off = matches[anchor_idx].end()
        elif anchor_idx == -1 and matches:
            off = matches[0].start()
        else:
            off = len(cur_md)
        by_offset[off].append(clean_html)

    if not by_offset:
        return cur_md, 0

    parts: list[str] = []
    cursor = 0
    inserted_count = 0
    for off in sorted(by_offset):
        seg = cur_md[cursor:off]
        parts.append(seg)
        block = "\n\n".join(by_offset[off])
        if off == 0:
            prefix = ""
        else:
            prev_tail = "".join(parts)
            prefix = "" if prev_tail.endswith("\n\n") else ("\n" if prev_tail.endswith("\n") else "\n\n")
        suffix = "\n\n" if off < len(cur_md) and not cur_md[off:].startswith("\n\n") else ""
        parts.append(prefix + block + suffix)
        inserted_count += len(by_offset[off])
        cursor = off
    parts.append(cur_md[cursor:])
    cand_md = "".join(parts)

    # Strict lock verification: outside-table formulas, prose, and all original tables preserved verbatim.
    if [sp.text for sp in extract_locked_spans(cand_md)[1]] != orig_formulas:
        return cur_md, 0
    if _prose_and_formula_skeleton(cand_md) != orig_skeleton:
        return cur_md, 0
    new_tables = extract_tables_verbatim(cand_md)
    if len(new_tables) != len(orig_tables) + inserted_count:
        return cur_md, 0
    it = iter(new_tables)
    for ot in orig_tables:
        if not any(nt == ot for nt in it):
            return cur_md, 0
    return cand_md, inserted_count


__all__ = [
    "BipartiteTableMatch",
    "TABLE_TOKEN_RE",
    "block_aabb_and_conf",
    "box_overlap_metrics",
    "collect_bipartite_candidate_table_blocks",
    "dedup_overlapping_table_blocks",
    "drop_tiny_degenerate_table_blocks",
    "extract_table_tokens",
    "insert_omitted_tables_preserving_locks",
    "pair_residual_truncated_spans",
    "resolve_table_layout_pairs",
    "should_accept_omitted_layout_table",
    "solve_bipartite_table_matching",
    "sorted_layout_table_blocks",
    "strip_leaked_caption_row0",
]
