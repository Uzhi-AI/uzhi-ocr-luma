# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KingdomAI / 优智科技
"""Prism v5.12 W5_Prism Hybrid Adaptive Tile Fusion (100% Apache-2.0, zero-leakage).

Self-contained Luma port (v3.1.16) of the idp-model Prism v5.12 adaptive tiling module
(``benchmarks/uzhi_layout_v20/scripts/adaptive_tile_v512.py``). No runtime import from
idp-model. Luma-specific deltas vs. the reference:
  * ``_CANON7_MAP`` additionally maps the Uzhi-native ``equation_block`` label to ``equation``
    (the reference silently bucketed it as ``text``).
  * Unconfirmed full-page blocks (no matching tile box, ``unconf_decay == 1.0``) are passed
    through unchanged so their native 4-corner polygon is preserved.
  * ``rerank_fused_blocks_v512`` (new) converts the fused result into a contiguous
    ``reading_order_rank`` sequence: full-page blocks keep their original D2RO order and
    net-new tile-only blocks are spliced in with ``insert_unindexed_blocks_into_order_v512``.

Replaces legacy v5.9/v5.10 table-only L1 tiling with a clean, self-contained, 3-Tier
unsupervised adaptive tiling + Weighted Box Fusion (WBF) module operating directly on
``LayoutPageResult`` objects while preserving exact full-page ``block_q_indices`` for
``d2ro_v3_plus`` reading order.

Key design invariants (unsupervised 3-tier adaptive tiling + WBF fusion):
  1. 3-Tier Unsupervised Trigger (zero GT leakage, ~7% Cleanroom trigger, 0/420 Tier-3):
     - Tier 3 (``tier3_3x3``): extreme multi-table broadsheets (``n_b30 >= 80 and n_t30 >= 6``)
       -> 3x3 overlapping tiles (40%x40%, 2.5x zoom) + optional 2x1 strips when tall & warped.
     - Tier 2 (``tier2_2x2_2x1``): warped/curved tall multi-table pages
       (``(dewarped or curve_amp >= 0.04) and h/w >= 1.50 and n_t30 >= 3``)
       -> 2x2 quadrants + 2x1 seam-free horizontal strips (never slices warped wide tables!).
     - Tier 1 (``tier1_2x2``): dense/tall pages
       (``n_b30 >= 35 or (n_b30 >= 28 and n_t30 >= 2) or (h/w >= 1.85 and n_b30 >= 20)``)
       -> 2x2 overlapping quadrants (58%x58%, 1.72x zoom).
  2. Prism-Safe WBF Fusion:
     - ``unconf_decay = 1.0``: NEVER decays or drops full-page detections crossing tile seams.
     - ``tile_only_max_area = 0.16`` for ``table``, ``0.06`` for non-table classes.
     - Class-specific ``tile_only_min_conf``: ``table=0.52`` (``0.42`` when ``n_t30 >= 4``),
       ``text/title=0.45``, ``equation=0.55``.
     - WBF box sharpening (``w_full=1.0, w_tile=1.20, w_tile_small=1.50`` for ``area < 0.02``)
       + confirmation boost (``confirm_boost=0.20``) + ``allow_finer_cross_cls=True``.
     - Preserves original ``block_q_indices`` on every WBF-sharpened full-page cluster and
       assigns ``-1`` to net-new tile-only detections so ``d2ro_v3_plus`` receives exact
       full-page ``(d2ro_g, d2ro_s)`` submatrices.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Sequence

import numpy as np

BoxNorm = tuple[float, float, float, float]
TileSpec = tuple[float, float, float, float, tuple[str, ...]]

# 2x2 overlapping quadrants (58% x 58%, 16% overlap -> 1.72x linear zoom)
TILES_2X2_V512: tuple[TileSpec, ...] = (
    (0.00, 0.00, 0.58, 0.58, ("right", "bottom")),
    (0.42, 0.00, 1.00, 0.58, ("left", "bottom")),
    (0.00, 0.42, 0.58, 1.00, ("right", "top")),
    (0.42, 0.42, 1.00, 1.00, ("left", "top")),
)

# 2x1 seam-free horizontal strips (full width x 56% height -> zero vertical center cut!)
TILES_2X1_V512: tuple[TileSpec, ...] = (
    (0.00, 0.00, 1.00, 0.56, ("bottom",)),
    (0.00, 0.44, 1.00, 1.00, ("top",)),
)

# 3x3 overlapping tiles (40% x 40%, 10% overlap -> 2.50x linear zoom for extreme broadsheets)
TILES_3X3_V512: tuple[TileSpec, ...] = (
    (0.00, 0.00, 0.40, 0.40, ("right", "bottom")),
    (0.30, 0.00, 0.70, 0.40, ("left", "right", "bottom")),
    (0.60, 0.00, 1.00, 0.40, ("left", "bottom")),
    (0.00, 0.30, 0.40, 0.70, ("top", "right", "bottom")),
    (0.30, 0.30, 0.70, 0.70, ("left", "top", "right", "bottom")),
    (0.60, 0.30, 1.00, 0.70, ("left", "top", "bottom")),
    (0.00, 0.60, 0.40, 1.00, ("top", "right")),
    (0.30, 0.60, 0.70, 1.00, ("left", "top", "right")),
    (0.60, 0.60, 1.00, 1.00, ("left", "top")),
)

_CANON7_MAP: dict[str, str] = {
    "text": "text",
    "paragraph": "text",
    "list": "text",
    "ref_text": "text",
    "reference": "text",
    "abstract": "text",
    "aside_text": "text",
    "title": "title",
    "doc_title": "title",
    "paragraph_title": "title",
    "section_title": "title",
    "table": "table",
    "equation": "equation",
    "formula": "equation",
    "display_formula": "equation",
    "equation_isolated": "equation",
    "equation_block": "equation",
    "image": "figure",
    "figure": "figure",
    "chart": "figure",
    "seal": "figure",
    "table_caption": "caption",
    "image_caption": "caption",
    "figure_title": "caption",
    "caption": "caption",
    "header": "header_footer",
    "footer": "header_footer",
    "page_number": "header_footer",
    "number": "header_footer",
    "footnote": "header_footer",
    "table_footnote": "header_footer",
    "image_footnote": "header_footer",
    "header_image": "header_footer",
    "footer_image": "header_footer",
    "formula_number": "header_footer",
}

_FINER_CROSS_CLASSES: frozenset[str] = frozenset({"equation", "caption", "title", "header_footer"})


def _canon7(label: str) -> str:
    return _CANON7_MAP.get(str(label or "").lower().strip(), "text")


def _box_area(b: BoxNorm) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _box_iou(a: BoxNorm, b: BoxNorm) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    union = max(1e-9, _box_area(a) + _box_area(b) - inter)
    return inter / union


def _box_ioa(inner: BoxNorm, outer: BoxNorm) -> float:
    ia = _box_area(inner)
    if ia <= 1e-9:
        return 0.0
    ix0 = max(inner[0], outer[0])
    iy0 = max(inner[1], outer[1])
    ix1 = min(inner[2], outer[2])
    iy1 = min(inner[3], outer[3])
    return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0) / ia


def _exact_union_area(boxes: Sequence[BoxNorm]) -> float:
    """Exact 2D union area of axis-aligned normalized rectangles via sweep-line."""
    if not boxes:
        return 0.0
    xs = sorted({float(b[0]) for b in boxes} | {float(b[2]) for b in boxes})
    total = 0.0
    for k in range(len(xs) - 1):
        x0, x1 = xs[k], xs[k + 1]
        dx = x1 - x0
        if dx <= 1e-9:
            continue
        xm = 0.5 * (x0 + x1)
        ys = sorted((float(b[1]), float(b[3])) for b in boxes if b[0] <= xm <= b[2] and b[3] > b[1])
        if not ys:
            continue
        cur_lo, cur_hi = ys[0]
        y_len = 0.0
        for lo, hi in ys[1:]:
            if lo <= cur_hi:
                if hi > cur_hi:
                    cur_hi = hi
            else:
                y_len += cur_hi - cur_lo
                cur_lo, cur_hi = lo, hi
        y_len += cur_hi - cur_lo
        total += dx * y_len
    return total


def _is_interior_seam_clipped(
    lx0: float,
    ly0: float,
    lx1: float,
    ly1: float,
    interior_edges: Sequence[str],
    seam_margin: float = 0.008,
) -> bool:
    if "left" in interior_edges and lx0 < seam_margin:
        return True
    if "right" in interior_edges and lx1 > 1.0 - seam_margin:
        return True
    if "top" in interior_edges and ly0 < seam_margin:
        return True
    if "bottom" in interior_edges and ly1 > 1.0 - seam_margin:
        return True
    return False


def _block_bbox_norm(blk: Any, w: int, h: int) -> BoxNorm:
    if hasattr(blk, "aabb"):
        x0, y0, x1, y1 = blk.aabb(w, h)
    else:
        poly = getattr(blk, "polygon", None) or ()
        if poly:
            xs = [float(p[0]) for p in poly]
            ys = [float(p[1]) for p in poly]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        else:
            return (0.0, 0.0, 0.0, 0.0)
    wf = max(1.0, float(w))
    hf = max(1.0, float(h))
    return (
        max(0.0, min(1.0, float(x0) / wf)),
        max(0.0, min(1.0, float(y0) / hf)),
        max(0.0, min(1.0, float(x1) / wf)),
        max(0.0, min(1.0, float(y1) / hf)),
    )


def _block_label(blk: Any) -> str:
    return str(getattr(blk, "label", "") or getattr(blk, "category", "") or "").lower().strip()


def _extract_curve_amp(lay_res: Any) -> float:
    df = getattr(lay_res, "deform", None)
    if df is not None:
        cx = abs(float(getattr(df, "curve_amp_x", 0.0) or 0.0))
        cy = abs(float(getattr(df, "curve_amp_y", 0.0) or 0.0))
        if cx > 0.0 or cy > 0.0:
            return max(cx, cy)
    dn = getattr(lay_res, "deform_norm", None)
    if dn is not None:
        arr = np.asarray(dn, dtype=np.float32).reshape(-1)
        if arr.size >= 6:
            return float(max(abs(arr[4]), abs(arr[5])))
    return 0.0


def count_stage1_density_v512(
    lay_res: Any,
    *,
    conf_thr: float = 0.30,
) -> tuple[int, int, float]:
    """Return ``(n_b30, n_t30, curve_amp)`` from full-page Stage-1 ``LayoutPageResult``."""
    blocks = getattr(lay_res, "blocks", ()) or ()
    n_b30 = 0
    n_t30 = 0
    for b in blocks:
        c = float(getattr(b, "confidence", 0.0) or 0.0)
        if c >= conf_thr:
            n_b30 += 1
            if _block_label(b) == "table":
                n_t30 += 1
    return n_b30, n_t30, _extract_curve_amp(lay_res)


def select_adaptive_tile_plan_v512(
    w: int,
    h: int,
    n_b30: int,
    n_t30: int,
    *,
    dewarped: bool = False,
    curve_amp: float = 0.0,
    tier1_min_blocks: int = 35,
    tier1_multi_tbl_min_blocks: int = 28,
    tier1_multi_tbl_min_tables: int = 2,
    tier1_tall_ar_thr: float = 1.85,
    tier1_tall_min_blocks: int = 20,
    tier2_curve_amp_thr: float = 0.04,
    tier2_ar_thr: float = 1.50,
    tier2_min_tables: int = 3,
    tier3_min_blocks: int = 80,
    tier3_min_tables: int = 6,
    min_long_edge_for_tile: int = 1950,
) -> tuple[str, tuple[TileSpec, ...]]:
    """3-Tier unsupervised adaptive tile trigger for Prism v5.12 (strictly zero GT leakage).

    Returns ``(tier_name, tile_specs)`` where ``tier_name`` is one of:
      - ``"tier3_3x3"``: extreme multi-table broadsheets (``n_b30 >= 80 and n_t30 >= 6``;
        0/420 on Cleanroom-420p). Adds 2x1 seam-free strips too if tall & warped.
      - ``"tier2_2x2_2x1"``: warped/curved tall multi-table pages -> 2x2 + 2x1 strips.
      - ``"tier1_2x2"``: high-res dense/tall pages -> Pure 2x2 overlapping quadrants.
      - ``""``: no tiling (zero overhead).

    Nyquist resolution invariant (v5.12b): skips non-warped tiling when ``max(w, h) < 1950``
    and ``h/w < 1.75`` because full-page 960px inference is already near native resolution
    (eliminating zoomed crop hallucinations on 1080p PPT slides and 1500px mobile photos).
    """
    ar_hw = float(h) / max(1.0, float(w))
    long_edge = max(int(w), int(h))
    is_warped_tall_mt = (bool(dewarped) or float(curve_amp) >= tier2_curve_amp_thr) and (
        ar_hw >= tier2_ar_thr and int(n_t30) >= tier2_min_tables
    )
    has_nyquist_headroom = (
        long_edge >= int(min_long_edge_for_tile)
        or ar_hw >= 1.75
        or bool(dewarped)
        or float(curve_amp) >= tier2_curve_amp_thr
    )
    if not has_nyquist_headroom:
        return "", ()
    if int(n_b30) >= tier3_min_blocks and int(n_t30) >= tier3_min_tables:
        if is_warped_tall_mt:
            return "tier3_3x3", TILES_3X3_V512 + TILES_2X1_V512
        return "tier3_3x3", TILES_3X3_V512
    if is_warped_tall_mt:
        return "tier2_2x2_2x1", TILES_2X2_V512 + TILES_2X1_V512
    if (
        int(n_b30) >= tier1_min_blocks
        or (int(n_b30) >= tier1_multi_tbl_min_blocks and int(n_t30) >= tier1_multi_tbl_min_tables)
        or (ar_hw >= tier1_tall_ar_thr and int(n_b30) >= tier1_tall_min_blocks)
    ):
        return "tier1_2x2", TILES_2X2_V512
    return "", ()


def _replace_block_geometry(blk: Any, box_norm: BoxNorm, new_conf: float, w: int, h: int) -> Any:
    x0 = round(max(0.0, min(1.0, box_norm[0])) * w, 2)
    y0 = round(max(0.0, min(1.0, box_norm[1])) * h, 2)
    x1 = round(max(0.0, min(1.0, box_norm[2])) * w, 2)
    y1 = round(max(0.0, min(1.0, box_norm[3])) * h, 2)
    poly = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    if dataclasses.is_dataclass(blk):
        return dataclasses.replace(blk, confidence=round(float(new_conf), 5), polygon=poly)
    # Fallback for duck-typed mock blocks in unit tests
    cls = type(blk)
    try:
        return cls(
            category=getattr(blk, "category", _block_label(blk)),
            confidence=round(float(new_conf), 5),
            polygon=poly,
            reading_order_rank=getattr(blk, "reading_order_rank", 0),
            label=getattr(blk, "label", _block_label(blk)),
        )
    except Exception:
        blk_copy = copy_obj = object.__new__(cls)
        copy_obj.__dict__.update(getattr(blk, "__dict__", {}))
        copy_obj.confidence = round(float(new_conf), 5)
        copy_obj.polygon = poly
        return blk_copy


def _make_tile_block(template_blk: Any, box_norm: BoxNorm, score: float, w: int, h: int, rank: int) -> Any:
    x0 = round(max(0.0, min(1.0, box_norm[0])) * w, 2)
    y0 = round(max(0.0, min(1.0, box_norm[1])) * h, 2)
    x1 = round(max(0.0, min(1.0, box_norm[2])) * w, 2)
    y1 = round(max(0.0, min(1.0, box_norm[3])) * h, 2)
    poly = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    if dataclasses.is_dataclass(template_blk):
        return dataclasses.replace(
            template_blk,
            confidence=round(float(score), 5),
            polygon=poly,
            reading_order_rank=int(rank),
        )
    return _replace_block_geometry(template_blk, box_norm, score, w, h)


def fuse_layout_page_result_v512(
    full_res: Any,
    tile_results_with_spec: Sequence[tuple[Any, TileSpec]],
    w: int,
    h: int,
    *,
    tier_name: str = "tier1_2x2",
    n_t30: int | None = None,
    w_full: float = 1.0,
    w_tile: float = 1.20,
    w_tile_small: float = 1.50,
    wbf_iou: float = 0.50,
    confirm_boost: float = 0.20,
    unconf_decay: float = 1.0,
    seam_margin: float = 0.008,
    max_tile_area_table: float = 0.28,
    max_tile_area_other: float = 0.14,
    max_tile_dim: float = 0.56,
    tile_only_max_area_table: float = 0.16,
    tile_only_max_area_other: float = 0.06,
    tile_only_min_conf_table: float = 0.52,
    tile_only_min_conf_table_broadsheet: float = 0.42,
    broadsheet_min_tables: int = 4,
    tile_only_min_conf_text: float = 0.45,
    tile_only_min_conf_eq: float = 0.55,
    allow_tile_only_text_title: bool = False,
    text_title_confirm_boost_min_full_conf: float = 0.28,
    tile_only_scale: float = 0.90,
    tile_multi_scale: float = 0.98,
    same_cls_iou_guard: float = 0.38,
    same_cls_ioa_guard: float = 0.65,
    cross_cls_iou_guard: float = 0.45,
    cross_cls_ioa_guard: float = 0.70,
    allow_finer_cross_cls: bool = True,
    finer_cross_cls_min_conf: float = 0.50,
    finer_eq_over_text_min_conf: float = 0.72,
    finer_eq_over_text_margin: float = 0.05,
    finer_eq_over_weak_text_conf: float = 0.45,
    math_dense_min_eq: int = 8,
    finer_eq_over_text_math_dense_conf: float = 0.55,
    finer_table_over_text_min_conf: float = 0.62,
    finer_table_over_text_broadsheet_conf: float = 0.50,
    finer_table_over_figure_min_conf: float = 0.62,
    finer_table_over_figure_broadsheet_conf: float = 0.50,
    enable_wrapper_decomposition: bool = True,
    decomp_min_conf: float = 0.45,
    decomp_min_max_conf: float = 0.55,
    decomp_min_ioa: float = 0.72,
    decomp_max_sub_area_ratio: float = 0.72,
    decomp_min_cov: float = 0.50,
    decomp_min_gap: float = 0.0005,
    decomp_max_wrapper_area: float = 0.25,
    decomp_max_conf_deficit: float = 0.25,
) -> tuple[Any, dict[str, Any]]:
    """Prism-safe W5_Prism WBF + class-aware adaptive tile fusion on ``LayoutPageResult``.

    Preserves exact full-page ``block_q_indices`` for every WBF-sharpened full-page cluster
    (and sets ``q_idx = -1`` for net-new tile-only blocks) so ``d2ro_v3_plus`` receives the
    exact full-page ``(d2ro_g, d2ro_s)`` submatrix with zero misalignment.
    """
    full_blocks = list(getattr(full_res, "blocks", ()) or ())
    n_full = len(full_blocks)
    if n_t30 is None:
        _, n_t30_eff, _ = count_stage1_density_v512(full_res)
    else:
        n_t30_eff = int(n_t30)
    is_broadsheet_mt = n_t30_eff >= int(broadsheet_min_tables) and (
        max(int(w), int(h)) >= 2200 or (float(h) / max(1.0, float(w))) >= 1.55
    )

    orig_q_indices_raw = getattr(full_res, "block_q_indices", None)
    if orig_q_indices_raw is not None and len(orig_q_indices_raw) == n_full:
        orig_q_indices = [int(x) for x in orig_q_indices_raw]
    else:
        orig_q_indices = list(range(n_full))

    orig_tbl_probs_raw = getattr(full_res, "block_table_probs", None)
    orig_tbl_probs = (
        [float(x) for x in orig_tbl_probs_raw]
        if orig_tbl_probs_raw is not None and len(orig_tbl_probs_raw) == n_full
        else [0.0] * n_full
    )
    orig_title_probs_raw = getattr(full_res, "block_title_probs", None)
    orig_title_probs = (
        [float(x) for x in orig_title_probs_raw]
        if orig_title_probs_raw is not None and len(orig_title_probs_raw) == n_full
        else [0.0] * n_full
    )

    stats: dict[str, Any] = {
        "v512_tile_tier": str(tier_name),
        "v512_tiles_run": len(tile_results_with_spec),
        "v512_wbf_boxes_sharpened": 0,
        "v512_wbf_boxes_added": 0,
        "v512_wbf_tables_added": 0,
        "v512_wrappers_decomposed": 0,
        "v512_subtables_unlocked": 0,
    }
    if not tile_results_with_spec:
        return full_res, stats

    # 1. Anchor all full-page blocks with preserved q_idx
    clusters: list[dict[str, Any]] = []
    full_hi: list[dict[str, Any]] = []
    for i, blk in enumerate(full_blocks):
        bx = _block_bbox_norm(blk, w, h)
        if _box_area(bx) <= 1e-8:
            continue
        lbl = _block_label(blk)
        c7 = _canon7(lbl)
        cf = float(getattr(blk, "confidence", 0.0) or 0.0)
        cl = {
            "has_full": True,
            "orig_q_idx": orig_q_indices[i],
            "template_blk": blk,
            "full_score": cf,
            "tile_scores": [],
            "tile_ids": set(),
            "label": lbl,
            "canon7": c7,
            "w_sum": float(w_full) * cf,
            "b_sum": np.array(bx, dtype=np.float64) * (float(w_full) * cf),
            "bbox_norm": bx,
            "table_prob": orig_tbl_probs[i],
            "title_prob": orig_title_probs[i],
        }
        clusters.append(cl)
        if cf >= 0.30:
            full_hi.append({"canon7": c7, "confidence": cf, "bbox_norm": bx})

    # 2. Collect interior-safe mapped tile candidates
    tile_cands: list[dict[str, Any]] = []
    extra_raw_tbls: list[tuple[float, BoxNorm]] = []
    for t_idx, (t_res, t_spec) in enumerate(tile_results_with_spec):
        tx0, ty0, tx1, ty1, int_edges = t_spec
        tw_n = max(1e-6, float(tx1) - float(tx0))
        th_n = max(1e-6, float(ty1) - float(ty0))
        is_2x1_strip = (tw_n >= 0.99 and th_n < 0.70)
        tw_px = max(1, int(getattr(t_res, "image_width", 0) or round(w * tw_n)))
        th_px = max(1, int(getattr(t_res, "image_height", 0) or round(h * th_n)))
        eff_max_dim = 0.98 if is_2x1_strip else float(max_tile_dim)

        for tblk in getattr(t_res, "blocks", ()) or ():
            lx0, ly0, lx1, ly1 = _block_bbox_norm(tblk, tw_px, th_px)
            if _is_interior_seam_clipped(lx0, ly0, lx1, ly1, int_edges, seam_margin):
                continue
            gx0 = max(0.0, min(1.0, float(tx0) + lx0 * tw_n))
            gy0 = max(0.0, min(1.0, float(ty0) + ly0 * th_n))
            gx1 = max(0.0, min(1.0, float(tx0) + lx1 * tw_n))
            gy1 = max(0.0, min(1.0, float(ty0) + ly1 * th_n))
            gw = gx1 - gx0
            gh = gy1 - gy0
            if gw < 0.008 or gh < 0.006:
                continue
            area = gw * gh
            lbl = _block_label(tblk)
            c7 = _canon7(lbl)
            cf = float(getattr(tblk, "confidence", 0.0) or 0.0)
            if c7 == "table":
                if area > float(max_tile_area_table) or gw > eff_max_dim or gh > float(max_tile_dim):
                    continue
                if cf >= 0.25:
                    extra_raw_tbls.append((cf, (gx0, gy0, gx1, gy1)))
            else:
                if area > float(max_tile_area_other) or gw > eff_max_dim or gh > float(max_tile_dim):
                    continue
            tile_cands.append(
                {
                    "template_blk": tblk,
                    "label": lbl,
                    "canon7": c7,
                    "confidence": cf,
                    "bbox_norm": (gx0, gy0, gx1, gy1),
                    "area": area,
                    "src_tile": t_idx,
                    "is_2x1_strip": is_2x1_strip,
                }
            )

    if not tile_cands:
        return full_res, stats

    n_eq30_full = sum(1 for fb in full_hi if fb["canon7"] == "equation")
    is_math_dense = n_eq30_full >= int(math_dense_min_eq)

    # 2b. v5.12b-M1a: Tiled Sub-Table Decomposition of Coarse Full-Page Table Wrappers.
    # On dense multi-table broadsheets, full-page inference often merges 2-3 stacked or adjacent
    # tables into a single coarse wrapper while zoomed tiles resolve each sub-table cleanly with
    # positive whitespace separation. Replace the coarse wrapper with its >=2 separated tiled
    # sub-tables BEFORE WBF so same_cls_ioa_guard never swallows them.
    decomposed_boxes: list[BoxNorm] = []
    if enable_wrapper_decomposition:
        tbl_tile_pool = sorted(
            (
                tc
                for tc in tile_cands
                if tc["canon7"] == "table"
                and float(tc["confidence"]) >= float(decomp_min_conf)
                and float(tc["area"]) <= (0.24 if tc["is_2x1_strip"] else float(tile_only_max_area_table))
            ),
            key=lambda x: -float(x["confidence"]),
        )
        dedup_tbl_tiles: list[dict[str, Any]] = []
        for tc in tbl_tile_pool:
            if all(_box_iou(tc["bbox_norm"], prev["bbox_norm"]) < 0.45 for prev in dedup_tbl_tiles):
                dedup_tbl_tiles.append(tc)

        decomposed_cluster_idxs: set[int] = set()
        decomposed_new_clusters: list[dict[str, Any]] = []
        if len(dedup_tbl_tiles) >= 2:
            for ci, cl in enumerate(clusters):
                if not cl["has_full"] or cl["canon7"] != "table":
                    continue
                wb: BoxNorm = cl["bbox_norm"]
                w_area = _box_area(wb)
                if w_area <= 1e-8:
                    continue
                if (not is_broadsheet_mt) and w_area > float(decomp_max_wrapper_area):
                    continue
                inners = [
                    tc
                    for tc in dedup_tbl_tiles
                    if _box_ioa(tc["bbox_norm"], wb) >= float(decomp_min_ioa)
                    and float(tc["area"]) <= float(decomp_max_sub_area_ratio) * w_area
                ]
                if len(inners) < 2:
                    continue
                # Greedily pick a maximal mutually separated subset (positive whitespace gap & low IoU)
                sel: list[dict[str, Any]] = []
                for tc in inners:
                    tb = tc["bbox_norm"]
                    ok = True
                    for prev in sel:
                        pb = prev["bbox_norm"]
                        if _box_iou(tb, pb) >= 0.10:
                            ok = False
                            break
                        x_gap = max(tb[0] - pb[2], pb[0] - tb[2])
                        y_gap = max(tb[1] - pb[3], pb[1] - tb[3])
                        if max(x_gap, y_gap) < float(decomp_min_gap):
                            ok = False
                            break
                    if ok:
                        sel.append(tc)
                if len(sel) < 2:
                    continue
                clipped_sel = [
                    (
                        max(wb[0], s["bbox_norm"][0]),
                        max(wb[1], s["bbox_norm"][1]),
                        min(wb[2], s["bbox_norm"][2]),
                        min(wb[3], s["bbox_norm"][3]),
                    )
                    for s in sel
                ]
                cov = _exact_union_area(clipped_sel) / max(1e-9, w_area)
                max_sub_c = max(float(s["confidence"]) for s in sel)
                min_sub_c = min(float(s["confidence"]) for s in sel)
                if (
                    cov >= float(decomp_min_cov)
                    and max_sub_c >= max(float(decomp_min_max_conf), float(cl["full_score"]) - float(decomp_max_conf_deficit))
                    and min_sub_c >= float(decomp_min_conf)
                ):
                    decomposed_cluster_idxs.add(ci)
                    # Order decomposed sub-tables top-to-bottom, left-to-right; anchor first to wrapper's q_idx
                    sel.sort(key=lambda s: (s["bbox_norm"][1], s["bbox_norm"][0]))
                    for si_idx, s in enumerate(sel):
                        sb = s["bbox_norm"]
                        sc = float(s["confidence"])
                        wt = float(w_tile) * sc
                        decomposed_new_clusters.append(
                            {
                                "has_full": False,
                                "orig_q_idx": int(cl["orig_q_idx"]) if si_idx == 0 else -1,
                                "template_blk": s["template_blk"],
                                "full_score": 0.0,
                                "tile_scores": [sc],
                                "tile_ids": {s["src_tile"]},
                                "label": s["label"],
                                "canon7": "table",
                                "w_sum": wt,
                                "b_sum": np.array(sb, dtype=np.float64) * wt,
                                "bbox_norm": sb,
                                "table_prob": sc,
                                "title_prob": 0.0,
                                "from_decomp": True,
                            }
                        )
                    stats["v512_wrappers_decomposed"] += 1
                    stats["v512_subtables_unlocked"] += len(sel)

        if decomposed_cluster_idxs:
            decomposed_boxes = [clusters[ci]["bbox_norm"] for ci in decomposed_cluster_idxs]
            clusters = [cl for ci, cl in enumerate(clusters) if ci not in decomposed_cluster_idxs]
            clusters.extend(decomposed_new_clusters)
            full_hi = [
                fb
                for fb in full_hi
                if not (
                    fb["canon7"] == "table"
                    and any(_box_iou(fb["bbox_norm"], db) >= 0.98 for db in decomposed_boxes)
                )
            ]

    # 3. WBF cluster matching + class-aware tile-only admission
    tile_cands.sort(key=lambda x: -x["confidence"])
    eff_tbl_min = (
        float(tile_only_min_conf_table_broadsheet) if is_broadsheet_mt else float(tile_only_min_conf_table)
    )
    eff_tbl_over_txt = (
        float(finer_table_over_text_broadsheet_conf) if is_broadsheet_mt else float(finer_table_over_text_min_conf)
    )
    eff_tbl_over_fig = (
        float(finer_table_over_figure_broadsheet_conf) if n_t30_eff >= 3 else float(finer_table_over_figure_min_conf)
    )

    for tc in tile_cands:
        tb: BoxNorm = tc["bbox_norm"]
        t_c7: str = tc["canon7"]
        t_s: float = float(tc["confidence"])
        t_area: float = float(tc["area"])

        best_idx = -1
        best_iou = float(wbf_iou)
        for ci, cl in enumerate(clusters):
            if cl["canon7"] != t_c7:
                continue
            if tc["src_tile"] in cl["tile_ids"]:
                continue
            ov = _box_iou(tb, cl["bbox_norm"])
            if ov >= best_iou:
                best_iou = ov
                best_idx = ci

        if best_idx >= 0:
            cl = clusters[best_idx]
            wt_mult = float(w_tile_small) if t_area < 0.02 else float(w_tile)
            wt = wt_mult * t_s
            cl["w_sum"] += wt
            cl["b_sum"] += np.array(tb, dtype=np.float64) * wt
            nb = cl["b_sum"] / max(1e-9, cl["w_sum"])
            cl["bbox_norm"] = (float(nb[0]), float(nb[1]), float(nb[2]), float(nb[3]))
            cl["tile_scores"].append(t_s)
            cl["tile_ids"].add(tc["src_tile"])
            continue

        # Net-new tile-only candidate: enforce class-specific max area & min confidence
        if t_c7 == "table":
            # 2x1 seam-free strips on warped tall broadsheets may rescue wider tables up to 0.24 area
            max_a = 0.24 if tc["is_2x1_strip"] else float(tile_only_max_area_table)
            min_c = eff_tbl_min
        elif t_c7 == "equation":
            max_a = float(tile_only_max_area_other)
            min_c = float(tile_only_min_conf_eq)
        else:
            if not allow_tile_only_text_title:
                continue
            max_a = float(tile_only_max_area_other)
            min_c = float(tile_only_min_conf_text)
        if t_area > max_a or t_s < min_c:
            continue

        is_occupied = False
        for fb in full_hi:
            fb_box: BoxNorm = fb["bbox_norm"]
            fb_c7: str = fb["canon7"]
            iou_f = _box_iou(tb, fb_box)
            ioa_in_f = _box_ioa(tb, fb_box)
            ioa_f_in_t = _box_ioa(fb_box, tb)
            if fb_c7 == t_c7:
                if (
                    iou_f >= float(same_cls_iou_guard)
                    or ioa_in_f >= float(same_cls_ioa_guard)
                    or ioa_f_in_t >= float(same_cls_ioa_guard)
                ):
                    is_occupied = True
                    break
            else:
                # Never inject text/title fragments inside an existing table/figure
                if fb_c7 in ("table", "figure") and t_c7 in ("text", "title") and ioa_in_f >= 0.65:
                    is_occupied = True
                    break
                # Class-aware allowance: let confident zoomed tables override coarse full-page figure wrappers
                # (e.g. R5-Warp/ChiTrib multi-table cluster enclosed by full-page `image/figure` box)
                if allow_finer_cross_cls and t_c7 == "table" and fb_c7 == "figure" and t_s >= eff_tbl_over_fig:
                    continue
                # Class-aware allowance: let confident finer classes or broadsheet tables override text confusion
                if allow_finer_cross_cls and fb_c7 == "text":
                    if t_c7 == "equation":
                        # v5.12b-M2c + v5.12d Fix #2: On normal/prose pages (`n_eq30 < 8`), prevent
                        # zoomed inline-math fragments from overriding strong full-page text lines
                        # (`conf >= 0.72` + margin). On equation-dense math/answer-key pages
                        # (`n_eq30 >= 8`), relax to `0.55` so dense small display formulas misread
                        # as `text` at 960px are cleanly rescued by zoomed tiles!
                        fb_cf = float(fb["confidence"])
                        if is_math_dense and t_s >= float(finer_eq_over_text_math_dense_conf):
                            continue
                        if t_s >= float(finer_eq_over_text_min_conf) and (
                            fb_cf < float(finer_eq_over_weak_text_conf)
                            or t_s >= fb_cf + float(finer_eq_over_text_margin)
                        ):
                            continue
                    elif t_c7 in _FINER_CROSS_CLASSES and t_s >= float(finer_cross_cls_min_conf):
                        if iou_f >= 0.85 and t_s < float(fb["confidence"]) * 0.90:
                            is_occupied = True
                            break
                        continue
                    if t_c7 == "table" and t_s >= eff_tbl_over_txt:
                        # Allow zoomed table to rescue text-misclassified table lines!
                        continue
                if iou_f >= float(cross_cls_iou_guard) or ioa_in_f >= float(cross_cls_ioa_guard):
                    is_occupied = True
                    break
        if is_occupied:
            continue

        # Also prevent duplicate net-new tile-only boxes of the same class
        if any(
            (not cl["has_full"])
            and cl["canon7"] == t_c7
            and (
                _box_iou(tb, cl["bbox_norm"]) >= float(same_cls_iou_guard)
                or _box_ioa(tb, cl["bbox_norm"]) >= float(same_cls_ioa_guard)
                or _box_ioa(cl["bbox_norm"], tb) >= float(same_cls_ioa_guard)
            )
            for cl in clusters
        ):
            continue

        wt = float(w_tile) * t_s
        clusters.append(
            {
                "has_full": False,
                "orig_q_idx": -1,
                "template_blk": tc["template_blk"],
                "full_score": 0.0,
                "tile_scores": [t_s],
                "tile_ids": {tc["src_tile"]},
                "label": tc["label"],
                "canon7": t_c7,
                "w_sum": wt,
                "b_sum": np.array(tb, dtype=np.float64) * wt,
                "bbox_norm": tb,
                "table_prob": t_s if t_c7 == "table" else 0.0,
                "title_prob": t_s if t_c7 == "title" else 0.0,
            }
        )

    # 4. Finalize fused blocks with unconf_decay=1.0 (zero full-page suppression!)
    out_blocks: list[Any] = []
    out_q_indices: list[int] = []
    out_tbl_probs: list[float] = []
    out_title_probs: list[float] = []
    for cl in clusters:
        bx = cl["bbox_norm"]
        if (bx[2] - bx[0]) * w < 2.0 or (bx[3] - bx[1]) * h < 2.0:
            continue
        if cl["has_full"]:
            fs = float(cl["full_score"])
            if cl["tile_scores"]:
                ts_max = max(cl["tile_scores"])
                # Never boost sub-threshold text/title fragments above min_conf (prevents dense PPT/notes FPs!)
                if cl["canon7"] in ("text", "title") and fs < float(text_title_confirm_boost_min_full_conf):
                    score = fs
                else:
                    score = float(min(0.999, max(fs, fs + float(confirm_boost) * ts_max * (1.0 - fs))))
                stats["v512_wbf_boxes_sharpened"] += 1
            else:
                # Prism-safe invariant: unconf_decay=1.0 by default so full-page boxes are never dropped!
                score = float(fs * float(unconf_decay)) if float(unconf_decay) < 0.999 else fs
            if not cl["tile_scores"] and float(unconf_decay) >= 0.999:
                # Luma delta: unconfirmed full-page blocks are passed through byte-identical
                # (keeps the native 4-corner quad instead of re-emitting an axis-aligned box).
                new_blk = cl["template_blk"]
            else:
                new_blk = _replace_block_geometry(cl["template_blk"], bx, score, w, h)
        else:
            ts_max = max(cl["tile_scores"])
            if cl.get("from_decomp"):
                # Sub-table unlocked from a decomposed full-page wrapper: preserve full calibrated tile conf
                scale = 1.0
            else:
                scale = float(tile_multi_scale) if len(cl["tile_scores"]) >= 2 else float(tile_only_scale)
            score = float(min(0.999, ts_max * scale))
            new_blk = _make_tile_block(cl["template_blk"], bx, score, w, h, rank=len(out_blocks))
            stats["v512_wbf_boxes_added"] += 1
            if cl["canon7"] == "table":
                stats["v512_wbf_tables_added"] += 1
        out_blocks.append(new_blk)
        out_q_indices.append(int(cl["orig_q_idx"]))
        out_tbl_probs.append(float(cl["table_prob"]))
        out_title_probs.append(float(cl["title_prob"]))

    # Construct fused LayoutPageResult preserving all full-page attributes (d2ro_g, d2ro_s, deform, etc.)
    if dataclasses.is_dataclass(full_res):
        fused_res = dataclasses.replace(full_res, blocks=out_blocks)
    else:
        fused_res = object.__new__(type(full_res))
        fused_res.__dict__.update(getattr(full_res, "__dict__", {}))
        fused_res.blocks = out_blocks

    for attr in (
        "d2ro_g",
        "d2ro_s",
        "deform_norm",
        "v57_pre_giant_drop",
        "v57_pre_eq_wrapper_drop",
        "v57_pre_comp_tbl_drop",
        "v512_pre_eq2tbl",
    ):
        if hasattr(full_res, attr):
            setattr(fused_res, attr, getattr(full_res, attr))

    # Preserve full-page raw_table_cands (filtering out decomposed coarse wrappers so guarded split-table
    # merge never glues decomposed sub-tables back together!) + append high-conf tiled table cands.
    full_raw_tbls = list(getattr(full_res, "raw_table_cands", ()) or ())
    if decomposed_boxes:
        full_raw_tbls = [
            (rc, rb)
            for rc, rb in full_raw_tbls
            if not any(_box_iou(rb, db) >= 0.75 for db in decomposed_boxes)
        ]
    fused_res.raw_table_cands = full_raw_tbls + extra_raw_tbls
    fused_res.block_q_indices = out_q_indices
    fused_res.block_table_probs = out_tbl_probs
    fused_res.block_title_probs = out_title_probs
    return fused_res, stats


def insert_unindexed_blocks_into_order_v512(
    boxes_by_idx: Sequence[BoxNorm],
    ordered_indexed_pos: Sequence[int],
    unindexed_pos: Sequence[int],
    *,
    col_x_overlap_min: float = 0.30,
) -> list[int]:
    """Column-aware spatial insertion of unindexed (`q_idx < 0`) tile-only blocks into D2RO order.

    Prevents net-new tile-only tables/equations (and decomposed sub-tables) from being orphaned at
    the tail of the page after ``d2ro_v3_plus`` reorders indexed content blocks.
    """
    seq = list(ordered_indexed_pos)
    if not unindexed_pos:
        return seq
    if not seq:
        return sorted(unindexed_pos, key=lambda idx: (boxes_by_idx[idx][1], boxes_by_idx[idx][0]))

    # Insert unindexed blocks in top-to-bottom, left-to-right order so stacked pairs preserve order
    u_sorted = sorted(unindexed_pos, key=lambda idx: (boxes_by_idx[idx][1], boxes_by_idx[idx][0]))
    for u in u_sorted:
        ux0, uy0, ux1, uy1 = boxes_by_idx[u]
        uw = max(1e-6, ux1 - ux0)
        uyc = 0.5 * (uy0 + uy1)

        # 1. Prefer same-column anchors (horizontal overlap >= col_x_overlap_min of narrower box)
        same_col_slots: list[tuple[int, float]] = []
        for slot, idx in enumerate(seq):
            bx0, by0, bx1, by1 = boxes_by_idx[idx]
            bw = max(1e-6, bx1 - bx0)
            x_ov = max(0.0, min(ux1, bx1) - max(ux0, bx0))
            if (x_ov / min(uw, bw)) >= float(col_x_overlap_min):
                same_col_slots.append((slot, 0.5 * (by0 + by1)))

        if same_col_slots:
            insert_at = same_col_slots[0][0]
            for slot, byc in same_col_slots:
                if byc <= uyc:
                    insert_at = slot + 1
            seq.insert(insert_at, u)
            continue

        # 2. Fallback: find first column to the right or first block below in vertical reading order
        insert_at = len(seq)
        for slot, idx in enumerate(seq):
            bx0, by0, bx1, by1 = boxes_by_idx[idx]
            byc = 0.5 * (by0 + by1)
            if bx0 > ux1 + 0.02:
                insert_at = slot
                break
            if abs(0.5 * (bx0 + bx1) - 0.5 * (ux0 + ux1)) <= 0.25 and byc > uyc:
                insert_at = slot
                break
        seq.insert(insert_at, u)
    return seq


def rerank_fused_blocks_v512(fused_res: Any, w: int, h: int) -> list[Any]:
    """Return fused blocks re-sorted into a contiguous reading order.

    Blocks carrying a full-page ``block_q_indices`` entry (``>= 0``) keep the relative order
    of their original full-page position (== ``reading_order_rank``, i.e. the D2RO decode); unindexed
    (``-1``) tile-only / decomposed sub-table blocks are inserted column-aware via
    :func:`insert_unindexed_blocks_into_order_v512`. Ranks are rewritten to ``0..n-1``.
    """
    blocks = list(getattr(fused_res, "blocks", ()) or ())
    if not blocks:
        return blocks
    q_raw = getattr(fused_res, "block_q_indices", None)
    q_idx = [int(x) for x in q_raw] if q_raw is not None and len(q_raw) == len(blocks) else list(range(len(blocks)))
    boxes = [_block_bbox_norm(b, w, h) for b in blocks]
    indexed = [i for i, q in enumerate(q_idx) if q >= 0]
    unindexed = [i for i, q in enumerate(q_idx) if q < 0]
    # q_idx is the position in the full-page block list, which Luma emits in reading order
    # (rank == position). A decomposed sub-table inherits its wrapper's q_idx, so sorting by
    # q_idx (not by the tile template's rank) keeps it in the wrapper's slot.
    indexed.sort(key=lambda i: (q_idx[i], i))
    order = insert_unindexed_blocks_into_order_v512(boxes, indexed, unindexed)
    out: list[Any] = []
    for rank, i in enumerate(order):
        b = blocks[i]
        if dataclasses.is_dataclass(b):
            b = dataclasses.replace(b, reading_order_rank=int(rank))
        else:
            try:
                b.reading_order_rank = int(rank)
            except Exception:  # noqa: BLE001
                pass
        out.append(b)
    return out


__all__ = [
    "rerank_fused_blocks_v512",
    "TILES_2X1_V512",
    "TILES_2X2_V512",
    "TILES_3X3_V512",
    "count_stage1_density_v512",
    "fuse_layout_page_result_v512",
    "insert_unindexed_blocks_into_order_v512",
    "select_adaptive_tile_plan_v512",
]
