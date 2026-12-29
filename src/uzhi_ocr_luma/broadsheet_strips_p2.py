"""Opt-in P2-Strips v3 Broadsheet Divide-and-Conquer Decomposition.

Empirically verified general-purpose D2RO masked semantic strip decomposition for
ultra-long dense multi-column broadsheets where single-pass GDN/attention models suffer
long-context memory decay.

Strictly opt-in (default OFF via ``UZHI_OCR_LUMA_ENABLE_BROADSHEET_STRIPS_P2=false``).
Zero GPU dependencies; pure CPU NumPy + Pillow masking with strict anti-regression
fallback to Pass-1 markdown.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageOps

from uzhi_ocr_luma.pathb_hygiene import apply_pathb_hygiene
from uzhi_ocr_luma.pp_doclayout_v4 import LayoutPageResult, PPDocLayoutV4Block, aabb_iou_and_ioa
from uzhi_ocr_luma.prose_rejoin_v2 import rejoin_prose_markdown
from uzhi_ocr_luma.text_precision_rescue import has_repetition_loop
from uzhi_ocr_luma.zero_lora_v14plus_refiner import (
    BBOX_IMG_RE,
    TABLE_RE,
    apply_span_locked_refinement,
    normalize_table_html_p9c,
)
from uzhi_ocr_luma.zero_lora_v150_weapons import verify_v150_markdown_locks

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional hybrid extra
    np = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# Verified readable layout categories for D2RO semantic strip decomposition.
READABLE_CATS: frozenset[str] = frozenset(
    {
        "text",
        "paragraph_title",
        "doc_title",
        "abstract",
        "content",
        "table",
        "display_formula",
        "aside_text",
        "footnote",
        "vision_footnote",
        "reference",
        "reference_content",
        "vertical_text",
        "algorithm",
        "figure_title",
        "list",
    }
)
CHROME_CATS: frozenset[str] = frozenset({"header", "footer", "number", "header_image", "footer_image"})
NONTEXT_VISUAL_CATS: frozenset[str] = frozenset({"image", "chart", "header_image", "footer_image", "seal"})

DEFAULT_P2_MIN_CHARS: int = 9500
DEFAULT_P2_MIN_BODY_BLOCKS: int = 35
DEFAULT_P2_MIN_STRIPS: int = 3
DEFAULT_P2_MAX_MATH_DOLLARS: int = 100

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_TR_RE = re.compile(r"<tr\b[^>]*>([\s\S]*?)</tr>", re.IGNORECASE)
_CELL_RE = re.compile(r"<t[dh]\b[^>]*>([\s\S]*?)</t[dh]>", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class SemanticStrip:
    """A column-coherent, reading-order-preserving semantic strip of layout blocks."""

    strip_idx: int
    blocks: tuple[PPDocLayoutV4Block, ...]
    bboxes: tuple[tuple[int, int, int, int], ...]
    union_bbox: tuple[int, int, int, int]
    is_dedicated_table: bool


def _resolve_blocks_and_size(
    layout_blocks: LayoutPageResult | Sequence[PPDocLayoutV4Block],
    img_w: int,
    img_h: int,
) -> tuple[list[PPDocLayoutV4Block], int, int]:
    if isinstance(layout_blocks, LayoutPageResult):
        blocks = list(layout_blocks.blocks)
        eff_w = img_w if img_w > 0 else int(layout_blocks.image_width)
        eff_h = img_h if img_h > 0 else int(layout_blocks.image_height)
    else:
        blocks = list(layout_blocks)
        eff_w = int(img_w)
        eff_h = int(img_h)
    if eff_w <= 0 or eff_h <= 0:
        max_x, max_y = 1, 1
        for blk in blocks:
            for pt in blk.polygon:
                max_x = max(max_x, int(math.ceil(float(pt[0]))))
                max_y = max(max_y, int(math.ceil(float(pt[1]))))
        eff_w = eff_w if eff_w > 0 else max_x
        eff_h = eff_h if eff_h > 0 else max_y
    return blocks, max(1, eff_w), max(1, eff_h)


def dedup_readable_blocks(
    blocks: Sequence[PPDocLayoutV4Block],
    img_w: int,
    img_h: int,
) -> list[tuple[PPDocLayoutV4Block, tuple[int, int, int, int]]]:
    """Deduplicate strongly-contained overlapping readable blocks (IoA >= 0.85) in D2RO order."""
    w, h = max(1, int(img_w)), max(1, int(img_h))
    items = [(b, b.aabb(w, h)) for b in blocks if b.category in READABLE_CATS]
    items = [(b, bb) for b, bb in items if (bb[2] - bb[0]) >= 8 and (bb[3] - bb[1]) >= 8]
    areas = [(bb[2] - bb[0]) * (bb[3] - bb[1]) for _, bb in items]
    keep: list[tuple[PPDocLayoutV4Block, tuple[int, int, int, int]]] = []
    for i, (bi, bbi) in enumerate(items):
        dropped = False
        for j, (bj, bbj) in enumerate(items):
            if i == j:
                continue
            iou, ioa_i, _ = aabb_iou_and_ioa(bbi, bbj)
            if ioa_i >= 0.85 and areas[j] > areas[i] * 1.15:
                if bj.category == "table" or bi.category == bj.category:
                    dropped = True
                    break
            elif iou >= 0.85 and (bj.confidence > bi.confidence or (bj.confidence == bi.confidence and j < i)):
                dropped = True
                break
        if not dropped:
            keep.append((bi, bbi))
    keep.sort(key=lambda item: (item[0].reading_order_rank, item[1][1], item[1][0]))
    return keep


def _should_break_strip(
    union_bbox: tuple[int, int, int, int],
    cand_bbox: tuple[int, int, int, int],
    *,
    img_w: int,
    img_h: int,
    page_area: float,
    cur_count: int,
    cur_n_tbl: int,
    cur_has_large_tbl: bool,
    is_tbl: bool,
    is_large_tbl: bool,
    max_blocks_per_strip: int,
    max_strip_h_frac: float,
    max_strip_area_frac: float,
) -> bool:
    ux0, uy0, ux1, uy1 = union_bbox
    x0, y0, x1, y1 = cand_bbox
    uw, bw = max(1, ux1 - ux0), max(1, x1 - x0)
    nx0, ny0, nx1, ny1 = min(ux0, x0), min(uy0, y0), max(ux1, x1), max(uy1, y1)
    nw, nh = nx1 - nx0, ny1 - ny0

    x_ov = max(0, min(ux1, x1) - max(ux0, x0)) / float(max(1, min(uw, bw)))
    x_gap = max(0, max(ux0, x0) - min(ux1, x1))
    col_jump = (x_ov < 0.20 and x_gap > int(0.02 * img_w)) or (
        nw > 1.65 * max(uw, bw) and min(uw, bw) < 0.45 * img_w and nw > int(0.28 * img_w)
    )
    up_jump = y0 < uy0 - int(0.045 * img_h)
    v_gap = (y0 - uy1) > int(0.12 * img_h)
    too_tall = nh > int(max_strip_h_frac * img_h)
    too_big = (float(nw * nh) / page_area) > max_strip_area_frac
    too_many = cur_count >= max_blocks_per_strip
    tbl_break = cur_has_large_tbl or is_large_tbl or (is_tbl and cur_n_tbl >= 4)
    return bool(col_jump or up_jump or v_gap or too_tall or too_big or too_many or tbl_break)


def _make_semantic_strip(
    strip_idx: int,
    blocks: list[PPDocLayoutV4Block],
    bboxes: list[tuple[int, int, int, int]],
    union_bbox: tuple[int, int, int, int],
    *,
    page_area: float,
    large_table_area_frac: float,
) -> SemanticStrip:
    b0 = bboxes[0]
    is_ded_tbl = (
        len(blocks) == 1
        and blocks[0].category == "table"
        and float((b0[2] - b0[0]) * (b0[3] - b0[1])) >= large_table_area_frac * page_area
    )
    return SemanticStrip(
        strip_idx=strip_idx,
        blocks=tuple(blocks),
        bboxes=tuple(bboxes),
        union_bbox=union_bbox,
        is_dedicated_table=is_ded_tbl,
    )


def build_broadsheet_strips(
    layout_blocks: LayoutPageResult | Sequence[PPDocLayoutV4Block],
    img_w: int = 0,
    img_h: int = 0,
    *,
    max_blocks_per_strip: int = 16,
    max_strip_h_frac: float = 0.52,
    max_strip_area_frac: float = 0.24,
    large_table_area_frac: float = 0.03,
) -> list[SemanticStrip]:
    """Deterministically partition readable D2RO blocks into column-coherent semantic strips."""
    blocks, w, h = _resolve_blocks_and_size(layout_blocks, img_w, img_h)
    page_area = float(w * h)
    ordered = dedup_readable_blocks(blocks, w, h)
    if not ordered:
        return []

    strips: list[SemanticStrip] = []
    cur_blks: list[PPDocLayoutV4Block] = []
    cur_bbs: list[tuple[int, int, int, int]] = []
    ux0 = uy0 = ux1 = uy1 = 0
    cur_n_tbl = 0
    cur_has_large_tbl = False

    for blk, bb in ordered:
        x0, y0, x1, y1 = bb
        b_area = float(max(1, x1 - x0) * max(1, y1 - y0))
        is_tbl = blk.category == "table"
        is_large_tbl = is_tbl and (b_area >= large_table_area_frac * page_area)
        should_break = bool(cur_blks) and _should_break_strip(
            (ux0, uy0, ux1, uy1),
            bb,
            img_w=w,
            img_h=h,
            page_area=page_area,
            cur_count=len(cur_blks),
            cur_n_tbl=cur_n_tbl,
            cur_has_large_tbl=cur_has_large_tbl,
            is_tbl=is_tbl,
            is_large_tbl=is_large_tbl,
            max_blocks_per_strip=max_blocks_per_strip,
            max_strip_h_frac=max_strip_h_frac,
            max_strip_area_frac=max_strip_area_frac,
        )
        if not cur_blks or should_break:
            if cur_blks:
                strips.append(
                    _make_semantic_strip(
                        len(strips),
                        cur_blks,
                        cur_bbs,
                        (ux0, uy0, ux1, uy1),
                        page_area=page_area,
                        large_table_area_frac=large_table_area_frac,
                    )
                )
            cur_blks, cur_bbs = [blk], [bb]
            ux0, uy0, ux1, uy1 = x0, y0, x1, y1
            cur_n_tbl, cur_has_large_tbl = int(is_tbl), is_large_tbl
        else:
            cur_blks.append(blk)
            cur_bbs.append(bb)
            ux0, uy0, ux1, uy1 = min(ux0, x0), min(uy0, y0), max(ux1, x1), max(uy1, y1)
            cur_n_tbl += int(is_tbl)
            cur_has_large_tbl = cur_has_large_tbl or is_large_tbl

    if cur_blks:
        strips.append(
            _make_semantic_strip(
                len(strips),
                cur_blks,
                cur_bbs,
                (ux0, uy0, ux1, uy1),
                page_area=page_area,
                large_table_area_frac=large_table_area_frac,
            )
        )
    return strips


def should_trigger_broadsheet_strips(
    pass1_md: str,
    layout_blocks: LayoutPageResult | Sequence[PPDocLayoutV4Block],
    *,
    img_w: int = 0,
    img_h: int = 0,
    strips: Sequence[SemanticStrip] | None = None,
    min_chars: int = DEFAULT_P2_MIN_CHARS,
    min_body_blocks: int = DEFAULT_P2_MIN_BODY_BLOCKS,
    min_strips: int = DEFAULT_P2_MIN_STRIPS,
    max_math_dollars: int = DEFAULT_P2_MAX_MATH_DOLLARS,
) -> tuple[bool, str]:
    """Strict zero-FP physical trigger for P2-Strips v3 broadsheet divide-and-conquer.

    Fires ONLY when ``len(pass1_md) >= min_chars`` AND readable body blocks
    ``>= min_body_blocks`` AND partitioned strips ``>= min_strips``, while skipping
    dense math exam sheets (``>= max_math_dollars`` inline math delimiters).
    """
    text = pass1_md or ""
    n_dollars = text.count("$")
    if max_math_dollars > 0 and n_dollars >= max_math_dollars:
        return False, f"skip_math_dense(dollars={n_dollars})"

    blocks, eff_w, eff_h = _resolve_blocks_and_size(layout_blocks, img_w, img_h)
    n_chars = len(text)
    n_body = sum(1 for b in blocks if b.category in READABLE_CATS)
    if n_chars < min_chars or n_body < min_body_blocks:
        n_strips_est = len(strips) if strips is not None else 0
        return False, f"skip(chars={n_chars},body={n_body},strips={n_strips_est})"

    resolved_strips = list(strips) if strips is not None else build_broadsheet_strips(blocks, eff_w, eff_h)
    n_strips = len(resolved_strips)
    if n_strips >= min_strips:
        return True, f"ultralong_dense(chars={n_chars},body={n_body},strips={n_strips})"
    return False, f"skip(chars={n_chars},body={n_body},strips={n_strips})"


def _crop_dedicated_table_strip(orig_rgb: Image.Image, block: PPDocLayoutV4Block) -> Image.Image:
    try:
        from uzhi_ocr_luma.adaptive_hybrid_1p5 import prepare_table_polygon_crop

        crop = prepare_table_polygon_crop(orig_rgb, block, pad_px=24)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Fallback to AABB crop for dedicated table strip: %s", exc)
        x0, y0, x1, y1 = block.aabb(orig_rgb.width, orig_rgb.height)
        raw = orig_rgb.crop((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)))
        try:
            crop = ImageOps.expand(raw, border=24, fill=(255, 255, 255))
        finally:
            raw.close()
    cw, ch = crop.size
    if cw * ch > 4_500_000:
        sc = math.sqrt(4_500_000.0 / float(max(1, cw * ch)))
        resized = crop.resize((max(32, int(cw * sc)), max(32, int(ch * sc))), Image.Resampling.LANCZOS)
        crop.close()
        return resized
    if min(cw, ch) < 700:
        sc = min(2.0, 700.0 / float(max(1, min(cw, ch))))
        if (cw * sc) * (ch * sc) <= 4_500_000:
            resized = crop.resize((max(32, int(cw * sc)), max(32, int(ch * sc))), Image.Resampling.LANCZOS)
            crop.close()
            return resized
    return crop


def render_masked_strip_image(
    orig_rgb: Image.Image,
    strip: SemanticStrip,
    all_layout_blocks: Sequence[PPDocLayoutV4Block],
    *,
    pad_px: int = 14,
) -> Image.Image:
    """Crop native-resolution strip and paint out pixels belonging only to OTHER blocks."""
    rgb = orig_rgb if orig_rgb.mode == "RGB" else orig_rgb.convert("RGB")
    owns_rgb = rgb is not orig_rgb
    try:
        if strip.is_dedicated_table:
            return _crop_dedicated_table_strip(rgb, strip.blocks[0])

        w, h = rgb.size
        ux0, uy0, ux1, uy1 = strip.union_bbox
        cx0 = max(0, ux0 - pad_px)
        cy0 = max(0, uy0 - pad_px)
        cx1 = min(w, ux1 + pad_px)
        cy1 = min(h, uy1 + pad_px)
        crop = rgb.crop((cx0, cy0, max(cx0 + 1, cx1), max(cy0 + 1, cy1)))
        if np is None:
            return crop

        try:
            arr = np.asarray(crop, dtype=np.uint8).copy()
        finally:
            crop.close()
        ch, cw = arr.shape[:2]
        gray = arr.mean(axis=2)
        p85 = float(np.percentile(gray, 85))
        bg_rgb = (
            np.array([255, 255, 255], dtype=np.uint8)
            if p85 >= 220.0
            else np.median(arr[gray >= p85], axis=0).astype(np.uint8)
        )

        keep_mask = np.zeros((ch, cw), dtype=bool)
        strip_id_set = {id(b) for b in strip.blocks}
        for bx0, by0, bx1, by1 in strip.bboxes:
            kx0, ky0 = max(0, bx0 - cx0 - 3), max(0, by0 - cy0 - 3)
            kx1, ky1 = min(cw, bx1 - cx0 + 3), min(ch, by1 - cy0 + 3)
            if kx1 > kx0 and ky1 > ky0:
                keep_mask[ky0:ky1, kx0:kx1] = True

        erase_mask = np.zeros((ch, cw), dtype=bool)
        maskable_cats = READABLE_CATS | CHROME_CATS | NONTEXT_VISUAL_CATS
        for blk in all_layout_blocks:
            if id(blk) in strip_id_set or blk.category not in maskable_cats:
                continue
            bx0, by0, bx1, by1 = blk.aabb(w, h)
            ex0, ey0 = max(0, bx0 - cx0), max(0, by0 - cy0)
            ex1, ey1 = min(cw, bx1 - cx0), min(ch, by1 - cy0)
            if ex1 > ex0 and ey1 > ey0:
                erase_mask[ey0:ey1, ex0:ex1] = True

        to_paint = erase_mask & (~keep_mask)
        if np.any(to_paint):
            arr[to_paint] = bg_rgb

        out_im = Image.fromarray(arr, mode="RGB")
        ow, oh = out_im.size
        if ow * oh > 4_000_000:
            sc = math.sqrt(4_000_000.0 / float(max(1, ow * oh)))
            scaled = out_im.resize((max(32, int(ow * sc)), max(32, int(oh * sc))), Image.Resampling.LANCZOS)
            out_im.close()
            return scaled
        if ow < 560:
            sc = min(1.8, 560.0 / float(max(1, ow)))
            if (ow * sc) * (oh * sc) <= 3_500_000:
                scaled = out_im.resize((max(32, int(ow * sc)), max(32, int(oh * sc))), Image.Resampling.LANCZOS)
                out_im.close()
                return scaled
        return out_im
    finally:
        if owns_rgb:
            rgb.close()


def _flatten_table_compact(match: re.Match[str]) -> str:
    lines: list[str] = []
    for rm in _TR_RE.finditer(match.group(0)):
        cells = [
            re.sub(r"\s+", " ", _TAG_RE.sub("", cm.group(1))).strip()
            for cm in _CELL_RE.finditer(rm.group(1))
        ]
        nonempty = [c for c in cells if c]
        if nonempty:
            lines.append(" ".join(nonempty))
    return "\n".join(lines)


def _dedup_boundary_overlap(prev_piece: str, cur_piece: str) -> str:
    prev_lines = [ln.strip() for ln in prev_piece.splitlines() if ln.strip()]
    cur_raw_lines = cur_piece.splitlines()
    if not prev_lines or not cur_raw_lines:
        return cur_piece
    first_idx = next((idx for idx, ln in enumerate(cur_raw_lines) if ln.strip()), None)
    if first_idx is None:
        return cur_piece
    last_prev = prev_lines[-1]
    first_cur = cur_raw_lines[first_idx].strip()
    if (
        len(first_cur) >= 6
        and first_cur == last_prev
        and "<table" not in first_cur.lower()
        and "</table>" not in first_cur.lower()
        and "$$" not in first_cur
    ):
        return "\n".join(cur_raw_lines[first_idx + 1 :]).lstrip("\n")
    return cur_piece


def _clean_strip_pieces(strip_outputs: Sequence[str]) -> tuple[list[str], bool, int]:
    pieces: list[str] = []
    any_loop = False
    dedup_count = 0
    for raw in strip_outputs:
        txt = _THINK_RE.sub("", str(raw or "")).strip()
        txt = BBOX_IMG_RE.sub("", txt).strip()
        if not txt:
            continue
        if has_repetition_loop(txt):
            any_loop = True
        txt = apply_span_locked_refinement(
            txt,
            table_transform=lambda _i, h: normalize_table_html_p9c(h)[0],
            strict_verify=False,
        )
        if pieces:
            deduped = _dedup_boundary_overlap(pieces[-1], txt)
            if deduped != txt:
                dedup_count += 1
                txt = deduped.strip()
        if txt:
            pieces.append(txt)
    return pieces, any_loop, dedup_count


def _apply_post_stitch_cleanup(
    stitched: str,
    pass1_md: str,
    *,
    layout_blocks: Sequence[PPDocLayoutV4Block] | None,
    apply_pathb: bool,
    enable_p7_zero_table_flatten: bool,
    enable_short_line_consolidation: bool,
    consolidate_fn: Callable[[str], tuple[str, int]] | None,
) -> tuple[str, int, int]:
    out = stitched
    pp_blocks_list = list(layout_blocks) if layout_blocks is not None else None
    rejoined, rejoin_info = rejoin_prose_markdown(out, pp_blocks=pp_blocks_list)
    if rejoin_info.get("changed"):
        lock_ok, _ = verify_v150_markdown_locks(out, rejoined, lock_tables=True, lock_formulas=True, lock_prose=False)
        if lock_ok:
            out = rejoined
    if apply_pathb:
        out, _ = apply_pathb_hygiene(out)

    p7_flattened = 0
    n_pp_tbl = sum(1 for b in (layout_blocks or ()) if b.category == "table" and b.confidence >= 0.45)
    n_pass1_tbl = len(TABLE_RE.findall(pass1_md))
    n_cur_tbl = len(TABLE_RE.findall(out))
    if enable_p7_zero_table_flatten and n_pp_tbl == 0 and n_pass1_tbl == 0 and n_cur_tbl > 0:
        out = TABLE_RE.sub(_flatten_table_compact, out)
        p7_flattened = n_cur_tbl

    short_lines_merged = 0
    if enable_short_line_consolidation:
        if consolidate_fn is None:
            from uzhi_ocr_luma.adaptive_hybrid_1p5 import consolidate_short_line_blocks

            consolidate_fn = consolidate_short_line_blocks
        comp_md, n_rem = consolidate_fn(out)
        if n_rem > 0:
            lock_ok, _ = verify_v150_markdown_locks(out, comp_md, lock_tables=True, lock_formulas=True, lock_prose=False)
            if lock_ok:
                out = comp_md
                short_lines_merged = int(n_rem)
    return out, p7_flattened, short_lines_merged


def stitch_strip_markdowns(
    strip_outputs: Sequence[str],
    pass1_md: str,
    *,
    layout_blocks: Sequence[PPDocLayoutV4Block] | None = None,
    failed_strips: int = 0,
    min_nonws_retention: float = 0.85,
    min_table_retention: float = 0.75,
    apply_pathb: bool = False,
    enable_p7_zero_table_flatten: bool = True,
    enable_short_line_consolidation: bool = True,
    consolidate_fn: Callable[[str], tuple[str, int]] | None = None,
) -> tuple[str, bool, str, dict[str, Any]]:
    """Stitch strip outputs in reading order with P7 compact flatten & anti-regression fallback."""
    pass1_nonws = len(re.sub(r"\s+", "", pass1_md or ""))
    pass1_ntbl = len(TABLE_RE.findall(pass1_md or ""))
    base_stats: dict[str, Any] = {
        "failed_strips": int(failed_strips),
        "pass1_nonws": pass1_nonws,
        "pass1_ntbl": pass1_ntbl,
        "stitched_nonws": 0,
        "stitched_ntbl": 0,
        "boundary_dedups": 0,
        "p7_flattened_tables": 0,
        "short_lines_merged": 0,
    }
    if failed_strips > 0 or not strip_outputs:
        return pass1_md, False, "fallback_strip_failure", base_stats

    pieces, any_loop, dedup_count = _clean_strip_pieces(strip_outputs)
    base_stats["boundary_dedups"] = dedup_count
    if any_loop:
        return pass1_md, False, "fallback_repetition_loop", base_stats
    if not pieces:
        return pass1_md, False, "fallback_empty_output", base_stats

    stitched = "\n\n".join(pieces).strip()
    stitched, p7_flattened, short_lines_merged = _apply_post_stitch_cleanup(
        stitched,
        pass1_md,
        layout_blocks=layout_blocks,
        apply_pathb=apply_pathb,
        enable_p7_zero_table_flatten=enable_p7_zero_table_flatten,
        enable_short_line_consolidation=enable_short_line_consolidation,
        consolidate_fn=consolidate_fn,
    )
    st_nonws = len(re.sub(r"\s+", "", stitched))
    st_ntbl = len(TABLE_RE.findall(stitched))
    base_stats.update(
        {
            "stitched_nonws": st_nonws,
            "stitched_ntbl": st_ntbl,
            "p7_flattened_tables": p7_flattened,
            "short_lines_merged": short_lines_merged,
        }
    )

    if pass1_nonws > 0 and st_nonws < int(min_nonws_retention * pass1_nonws):
        return pass1_md, False, "fallback_char_collapse", base_stats
    if pass1_ntbl > 0 and st_ntbl < max(1, int(min_table_retention * pass1_ntbl)):
        return pass1_md, False, "fallback_table_drop", base_stats
    return stitched, True, "accepted", base_stats


__all__ = [
    "CHROME_CATS",
    "DEFAULT_P2_MAX_MATH_DOLLARS",
    "DEFAULT_P2_MIN_BODY_BLOCKS",
    "DEFAULT_P2_MIN_CHARS",
    "DEFAULT_P2_MIN_STRIPS",
    "NONTEXT_VISUAL_CATS",
    "READABLE_CATS",
    "SemanticStrip",
    "build_broadsheet_strips",
    "dedup_readable_blocks",
    "render_masked_strip_image",
    "should_trigger_broadsheet_strips",
    "stitch_strip_markdowns",
]
