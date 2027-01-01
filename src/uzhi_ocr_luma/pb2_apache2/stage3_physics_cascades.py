"""Unified Stage 3 Pure-Physics Inference Cascades for `clean_apache2_parser` (100% Apache-2.0).

Consolidates all verified single-weight `Uzhi-OCR-Luma 0.85B` test-time compute cascades:
  1. Charts Cascade (`run_stage3_charts_cascade`):
     - G1: Non-bleeding vector-frame & visual-grid multi-panel sub-cropping + shared legend stitching
     - G2: Precision sibling-chart shared-legend stitching (with chromatic vector guard)
     - G3: Unprobed vector-axis image/table chart promotion + zero-view padded rescue
     - G4: Clean expanded 450-DPI crop rescue for broken/collapsed `mpts == 0` charts
     - VG: Pure-Apache-2.0 PDF legend/vector-guided completion (`vg_leg` / `vg_vec`, Track 2 only)
  2. Tables Cascade (`run_stage3_tables_cascade`):
     - Zero-bleed Voronoi sibling-clamped `[ISO-32000 PDF TABLE GROUNDING]` refinement (Track 2)
       with Conservation Laws 1-6 selector (`select_digital_table_v2`)
     - Scanned/garbled 420-DPI Best-of-3 consensus (`select_scanned_table_v2`, Track 1 & Track 2)
     - Misclassified tabular `cat=text` block promotion & uncovered dense numeric band rescue (Track 2)
  3. Text & Formatting Cascade (`run_stage3_text_fmt_cascade`):
     - S1a: Pure-OpenCV colored mid-line strikethrough segment cropper + zero-text-risk `~~` projection
     - S1b: Pure-OpenCV tight 0.115-height 360-DPI zoomed visual redline strips + `~~`/`<u>` projection
     - S2a: Scanned anti-truncation 2-band / 3-band / 2-column / CLAHE rescue
     - S2b/S2c: Skewed/dense scan deskew + weighted token-level ROVER
     - S3: Born-digital low-recall 2-band / 3-band rescue verified by Unicode PDF word recall

Strict guarantees:
  - 100% pure document physics (pypdfium2 IR, Pillow, NumPy, OpenCV).
  - ZERO AGPL dependencies, ZERO subset/filename routing, ZERO hardcoded sample IDs.
  - Cleanly separable between Track 1 (`allow_pdf_ir=False`) and Track 2 (`allow_pdf_ir=True`).
"""

from __future__ import annotations

import copy
import difflib
import re
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from .dualmode_prompts import DEFAULT_TABLE_CROP_PROMPT
from .pdf_page_ir import PdfPageIR, extract_pdf_page_ir, render_pdf_page_rgb
from .vector_chart_context_a2 import _extract_legend_color_map_ir, extract_pdf_chart_vector_context_v2_ir
from .vector_chart_engine import _box_contains_center, _detect_dual_axes_norm, score_chart_vector_lock_detailed
from .vector_table_engine import (
    audit_table_physical_a2,
    extract_pdf_table_grounding_a2,
    repair_table_colspans_pdf_geom,
)
from .vector_text_layout_engine import compute_unicode_word_recall
from .vision_refiners import (
    sanitize_table_html_no_th,
    split_tall_table_bands,
    stitch_banded_table_htmls,
)
from .visual_ruler_a2 import needs_legend_expanded_crop

if TYPE_CHECKING:
    from .single_weight_client import SingleWeightVllmParser

try:
    import cv2  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional OpenCV runtime
    cv2 = None

_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
_TOK_RE = re.compile(r"[0-9A-Za-z\u00C0-\u024F\u4E00-\u9FFF]+")
_TAG_RE = re.compile(r"<[^>]+>")
_NUM_TOK_RE = re.compile(r"^-?[\$\€\£]?\(?\d[\d,]*(?:\.\d+)?%?(?:pt|px|mm|cm|kg|lb|%)?\)?$", re.IGNORECASE)
_DIGIT_RE = re.compile(r"\d")
_GEN_PANEL_RE = re.compile(r"^(?:panel|chart|graph|figure|fig\.?|subplot)\s*\d+$", re.IGNORECASE)
_NOISE_LEG_PREFIXES = ("note", "source", "figure ", "fig.", "table ", "chart ", "http", "www.")

_WS_TOK_RE = re.compile(r"(\S+|\s+)")
_MD_PRE_RE = re.compile(r"""^(?:[*_~`\[\(\{"'“‘«]|<(?:u|s|del|sub|sup)(?:\s[^>]*)?>)+""")
_MD_SUF_RE = re.compile(r"""(?:[*_~`\]\)\}"'”’».,;:!?]|</(?:u|s|del|sub|sup)>)+$""")
_ST_SPAN_RE = re.compile(r"~~([^~\n]{2,400})~~")
_UL_SPAN_RE = re.compile(r"<u>([^<]{2,400})</u>", re.IGNORECASE)
_DEL_SPAN_RE = re.compile(r"<del>([^<]{2,400})</del>", re.IGNORECASE)
_FTOK_RE = re.compile(r"[A-Za-z0-9\u00C0-\u024F\u0370-\u05FF]+")

PROMPT_TIGHT_REDLINE_MD = (
    "Transcribe this zoomed document excerpt accurately in Markdown, preserving every word and visual redline markup.\n"
    "Rules:\n"
    "1. Wrap EVERY word or phrase that has a horizontal strike-through line crossing through it "
    "(red, blue, or black line through the middle of the text) in ~~...~~.\n"
    "2. Wrap EVERY word or phrase that has a horizontal underline line directly beneath it "
    "(red, blue, or black line under the text) in <u>...</u>.\n"
    "3. Keep exact wording, numbers, and punctuation. Do NOT invent markup where no line exists. "
    "Output ONLY the Markdown transcription."
)

PROMPT_READ_SNIPPET = (
    "Inspect this zoomed single-line image crop closely. "
    "Does it contain text with a horizontal strike-through line crossing directly THROUGH the middle of the letters?\n"
    "- If YES: output ONLY 'STRIKE: ' followed by the exact words that are crossed out on one line.\n"
    "- If NO (normal text, underline below text, table border, or graphic with no line through the middle of letters): "
    "output ONLY 'NONE'."
)


def _bump(diag: dict[str, Any], key: str, delta: int = 1) -> None:
    diag[key] = int(diag.get(key, 0)) + delta


# =============================================================================
# SECTION A: STAGE 3 CHARTS CASCADE (G1 / G2 / G3 / G4 / VG)
# =============================================================================


def _detect_subpanels_visual_grid(
    crop_img: Image.Image,
    bbox_norm: tuple[float, float, float, float],
) -> list[tuple[float, float, float, float]]:
    """Pure-vision whitespace-gutter 2D small-multiple grid detector."""
    arr = np.asarray(crop_img.convert("L"), dtype=np.uint8)
    h, w = arr.shape
    if h < 240 or w < 240:
        return []
    ink = arr < 235
    row_dens = ink.mean(axis=1)
    col_dens = ink.mean(axis=0)

    def _find_bands(dens: np.ndarray, min_gap: int, min_band: int) -> list[tuple[int, int]]:
        is_blank = dens < 0.016
        n = len(dens)
        bands: list[tuple[int, int]] = []
        in_b = False
        b_start = 0
        blank_run = 0
        for i in range(n):
            if not is_blank[i]:
                if not in_b:
                    b_start = i
                    in_b = True
                blank_run = 0
            else:
                if in_b:
                    blank_run += 1
                    if blank_run >= min_gap:
                        b_end = i - blank_run + 1
                        if (b_end - b_start) >= min_band:
                            bands.append((b_start, b_end))
                        in_b = False
                        blank_run = 0
        if in_b:
            b_end = n - blank_run
            if (b_end - b_start) >= min_band:
                bands.append((b_start, b_end))
        return bands

    rbands = _find_bands(row_dens, min_gap=max(6, int(0.008 * h)), min_band=max(50, int(0.075 * h)))
    cbands = _find_bands(col_dens, min_gap=max(6, int(0.010 * w)), min_band=max(55, int(0.10 * w)))
    if len(rbands) >= 2:
        med_rh = sorted(b[1] - b[0] for b in rbands)[len(rbands) // 2]
        rbands = [b for b in rbands if (b[1] - b[0]) >= 0.52 * med_rh]
    if len(cbands) >= 2:
        med_cw = sorted(b[1] - b[0] for b in cbands)[len(cbands) // 2]
        cbands = [b for b in cbands if (b[1] - b[0]) >= 0.52 * med_cw]
    if not rbands:
        rbands = [(0, h)]
    if not cbands:
        cbands = [(0, w)]
    n_cells = len(rbands) * len(cbands)
    if not (2 <= n_cells <= 16) or (len(rbands) == 1 and len(cbands) == 1):
        return []
    if len(rbands) >= 2 and max(b[1] - b[0] for b in rbands) / max(1, min(b[1] - b[0] for b in rbands)) > 2.2:
        return []
    if len(cbands) >= 2 and max(b[1] - b[0] for b in cbands) / max(1, min(b[1] - b[0] for b in cbands)) > 2.2:
        return []
    bx0, by0, bx1, by1 = bbox_norm
    bw, bh = bx1 - bx0, by1 - by0
    out_boxes: list[tuple[float, float, float, float]] = []
    for r0, r1 in rbands:
        for c0, c1 in cbands:
            if float(ink[r0:r1, c0:c1].mean()) < 0.015:
                continue
            out_boxes.append((
                bx0 + (c0 / float(w)) * bw,
                by0 + (r0 / float(h)) * bh,
                bx0 + (c1 / float(w)) * bw,
                by0 + (r1 / float(h)) * bh,
            ))
    return out_boxes if len(out_boxes) >= 2 else []


def _find_page_shared_legend_with_labels_ir(
    ir: PdfPageIR | None,
    chart_bbox: tuple[float, float, float, float],
    all_chart_bboxes: list[tuple[float, float, float, float]],
) -> tuple[tuple[float, float, float, float], list[str]] | None:
    """Return `(legend_bbox, legend_labels)` for a multi-chart digital page."""
    from .single_weight_client import _extract_tight_legend_strip_in_band_ir

    if ir is None or not ir.is_digital_pdf or len(all_chart_bboxes) < 2:
        return None
    own_res = _extract_tight_legend_strip_in_band_ir(ir, chart_bbox)
    own_cnt = len(own_res[1]) if own_res is not None else 0
    ux0 = min(b[0] for b in all_chart_bboxes)
    uy0 = min(b[1] for b in all_chart_bboxes)
    ux1 = max(b[2] for b in all_chart_bboxes)
    uy1 = max(b[3] for b in all_chart_bboxes)
    cand_bands = [
        (max(0.0, ux0 - 15.0), max(0.0, uy0 - 10.0), min(1000.0, ux1 + 15.0), min(1000.0, uy0 + 55.0)),
        (max(0.0, ux0 - 15.0), max(0.0, uy0 - 80.0), min(1000.0, ux1 + 15.0), min(1000.0, uy0 + 35.0)),
        (max(0.0, ux0 - 15.0), max(0.0, uy1 - 45.0), min(1000.0, ux1 + 15.0), min(1000.0, uy1 + 80.0)),
    ]
    for ob in all_chart_bboxes:
        if ob == chart_bbox:
            continue
        cand_bands.append((ob[0], max(ob[1], ob[3] - 55.0), ob[2], ob[3] + 10.0))
        cand_bands.append((ob[0], ob[1] - 10.0, ob[2], min(ob[3], ob[1] + 55.0)))
    for band in cand_bands:
        res = _extract_tight_legend_strip_in_band_ir(ir, band)
        if res is not None and len(res[1]) >= 2:
            if own_cnt >= 2 and len(res[1]) < own_cnt + 2:
                continue
            return res
    return None


def _clean_legend_labels(lm: dict[str, tuple[float, float, float]]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw_k in lm:
        s = re.sub(r"\s+", " ", str(raw_k or "").strip())
        sl = s.lower()
        if not s or len(s) > 48 or len(s.split()) > 6:
            continue
        if any(sl.startswith(p) for p in _NOISE_LEG_PREFIXES):
            continue
        if sl not in seen:
            seen.add(sl)
            out.append(s)
    return out


def _append_chart_view(reg: dict[str, Any], view: dict[str, Any], tag: str) -> None:
    view_copy = dict(view)
    view_copy["_lens_tag"] = tag
    views = reg.get("chart_views")
    if not isinstance(views, list):
        views = []
        if isinstance(reg.get("chart_json"), dict):
            base_v = dict(reg["chart_json"])
            base_v.setdefault("_lens_tag", "lens0_base450")
            views.append(base_v)
        reg["chart_views"] = views
    views.append(view_copy)
    tags = reg.get("chart_view_tags")
    if not isinstance(tags, list):
        tags = [str(v.get("_lens_tag") or "lens0_base450") for v in views[:-1] if isinstance(v, dict)]
        reg["chart_view_tags"] = tags
    tags.append(tag)


def run_stage3_charts_cascade(
    parser: SingleWeightVllmParser,
    pdf_path: Path,
    page_index: int,
    regions: list[dict[str, Any]],
    path_ir: PdfPageIR | None,
    *,
    derot_cw: int = 0,
    allow_pdf_ir: bool = True,
    allow_dualmode: bool = True,
    diag: dict[str, Any] | None = None,
) -> int:
    """Run G1/G2/G3/G4 + pure-Apache-2.0 VG legend/vector completion cleanly on one page."""
    from .single_weight_client import (
        PROMPT_CHART_JSON,
        _chart_has_const_collapse,
        _chart_is_rep_loop,
        _compute_region_aware_expanded_bbox,
        _count_chart_scalars,
        _counter_bag_f1,
        _detect_subpanel_frames_norm_ir,
        _expand_subpanel_boxes_norm,
        _extract_chart_anchor_bags,
        _extract_panel_header_title_ir,
        _extract_pdf_chart_bags,
        _find_shared_legend_strip_ir,
        _flatten_leaf_numbers,
        _has_identical_sibling_subdicts,
        _has_inner_color_placeholder,
        _has_multi_chromatic_vectors_ir,
        _parse_chart_json,
        _stitch_legend_above_crop,
        chart_json_to_html_markdown,
        select_best_chart_view_a2,
    )

    if diag is None:
        diag = {}
    if pdf_path.suffix.lower() != ".pdf" or not regions:
        return 0

    ir = path_ir if (allow_pdf_ir and derot_cw == 0) else None
    all_chart_bbs = [
        (float(r["bbox"][0]), float(r["bbox"][1]), float(r["bbox"][2]), float(r["bbox"][3]))
        for r in regions
        if str(r.get("category") or "").lower() == "chart"
        and isinstance(r.get("bbox"), (list, tuple))
        and len(r["bbox"]) == 4
    ]

    # Precompute sibling max series schema for precision G2 triggering
    max_sibling_schema = 1
    for r in regions:
        if str(r.get("category") or "").lower() != "chart":
            continue
        vs = [v for v in (r.get("chart_views") or []) if isinstance(v, dict)]
        v0 = vs[0] if vs else (r.get("chart_json") if isinstance(r.get("chart_json"), dict) else None)
        if isinstance(v0, dict):
            vals = v0.get("values")
            if isinstance(vals, dict) and any(isinstance(x, dict) for x in vals.values()):
                ns = sum(1 for x in vals.values() if isinstance(x, dict))
                if ns > max_sibling_schema:
                    max_sibling_schema = ns

    added_total = 0

    for reg in regions:
        cat = str(reg.get("category") or "").lower()
        bb_raw = reg.get("bbox")
        if not isinstance(bb_raw, (list, tuple)) or len(bb_raw) != 4:
            continue
        bb = (float(bb_raw[0]), float(bb_raw[1]), float(bb_raw[2]), float(bb_raw[3]))
        area_frac = ((bb[2] - bb[0]) * (bb[3] - bb[1])) / 1e6

        # --- G3: Unprobed vector-axis image / collapsed-table chart promotion ---
        if cat == "image" and area_frac >= 0.025 and not reg.get("chart_json"):
            trigger_g3 = False
            if ir is not None and ir.is_digital_pdf:
                yl, yr, xa = _detect_dual_axes_norm(ir.words, ir, bb)
                c_words = [w for w in ir.words if _box_contains_center(bb, w.bbox, pad=12.0)]
                n_nums = sum(1 for w in c_words if any(c.isdigit() for c in w.text))
                has_chart_vecs = _has_multi_chromatic_vectors_ir(ir, bb) or (len(ir.rects) >= 4 or len(ir.polylines) >= 2)
                if ((yl or yr or xa) and has_chart_vecs) or (n_nums >= 6 and has_chart_vecs and len(all_chart_bbs) >= 1):
                    trigger_g3 = True
            elif len(all_chart_bbs) >= 1 and area_frac >= 0.05:
                trigger_g3 = True
            if trigger_g3:
                c_img = parser._render_crop_oriented(
                    pdf_path, bb, page_index, dpi=450.0, pad_frac=0.03, max_side=2100, derot_cw=derot_cw
                )
                try:
                    raw_g3, _ = parser._chat_image(c_img, PROMPT_CHART_JSON, max_tokens=4096, temperature=0.0)
                finally:
                    c_img.close()
                obj_g3 = _parse_chart_json(raw_g3)
                if isinstance(obj_g3, dict):
                    body_g3 = obj_g3.get("values") if isinstance(obj_g3.get("values"), dict) else obj_g3.get("panels")
                    nc_g3, nn_g3 = _count_chart_scalars(body_g3)
                    fm_g3 = _flatten_leaf_numbers(body_g3)
                    if nc_g3 >= 4 and nn_g3 >= 3 and not _chart_is_rep_loop(obj_g3, fm_g3):
                        obj_g3["_lens_tag"] = "g3_image_rescue450"
                        reg["category"] = "chart"
                        reg["chart_json"] = obj_g3
                        reg["chart_views"] = [dict(obj_g3)]
                        reg["chart_view_tags"] = ["g3_image_rescue450"]
                        reg["chart_markdown"] = chart_json_to_html_markdown(obj_g3)
                        added_total += 1
                        _bump(diag, "s3_charts_g3")
            continue

        if cat == "table" and area_frac >= 0.03 and ir is not None and ir.is_digital_pdf:
            content = str(reg.get("content") or "")
            # ONLY probe collapsed/near-empty tables (<=6 cells) that exhibit genuine chart axes & chromatic vectors!
            if content.count("<td") <= 6:
                yl, yr, xa = _detect_dual_axes_norm(ir.words, ir, bb)
                if (yl or yr or xa) and (_has_multi_chromatic_vectors_ir(ir, bb) or len(ir.polylines) >= 3):
                    c_img = parser._render_crop_oriented(
                        pdf_path, bb, page_index, dpi=450.0, pad_frac=0.03, max_side=2100, derot_cw=0
                    )
                    try:
                        raw_g3t, _ = parser._chat_image(c_img, PROMPT_CHART_JSON, max_tokens=4096, temperature=0.0)
                    finally:
                        c_img.close()
                    obj_g3t = _parse_chart_json(raw_g3t)
                    if isinstance(obj_g3t, dict):
                        body_t = (
                            obj_g3t.get("values") if isinstance(obj_g3t.get("values"), dict) else obj_g3t.get("panels")
                        )
                        nc_t, nn_t = _count_chart_scalars(body_t)
                        fm_t = _flatten_leaf_numbers(body_t)
                        if nc_t >= 4 and nn_t >= 3 and not _chart_is_rep_loop(obj_g3t, fm_t):
                            obj_g3t["_lens_tag"] = "g3_table_rescue450"
                            reg["category"] = "chart"
                            reg["chart_json"] = obj_g3t
                            reg["chart_views"] = [dict(obj_g3t)]
                            reg["chart_view_tags"] = ["g3_table_rescue450"]
                            reg["chart_markdown"] = chart_json_to_html_markdown(obj_g3t)
                            added_total += 1
                            _bump(diag, "s3_charts_g3")
            continue

        if cat != "chart":
            continue

        views = [v for v in (reg.get("chart_views") or []) if isinstance(v, dict)]
        if not views and isinstance(reg.get("chart_json"), dict):
            views = [reg["chart_json"]]

        # G3_zero_view: chart region failed to parse ANY valid view in Pass-2
        if not views:
            c_img = parser._render_crop_oriented(
                pdf_path, bb, page_index, dpi=450.0, pad_frac=0.14, max_side=2100, derot_cw=derot_cw
            )
            try:
                raw_z, _ = parser._chat_image(c_img, PROMPT_CHART_JSON, max_tokens=4096, temperature=0.0)
            finally:
                c_img.close()
            obj_z = _parse_chart_json(raw_z)
            if isinstance(obj_z, dict):
                body_z = obj_z.get("values") if isinstance(obj_z.get("values"), dict) else obj_z.get("panels")
                nc_z, nn_z = _count_chart_scalars(body_z)
                fm_z = _flatten_leaf_numbers(body_z)
                if nc_z >= 4 and nn_z >= 3 and not _chart_is_rep_loop(obj_z, fm_z):
                    obj_z["_lens_tag"] = "g3_zero_view_rescue450"
                    reg["chart_json"] = obj_z
                    reg["chart_views"] = [dict(obj_z)]
                    reg["chart_view_tags"] = ["g3_zero_view_rescue450"]
                    reg["chart_markdown"] = chart_json_to_html_markdown(obj_z)
                    added_total += 1
                    _bump(diag, "s3_charts_g3")
            continue

        # Evaluate current best view cleanly using pure-Apache-2.0 physics metrics
        chosen = select_best_chart_view_a2(views, bb, ir) if len(views) >= 2 else views[0]
        if not isinstance(chosen, dict):
            chosen = views[0]
        body = chosen.get("values") if isinstance(chosen.get("values"), dict) else chosen.get("panels")
        nc, _ = _count_chart_scalars(body)
        if ir is not None and ir.is_digital_pdf:
            _, mpts, _, _, _, _ = score_chart_vector_lock_detailed(chosen, bb, ir)
            m_ratio = mpts / float(max(1, nc))
            _, p_nums = _extract_pdf_chart_bags(ir, bb)
            _, cn = _extract_chart_anchor_bags(chosen)
            nf1 = _counter_bag_f1(cn, p_nums) if sum(p_nums.values()) >= 5 else 0.0
        else:
            mpts, m_ratio, nf1 = 0, 0.0, 0.0

        # --- VG: Pure-Apache-2.0 Legend / Vector-Guided Completion (Track 2 ONLY!) ---
        if allow_dualmode and ir is not None and ir.is_digital_pdf and derot_cw == 0:
            try:
                ex_bb = (
                    max(0.0, bb[0] - 45.0),
                    max(0.0, bb[1] - 85.0),
                    min(1000.0, bb[2] + 45.0),
                    min(1000.0, bb[3] + 85.0),
                )
                lmap = _extract_legend_color_map_ir(ir, ex_bb)
                leg_labels = _clean_legend_labels(lmap)
                vals_c = chosen.get("values") if isinstance(chosen.get("values"), dict) else {}
                cur_n_ser = (
                    sum(1 for v in vals_c.values() if isinstance(v, dict))
                    if any(isinstance(v, dict) for v in vals_c.values())
                    else (1 if vals_c else 0)
                )
                if len(leg_labels) >= 2 and (cur_n_ser < len(leg_labels) or (m_ratio < 0.55 and nf1 < 0.65)):
                    vg_img = parser._render_crop_oriented(
                        pdf_path, ex_bb, page_index, dpi=420.0, pad_frac=0.01, max_side=2400, derot_cw=0
                    )
                    try:
                        leg_str = ", ".join(f'"{lbl}"' for lbl in leg_labels[:12])
                        vg_leg_prompt = (
                            f"{PROMPT_CHART_JSON}\n\n"
                            "Legend series detected from PDF vector text (verify visually and include ALL visible series "
                            "and every x-axis category completely without omitting any series): "
                            f"[{leg_str}]"
                        )
                        raw_vgl, _ = parser._chat_image(vg_img, vg_leg_prompt, max_tokens=4096, temperature=0.0)
                        obj_vgl = _parse_chart_json(raw_vgl)
                        if isinstance(obj_vgl, dict) and _count_chart_scalars(
                            obj_vgl.get("values") or obj_vgl.get("panels")
                        )[1] >= 2:
                            _append_chart_view(reg, obj_vgl, "vg_leg")
                            added_total += 1
                            _bump(diag, "s3_charts_vg")

                        vctx_res = extract_pdf_chart_vector_context_v2_ir(ir, bb)
                        vctx = vctx_res[0] if isinstance(vctx_res, tuple) else vctx_res
                        if vctx:
                            vg_vec_prompt = (
                                f"{vg_leg_prompt}\n\n"
                                "Reference ISO-32000 PDF vector axis/series measurements "
                                "(use ONLY real printed series & category names, NEVER hex codes):\n"
                                f"{str(vctx)[:2400]}"
                            )
                            raw_vgv, _ = parser._chat_image(vg_img, vg_vec_prompt, max_tokens=4096, temperature=0.0)
                            obj_vgv = _parse_chart_json(raw_vgv)
                            if isinstance(obj_vgv, dict) and _count_chart_scalars(
                                obj_vgv.get("values") or obj_vgv.get("panels")
                            )[1] >= 2:
                                _append_chart_view(reg, obj_vgv, "vg_vec")
                                added_total += 1
                                _bump(diag, "s3_charts_vg")
                    finally:
                        vg_img.close()
            except Exception:
                pass

        # --- G1: Multi-panel / Small-multiple Sub-Cropper + Shared Legend Stitching ---
        meth = "none"
        frames: list[tuple[float, float, float, float]] = []
        if ir is not None and ir.is_digital_pdf and derot_cw == 0:
            try:
                meth, frames = _detect_subpanel_frames_norm_ir(ir, bb)
            except Exception:
                meth, frames = "none", []
        if (
            not frames
            and (ir is None or not ir.is_digital_pdf or (len(ir.rects) <= 2 and len(ir.h_lines) <= 2))
            and area_frac >= 0.16
            and m_ratio < 0.30
            and nf1 < 0.50
        ):
            try:
                tmp_img = parser._render_crop_oriented(
                    pdf_path, bb, page_index, dpi=220.0, pad_frac=0.01, max_side=1200, derot_cw=derot_cw
                )
                try:
                    v_frames = _detect_subpanels_visual_grid(tmp_img, bb)
                finally:
                    tmp_img.close()
                if len(v_frames) >= 2:
                    meth, frames = "visual_grid", v_frames
            except Exception:
                pass

        g1_ran = False
        if len(frames) >= 2:
            is_already_good_mp = (
                isinstance(chosen.get("panels"), dict)
                and len(chosen["panels"]) >= len(frames)
                and all(not _GEN_PANEL_RE.match(str(k).strip()) for k in chosen["panels"])
                and (m_ratio >= 0.45 or nf1 >= 0.55)
            )
            if not is_already_good_mp and m_ratio < 0.70 and nf1 < 0.65:
                g1_ran = True
                crop_boxes = _expand_subpanel_boxes_norm(frames, bb) if meth != "visual_grid" else frames
                sleg_bb = (
                    _find_shared_legend_strip_ir(ir, bb, frames, is_subpanel_grid=True)
                    if (ir is not None and ir.is_digital_pdf and derot_cw == 0)
                    else None
                )
                sleg_img = (
                    parser._render_crop_oriented(
                        pdf_path, sleg_bb, page_index, dpi=380.0, pad_frac=0.02, max_side=1400, derot_cw=0
                    )
                    if sleg_bb is not None
                    else None
                )
                panels_out: dict[str, Any] = {}
                pbbs_out: dict[str, list[float]] = {}
                used_pn: dict[str, int] = {}
                try:
                    for pi, (fr, cb) in enumerate(zip(frames, crop_boxes, strict=True)):
                        p_img = parser._render_crop_oriented(
                            pdf_path, cb, page_index, dpi=450.0, pad_frac=0.015, max_side=1800, derot_cw=derot_cw
                        )
                        try:
                            send_p = _stitch_legend_above_crop(sleg_img, p_img) if sleg_img is not None else p_img
                            try:
                                praw, _ = parser._chat_image(send_p, PROMPT_CHART_JSON, max_tokens=2800, temperature=0.0)
                            finally:
                                if send_p is not p_img:
                                    send_p.close()
                        finally:
                            p_img.close()
                        pobj = _parse_chart_json(praw)
                        if not isinstance(pobj, dict):
                            continue
                        pv = pobj.get("values") if isinstance(pobj.get("values"), dict) and pobj["values"] else None
                        if pv is None and isinstance(pobj.get("panels"), dict) and len(pobj["panels"]) == 1:
                            only_p = next(iter(pobj["panels"].values()))
                            pv = (
                                only_p.get("values")
                                if isinstance(only_p, dict) and isinstance(only_p.get("values"), dict)
                                else only_p
                            )
                        if not isinstance(pv, dict) or _count_chart_scalars(pv)[1] < 2:
                            continue
                        hdr = (
                            _extract_panel_header_title_ir(ir, fr, cb)
                            if (ir is not None and ir.is_digital_pdf and derot_cw == 0)
                            else None
                        )
                        vt = str(pobj.get("title") or "").strip()
                        parent_t_low = str(chosen.get("title") or "").strip().lower()
                        vt_is_parent_dup = bool(
                            parent_t_low
                            and len(parent_t_low) >= 12
                            and (vt.lower() == parent_t_low or parent_t_low[:28] in vt.lower())
                        )
                        vt_ok = (
                            bool(vt)
                            and vt.lower() not in ("none", "null", "n/a")
                            and not _GEN_PANEL_RE.match(vt)
                            and not vt_is_parent_dup
                        )
                        pn = (
                            hdr
                            if (hdr and (not vt_ok or len(vt) > 52))
                            else (vt if vt_ok else (hdr or f"Panel {pi + 1}"))
                        )
                        if pn in used_pn:
                            used_pn[pn] += 1
                            pn = f"{pn} ({used_pn[pn]})"
                        else:
                            used_pn[pn] = 1
                        panels_out[pn] = {"values": pv}
                        pbbs_out[pn] = [
                            round(max(0.0, fr[0] - 24.0), 2),
                            round(max(0.0, fr[1] - 12.0), 2),
                            round(min(1000.0, fr[2] + 5.0), 2),
                            round(min(1000.0, fr[3] + 16.0), 2),
                        ]
                finally:
                    if sleg_img is not None:
                        sleg_img.close()
                if len(panels_out) >= 2:
                    pt_p = "None" if len(panels_out) >= 4 else str(chosen.get("title") or "None")
                    mp_view = {
                        "title": pt_p,
                        "source": str(chosen.get("source") or "None"),
                        "x_title": "None",
                        "y_title": "None",
                        "panels": panels_out,
                        "_panel_bboxes": pbbs_out,
                    }
                    _append_chart_view(reg, mp_view, f"g1_subpanel_{meth}")
                    added_total += 1
                    _bump(diag, "s3_charts_g1")
        if g1_ran:
            continue

        # --- G2: Precision Sibling-Chart Shared-Legend Stitching (Track 2 digital) ---
        if ir is not None and ir.is_digital_pdf and derot_cw == 0 and len(all_chart_bbs) >= 2 and nf1 < 0.65:
            vals_pre = chosen.get("values") if isinstance(chosen.get("values"), dict) else {}
            cur_keys_pre = {str(k).strip().lower() for k in vals_pre}
            n_sch_pre = (
                sum(1 for v in vals_pre.values() if isinstance(v, dict))
                if any(isinstance(v, dict) for v in vals_pre.values())
                else (1 if vals_pre else 0)
            )
            missing_series_sib = (
                ("" in cur_keys_pre)
                or (n_sch_pre <= 1 and max_sibling_schema >= 2)
                or _has_inner_color_placeholder(chosen)
                or needs_legend_expanded_crop(chosen)
            )
            leg_res = _find_page_shared_legend_with_labels_ir(ir, bb, all_chart_bbs)
            if leg_res is not None:
                leg_bb, leg_labels = leg_res
                has_multi_cols = _has_multi_chromatic_vectors_ir(ir, bb) or (len(ir.rects) + len(ir.polylines) < 4)
                leg_toks = {
                    t.lower().strip(".,:;()")
                    for lbl in leg_labels
                    for t in lbl.split()
                    if len(t.strip(".,:;()")) >= 3
                }
                key_toks = {
                    t.lower().strip(".,:;()")
                    for k in cur_keys_pre
                    for t in k.split()
                    if len(t.strip(".,:;()")) >= 3
                }
                leg_overlap = (len(leg_toks & key_toks) / float(len(leg_toks))) if leg_toks else 1.0
                needs_leg = has_multi_cols and (
                    missing_series_sib
                    or (leg_overlap == 0.0 and len(leg_toks) >= 2)
                    or (mpts == 0 and m_ratio < 0.55 and leg_overlap < 0.45)
                )
                if needs_leg:
                    c_img = parser._render_crop_oriented(
                        pdf_path, bb, page_index, dpi=450.0, pad_frac=0.03, max_side=2000, derot_cw=0
                    )
                    l_img = parser._render_crop_oriented(
                        pdf_path, leg_bb, page_index, dpi=380.0, pad_frac=0.02, max_side=1600, derot_cw=0
                    )
                    try:
                        stitched = _stitch_legend_above_crop(l_img, c_img)
                        try:
                            raw_g2, _ = parser._chat_image(stitched, PROMPT_CHART_JSON, max_tokens=4096, temperature=0.0)
                        finally:
                            stitched.close()
                    finally:
                        c_img.close()
                        l_img.close()
                    obj_g2 = _parse_chart_json(raw_g2)
                    if isinstance(obj_g2, dict) and _count_chart_scalars(
                        obj_g2.get("values") or obj_g2.get("panels")
                    )[1] >= 2:
                        _append_chart_view(reg, obj_g2, "g2_shared_legend450")
                        added_total += 1
                        _bump(diag, "s3_charts_g2")

        # --- G4: Clean Expanded 450-DPI Crop for Broken/Collapsed `mpts == 0` Charts ---
        if mpts == 0 and nf1 < 0.35:
            fm = _flatten_leaf_numbers(body)
            is_broken = (
                _chart_has_const_collapse(chosen, fm)
                or _has_identical_sibling_subdicts(body)
                or _chart_is_rep_loop(chosen, fm)
                or _has_inner_color_placeholder(chosen)
                or needs_legend_expanded_crop(chosen)
                or (nc <= 8 and area_frac >= 0.08)
            )
            if is_broken:
                exp_bb = _compute_region_aware_expanded_bbox(bb, regions)
                e_img = parser._render_crop_oriented(
                    pdf_path, exp_bb, page_index, dpi=450.0, pad_frac=0.03, max_side=2100, derot_cw=derot_cw
                )
                try:
                    raw_g4, _ = parser._chat_image(e_img, PROMPT_CHART_JSON, max_tokens=4096, temperature=0.0)
                finally:
                    e_img.close()
                obj_g4 = _parse_chart_json(raw_g4)
                if isinstance(obj_g4, dict) and _count_chart_scalars(
                    obj_g4.get("values") or obj_g4.get("panels")
                )[1] >= 2:
                    _append_chart_view(reg, obj_g4, "g4_clean_exp450")
                    added_total += 1
                    _bump(diag, "s3_charts_g4")

    return added_total


# =============================================================================
# SECTION B: STAGE 3 TABLES CASCADE (ZERO-BLEED + CONSERVATION LAWS 1-6 + SCAN BO3)
# =============================================================================


def clamp_bbox_against_siblings(
    bb: tuple[float, float, float, float],
    sibling_bbs: list[tuple[float, float, float, float]],
    *,
    pad_x: float = 10.0,
    pad_y: float = 10.0,
) -> tuple[float, float, float, float]:
    """Expand bbox by `(pad_x, pad_y)` while NEVER crossing Voronoi midpoint into any sibling box."""
    x0, y0, x1, y1 = bb
    rx0 = max(0.0, x0 - pad_x)
    ry0 = max(0.0, y0 - pad_y)
    rx1 = min(1000.0, x1 + pad_x)
    ry1 = min(1000.0, y1 + pad_y)
    for ox0, oy0, ox1, oy1 in sibling_bbs:
        if min(x1, ox1) - max(x0, ox0) > 20.0:
            if oy1 <= y0 + 6.0:
                ry0 = max(ry0, min(y0, 0.5 * (oy1 + y0)))
            if oy0 >= y1 - 6.0:
                ry1 = min(ry1, max(y1, 0.5 * (y1 + oy0)))
        if min(y1, oy1) - max(y0, oy0) > 20.0:
            if ox1 <= x0 + 6.0:
                rx0 = max(rx0, min(x0, 0.5 * (ox1 + x0)))
            if ox0 >= x1 - 6.0:
                rx1 = min(rx1, max(x1, 0.5 * (x1 + ox0)))
    return (rx0, ry0, rx1, ry1)


def _extract_clean_table_html(raw: str) -> str:
    m = _TABLE_RE.findall(raw or "")
    if not m:
        return ""
    joined = "\n\n".join(m)
    return sanitize_table_html_no_th(joined) or joined


def _tok_counter(html_s: str) -> Counter[str]:
    return Counter(t.lower() for t in _TOK_RE.findall(_TAG_RE.sub(" ", html_s or "")))


def _tok_f1(ca: Counter[str], cb: Counter[str]) -> float:
    sa, sb = sum(ca.values()), sum(cb.values())
    if sa == 0 or sb == 0:
        return 0.0
    return 2.0 * sum((ca & cb).values()) / float(sa + sb)


def _repaired_table_html(html_s: str, bbox: list[float], ir: PdfPageIR | None, derot_cw: int) -> str:
    tmp = [{"category": "table", "bbox": bbox, "content": html_s}]
    repair_table_colspans_pdf_geom(tmp, ir, derot_cw=derot_cw)
    return str(tmp[0]["content"])


def _make_pdfg_table_prompt(ctx: str) -> str:
    return (
        f"{DEFAULT_TABLE_CROP_PROMPT}\n\n"
        "Use the ISO-32000 PDF table grounding below when present to verify every row, column value, "
        "and verbatim cell text without skipping any column or row, while ALWAYS verifying exact multi-level "
        "header colspan/rowspan hierarchy and empty-cell alignment against the table image:\n"
        f"{ctx}"
    )


def select_digital_table_v2(
    cur_h: str,
    cands: dict[str, str],
    bbox: list[float],
    verify_bb: tuple[float, float, float, float],
    ir: PdfPageIR | None,
    derot_cw: int,
    inside: list[Any],
    *,
    min_nrec_gain: float = 0.04,
    min_score_gain: float = 0.025,
) -> tuple[str | None, str | None, str]:
    """Conservation Laws 1-6 digital table selector on strictly Voronoi-clamped verify_bb."""
    cur_rep = _repaired_table_html(cur_h, bbox, ir, derot_cw)
    ab = audit_table_physical_a2(cur_rep, inside, verify_bb)
    pdf_rows = max(1, int(ab.get("pdf_n_rows", 0)))
    cur_ntbl = cur_h.lower().count("<table")
    cur_toks = _tok_counter(cur_rep)
    cur_tok_tot = max(1, sum(cur_toks.values()))
    cur_has_hdr_rs = "rowspan=" in cur_h[:600].lower()

    best_k: str | None = None
    best_h: str | None = None
    best_sc = float(ab["score"])
    best_reason = ""

    for ck, ch in cands.items():
        if not ch or str(ch) == cur_h:
            continue
        ch_s = str(ch)
        if cur_ntbl == 1 and ch_s.lower().count("<table") != 1:
            continue
        ch_rep = _repaired_table_html(ch_s, bbox, ir, derot_cw)
        am = audit_table_physical_a2(ch_rep, inside, verify_bb)
        if not am["valid"]:
            continue
        if am["dup_rate"] > max(0.08, ab["dup_rate"] + 0.02):
            continue
        if am["n_rows"] > max(ab["n_rows"] + 8, int(1.35 * max(pdf_rows, ab["n_rows"]))):
            continue
        # Law 1: Row Conservation
        if ab["valid"] and ab["dup_rate"] <= 0.15 and ab["n_rows"] >= 5 and am["n_rows"] < int(0.90 * ab["n_rows"]):
            continue
        # Law 2 & Law 6: Recall & Column Conservation
        if ab["valid"]:
            if am["pdf_num_recall"] < ab["pdf_num_recall"] - 0.002:
                continue
            if am["modal_cols"] < ab["modal_cols"]:
                spacer_fix = (
                    ab["modal_cols"] <= 6
                    and am["modal_cols"] >= 3
                    and am["ragged_rate"] == 0.0
                    and am["header_x_align"] >= ab["header_x_align"] + 0.25
                    and am["pdf_num_recall"] >= ab["pdf_num_recall"]
                )
                if not spacer_fix:
                    continue
            if am["pdf_row_recall"] < ab["pdf_row_recall"] - 0.01:
                continue
            if am["pdf_word_recall"] < ab["pdf_word_recall"] - 0.02:
                continue
        # Law 3: Raggedness Conservation
        if ab["valid"] and am["ragged_rate"] > ab["ragged_rate"] + 0.02:
            if not (
                am["pdf_num_recall"] >= ab["pdf_num_recall"] + 0.12
                or am["pdf_row_recall"] >= ab["pdf_row_recall"] + 0.12
            ):
                continue
        # Law 4: Content Identity Conservation
        if ab["valid"] and ab["dup_rate"] <= 0.25 and cur_tok_tot >= 8:
            cand_toks = _tok_counter(ch_rep)
            cur_tok_rec = sum((cur_toks & cand_toks).values()) / float(cur_tok_tot)
            tok_f1 = _tok_f1(cur_toks, cand_toks)
            if cur_tok_rec < 0.78 or tok_f1 < 0.65:
                continue

        reason = ""
        if not ab["valid"]:
            reason = "invalid_rescue"
        elif ab["dup_rate"] >= 0.14 and am["dup_rate"] <= 0.05 and am["pdf_num_recall"] >= ab["pdf_num_recall"] - 0.01:
            reason = "loop_fix"
        elif (
            ab["pdf_tot_nums"] >= 15
            and am["pdf_num_recall"] >= 0.99
            and am["modal_cols"] > ab["modal_cols"]
            and ab["n_rows"] <= am["n_rows"] <= ab["n_rows"] + max(3, int(0.30 * ab["n_rows"]))
            and am["ragged_rate"] <= ab["ragged_rate"]
            and (
                (
                    am["pdf_num_recall"] >= ab["pdf_num_recall"] + 0.06
                    and am["score"] >= ab["score"] + 0.010
                    and (
                        cur_tok_tot < 8
                        or (sum((cur_toks & _tok_counter(ch_rep)).values()) / float(cur_tok_tot)) >= 0.90
                    )
                )
                or (
                    am["pdf_num_recall"] >= ab["pdf_num_recall"] + 0.025
                    and am["ragged_rate"] == 0.0
                    and am["score"] >= ab["score"] + 0.004
                    and (
                        cur_tok_tot < 8
                        or (sum((cur_toks & _tok_counter(ch_rep)).values()) / float(cur_tok_tot)) >= 0.92
                    )
                )
            )
        ):
            reason = "dropped_col_rescue"
        elif (
            ab["pdf_tot_nums"] >= 10
            and am["pdf_num_recall"] >= ab["pdf_num_recall"] + min_nrec_gain
            and am["score"] >= ab["score"] + 0.02
        ):
            reason = "nrec_up"
        elif (
            am["pdf_row_recall"] >= ab["pdf_row_recall"] + 0.06
            and am["n_rows"] >= ab["n_rows"] + 2
            and am["score"] >= ab["score"] + 0.025
        ):
            reason = "rrec_up"
        elif (
            ab["ragged_rate"] >= 0.06
            and am["ragged_rate"] <= ab["ragged_rate"] - 0.06
            and am["score"] >= ab["score"] + 0.02
            and am["modal_cols"] <= ab["modal_cols"] + 2
            and not (cur_has_hdr_rs and ("rowspan=" not in ch_s[:600].lower()) and ab["ragged_rate"] < 0.12)
        ):
            reason = "rag_fix"
        elif (
            (am["col_x_mono"] + am["col_x_tight"] + am["header_x_align"])
            >= (ab["col_x_mono"] + ab["col_x_tight"] + ab["header_x_align"]) + 0.30
            and am["score"] >= ab["score"] + 0.035
        ):
            reason = "col_align_up"

        req_gain = 0.004 if reason == "dropped_col_rescue" else min_score_gain
        if reason and (float(am["score"]) > best_sc + (0.0 if best_k else req_gain) or (not ab["valid"])):
            best_k, best_h, best_sc, best_reason = ck, ch_s, float(am["score"]), reason

    return best_k, best_h, best_reason


def select_scanned_table_v2(
    cur_h: str,
    cands: dict[str, str],
    bbox: list[float],
    *,
    mode: str = "consensus",
) -> tuple[str | None, str | None, str]:
    """Pure-vision 420-DPI Best-of-3 scanned table defect & super-majority consensus selector."""
    cur_rep = _repaired_table_html(cur_h, bbox, None, 0)
    ab = audit_table_physical_a2(cur_rep, None, None)
    cur_ntbl = cur_h.lower().count("<table")

    valid_crops = []
    for ck in ("crop400_t0", "crop400_t025", "crop400_t040"):
        ch = cands.get(ck)
        if not ch:
            continue
        if cur_ntbl == 1 and ch.lower().count("<table") != 1:
            continue
        ch_rep = _repaired_table_html(ch, bbox, None, 0)
        am = audit_table_physical_a2(ch_rep, None, None)
        if am["valid"] and am["dup_rate"] <= 0.08 and am["n_rows"] >= 3:
            valid_crops.append((ck, ch, am, _tok_counter(ch_rep)))
    if not valid_crops:
        return None, None, ""

    cur_toks = _tok_counter(cur_rep)

    if (not ab["valid"]) or ab["dup_rate"] > 0.10 or ab["ragged_rate"] >= 0.04:
        clean = [
            (ck, ch, am, tk)
            for ck, ch, am, tk in valid_crops
            if am["ragged_rate"] <= max(0.0, ab["ragged_rate"] - 0.04)
            and (
                not ab["valid"]
                or ab["dup_rate"] > 0.10
                or (am["n_rows"] >= ab["n_rows"] and am["modal_cols"] >= ab["modal_cols"] - 1)
            )
            and (not ab["valid"] or _tok_f1(cur_toks, tk) >= 0.70)
        ]
        if clean and (len(clean) >= 2 or any(c[0] == "crop400_t0" for c in clean) or not ab["valid"]):
            def _rank(item: tuple[str, str, dict[str, Any], Counter[str]]) -> tuple[bool, float, float, bool]:
                ck, _, am, tk = item
                sims = [_tok_f1(tk, o_tk) for o_ck, _, _, o_tk in valid_crops if o_ck != ck]
                msim = sum(sims) / len(sims) if sims else 0.0
                return (am["ragged_rate"] == 0.0, round(msim, 3), -float(am["ragged_rate"]), ck == "crop400_t0")

            clean.sort(key=_rank, reverse=True)
            return clean[0][0], clean[0][1], "scan_defect_fix"

    if mode == "defect_only":
        return None, None, ""

    zero_rag = [x for x in valid_crops if x[2]["ragged_rate"] == 0.0]
    if len(zero_rag) >= 2:
        by_shape: dict[tuple[int, int], list[tuple[str, str, dict[str, Any], Counter[str]]]] = {}
        for item in zero_rag:
            by_shape.setdefault((int(item[2]["n_rows"]), int(item[2]["modal_cols"])), []).append(item)
        best_shape, grp = max(by_shape.items(), key=lambda kv: len(kv[1]))
        if len(grp) >= 2:
            pair_sims = [
                _tok_f1(grp[i][3], grp[j][3]) for i in range(len(grp)) for j in range(i + 1, len(grp))
            ]
            min_pair = min(pair_sims) if pair_sims else 0.0
            cur_shape = (int(ab["n_rows"]), int(ab["modal_cols"]))
            cur_to_grp = sum(_tok_f1(cur_toks, item[3]) for item in grp) / float(len(grp))
            if min_pair >= 0.92 and cur_to_grp >= 0.70:
                if best_shape != cur_shape:
                    grew_rows = best_shape[0] > ab["n_rows"] and best_shape[1] >= ab["modal_cols"]
                    grew_cols = (
                        best_shape[0] >= ab["n_rows"]
                        and best_shape[1] > ab["modal_cols"]
                        and cur_to_grp < 0.96
                    )
                    if grew_rows or grew_cols:
                        grp.sort(key=lambda x: (x[0] == "crop400_t0", int(x[2]["n_nonempty"])), reverse=True)
                        return grp[0][0], grp[0][1], f"scan_shape({len(grp)}/3)"

    return None, None, ""


def run_stage3_tables_cascade(
    parser: SingleWeightVllmParser,
    pdf_path: Path,
    page_index: int,
    regions: list[dict[str, Any]],
    page_ir: PdfPageIR | None,
    *,
    derot_cw: int = 0,
    allow_pdf_ir: bool = True,
    allow_dualmode: bool = True,
    diag: dict[str, Any] | None = None,
) -> int:
    """Zero-bleed sibling-clamped Stage 3 Table-TTC (Track 3A/R2-A/R3-A, 3C scan Bo3, R2-B, R2-C)."""
    if diag is None:
        diag = {}
    if not regions:
        return 0

    path_ir = page_ir
    if allow_pdf_ir and pdf_path.suffix.lower() == ".pdf" and page_ir is not None and page_ir.is_digital_pdf:
        if not (page_ir.rects or page_ir.h_lines or page_ir.v_lines):
            try:
                path_ir = extract_pdf_page_ir(
                    pdf_path, page_index=page_index, extract_paths=True, extract_widgets=False
                )
            except Exception:
                path_ir = page_ir

    is_clean_dig = bool(
        allow_pdf_ir
        and allow_dualmode
        and path_ir is not None
        and path_ir.is_digital_pdf
        and path_ir.tounicode_clean
        and not path_ir.is_garbled_text
        and path_ir.words
    )

    refined = 0
    t_idxs = [
        i
        for i, r in enumerate(regions)
        if str(r.get("category") or "").lower() == "table"
        and "<table" in str(r.get("content") or "").lower()
        and isinstance(r.get("bbox"), list)
        and len(r["bbox"]) == 4
    ]
    all_t_bbs = {i: tuple(float(v) for v in regions[i]["bbox"]) for i in t_idxs}

    # --- 1. Existing table regions: Track 3A/R2-A/R3-A (digital) & Track 3C (scanned Bo3) ---
    budget = 0
    scan_budget = 0
    for idx in t_idxs:
        if budget >= 3:
            break
        reg = regions[idx]
        cur_h = str(reg.get("content") or "")
        if any(ch in cur_h for ch in ("☐", "☑", "☒")):
            continue
        bb = all_t_bbs[idx]
        sibs = [b for j, b in all_t_bbs.items() if j != idx]
        verify_bb = clamp_bbox_against_siblings(bb, sibs, pad_x=3.0, pad_y=3.0)
        crop_bb = clamp_bbox_against_siblings(bb, sibs, pad_x=10.0, pad_y=10.0)

        cur_rep = _repaired_table_html(cur_h, list(bb), path_ir if is_clean_dig else None, derot_cw)
        g_ver = (
            extract_pdf_table_grounding_a2(path_ir, verify_bb, pad_norm=0.0, derot_cw=derot_cw)
            if is_clean_dig and path_ir is not None
            else {"has_pdf_signal": False, "inside": []}
        )
        has_dig_sig = bool(is_clean_dig and g_ver.get("has_pdf_signal"))
        au = audit_table_physical_a2(
            cur_rep, g_ver["inside"] if has_dig_sig else None, verify_bb if has_dig_sig else None
        )

        if has_dig_sig and path_ir is not None:
            sev = 0.0
            if not au["valid"]:
                sev += 3.0
            if au["dup_rate"] > 0.08:
                sev += 2.2 * float(au["dup_rate"])
            if au["ragged_rate"] >= 0.05:
                sev += 2.5 * float(au["ragged_rate"])
            if au["pdf_tot_nums"] >= 8 and au["pdf_num_recall"] < 0.86:
                sev += 2.5 * (1.0 - float(au["pdf_num_recall"]))
            if au["pdf_row_recall"] < 0.82:
                sev += 2.0 * (1.0 - float(au["pdf_row_recall"]))
            if au["pdf_n_rows"] >= 8 and au["n_rows"] < int(0.75 * au["pdf_n_rows"]):
                sev += 1.5 * (1.0 - float(au["n_rows"]) / max(1, int(au["pdf_n_rows"])))
            if au["col_x_mono"] < 0.98:
                sev += 1.6 * (1.0 - float(au["col_x_mono"]))
            if au["col_x_tight"] < 0.72:
                sev += 1.4 * (1.0 - float(au["col_x_tight"]))
            if au["header_x_align"] < 0.68:
                sev += 1.6 * (1.0 - float(au["header_x_align"]))

            is_v2_trig = sev >= 0.22
            is_nearmiss_trig = (not is_v2_trig) and (
                au["pdf_tot_nums"] >= 15 and 0.65 <= au["pdf_num_recall"] < 0.94
            )
            if not (is_v2_trig or is_nearmiss_trig):
                continue

            budget += 1
            g_ctx = extract_pdf_table_grounding_a2(path_ir, crop_bb, pad_norm=0.0, derot_cw=derot_cw)
            render_bb = (
                (1000.0 - crop_bb[2], 1000.0 - crop_bb[3], 1000.0 - crop_bb[0], 1000.0 - crop_bb[1])
                if derot_cw == 180
                else crop_bb
            )
            crop = parser._render_crop_oriented(
                pdf_path, render_bb, page_index, dpi=400.0, pad_frac=0.0, max_side=2200, derot_cw=derot_cw
            )
            cands: dict[str, str] = {}
            try:
                prompt = _make_pdfg_table_prompt(str(g_ctx.get("context") or ""))
                est_mt = min(4096, max(1536, int(au.get("pdf_n_rows", 15)) * 130))
                r0, f0 = parser._chat_image(crop, prompt, max_tokens=est_mt, temperature=0.0, repetition_penalty=1.03)
                h0 = _extract_clean_table_html(r0)
                if h0:
                    cands["pdfg_t0"] = h0
                au0 = (
                    audit_table_physical_a2(h0, g_ver["inside"], verify_bb)
                    if h0
                    else {"valid": False, "ragged_rate": 1.0, "pdf_num_recall": 0.0, "pdf_row_recall": 0.0, "n_rows": 0}
                )
                need_t025 = (
                    is_v2_trig
                    and (
                        f0 == "length"
                        or (not au0["valid"])
                        or au0["ragged_rate"] > 0.06
                        or au0["pdf_num_recall"] < 0.85
                        or au0["pdf_row_recall"] < 0.80
                    )
                ) or (
                    (not is_v2_trig)
                    and au["pdf_num_recall"] < 0.94
                    and (
                        f0 == "length"
                        or (not au0["valid"])
                        or au0["pdf_num_recall"] < 0.96
                        or au0["ragged_rate"] > 0.02
                    )
                )
                if need_t025:
                    r1, _ = parser._chat_image(crop, prompt, max_tokens=est_mt, temperature=0.25, repetition_penalty=1.05)
                    h1 = _extract_clean_table_html(r1)
                    if h1:
                        cands["pdfg_t025"] = h1
                pdf_rows = int(au.get("pdf_n_rows", 0))
                if (
                    is_v2_trig
                    and crop.height >= 1400
                    and pdf_rows >= 35
                    and (f0 == "length" or au0["n_rows"] < int(0.80 * pdf_rows))
                ):
                    bands = split_tall_table_bands(crop)[:3]
                    if len(bands) >= 2:
                        b_htmls: list[str] = []
                        for bd in bands:
                            try:
                                br, _ = parser._chat_image(
                                    bd,
                                    DEFAULT_TABLE_CROP_PROMPT,
                                    max_tokens=6144,
                                    temperature=0.0,
                                    repetition_penalty=1.06,
                                )
                                b_htmls.append(br)
                            finally:
                                if bd is not crop:
                                    bd.close()
                        stitched = stitch_banded_table_htmls(b_htmls)
                        if stitched:
                            cands["band_stitch"] = sanitize_table_html_no_th(stitched) or stitched
            finally:
                crop.close()

            _bump(diag, "s3_tables_dig_tried")
            ck, ch, _ = select_digital_table_v2(
                cur_h, cands, list(bb), verify_bb, path_ir, derot_cw, g_ver["inside"]
            )
            if ck and ch:
                reg["content"] = ch
                refined += 1
                _bump(diag, "s3_tables_dig_accepted")

        elif (
            derot_cw == 0
            and (not has_dig_sig)
            and scan_budget < 2
            and ((not au["valid"]) or au["ragged_rate"] > 0.0 or au["dup_rate"] > 0.05 or au["has_complex_hdr"])
        ):
            # Track 3C: Scanned/garbled complex-header & defective 420-DPI Best-of-3 (works in Track 1 & Track 2!)
            budget += 1
            scan_budget += 1
            crop = parser._render_crop_oriented(
                pdf_path, crop_bb, page_index, dpi=420.0, pad_frac=0.0, max_side=2400, derot_cw=0
            )
            cands_s: dict[str, str] = {}
            try:
                sc_mt = min(4096, max(1536, int(au.get("n_rows", 15)) * 160))
                r0, _ = parser._chat_image(
                    crop, DEFAULT_TABLE_CROP_PROMPT, max_tokens=sc_mt, temperature=0.0, repetition_penalty=1.03
                )
                h0 = _extract_clean_table_html(r0)
                if h0:
                    cands_s["crop400_t0"] = h0
                r1, _ = parser._chat_image(
                    crop, DEFAULT_TABLE_CROP_PROMPT, max_tokens=sc_mt, temperature=0.25, repetition_penalty=1.05
                )
                h1 = _extract_clean_table_html(r1)
                if h1:
                    cands_s["crop400_t025"] = h1
                au0 = (
                    audit_table_physical_a2(h0, None, None)
                    if h0
                    else {"valid": False, "ragged_rate": 1.0, "n_rows": 0, "modal_cols": 0}
                )
                au1 = (
                    audit_table_physical_a2(h1, None, None)
                    if h1
                    else {"valid": False, "ragged_rate": 1.0, "n_rows": 0, "modal_cols": 0}
                )
                if (
                    (not au0["valid"])
                    or au0["ragged_rate"] > 0.0
                    or (au0["n_rows"], au0["modal_cols"]) != (au1["n_rows"], au1["modal_cols"])
                ):
                    r2, _ = parser._chat_image(
                        crop, DEFAULT_TABLE_CROP_PROMPT, max_tokens=sc_mt, temperature=0.40, repetition_penalty=1.06
                    )
                    h2 = _extract_clean_table_html(r2)
                    if h2:
                        cands_s["crop400_t040"] = h2
                if crop.height >= 1650 and not au0["valid"] and not au1["valid"]:
                    bands_s = split_tall_table_bands(crop)[:3]
                    if len(bands_s) >= 2:
                        b_hs: list[str] = []
                        for bd in bands_s:
                            try:
                                br, _ = parser._chat_image(
                                    bd,
                                    DEFAULT_TABLE_CROP_PROMPT,
                                    max_tokens=6144,
                                    temperature=0.0,
                                    repetition_penalty=1.06,
                                )
                                b_hs.append(br)
                            finally:
                                if bd is not crop:
                                    bd.close()
                        stitched_s = stitch_banded_table_htmls(b_hs)
                        if stitched_s:
                            cands_s["crop400_t0"] = sanitize_table_html_no_th(stitched_s) or stitched_s
            finally:
                crop.close()

            _bump(diag, "s3_tables_scan_tried")
            ck_s, ch_s, _ = select_scanned_table_v2(cur_h, cands_s, list(bb), mode="consensus")
            if ck_s and ch_s:
                reg["content"] = ch_s
                refined += 1
                _bump(diag, "s3_tables_scan_accepted")

    # --- 2. Track R2-B / R3-B: Misclassified tabular `cat=text` blocks (Track 2 digital) ---
    if is_clean_dig and path_ir is not None:
        cand_tx_idxs: list[int] = []
        for ri, rg in enumerate(regions):
            if str(rg.get("category") or "").lower() != "text":
                continue
            c = str(rg.get("content") or "")
            if "<table" in c.lower() or "|" in c:
                continue
            bb_r = rg.get("bbox")
            if not (isinstance(bb_r, list) and len(bb_r) == 4):
                continue
            lines = [ln.strip() for ln in c.splitlines() if ln.strip()]
            if len(lines) < 5:
                continue
            num_lines = 0
            for ln in lines:
                if len(ln) > 95:
                    continue
                toks = ln.split()
                n_num = sum(1 for t in toks if _NUM_TOK_RE.match(t.rstrip(",;:")))
                if n_num >= 2 and len(toks) <= 10:
                    num_lines += 1
            if num_lines >= 4 and (num_lines / len(lines)) >= 0.55:
                cand_tx_idxs.append(ri)

        if len(cand_tx_idxs) >= 2:
            all_bbs = {
                i: tuple(float(v) for v in r["bbox"])
                for i, r in enumerate(regions)
                if isinstance(r.get("bbox"), list) and len(r["bbox"]) == 4
            }
            for ri in cand_tx_idxs[:4]:
                bb = all_bbs[ri]
                sibs = [b for j, b in all_bbs.items() if j != ri]
                cbb = clamp_bbox_against_siblings(bb, sibs, pad_x=10.0, pad_y=8.0)
                vbb = clamp_bbox_against_siblings(bb, sibs, pad_x=3.0, pad_y=3.0)
                g_ver = extract_pdf_table_grounding_a2(path_ir, vbb, pad_norm=0.0, derot_cw=derot_cw)
                if not g_ver.get("has_pdf_signal"):
                    continue
                g_ctx = extract_pdf_table_grounding_a2(path_ir, cbb, pad_norm=0.0, derot_cw=derot_cw)
                crop = parser._render_crop_oriented(
                    pdf_path, cbb, page_index, dpi=400.0, pad_frac=0.0, max_side=2200, derot_cw=derot_cw
                )
                try:
                    raw_tx, _ = parser._chat_image(
                        crop,
                        _make_pdfg_table_prompt(str(g_ctx.get("context") or "")),
                        max_tokens=3072,
                        temperature=0.0,
                        repetition_penalty=1.03,
                    )
                finally:
                    crop.close()
                tx_h = _extract_clean_table_html(raw_tx)
                if "<table" in tx_h.lower():
                    au_tx = audit_table_physical_a2(tx_h, g_ver["inside"], vbb)
                    if (
                        au_tx["valid"]
                        and au_tx["n_rows"] >= 4
                        and au_tx["modal_cols"] >= 2
                        and au_tx["ragged_rate"] <= 0.20
                        and au_tx["dup_rate"] <= 0.15
                        and au_tx["pdf_num_recall"] >= 0.70
                    ):
                        regions[ri]["category"] = "table"
                        regions[ri]["content"] = tx_h
                        refined += 1
                        _bump(diag, "s3_tables_tx_promoted")

    # --- 3. Track R2-C: Uncovered dense numeric vertical band rescue (Track 2 digital) ---
    if is_clean_dig and path_ir is not None and derot_cw == 0:
        uncov = [
            w
            for w in path_ir.words
            if not any(
                isinstance(rg.get("bbox"), list)
                and len(rg["bbox"]) == 4
                and rg["bbox"][0] - 10.0 <= 0.5 * (w.bbox[0] + w.bbox[2]) <= rg["bbox"][2] + 10.0
                and rg["bbox"][1] - 10.0 <= 0.5 * (w.bbox[1] + w.bbox[3]) <= rg["bbox"][3] + 10.0
                for rg in regions
            )
        ]
        if len(uncov) >= 280:
            ux0 = min(w.bbox[0] for w in uncov)
            uy0 = min(w.bbox[1] for w in uncov)
            ux1 = max(w.bbox[2] for w in uncov)
            uy1 = max(w.bbox[3] for w in uncov)
            num_frac = sum(1 for w in uncov if _DIGIT_RE.search(w.text)) / float(len(uncov))
            if (ux1 - ux0) >= 150.0 and (uy1 - uy0) >= 100.0 and num_frac >= 0.45:
                ubb = [max(0.0, ux0 - 8.0), max(0.0, uy0 - 6.0), min(1000.0, ux1 + 8.0), min(1000.0, uy1 + 6.0)]
                if (ubb[3] - ubb[1]) > 260.0 or len(uncov) > 650:
                    mid = 0.5 * (ubb[1] + ubb[3])
                    sub_bbs = [
                        (ubb[0], ubb[1], ubb[2], min(ubb[3], mid + 12.0)),
                        (ubb[0], max(ubb[1], mid - 12.0), ubb[2], ubb[3]),
                    ]
                else:
                    sub_bbs = [(ubb[0], ubb[1], ubb[2], ubb[3])]
                b_htmls_ub: list[str] = []
                for sbb in sub_bbs:
                    g_s = extract_pdf_table_grounding_a2(path_ir, sbb, pad_norm=0.0, derot_cw=0)
                    crop_s = parser._render_crop_oriented(
                        pdf_path, sbb, page_index, dpi=360.0, pad_frac=0.0, max_side=2200, derot_cw=0
                    )
                    try:
                        raw_s, _ = parser._chat_image(
                            crop_s,
                            _make_pdfg_table_prompt(str(g_s.get("context") or "")),
                            max_tokens=6144,
                            temperature=0.0,
                            repetition_penalty=1.04,
                        )
                    finally:
                        crop_s.close()
                    ht_s = _extract_clean_table_html(raw_s)
                    if ht_s:
                        b_htmls_ub.append(ht_s)
                if len(b_htmls_ub) >= 2:
                    stitched_u = stitch_banded_table_htmls(b_htmls_ub)
                    ub_h = sanitize_table_html_no_th(stitched_u) or stitched_u if stitched_u else "\n\n".join(b_htmls_ub)
                elif len(b_htmls_ub) == 1:
                    ub_h = b_htmls_ub[0]
                else:
                    ub_h = ""
                if "<table" in ub_h.lower():
                    g_u = extract_pdf_table_grounding_a2(path_ir, tuple(ubb), pad_norm=0.0, derot_cw=0)
                    au_u = audit_table_physical_a2(ub_h, g_u["inside"] if g_u.get("has_pdf_signal") else None, tuple(ubb))
                    if (
                        au_u["valid"]
                        and au_u["n_rows"] >= 5
                        and au_u["modal_cols"] >= 3
                        and au_u["ragged_rate"] <= 0.10
                        and au_u["dup_rate"] <= 0.15
                        and au_u["pdf_num_recall"] >= 0.45
                        and au_u["pdf_row_recall"] >= 0.70
                    ):
                        for rg in regions:
                            if str(rg.get("category") or "").lower() != "table" or "<table" not in str(rg.get("content") or "").lower():
                                continue
                            rbb = rg.get("bbox")
                            if not (isinstance(rbb, list) and len(rbb) == 4):
                                continue
                            h_ov = max(0.0, min(rbb[2], ubb[2]) - max(rbb[0], ubb[0])) / max(
                                1.0, min(rbb[2] - rbb[0], ubb[2] - ubb[0])
                            )
                            gap_below = ubb[1] - rbb[3]
                            gap_above = rbb[1] - ubb[3]
                            if h_ov >= 0.65 and (-15.0 <= gap_below <= 35.0 or -15.0 <= gap_above <= 35.0):
                                au_adj = audit_table_physical_a2(str(rg["content"]), None, None)
                                if au_adj["n_rows"] >= 25 and abs(au_adj["modal_cols"] - au_u["modal_cols"]) <= 1:
                                    ub_trs = re.findall(r"<tr[^>]*>.*?</tr>", ub_h, re.S | re.I)
                                    adj_h = str(rg["content"])
                                    if -15.0 <= gap_below <= 35.0:
                                        rg["content"] = re.sub(
                                            r"</table>", "".join(ub_trs) + "</table>", adj_h, count=1, flags=re.I
                                        )
                                        rg["bbox"] = [min(rbb[0], ubb[0]), rbb[1], max(rbb[2], ubb[2]), max(rbb[3], ubb[3])]
                                    else:
                                        rg["content"] = re.sub(
                                            r"(<table[^>]*>)", r"\1" + "".join(ub_trs), adj_h, count=1, flags=re.I
                                        )
                                        rg["bbox"] = [min(rbb[0], ubb[0]), min(rbb[1], ubb[1]), max(rbb[2], ubb[2]), rbb[3]]
                                    refined += 1
                                    _bump(diag, "s3_tables_ub_stitched")
                                    break

    return refined


# =============================================================================
# SECTION C: STAGE 3 TEXT & FORMATTING CASCADE (S1a / S1b / S2a / S2b / S3)
# =============================================================================


def _split_md_tok(tok: str) -> tuple[str, str, str]:
    m1 = _MD_PRE_RE.match(tok)
    pre = m1.group(0) if m1 else ""
    rest = tok[len(pre) :]
    m2 = _MD_SUF_RE.search(rest)
    suf = m2.group(0) if m2 else ""
    core = rest[: len(rest) - len(suf)] if suf else rest
    return pre, core, suf


def _regs_to_text(regs: list[dict[str, Any]]) -> str:
    return "\n".join(str(r.get("content") or "") for r in (regs or []))


def _regs_to_plain_tokens(regs: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for r in regs or []:
        cat = str(r.get("category") or "").lower()
        if cat in ("image", "chart", "header_image", "footer_image", "seal"):
            continue
        c = str(r.get("content") or "")
        if not c or "<table" in c.lower():
            continue
        for pc in _WS_TOK_RE.findall(c):
            if pc.isspace():
                continue
            _, core, _ = _split_md_tok(pc)
            if core and any(ch.isalnum() for ch in core):
                out.append(core)
    return out


def _extract_redline_spans(text: str) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    st_out: list[tuple[str, str, str]] = []
    ul_out: list[tuple[str, str, str]] = []
    for rx, dest in ((_ST_SPAN_RE, st_out), (_DEL_SPAN_RE, st_out), (_UL_SPAN_RE, ul_out)):
        for m in rx.finditer(text):
            phr = re.sub(r"</?(?:u|del|s|b|i|strong|em)>|~~|\*\*", "", m.group(1)).strip()
            if len(phr) < 2 or not any(ch.isalnum() for ch in phr):
                continue
            pre_raw = re.sub(r"<[^>]+>|~~|\*\*", " ", text[max(0, m.start() - 60) : m.start()])
            nxt_raw = re.sub(r"<[^>]+>|~~|\*\*", " ", text[m.end() : min(len(text), m.end() + 60)])
            pctx = " ".join(pre_raw.split()[-3:])
            nctx = " ".join(nxt_raw.split()[:3])
            dest.append((phr, pctx, nctx))
    return st_out, ul_out


def _fuzzy_wrap_phrase_in_markdown(text: str, phrase: str, ot: str, ct: str) -> tuple[str, bool]:
    """Wrap matching substring of `text` in `ot..ct` without mutating any original character."""
    ptoks = [m.group(0).lower() for m in _FTOK_RE.finditer(phrase)]
    if len(ptoks) < 3:
        return text, False
    t_matches = list(_FTOK_RE.finditer(text))
    if len(t_matches) < len(ptoks):
        return text, False
    ttoks = [m.group(0).lower() for m in t_matches]
    n_p = len(ptoks)
    best_sc = 0.0
    best_span: tuple[int, int] | None = None
    for i in range(0, len(ttoks) - max(1, n_p - 1) + 1):
        first_ok = ttoks[i] == ptoks[0] or difflib.SequenceMatcher(None, ttoks[i], ptoks[0]).ratio() >= 0.72
        if not first_ok:
            continue
        for wlen in (n_p, n_p - 1, n_p + 1):
            j = i + wlen
            if j > len(ttoks) or wlen < 3:
                continue
            last_ok = ttoks[j - 1] == ptoks[-1] or difflib.SequenceMatcher(None, ttoks[j - 1], ptoks[-1]).ratio() >= 0.72
            if not last_ok:
                continue
            sc = difflib.SequenceMatcher(None, ttoks[i:j], ptoks, autojunk=False).ratio()
            if sc > best_sc:
                best_sc = sc
                best_span = (t_matches[i].start(), t_matches[j - 1].end())
    if best_span is None or best_sc < 0.78:
        return text, False
    s0, e0 = best_span
    sub = text[s0:e0]
    if ot.lower() in sub.lower() or ct.lower() in sub.lower() or "\n\n" in sub:
        return text, False
    pre_w = text[max(0, s0 - 6) : s0].lower()
    if ot.lower() in pre_w:
        return text, False
    if ot == "~~" and "\n" in sub:
        wrapped = "\n".join(f"~~{ln}~~" if ln.strip() else ln for ln in sub.splitlines())
    else:
        wrapped = f"{ot}{sub}{ct}"
    return text[:s0] + wrapped + text[e0:], True


def _split_bands_tight(
    raw_bands: list[tuple[float, float]], max_h: float = 0.115, ov: float = 0.025
) -> list[tuple[float, float]]:
    if not raw_bands:
        return []
    raw_bands.sort()
    merged: list[list[float]] = []
    for a, b in raw_bands:
        if merged and a <= merged[-1][1] + 0.015:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    strips: list[tuple[float, float]] = []
    for a, b in merged:
        if b - a <= max_h:
            mid = 0.5 * (a + b)
            ha = max(0.0, min(a, mid - 0.032))
            hb = min(1.0, max(b, mid + 0.032))
            strips.append((round(ha, 4), round(hb, 4)))
        else:
            cur = a
            step = max(0.05, max_h - ov)
            while cur < b - 0.01:
                end = min(1.0, min(b + 0.012, cur + max_h))
                strips.append((round(cur, 4), round(end, 4)))
                if end >= b:
                    break
                cur += step
    return strips[:12]


def _estimate_skew_deg(gray: np.ndarray) -> float:
    if cv2 is None:
        return 0.0
    h_px, w_px = gray.shape[:2]
    ink = (gray < 195).astype(np.uint8) * 255
    blur = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (18, 2)))
    edges = cv2.Canny(blur, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, threshold=70, minLineLength=max(70, w_px // 9), maxLineGap=15)
    angs: list[float] = []
    if lines is not None:
        for ln in lines.reshape(-1, 4):
            dx, dy = float(ln[2] - ln[0]), float(ln[3] - ln[1])
            if abs(dx) > 35:
                a = float(np.degrees(np.arctan2(dy, dx)))
                if -25.0 <= a <= 25.0:
                    angs.append(a)
    if len(angs) >= 8:
        med = float(np.median(angs))
        if abs(med) >= 1.2:
            return med
    small_w = 320
    scale = small_w / max(1, w_px)
    sm = cv2.resize(ink, (small_w, max(80, int(round(h_px * scale)))), interpolation=cv2.INTER_AREA)
    sm_bin = (sm > 64).astype(np.float32)
    best_a, best_var = 0.0, float(np.var(sm_bin.sum(axis=1)))
    sh, sw = sm_bin.shape[:2]
    center = (sw * 0.5, sh * 0.5)
    for a in (-12.0, -9.0, -6.0, -4.0, -2.5, -1.5, 1.5, 2.5, 4.0, 6.0, 9.0, 12.0):
        mat = cv2.getRotationMatrix2D(center, a, 1.0)
        rot = cv2.warpAffine(sm_bin, mat, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        v = float(np.var(rot.sum(axis=1)))
        if v > best_var * 1.12:
            best_var = v
            best_a = a
    if abs(best_a) >= 1.5:
        for da in (-1.0, -0.5, 0.5, 1.0):
            a = best_a + da
            mat = cv2.getRotationMatrix2D(center, a, 1.0)
            rot = cv2.warpAffine(sm_bin, mat, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
            v = float(np.var(rot.sum(axis=1)))
            if v > best_var:
                best_var = v
                best_a = a
        return float(best_a)
    return 0.0


def _deskew_pil(img: Image.Image, angle_deg: float) -> Image.Image:
    if cv2 is None:
        return img.copy()
    arr = np.asarray(img)
    h_px, w_px = arr.shape[:2]
    mat = cv2.getRotationMatrix2D((w_px / 2.0, h_px / 2.0), angle_deg, 1.0)
    rot = cv2.warpAffine(
        arr, mat, (w_px, h_px), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255)
    )
    return Image.fromarray(rot)


def _apply_clahe_pil(img: Image.Image) -> Image.Image:
    if cv2 is None:
        return img.copy()
    arr = np.asarray(img)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    cl = clahe.apply(l_ch)
    merged = cv2.cvtColor(cv2.merge((cl, a_ch, b_ch)), cv2.COLOR_LAB2RGB)
    return Image.fromarray(merged)


def _detect_clean_2col_gutter_x(page_img: Image.Image) -> float | None:
    arr = np.asarray(page_img.convert("L"))
    h_px, w_px = arr.shape[:2]
    if w_px < 200 or h_px < 200:
        return None
    mid = arr[int(h_px * 0.15) : int(h_px * 0.85), :]
    ink = (mid < 185).astype(np.float32)
    left_ink = float(ink[:, int(w_px * 0.06) : int(w_px * 0.44)].mean())
    right_ink = float(ink[:, int(w_px * 0.56) : int(w_px * 0.94)].mean())
    if left_ink < 0.015 or right_ink < 0.015:
        return None
    col_prof = ink.mean(axis=0)
    lo, hi = int(w_px * 0.44), int(w_px * 0.56)
    win = max(6, int(w_px * 0.010))
    best_x: float | None = None
    best_v = 1.0
    for x in range(lo, hi - win):
        v = float(col_prof[x : x + win].mean())
        if v < best_v:
            best_v = v
            best_x = (x + 0.5 * win) / float(w_px)
    if best_x is not None and best_v <= 0.004:
        return round(best_x, 4)
    return None


def _run_nband_structured(
    parser: SingleWeightVllmParser,
    page_img: Image.Image,
    n_bands: int,
    max_tokens: int = 8192,
) -> list[dict[str, Any]] | None:
    from .single_weight_client import (
        PROMPT_STRUCTURED_JSON,
        _has_repetition_loop,
        _merge_split_table_html,
        _parse_regions_json,
    )

    w_px, h_px = page_img.size
    if n_bands == 2:
        specs = [(0.0, 0.54, 0.0, 505.0), (0.46, 1.0, 505.0, 1001.0)]
    else:
        specs = [
            (0.0, 0.38, 0.0, 345.0),
            (0.31, 0.70, 345.0, 675.0),
            (0.63, 1.0, 675.0, 1001.0),
        ]
    merged: list[dict[str, Any]] = []
    for y_start, y_end, own_lo, own_hi in specs:
        crop = page_img.crop((0, int(round(h_px * y_start)), w_px, int(round(h_px * y_end))))
        try:
            raw, fin = parser._chat_image(crop, PROMPT_STRUCTURED_JSON, max_tokens=max_tokens)
            regs = _parse_regions_json(raw)
            if not regs or fin == "length" or _has_repetition_loop(raw):
                raw2, fin2 = parser._chat_image(
                    crop, PROMPT_STRUCTURED_JSON, max_tokens=max_tokens, repetition_penalty=1.08
                )
                regs2 = _parse_regions_json(raw2)
                if regs2 and fin2 != "length" and not _has_repetition_loop(raw2):
                    regs = regs2
        finally:
            crop.close()
        if not regs:
            return None
        span = y_end - y_start
        for r in regs:
            x0, by0, x1, by1 = r["bbox"]
            gy0 = round((y_start + (by0 / 1000.0) * span) * 1000.0, 2)
            gy1 = round((y_start + (by1 / 1000.0) * span) * 1000.0, 2)
            ymid = 0.5 * (gy0 + gy1)
            if not (own_lo <= ymid < own_hi):
                continue
            if (
                y_start > 0.0
                and r["category"] == "table"
                and merged
                and merged[-1]["category"] == "table"
                and "<table" in str(merged[-1].get("content") or "").lower()
                and "<table" in str(r.get("content") or "").lower()
            ):
                merged[-1]["content"] = _merge_split_table_html(str(merged[-1]["content"]), str(r["content"]))
                pb = merged[-1]["bbox"]
                merged[-1]["bbox"] = [min(pb[0], x0), min(pb[1], gy0), max(pb[2], x1), max(pb[3], gy1)]
                continue
            merged.append({"bbox": [x0, gy0, x1, gy1], "category": r["category"], "content": r["content"]})
    return merged if merged else None


def _run_2col_structured(
    parser: SingleWeightVllmParser,
    page_img: Image.Image,
    split_x: float,
    max_tokens: int = 8192,
) -> list[dict[str, Any]] | None:
    from .single_weight_client import PROMPT_STRUCTURED_JSON, _has_repetition_loop, _parse_regions_json

    w_px, h_px = page_img.size
    pad = 0.015
    specs = [
        (0.0, min(1.0, split_x + pad), 0.0, split_x * 1000.0 + 5.0),
        (max(0.0, split_x - pad), 1.0, split_x * 1000.0 + 5.0, 1001.0),
    ]
    merged: list[dict[str, Any]] = []
    for x_start, x_end, own_lo, own_hi in specs:
        crop = page_img.crop((int(round(w_px * x_start)), 0, int(round(w_px * x_end)), h_px))
        try:
            raw, fin = parser._chat_image(crop, PROMPT_STRUCTURED_JSON, max_tokens=max_tokens)
            regs = _parse_regions_json(raw)
            if not regs or fin == "length" or _has_repetition_loop(raw):
                raw2, fin2 = parser._chat_image(
                    crop, PROMPT_STRUCTURED_JSON, max_tokens=max_tokens, repetition_penalty=1.08
                )
                regs2 = _parse_regions_json(raw2)
                if regs2 and fin2 != "length" and not _has_repetition_loop(raw2):
                    regs = regs2
        finally:
            crop.close()
        if not regs:
            return None
        span = x_end - x_start
        for r in regs:
            bx0, y0, bx1, y1 = r["bbox"]
            gx0 = round((x_start + (bx0 / 1000.0) * span) * 1000.0, 2)
            gx1 = round((x_start + (bx1 / 1000.0) * span) * 1000.0, 2)
            xmid = 0.5 * (gx0 + gx1)
            if not (own_lo <= xmid < own_hi):
                continue
            merged.append({"bbox": [gx0, y0, gx1, y1], "category": r["category"], "content": r["content"]})
    return merged if merged else None


def _weighted_token_rover(
    base_regs: list[dict[str, Any]],
    weighted_views: list[tuple[str, float, list[dict[str, Any]]]],
    *,
    min_win_weight: float = 3.4,
    min_win_frac: float = 0.60,
) -> tuple[list[dict[str, Any]], int]:
    """Weighted token-level ROVER voting across orthogonal single-weight views."""
    regs = copy.deepcopy(base_regs)
    reg_pieces: dict[int, list[str]] = {}
    base_meta: list[tuple[int, int, str, str, str]] = []
    for ri, r in enumerate(regs):
        cat = str(r.get("category") or "").lower()
        if cat in ("image", "chart", "header_image", "footer_image", "seal", "table", "display_formula"):
            continue
        c = str(r.get("content") or "")
        if not c or "<table" in c.lower() or "$$" in c or "```" in c:
            continue
        pcs = _WS_TOK_RE.findall(c)
        reg_pieces[ri] = pcs
        for pi, pc in enumerate(pcs):
            if pc.isspace():
                continue
            pre, core, suf = _split_md_tok(pc)
            if core and any(ch.isalnum() for ch in core):
                base_meta.append((ri, pi, pre, core, suf))

    if len(base_meta) < 8:
        return regs, 0
    base_cores = [x[3] for x in base_meta]
    base_low = [x.lower() for x in base_cores]

    votes: list[dict[str, float]] = [{c: 1.0} for c in base_cores]
    tot_w: list[float] = [1.0] * len(base_cores)
    seen_sigs = {tuple(base_cores[:80])}

    for _vtag, wgt, vregs in weighted_views:
        vtoks = _regs_to_plain_tokens(vregs)
        if len(vtoks) < max(5, int(0.45 * len(base_cores))) or len(vtoks) > int(2.2 * len(base_cores)):
            continue
        sig = tuple(vtoks[:80])
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        vlow = [x.lower() for x in vtoks]
        sm = difflib.SequenceMatcher(None, base_low, vlow, autojunk=False)
        if sm.ratio() < 0.70:
            continue
        ops = sm.get_opcodes()
        for oi, (tag, i1, i2, j1, j2) in enumerate(ops):
            if tag == "equal":
                for k in range(i2 - i1):
                    idx = i1 + k
                    vt = vtoks[j1 + k]
                    votes[idx][vt] = votes[idx].get(vt, 0.0) + wgt
                    tot_w[idx] += wgt
            elif tag == "replace" and (i2 - i1) == (j2 - j1) and (i2 - i1) <= 2:
                left_eq = oi > 0 and ops[oi - 1][0] == "equal" and (ops[oi - 1][2] - ops[oi - 1][1]) >= 1
                right_eq = oi + 1 < len(ops) and ops[oi + 1][0] == "equal" and (ops[oi + 1][2] - ops[oi + 1][1]) >= 1
                if not (left_eq and right_eq):
                    continue
                for k in range(i2 - i1):
                    idx = i1 + k
                    vt = vtoks[j1 + k]
                    bt = base_cores[idx]
                    if difflib.SequenceMatcher(None, bt.lower(), vt.lower()).ratio() >= 0.45:
                        votes[idx][vt] = votes[idx].get(vt, 0.0) + wgt
                        tot_w[idx] += wgt

    changed = 0
    touched: set[int] = set()
    for idx, (ri, pi, pre, bt, suf) in enumerate(base_meta):
        tw = tot_w[idx]
        if tw < min_win_weight + 1.0:
            continue
        best_tok, best_w = max(votes[idx].items(), key=lambda kv: kv[1])
        if best_tok == bt:
            continue
        base_w = votes[idx].get(bt, 0.0)
        if best_w >= min_win_weight and best_w >= min_win_frac * tw and base_w <= 0.30 * tw:
            if "<" in reg_pieces[ri][pi] or ">" in reg_pieces[ri][pi] or "~" in reg_pieces[ri][pi]:
                continue
            reg_pieces[ri][pi] = f"{pre}{best_tok}{suf}"
            touched.add(ri)
            changed += 1

    for ri in touched:
        regs[ri]["content"] = "".join(reg_pieces[ri])
    return regs, changed


def _detect_colored_strike_boxes_arr(arr: np.ndarray) -> list[list[float]]:
    """Detect colored mid-line strikethrough boxes on a clean-paper scanned RGB array (~220 DPI)."""
    if cv2 is None:
        return []
    h_px, w_px = arr.shape[:2]
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    if float(np.median(gray)) < 225.0:
        return []
    ink = (gray < 195).astype(np.uint8) * 255
    if float((ink > 0).mean()) >= 0.18:
        return []
    ink_tot = max(1, int((ink > 0).sum()))

    r_c, g_c, b_c = arr[:, :, 0].astype(np.int16), arr[:, :, 1].astype(np.int16), arr[:, :, 2].astype(np.int16)
    red_m = ((r_c - np.maximum(g_c, b_c)) > 35) & (r_c > 75)
    blue_m = ((b_c - np.maximum(r_c, g_c)) > 35) & (b_c > 75)
    red_f = float(red_m.sum()) / ink_tot
    blue_f = float(blue_m.sum()) / ink_tot
    if red_f < 0.018 and blue_f < 0.018:
        return []
    if (red_f + blue_f) > 0.80:
        return []

    color_u8 = ((red_m | blue_m).astype(np.uint8)) * 255
    min_w = max(22, int(w_px * 0.018))
    h_open = cv2.morphologyEx(color_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (min_w, 1)))
    v_thick = cv2.morphologyEx(h_open, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
    thin_h = cv2.subtract(h_open, v_thick)
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(thin_h, connectivity=8)

    segs: list[tuple[int, int, int, int]] = []
    for ci in range(1, n_cc):
        x0, y0, sw, sh = int(stats[ci, 0]), int(stats[ci, 1]), int(stats[ci, 2]), int(stats[ci, 3])
        y1, x1 = y0 + sh - 1, x0 + sw - 1
        if sh > 5 or sw < min_w or sw > int(w_px * 0.72) or y0 < int(h_px * 0.04) or y1 > int(h_px * 0.96):
            continue
        ab = color_u8[max(0, y0 - 11) : max(0, y0 - 2), x0 : x1 + 1]
        bl = color_u8[min(h_px, y1 + 3) : min(h_px, y1 + 12), x0 : x1 + 1]
        if ab.size == 0 or bl.size == 0:
            continue
        ac = float((ab.max(axis=0) > 0).mean())
        bc = float((bl.max(axis=0) > 0).mean())
        if ac >= 0.30 and bc >= 0.25:
            inner_fill = float((color_u8[max(0, y0 - 10) : min(h_px, y1 + 11), x0 : x1 + 1] > 0).mean())
            if inner_fill > 0.72:
                continue
            segs.append((x0, y0, x1, y1))

    if not segs or len(segs) > 40:
        return []
    segs.sort(key=lambda s: (s[1], s[0]))
    merged: list[list[int]] = []
    for x0, y0, x1, y1 in segs:
        ym = 0.5 * (y0 + y1)
        placed = False
        for m in merged:
            mym = 0.5 * (m[1] + m[3])
            if abs(ym - mym) <= 7.0 and x0 <= m[2] + 24 and x1 >= m[0] - 24:
                m[0] = min(m[0], x0)
                m[1] = min(m[1], y0)
                m[2] = max(m[2], x1)
                m[3] = max(m[3], y1)
                placed = True
                break
        if not placed:
            merged.append([x0, y0, x1, y1])

    if not (2 <= len(merged) <= 22):
        return []
    out_boxes: list[list[float]] = []
    for x0, y0, x1, y1 in merged:
        ym = 0.5 * (y0 + y1)
        out_boxes.append([
            round(max(0.0, (x0 - 8) / w_px), 4),
            round(max(0.0, (ym - 22) / h_px), 4),
            round(min(1.0, (x1 + 8) / w_px), 4),
            round(min(1.0, (ym + 22) / h_px), 4),
        ])
    return out_boxes


def _detect_tight_redline_strips_arr(arr: np.ndarray) -> tuple[str, list[tuple[float, float]]] | None:
    """Detect tight 0.115-height visual redline crop strips (colored or clean B&W) on ~180-DPI scan."""
    if cv2 is None:
        return None
    h_px, w_px = arr.shape[:2]
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    bg_med = float(np.median(gray))
    if bg_med < 215.0:
        return None
    ink = (gray < 195).astype(np.uint8) * 255
    ink_frac = float((ink > 0).mean())
    ink_tot = max(1, int((ink > 0).sum()))

    r_c, g_c, b_c = arr[:, :, 0].astype(np.int16), arr[:, :, 1].astype(np.int16), arr[:, :, 2].astype(np.int16)
    red_m = ((r_c - np.maximum(g_c, b_c)) > 35) & (r_c > 75)
    blue_m = ((b_c - np.maximum(r_c, g_c)) > 35) & (b_c > 75)
    red_f = float(red_m.sum()) / ink_tot
    blue_f = float(blue_m.sum()) / ink_tot
    color_u8 = ((red_m | blue_m).astype(np.uint8)) * 255
    comb_ink = np.maximum(ink, color_u8)
    min_w = max(24, int(w_px * 0.022))

    def _find_strokes(mask_u8: np.ndarray) -> tuple[int, int, list[tuple[float, float]]]:
        h_open = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (min_w, 1)))
        v_thick = cv2.morphologyEx(h_open, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 6)))
        thin_h = cv2.subtract(h_open, v_thick)
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(thin_h, connectivity=8)
        st_c = ul_c = 0
        bands: list[tuple[float, float]] = []
        for ci in range(1, n_cc):
            x0, y0, sw, sh = int(stats[ci, 0]), int(stats[ci, 1]), int(stats[ci, 2]), int(stats[ci, 3])
            y1, x1 = y0 + sh - 1, x0 + sw - 1
            if sh > 6 or sw < min_w or sw > int(w_px * 0.78) or y0 < int(h_px * 0.04) or y1 > int(h_px * 0.96):
                continue
            ab = comb_ink[max(0, y0 - 11) : max(0, y0 - 2), x0 : x1 + 1]
            bl = comb_ink[min(h_px, y1 + 3) : min(h_px, y1 + 12), x0 : x1 + 1]
            if ab.size == 0 or bl.size == 0:
                continue
            ac = float((ab.max(axis=0) > 0).mean())
            bc = float((bl.max(axis=0) > 0).mean())
            if ac >= 0.24 and bc >= 0.20:
                st_c += 1
                bands.append((max(0.0, (y0 - 22) / h_px), min(1.0, (y1 + 22) / h_px)))
            elif ac >= 0.28 and bc <= 0.08:
                ul_c += 1
                bands.append((max(0.0, (y0 - 22) / h_px), min(1.0, (y1 + 22) / h_px)))
        return st_c, ul_c, bands

    c_st, c_ul, c_bands = _find_strokes(color_u8)
    if (red_f >= 0.015 or blue_f >= 0.015) and (c_st >= 1 or c_ul >= 1) and ink_frac < 0.22:
        col_row = (color_u8 > 0).mean(axis=1)
        in_b = False
        b0 = 0
        for yy in range(h_px):
            if col_row[yy] >= 0.004 and not in_b:
                in_b = True
                b0 = yy
            elif col_row[yy] < 0.004 and in_b:
                in_b = False
                if yy - b0 >= 6:
                    c_bands.append((max(0.0, (b0 - 18) / h_px), min(1.0, (yy + 18) / h_px)))
        strips = _split_bands_tight(c_bands, max_h=0.115, ov=0.025)
        if strips:
            return "COLOR_STROKE", strips

    if red_f < 0.015 and blue_f < 0.015 and bg_med >= 235.0 and ink_frac < 0.15:
        b_st, b_ul, b_bands = _find_strokes(ink)
        if 2 <= b_st <= 24 and (b_st + b_ul) <= 36:
            strips = _split_bands_tight(b_bands, max_h=0.115, ov=0.025)
            if strips:
                return "BW_STROKE", strips
    return None


def _project_cv_strikes_on_regions(
    regs: list[dict[str, Any]], strike_reads: list[dict[str, Any]]
) -> int:
    """Project verified `STRIKE:` snippets onto existing regions without modifying any text characters."""
    from .apache2_grounding import _wrap_phrase_in_markdown

    if len(_regs_to_text(regs)) < 500 or not strike_reads:
        return 0
    phrases: list[tuple[list[float], str]] = []
    for r in strike_reads:
        t = str(r.get("text") or "").strip()
        if not t.startswith("STRIKE:"):
            continue
        body = re.sub(r"(?<=[A-Za-z])[—–](?=[A-Za-z])", " ", t[7:].strip())
        body = re.sub(r"\s+", " ", body).strip()
        if len(body) >= 2 and any(ch.isalnum() for ch in body):
            phrases.append((r.get("box") or [0, 0, 1, 1], body))
    if not phrases:
        return 0

    phrases.sort(key=lambda x: (x[0][1], x[0][0]))
    blocks: list[list[tuple[list[float], str]]] = []
    for bx, txt in phrases:
        if blocks and (bx[1] - blocks[-1][-1][0][1]) <= 0.022 and bx[0] <= 0.25:
            blocks[-1].append((bx, txt))
        else:
            blocks.append([(bx, txt)])

    applied = 0
    for blk in blocks:
        y_mid_blk = 0.5 * (blk[0][0][1] + blk[-1][0][3]) * 1000.0
        attempts: list[list[tuple[float, str]]] = []
        if len(blk) >= 2:
            attempts.append([(y_mid_blk, " ".join(x[1] for x in blk))])
        attempts.append([(0.5 * (bx[1] + bx[3]) * 1000.0, txt) for bx, txt in blk])
        for attempt_list in attempts:
            blk_hit = 0
            for y_mid, phr in attempt_list:
                if len(phr) <= 4 and not re.match(r"^\d+(?:\.\d+)*\.?$", phr):
                    continue
                reg_order: list[tuple[float, int]] = []
                for idx_r, reg in enumerate(regs):
                    cat = str(reg.get("category") or "").lower()
                    if cat in ("image", "chart", "header_image", "footer_image", "seal", "table"):
                        continue
                    c = str(reg.get("content") or "")
                    if not c or "<table" in c.lower():
                        continue
                    bb = reg.get("bbox")
                    if isinstance(bb, (list, tuple)) and len(bb) == 4:
                        dist = (
                            0.0
                            if (bb[1] - 25.0 <= y_mid <= bb[3] + 25.0)
                            else min(abs(y_mid - bb[1]), abs(y_mid - bb[3]))
                        )
                    else:
                        dist = 500.0
                    if dist <= 180.0:
                        reg_order.append((dist, idx_r))
                reg_order.sort()
                for _, idx_r in reg_order:
                    c = str(regs[idx_r].get("content") or "")
                    new_c, ok = _wrap_phrase_in_markdown(c, phr, "~~", "~~", allow_glued_fallback=True)
                    if not ok:
                        new_c, ok = _fuzzy_wrap_phrase_in_markdown(c, phr, "~~", "~~")
                    if ok:
                        new_c = re.sub(r"~~([ \t]+)~~", r"\1", new_c)
                        regs[idx_r]["content"] = new_c
                        blk_hit += 1
                        applied += 1
                        break
            if blk_hit > 0:
                break
    return applied


def _project_tight_redlines_on_regions(
    regs: list[dict[str, Any]],
    strip_mds: list[str],
    *,
    is_colored: bool,
    skip_strike: bool = False,
) -> int:
    """Zero-text-risk `~~` / `<u>` projection from tight 360-DPI zoomed redline strips."""
    from .apache2_grounding import _wrap_phrase_in_markdown

    if not strip_mds:
        return 0
    min_v = 1 if is_colored else 2

    def _norm_key(s: str) -> str:
        return re.sub(r"\W+", " ", s.lower()).strip()

    st_votes: Counter[str] = Counter()
    ul_votes: Counter[str] = Counter()
    st_best: dict[str, tuple[str, str, str]] = {}
    ul_best: dict[str, tuple[str, str, str]] = {}

    for vt in strip_mds:
        sts, uls = _extract_redline_spans(vt)
        seen_st: set[str] = set()
        for phr, pc, nc in sts:
            nk = _norm_key(phr)
            if not nk or nk in seen_st:
                continue
            seen_st.add(nk)
            st_votes[nk] += 1
            if nk not in st_best or len(phr) > len(st_best[nk][0]):
                st_best[nk] = (phr, pc, nc)
        seen_ul: set[str] = set()
        for phr, pc, nc in uls:
            nk = _norm_key(phr)
            if not nk or nk in seen_ul:
                continue
            seen_ul.add(nk)
            ul_votes[nk] += 1
            if nk not in ul_best or len(phr) > len(ul_best[nk][0]):
                ul_best[nk] = (phr, pc, nc)

    applied = 0
    for kind, votes, best_map, ot, ct in (
        ("strike", st_votes, st_best, "~~", "~~"),
        ("under", ul_votes, ul_best, "<u>", "</u>"),
    ):
        if kind == "strike" and skip_strike:
            continue
        cands = [(nk, best_map[nk]) for nk, cnt in votes.items() if cnt >= min_v]
        cands.sort(key=lambda x: -len(x[1][0]))
        for _, (phr, pc, nc) in cands:
            for reg in regs:
                cat = str(reg.get("category") or "").lower()
                if cat in ("image", "chart", "header_image", "footer_image", "seal"):
                    continue
                c = str(reg.get("content") or "")
                if not c or "<table" in c.lower():
                    continue
                new_c, ok = _wrap_phrase_in_markdown(c, phr, ot, ct, prev_ctx=pc, next_ctx=nc, allow_glued_fallback=True)
                if not ok:
                    new_c, ok = _fuzzy_wrap_phrase_in_markdown(c, phr, ot, ct)
                if ok:
                    if ot == "<u>":
                        new_c = re.sub(r"</u>([ \t]+)<u>", r"\1", new_c, flags=re.IGNORECASE)
                    else:
                        new_c = re.sub(r"~~([ \t]+)~~", r"\1", new_c)
                    reg["content"] = new_c
                    applied += 1
                    break
    return applied


def run_stage3_text_fmt_cascade(
    parser: SingleWeightVllmParser,
    pdf_path: Path,
    page_index: int,
    regions: list[dict[str, Any]],
    page_ir: PdfPageIR | None,
    *,
    derot_cw: int = 0,
    allow_pdf_ir: bool = True,
    diag: dict[str, Any] | None = None,
) -> int:
    """Run S1a/S1b visual redline crops, S2a/S2b/S2c scan rescue/ROVER, and S3 digital low-recall rescue."""
    from .single_weight_client import _has_repetition_loop, _rotate_pil_cw

    if diag is None:
        diag = {}
    if not regions:
        return 0

    has_charts = any(str(r.get("category") or "").lower() == "chart" for r in regions)
    has_tables = any(
        str(r.get("category") or "").lower() == "table" or "<table" in str(r.get("content") or "").lower()
        for r in regions
    )
    base_txt = _regs_to_text(regions)
    has_checkboxes = any(ch in base_txt for ch in ("☐", "☑", "☒"))
    changes = 0

    is_digital = bool(allow_pdf_ir and page_ir is not None and page_ir.is_digital_pdf)

    # --- S3: Born-Digital Low-Recall 2-Band / 3-Band Rescue (Track 2 digital) ---
    if is_digital and page_ir is not None and page_ir.tounicode_clean and not has_charts and not has_checkboxes:
        b_rec, b_npw, _ = compute_unicode_word_recall(base_txt, page_ir)
        n_vw = len(base_txt.split())
        is_low_rec = b_npw >= 40 and b_rec < 0.35
        is_bloat = b_npw >= 40 and n_vw >= int(b_npw * 1.40) and (n_vw - b_npw) >= 60
        if is_low_rec or is_bloat:
            _bump(diag, "s3_text_s3_dig_tried")
            im320 = render_pdf_page_rgb(pdf_path, page_index=page_index, dpi=320.0, max_side=3600)
            if derot_cw:
                im320_r = _rotate_pil_cw(im320, derot_cw)
                im320.close()
                im320 = im320_r
            cands_s3: list[list[dict[str, Any]]] = []
            try:
                r2b = _run_nband_structured(parser, im320, 2, max_tokens=8192)
                if r2b:
                    cands_s3.append(r2b)
                gut_x = _detect_clean_2col_gutter_x(im320)
                if gut_x is not None:
                    r2c = _run_2col_structured(parser, im320, gut_x, max_tokens=8192)
                    if r2c:
                        cands_s3.append(r2c)
            finally:
                im320.close()
            best_rec = b_rec
            best_cr: list[dict[str, Any]] | None = None
            for cr in cands_s3:
                ct = _regs_to_text(cr)
                if not ct.strip() or _has_repetition_loop(ct) or len(ct) > max(4000, int(b_npw * 12)):
                    continue
                c_rec, _, _ = compute_unicode_word_recall(ct, page_ir)
                if c_rec > best_rec + 0.01:
                    best_rec = c_rec
                    best_cr = cr
            if best_cr is not None and (
                (b_rec < 0.30 and best_rec >= b_rec + 0.25)
                or (is_bloat and best_rec >= b_rec and len(_regs_to_text(best_cr).split()) < int(n_vw * 0.85))
            ):
                regions[:] = best_cr
                base_txt = _regs_to_text(regions)
                changes += 1
                _bump(diag, "s3_text_s3_dig_accepted")
        return changes

    # Below runs ONLY on pure scanned / non-digital pages (works in BOTH Track 1 & Track 2!)
    if is_digital or cv2 is None:
        return changes
    if has_charts or has_checkboxes:
        return changes

    im180 = render_pdf_page_rgb(pdf_path, page_index=page_index, dpi=180.0, max_side=2000)
    if derot_cw:
        im180_r = _rotate_pil_cw(im180, derot_cw)
        im180.close()
        im180 = im180_r
    try:
        arr180 = np.asarray(im180)
        h180, _w180 = arr180.shape[:2]
        gray180 = cv2.cvtColor(arr180, cv2.COLOR_RGB2GRAY)
        bg_med180 = float(np.median(gray180))
        bg_std180 = float(np.std(gray180[gray180 > 180])) if np.any(gray180 > 180) else 0.0
        ink180 = (gray180 < 195).astype(np.uint8) * 255
        ink_frac = float((ink180 > 0).mean())
        bot_ink = float((ink180[int(h180 * 0.84) : int(h180 * 0.96), :] > 0).mean())
        skew_deg = _estimate_skew_deg(gray180)
        tight_hit = None if has_tables else _detect_tight_redline_strips_arr(arr180)
    finally:
        im180.close()

    max_y1 = max(
        (float(r["bbox"][3]) for r in regions if isinstance(r.get("bbox"), (list, tuple)) and len(r["bbox"]) == 4),
        default=0.0,
    )

    # --- S2a: Scanned Anti-Truncation Rescue ---
    is_trunc = (not has_tables) and (
        (max_y1 < 820.0 and bot_ink >= 0.015) or (len(base_txt) < 320 and ink_frac >= 0.020)
    )
    if is_trunc:
        _bump(diag, "s3_text_s2_trunc_tried")
        im340 = render_pdf_page_rgb(pdf_path, page_index=page_index, dpi=340.0, max_side=3800)
        if derot_cw:
            im340_r = _rotate_pil_cw(im340, derot_cw)
            im340.close()
            im340 = im340_r
        if abs(skew_deg) >= 1.5:
            im340_d = _deskew_pil(im340, skew_deg)
            im340.close()
            im340 = im340_d
        cands_t: list[list[dict[str, Any]]] = []
        try:
            r2b = _run_nband_structured(parser, im340, 2, max_tokens=8192)
            if r2b:
                cands_t.append(r2b)
            im_cl = _apply_clahe_pil(im340)
            try:
                rcl = _run_nband_structured(parser, im_cl, 2, max_tokens=8192)
                if rcl:
                    cands_t.append(rcl)
            finally:
                im_cl.close()
            gut_x = _detect_clean_2col_gutter_x(im340)
            if gut_x is not None:
                r2c = _run_2col_structured(parser, im340, gut_x, max_tokens=8192)
                if r2c:
                    cands_t.append(r2c)
        finally:
            im340.close()

        base_toks = set(re.findall(r"\w+", base_txt.lower()))
        valid_t: list[tuple[int, list[dict[str, Any]]]] = []
        for cr in cands_t:
            ct = _regs_to_text(cr)
            if not ct.strip() or _has_repetition_loop(ct):
                continue
            if len(ct) < max(int(len(base_txt) * 1.45), len(base_txt) + 220):
                continue
            if len(ct) > max(8000, len(base_txt) * 8):
                continue
            ct_toks = set(re.findall(r"\w+", ct.lower()))
            ov = len(base_toks & ct_toks) / max(1, len(base_toks))
            if ov >= 0.70:
                valid_t.append((len(ct), cr))
        if valid_t:
            valid_t.sort(key=lambda x: -x[0])
            regions[:] = valid_t[0][1]
            base_txt = _regs_to_text(regions)
            changes += 1
            _bump(diag, "s3_text_s2_trunc_accepted")

    # --- S2b/S2c: Skewed / Degraded / Ultra-Dense Scan Local Token ROVER ---
    is_degraded_scan = (
        abs(skew_deg) >= 1.5
        or bg_med180 < 236.0
        or bg_std180 >= 18.0
        or ink_frac >= 0.14
        or len(base_txt) >= 2400
    )
    if (not has_tables) and (not is_trunc) and len(base_txt) >= 400 and is_degraded_scan:
        _bump(diag, "s3_text_s2_rover_tried")
        im340 = render_pdf_page_rgb(pdf_path, page_index=page_index, dpi=340.0, max_side=3800)
        if derot_cw:
            im340_r = _rotate_pil_cw(im340, derot_cw)
            im340.close()
            im340 = im340_r
        if abs(skew_deg) >= 1.5:
            im340_d = _deskew_pil(im340, skew_deg)
            im340.close()
            im340 = im340_d
        wviews: list[tuple[str, float, list[dict[str, Any]]]] = []
        try:
            r2b = _run_nband_structured(parser, im340, 2, max_tokens=8192)
            if r2b:
                wviews.append(("s2_2band_340", 2.0, r2b))
            im_cl = _apply_clahe_pil(im340)
            try:
                rcl = _run_nband_structured(parser, im_cl, 2, max_tokens=8192)
                if rcl:
                    wviews.append(("s2_clahe_2band", 1.8, rcl))
            finally:
                im_cl.close()
            gut_x = _detect_clean_2col_gutter_x(im340)
            if gut_x is not None:
                r2c = _run_2col_structured(parser, im340, gut_x, max_tokens=8192)
                if r2c:
                    wviews.append(("s2_2col_320", 2.0, r2c))
        finally:
            im340.close()
        if len(wviews) >= 2:
            regs_r, ch_t = _weighted_token_rover(regions, wviews, min_win_weight=3.4, min_win_frac=0.60)
            if ch_t > 0:
                regions[:] = regs_r
                base_txt = _regs_to_text(regions)
                changes += ch_t
                _bump(diag, "s3_text_s2_rover_accepted")

    # --- S1a & S1b: Pure-CV Colored Strikethrough Crops + Tight 360-DPI Visual Redline Strips ---
    if not has_tables and len(base_txt) >= 120:
        cv_boxes: list[list[float]] = []
        if len(base_txt) >= 500:
            im220 = render_pdf_page_rgb(pdf_path, page_index=page_index, dpi=220.0, max_side=2400)
            if derot_cw:
                im220_r = _rotate_pil_cw(im220, derot_cw)
                im220.close()
                im220 = im220_r
            try:
                cv_boxes = _detect_colored_strike_boxes_arr(np.asarray(im220))
            finally:
                im220.close()

        if cv_boxes or tight_hit is not None:
            im360 = render_pdf_page_rgb(pdf_path, page_index=page_index, dpi=360.0, max_side=4400)
            if derot_cw:
                im360_r = _rotate_pil_cw(im360, derot_cw)
                im360.close()
                im360 = im360_r
            try:
                w3, h3 = im360.size
                cv_applied = 0
                if cv_boxes:
                    _bump(diag, "s3_text_s1_cv_tried")
                    reads: list[dict[str, Any]] = []
                    for xa, ya, xb, yb in cv_boxes:
                        c_im = im360.crop((int(round(w3 * xa)), int(round(h3 * ya)), int(round(w3 * xb)), int(round(h3 * yb))))
                        try:
                            txt, _ = parser._chat_image(c_im, PROMPT_READ_SNIPPET, max_tokens=256)
                        finally:
                            c_im.close()
                        txt_s = (txt or "").strip().replace("\n", " ")
                        if txt_s and not _has_repetition_loop(txt_s):
                            reads.append({"box": [xa, ya, xb, yb], "text": txt_s})
                    cv_applied = _project_cv_strikes_on_regions(regions, reads)
                    if cv_applied > 0:
                        changes += cv_applied
                        _bump(diag, "s3_text_s1_cv_accepted", cv_applied)

                if tight_hit is not None:
                    t_kind, strips = tight_hit
                    if t_kind == "BW_STROKE":
                        strips = strips[:6]
                        if bg_med180 < 238.0 or len(base_txt) < 350:
                            strips = []
                    else:
                        strips = strips[:10]
                    if strips:
                        _bump(diag, "s3_text_s1_tight_tried")
                    strip_mds: list[str] = []
                    for ya, yb in strips:
                        c_im = im360.crop((0, int(round(h3 * ya)), w3, int(round(h3 * yb))))
                        try:
                            md_c, _ = parser._chat_image(c_im, PROMPT_TIGHT_REDLINE_MD, max_tokens=2048)
                        finally:
                            c_im.close()
                        if md_c and not _has_repetition_loop(md_c):
                            strip_mds.append(md_c.strip())
                    n_rl = _project_tight_redlines_on_regions(
                        regions,
                        strip_mds,
                        is_colored=(t_kind == "COLOR_STROKE"),
                        skip_strike=False,
                    )
                    if n_rl > 0:
                        changes += n_rl
                        _bump(diag, "s3_text_s1_tight_accepted", n_rl)
            finally:
                im360.close()

    return changes
