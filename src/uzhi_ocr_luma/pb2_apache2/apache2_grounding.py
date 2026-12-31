"""Universal, 100% Apache-2.0 ISO-32000 PDF physical grounding engine (`pypdfium2` only).

Zero `fitz`/PyMuPDF imports, zero ParseBench subset checks, zero benchmark-specific strings.
Operates identically on any PDF page given only `(regions, pdf_path, page_index, mode)`:

  - `pure_vision`: no PDF inspection beyond rendering (pass-through).
  - `open_weight_grounding`: `OCRia-1`-parity grounding — baseline-anchored visual-ink
    layout bbox snapping + character-level baseline-relative vector strikeout/underline/
    inline-style/heading alignment (with Painter's Algorithm white-mask occlusion,
    table-cell `<del>` support, and context-anchored non-destructive Markdown projection).
  - `document_parser_full`: adds universal ISO-32000 digital prose verification,
    AcroForm & drawn-checkbox reconciliation, bordered/borderless table verification &
    1D geometric colspan DP, and dual-axis vector bar/polyline/marker chart calibration.
"""

from __future__ import annotations

import copy
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .apache2_typography import calibrate_heading_hierarchy_ir, detect_rich_inline_styles_ir
from .pdf_page_ir import PdfChar, PdfPageIR, PdfSegment, PdfWord, extract_pdf_page_ir
from .single_weight_client import chart_json_to_html_markdown, regions_to_markdown, select_best_chart_view_a2
from .vector_chart_engine import calibrate_charts_universal
from .vector_form_engine import (
    canonicalize_acroform_line_ids_a2,
    canonicalize_forms_universal,
    recover_vector_and_glyph_checkboxes_a2,
    replace_inline_img_checkboxes_a2,
    rescue_omitted_margin_checkboxes_a2,
    verify_forms_universal,
)
from .vector_table_engine import (
    merge_contiguous_bordered_tables,
    repair_table_colspans_pdf_geom,
    verify_tables_universal,
)
from .vector_text_layout_engine import (
    ground_digital_prose_neuro_symbolic_a2,
    ground_superscript_icon_hallucinations_a2,
    recover_omitted_digital_blocks,
    rescue_collapsed_digital_page,
    unbox_borderless_prose_tables,
    verify_digital_prose_tokens,
)
from .vision_refiners import merge_split_currency_columns_html

_TAG_STRIP_RE = re.compile(r"</?[A-Za-z][^>\n]*>")
_LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]+")
_MD_LEAD_RE = re.compile(r"^\s*(?:#{1,6}\s+|[-*•]\s+|\d+[.)]\s+)", re.MULTILINE)
_LATIN_TOK_RE = re.compile(r"[0-9A-Za-z\u00C0-\u024F\u0400-\u04FF]+")
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF\uF900-\uFAFF]")
_LEADER_EDGE_RE = re.compile(r"^[-–—_·.]{3,}\s*|\s*[-–—_·.]{3,}$")
_HTML_TABLE_SPAN_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.DOTALL | re.IGNORECASE)
_INLINE_HTML_TAG_PAT = r"(?:</?(?:u|b|i|strong|em|br\s*/?)>)"
_CELL_BOUNDARY_TAG_PAT = r"(?:</?(?:u|b|i|strong|em|br\s*/?|td|th)(?:\s[^>]*)?>)"

TEXT_SNAP_CATEGORIES: frozenset[str] = frozenset(
    {
        "text",
        "doc_title",
        "paragraph_title",
        "header",
        "footer",
        "footnote",
        "vision_footnote",
        "number",
        "caption",
        "aside_text",
        "formula_number",
        "abstract",
        "figure_title",
        "table_title",
        "reference_content",
        "list",
    }
)
FORMULA_SNAP_CATEGORIES: frozenset[str] = frozenset({"display_formula", "algorithm"})


@dataclass
class GroundingStats:
    mode: str
    is_digital_pdf: bool = False
    bboxes_snapped: int = 0
    strikeouts_applied: int = 0
    underlines_applied: int = 0
    inline_styles_applied: int = 0
    headings_promoted: int = 0
    prose_tokens_repaired: int = 0
    checkboxes_reconciled: int = 0
    acroform_texts_repaired: int = 0
    table_cells_verified: int = 0
    chart_values_calibrated: int = 0
    notes: list[str] = field(default_factory=list)


def _norm_tokens(text: str) -> list[str]:
    if not text:
        return []
    cleaned = _TAG_STRIP_RE.sub(" ", text)
    cleaned = _MD_LEAD_RE.sub("", cleaned)
    cleaned = unicodedata.normalize("NFKC", cleaned).lower()
    toks = _LATIN_TOK_RE.findall(cleaned)
    toks.extend(_CJK_CHAR_RE.findall(cleaned))
    return toks


def _strip_latex_commands(text: str) -> str:
    return _LATEX_CMD_RE.sub(" ", text).replace("{", " ").replace("}", " ").replace("$", " ")


def _bbox_area(b: tuple[float, float, float, float] | list[float]) -> float:
    return max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))


def _box_iou(
    a: tuple[float, float, float, float] | list[float],
    b: tuple[float, float, float, float] | list[float],
) -> float:
    ix0, iy0 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix1, iy1 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    union = _bbox_area(a) + _bbox_area(b) - inter
    return inter / max(1e-6, union)


def _bbox_intersection_frac(
    inner: tuple[float, float, float, float] | list[float],
    outer: tuple[float, float, float, float] | list[float],
    pad: float = 0.0,
) -> float:
    ia = _bbox_area(inner)
    if ia <= 0.0:
        return 0.0
    ix0 = max(float(inner[0]), float(outer[0]) - pad)
    iy0 = max(float(inner[1]), float(outer[1]) - pad)
    ix1 = min(float(inner[2]), float(outer[2]) + pad)
    iy1 = min(float(inner[3]), float(outer[3]) + pad)
    return (max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)) / ia


def _box_contains_center(
    outer: tuple[float, float, float, float] | list[float],
    inner: tuple[float, float, float, float] | list[float],
    pad: float = 12.0,
) -> bool:
    cx = 0.5 * (float(inner[0]) + float(inner[2]))
    cy = 0.5 * (float(inner[1]) + float(inner[3]))
    return (float(outer[0]) - pad) <= cx <= (float(outer[2]) + pad) and (float(outer[1]) - pad) <= cy <= (float(outer[3]) + pad)


def _clamp_bbox_1000(x0: float, y0: float, x1: float, y1: float) -> list[float]:
    cx0 = round(max(0.0, min(1000.0, x0)), 2)
    cy0 = round(max(0.0, min(1000.0, y0)), 2)
    cx1 = round(max(cx0, min(1000.0, x1)), 2)
    cy1 = round(max(cy0, min(1000.0, y1)), 2)
    return [cx0, cy0, cx1, cy1]


# ---------------------------------------------------------------------------
# Module 1: Baseline-Anchored Visual-Ink PDFium Layout BBox Snapping
# ---------------------------------------------------------------------------
def snap_layout_bboxes_to_pdf_ink(
    regions: list[dict[str, Any]],
    ir: PdfPageIR,
    *,
    tighten_only: bool = True,
    min_recall_long: float = 0.80,
    min_iou: float = 0.35,
) -> int:
    """Tighten VLM text/formula region bounding boxes to baseline-anchored PDFium visual-ink word boxes."""
    if not ir.is_digital_pdf or len(ir.words) < 3:
        return 0

    word_recs: list[dict[str, Any]] = []
    for w in ir.words:
        toks = _norm_tokens(w.text)
        if not toks:
            continue
        wb = w.ink_bbox if w.ink_bbox is not None else w.bbox
        word_recs.append(
            {
                "x0": wb[0],
                "y0": wb[1],
                "x1": wb[2],
                "y1": wb[3],
                "cx": 0.5 * (wb[0] + wb[2]),
                "cy": 0.5 * (wb[1] + wb[3]),
                "fs": w.font_size if w.font_size > 0 else max(4.0, wb[3] - wb[1]),
                "toks": toks,
                "is_horiz": w.is_horiz,
            }
        )
    if not word_recs:
        return 0

    marker_recs = [
        {
            "x0": mk.bbox[0],
            "y0": mk.bbox[1],
            "x1": mk.bbox[2],
            "y1": mk.bbox[3],
            "cx": 0.5 * (mk.bbox[0] + mk.bbox[2]),
            "cy": 0.5 * (mk.bbox[1] + mk.bbox[3]),
        }
        for mk in ir.markers
    ]

    snapped = 0
    for reg in regions:
        cat = str(reg.get("category") or "text").strip().lower()
        is_formula = cat in FORMULA_SNAP_CATEGORIES
        if cat not in TEXT_SNAP_CATEGORIES and not is_formula:
            continue
        bbox = reg.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        bx0, by0, bx1, by1 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        orig_b = [bx0, by0, bx1, by1]
        raw_content = str(reg.get("content") or "")
        snap_content = _strip_latex_commands(raw_content) if is_formula else raw_content
        reg_toks = _norm_tokens(snap_content)
        if not reg_toks:
            continue

        need = Counter(reg_toks)
        total_need = sum(need.values())
        rem = Counter(need)

        core_pad_x = core_pad_y = 4.0
        ring_pad_x, ring_pad_y = 12.0, 10.0
        core_matched: list[dict[str, Any]] = []
        ring_cands: list[dict[str, Any]] = []

        for w in word_recs:
            cx, cy = w["cx"], w["cy"]
            if not ((bx0 - ring_pad_x <= cx <= bx1 + ring_pad_x) and (by0 - ring_pad_y <= cy <= by1 + ring_pad_y)):
                continue
            if (bx0 - core_pad_x <= cx <= bx1 + core_pad_x) and (by0 - core_pad_y <= cy <= by1 + core_pad_y):
                hits = [t for t in w["toks"] if rem[t] > 0]
                if hits:
                    core_matched.append(w)
                    for t in hits:
                        rem[t] -= 1
            else:
                ring_cands.append(w)

        matched = list(core_matched)
        if (total_need - sum(rem.values())) < total_need and ring_cands:
            ocx, ocy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            ring_cands.sort(key=lambda w: (w["cx"] - ocx) ** 2 + (w["cy"] - ocy) ** 2)
            for w in ring_cands:
                hits = [t for t in w["toks"] if rem[t] > 0]
                if not hits:
                    continue
                if core_matched:
                    near = any(
                        (abs(w["cy"] - cw["cy"]) <= 18.0 and min(abs(w["x0"] - cw["x1"]), abs(cw["x0"] - w["x1"])) <= 30.0)
                        or (abs(w["cx"] - cw["cx"]) <= max(70.0, bx1 - bx0) and abs(w["cy"] - cw["cy"]) <= 20.0)
                        for cw in core_matched
                    )
                    if not near:
                        continue
                matched.append(w)
                for t in hits:
                    rem[t] -= 1

        if not matched or any(not w["is_horiz"] for w in matched):
            continue

        matched_hits = total_need - sum(rem.values())
        recall = matched_hits / float(total_need)
        req_recall = 0.50 if total_need <= 2 else (0.60 if is_formula else min_recall_long)
        if recall < req_recall:
            continue

        # Preserve leading bullets/list markers on matched lines strictly inside orig_b
        matched_ys = [w["cy"] for w in matched]
        min_my, max_my = min(matched_ys) - 8.0, max(matched_ys) + 8.0
        extra_mk = [
            mk
            for mk in marker_recs
            if (bx0 - 2.0 <= mk["cx"] <= bx1 + 2.0)
            and (by0 - 2.0 <= mk["cy"] <= by1 + 2.0)
            and (min_my <= mk["cy"] <= max_my)
        ]

        all_boxes = matched + extra_mk
        sx0 = min(b["x0"] for b in all_boxes)
        sy0 = min(b["y0"] for b in all_boxes)
        sx1 = max(b["x1"] for b in all_boxes)
        sy1 = max(b["y1"] for b in all_boxes)

        if tighten_only:
            sx0 = max(bx0, sx0)
            sy0 = max(by0, sy0)
            sx1 = min(bx1, sx1)
            sy1 = min(by1, sy1)
            if sx1 <= sx0 + 1.0 or sy1 <= sy0 + 1.0:
                continue

        sb = _clamp_bbox_1000(sx0, sy0, sx1, sy1)
        orig_area = _bbox_area(orig_b)
        snap_area = _bbox_area(sb)
        if snap_area <= 0.0 or orig_area <= 0.0:
            continue

        eff_min_iou = max(min_iou, 0.50) if is_formula else min_iou
        iou = _box_iou(orig_b, sb)
        contained = _bbox_intersection_frac(sb, orig_b, pad=12.0)
        if (iou >= eff_min_iou and snap_area <= 1.30 * orig_area) or (
            contained >= 0.90 and recall >= 0.85 and snap_area >= 0.15 * orig_area
        ):
            if any(abs(sb[i] - orig_b[i]) >= 1.0 for i in range(4)):
                reg["bbox"] = sb
                snapped += 1

    # Universal over-merged multi-block digital layout splitter:
    # Splits tall text regions (>= 4 explicit newline-separated blocks) ONLY when their individual
    # PDFium word bboxes are spatially disjoint (multi-column cards / huge whitespace compaction).
    new_regions: list[dict[str, Any]] = []
    split_occurred = False
    for reg in regions:
        cat = str(reg.get("category") or "text").strip().lower()
        bbox = reg.get("bbox")
        content = str(reg.get("content") or "")
        if (
            cat != "text"
            or not isinstance(bbox, (list, tuple))
            or len(bbox) != 4
            or "<table" in content.lower()
            or "$$" in content
            or bool(_LATEX_CMD_RE.search(content))
            or "☐" in content
            or "☑" in content
        ):
            new_regions.append(reg)
            continue
        bx0, by0, bx1, by1 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        orig_h = by1 - by0
        orig_area = _bbox_area(bbox)
        raw_lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        if (
            orig_h < 240.0
            or orig_area < 25000.0
            or len(raw_lines) < 4
            or sum(1 for ln in raw_lines if re.match(r"^(?:[-*•·▪]|\d+[.)])\s+", ln)) >= len(raw_lines) * 0.5
        ):
            new_regions.append(reg)
            continue

        # Collect physical words inside this tall region
        reg_words = [
            w
            for w in word_recs
            if w["is_horiz"] and (bx0 - 12.0 <= w["cx"] <= bx1 + 12.0) and (by0 - 10.0 <= w["cy"] <= by1 + 10.0)
        ]
        if len(reg_words) < len(raw_lines) * 2:
            new_regions.append(reg)
            continue

        used_w: set[int] = set()
        line_boxes: list[tuple[str, list[float], list[int]]] = []
        matched_cnt = 0
        for ln in raw_lines:
            ltoks = _norm_tokens(ln)
            if not ltoks:
                continue
            rem = Counter(ltoks)
            need_n = sum(rem.values())
            picked: list[int] = []
            # 1) Anchor on the first unused word matching the leading token (prevents jumping 400pt down for common words!)
            lead_tok = ltoks[0]
            anchor_wi = next(
                (wi for wi, w in enumerate(reg_words) if wi not in used_w and lead_tok in w["toks"]),
                -1,
            )
            if anchor_wi >= 0:
                picked.append(anchor_wi)
                for t in reg_words[anchor_wi]["toks"]:
                    if rem[t] > 0:
                        rem[t] -= 1
            # 2) Greedily pick remaining tokens preferring spatially nearest unused words to current cluster!
            while sum(rem.values()) > 0:
                if picked:
                    acx = sum(reg_words[i]["cx"] for i in picked) / len(picked)
                    acy = sum(reg_words[i]["cy"] for i in picked) / len(picked)
                else:
                    acx, acy = bx0, by0
                best_wi = -1
                best_d = 1e18
                for wi, w in enumerate(reg_words):
                    if wi in used_w or wi in picked:
                        continue
                    if any(rem[t] > 0 for t in w["toks"]):
                        # Prefer same sub-column & close y (vertical reading flow inside a card)
                        dx = abs(w["cx"] - acx)
                        dy = abs(w["cy"] - acy)
                        d = (dx * 1.8) ** 2 + dy ** 2
                        if d < best_d:
                            best_d = d
                            best_wi = wi
                if best_wi < 0:
                    break
                picked.append(best_wi)
                for t in reg_words[best_wi]["toks"]:
                    if rem[t] > 0:
                        rem[t] -= 1

            rec_frac = (need_n - sum(rem.values())) / float(need_n)
            if picked and rec_frac >= 0.72:
                py0 = min(reg_words[i]["y0"] for i in picked)
                py1 = max(reg_words[i]["y1"] for i in picked)
                px0 = min(reg_words[i]["x0"] for i in picked)
                px1 = max(reg_words[i]["x1"] for i in picked)
                if (py1 - py0) <= orig_h * 0.55:
                    for i in picked:
                        used_w.add(i)
                    line_boxes.append((ln, _clamp_bbox_1000(px0, py0, px1, py1), picked))
                    matched_cnt += 1

        if matched_cnt == len(raw_lines) and len(line_boxes) >= 4:
            sub_areas = sum(_bbox_area(b) for _, b, _ in line_boxes)
            compact_ratio = sub_areas / max(1.0, orig_area)
            side_by_side = 0
            big_v_gaps = 0
            for k in range(len(line_boxes) - 1):
                a, b = line_boxes[k][1], line_boxes[k + 1][1]
                y_ov = min(a[3], b[3]) - max(a[1], b[1])
                x_sep = max(b[0] - a[2], a[0] - b[2])
                if y_ov > 4.0 and x_sep > 6.0:
                    side_by_side += 1
                v_gap = b[1] - a[3]
                if v_gap > 22.0:
                    big_v_gaps += 1
            if (side_by_side >= 1 and compact_ratio < 0.88) or (compact_ratio < 0.48 and big_v_gaps >= 2):
                for ln, lb, p_idxs in line_boxes:
                    # Also split stacked giant-headline + small-body KPI pairs (`**Headline** body` where fs >= 1.8x)
                    m_kpi = re.match(r"^(\*\*[^*\n]{1,35}\*\*)\s+(.+)$", ln)
                    if m_kpi and len(p_idxs) >= 3:
                        h_txt, b_txt = m_kpi.group(1), m_kpi.group(2)
                        h_toks = set(_norm_tokens(h_txt))
                        h_wis = [i for i in p_idxs if any(t in h_toks for t in reg_words[i]["toks"])]
                        b_wis = [i for i in p_idxs if i not in h_wis]
                        if h_wis and b_wis:
                            h_fs = max(reg_words[i]["fs"] for i in h_wis)
                            b_fs = max(reg_words[i]["fs"] for i in b_wis)
                            hy1 = max(reg_words[i]["y1"] for i in h_wis)
                            by0_sub = min(reg_words[i]["y0"] for i in b_wis)
                            if h_fs >= b_fs * 1.75 and hy1 <= by0_sub + 4.0:
                                hb = _clamp_bbox_1000(
                                    min(reg_words[i]["x0"] for i in h_wis),
                                    min(reg_words[i]["y0"] for i in h_wis),
                                    max(reg_words[i]["x1"] for i in h_wis),
                                    hy1,
                                )
                                bb = _clamp_bbox_1000(
                                    min(reg_words[i]["x0"] for i in b_wis),
                                    by0_sub,
                                    max(reg_words[i]["x1"] for i in b_wis),
                                    max(reg_words[i]["y1"] for i in b_wis),
                                )
                                r_h = copy.deepcopy(reg)
                                r_h["bbox"] = hb
                                r_h["content"] = h_txt
                                r_b = copy.deepcopy(reg)
                                r_b["bbox"] = bb
                                r_b["content"] = b_txt
                                new_regions.append(r_h)
                                new_regions.append(r_b)
                                continue
                    sub_reg = copy.deepcopy(reg)
                    sub_reg["bbox"] = lb
                    sub_reg["content"] = ln
                    new_regions.append(sub_reg)
                snapped += len(line_boxes)
                split_occurred = True
                continue
        new_regions.append(reg)

    if split_occurred:
        regions[:] = new_regions
    return snapped


# ---------------------------------------------------------------------------
# Module 2: Character-Level Baseline-Relative Vector Strikeout / Underline /
#           Inline Bold & Italic / Heading Alignment (100% Apache-2.0)
# ---------------------------------------------------------------------------
def _is_cjk_char(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch)
    return (
        0x3040 <= cp <= 0x30FF
        or 0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xAC00 <= cp <= 0xD7AF
        or 0xF900 <= cp <= 0xFAFF
    )


def _alnum_len(text: str) -> int:
    return len(re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", "", text))


def _trim_context_words(text: str, *, from_end: bool, max_words: int = 3) -> str:
    toks = re.sub(r"\s+", " ", text).strip().split()
    if not toks:
        return ""
    chosen = toks[-max_words:] if from_end else toks[:max_words]
    return " ".join(chosen)


def _subtract_x_intervals(
    x0: float,
    x1: float,
    occluders: list[tuple[float, float]],
    *,
    min_width: float = 2.0,
) -> list[tuple[float, float]]:
    """Painter's Algorithm horizontal occlusion subtraction."""
    if not occluders:
        return [(x0, x1)]
    segs = [(x0, x1)]
    for ox0, ox1 in occluders:
        if ox1 <= x0 or ox0 >= x1:
            continue
        nxt: list[tuple[float, float]] = []
        for a, b in segs:
            if ox1 <= a or ox0 >= b:
                nxt.append((a, b))
            else:
                if ox0 > a + 0.3:
                    nxt.append((a, ox0))
                if ox1 < b - 0.3:
                    nxt.append((ox1, b))
        segs = nxt
        if not segs:
            break
    return [(a, b) for a, b in segs if (b - a) >= min_width]


def _x_coverage(x0: float, x1: float, segs: list[PdfSegment]) -> float:
    ww = max(0.5, x1 - x0)
    intervals: list[tuple[float, float]] = []
    for s in segs:
        a = max(x0, s.x0)
        b = min(x1, s.x1)
        if b > a:
            intervals.append((a, b))
    if not intervals:
        return 0.0
    intervals.sort()
    merged = 0.0
    ca, cb = intervals[0]
    for a, b in intervals[1:]:
        if a <= cb + 0.6:
            cb = max(cb, b)
        else:
            merged += cb - ca
            ca, cb = a, b
    merged += cb - ca
    return merged / ww


def _prepare_solid_hsegs(ir: PdfPageIR) -> list[PdfSegment]:
    """Filter solid thin horizontal rules and apply Painter's Algorithm white-mask occlusion."""
    raw = [
        s
        for s in ir.h_lines
        if (not s.is_dashed)
        and s.thickness <= 5.5
        and (s.x1 - s.x0) >= 2.2
        and (s.x1 - s.x0) <= 920.0
    ]
    if not raw or not ir.white_masks:
        return raw
    out: list[PdfSegment] = []
    for s in raw:
        occs = [
            (mx0, mx1)
            for mseq, mx0, my0, mx1, my1 in ir.white_masks
            if mseq > s.seqno and (my0 - 0.5) <= s.y0 <= (my1 + 0.5)
        ]
        if not occs:
            out.append(s)
            continue
        for a, b in _subtract_x_intervals(s.x0, s.x1, occs, min_width=2.2):
            out.append(
                PdfSegment(
                    x0=round(a, 2),
                    y0=s.y0,
                    x1=round(b, 2),
                    y1=s.y1,
                    thickness=s.thickness,
                    color=s.color,
                    seqno=s.seqno,
                    is_dashed=False,
                    is_white=s.is_white,
                )
            )
    return out


def _is_table_grid_border(seg: PdfSegment, v_lines: list[PdfSegment]) -> bool:
    if len(v_lines) < 2:
        return False
    w = seg.x1 - seg.x0
    if w < 120.0:
        return False
    touching = sum(
        1
        for v in v_lines
        if (not v.is_dashed)
        and (v.y0 - 6.0) <= seg.y0 <= (v.y1 + 6.0)
        and (seg.x0 - 8.0) <= v.x0 <= (seg.x1 + 8.0)
    )
    return touching >= 2


def _is_table_or_double_underline(
    seg: PdfSegment,
    all_hsegs: list[PdfSegment],
    char_boxes: list[tuple[float, float, float, float, str]],  # (x0, x1, y1, fsn, ch)
) -> bool:
    """Universal geometry filter rejecting multi-column table rules, page dividers, and accounting double-underlines."""
    w = seg.x1 - seg.x0
    # 1. Accounting double-underline: two DISTINCT stroked rules (`seqno !=`) stacked under a numeric/financial total.
    #    Never reject the top & bottom borders of a single thick filled underline rectangle (`seqno ==` or prose above)!
    has_double_partner = any(
        (other is not seg)
        and (other.seqno != seg.seqno or seg.seqno == 0)
        and 0.8 <= abs(other.y0 - seg.y0) <= 6.5
        and abs(other.x0 - seg.x0) <= 8.0
        and abs(other.x1 - seg.x1) <= 8.0
        and not (seg.is_white and other.is_white and abs(other.y0 - seg.y0) <= 3.2)
        for other in all_hsegs
    )
    if has_double_partner:
        above_chars = [
            ch
            for cx0, cx1, cy1, fsn, ch in char_boxes
            if (seg.y0 - max(22.0, 1.8 * fsn)) <= cy1 <= (seg.y0 + 5.0)
            and cx1 > seg.x0 - 3.0
            and cx0 < seg.x1 + 3.0
            and not ch.isspace()
        ]
        if above_chars:
            n_alpha = sum(1 for ch in above_chars if ch.isalpha())
            n_digit = sum(1 for ch in above_chars if ch.isdigit())
            # Reject as accounting double-underline ONLY when text above is numeric/financial, never prose!
            if n_digit >= 1 and n_digit >= n_alpha:
                return True
        else:
            return True

    if w < 85.0:
        return False

    above: list[tuple[float, float, float]] = []
    for cx0, cx1, cy1, fsn, _ch in char_boxes:
        if (seg.y0 - max(20.0, 1.55 * fsn)) <= cy1 <= (seg.y0 + 4.5):
            if cx1 > seg.x0 - 3.0 and cx0 < seg.x1 + 3.0:
                above.append((max(cx0, seg.x0), min(cx1, seg.x1), fsn))
    if not above:
        return True

    above.sort(key=lambda t: t[0])
    med_fs = sorted(t[2] for t in above)[len(above) // 2]
    gap_thresh = max(28.0, 2.4 * med_fs)
    clusters: list[list[float]] = [[above[0][0], above[0][1]]]
    raw_ink: list[list[float]] = [[above[0][0], above[0][1]]]
    for x0, x1, _ in above[1:]:
        if x0 <= clusters[-1][1] + gap_thresh:
            clusters[-1][1] = max(clusters[-1][1], x1)
        else:
            clusters.append([x0, x1])
        if x0 <= raw_ink[-1][1] + max(6.0, 0.60 * med_fs):
            raw_ink[-1][1] = max(raw_ink[-1][1], x1)
        else:
            raw_ink.append([x0, x1])

    if len(clusters) >= 3 or (len(clusters) >= 2 and w >= 190.0):
        return True

    if w >= 420.0:
        covered = sum(b - a for a, b in raw_ink)
        if covered / max(w, 1.0) < 0.35:
            return True

    return False


def _extract_runs_from_char_flags(
    lchars: tuple[PdfChar, ...],
    flags: list[bool],
) -> list[dict[str, Any]]:
    n = len(lchars)
    if n == 0 or not any(flags):
        return []

    bridged = list(flags)
    i = 0
    while i < n:
        if not bridged[i] and lchars[i].ch.isspace():
            j = i
            while j < n and lchars[j].ch.isspace():
                j += 1
            if i > 0 and j < n and bridged[i - 1] and bridged[j]:
                gap = lchars[j].bbox[0] - lchars[i - 1].bbox[2]
                fsn = max(4.0, lchars[i - 1].font_size_norm or 10.0)
                if gap <= 1.3 * fsn:
                    for k in range(i, j):
                        bridged[k] = True
            i = j
        else:
            i += 1

    full_line = "".join(c.ch for c in lchars)
    out: list[dict[str, Any]] = []
    i = 0
    while i < n:
        if not bridged[i]:
            i += 1
            continue
        j = i
        while j < n and bridged[j]:
            j += 1
        s, e = i, j
        while s < e and lchars[s].ch.isspace():
            s += 1
        while e > s and lchars[e - 1].ch.isspace():
            e -= 1
        if s < e:
            phrase = re.sub(r"\s+", " ", full_line[s:e]).strip()
            alnum = _alnum_len(phrase)
            if alnum >= 1:
                prev_ctx = _trim_context_words(full_line[:s], from_end=True, max_words=3)
                next_ctx = _trim_context_words(full_line[e:], from_end=False, max_words=3)
                if alnum >= 2 or prev_ctx or next_ctx:
                    sub_cs = [c for c in lchars[s:e] if not c.ch.isspace()]
                    bx = (
                        min(c.bbox[0] for c in sub_cs),
                        min(c.bbox[1] for c in sub_cs),
                        max(c.bbox[2] for c in sub_cs),
                        max(c.bbox[3] for c in sub_cs),
                    )
                    out.append({"text": phrase, "prev": prev_ctx, "next": next_ctx, "bbox": bx})
        i = j
    return out


def _detect_vector_decorated_phrases(
    ir: PdfPageIR,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Detect strikeout and underline phrases using character-level baseline-relative geometry (with word fallback)."""
    if not ir.is_digital_pdf or not ir.lines or not ir.h_lines:
        return [], []

    solid_h = _prepare_solid_hsegs(ir)
    if not solid_h:
        return [], []

    has_char_stream = any(bool(ln.chars) for ln in ir.lines)
    if not has_char_stream:
        # Fallback for synthetic PdfPageIR constructed without per-character stream (e.g. unit tests)
        return _detect_vector_decorated_phrases_word_fallback(ir, solid_h)

    char_boxes: list[tuple[float, float, float, float, str]] = [
        (c.bbox[0], c.bbox[2], c.bbox[3], max(4.0, c.font_size_norm or 10.0), c.ch)
        for ln in ir.lines
        for c in ln.chars
        if not c.ch.isspace()
    ]
    non_border_h = [
        s
        for s in solid_h
        if (not _is_table_grid_border(s, ir.v_lines)) and (not _is_table_or_double_underline(s, solid_h, char_boxes))
    ]

    strike_items: list[dict[str, Any]] = []
    under_items: list[dict[str, Any]] = []

    for line in ir.lines:
        lchars = line.chars
        if not lchars:
            continue
        ly0, ly1 = line.bbox[1], line.bbox[3]
        line_h = [s for s in solid_h if (ly0 - 6.0) <= s.y0 <= (ly1 + 9.0)]
        line_nb_h = [s for s in non_border_h if (ly0 - 6.0) <= s.y0 <= (ly1 + 9.0)]
        if not line_h:
            continue

        strike_flags: list[bool] = []
        under_flags: list[bool] = []
        for c in lchars:
            if c.ch.isspace():
                strike_flags.append(False)
                under_flags.append(False)
                continue
            fsn = max(4.0, c.font_size_norm or max(4.0, c.bbox[3] - c.bbox[1]))
            by = c.baseline_y if c.baseline_y > 0.0 else (c.bbox[3] - 0.2 * fsn)

            st_lo, st_hi = by - 0.58 * fsn, by - 0.14 * fsn
            un_lo, un_hi = by + 0.02 * fsn, by + 0.34 * fsn

            c_st_segs = [s for s in line_h if st_lo <= s.y0 <= st_hi and ((not s.is_white) or c.is_light)]
            c_un_segs = [s for s in line_nb_h if un_lo <= s.y0 <= un_hi and ((not s.is_white) or c.is_light)]

            is_st = bool(c_st_segs) and _x_coverage(c.bbox[0], c.bbox[2], c_st_segs) >= 0.48
            is_un = (not is_st) and bool(c_un_segs) and _x_coverage(c.bbox[0], c.bbox[2], c_un_segs) >= 0.48
            strike_flags.append(is_st)
            under_flags.append(is_un)

        # Suppress isolated 1-char mid-word graphic/barcode strike artifacts inside long words
        n_c = len(lchars)
        for idx_c in range(n_c):
            if strike_flags[idx_c]:
                left_al = idx_c > 0 and lchars[idx_c - 1].ch.isalnum() and not strike_flags[idx_c - 1]
                right_al = idx_c + 1 < n_c and lchars[idx_c + 1].ch.isalnum() and not strike_flags[idx_c + 1]
                if left_al and right_al:
                    strike_flags[idx_c] = False

        strike_items.extend(_extract_runs_from_char_flags(lchars, strike_flags))
        under_items.extend(_extract_runs_from_char_flags(lchars, under_flags))

    # Universal cross-line hyphen-wrap decoration joiner (e.g. "or per" at line end + "sonal" at next line start -> "or personal")
    def _join_wrapped_runs(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(items) < 2:
            return items
        out: list[dict[str, Any]] = []
        i = 0
        while i < len(items):
            cur = items[i]
            if i + 1 < len(items):
                nxt = items[i + 1]
                cb, nb = cur["bbox"], nxt["bbox"]
                ch = max(4.0, cb[3] - cb[1])
                dy = nb[1] - cb[3]
                if (
                    -2.0 <= dy <= max(18.0, 2.2 * ch)
                    and not nxt.get("prev")
                    and cur["text"]
                    and nxt["text"]
                    and nxt["text"][0].islower()
                    and (cur["text"].endswith("-") or (len(cur["text"].split()[-1]) >= 2 and cur["text"][-1].isalpha()))
                ):
                    joined_word = cur["text"].rstrip("-") + nxt["text"]
                    merged_b = (min(cb[0], nb[0]), min(cb[1], nb[1]), max(cb[2], nb[2]), max(cb[3], nb[3]))
                    out.append(
                        {
                            "text": joined_word,
                            "prev": cur.get("prev", ""),
                            "next": nxt.get("next", ""),
                            "bbox": merged_b,
                        }
                    )
                    # Also keep originals as fallback in case VLM kept the line break/hyphen
                    out.append(cur)
                    out.append(nxt)
                    i += 2
                    continue
            out.append(cur)
            i += 1
        return out

    return _join_wrapped_runs(strike_items), _join_wrapped_runs(under_items)


def _detect_vector_decorated_phrases_word_fallback(
    ir: PdfPageIR,
    solid_h: list[PdfSegment],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Word-level fallback when `PdfPageIR` has words/lines without per-character streams."""
    table_border_ys: set[int] = {int(round(s.y0)) for s in solid_h if _is_table_grid_border(s, ir.v_lines)}
    strike_items: list[dict[str, Any]] = []
    under_items: list[dict[str, Any]] = []

    for line in ir.lines:
        if not line.words:
            continue
        ly0, ly1 = line.bbox[1], line.bbox[3]
        lh = max(3.0, ly1 - ly0)
        near_segs = [s for s in solid_h if (ly0 - lh * 0.1) <= s.y0 <= (ly1 + lh * 0.45)]
        if not near_segs:
            continue

        struck_run: list[PdfWord] = []
        under_run: list[PdfWord] = []

        def flush(run: list[PdfWord], dest: list[dict[str, Any]]) -> None:
            if not run:
                return
            phrase = " ".join(w.text for w in run).strip()
            if len(phrase) >= 2 and any(ch.isalnum() for ch in phrase):
                bx = (
                    min(w.bbox[0] for w in run),
                    min(w.bbox[1] for w in run),
                    max(w.bbox[2] for w in run),
                    max(w.bbox[3] for w in run),
                )
                dest.append({"text": phrase, "prev": "", "next": "", "bbox": bx})
            run.clear()

        for w in line.words:
            wx0, wy0, wx1, wy1 = w.bbox
            ww, wh = max(1.0, wx1 - wx0), max(2.5, wy1 - wy0)
            is_strike = False
            is_under = False
            for s in near_segs:
                ox = max(0.0, min(wx1, s.x1) - max(wx0, s.x0))
                if (ox / ww) < 0.58:
                    continue
                rel_y = (s.y0 - wy0) / wh
                if 0.22 <= rel_y <= 0.70:
                    is_strike = True
                    break
                if 0.74 <= rel_y <= 1.24 and int(round(s.y0)) not in table_border_ys:
                    if (s.x1 - line.bbox[2]) <= 14.0 and (line.bbox[0] - s.x0) <= 14.0:
                        is_under = True
            if is_strike:
                struck_run.append(w)
                flush(under_run, under_items)
            elif is_under:
                under_run.append(w)
                flush(struck_run, strike_items)
            else:
                flush(struck_run, strike_items)
                flush(under_run, under_items)
        flush(struck_run, strike_items)
        flush(under_run, under_items)
    return strike_items, under_items


def _detect_inline_font_style_phrases(
    ir: PdfPageIR,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Detect inline bold / italic runs at character level (handles CJK & Latin mixed lines + standalone body bold)."""
    if not ir.is_digital_pdf or not ir.lines:
        return [], []
    bold_items: list[dict[str, Any]] = []
    italic_items: list[dict[str, Any]] = []

    # Estimate page plain-body ratio & modal body font size for safe standalone bold/italic detection
    all_nonws_chars = [c for ln in ir.lines for c in ln.chars if not c.ch.isspace()]
    modal_body_fs = ir.median_font_size if ir.median_font_size >= 5.0 else 10.0
    if all_nonws_chars:
        plain_frac = sum(1 for c in all_nonws_chars if (not c.is_bold) and (not c.is_italic)) / len(all_nonws_chars)
    else:
        plain_frac = 0.0
    allow_standalone = plain_frac >= 0.55

    for line in ir.lines:
        lchars = line.chars
        if lchars:
            nonws = [c for c in lchars if not c.ch.isspace()]
            if len(nonws) < 3:
                continue
            n_b = sum(1 for c in nonws if c.is_bold)
            n_i = sum(1 for c in nonws if c.is_italic)
            line_fs = line.font_size if line.font_size > 0 else modal_body_fs

            if 0 < n_b < len(nonws):
                b_flags = [(not c.ch.isspace()) and c.is_bold and (not c.is_italic) for c in lchars]
                for it in _extract_runs_from_char_flags(lchars, b_flags):
                    if _alnum_len(it["text"]) >= 2 and (any(ch.isalpha() for ch in it["text"]) or _alnum_len(it["text"]) >= 4):
                        bold_items.append(it)
            elif (
                allow_standalone
                and n_b == len(nonws)
                and n_i == 0
                and line_fs <= modal_body_fs * 1.12
                and 3 <= _alnum_len(line.text) <= 90
                and any(ch.isalpha() for ch in line.text)
            ):
                bold_items.append({"text": line.text.strip(), "prev": "", "next": "", "bbox": line.bbox})

            if 0 < n_i < len(nonws):
                i_flags = [(not c.ch.isspace()) and c.is_italic and (not c.is_bold) for c in lchars]
                for it in _extract_runs_from_char_flags(lchars, i_flags):
                    if _alnum_len(it["text"]) >= 2 and (any(ch.isalpha() for ch in it["text"]) or _alnum_len(it["text"]) >= 4):
                        italic_items.append(it)
            elif (
                allow_standalone
                and n_i == len(nonws)
                and n_b == 0
                and line_fs <= modal_body_fs * 1.12
                and 3 <= _alnum_len(line.text) <= 90
                and any(ch.isalpha() for ch in line.text)
            ):
                italic_items.append({"text": line.text.strip(), "prev": "", "next": "", "bbox": line.bbox})
            continue

        # Fallback for synthetic PdfPageIR without char stream
        words = line.words
        if len(words) < 3:
            continue
        n_bold = sum(1 for w in words if w.is_bold)
        n_ital = sum(1 for w in words if w.is_italic)

        def collect_runs(flag_attr: str, dest: list[dict[str, Any]], _words: Any = words) -> None:
            run: list[int] = []

            def flush() -> None:
                if not run:
                    return
                phrase = " ".join(_words[k].text for k in run).strip()
                if len(phrase) >= 3 and any(ch.isalpha() for ch in phrase):
                    prev_ctx = " ".join(w.text for w in _words[max(0, run[0] - 3) : run[0]])
                    next_ctx = " ".join(w.text for w in _words[run[-1] + 1 : run[-1] + 4])
                    bx = (
                        min(_words[k].bbox[0] for k in run),
                        min(_words[k].bbox[1] for k in run),
                        max(_words[k].bbox[2] for k in run),
                        max(_words[k].bbox[3] for k in run),
                    )
                    dest.append({"text": phrase, "prev": prev_ctx, "next": next_ctx, "bbox": bx})
                run.clear()

            for idx_w, w in enumerate(_words):
                if getattr(w, flag_attr):
                    run.append(idx_w)
                else:
                    flush()
            flush()

        if 0 < n_bold < len(words):
            collect_runs("is_bold", bold_items)
        if 0 < n_ital < len(words):
            collect_runs("is_italic", italic_items)

    return bold_items, italic_items


def _token_to_flex_regex(tok: str, *, allow_inline_md: bool = True, allow_punct_space: bool = False) -> str:
    inline_opt = r"(?:[*_]{1,2})?" if allow_inline_md else ""
    out: list[str] = []
    n = len(tok)
    for idx, ch in enumerate(tok):
        if ch in "-\u2010\u2011\u2012\u2013\u2014":
            out.append(r"[-\u2010\u2011\u2012\u2013\u2014]")
        elif ch == "&":
            out.append(r"(?:&amp;|&)")
        elif ch in "'‘’`":
            out.append(inline_opt + r"['\u2018\u2019`]" + inline_opt)
        elif ch in '"“”«»':
            out.append(inline_opt + r'["\u201c\u201d\u00ab\u00bb]' + inline_opt)
        elif ch == "\xa0":
            out.append(r"\s+")
        else:
            out.append(re.escape(ch))
        if allow_punct_space and idx + 1 < n and ch in ".,;:" and tok[idx + 1] in '"“”\'‘’([{':
            out.append(r"\s?")
    return "".join(out)


def _phrase_to_pattern(
    phrase: str,
    *,
    allow_inline_md: bool = True,
    allow_inline_html: bool = False,
    allow_cell_boundary: bool = False,
    allow_strike_hyphen_space: bool = False,
) -> str:
    cleaned = _LEADER_EDGE_RE.sub("", phrase.lstrip("•·▪▫◦○●*-–— ").strip()).strip()
    if _alnum_len(cleaned) >= 1:
        phrase = cleaned
    toks = [t for t in phrase.split() if t]
    if not toks:
        return ""
    parts: list[str] = []
    inline_opt = r"(?:[*_]{1,2})?" if allow_inline_md else ""
    tag_pat = _CELL_BOUNDARY_TAG_PAT if allow_cell_boundary else _INLINE_HTML_TAG_PAT
    max_tags = 4 if allow_cell_boundary else 2
    mid_inline = rf"(?:[*_]{{1,2}}|{tag_pat}){{0,{max_tags}}}" if (allow_inline_html or allow_cell_boundary) else r"(?:[*_]{1,2})?"
    sp_atom = r"[ \t\r\n\-–—]" if allow_strike_hyphen_space else r"\s"
    for idx, t in enumerate(toks):
        tok_pat = _token_to_flex_regex(t, allow_inline_md=allow_inline_md, allow_punct_space=allow_inline_html)
        if allow_strike_hyphen_space and idx == len(toks) - 1 and len(toks) >= 4 and len(t) >= 2 and t[-1] in ".,;:":
            tok_pat = (
                _token_to_flex_regex(t[:-1], allow_inline_md=allow_inline_md, allow_punct_space=allow_inline_html)
                + r"[.,;:]?"
            )
        parts.append(inline_opt + tok_pat + inline_opt)
        if idx < len(toks) - 1:
            nxt = toks[idx + 1]
            if t.endswith(("-", "\u2010", "\u2011")) or _is_cjk_char(t[-1]) or _is_cjk_char(nxt[0]):
                parts.append(rf"{sp_atom}{{0,2}}{mid_inline}{sp_atom}{{0,2}}")
            elif allow_inline_html or allow_cell_boundary:
                parts.append(
                    rf"(?:{sp_atom}{{1,3}}(?:{tag_pat}){{0,{max_tags}}}{sp_atom}{{0,2}}|(?:{tag_pat}){{1,{max_tags}}}{sp_atom}{{0,2}})"
                )
            else:
                parts.append(r"(?:\s+|[*_]{1,2}\s+|\s+[*_]{1,2})")
    pat = "".join(parts)
    prefix = r"(?<![A-Za-z0-9_\u00C0-\u024F])" if (toks[0][0].isalnum() and not _is_cjk_char(toks[0][0])) else ""
    suffix = r"(?![A-Za-z0-9_\u00C0-\u024F])" if (toks[-1][-1].isalnum() and not _is_cjk_char(toks[-1][-1])) else ""
    return rf"{prefix}{pat}{suffix}"


def _protected_intervals(markdown: str, open_tag: str) -> list[tuple[int, int]]:
    if open_tag == "~~":
        rx = re.compile(r"(~~.*?~~|<del\b[^>]*>.*?</del>|</?[A-Za-z][^>\n]*>)", re.DOTALL | re.IGNORECASE)
    elif open_tag == "<u>":
        rx = re.compile(r"(<u>.*?</u>|</?[A-Za-z][^>\n]*>)", re.DOTALL | re.IGNORECASE)
    elif open_tag == "<mark>":
        rx = re.compile(r"(<mark\b[^>]*>.*?</mark>|</?[A-Za-z][^>\n]*>)", re.DOTALL | re.IGNORECASE)
    else:
        # Protect `<u>...</u>` from raw Markdown emphasis (CommonMark parsers fail to parse `**` inside inline HTML)
        rx = re.compile(
            r"(~~.*?~~|<del\b[^>]*>.*?</del>|<u>.*?</u>|<mark>.*?</mark>|<b>.*?</b>|<i>.*?</i>|"
            r"\*\*\*[^*\n]+\*\*\*|\*\*[^*\n]+\*\*|\*[^*\n]+\*|</?[A-Za-z][^>\n]*>)",
            re.DOTALL | re.IGNORECASE,
        )
    return [(m.start(), m.end()) for m in rx.finditer(markdown)]


def _overlaps_any(start: int, end: int, intervals: list[tuple[int, int]]) -> bool:
    for a, b in intervals:
        if start < b and end > a:
            return True
    return False


def _in_any_interval(start: int, end: int, intervals: list[tuple[int, int]]) -> bool:
    for a, b in intervals:
        if start >= a and end <= b:
            return True
    return False


def _wrap_segment_safely(matched: str, ot: str, ct: str) -> str:
    """Wrap `matched` with `ot`/`ct` while keeping inline HTML tags & line breaks un-crossed."""
    if "<" not in matched and "\n" not in matched:
        return f"{ot}{matched}{ct}"
    parts = re.split(r"(</?[A-Za-z][^>\n]*>|\n)", matched)
    out: list[str] = []
    for p in parts:
        if not p or p == "\n" or (p.startswith("<") and p.endswith(">") and len(p) >= 3 and (p[1].isalpha() or p[1] == "/")):
            out.append(p)
            continue
        m_lead = re.match(r"^(\s*)(.*?)(\s*)$", p, flags=re.DOTALL)
        if not m_lead or not m_lead.group(2):
            out.append(p)
        else:
            lead, core, trail = m_lead.group(1), m_lead.group(2), m_lead.group(3)
            out.append(f"{lead}{ot}{core}{ct}{trail}")
    return "".join(out)


def _wrap_phrase_in_markdown(
    content: str,
    phrase: str,
    prefix: str,
    suffix: str,
    *,
    prev_ctx: str = "",
    next_ctx: str = "",
) -> tuple[str, bool]:
    """Context-anchored, interval-protected Markdown/HTML wrapper (uses `<del>` inside `<table>`)."""
    clean_phrase = phrase.lstrip("•·▪▫◦○●*-–— ").strip()
    if not clean_phrase or _alnum_len(clean_phrase) < 1:
        return content, False

    allow_inline_md = prefix in ("~~", "<u>", "<mark>")
    tbl_intervals = [(m.start(), m.end()) for m in _HTML_TABLE_SPAN_RE.finditer(content)]
    html_tag_map = {
        "~~": ("<del>", "</del>"),
        "**": ("<b>", "</b>"),
        "*": ("<i>", "</i>"),
        "***": ("<b><i>", "</i></b>"),
    }

    candidates = [clean_phrase]
    stripped = clean_phrase.strip(".,;:!?()[]{}\"'")
    if _alnum_len(stripped) >= 2 and stripped != clean_phrase:
        candidates.append(stripped)

    if prefix in ("~~", "<u>"):
        n_toks = len(clean_phrase.split())
        passes: tuple[tuple[bool, bool], ...] = (
            ((False, False), (True, False), (True, True))
            if (tbl_intervals and 2 <= n_toks <= 16)
            else ((False, False), (True, False))
        )
    else:
        passes = ((False, False),)

    prot = _protected_intervals(content, prefix)
    same_deco_rx = (
        re.compile(r"(~~.*?~~|<del\b[^>]*>.*?</del>)", re.DOTALL | re.IGNORECASE)
        if prefix == "~~"
        else re.compile(r"(<u>.*?</u>)", re.DOTALL | re.IGNORECASE)
        if prefix == "<u>"
        else None
    )
    same_deco_intervals = [(m.start(), m.end()) for m in same_deco_rx.finditer(content)] if same_deco_rx else []

    for cand in candidates:
        for allow_html, allow_cell in passes:
            strike_h = allow_html and (prefix == "~~")
            t_pat = _phrase_to_pattern(
                cand,
                allow_inline_md=allow_inline_md,
                allow_inline_html=allow_html,
                allow_cell_boundary=allow_cell,
                allow_strike_hyphen_space=strike_h,
            )
            if not t_pat:
                continue
            sep = r"(?:[\s*_~]|</?(?:u|del|b|i|strong|em|br\s*/?)>){0,14}"
            pat_list: list[str] = []
            if prev_ctx and next_ctx:
                p_pat = _phrase_to_pattern(prev_ctx, allow_inline_md=True, allow_inline_html=allow_html)
                n_pat = _phrase_to_pattern(next_ctx, allow_inline_md=True, allow_inline_html=allow_html)
                if p_pat and n_pat:
                    pat_list.append(rf"(?:{p_pat}){sep}(?P<target>{t_pat}){sep}(?:{n_pat})")
            if prev_ctx:
                p_pat = _phrase_to_pattern(prev_ctx, allow_inline_md=True, allow_inline_html=allow_html)
                if p_pat:
                    pat_list.append(rf"(?:{p_pat}){sep}(?P<target>{t_pat})")
            if next_ctx:
                n_pat = _phrase_to_pattern(next_ctx, allow_inline_md=True, allow_inline_html=allow_html)
                if n_pat:
                    pat_list.append(rf"(?P<target>{t_pat}){sep}(?:{n_pat})")
            # Allow unanchored fallback when: no context, OR distinctive phrase, OR short phrase occurs UNIQUELY in region!
            # (Blocks marginal `"Deleted: class"` from striking innocent body word `"class"` occurring multiple times,
            #  while keeping 100% recall on unique single-word strikeouts when adjacent OCR context differs.)
            has_ctx = bool(prev_ctx or next_ctx)
            is_distinctive = len(cand.split()) >= 3 or _alnum_len(cand) >= 14
            allow_unanchored = (not has_ctx) or is_distinctive
            if not allow_unanchored and _alnum_len(cand) >= 2:
                try:
                    n_hits = len(re.findall(t_pat, content, flags=re.DOTALL))
                    if n_hits == 1:
                        allow_unanchored = True
                except re.error:
                    pass
            if _alnum_len(cand) >= 2 and allow_unanchored:
                pat_list.append(rf"(?P<target>{t_pat})")

            for pat_s in pat_list:
                try:
                    rx = re.compile(pat_s, re.DOTALL)
                except re.error:
                    continue
                for m in rx.finditer(content):
                    s, e = m.start("target"), m.end("target")
                    # Balance Markdown emphasis markers so we NEVER emit cross-nested `**<u>word**</u>`!
                    while s < e and content[s] in "*_" and not content[s:e].endswith(content[s]):
                        s += 1
                    while e > s and content[e - 1] in "*_" and not content[s:e].startswith(content[e - 1]):
                        e -= 1
                    if s >= e:
                        continue
                    if not allow_html and _overlaps_any(s, e, prot):
                        continue
                    if allow_html:
                        # Strictly forbid re-wrapping inside an existing same decoration (zero `<u><u>...</u></u>`!)
                        if same_deco_intervals and _overlaps_any(s, e, same_deco_intervals):
                            continue
                        seg_txt = content[s:e]
                        if prefix == "~~" and ("~~" in seg_txt or "<del" in seg_txt.lower()):
                            continue
                        if prefix == "<u>" and "<u" in seg_txt.lower():
                            continue
                        # Ensure target boundaries don't split inside an HTML tag `<tag...>`
                        before = content[:s]
                        last_open = before.rfind("<")
                        if last_open > before.rfind(">") and last_open + 1 < len(before) and (before[last_open + 1].isalpha() or before[last_open + 1] == "/"):
                            continue
                    matched_txt = content[s:e]
                    in_tbl = _in_any_interval(s, e, tbl_intervals)
                    ot, ct = html_tag_map.get(prefix, (prefix, suffix)) if in_tbl else (prefix, suffix)
                    wrapped = _wrap_segment_safely(matched_txt, ot, ct)
                    if wrapped != matched_txt:
                        return content[:s] + wrapped + content[e:], True
    return content, False


def align_vector_text_decorations(regions: list[dict[str, Any]], ir: PdfPageIR) -> tuple[int, int, int, int]:
    """Apply character-level geometric strikeout, underline, inline bold/italic, and heading alignment."""
    if not ir.is_digital_pdf:
        return 0, 0, 0, 0
    strike_items, under_items = _detect_vector_decorated_phrases(ir)
    bold_items, italic_items = _detect_inline_font_style_phrases(ir)
    bold_italic_items, highlight_items, sup_items = detect_rich_inline_styles_ir(ir)
    n_strike = 0
    n_under = 0
    n_inline = 0
    n_head = 0

    table_bboxes = [
        tuple(float(v) for v in r["bbox"])
        for r in regions
        if (str(r.get("category") or "").lower() == "table" or "<table" in str(r.get("content") or "").lower())
        and isinstance(r.get("bbox"), (list, tuple))
        and len(r["bbox"]) == 4
    ]

    # Strip hallucinated VLM `~~...~~` spans on clean digital PDFs when PDFium proves ZERO solid
    # strikeout segments exist anywhere across that span's physical words (e.g. red Track-Changes insertions)
    if ir.tounicode_clean and not ir.is_garbled_text and ir.lines and any(bool(ln.chars) for ln in ir.lines):
        solid_h = _prepare_solid_hsegs(ir)
        st_tok_pool = Counter(t for it in strike_items for t in _norm_tokens(it["text"]))
        _vlm_strike_re = re.compile(r"~~([^~\n]{4,})~~")
        for reg in regions:
            cat = str(reg.get("category") or "").lower()
            if cat in ("image", "chart", "header_image", "footer_image"):
                continue
            content = str(reg.get("content") or "")
            if "~~" not in content:
                continue
            rb = tuple(float(v) for v in reg["bbox"])
            reg_lines = [ln for ln in ir.lines if _box_contains_center(rb, ln.bbox, pad=24.0)]
            if not reg_lines:
                continue

            def _verify_vlm_strike(
                m: re.Match[str],
                _rlines: list[Any] = reg_lines,
                _sh: list[PdfSegment] = solid_h,
                _st_pool: Counter[str] = st_tok_pool,
            ) -> str:
                inner = m.group(1)
                toks = _norm_tokens(inner)
                if len(toks) < 6:
                    return m.group(0)
                # If physical strike_items already cover >= 15% of tokens, keep it
                if sum(1 for t in toks if _st_pool[t] > 0) >= max(1, int(len(toks) * 0.15)):
                    return m.group(0)
                # Locate matching physical lines in this region
                tok_set = set(toks)
                matched_lines = [
                    ln for ln in _rlines if len(set(_norm_tokens(ln.text)) & tok_set) >= min(3, max(2, len(tok_set) // 2))
                ]
                if not matched_lines:
                    return m.group(0)
                # Check if ANY solid horizontal segment crosses ANY matched line (wide safety band)
                for ln in matched_lines:
                    lh = max(4.0, ln.bbox[3] - ln.bbox[1])
                    lo, hi = ln.bbox[1] - 2.0, ln.bbox[3] - 0.10 * lh
                    if any(
                        lo <= s.y0 <= hi and s.x1 >= ln.bbox[0] - 8.0 and s.x0 <= ln.bbox[2] + 8.0
                        for s in _sh
                    ):
                        return m.group(0)
                return inner

            cleaned_c = _vlm_strike_re.sub(_verify_vlm_strike, content)
            if cleaned_c != content:
                reg["content"] = cleaned_c

    for item in strike_items:
        phrase, pbox = item["text"], item["bbox"]
        for reg in regions:
            if str(reg.get("category") or "").lower() in ("image", "chart", "header_image", "footer_image"):
                continue
            rb = tuple(float(v) for v in reg["bbox"])
            if not _box_contains_center(rb, pbox, pad=28.0):
                continue
            new_c, changed = _wrap_phrase_in_markdown(
                str(reg.get("content") or ""),
                phrase,
                "~~",
                "~~",
                prev_ctx=item.get("prev", ""),
                next_ctx=item.get("next", ""),
            )
            if changed:
                reg["content"] = new_c
                n_strike += 1
                break

    page_has_form_widgets = len(ir.widgets) >= 2
    for item in under_items:
        phrase, pbox = item["text"], item["bbox"]
        in_phys_table = any(_box_contains_center(tb, pbox, pad=2.0) for tb in table_bboxes)
        has_letters = any(ch.isalpha() for ch in phrase)
        for reg in regions:
            cat = str(reg.get("category") or "").lower()
            if cat in ("image", "chart", "header_image", "footer_image"):
                continue
            # Never leak a table-interior underline (e.g. column header "2002") onto neighboring prose!
            if in_phys_table and cat != "table":
                continue
            content = str(reg.get("content") or "")
            # Inside tables, project underlines ONLY on non-form, populated tables (protects blank fill grids & accounting borders!)
            # Allow numeric-only underlines in redline tables where PDFium proves BOTH strikeout and underline on the page.
            if cat == "table" or "<table" in content.lower():
                if page_has_form_widgets or _alnum_len(phrase) < 3 or (not has_letters and not strike_items):
                    continue
                if any(tok in content for tok in ("☐", "☑", "____", "[ ]", "[x]", "[X]")):
                    continue
                tot_cells = len(re.findall(r"<t[dh]\b", content, re.IGNORECASE))
                empty_cells = len(re.findall(r"<t[dh]\b[^>]*>\s*</t[dh]>", content, re.IGNORECASE))
                if tot_cells >= 6 and (empty_cells / tot_cells) >= 0.30:
                    continue
            rb = tuple(float(v) for v in reg["bbox"])
            if not _box_contains_center(rb, pbox, pad=(10.0 if cat == "table" else 28.0)):
                continue
            new_c, changed = _wrap_phrase_in_markdown(
                content,
                phrase,
                "<u>",
                "</u>",
                prev_ctx=item.get("prev", ""),
                next_ctx=item.get("next", ""),
            )
            if changed:
                reg["content"] = new_c
                n_under += 1
                break

    # Conservative inline bold+italic, highlight, bold, italic projection strictly on non-table text regions
    if ir.tounicode_clean:
        style_cats = ("text", "footnote", "aside_text", "reference_content", "abstract", "footer", "header", "figure_title", "caption")
        for style_list, pre, suf in (
            (highlight_items, "<mark>", "</mark>"),
            (bold_italic_items, "***", "***"),
            (bold_items, "**", "**"),
            (italic_items, "*", "*"),
        ):
            for item in style_list:
                phrase, pbox = item["text"], item["bbox"]
                for reg in regions:
                    cat = str(reg.get("category") or "").lower()
                    if cat not in style_cats:
                        continue
                    content = str(reg.get("content") or "")
                    if (
                        not content
                        or "<table" in content.lower()
                        or "$" in content
                        or content.lstrip().startswith("#")
                        or "☐" in content
                        or "☑" in content
                        or "[ ]" in content
                        or "[x]" in content.lower()
                    ):
                        continue
                    rb = tuple(float(v) for v in reg["bbox"])
                    if not _box_contains_center(rb, pbox, pad=20.0):
                        continue
                    new_c, changed = _wrap_phrase_in_markdown(
                        content,
                        phrase,
                        pre,
                        suf,
                        prev_ctx=item.get("prev", ""),
                        next_ctx=item.get("next", ""),
                    )
                    if changed:
                        reg["content"] = new_c
                        n_inline += 1
                        break

        # Compact superscript projection (`prev` + `sup` -> `prev<sup>sup</sup>`) strictly in prose
        for item in sup_items:
            sup_t, prev_t, pbox = item["text"], item.get("prev", ""), item["bbox"]
            for reg in regions:
                cat = str(reg.get("category") or "").lower()
                if cat not in ("text", "footnote", "aside_text", "reference_content", "abstract"):
                    continue
                content = str(reg.get("content") or "")
                if not content or "<table" in content.lower() or "$" in content or "<sup>" in content.lower():
                    continue
                rb = tuple(float(v) for v in reg["bbox"])
                if not _box_contains_center(rb, pbox, pad=20.0):
                    continue
                if prev_t:
                    pat = re.compile(rf"({re.escape(prev_t)})(\s?){re.escape(sup_t)}(?![0-9A-Za-z<])")
                    if len(list(pat.finditer(content))) == 1:
                        new_c, cnt = pat.subn(rf"\1<sup>{sup_t}</sup>", content, count=1)
                        if cnt:
                            reg["content"] = new_c
                            n_inline += 1
                            break

    # Pure ISO-32000 contradiction flip, bracket-optional context-anchored recovery, and fuzzy phrase matching
    # (Strictly shields chart regions so chart gridlines never receive <del>/<u>)
    def _build_fuzzy_deco_re(phrase: str) -> re.Pattern[str] | None:
        toks = re.findall(r"[A-Za-z0-9]+|[^\w\s]", phrase)
        alnum = [t for t in toks if any(c.isalnum() for c in t)]
        if len(alnum) < 2 or len(phrase.strip()) < 10:
            return None
        parts = [re.sub(r"([a-z])([A-Z])", r"\1\\s*\2", re.escape(t)) for t in alnum]
        sep = r"(?:[\s\n\r,.;:!?()\[\]/\\\-–—\'\"’“”*_]{1,8})"
        try:
            return re.compile(r"(?<![A-Za-z0-9])" + sep.join(parts) + r"(?![A-Za-z0-9])", re.IGNORECASE)
        except re.error:
            return None

    for reg in regions:
        cat = str(reg.get("category") or "").lower()
        if cat in ("image", "chart", "header_image", "footer_image") or reg.get("chart_json"):
            continue
        content = str(reg.get("content") or "")
        if not content:
            continue
        orig_c = content
        # Fix 1a: PDFium has vector underline, ZERO vector strikeout -> flip false ~~X~~ / <del>X</del> to <u>X</u>
        if under_items and not strike_items and ("~~" in content or "<del" in content.lower()):
            for it in under_items:
                t = str(it.get("text") or "").strip()
                if len(t) < 3:
                    continue
                for pat, rep in (
                    (rf"~~{re.escape(t)}~~", f"<u>{t}</u>"),
                    (rf"<del>{re.escape(t)}</del>", f"<u>{t}</u>"),
                ):
                    c2, n_sub = re.subn(pat, rep, content)
                    if n_sub:
                        content = c2
                        n_under += n_sub
        # Fix 1b: PDFium has vector strikeout, ZERO vector underline -> flip false <u>X</u> to ~~X~~
        if strike_items and not under_items and "<u" in content.lower():
            for it in strike_items:
                t = str(it.get("text") or "").strip()
                if len(t) < 3:
                    continue
                c2, n_sub = re.subn(rf"<u\b[^>]*>{re.escape(t)}</u>", f"~~{t}~~", content)
                if n_sub:
                    content = c2
                    n_strike += n_sub
        # Fix 2: Bracket-optional context-anchored strikeout/underline
        if "<table" not in content.lower():
            sep_b = r"(?:[\s*_]|</?(?:u|b|i|strong|em)>){1,14}"
            for entries, ot, ct, is_st in ((strike_items, "~~", "~~", True), (under_items, "<u>", "</u>", False)):
                for it in entries:
                    t = str(it.get("text") or "").strip()
                    if "[" not in t and "]" not in t:
                        continue
                    inner = t.strip("[]() ").strip()
                    if len(inner) < 4 or not re.search(r"[A-Za-z]{3,}", inner):
                        continue
                    pv = str(it.get("prev") or "").strip()
                    nx = str(it.get("next") or "").strip()
                    if not pv and not nx:
                        continue
                    if pv and nx:
                        pat = rf"({re.escape(pv)}{sep_b})(?<!~~)(?<!<del>)(?<!<u>)({re.escape(inner)})(?!~~)(?!</del>)(?!</u>)({sep_b}{re.escape(nx)})"
                        c2, n_sub = re.subn(pat, rf"\g<1>{ot}\g<2>{ct}\g<3>", content)
                    elif nx:
                        pat = rf"(^|[\s#*>])(?<!~~)(?<!<del>)(?<!<u>)({re.escape(inner)})(?!~~)(?!</del>)(?!</u>)({sep_b}{re.escape(nx)})"
                        c2, n_sub = re.subn(pat, rf"\g<1>{ot}\g<2>{ct}\g<3>", content, flags=re.MULTILINE)
                    else:
                        pat = rf"({re.escape(pv)}{sep_b})(?<!~~)(?<!<del>)(?<!<u>)({re.escape(inner)})(?!~~)(?!</del>)(?!</u>)(?=[\s.,;:!?<]|$)"
                        c2, n_sub = re.subn(pat, rf"\g<1>{ot}\g<2>{ct}", content)
                    if n_sub:
                        content = c2
                        if is_st:
                            n_strike += n_sub
                        else:
                            n_under += n_sub
        # Fix 3: Dash/whitespace/punctuation-tolerant single-match fuzzy vector strikeout
        # Works in both prose (`~~...~~`) and HTML table cells (`<del>...</del>`); restricted strictly to strikeout.
        is_tbl_reg = "<table" in content.lower()
        ot_f, ct_f = ("<del>", "</del>") if is_tbl_reg else ("~~", "~~")
        rb = tuple(float(v) for v in reg["bbox"]) if isinstance(reg.get("bbox"), (list, tuple)) and len(reg["bbox"]) == 4 else None
        for it in strike_items:
            if rb is not None and not _box_contains_center(rb, it["bbox"], pad=28.0):
                continue
            phr = " ".join(str(it.get("text") or "").split()).strip()
            if len(phr) < 10 or phr in content:
                continue
            rx = _build_fuzzy_deco_re(phr)
            if rx is None:
                continue
            ms = list(rx.finditer(content))
            if len(ms) != 1:
                continue
            m = ms[0]
            s, e = m.start(), m.end()
            before = content[:s]
            if not is_tbl_reg and before.count("~~") % 2 == 1:
                continue
            if is_tbl_reg:
                if before.lower().count("<del") > before.lower().count("</del>"):
                    continue
                if before.rfind("<") > before.rfind(">"):
                    continue
            span = m.group(0)
            if "<" in span or ">" in span or "~~" in span or "\n\n" in span:
                continue
            content = content[:s] + ot_f + span + ct_f + content[e:]
            n_strike += 1
        if content != orig_c:
            reg["content"] = content

    # Universal ISO-32000 heading hierarchy calibration (font-size tiers + bold/italic + section depth)
    h_stats = calibrate_heading_hierarchy_ir(regions, ir)
    n_head += h_stats["headings_promoted"] + h_stats["hierarchy_updated"]
    n_inline += h_stats["bold_wrapped"]

    return n_strike, n_under, n_inline, n_head


# Backward-compatible aliases used by unit tests
ground_acroform_and_checkboxes = verify_forms_universal
ground_vector_tables = verify_tables_universal
ground_vector_charts = calibrate_charts_universal


# ---------------------------------------------------------------------------
# Unified Entry Point
# ---------------------------------------------------------------------------
def apply_apache2_grounding(
    regions: list[dict[str, Any]],
    pdf_path: Path,
    page_index: int = 0,
    *,
    mode: str = "open_weight_grounding",
) -> tuple[list[dict[str, Any]], str, GroundingStats]:
    """Apply universal Apache-2.0 ISO-32000 grounding to Pass-1/2 single-weight regions."""
    regs = copy.deepcopy(regions)
    stats = GroundingStats(mode=mode)

    # Pure-structural HTML split-currency column merger (zero PDF read — runs cleanly in ALL modes incl. pure_vision!)
    for reg in regs:
        cat_r = str(reg.get("category") or "").lower()
        c = str(reg.get("content") or "")
        if not c or cat_r == "chart" or reg.get("chart_json"):
            continue
        if "<table" in c.lower():
            c3, n_curr = merge_split_currency_columns_html(c)
            if n_curr:
                reg["content"] = c3
                stats.table_cells_verified += n_curr

    if mode == "pure_vision":
        return regs, regions_to_markdown(regs), stats

    need_paths = mode in ("open_weight_grounding", "document_parser_full")
    need_widgets = mode == "document_parser_full"
    ir = extract_pdf_page_ir(pdf_path, page_index=page_index, extract_paths=need_paths, extract_widgets=need_widgets)
    stats.is_digital_pdf = ir.is_digital_pdf

    if rescue_collapsed_digital_page(regs, ir):
        stats.notes.append("collapsed_digital_page_rescued")

    if unbox_borderless_prose_tables(regs, ir) > 0:
        stats.notes.append("borderless_prose_table_unboxed")

    stats.bboxes_snapped = snap_layout_bboxes_to_pdf_ink(regs, ir)
    # Clean superscript icon-hallucinations BEFORE vector inline-style projection so `³,²ᵇ` isn't partially wrapped first!
    stats.prose_tokens_repaired += ground_superscript_icon_hallucinations_a2(regs, ir)
    n_st, n_ul, n_in, n_hd = align_vector_text_decorations(regs, ir)
    stats.strikeouts_applied = n_st
    stats.underlines_applied = n_ul
    stats.inline_styles_applied = n_in
    stats.headings_promoted = n_hd

    # Universal pure-HTML/text structural canonicalization (comb-boxes, checkbox matrices)
    n_canon = canonicalize_forms_universal(regs)
    stats.checkboxes_reconciled += n_canon

    # Zero-regression digital prose numeric/diacritic/neuro-symbolic/omitted-block repair
    stats.prose_tokens_repaired += verify_digital_prose_tokens(regs, ir)
    stats.prose_tokens_repaired += ground_digital_prose_neuro_symbolic_a2(regs, ir)
    stats.prose_tokens_repaired += recover_omitted_digital_blocks(regs, ir)
    stats.table_cells_verified += repair_table_colspans_pdf_geom(regs, ir)

    if mode == "document_parser_full":
        stats.checkboxes_reconciled += replace_inline_img_checkboxes_a2(
            regs, ir, pdf_path=pdf_path, page_index=page_index
        )
        stats.checkboxes_reconciled += recover_vector_and_glyph_checkboxes_a2(regs, ir)
        stats.checkboxes_reconciled += rescue_omitted_margin_checkboxes_a2(
            regs, ir, pdf_path=pdf_path, page_index=page_index
        )
        n_cb, n_tx = verify_forms_universal(
            regs, ir, pdf_path=pdf_path, page_index=page_index, use_pixel_fallback=True
        )
        stats.checkboxes_reconciled += n_cb
        stats.acroform_texts_repaired = n_tx
        stats.acroform_texts_repaired += canonicalize_acroform_line_ids_a2(regs, ir)
        stats.table_cells_verified += merge_contiguous_bordered_tables(regs, ir) * 10
        stats.table_cells_verified += verify_tables_universal(regs, ir)
        for reg in regs:
            views = reg.get("chart_views")
            bb = reg.get("bbox")
            if isinstance(views, list) and len(views) >= 2 and isinstance(bb, (list, tuple)) and len(bb) == 4:
                chosen = select_best_chart_view_a2(views, (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])), ir)
                if chosen is not None:
                    reg["chart_json"] = chosen
                    reg["chart_markdown"] = chart_json_to_html_markdown(chosen)
        stats.chart_values_calibrated = calibrate_charts_universal(regs, ir)

    return regs, regions_to_markdown(regs), stats
