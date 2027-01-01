"""Clean, single-weight OpenAI-compatible vLLM document parser (100% Apache-2.0).

Design guarantees:
  - One single open-weight model endpoint (`vllm serve`), zero LoRA adapters, zero external
    layout detector server.
  - Strictly subset-agnostic: `parse_pdf_page(pdf_path, page_index)` never receives or inspects
    benchmark subset names or filenames.
  - Renders pages and crops solely via Apache-2.0 `pypdfium2` (zero PyMuPDF/fitz).
  - Universal content-driven Pass-2 refinement: crops model-detected `chart` regions (and
    dense/truncated `table` regions) at high DPI and re-queries the exact same single weight.
"""

from __future__ import annotations

import base64
import copy
import html
import io
import json
import math
import re
import statistics
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .apache2_visual_ruler import (
    detect_chart_linear_axes_ir,
    overlay_calibrated_ruler_on_crop,
    overlay_self_calibrated_ruler_from_ticks,
)
from .dualmode_prompts import build_pdf_grounded_chart_prompt, extract_pdf_chart_grounding_ir
from .pdf_page_ir import PdfPageIR, extract_pdf_page_ir, render_pdf_crop_rgb, render_pdf_page_rgb
from .vector_chart_context_a2 import extract_pdf_chart_vector_context_v2_ir
from .vision_refiners import (
    TABLE_CROP_PROMPT,
    close_truncated_html_table,
    detect_chart_subpanels,
    merge_subpanel_chart_objs,
    needs_table_refinement,
    sanitize_table_html_no_th,
    select_better_table_html,
    split_tall_table_bands,
    stitch_banded_table_htmls,
    tighten_bboxes_raster_ink,
)
from .visual_ruler_a2 import needs_legend_expanded_crop

PROMPT_CHART_YTICKS = "List all y-axis tick numbers visible in this image from top to bottom, one per line."
PROMPT_CHART_XTICKS = "List all x-axis tick numbers visible in this image from left to right, one per line."

# Exact universal prompts matched to the single unified 0.85B weight
PROMPT_STRUCTURED_JSON = (
    "Analyze the document structure and extract text content. Return a single JSON array in natural reading order.\n\n"
    "Each element follows this schema:\n"
    '`{"bbox": [x_min, y_min, x_max, y_max], "category": "string", "content": "string"}`\n\n'
    "Rules:\n"
    "1. The bbox coordinates are integers scaled to [0, 1000).\n"
    "2. The category is exactly one of:\n"
    '["abstract", "algorithm", "aside_text", "chart", "content", "display_formula", "doc_title", '
    '"figure_title", "footer", "footer_image", "footnote", "formula_number", "header", "header_image", '
    '"image", "inline_formula", "number", "paragraph_title", "reference_content", "seal", "table", '
    '"text", "vertical_text", "vision_footnote"].\n'
    "3. The content formatting depends on category:\n"
    '- For "footer_image", "header_image", "image", or "chart": write as an HTML image tag '
    '<img src="images/bbox_{x_min}_{y_min}_{x_max}_{y_max}.jpg" />.\n'
    '- For "display_formula" or "inline_formula": write in LaTeX.\n'
    '- For "table": write as a standard HTML `<table>...</table>`.\n'
    "- Otherwise: write in Markdown.\n"
    "4. Output must be strictly valid JSON. Properly escape quotes and special characters inside content."
)

PROMPT_CHART_JSON = (
    "Parse all key information in the chart and output one valid JSON object using exactly this top-level schema:\n"
    '{"title":"","source":"","x_title":"","y_title":"","values":{}}\n\n'
    "Rules:\n"
    "1. Preserve visible title, source, axis titles, series or category labels, x-axis labels, and values without explanation or inference.\n"
    '2. Use the literal string "None" when the chart has no visible value for title, source, or an axis title. '
    "For a dual-axis chart, `y_title` may be an array of two strings in visual order; otherwise it must be one string.\n"
    "3. `values` must be a non-empty object. Preserve the chart hierarchy and encode every scalar data value as a JSON string. "
    'An empty series name may be represented by the key "" when the chart has no visible series label.\n'
    "4. Output JSON only. Do not output Python syntax, Markdown fences, comments, prose, or extra keys."
)

PROMPT_TABLE_CROP = (
    "Parse the table in this cropped image into a single valid HTML <table>...</table> "
    "preserving every row, column, colspan, rowspan, header, and cell value exactly."
)

_CHK_GLYPH_RE = re.compile(r"[☐☑☒✓✔□■]")
_TD_ATTR_RE = re.compile(r"<t[dh]([^>]*)>", re.IGNORECASE)
_CS_RE = re.compile(r"colspan\s*=\s*[\"']?(\d+)", re.IGNORECASE)
_RS_RE = re.compile(r"rowspan\s*=\s*[\"']?(\d+)", re.IGNORECASE)
_TAG_CLEAN_RE = re.compile(r"<[^>]+>")
_WORD_TOK_RE = re.compile(r"[0-9A-Za-z]+")


def _cap_img_side(img: Image.Image, max_side: int = 2200) -> Image.Image:
    w, h = img.size
    m = max(w, h)
    if m <= max_side:
        return img
    sc = max_side / float(m)
    out = img.resize((max(1, int(round(w * sc))), max(1, int(round(h * sc)))), Image.LANCZOS)
    img.close()
    return out


def _encode_pil_png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _table_deterministic_score(html_s: str, pdf_words: list[str] | None = None) -> tuple[float, dict[str, Any]]:
    """0.1ms deterministic structural + pypdfium2 lexical consistency score for HTML tables."""
    hl = html_s.lower()
    has_open = "<table" in hl
    has_close = "</table>" in hl
    rows = re.findall(r"<tr\b[^>]*>.*?</tr>", html_s, re.IGNORECASE | re.DOTALL)
    if not has_open or not rows:
        return 0.0, {"closed": False, "n_rows": 0, "grid_parity": 0.0, "pdf_recall": 0.0, "defect": True}

    carry: dict[int, int] = {}
    widths: list[int] = []
    for row_html in rows:
        col = 0
        occupied: set[int] = set()
        for c_idx, rem in list(carry.items()):
            if rem > 0:
                occupied.add(c_idx)
                carry[c_idx] = rem - 1
            else:
                del carry[c_idx]
        for attrs in _TD_ATTR_RE.findall(row_html):
            while col in occupied:
                col += 1
            cm = _CS_RE.search(attrs)
            rm = _RS_RE.search(attrs)
            cs = max(1, int(cm.group(1))) if cm else 1
            rs = max(1, int(rm.group(1))) if rm else 1
            for k in range(cs):
                occupied.add(col + k)
                if rs > 1:
                    carry[col + k] = max(carry.get(col + k, 0), rs - 1)
            col += cs
        widths.append((max(occupied) + 1) if occupied else 0)

    nonzero = [w for w in widths if w > 0]
    if not nonzero:
        return 0.0, {"closed": has_close, "n_rows": len(rows), "grid_parity": 0.0, "pdf_recall": 0.0, "defect": True}
    modal_w = Counter(nonzero).most_common(1)[0][0]
    exact_rows = sum(1 for w in nonzero if w == modal_w)
    grid_parity = exact_rows / len(nonzero)
    header_ok = nonzero[0] == modal_w

    pdf_recall = 1.0
    bloat_defect = False
    pred_tok_list = _WORD_TOK_RE.findall(_TAG_CLEAN_RE.sub(" ", html_s).lower())
    if pdf_words and len(pdf_words) >= 8:
        pred_toks = Counter(pred_tok_list)
        ref_toks = Counter(w.lower() for w in pdf_words if _WORD_TOK_RE.fullmatch(w))
        tot_ref = sum(ref_toks.values())
        if tot_ref >= 8:
            matched = sum(min(c, pred_toks[k]) for k, c in ref_toks.items())
            pdf_recall = matched / tot_ref
            if tot_ref >= 40 and len(pred_tok_list) > int(2.2 * tot_ref):
                bloat_defect = True

    # Detect autoregressive repeated-row loops (e.g. identical non-empty <tr> emitted 5+ times, >30% of rows)
    row_sigs = [re.sub(r"\s+", " ", _TAG_CLEAN_RE.sub(" ", r)).strip().lower() for r in rows]
    non_empty_sigs = [s for s in row_sigs if len(s) >= 6]
    dup_row_rate = 0.0
    dup_defect = False
    if len(non_empty_sigs) >= 12:
        top_sig, top_cnt = Counter(non_empty_sigs).most_common(1)[0]
        dup_row_rate = (top_cnt - 1) / float(len(non_empty_sigs))
        if top_cnt >= 5 and dup_row_rate > 0.30 and len(top_sig) >= 8:
            dup_defect = True

    closure_s = 1.0 if has_close else 0.30
    hdr_s = 1.0 if header_ok else 0.72
    loop_pen = 0.55 if (dup_defect or bloat_defect) else 1.0
    score = closure_s * loop_pen * (0.45 * grid_parity + 0.15 * hdr_s + 0.40 * pdf_recall)
    defect = (
        (not has_close)
        or (not header_ok)
        or (grid_parity < 0.85)
        or dup_defect
        or bloat_defect
        or (pdf_words is not None and len(pdf_words) >= 24 and pdf_recall < 0.55)
    )
    span_count = sum(
        1
        for attrs in _TD_ATTR_RE.findall(html_s)
        if ((cm := _CS_RE.search(attrs)) and int(cm.group(1)) > 1)
        or ((rm := _RS_RE.search(attrs)) and int(rm.group(1)) > 1)
    )
    num_recall = 1.0
    if pdf_words and len(pdf_words) >= 8:
        ref_nums = Counter(t for w in pdf_words for t in _NUM_RE.findall(w))
        tot_rn = sum(ref_nums.values())
        if tot_rn >= 6:
            pred_nums = Counter(_NUM_RE.findall(_TAG_CLEAN_RE.sub(" ", html_s)))
            num_recall = sum(min(c, pred_nums[k]) for k, c in ref_nums.items()) / float(tot_rn)
    return round(score, 5), {
        "closed": has_close,
        "n_rows": len(rows),
        "modal_w": modal_w,
        "header_ok": header_ok,
        "grid_parity": round(grid_parity, 3),
        "pdf_recall": round(pdf_recall, 3),
        "num_recall": round(num_recall, 3),
        "span_count": span_count,
        "dup_row_rate": round(dup_row_rate, 3),
        "defect": defect,
    }


PROMPT_MARKDOWN = (
    "Extract all readable content from the image in natural human reading order and output the result as a single "
    'Markdown document. For charts or images, represent them using an HTML image tag: '
    '<img src="images/bbox_{left}_{top}_{right}_{bottom}.jpg" />, where left, top, right, bottom are bounding box '
    "coordinates scaled to [0, 1000). Format formulas as LaTeX. Format tables as HTML: <table>...</table>. "
    "Transcribe all other text as standard Markdown. Preserve the original text without translation or paraphrasing."
)

_IMG_TAG_RE = re.compile(r"<img\s+[^>]*>", re.IGNORECASE)
_TABLE_BLOCK_RE = re.compile(r"<table\b.*?</table>", re.IGNORECASE | re.DOTALL)
_TR_RE = re.compile(r"<tr\b", re.IGNORECASE)
_CELL_RE = re.compile(r"<t[dh]\b", re.IGNORECASE)
_NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?")

# Standard Canonical17 layout label mapping for ParseBench visual grounding
_CAT_TO_CANONICAL: dict[str, str] = {
    "doc_title": "Title",
    "paragraph_title": "Section-header",
    "figure_title": "Caption",
    "table": "Table",
    "chart": "Picture",
    "image": "Picture",
    "header_image": "Page-header",
    "footer_image": "Page-footer",
    "header": "Page-header",
    "footer": "Page-footer",
    "number": "Page-footer",
    "footnote": "Footnote",
    "vision_footnote": "Footnote",
    "display_formula": "Formula",
    "inline_formula": "Formula",
    "formula_number": "Formula",
    "seal": "Picture",
    "abstract": "Text",
    "algorithm": "Code",
    "aside_text": "Text",
    "content": "Text",
    "reference_content": "Text",
    "text": "Text",
    "vertical_text": "Text",
}


@dataclass
class CleanPageParseResult:
    regions: list[dict[str, Any]]
    markdown: str
    page_width_px: int
    page_height_px: int
    latency_ms: float
    used_split_rescue: bool = False
    used_markdown_fallback: bool = False
    refined_charts: int = 0
    refined_tables: int = 0
    auto_derotate_cw: int = 0
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _encode_pil_jpeg_b64(img: Image.Image, quality: int = 92) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


_SHORT_LOOP_RE = re.compile(r"(.{4,23}?)\1{23,}", re.DOTALL)
_LONG_LOOP_RE = re.compile(r"(.{24,120}?)\1{4,}", re.DOTALL)
_PURE_TRIVIAL_TD_RE = re.compile(r"^(?:\s*<t[hd]\b[^>]*>\s*(?:0|0\.0|0\.00|-|—|–|n/a|na)?\s*</t[hd]>\s*)+$", re.IGNORECASE)
_EMPTY_CELL_SPAM_RE = re.compile(r"(?:<t[hd][^>]*>\s*</t[hd]>\s*){25,}", re.IGNORECASE)
_TR_UNIT_RE = re.compile(r"<tr\b[^>]*>.*?</tr>", re.IGNORECASE | re.DOTALL)
_TAG_CLEAN_RE = re.compile(r"<[^>]+>")


def _has_repetition_loop(text: str) -> bool:
    """Detect both periodic and irregular autoregressive repetition loops without false positives on HTML tables."""
    if len(text) < 400:
        return False
    tail = text[-1400:]
    ml = _LONG_LOOP_RE.search(tail)
    if ml:
        unit = ml.group(1)
        # Never false-positive on legitimate actuarial/financial table rows of repeated <td>0</td>/<td>-</td> cells
        if not (_PURE_TRIVIAL_TD_RE.fullmatch(unit) and len(ml.group(0)) < 240):
            return True
    m = _SHORT_LOOP_RE.search(tail)
    if m and m.group(1).strip():
        return True
    if _EMPTY_CELL_SPAM_RE.search(tail):
        return True
    # Character 3-gram diversity collapse on non-HTML plain text (catches irregular "A I A A I A..." loops)
    plain = re.sub(r"\s+", " ", _TAG_CLEAN_RE.sub(" ", tail)).strip()
    if len(plain) >= 600:
        trigrams = [plain[i : i + 3] for i in range(len(plain) - 2)]
        if trigrams and (len(set(trigrams)) / len(trigrams)) < 0.095:
            return True
        words = plain.split()
        if len(words) >= 120:
            top_tok, top_cnt = Counter(words).most_common(1)[0]
            if len(top_tok) <= 3 and (top_cnt / len(words)) >= 0.45:
                return True
    # HTML table row-duplication loop guard (catches 50+ identical/near-identical hallucinated <tr> rows)
    if text.lower().count("<tr") >= 40:
        tr_rows = re.findall(r"<tr\b[^>]*>.*?</tr>", text[-16000:], flags=re.IGNORECASE | re.DOTALL)
        if len(tr_rows) >= 36:
            norm_rows = [re.sub(r"\s+", " ", _TAG_CLEAN_RE.sub(" ", r)).strip().lower() for r in tr_rows]
            non_empty = [r for r in norm_rows if len(r) >= 8]
            if len(non_empty) >= 32 and (len(set(non_empty)) / len(non_empty)) < 0.18:
                return True
    return False


def _page_has_dense_ink(img: Image.Image) -> bool:
    """Pure-vision ink-density check (ZERO PDF reads) to detect premature VLM EOS on dense text pages."""
    thumb = img.convert("L")
    thumb.thumbnail((480, 640))
    arr = np.asarray(thumb, dtype=np.float32) < 200.0
    ink_ratio = float(np.mean(arr))
    if ink_ratio < 0.035 or ink_ratio > 0.75:
        return False
    row_ink = arr.mean(axis=1)
    active_rows = int(np.sum(row_ink > 0.04))
    return active_rows >= max(28, int(arr.shape[0] * 0.18))


_DECO_STRIP_RE = re.compile(r"(?:~~|</?u>|\*\*|__|\*|`|#+\s*)", re.IGNORECASE)


def _region_has_interior_thin_h_stroke(page_gray: np.ndarray, bbox: list[float]) -> int:
    """100% pure-vision raster detector for thin (1-4px) horizontal strokes inside a text bbox (ZERO PDF reads).

    Excludes outer bbox borders and full-width divider rules (>88% region width) so box edges and
    decorative separators are filtered out before triggering zoomed single-weight VLM verification.
    """
    h_pg, w_pg = page_gray.shape
    x0 = max(0, int(round(float(bbox[0]) / 1000.0 * w_pg)))
    y0 = max(0, int(round(float(bbox[1]) / 1000.0 * h_pg)))
    x1 = min(w_pg, int(round(float(bbox[2]) / 1000.0 * w_pg)))
    y1 = min(h_pg, int(round(float(bbox[3]) / 1000.0 * h_pg)))
    if (x1 - x0) < 50 or (y1 - y0) < 18:
        return 0
    pad_x = min(8, (x1 - x0) // 10)
    pad_y = min(5, (y1 - y0) // 8)
    crop = page_gray[y0 + pad_y : y1 - pad_y, x0 + pad_x : x1 - pad_x]
    ch, cw = crop.shape
    k_run = max(30, min(46, int(round(w_pg * 0.016))))
    if ch < 10 or cw <= k_run + 2:
        return 0
    dark = crop < 195
    cs = np.cumsum(dark.astype(np.int16), axis=1)
    h_run = (cs[:, k_run:] - cs[:, :-k_run]) == k_run
    pad = np.pad(h_run.astype(np.int16), ((4, 4), (0, 0)), mode="constant")
    vsum = np.cumsum(pad, axis=0)
    vthick = (vsum[7:, :] - vsum[:-7, :])[1 : ch + 1, :]
    thin = h_run & (vthick <= 4)
    row_cov = thin.mean(axis=1)
    thin[row_cov > 0.88, :] = False
    rows = np.where(thin.sum(axis=1) >= 8)[0]
    clusters = 0
    last_y = -999
    for y in rows:
        if int(y) - last_y >= 10:
            clusters += 1
            last_y = int(y)
    return clusters


def _plain_word_overlap(text_a: str, text_b: str) -> float:
    """Symmetric word-bag F1 after stripping Markdown/HTML decoration tags (`~~`, `<u>`, `**`)."""
    wa = re.findall(r"[^\W_]+", _DECO_STRIP_RE.sub("", text_a or "").lower())
    wb = re.findall(r"[^\W_]+", _DECO_STRIP_RE.sub("", text_b or "").lower())
    if not wa or not wb:
        return 0.0
    ca, cb = Counter(wa), Counter(wb)
    inter = sum((ca & cb).values())
    return (2.0 * inter) / float(len(wa) + len(wb))


def _rotate_pil_cw(im: Image.Image, deg_cw: int) -> Image.Image:
    if deg_cw == 90:
        return im.transpose(Image.Transpose.ROTATE_270)
    if deg_cw == 180:
        return im.transpose(Image.Transpose.ROTATE_180)
    if deg_cw == 270:
        return im.transpose(Image.Transpose.ROTATE_90)
    return im


def _inv_bbox_derot_cw(bb: list[float], deg_cw: int) -> list[float]:
    if deg_cw == 0 or not (isinstance(bb, list) and len(bb) == 4):
        return bb
    x0, y0, x1, y1 = [float(v) for v in bb]
    if deg_cw == 90:
        nx0, ny0, nx1, ny1 = y0, 1000.0 - x1, y1, 1000.0 - x0
    elif deg_cw == 180:
        nx0, ny0, nx1, ny1 = 1000.0 - x1, 1000.0 - y1, 1000.0 - x0, 1000.0 - y0
    elif deg_cw == 270:
        nx0, ny0, nx1, ny1 = 1000.0 - y1, x0, 1000.0 - y0, x1
    else:
        return bb
    return [round(max(0.0, min(1000.0, v)), 1) for v in (min(nx0, nx1), min(ny0, ny1), max(nx0, nx1), max(ny0, ny1))]


def _detect_sideways_orientation_score(img: Image.Image) -> float:
    """Return ratio `vertical_proj_var / horizontal_proj_var`; >1.35 indicates 90/270-deg rotated text lines."""
    thumb = img.convert("L")
    thumb.thumbnail((480, 480))
    arr = (np.asarray(thumb, dtype=np.float32) < 190.0).astype(np.float32)
    ink = float(np.mean(arr))
    if ink < 0.008 or ink > 0.70:
        return 1.0
    row_profile = arr.mean(axis=1)
    col_profile = arr.mean(axis=0)
    row_var = float(np.var(row_profile))
    col_var = float(np.var(col_profile))
    return col_var / max(1e-7, row_var)


def _merge_split_table_html(html1: str, html2: str) -> str:
    """Seamlessly merge two consecutive split-band HTML tables while deduplicating overlapping rows."""
    rows1 = _TR_UNIT_RE.findall(html1)
    rows2 = _TR_UNIT_RE.findall(html2)
    if not rows1 or not rows2:
        return html1 + "\n\n" + html2

    def _norm_row(r: str) -> str:
        return re.sub(r"\s+", " ", _TAG_CLEAN_RE.sub(" ", r)).strip().lower()

    tail_sigs = {_norm_row(r) for r in rows1[-12:] if _norm_row(r)}
    head_sigs = {_norm_row(r) for r in rows1[:3] if _norm_row(r)}
    dedup_rows2: list[str] = []
    for idx, r in enumerate(rows2):
        sig = _norm_row(r)
        if not sig:
            continue
        # Skip repeated header rows or overlap-zone rows already captured in Band 1
        if idx < 14 and (sig in tail_sigs or sig in head_sigs):
            continue
        dedup_rows2.append(r)
    if not dedup_rows2:
        return html1
    # Splice dedup_rows2 right before closing </tbody> or </table> of html1
    splice = "\n".join(dedup_rows2)
    low1 = html1.lower()
    idx_tb = low1.rfind("</tbody>")
    if idx_tb >= 0:
        return html1[:idx_tb] + "\n" + splice + "\n" + html1[idx_tb:]
    idx_t = low1.rfind("</table>")
    if idx_t >= 0:
        return html1[:idx_t] + "\n" + splice + "\n" + html1[idx_t:]
    return html1 + "\n" + splice + "\n</table>"


def _strip_code_fence(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _parse_regions_json(raw_text: str) -> list[dict[str, Any]] | None:
    """Parse structured JSON array returned by Prompt 1, tolerating minor trailing debris."""
    s = _strip_code_fence(raw_text)
    if not s:
        return None
    start = s.find("[")
    if start < 0:
        return None
    end = s.rfind("]")
    candidates = [s[start : end + 1]] if end > start else []
    candidates.append(s[start:])

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, list):
                return _sanitize_regions(obj)
        except Exception:
            pass

    # Best-effort recovery of complete region objects before truncation
    objs: list[dict[str, Any]] = []
    dec = json.JSONDecoder()
    idx = start + 1
    n = len(s)
    while idx < n:
        while idx < n and s[idx] in " \t\r\n,":
            idx += 1
        if idx >= n or s[idx] == "]":
            break
        if s[idx] != "{":
            break
        try:
            item, next_idx = dec.raw_decode(s, idx)
            if isinstance(item, dict):
                objs.append(item)
            idx = next_idx
        except Exception:
            break
    sanitized = _sanitize_regions(objs)
    return sanitized if sanitized else None


def _sanitize_regions(raw_items: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        bbox = item.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        try:
            x0, y0, x1, y1 = [float(v) for v in bbox]
        except Exception:
            continue
        x0, x1 = max(0.0, min(1000.0, min(x0, x1))), max(0.0, min(1000.0, max(x0, x1)))
        y0, y1 = max(0.0, min(1000.0, min(y0, y1))), max(0.0, min(1000.0, max(y0, y1)))
        if x1 <= x0 or y1 <= y0:
            continue
        cat = str(item.get("category") or "text").strip().lower()
        content = str(item.get("content") or "")
        out.append({"bbox": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)], "category": cat, "content": content})
    return out


def _repair_truncated_json_object(s: str) -> str | None:
    """Best-effort recovery for trailing commas or mildly truncated JSON objects."""
    cleaned = re.sub(r",\s*([}\]])", r"\1", s).strip()
    if not cleaned.startswith("{"):
        return None
    # Strip trailing incomplete key/value fragment after last comma if unbalanced
    stack: list[str] = []
    in_str = False
    esc = False
    for ch in cleaned:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch in "{[":
                stack.append("}" if ch == "{" else "]")
            elif ch in "}]" and stack and stack[-1] == ch:
                stack.pop()
    if not stack and not in_str:
        return cleaned
    # Try cutting back to last complete key-value pair before closing open containers
    cut = cleaned.rfind(",")
    if cut > 10:
        cand = cleaned[:cut].rstrip(" ,:")
        st2: list[str] = []
        ins = False
        es = False
        for ch in cand:
            if ins:
                if es:
                    es = False
                elif ch == "\\":
                    es = True
                elif ch == '"':
                    ins = False
            else:
                if ch == '"':
                    ins = True
                elif ch in "{[":
                    st2.append("}" if ch == "{" else "]")
                elif ch in "}]" and st2 and st2[-1] == ch:
                    st2.pop()
        if not ins:
            return cand + "".join(reversed(st2))
    return None


def _first_key_wins_loads(s: str) -> Any:
    """Parse JSON keeping the FIRST occurrence of duplicate keys (prevents loop-tail overwrites)."""
    def _hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        d: dict[str, Any] = {}
        for k, v in pairs:
            if k not in d:
                d[k] = v
        return d

    try:
        return json.loads(s, object_pairs_hook=_hook)
    except json.JSONDecodeError:
        s_strip = s.lstrip()
        obj, end_idx = json.JSONDecoder(object_pairs_hook=_hook).raw_decode(s_strip)
        tail = s_strip[end_idx:].strip()
        if not tail or set(tail) <= set("}]"):
            return obj
        raise


def _has_conflicting_dup_keys(raw_s: str) -> bool:
    dup = [False]

    def _hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        d: dict[str, Any] = {}
        for k, v in pairs:
            if k in d:
                if d[k] != v:
                    dup[0] = True
            else:
                d[k] = v
        return d

    try:
        json.loads(raw_s, object_pairs_hook=_hook)
    except Exception:
        return False
    return dup[0]


def _parse_chart_json(raw_text: str) -> dict[str, Any] | None:
    s = _strip_code_fence(raw_text)
    if not s:
        return None
    start = s.find("{")
    if start < 0:
        return None
    end = s.rfind("}")
    cands = [s[start : end + 1]] if end > start else []
    cands.append(s[start:])
    obj: Any = None
    for cand in cands:
        try:
            obj = _first_key_wins_loads(cand)
            break
        except Exception:
            repaired = _repair_truncated_json_object(cand)
            if repaired:
                try:
                    obj = _first_key_wins_loads(repaired)
                    break
                except Exception:
                    pass
    if not isinstance(obj, dict):
        return None
    vals = obj.get("values")
    panels = obj.get("panels")
    if (isinstance(vals, dict) and vals) or (isinstance(panels, dict) and panels):
        return obj
    return None


def _count_chart_scalars(values: Any) -> tuple[int, int]:
    """Return `(total_leaves, numeric_leaves)` in a chart `values` hierarchy."""
    total = 0
    numeric = 0

    def walk(node: Any) -> None:
        nonlocal total, numeric
        if isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
        elif node is not None:
            s = str(node).strip()
            if s and s.lower() != "none":
                total += 1
                if _NUM_RE.search(s):
                    numeric += 1

    walk(values)
    return total, numeric


def _c2h_is_val(v: Any) -> bool:
    return isinstance(v, (str, int, float)) and not isinstance(v, bool) and (not isinstance(v, float) or math.isfinite(v))


def _c2h_fmt(v: Any) -> str:
    if not _c2h_is_val(v):
        return ""
    if isinstance(v, str) and v.strip().lower() in {"none", "null"}:
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def _c2h_title(v: Any) -> str:
    if not isinstance(v, str) or v.strip().lower() in {"", "none", "null", "n/a"}:
        return ""
    return v.strip()


def _c2h_render_table(headers: list[str], rows: list[list[str]], titles: list[str]) -> str:
    if not rows:
        return ""
    cap_txt = " / ".join(t for t in titles if t)
    cap = f"<caption>{html.escape(cap_txt)}</caption>" if cap_txt else ""
    head = "".join(f"<th>{html.escape(c)}</th>" for c in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table>{cap}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>".replace("|", "&#124;")


def _c2h_panel_to_table(titles: list[str], values: dict[str, Any]) -> str:
    if not values:
        return ""
    if all(_c2h_is_val(v) or v is None for v in values.values()):
        return _c2h_render_table(["", ""], [[str(k), _c2h_fmt(v)] for k, v in values.items()], titles)
    tables: list[str] = []
    series: dict[str, dict[str, Any]] = {}
    for name, data in values.items():
        if isinstance(data, list):
            rows = [
                [_c2h_fmt(pt["x"]), _c2h_fmt(pt["y"])]
                for pt in data
                if isinstance(pt, dict) and _c2h_is_val(pt.get("x")) and _c2h_is_val(pt.get("y"))
            ]
            t = _c2h_render_table(["x", "y"], rows, [*titles, str(name)])
            if t:
                tables.append(t)
        elif isinstance(data, dict):
            pts = {str(k): v for k, v in data.items() if _c2h_is_val(v) or v is None}
            nested_subs = {str(k): v for k, v in data.items() if isinstance(v, (dict, list))}
            if pts:
                series[str(name)] = pts
            if nested_subs:
                t_sub = _c2h_panel_to_table([*titles, _c2h_title(str(name))], nested_subs)
                if t_sub:
                    tables.append(t_sub)
    if series:
        cats = list(dict.fromkeys(cat for pts in series.values() for cat in pts))
        rows = [[cat, *(_c2h_fmt(pts.get(cat)) for pts in series.values())] for cat in cats]
        t = _c2h_render_table(["", *series], rows, titles)
        if t:
            tables.append(t)
    return "\n\n".join(tables)


def chart_json_to_html_markdown(chart_obj: dict[str, Any]) -> str:
    """Self-contained Apache-2.0 structured chart JSON to semantic HTML table renderer."""
    if not isinstance(chart_obj, dict):
        return ""
    fig_title = _c2h_title(chart_obj.get("title"))
    add_info = _c2h_title(chart_obj.get("additional_info"))
    fig_ctx = [fig_title, add_info]
    tables: list[str] = []
    panels = chart_obj.get("panels")
    if isinstance(panels, dict) and panels:
        _meta_keys = frozenset({"title", "source", "x_title", "y_title", "additional_info"})
        for pname, panel in panels.items():
            if not isinstance(panel, dict):
                continue
            vals = panel.get("values") or panel.get("series")
            p_title = ""
            if isinstance(vals, dict):
                p_title = _c2h_title(panel.get("title"))
            else:
                direct_vals = {k: v for k, v in panel.items() if k not in _meta_keys and isinstance(v, (dict, list, str, int, float))}
                if direct_vals:
                    vals = direct_vals
            if isinstance(vals, dict) and vals:
                cap_p = p_title or _c2h_title(pname)
                t = _c2h_panel_to_table([*fig_ctx, cap_p], vals)
                if t:
                    tables.append(t)
    else:
        vals = chart_obj.get("values")
        if isinstance(vals, dict) and vals:
            nested_panels = all(
                isinstance(panel, dict) and panel and all(isinstance(s, (dict, list)) for s in panel.values())
                for panel in vals.values()
            )
            if nested_panels:
                for pname, panel in vals.items():
                    t = _c2h_panel_to_table([*fig_ctx, _c2h_title(pname)], panel)
                    if t:
                        tables.append(t)
            else:
                t = _c2h_panel_to_table(fig_ctx, vals)
                if t:
                    tables.append(t)
    return "\n\n".join(tables)



def _find_margin_line_number_indices(regions: list[dict[str, Any]]) -> set[int]:
    """Identify >=6 narrow margin `aside_text` boxes forming a `+5` manuscript line-number column."""
    asides: list[tuple[int, float, int]] = []
    for idx, reg in enumerate(regions):
        if str(reg.get("category") or "").lower() != "aside_text":
            continue
        c = str(reg.get("content") or "").strip()
        bb = reg.get("bbox")
        if not (isinstance(bb, (list, tuple)) and len(bb) == 4):
            continue
        if re.fullmatch(r"\d{1,3}", c) and (float(bb[2]) - float(bb[0])) <= 35.0:
            v = int(c)
            if v % 5 == 0 and 5 <= v <= 200:
                asides.append((idx, float(bb[0]), v))
    if len(asides) < 6:
        return set()
    xs = sorted(a[1] for a in asides)
    med_x = xs[len(xs) // 2]
    col = [a for a in asides if abs(a[1] - med_x) <= 12.0]
    if len(col) < 6:
        return set()
    steps = [col[k + 1][2] - col[k][2] for k in range(len(col) - 1)]
    if sum(1 for s in steps if s == 5) >= 4:
        return {a[0] for a in col}
    return set()


def regions_to_markdown(regions: list[dict[str, Any]]) -> str:
    """Assemble clean reading-order Markdown from structured regions."""
    skip_aside = _find_margin_line_number_indices(regions)
    blocks: list[str] = []
    for r_idx, reg in enumerate(regions):
        if r_idx in skip_aside:
            continue
        cat = str(reg.get("category") or "text").lower()
        if cat in ("header_image", "footer_image", "seal"):
            continue
        chart_json = reg.get("chart_json")
        if isinstance(chart_json, dict) and (chart_json.get("values") or chart_json.get("panels")):
            rendered = chart_json_to_html_markdown(chart_json)
            if rendered.strip():
                blocks.append(rendered.strip())
                continue
        chart_md = reg.get("chart_markdown")
        if isinstance(chart_md, str) and chart_md.strip():
            blocks.append(chart_md.strip())
            continue
        content = str(reg.get("content") or "").strip()
        if not content:
            continue
        if cat in ("image", "chart") and _IMG_TAG_RE.fullmatch(content):
            continue
        blocks.append(content)
    return "\n\n".join(blocks).strip()


def build_parsebench2_record(
    *,
    example_id: str,
    pipeline_name: str,
    result: CleanPageParseResult,
) -> dict[str, Any]:
    """Emit canonical `ParseBench-2` InferenceResult dict directly from `CleanPageParseResult`."""
    items: list[dict[str, Any]] = []
    page_w = float(result.page_width_px or 1700)
    page_h = float(result.page_height_px or 2200)
    for reg in result.regions:
        bbox = reg.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        x0, y0, x1, y1 = [float(v) / 1000.0 for v in bbox]
        bw = max(0.001, min(1.0, x1) - max(0.0, x0))
        bh = max(0.001, min(1.0, y1) - max(0.0, y0))
        bx = max(0.0, min(1.0 - bw, x0))
        by = max(0.0, min(1.0 - bh, y0))
        cat = str(reg.get("category") or "text").lower()
        label = _CAT_TO_CANONICAL.get(cat, "Text")
        md_text = str(reg.get("chart_markdown") or reg.get("content") or "").strip()
        if cat in ("image", "chart") and _IMG_TAG_RE.fullmatch(md_text):
            md_text = ""
        seg = {
            "x": round(bx, 6),
            "y": round(by, 6),
            "w": round(bw, 6),
            "h": round(bh, 6),
            "r": None,
            "label": label,
            "confidence": 1.0,
            "start_index": None,
            "end_index": None,
        }
        items.append(
            {
                "type": label.lower().replace("-", "_"),
                "value": md_text,
                "md": md_text,
                "html": md_text if "<table" in md_text.lower() else "",
                "bbox": dict(seg),
                "layout_segments": [seg],
                "attributes": {},
            }
        )

    now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return {
        "pipeline_name": pipeline_name,
        "product_type": "parse",
        "request": {"example_id": example_id, "product_type": "parse"},
        "started_at": now_iso,
        "completed_at": now_iso,
        "latency_in_ms": int(round(result.latency_ms)),
        "output": {
            "example_id": example_id,
            "pipeline_name": pipeline_name,
            "task_type": "parse",
            "markdown": result.markdown,
            "pages": [{"page_index": 0, "markdown": result.markdown, "text": result.markdown}],
            "grounded_pages": [],
            "layout_pages": [
                {
                    "page_number": 1,
                    "width": page_w,
                    "height": page_h,
                    "md": result.markdown,
                    "text": result.markdown,
                    "items": items,
                    "granular_layers": [],
                    "links": [],
                    "original_orientation_angle": 0,
                    "page_footer_markdown": "",
                    "page_header_markdown": "",
                    "printed_page_number": None,
                    "revisions": [],
                }
            ],
        },
        "raw_output": {},
    }


def build_parsebench2_multipage_record(
    *,
    example_id: str,
    pipeline_name: str,
    page_results: list[CleanPageParseResult],
) -> dict[str, Any]:
    """Emit canonical multi-page `ParseBench-2` InferenceResult dict from a list of `CleanPageParseResult`."""
    if len(page_results) == 1:
        return build_parsebench2_record(example_id=example_id, pipeline_name=pipeline_name, result=page_results[0])

    all_mds: list[str] = []
    pages_out: list[dict[str, Any]] = []
    layout_pages_out: list[dict[str, Any]] = []
    total_lat = 0.0
    for p_idx, res in enumerate(page_results):
        total_lat += float(res.latency_ms)
        sub_rec = build_parsebench2_record(example_id=example_id, pipeline_name=pipeline_name, result=res)
        lp = sub_rec["output"]["layout_pages"][0]
        lp["page_number"] = p_idx + 1
        layout_pages_out.append(lp)
        pages_out.append({"page_index": p_idx, "markdown": res.markdown, "text": res.markdown})
        if res.markdown.strip():
            all_mds.append(res.markdown.strip())

    full_md = "\n\n".join(all_mds).strip()
    now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return {
        "pipeline_name": pipeline_name,
        "product_type": "parse",
        "request": {"example_id": example_id, "product_type": "parse"},
        "started_at": now_iso,
        "completed_at": now_iso,
        "latency_in_ms": int(round(total_lat)),
        "output": {
            "example_id": example_id,
            "pipeline_name": pipeline_name,
            "task_type": "parse",
            "markdown": full_md,
            "pages": pages_out,
            "grounded_pages": [],
            "layout_pages": layout_pages_out,
        },
        "raw_output": {},
    }


def _flatten_leaf_numbers(node: Any, prefix: tuple[str, ...] = ()) -> dict[tuple[str, ...], str]:
    out: dict[tuple[str, ...], str] = {}
    if isinstance(node, dict):
        for k, v in node.items():
            out.update(_flatten_leaf_numbers(v, prefix + (str(k).strip().lower(),)))
    elif isinstance(node, list):
        for idx, v in enumerate(node):
            out.update(_flatten_leaf_numbers(v, prefix + (str(idx),)))
    elif node is not None:
        s = str(node).strip()
        if s and s.lower() != "none":
            out[prefix] = s
    return out


def _fuse_multiview_charts(views: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Peer-corroborated anchor + median leaf fusion across multiple crops from the exact same single weight."""
    valid = [
        v
        for v in views
        if isinstance(v, dict)
        and ((isinstance(v.get("values"), dict) and v["values"]) or (isinstance(v.get("panels"), dict) and v["panels"]))
    ]
    if not valid:
        return None
    if len(valid) == 1:
        return valid[0]
    maps = [_flatten_leaf_numbers(v.get("values") if isinstance(v.get("values"), dict) else v.get("panels")) for v in valid]
    # Prefer view 0 unless another view has >= 3 more peer-corroborated keys
    best_i = 0
    best_corrob = -1
    corrobs: list[int] = []
    for i, mp in enumerate(maps):
        peers = [maps[j] for j in range(len(maps)) if j != i]
        c = sum(1 for k in mp if any(k in p for p in peers))
        corrobs.append(c)
    if corrobs[0] >= 0:
        best_corrob = corrobs[0]
    for i in range(1, len(corrobs)):
        if corrobs[i] >= best_corrob + 3:
            best_i = i
            best_corrob = corrobs[i]

    anchor = json.loads(json.dumps(valid[best_i]))
    peer_maps = [maps[j] for j in range(len(maps)) if j != best_i]

    def _blend(node: Any, prefix: tuple[str, ...] = ()) -> Any:
        if isinstance(node, dict):
            return {k: _blend(v, prefix + (str(k).strip().lower(),)) for k, v in node.items()}
        if isinstance(node, list):
            return [_blend(v, prefix + (str(idx),)) for idx, v in enumerate(node)]
        if isinstance(node, str):
            m0 = _NUM_RE.search(node)
            if not m0:
                return node
            try:
                v0 = float(m0.group(0).replace(",", ""))
            except Exception:
                return node
            vals = [v0]
            for pm in peer_maps:
                ps = pm.get(prefix)
                if not ps:
                    continue
                mp = _NUM_RE.search(ps)
                if not mp:
                    continue
                try:
                    vp = float(mp.group(0).replace(",", ""))
                except Exception:
                    continue
                if abs(vp - v0) <= max(2.0, 0.25 * max(abs(v0), abs(vp))):
                    vals.append(vp)
            if len(vals) >= 3:
                vals.sort()
                med = vals[len(vals) // 2]
                if abs(med - v0) > 1e-9:
                    if "." in m0.group(0):
                        dec = len(m0.group(0).split(".")[1])
                        rep = f"{med:.{dec}f}"
                    else:
                        rep = str(int(round(med)))
                    return node[: m0.start()] + rep + node[m0.end() :]
        return node

    if isinstance(anchor.get("values"), dict):
        anchor["values"] = _blend(anchor["values"])
    elif isinstance(anchor.get("panels"), dict):
        anchor["panels"] = _blend(anchor["panels"])
    return anchor


def _counter_bag_f1(pred_bag: Counter[Any], ref_bag: Counter[Any]) -> float:
    tp = sum((pred_bag & ref_bag).values())
    np_tot = sum(pred_bag.values())
    nr_tot = sum(ref_bag.values())
    if tp == 0 or np_tot == 0 or nr_tot == 0:
        return 0.0
    prec = tp / np_tot
    rec = tp / nr_tot
    return 2.0 * prec * rec / (prec + rec)


def _extract_chart_anchor_bags(chart_obj: dict[str, Any]) -> tuple[Counter[str], Counter[float]]:
    toks: Counter[str] = Counter()
    nums: Counter[float] = Counter()

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                for t in _WORD_TOK_RE.findall(str(k)):
                    if not t.isdigit():
                        toks[t.lower()] += 1
                _walk(v)
        elif isinstance(node, list):
            for v in node:
                _walk(v)
        elif node is not None:
            s = str(node).strip()
            for m in _NUM_RE.findall(s):
                try:
                    nums[round(float(m.replace(",", "")), 4)] += 1
                except Exception:
                    pass
            for t in _WORD_TOK_RE.findall(s):
                if not t.isdigit():
                    toks[t.lower()] += 1

    for fk in ("title", "source", "x_title", "y_title", "values", "panels"):
        if fk in chart_obj:
            _walk(chart_obj[fk])
    return toks, nums


def _extract_pdf_chart_bags(
    ir: PdfPageIR | None,
    bbox: tuple[float, float, float, float],
) -> tuple[Counter[str], Counter[float]]:
    toks: Counter[str] = Counter()
    nums: Counter[float] = Counter()
    if ir is None or not ir.is_digital_pdf or not ir.words:
        return toks, nums
    x0, y0, x1, y1 = bbox
    for w in ir.words:
        cx = 0.5 * (w.bbox[0] + w.bbox[2])
        cy = 0.5 * (w.bbox[1] + w.bbox[3])
        if not ((x0 - 15.0) <= cx <= (x1 + 15.0) and (y0 - 15.0) <= cy <= (y1 + 15.0)):
            continue
        for m in _NUM_RE.findall(w.text):
            try:
                nums[round(float(m.replace(",", "")), 4)] += 1
            except Exception:
                pass
        for t in _WORD_TOK_RE.findall(w.text):
            if not t.isdigit():
                toks[t.lower()] += 1
    return toks, nums


def _parse_chart_scalar_float(s: Any) -> float | None:
    m = _NUM_RE.search(str(s).replace(",", ""))
    if not m:
        return None
    try:
        v = float(m.group(0))
        return v if math.isfinite(v) else None
    except Exception:
        return None


def _pair_chart_value_sim(fmap_a: dict[tuple[str, ...], str], fmap_b: dict[tuple[str, ...], str]) -> float:
    """Symmetric Dice similarity of numeric chart leaves (5% strict / 12.5% half-credit tolerance)."""
    if not fmap_a or not fmap_b:
        return 0.0
    na = {k: v for k, s in fmap_a.items() if (v := _parse_chart_scalar_float(s)) is not None}
    nb = {k: v for k, s in fmap_b.items() if (v := _parse_chart_scalar_float(s)) is not None}
    if not na or not nb:
        return 0.0
    common = set(na) & set(nb)
    if not common:
        return 0.0
    hits = 0.0
    for k in common:
        a, b = na[k], nb[k]
        tol = max(0.05 * max(abs(a), abs(b)), 0.05)
        diff = abs(a - b)
        if diff <= tol:
            hits += 1.0
        elif diff <= 2.5 * tol:
            hits += 0.5
    return (2.0 * hits) / float(len(na) + len(nb))


def _median_blend_fixed_anchor(
    anchor_raw: dict[str, Any],
    peer_fmaps: list[dict[tuple[str, ...], str]],
    *,
    rel_tol: float = 0.22,
    max_peer_spread: float = 0.12,
) -> dict[str, Any]:
    """Low-spread peer-consensus pointwise median fusion preserving anchor schema & formatting."""
    anchor = copy.deepcopy(anchor_raw)

    def _calc(v0: float, prefix: tuple[str, ...]) -> float | None:
        peers: list[float] = []
        for pm in peer_fmaps:
            ps = pm.get(prefix)
            if not ps:
                continue
            vp = _parse_chart_scalar_float(ps)
            if vp is None:
                continue
            if abs(vp - v0) <= max(0.05, rel_tol * max(abs(v0), abs(vp))):
                peers.append(vp)
        if len(peers) < 2:
            return None
        med = float(statistics.median([v0] + peers))
        if abs(med - v0) <= 1e-9:
            return None
        if (max(peers) - min(peers)) > max(0.05, max_peer_spread * max(1.0, abs(med))):
            return None
        return med

    def _blend(node: Any, prefix: tuple[str, ...] = ()) -> Any:
        if isinstance(node, dict):
            return {k: _blend(v, prefix + (str(k).strip().lower(),)) for k, v in node.items()}
        if isinstance(node, list):
            return [_blend(v, prefix + (str(idx),)) for idx, v in enumerate(node)]
        if isinstance(node, (int, float)) and not isinstance(node, bool):
            med = _calc(float(node), prefix)
            if med is not None:
                return int(round(med)) if isinstance(node, int) else round(med, 4)
            return node
        if isinstance(node, str):
            # Never mutate comma-grouped numbers or multi-number compound cells
            if "," in node or len(_NUM_RE.findall(node)) != 1:
                return node
            m0 = _NUM_RE.search(node)
            if not m0:
                return node
            v0 = _parse_chart_scalar_float(m0.group(0))
            if v0 is None:
                return node
            med = _calc(v0, prefix)
            if med is not None:
                raw_num = m0.group(0)
                if "." in raw_num:
                    dec = len(raw_num.split(".")[1])
                    rep = f"{med:.{dec}f}"
                else:
                    rep = str(int(round(med)))
                return node[: m0.start()] + rep + node[m0.end() :]
        return node

    if isinstance(anchor.get("values"), dict):
        anchor["values"] = _blend(anchor["values"])
    elif isinstance(anchor.get("panels"), dict):
        anchor["panels"] = _blend(anchor["panels"])
    return anchor


def _chart_series_lists(node: Any) -> list[list[float]]:
    out: list[list[float]] = []
    if isinstance(node, dict):
        nums: list[float] = []
        for v in node.values():
            if isinstance(v, (dict, list)):
                out.extend(_chart_series_lists(v))
            else:
                fv = _parse_chart_scalar_float(v)
                if fv is not None:
                    nums.append(fv)
        if len(nums) >= 5:
            out.append(nums)
    elif isinstance(node, list):
        for v in node:
            if isinstance(v, (dict, list)):
                out.extend(_chart_series_lists(v))
    return out


def _has_identical_sibling_subdicts(node: Any) -> bool:
    """Detect autoregressive cloned-curve loops (>=4 sibling sub-dicts with >=4 distinct values having identical tuples)."""
    if not isinstance(node, dict):
        return False
    sub_sigs: list[tuple[str, ...]] = []
    for v in node.values():
        if isinstance(v, dict):
            if _has_identical_sibling_subdicts(v):
                return True
            leaf_vals = tuple(
                str(x).strip()
                for x in v.values()
                if not isinstance(x, (dict, list)) and x is not None and str(x).strip().lower() not in ("", "none", "null")
            )
            # Require >=4 DISTINCT values inside each cloned series so real flat scorecards (`[1, 1, 1, 1]`) are never flagged!
            if len(leaf_vals) >= 4 and len(set(leaf_vals)) >= 4:
                sub_sigs.append(leaf_vals)
    if len(sub_sigs) >= 4:
        top_c = Counter(sub_sigs).most_common(1)[0][1]
        if (top_c / float(len(sub_sigs))) >= 0.70:
            return True
    return False


def _count_none_leaves(node: Any) -> int:
    if isinstance(node, dict):
        return sum(_count_none_leaves(v) for v in node.values())
    if isinstance(node, list):
        return sum(_count_none_leaves(v) for v in node)
    if node is None or (isinstance(node, str) and node.strip().lower() in ("", "none", "null")):
        return 1
    return 0


def _chart_is_empty_none(obj: dict[str, Any], fmap: dict[tuple[str, ...], str]) -> bool:
    """Detect charts whose cells are all or >=75% literal `None`/empty with virtually no numeric values."""
    vals = [fv for s in fmap.values() if (fv := _parse_chart_scalar_float(s)) is not None]
    if len(vals) == 0:
        return True
    body = obj.get("values") if isinstance(obj.get("values"), dict) else obj.get("panels")
    n_nones = _count_none_leaves(body)
    return n_nones >= 8 and (len(vals) / float(len(vals) + n_nones)) <= 0.25


def _chart_has_const_collapse(obj: dict[str, Any], fmap: dict[tuple[str, ...], str]) -> bool:
    """Pure-physics stuck-value / constant-value collapse detector for autoregressive chart JSON."""
    vals = [fv for s in fmap.values() if (fv := _parse_chart_scalar_float(s)) is not None]
    if len(vals) >= 6:
        top_c = Counter(round(v, 3) for v in vals).most_common(1)[0][1]
        if (top_c / float(len(vals))) >= 0.75:
            return True
    body = obj.get("values") if isinstance(obj.get("values"), dict) else obj.get("panels")
    for sl in _chart_series_lists(body):
        top_v, top_c = Counter(round(v, 3) for v in sl).most_common(1)[0]
        if abs(top_v) > 1e-6 and top_c >= 5 and (top_c / float(len(sl))) >= 0.80:
            return True
        if abs(top_v) <= 1e-6 and top_c >= 6 and top_c == len(sl):
            return True
    return False


def _chart_is_rep_loop(obj: dict[str, Any], fmap: dict[tuple[str, ...], str]) -> bool:
    raw_s = json.dumps(obj, ensure_ascii=False)
    if len(raw_s) > 22000:
        return True
    vals = [fv for s in fmap.values() if (fv := _parse_chart_scalar_float(s)) is not None]
    if len(vals) >= 20:
        top_c = Counter(round(v, 3) for v in vals).most_common(1)[0][1]
        if (top_c / float(len(vals))) >= 0.85:
            return True
    if len(raw_s) >= 1200:
        chunks = [raw_s[i : i + 40] for i in range(0, len(raw_s) - 40, 40)]
        if chunks and Counter(chunks).most_common(1)[0][1] >= max(8, int(0.35 * len(chunks))):
            return True
    return False


_SYNTHETIC_VP_KEY_RE = re.compile(
    r"\[(?:Y_LEFT|Y_RIGHT|X_AXIS|BAR|LINE)\]|\(#[0-9a-fA-F]{6}\)|\((?:polyline|markers|bars|hbars|vbars|stacked|line|points|area|scatter|bar),\s*n=\d+\)|\bSeries_\d+\b",
    re.IGNORECASE,
)
_PURE_NUM_PCT_KEY_RE = re.compile(r"^[+-]?\s*[$€£¥]?\s*\d+(?:[.,]\d+)*\s*%?$")


def _restore_vector_locked_cells(
    orig_obj: Any,
    cal_obj: Any,
    fused_obj: Any,
    printed_nums: set[float] | None = None,
) -> Any:
    """Strictly preserve every cell snapped by ISO-32000 vector calibration OR verified verbatim in PDF printed numbers."""
    if isinstance(orig_obj, dict) and isinstance(cal_obj, dict) and isinstance(fused_obj, dict):
        out = copy.deepcopy(fused_obj)
        for k, cv in cal_obj.items():
            if k not in out:
                continue
            ov = orig_obj.get(k)
            if isinstance(cv, dict) and isinstance(ov, dict) and isinstance(out[k], dict):
                out[k] = _restore_vector_locked_cells(ov, cv, out[k], printed_nums=printed_nums)
            elif cv != ov:
                out[k] = ov
            elif printed_nums and isinstance(ov, (str, int, float)) and not isinstance(ov, bool):
                m_o = _NUM_RE.search(str(ov))
                if m_o:
                    try:
                        if round(float(m_o.group(0).replace(",", "")), 4) in printed_nums:
                            out[k] = ov
                    except Exception:
                        pass
        return out
    return fused_obj


def _has_synthetic_vecprompt_leak(obj: dict[str, Any]) -> bool:
    """Detect leaked vector-prompt synthetic series names like `Blue(#3050a0) [Y_LEFT]`."""
    found = False

    def _walk(node: Any) -> None:
        nonlocal found
        if found or not isinstance(node, dict):
            return
        for k, v in node.items():
            if _SYNTHETIC_VP_KEY_RE.search(str(k)):
                found = True
                return
            if isinstance(v, dict):
                _walk(v)

    body = obj.get("values") if isinstance(obj.get("values"), dict) else obj.get("panels")
    _walk(body)
    return found


def _leaf_parent_keys(obj: dict[str, Any]) -> list[str]:
    """Collect the innermost row/category keys directly holding scalar values."""
    keys: list[str] = []

    def _walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        for k, v in node.items():
            if isinstance(v, dict):
                _walk(v)
            else:
                ks = str(k).strip()
                if ks:
                    keys.append(ks)

    body = obj.get("values") if isinstance(obj.get("values"), dict) else obj.get("panels")
    _walk(body)
    return keys


def _has_numeric_key_collapse(cand: dict[str, Any], base: dict[str, Any]) -> bool:
    """Block swapping a chart with descriptive text category keys onto pure-numeric/percent tick keys (e.g. `60%`/`70%`)."""
    b_keys = _leaf_parent_keys(base)
    c_keys = _leaf_parent_keys(cand)
    if len(b_keys) < 2 or len(c_keys) < 2:
        return False
    b_alpha = sum(1 for k in b_keys if any(ch.isalpha() for ch in k) and not _PURE_NUM_PCT_KEY_RE.match(k))
    c_num = sum(1 for k in c_keys if _PURE_NUM_PCT_KEY_RE.match(k))
    b_num = sum(1 for k in b_keys if _PURE_NUM_PCT_KEY_RE.match(k))
    return (
        (b_alpha / float(len(b_keys))) >= 0.60
        and (b_num / float(len(b_keys))) <= 0.25
        and (c_num / float(len(c_keys))) >= 0.60
    )


def _select_rover_medoid_regions(
    base_regs: list[dict[str, Any]],
    alt_views: list[tuple[str, list[dict[str, Any]]]],
) -> tuple[list[dict[str, Any]], bool]:
    """Pure-vision multi-view ROVER medoid selector for degraded/scanned pages."""
    from difflib import SequenceMatcher

    def _regs_txt(rs: list[dict[str, Any]]) -> str:
        return "\n".join(str(r.get("content") or "").strip() for r in rs if str(r.get("content") or "").strip())

    cands: list[tuple[str, list[dict[str, Any]], str]] = [("base", base_regs, _regs_txt(base_regs))]
    for nm, vregs in alt_views:
        if not vregs:
            continue
        vtxt = _regs_txt(vregs)
        if not vtxt or _has_repetition_loop(vtxt):
            continue
        cands.append((nm, vregs, vtxt))
    if len(cands) < 3:
        return base_regs, False

    base_len = max(1, len(cands[0][2]))
    scores: list[tuple[float, int, str, list[dict[str, Any]]]] = []
    for i, (nm, regs, txt) in enumerate(cands):
        if i > 0 and (len(txt) < 0.72 * base_len or len(txt) > 1.38 * base_len):
            continue
        sims = [
            SequenceMatcher(None, txt[:4000], otxt[:4000]).quick_ratio()
            for j, (_, _, otxt) in enumerate(cands)
            if j != i
        ]
        scores.append((sum(sims) / max(1, len(sims)), -i, nm, regs))
    if not scores:
        return base_regs, False
    base_sim = next((s[0] for s in scores if s[2] == "base"), 0.0)
    best = max(scores, key=lambda x: (x[0], x[1]))
    if best[2] != "base" and best[0] >= base_sim + 0.015:
        return best[3], True
    return base_regs, False


_ERRBAR_LEAF_KEYS = frozenset({"value", "error", "err", "low", "high", "lower", "upper", "ci", "ci_low", "ci_high", "min", "max", "se", "sd"})
_COLOR_PLACEHOLDER_KEYS = frozenset(
    {"red", "blue", "green", "orange", "purple", "yellow", "gray", "grey", "black", "teal", "cyan", "pink", "brown", "navy", "gold", "violet", "magenta", "olive", "light blue", "dark blue", "light green", "dark green", "light grey", "dark grey"}
)


def _has_errorbar_subdicts(obj: dict[str, Any]) -> bool:
    """Return True when values contain 3-level error-bar/CI sub-dicts (`{'value': x, 'error': y}`)."""
    vals = obj.get("values")
    if not isinstance(vals, dict):
        return False
    hits = 0
    for v1 in vals.values():
        if not isinstance(v1, dict):
            continue
        for v2 in v1.values():
            if isinstance(v2, dict) and v2 and all(not isinstance(v3, dict) for v3 in v2.values()):
                ks = {str(k).strip().lower() for k in v2.keys()}
                if len(ks) >= 2 and (ks & {"error", "err", "lower", "upper", "ci_low", "ci_high"}) and (ks <= _ERRBAR_LEAF_KEYS):
                    hits += 1
    return hits >= 2


def _has_inner_color_placeholder(obj: dict[str, Any]) -> bool:
    """Return True if a chart (values or panels) uses raw color words ('Red', 'Blue') as series keys."""

    def _check_dict(d: Any) -> bool:
        if not isinstance(d, dict) or not d:
            return False
        if any(str(k).strip().lower() in _COLOR_PLACEHOLDER_KEYS for k in d.keys()):
            return True
        for v in d.values():
            if isinstance(v, dict):
                if all(not isinstance(sv, dict) for sv in v.values()):
                    if any(str(sk).strip().lower() in _COLOR_PLACEHOLDER_KEYS for sk in v.keys()):
                        return True
                elif _check_dict(v):
                    return True
        return False

    vals = obj.get("values")
    if isinstance(vals, dict) and _check_dict(vals):
        return True
    panels = obj.get("panels")
    if isinstance(panels, dict) and panels:
        for pv in panels.values():
            if isinstance(pv, dict):
                body = pv.get("values") if isinstance(pv.get("values"), dict) else pv
                if _check_dict(body):
                    return True
    return False


def _has_cross_contaminated_series(obj: dict[str, Any]) -> bool:
    """Return True when a 2D chart puts one outer series name as an inner category key of another series with 0 overlap."""
    vals = obj.get("values")
    if not isinstance(vals, dict) or len(vals) < 2:
        return False
    sub = {
        str(k).strip().lower(): {str(ik).strip().lower() for ik in v.keys()}
        for k, v in vals.items()
        if isinstance(v, dict) and v and all(not isinstance(sv, dict) for sv in v.values())
    }
    if len(sub) < 2:
        return False
    outer_keys = list(sub.keys())
    for i, ki in enumerate(outer_keys):
        for j, kj in enumerate(outer_keys):
            if i == j:
                continue
            if len(kj) >= 4 and kj in sub[ki] and not (sub[ki] & sub[kj]):
                return True
    return False


def _has_numeric_self_echo(obj: dict[str, Any]) -> bool:
    """Return True when >=4 leaf entries echo pure-numeric values as their own category keys (e.g. `'18.9': '18.9'`)."""
    echo = 0
    tot = 0

    def _walk(node: Any) -> None:
        nonlocal echo, tot
        if not isinstance(node, dict):
            return
        for k, v in node.items():
            if isinstance(v, dict):
                _walk(v)
            elif v is not None and not isinstance(v, (list, bool)):
                ks = str(k).strip()
                vs = str(v).strip()
                if ks and vs and vs.lower() not in ("none", "null"):
                    tot += 1
                    kn = _parse_chart_scalar_float(ks)
                    vn = _parse_chart_scalar_float(vs)
                    if kn is not None and vn is not None and _PURE_NUM_PCT_KEY_RE.match(ks) and abs(kn - vn) <= 1e-6:
                        echo += 1

    body = obj.get("values") if isinstance(obj.get("values"), dict) else obj.get("panels")
    _walk(body)
    return echo >= 4 and tot >= 6 and (echo / float(tot)) >= 0.35


def _unwrap_redundant_panel_nesting(obj: dict[str, Any]) -> dict[str, Any]:
    """Unwrap 3-level redundant panel-title nesting inside `panels` (e.g. `panels[pk][ser][pk] -> panels[pk][ser]`)."""
    panels = obj.get("panels")
    if not isinstance(panels, dict) or not panels:
        return obj
    changed = False
    new_panels: dict[str, Any] = {}
    for pk, pv in panels.items():
        if not isinstance(pv, dict):
            new_panels[pk] = pv
            continue
        has_v = isinstance(pv.get("values"), dict)
        body = pv["values"] if has_v else pv
        if not isinstance(body, dict) or not body:
            new_panels[pk] = pv
            continue
        pk_l = str(pk).strip().lower()
        new_body: dict[str, Any] = {}
        p_changed = False
        for sk, sv in body.items():
            if isinstance(sv, dict) and any(isinstance(vv, dict) for vv in sv.values()):
                # Check if inner dict has an entry matching this panel title `pk` (bleed from neighbor panel!)
                match_sub = None
                for ik, iv in sv.items():
                    if isinstance(iv, dict) and str(ik).strip().lower() == pk_l:
                        match_sub = iv
                        break
                if match_sub is not None:
                    new_body[sk] = match_sub
                    p_changed = True
                else:
                    new_body[sk] = sv
            else:
                new_body[sk] = sv
        if p_changed:
            changed = True
            if has_v:
                pv_cp = dict(pv)
                pv_cp["values"] = new_body
                new_panels[pk] = pv_cp
            else:
                new_panels[pk] = new_body
        else:
            new_panels[pk] = pv
    if not changed:
        return obj
    out = dict(obj)
    out["panels"] = new_panels
    return out


def select_best_chart_view_a2(
    views: list[dict[str, Any]],
    bbox: tuple[float, float, float, float],
    ir: PdfPageIR | None,
) -> dict[str, Any] | None:
    """100% Apache-2.0 Pure-Math Multi-View Chart Selector & Low-Spread Median Estimator.

    Tier 1: ISO-32000 Vector-Lock Winner (with dual-Y collapse & inflated-hallucination guards).
    Tier 2: Data-Labeled Digital PDF Dual-Signal Upgrade (with placeholder & tf1 drop guards).
    Tier 3a: Pure-Math Grounded Minimum Bayes Risk (MBR) Consensus over deduplicated views.
    Tier 3b: Low-Spread Peer-Consensus Pointwise Median Fusion on non-printed-label charts.
    """
    valid_all = [
        (_unwrap_redundant_panel_nesting(v) if isinstance(v.get("panels"), dict) else v)
        for v in views
        if isinstance(v, dict)
        and ((isinstance(v.get("values"), dict) and v["values"]) or (isinstance(v.get("panels"), dict) and v["panels"]))
        and "<table" in chart_json_to_html_markdown(v).lower()
    ]
    if not valid_all:
        return None
    if len(valid_all) == 1:
        return valid_all[0]

    # Deduplicate exact identical JSON views (keeps idx 0 = base, prevents double-voting in MBR while tracking multiplicity)
    valid: list[dict[str, Any]] = []
    dup_counts_map: dict[str, int] = {}
    valid_sigs: list[str] = []
    for v in valid_all:
        sig = json.dumps(v, sort_keys=True, ensure_ascii=False)
        if sig not in dup_counts_map:
            dup_counts_map[sig] = 1
            valid.append(v)
            valid_sigs.append(sig)
        else:
            dup_counts_map[sig] += 1
    if len(valid) == 1:
        return valid[0]

    from .vector_chart_engine import score_chart_vector_lock_detailed

    p_toks, p_nums = _extract_pdf_chart_bags(ir, bbox)
    has_p_toks = sum(p_toks.values()) >= 6
    has_p_nums = sum(p_nums.values()) >= 5

    def _has_compound_multi_num_cells(obj: dict[str, Any]) -> bool:
        multi = 0
        tot = 0

        def _walk(node: Any) -> None:
            nonlocal multi, tot
            if isinstance(node, dict):
                for val in node.values():
                    _walk(val)
            elif isinstance(node, str):
                s = node.strip()
                if s:
                    tot += 1
                    if len(_NUM_RE.findall(s)) >= 2:
                        multi += 1

        _walk(obj.get("values") if isinstance(obj.get("values"), dict) else obj.get("panels"))
        return tot >= 3 and multi >= 2 and (multi / float(tot)) >= 0.25

    def _schema_count(obj: dict[str, Any]) -> int:
        if isinstance(obj.get("panels"), dict) and obj["panels"]:
            return len(obj["panels"])
        vals = obj.get("values")
        if isinstance(vals, dict):
            if any(isinstance(x, dict) for x in vals.values()):
                return sum(1 for x in vals.values() if isinstance(x, dict))
            return 1
        return 0

    def _valid_meta(val: Any) -> bool:
        s = str(val or "").strip()
        return bool(s) and s.lower() not in ("none", "null", "n/a")

    def _finalize(winner: dict[str, Any], base_raw: dict[str, Any]) -> dict[str, Any]:
        if winner is base_raw:
            return base_raw
        out = dict(winner)
        for mk in ("title", "source", "x_title", "y_title"):
            if not _valid_meta(out.get(mk)) and _valid_meta(base_raw.get(mk)):
                out[mk] = base_raw[mk]
        return out

    def _is_synthetic_split_panel(obj: dict[str, Any]) -> bool:
        panels = obj.get("panels")
        if not (isinstance(panels, dict) and panels) or isinstance(obj.get("values"), dict):
            return False
        for pk, pv in panels.items():
            if re.fullmatch(r"panel\s*\d+", str(pk).strip(), re.IGNORECASE):
                return True
            if isinstance(pv, dict) and isinstance(pv.get("values"), dict) and "" in pv["values"]:
                return True
        return False

    meta_fallback_raw = valid[0]
    _stripped_synth_base = False
    if _is_synthetic_split_panel(valid[0]):
        clean_pairs = [
            (v, sg)
            for v, sg in zip(valid[1:], valid_sigs[1:], strict=True)
            if isinstance(v.get("values"), dict) and bool(v["values"]) and "panels" not in v
        ]
        if clean_pairs:
            valid = [t[0] for t in clean_pairs]
            valid_sigs = [t[1] for t in clean_pairs]
            _stripped_synth_base = True
            if len(valid) == 1:
                return _finalize(valid[0], meta_fallback_raw)

    scored: list[dict[str, Any]] = []
    is_dual_y_any = False
    for idx, v in enumerate(valid):
        cal_obj, mpts, mser, _, daxes, is_dual_y = score_chart_vector_lock_detailed(v, bbox, ir)
        is_dual_y_any = is_dual_y_any or is_dual_y
        ct, cn = _extract_chart_anchor_bags(_finalize(cal_obj, meta_fallback_raw))
        tf1 = _counter_bag_f1(ct, p_toks) if has_p_toks else 0.0
        nf1 = _counter_bag_f1(cn, p_nums) if has_p_nums else 0.0
        body = v.get("values") if isinstance(v.get("values"), dict) else v.get("panels")
        nc, _ = _count_chart_scalars(body)
        fmap = _flatten_leaf_numbers(body)
        nums_v = [fv for sv in fmap.values() if (fv := _parse_chart_scalar_float(sv)) is not None]
        zero_frac = (sum(1 for fv in nums_v if abs(fv) <= 1e-9) / float(len(nums_v))) if nums_v else 0.0
        mode_frac = (
            Counter(round(fv, 3) for fv in nums_v).most_common(1)[0][1] / float(len(nums_v))
            if nums_v
            else 1.0
        )
        scored.append(
            {
                "idx": idx,
                "dup_count": dup_counts_map.get(valid_sigs[idx], 1),
                "raw": v,
                "cal": cal_obj,
                "vec_leak": _has_synthetic_vecprompt_leak(v),
                "errbar": _has_errorbar_subdicts(v),
                "col_ph": _has_inner_color_placeholder(v),
                "cross_bad": _has_cross_contaminated_series(v),
                "empty_key": isinstance(v.get("values"), dict) and any(str(k).strip() == "" for k in v["values"].keys()),
                "is_g2_leg": str(v.get("_lens_tag") or "") == "g2_shared_legend450",
                "self_echo": _has_numeric_self_echo(v),
                "is_mp": isinstance(v.get("panels"), dict) and bool(v.get("panels")),
                "mpts": mpts,
                "mser": mser,
                "daxes": daxes,
                "m_ratio": float(mpts) / float(max(1, nc)),
                "ct": ct,
                "cn": cn,
                "tf1": tf1,
                "nf1": nf1,
                "dl": 0.70 * nf1 + 0.30 * tf1,
                "nc": nc,
                "n_schema": _schema_count(v),
                "ph": needs_legend_expanded_crop(v),
                "compound": _has_compound_multi_num_cells(v),
                "rep": _chart_is_rep_loop(v, fmap),
                "const": _chart_has_const_collapse(v, fmap),
                "empty_none": _chart_is_empty_none(v, fmap),
                "ident_clone": _has_identical_sibling_subdicts(body),
                "zero_frac": zero_frac,
                "mode_frac": mode_frac,
                "fmap": fmap,
            }
        )

    n = len(scored)
    for i in range(n):
        sims: list[float] = []
        for j in range(n):
            if i == j:
                continue
            st_ij = _counter_bag_f1(scored[i]["ct"], scored[j]["ct"])
            sv_ij = _pair_chart_value_sim(scored[i]["fmap"], scored[j]["fmap"])
            sims.append(0.40 * st_ij + 0.60 * sv_ij)
        scored[i]["mbr"] = sum(sims) / max(1, len(sims))

    if _stripped_synth_base and len(scored) >= 2:
        _anchor_pool = [
            s for s in scored
            if not s["rep"] and not s["const"] and not s["empty_none"] and not s["vec_leak"] and s["nc"] >= 4
        ] or scored
        _best_anc = max(
            _anchor_pool,
            key=lambda s: (
                s["mpts"] >= 4,
                s["mpts"],
                round(s["mbr"] + 0.30 * s["dl"], 3),
                s["nc"],
            ),
        )
        if _best_anc["idx"] != 0:
            _ai = _best_anc["idx"]
            scored[0], scored[_ai] = scored[_ai], scored[0]
            for _k_i, _s_i in enumerate(scored):
                _s_i["idx"] = _k_i
    b = scored[0]
    # Runaway-loop cell-explosion guard: if base exploded to >=100 uncalibrated cells while >=3 peers stay compact (<=20% nc), mark base as loop!
    if b["nc"] >= 100 and b["mpts"] == 0 and len(scored) >= 4:
        compact_peers = [s for s in scored[1:] if 2 <= s["nc"] <= int(0.20 * b["nc"]) and not s["rep"] and not s["vec_leak"]]
        if len(compact_peers) >= 3:
            b["rep"] = True

    def _is_inflated_hallucination(s: dict[str, Any]) -> bool:
        if s["idx"] == 0 or b["nc"] < 4 or b["mpts"] < 4:
            return False
        if s["nc"] > max(b["nc"] + 12, int(b["nc"] * 1.65)):
            return s["m_ratio"] < 0.75
        return False

    def _is_dual_y_collapse(s: dict[str, Any]) -> bool:
        if s["idx"] == 0 or not is_dual_y_any:
            return False
        if s["daxes"] < b["daxes"]:
            return True
        if b["n_schema"] == 2 and s["mser"] >= 2 and s["daxes"] == 1:
            return True
        return False

    def _has_scale_currency_conflict(s: dict[str, Any]) -> bool:
        if s["idx"] == 0:
            return False
        b_leaves = list(b["fmap"].values())
        c_leaves = list(s["fmap"].values())
        if len(b_leaves) < 4 or len(c_leaves) < 4:
            return False
        cur_chars = ("€", "$", "£", "¥")
        b_cur = sum(1 for x in b_leaves if any(ch in str(x) for ch in cur_chars)) / float(len(b_leaves))
        c_cur = sum(1 for x in c_leaves if any(ch in str(x) for ch in cur_chars)) / float(len(c_leaves))
        if b_cur < 0.50 or c_cur >= 0.15:
            return False
        b_nums = sorted(abs(fv) for x in b_leaves if (fv := _parse_chart_scalar_float(x)) is not None and abs(fv) > 0)
        c_nums = sorted(abs(fv) for x in c_leaves if (fv := _parse_chart_scalar_float(x)) is not None and abs(fv) > 0)
        if len(b_nums) < 4 or len(c_nums) < 4:
            return False
        ratio = b_nums[len(b_nums) // 2] / max(1e-9, c_nums[len(c_nums) // 2])
        return ratio >= 20.0 or ratio <= 0.05

    def _is_quantized_vs_base(s: dict[str, Any]) -> bool:
        """Return True if uncalibrated candidate collapsed fine-grained base values into zeros or coarse tick multiples."""
        if s["idx"] == 0 or s["mpts"] > 0 or b["nc"] < 8 or b["rep"] or b["const"]:
            return False
        if s["zero_frac"] >= b["zero_frac"] + 0.30 and s["zero_frac"] >= 0.35 and b["zero_frac"] <= 0.15:
            return True
        b_nums_q = [fv for sv in b["fmap"].values() if (fv := _parse_chart_scalar_float(sv)) is not None]
        s_nums_q = [fv for sv in s["fmap"].values() if (fv := _parse_chart_scalar_float(sv)) is not None]
        if len(b_nums_q) >= 8 and len(s_nums_q) >= 8:
            b_max_q = max(abs(v) for v in b_nums_q)
            if b_max_q >= 150.0:
                b_m50 = sum(1 for v in b_nums_q if abs(v - round(v / 50.0) * 50.0) <= 1e-6) / float(len(b_nums_q))
                s_m50 = sum(1 for v in s_nums_q if abs(v - round(v / 50.0) * 50.0) <= 1e-6) / float(len(s_nums_q))
                b_u = len({round(v, 3) for v in b_nums_q}) / float(len(b_nums_q))
                s_u = len({round(v, 3) for v in s_nums_q}) / float(len(s_nums_q))
                if s_m50 >= 0.85 and b_m50 <= 0.25 and s_u <= 0.80 * b_u:
                    return True
        return False

    def _is_nonbase_mp(s: dict[str, Any]) -> bool:
        return s["idx"] != 0 and s["is_mp"] and not b["is_mp"]

    def _is_degen_vs_base(s: dict[str, Any]) -> bool:
        if s["idx"] == 0:
            return False
        if _is_nonbase_mp(s):
            return True
        if (
            (s["rep"] and not b["rep"])
            or (s["const"] and not b["const"])
            or (s["empty_none"] and not b["empty_none"])
            or (s["ident_clone"] and not b["ident_clone"])
            or (s["self_echo"] and not b["self_echo"])
            or (s["cross_bad"] and not b["cross_bad"])
        ):
            return True
        if _has_scale_currency_conflict(s):
            return True
        if s["nc"] >= 6 and s["zero_frac"] >= 0.60 and b["zero_frac"] <= 0.40:
            return True
        if s["is_g2_leg"] and (s["ph"] or s["col_ph"]):
            return True
        if s["is_g2_leg"] and 2 <= b["n_schema"] <= 4 and s["n_schema"] >= 12 and not b["ph"] and not b["col_ph"]:
            return True
        if _is_quantized_vs_base(s):
            return True
        return False

    # Rule 1: Born-Digital Vector-Lock Winner
    def _passes_rule1_upgrade(s: dict[str, Any]) -> bool:
        if s["idx"] == 0:
            return True
        if s["mpts"] < 4:
            return False
        if (
            (s["vec_leak"] and not b["vec_leak"])
            or (s["ph"] and not b["ph"])
            or (s["col_ph"] and not b["col_ph"])
            or (s["compound"] and not b["compound"])
            or _is_degen_vs_base(s)
        ):
            return False
        if _is_inflated_hallucination(s) or _is_dual_y_collapse(s):
            return False
        # Prevent weak partial vector lock (e.g. 4/44 pts) from discarding a dense valid base chart!
        if s["mpts"] < 8 and s["m_ratio"] < 0.20 and b["nc"] >= 30 and s["nc"] < 0.55 * b["nc"] and not b["rep"]:
            return False
        # Never let a G2 shared-legend crop win if it STILL has placeholder keys or transposes 2..4 series into >=12!
        if s["is_g2_leg"] and (s["ph"] or s["col_ph"]):
            return False
        if s["is_g2_leg"] and 2 <= b["n_schema"] <= 4 and s["n_schema"] >= 12 and not b["ph"] and not b["col_ph"]:
            return False
        if s["n_schema"] < b["n_schema"] and not (
            (b["mpts"] == 0 and s["mpts"] >= 10 and s["m_ratio"] >= 0.50)
            or (s["is_g2_leg"] and s["mpts"] >= max(10, b["mpts"]) and b["n_schema"] >= 8 and 2 <= s["n_schema"] <= 6)
        ):
            return False
        # Full-series vector-lock dominance over partial-series over-interpolated base (never accept ragged column-dropping views!)
        def _is_ragged_2d(obj: dict[str, Any]) -> bool:
            vv = obj.get("values")
            if not isinstance(vv, dict):
                return False
            lens = [len(sv) for sv in vv.values() if isinstance(sv, dict) and sv]
            return len(lens) >= 3 and (max(lens) - min(lens)) >= 1

        if (
            s["mser"] >= b["mser"] + 2
            and s["mpts"] >= 12
            and s["m_ratio"] >= 0.85
            and b["m_ratio"] < 0.80
            and s["n_schema"] >= b["n_schema"]
            and s["tf1"] >= b["tf1"] - 0.08
            and not (_is_ragged_2d(s["raw"]) and not _is_ragged_2d(b["raw"]))
        ):
            return True
        # Error-bar subdict unwrapping: base emitted nested `{value, error}` (mpts==0) while clean flat peer locked vectors!
        if b["errbar"] and not s["errbar"] and b["mpts"] == 0 and s["mpts"] >= 4 and s["n_schema"] >= b["n_schema"] and s["nc"] >= 0.40 * b["nc"]:
            return True
        # Uncalibrated dense-curve hallucination rescue: base has >=120 uncalibrated cells while >=3 same-schema peers lock vectors!
        if (
            b["mpts"] == 0
            and b["nc"] >= 120
            and s["mpts"] >= 10
            and s["n_schema"] >= b["n_schema"]
            and s["nc"] >= 40
            and sum(1 for p in scored[1:] if p["mpts"] >= 10 and p["n_schema"] >= b["n_schema"]) >= 3
        ):
            return True
        if b["ph"] and not s["ph"] and s["mpts"] >= b["mpts"] and s["tf1"] >= b["tf1"]:
            return True
        _b_all_num_outer = (
            isinstance(b["raw"].get("values"), dict)
            and len(b["raw"]["values"]) >= 6
            and all(re.fullmatch(r"\d+", str(k).strip()) for k in b["raw"]["values"].keys())
        )
        if (
            s["is_g2_leg"]
            and not s["empty_key"]
            and not s["ph"]
            and not s["col_ph"]
            and s["mpts"] >= max(10, b["mpts"])
            and s["mser"] >= b["mser"]
            and 2 <= s["n_schema"] <= 6
            and s["nc"] >= int((0.60 if _b_all_num_outer else 0.80) * b["nc"])
            and (b["empty_key"] or _b_all_num_outer or b["n_schema"] >= 8 or s["tf1"] >= b["tf1"] - 0.06)
        ):
            return True
        if b["const"] and not s["const"] and s["mpts"] >= 6 and s["mpts"] >= b["mpts"] + 4:
            return True
        # Massive ISO-32000 vector-lock dominance (e.g. 0->18 or 8->28 physical bar/line vertices locked!)
        if (
            s["mpts"] >= 10
            and s["m_ratio"] >= 0.50
            and (b["mpts"] == 0 or (s["mpts"] >= b["mpts"] + 10 and s["mpts"] >= int(b["mpts"] * 1.9)))
            and s["tf1"] >= max(0.25, b["tf1"] - 0.30)
            and s["nc"] >= 0.75 * b["nc"]
        ):
            return True
        return (
            (
                (s["daxes"] > b["daxes"] and s["mpts"] >= b["mpts"] and s["m_ratio"] >= b["m_ratio"] - 0.05)
                or (s["mpts"] >= b["mpts"] + 4 and s["mpts"] >= int(b["mpts"] * 1.25))
                or (s["mpts"] >= b["mpts"] + 2 and s["m_ratio"] >= 0.55 and s["tf1"] >= b["tf1"])
            )
            and s["tf1"] >= b["tf1"] - 0.04
            and s["nc"] >= 0.80 * b["nc"]
        )

    elig_v = [s for s in scored if _passes_rule1_upgrade(s)]
    best_v = max(
        elig_v,
        key=lambda s: (
            s["daxes"],
            1 if (s["idx"] != 0 and s["mser"] >= b["mser"] + 2 and s["mpts"] >= 12 and s["m_ratio"] >= 0.85 and b["m_ratio"] < 0.80) else 0,
            s["mpts"],
            not s["const"],
            s["mser"],
            int(s["is_g2_leg"] and 2 <= s["n_schema"] <= 6 and not s["empty_key"] and not s["ph"]),
            round(s["tf1"], 3),
            -int(s["ph"]),
            s["nc"],
        ),
    )
    chosen: dict[str, Any] | None = None
    if best_v["idx"] != 0:
        chosen = best_v
    elif b["mpts"] >= 4:
        chosen = b

    # Rule 2: Data-Labeled Digital PDF Dual-Signal Upgrade
    if chosen is None and has_p_nums and not b["rep"] and not b["self_echo"]:
        elig_d = [
            s
            for s in scored
            if not (s["vec_leak"] and not b["vec_leak"])
            and not (s["ph"] and not b["ph"])
            and not (s["compound"] and not b["compound"])
            and not _is_degen_vs_base(s)
            and not _is_dual_y_collapse(s)
            and not _has_numeric_key_collapse(s["raw"], b["raw"])
            and s["n_schema"] >= b["n_schema"]
        ]
        best_d = max(elig_d, key=lambda s: (s["dl"], -int(s["ph"]), s["nc"]))
        if (
            best_d["idx"] != 0
            and best_d["dl"] >= b["dl"] + 0.045
            and best_d["nf1"] >= b["nf1"] + 0.020
            and best_d["nc"] >= 0.75 * b["nc"]
            and (best_d["nf1"] >= 0.20 or best_d["tf1"] >= b["tf1"] - 0.02)
        ):
            chosen = best_d
        elif b["ph"]:
            for s in scored[1:]:
                if (
                    not s["ph"]
                    and not s["col_ph"]
                    and not s["compound"]
                    and not _is_degen_vs_base(s)
                    and not _is_dual_y_collapse(s)
                    and s["n_schema"] >= b["n_schema"]
                    and s["dl"] >= b["dl"] - 0.01
                    and s["nc"] >= 0.80 * b["nc"]
                ):
                    chosen = s
                    break

    # Rule 3a: Pure-Math Grounded Minimum Bayes Risk (MBR) Consensus
    # Never let ungrounded MBR override a greedy base view that already matches >=70% of exact printed PDF numbers!
    if chosen is None and n >= 3 and not b["rep"] and not b["self_echo"] and not (has_p_nums and b["nf1"] >= 0.70):
        elig_m = [
            s
            for s in scored
            if not (s["vec_leak"] and not b["vec_leak"])
            and not (s["ph"] and not b["ph"])
            and not (s["compound"] and not b["compound"])
            and not _is_degen_vs_base(s)
            and not _is_dual_y_collapse(s)
            and not _has_numeric_key_collapse(s["raw"], b["raw"])
            and s["n_schema"] >= b["n_schema"]
            and s["nc"] >= 0.75 * b["nc"]
            and (b["nc"] < 4 or s["nc"] <= max(b["nc"] + 15, int(b["nc"] * 1.8)))
        ]
        if elig_m:
            best_m = max(
                elig_m,
                key=lambda s: (
                    round(s["mbr"] + 0.25 * s["tf1"] + 0.20 * s["nf1"], 4),
                    -int(s["ph"]),
                    s["nc"],
                ),
            )
            if best_m["idx"] != 0:
                margin = best_m["mbr"] - b["mbr"]
                nf_ok = (
                    (best_m["nf1"] >= b["nf1"])
                    if (has_p_nums and b["nf1"] >= 0.20)
                    else (best_m["nf1"] >= b["nf1"] - 0.015)
                )
                if (
                    (b["ph"] and not best_m["ph"] and best_m["mbr"] >= b["mbr"] - 0.02 and nf_ok)
                    or (margin >= 0.025 and best_m["tf1"] >= b["tf1"] - 0.015 and nf_ok)
                ):
                    chosen = best_m

    if chosen is None:
        chosen = b

    # Rule 3c: Pure-Physics All-None / Cloned-Curve / Constant-Collapse & RANSAC Completeness Rescue
    # Tier 3c-1: All-`None` / empty-numeric chart rescued by ANY non-empty non-loop view (even a single valid view!)
    non_empty_sc = [s for s in scored if (not s["empty_none"]) and (not s["rep"]) and (not s["ident_clone"]) and s["nc"] >= 4]
    if chosen["empty_none"] and non_empty_sc:
        elig_ne = [s for s in non_empty_sc if not _is_dual_y_collapse(s)] or non_empty_sc
        chosen = max(
            elig_ne,
            key=lambda s: (
                not s["const"],
                s["mpts"] >= 4,
                round(s["dl"], 3),
                -int(s["ph"]),
                s["nc"],
            ),
        )

    healthy_sc = [
        s
        for s in scored
        if (not s["rep"])
        and (not s["const"])
        and (not s["empty_none"])
        and (not s["ident_clone"])
        and (not s["vec_leak"])
        and (not s["self_echo"])
        and (not s["cross_bad"])
        and (not _is_nonbase_mp(s))
        and s["nc"] >= 2
    ]
    # Tier 3c-1b: Runaway-loop OR self-echo numeric-key rescue when chosen has 0 vector locks
    _rep_pool = list(healthy_sc)
    if chosen["rep"]:
        # For runaway-loop bases, also allow richly varying multi-series peers (mode_frac <= 0.45, nc >= 40)
        # where 1 minor flat sub-series triggered per-series `const`, so a tiny 15-cell collapse never wins!
        _seen_idx = {s["idx"] for s in _rep_pool}
        for s in scored:
            if (
                s["idx"] not in _seen_idx
                and not s["rep"]
                and not s["empty_none"]
                and not s["ident_clone"]
                and not s["vec_leak"]
                and not s["self_echo"]
                and not _is_nonbase_mp(s)
                and s["nc"] >= 40
                and s["mode_frac"] <= 0.45
            ):
                _rep_pool.append(s)
                _seen_idx.add(s["idx"])
    if (chosen["rep"] or chosen["self_echo"]) and chosen["mpts"] == 0 and _rep_pool:
        same_sch = [s for s in _rep_pool if s["n_schema"] >= chosen["n_schema"]] or _rep_pool
        # If >=2 healthy peers (counting identical-lens multiplicity!) agree at substantial completeness (nc >= 40),
        # filter out tiny collapsed outliers (<25% median nc)!
        _big_peers = [s for s in same_sch if s["nc"] >= 40]
        if sum(s["dup_count"] for s in _big_peers) >= 2:
            _big_ncs = [s["nc"] for s in _big_peers for _ in range(s["dup_count"])]
            _med_big = float(statistics.median(_big_ncs))
            _non_tiny = [s for s in same_sch if s["nc"] >= int(0.25 * _med_big)]
            if _non_tiny:
                same_sch = _non_tiny
        chosen = max(
            same_sch,
            key=lambda s: (
                s["mpts"] >= 4,
                s["dup_count"] >= 2,
                round(
                    (
                        sum(_pair_chart_value_sim(s["fmap"], p["fmap"]) for p in same_sch if p["idx"] != s["idx"])
                        / max(1, len(same_sch) - 1)
                        if len(same_sch) >= 2
                        else 0.0
                    )
                    + 0.40 * s["dl"]
                    + 0.20 * s["tf1"],
                    3,
                ),
                -int(s["ph"]),
                s["nc"],
            ),
        )
    # Tier 3c-2: Cloned-curve autoregressive loop (`ident_clone`, >=4 sibling dicts with >=4 distinct values identical)
    elif chosen["ident_clone"] and len(healthy_sc) >= 2:
        elig_cl = [
            s
            for s in healthy_sc
            if not _is_dual_y_collapse(s)
            and (s["n_schema"] >= chosen["n_schema"] or chosen["n_schema"] >= 12)
        ]
        if len(elig_cl) >= 2:
            chosen = max(
                elig_cl,
                key=lambda s: (
                    s["mpts"] >= 4,
                    sum(_pair_chart_value_sim(s["fmap"], p["fmap"]) for p in elig_cl if p["idx"] != s["idx"])
                    / max(1, len(elig_cl) - 1),
                    s["nc"],
                ),
            )
    # Tier 3c-2b: Global single-value collapse (`mode_frac >= 0.75`, `nc >= 6`, e.g. entire chart stuck at `0` or `-0.05`)
    elif chosen["mpts"] < 4 and chosen["nf1"] < 0.40 and chosen["nc"] >= 6 and chosen["mode_frac"] >= 0.75:
        diverse_g = [
            s
            for s in healthy_sc
            if s["mode_frac"] <= 0.45
            and s["nc"] >= max(4, int(0.50 * chosen["nc"]))
            and not _is_dual_y_collapse(s)
            and not (s["ph"] and not chosen["ph"])
        ]
        if len(diverse_g) >= 2:
            chosen = max(
                diverse_g,
                key=lambda s: (
                    s["mpts"] >= 4,
                    round(
                        sum(_pair_chart_value_sim(s["fmap"], p["fmap"]) for p in diverse_g if p["idx"] != s["idx"])
                        / max(1, len(diverse_g) - 1)
                        + 0.30 * s["dl"],
                        4,
                    ),
                    s["nc"],
                ),
            )
        elif len(diverse_g) == 1 and (diverse_g[0]["mpts"] >= 4 or diverse_g[0]["dl"] >= chosen["dl"] + 0.08):
            chosen = diverse_g[0]
    # Tier 3c-3: Single-series constant/stuck-value collapse (never override vector-locked charts!)
    elif len(healthy_sc) >= 2 and chosen["const"] and chosen["m_ratio"] < 0.50:
        conserved = [
            s
            for s in healthy_sc
            if int(0.90 * chosen["nc"]) <= s["nc"] <= max(30, int(3.0 * max(1, chosen["nc"])))
            and s["mpts"] >= chosen["mpts"]
            and not _is_dual_y_collapse(s)
            and (not (chosen["zero_frac"] >= 0.65) or s["zero_frac"] <= 0.35)
        ]
        if len(conserved) >= 2:
            chosen = max(
                conserved,
                key=lambda s: (
                    sum(_pair_chart_value_sim(s["fmap"], p["fmap"]) for p in conserved if p["idx"] != s["idx"])
                    / max(1, len(conserved) - 1),
                    s["nc"],
                ),
            )
    # Tier 3c-4: Independent Pure-Math RANSAC Completeness Rescue (>=3 agreeing peers with >=1.35x & +8 pts)
    if len(healthy_sc) >= 3 and chosen["mpts"] < 4:
        best_cl_cand: dict[str, Any] | None = None
        best_cl_sc = -1.0
        for i_h, sh in enumerate(healthy_sc):
            nbrs = [
                p
                for j_h, p in enumerate(healthy_sc)
                if i_h == j_h or _pair_chart_value_sim(sh["fmap"], p["fmap"]) >= 0.70
            ]
            if len(nbrs) < 3 or _is_dual_y_collapse(sh):
                continue
            pair_sims = [
                _pair_chart_value_sim(nbrs[a]["fmap"], nbrs[b]["fmap"])
                for a in range(len(nbrs))
                for b in range(a + 1, len(nbrs))
            ]
            med_in = float(statistics.median(pair_sims)) if pair_sims else 0.0
            if med_in < 0.70:
                continue
            cur_sims = [_pair_chart_value_sim(chosen["fmap"], p["fmap"]) for p in nbrs]
            if max(cur_sims) > 0.35:
                continue
            if sh["nc"] < int(1.35 * max(1, chosen["nc"])) or sh["nc"] < chosen["nc"] + 8:
                continue
            sc_cl = float(len(nbrs)) + med_in
            if sc_cl > best_cl_sc:
                best_cl_sc = sc_cl
                best_cl_cand = sh
        if best_cl_cand is not None:
            chosen = best_cl_cand
    # Tier 3c-4b: Sparse-base collapse rescue (base collapsed to <=16 uncalibrated cells while >=2 healthy peers agree at >=3x cells)
    if (
        chosen["idx"] == 0
        and chosen["mpts"] == 0
        and chosen["nc"] <= 16
        and not (has_p_nums and chosen["nf1"] >= 0.55)
        and len(healthy_sc) >= 2
    ):
        _rich_peers = [
            s
            for s in healthy_sc
            if s["idx"] != 0
            and s["nc"] >= max(24, 3 * max(1, chosen["nc"]))
            and s["nc"] <= max(240, 12 * max(4, chosen["nc"]))
            and not _is_dual_y_collapse(s)
            and not (s["ph"] and not chosen["ph"])
        ]
        if len(_rich_peers) >= 2:
            _rich_ok = [
                s
                for s in _rich_peers
                if s["mpts"] >= 6
                or any(
                    p["idx"] != s["idx"]
                    and (
                        _pair_chart_value_sim(s["fmap"], p["fmap"]) >= 0.50
                        or _counter_bag_f1(s["ct"], p["ct"]) >= 0.65
                    )
                    for p in _rich_peers
                )
            ]
            if _rich_ok:
                chosen = max(
                    _rich_ok,
                    key=lambda s: (
                        s["mpts"] >= 6,
                        s["mpts"],
                        round(s["mbr"] + 0.30 * s["dl"], 3),
                        s["nc"],
                    ),
                )

    # Tier 3c-5: Compound multi-number cell unwrapping rescue (e.g. `'$24.9, 806'` -> separate Deal Value / Deal Volume series!)
    if chosen["compound"] and chosen["mpts"] == 0 and healthy_sc:
        _uncomp = [
            s
            for s in healthy_sc
            if not s["compound"]
            and not s["ph"]
            and not _is_dual_y_collapse(s)
            and s["nc"] >= chosen["nc"]
            and (s["nf1"] >= chosen["nf1"] - 0.06 or s["dl"] >= chosen["dl"] - 0.03)
        ]
        if _uncomp:
            chosen = max(
                _uncomp,
                key=lambda s: (
                    s["mpts"] >= 4,
                    round(s["dl"] + 0.25 * s["mbr"], 3),
                    s["n_schema"],
                    s["nc"],
                ),
            )
    # Tier 3c-4c: Flat-1D Multi-Series Collapse Rescue (base collapsed a multi-series stacked/grouped chart to flat 1D!)
    if (
        chosen["n_schema"] == 1
        and chosen["mpts"] == 0
        and chosen["nc"] >= 12
        and not (has_p_nums and chosen["nf1"] >= 0.65)
        and not chosen["is_mp"]
    ):
        _ms_peers = [
            s
            for s in scored
            if s["idx"] != chosen["idx"]
            and not s["is_mp"]
            and not s["rep"]
            and not s["vec_leak"]
            and not s["ph"]
            and not s["col_ph"]
            and not s["cross_bad"]
            and not s["ident_clone"]
            and not s["empty_none"]
            and 2 <= s["n_schema"] <= 8
            and s["nc"] >= int(2.0 * chosen["nc"])
            and s["nc"] <= int(6.0 * chosen["nc"])
            and s["tf1"] >= chosen["tf1"] - 0.05
        ]
        if len(_ms_peers) >= 2:
            _ms_agree = [
                s
                for s in _ms_peers
                if any(
                    p["idx"] != s["idx"]
                    and (
                        _pair_chart_value_sim(s["fmap"], p["fmap"]) >= 0.50
                        or _counter_bag_f1(s["ct"], p["ct"]) >= 0.72
                    )
                    for p in _ms_peers
                )
            ]
            if _ms_agree:
                chosen = max(
                    _ms_agree,
                    key=lambda s: (
                        s["mpts"] >= 4,
                        not s["const"],
                        round(s["dl"] + 0.30 * s["mbr"], 3),
                        s["nc"],
                    ),
                )

    # Tier 3c-6: Uncalibrated placeholder-key rescue (e.g. `'Series 1'` replaced by clean named-series peer!)
    if chosen["ph"] and chosen["mpts"] == 0 and healthy_sc:
        _unph = [
            s
            for s in healthy_sc
            if not s["ph"]
            and not s["col_ph"]
            and not s["compound"]
            and not _is_dual_y_collapse(s)
            and s["nc"] >= chosen["nc"]
            and s["dl"] >= chosen["dl"] - 0.05
        ]
        if _unph:
            chosen = max(
                _unph,
                key=lambda s: (
                    s["mpts"] >= 4,
                    round(s["dl"] + 0.25 * s["mbr"], 3),
                    s["n_schema"],
                    s["nc"],
                ),
            )
    # Tier 3c-6b: Color-placeholder rescue (e.g. `'light blue'`, `'yellow'` replaced by named-series peer!)
    if chosen["col_ph"] and chosen["m_ratio"] < 0.25:
        _named_peers = [
            s
            for s in scored
            if s["idx"] != chosen["idx"]
            and not s["is_mp"]
            and not s["col_ph"]
            and not s["ph"]
            and not s["cross_bad"]
            and not s["rep"]
            and not s["vec_leak"]
            and not s["empty_none"]
            and not s["ident_clone"]
            and not s["compound"]
            and s["nc"] >= max(4, int(0.70 * chosen["nc"]))
        ]
        _named_ok = [s for s in _named_peers if s["mpts"] >= 4] or (
            _named_peers if len(_named_peers) >= 2 else []
        )
        if _named_ok:
            chosen = max(
                _named_ok,
                key=lambda s: (
                    s["mpts"] >= 4,
                    not s["const"],
                    round(s["dl"] + 0.30 * s["mbr"], 3),
                    s["nc"],
                ),
            )

    # Rule MP: Guarded Pure-Physics Multi-Panel Expansion Rescue
    # Accepts an explicit `panels` view ONLY when chosen is NOT already a high-coverage vector/printed-label single chart
    # AND the multi-panel view demonstrates genuine multi-panel expansion (>=1.40x cells & >=2 non-empty panels).
    if chosen["m_ratio"] < 0.75 and not (has_p_nums and chosen["nf1"] >= 0.65):
        mp_cands: list[tuple[tuple[int, int, int], dict[str, Any]]] = []
        for s in scored:
            if (
                not s["is_mp"]
                or s["idx"] == chosen["idx"]
                or s["rep"]
                or s["vec_leak"]
                or s["empty_none"]
                or s["col_ph"]
                or s["ph"]
                or s["ident_clone"]
            ):
                continue
            pdict = s["raw"].get("panels")
            if not isinstance(pdict, dict) or len(pdict) < 2:
                continue
            ne_panels = sum(1 for pv in pdict.values() if _count_chart_scalars(pv)[1] >= 2)
            if ne_panels < 2:
                continue
            if len(pdict) <= 3 and any(len(str(pk).strip()) > 52 for pk in pdict.keys()):
                continue
            real_titles = sum(
                1 for pk in pdict.keys() if not re.fullmatch(r"panel\s*\d+", str(pk).strip(), re.IGNORECASE)
            )
            has_pbbs = isinstance(s["raw"].get("_panel_bboxes"), dict) and len(s["raw"]["_panel_bboxes"]) >= 2
            chosen_tbls = chart_json_to_html_markdown(chosen["raw"]).lower().count("<table")
            # Case A: Real non-placeholder panel titles with substantial cell expansion (>=1.45x and +20 cells)
            case_a = (
                real_titles >= max(1, (len(pdict) + 1) // 2)
                and (chosen_tbls < ne_panels or s["mpts"] >= chosen["mpts"] + 12)
                and s["nc"] >= max(chosen["nc"] + 20, int(1.45 * max(1, chosen["nc"])))
            )
            # Case B: Small-multiple grid (>=4 non-empty panels with real titles) rescuing a collapsed/uncalibrated base
            case_b = (
                ne_panels >= 4
                and real_titles >= max(2, int(0.50 * len(pdict)))
                and chosen["mpts"] < 6
                and s["nc"] >= max(chosen["nc"] + 40, int(1.40 * max(1, chosen["nc"])))
            )
            # Case C: ISO-32000 Subpanel Vector-Lock Proof (each cropped subplot locks physical PDF vectors!)
            case_c = (
                has_pbbs
                and real_titles >= max(2, int(0.70 * len(pdict)))
                and s["mpts"] >= max(8, chosen["mpts"] + 6)
                and s["nc"] >= int(0.80 * max(1, chosen["nc"]))
            )
            # Case D: Verified multi-panel geometry (`_panel_bboxes`) with real panel titles expanding collapsed/incomplete tables
            _chosen_has_pbbs = isinstance(chosen["raw"].get("_panel_bboxes"), dict) and len(chosen["raw"]["_panel_bboxes"]) >= 2
            case_d = (
                has_pbbs
                and real_titles >= max(2, int(0.75 * len(pdict)))
                and chosen["mpts"] < 8
                and (
                    (chosen_tbls < ne_panels and s["nc"] >= max(chosen["nc"] + 10, int(1.10 * max(1, chosen["nc"]))))
                    or (not _chosen_has_pbbs and ne_panels >= 3 and chosen["mpts"] == 0 and s["nc"] >= max(chosen["nc"] + 4, int(1.04 * max(1, chosen["nc"]))))
                )
            )
            if case_a or case_b or case_c or case_d:
                mp_cands.append(((int(case_c), int(has_pbbs and real_titles >= ne_panels), s["mpts"], int(case_a or case_d), ne_panels, s["nc"]), s))
        if mp_cands:
            mp_cands.sort(key=lambda t: t[0], reverse=True)
            mp_win = mp_cands[0][1]
            # Inherit non-placeholder first-panel title from base if Panel 1 matches base series
            mp_obj = copy.deepcopy(mp_win["raw"])
            pdict_w = mp_obj.get("panels")
            b_vals = b["raw"].get("values")
            if isinstance(pdict_w, dict) and isinstance(b_vals, dict) and len(b_vals) == 1:
                b_pname = next(iter(b_vals.keys()))
                b_pbody = b_vals[b_pname]
                first_pk = next(iter(pdict_w.keys()))
                if (
                    isinstance(b_pbody, dict)
                    and re.fullmatch(r"panel\s*1", str(first_pk).strip(), re.IGNORECASE)
                    and not re.fullmatch(r"panel\s*\d+", str(b_pname).strip(), re.IGNORECASE)
                    and isinstance(pdict_w[first_pk], dict)
                ):
                    b_skeys = {str(k).strip().lower() for k in b_pbody.keys()}
                    p_skeys = {str(k).strip().lower() for k in pdict_w[first_pk].keys()}
                    if b_skeys and p_skeys and (len(b_skeys & p_skeys) / float(len(b_skeys))) >= 0.50:
                        new_pd: dict[str, Any] = {}
                        for pk_i, pv_i in pdict_w.items():
                            new_pd[b_pname if pk_i == first_pk else pk_i] = pv_i
                        mp_obj["panels"] = new_pd
            chosen = dict(mp_win)
            chosen["raw"] = mp_obj

    out_obj = _finalize(chosen["raw"], b["raw"])
    if meta_fallback_raw is not b["raw"]:
        out_obj = _finalize(out_obj, meta_fallback_raw)
    # Grounded peer metadata rescue: if title is still missing/generic, borrow from a non-loop peer whose title tokens exist in PDF!
    _cur_title = str(out_obj.get("title") or "").strip()
    _gen_t = bool(_cur_title) and len(_cur_title) <= 24 and bool(re.match(r"^(?:figure|fig\.?|chart|graph|panel|exhibit)\s*\d+(?:\.\d+)*[a-z]?\.?$", _cur_title, re.I))
    if (not _valid_meta(_cur_title) or _gen_t) and ir is not None and ir.is_digital_pdf and ir.words:
        _pdf_alpha = {w.text.strip().lower().strip(".,:;()[]'") for w in ir.words if len(w.text.strip()) >= 2}
        for _s in scored:
            if _s["rep"] or _s["vec_leak"]:
                continue
            _cand_t = str(_s["raw"].get("title") or "").strip()
            if not _valid_meta(_cand_t) or len(_cand_t) < 12 or len(_cand_t) > 260:
                continue
            if re.match(r"^(?:figure|fig\.?|chart|graph|panel|exhibit)\s*\d+(?:\.\d+)*[a-z]?\.?$", _cand_t, re.I):
                continue
            _tw = [t.lower() for t in re.findall(r"[A-Za-z]{3,}", _cand_t)]
            if len(_tw) >= 3 and (sum(1 for t in _tw if t in _pdf_alpha) / len(_tw)) >= 0.70:
                out_obj = dict(out_obj)
                out_obj["title"] = _cand_t
                break

    # Rule 3b: Low-Spread Peer-Consensus Pointwise Median Fusion on uncalibrated non-printed-label cells
    # Strictly protects every ISO-32000 vector-locked cell & verbatim printed PDF number!
    if chosen["nf1"] < 0.45 and chosen["mpts"] < chosen["nc"]:
        w_keys = set(chosen["fmap"].keys())
        if len(w_keys) >= 3:
            peer_fmaps: list[dict[tuple[str, ...], str]] = []
            for s in scored:
                if s["idx"] == chosen["idx"] or s["vec_leak"] or _is_dual_y_collapse(s) or _is_quantized_vs_base(s):
                    continue
                ov = len(w_keys & set(s["fmap"].keys())) / float(len(w_keys))
                if ov >= 0.70 and _pair_chart_value_sim(chosen["fmap"], s["fmap"]) >= 0.40:
                    peer_fmaps.append(s["fmap"])
            if len(peer_fmaps) >= 2:
                blended = _median_blend_fixed_anchor(out_obj, peer_fmaps, rel_tol=0.22, max_peer_spread=0.12)
                printed_set = set(p_nums.keys()) if has_p_nums else None
                locked = _restore_vector_locked_cells(chosen["raw"], chosen["cal"], blended, printed_nums=printed_set)
                cand_out = _finalize(locked, b["raw"])
                # Monotonic Vector-Lock Preservation Invariant: median blending MUST NEVER break an existing vector lock!
                keep_blend = True
                if chosen["mpts"] > 0 and ir is not None:
                    _, _mpts_a, _mser_a, _, _, _ = score_chart_vector_lock_detailed(cand_out, bbox, ir)
                    if _mpts_a < chosen["mpts"] or _mser_a < chosen["mser"]:
                        keep_blend = False
                if keep_blend:
                    out_obj = cand_out

    return out_obj


DEFAULT_FULL_PAGE_DPI: float = 260.0
DEFAULT_FULL_PAGE_MAX_SIDE: int = 3200
DEFAULT_CROP_DPI: float = 450.0
DEFAULT_CHART_CROP_DPI: float = 450.0


def _detect_vector_chart_subpanels_ir(
    ir: PdfPageIR | None,
    bbox_norm: tuple[float, float, float, float],
    crop_size: tuple[int, int],
) -> list[tuple[int, int, int, int]]:
    """Pure Apache-2.0 small-multiple vector plot-frame detector returning pixel crop boxes."""
    if ir is None or not ir.is_digital_pdf or not ir.rects:
        return []
    bx0, by0, bx1, by1 = bbox_norm
    bw, bh = max(1.0, bx1 - bx0), max(1.0, by1 - by0)
    barea = bw * bh
    cand_frames: list[tuple[float, float, float, float]] = []
    for r in ir.rects:
        if r.width < max(90.0, 0.14 * bw) or r.height < max(65.0, 0.18 * bh):
            continue
        if (r.width * r.height) > 0.46 * barea:
            continue
        cx, cy = 0.5 * (r.x0 + r.x1), 0.5 * (r.y0 + r.y1)
        if not (bx0 <= cx <= bx1 and by0 <= cy <= by1):
            continue
        if not (r.stroked or (r.filled and r.fill_color is not None)):
            continue
        cand_frames.append((r.x0, r.y0, r.x1, r.y1))
    if len(cand_frames) < 2:
        return []
    cand_frames.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    kept: list[tuple[float, float, float, float]] = []
    for b in cand_frames:
        ba = (b[2] - b[0]) * (b[3] - b[1])
        overlap = False
        for k in kept:
            ix = max(0.0, min(b[2], k[2]) - max(b[0], k[0]))
            iy = max(0.0, min(b[3], k[3]) - max(b[1], k[1]))
            if (ix * iy) / max(1.0, min(ba, (k[2] - k[0]) * (k[3] - k[1]))) > 0.12:
                overlap = True
                break
        if not overlap:
            kept.append(b)
    if not (2 <= len(kept) <= 6):
        return []
    ws = [b[2] - b[0] for b in kept]
    hs = [b[3] - b[1] for b in kept]
    if (max(ws) / max(1.0, min(ws))) > 2.4 or (max(hs) / max(1.0, min(hs))) > 2.4:
        return []
    if sum((b[2] - b[0]) * (b[3] - b[1]) for b in kept) < 0.30 * barea:
        return []
    kept.sort(key=lambda b: (round(b[1] / 60.0), b[0]))
    cw, ch = crop_size
    px_boxes: list[tuple[int, int, int, int]] = []
    for i, (fx0, fy0, fx1, fy1) in enumerate(kept):
        ex0 = max(bx0, fx0 - 0.16 * (fx1 - fx0))
        ex1 = min(bx1, fx1 + 0.08 * (fx1 - fx0))
        ey0 = max(by0, fy0 - 0.20 * (fy1 - fy0))
        ey1 = min(by1, fy1 + 0.16 * (fy1 - fy0))
        for j, (ox0, oy0, ox1, oy1) in enumerate(kept):
            if i == j:
                continue
            same_row = min(fy1, oy1) - max(fy0, oy0) > 0.3 * min(fy1 - fy0, oy1 - oy0)
            same_col = min(fx1, ox1) - max(fx0, ox0) > 0.3 * min(fx1 - fx0, ox1 - ox0)
            if same_row and ox1 <= fx0 + 4.0:
                ex0 = max(ex0, 0.5 * (ox1 + fx0))
            if same_row and ox0 >= fx1 - 4.0:
                ex1 = min(ex1, 0.5 * (fx1 + ox0))
            if same_col and oy1 <= fy0 + 4.0:
                ey0 = max(ey0, 0.5 * (oy1 + fy0))
            if same_col and oy0 >= fy1 - 4.0:
                ey1 = min(ey1, 0.5 * (fy1 + oy0))
        px0 = max(0, min(cw - 1, int(round(((ex0 - bx0) / bw) * cw))))
        py0 = max(0, min(ch - 1, int(round(((ey0 - by0) / bh) * ch))))
        px1 = max(px0 + 1, min(cw, int(round(((ex1 - bx0) / bw) * cw))))
        py1 = max(py0 + 1, min(ch, int(round(((ey1 - by0) / bh) * ch))))
        if (px1 - px0) >= 80 and (py1 - py0) >= 80:
            px_boxes.append((px0, py0, px1, py1))
    return px_boxes if len(px_boxes) >= 2 else []


_PANEL_NUM_ONLY_RE = re.compile(r"^[+\-\u2212\u2013$€£¥]?\d+(?:[.,]\d+)?%?$")
_PANEL_GENERIC_RE = re.compile(r"^(?:panel|chart|graph|figure|fig\.?|subplot)\s*\d+$", re.IGNORECASE)


def _stitch_legend_above_crop(top_img: Image.Image, bot_img: Image.Image, gap_px: int = 10) -> Image.Image:
    """Stitch a detected shared legend strip cleanly above a 450 DPI chart/subpanel crop."""
    tw, th = top_img.size
    bw, bh = bot_img.size
    if tw > int(1.35 * bw) and bw >= 240:
        new_tw = int(1.25 * bw)
        new_th = max(20, int(round(th * (new_tw / float(tw)))))
        top_img = top_img.resize((new_tw, new_th), Image.Resampling.LANCZOS)
        tw, th = top_img.size
    target_w = max(tw, bw)
    canvas = Image.new("RGB", (target_w, th + gap_px + bh), (255, 255, 255))
    canvas.paste(top_img, ((target_w - tw) // 2, 0))
    for y in range(th + gap_px // 2 - 1, th + gap_px // 2 + 1):
        for x in range(12, max(13, target_w - 12)):
            canvas.putpixel((x, y), (215, 215, 215))
    canvas.paste(bot_img, ((target_w - bw) // 2, th + gap_px))
    return canvas


def _detect_subpanel_frames_norm_ir(
    ir: PdfPageIR | None,
    bbox_norm: tuple[float, float, float, float],
) -> tuple[str, list[tuple[float, float, float, float]]]:
    """Pure Apache-2.0 small-multiple vector detector supporting 2..20 uniform frames, h-grid clusters & stacked panels."""
    if ir is None or not ir.is_digital_pdf:
        return "none", []
    bx0, by0, bx1, by1 = bbox_norm
    bw, bh = max(1.0, bx1 - bx0), max(1.0, by1 - by0)
    barea = bw * bh

    def _sort_g(boxes: list[tuple[float, float, float, float]]) -> list[tuple[float, float, float, float]]:
        if not boxes:
            return boxes
        mh = max(18.0, 0.5 * min(b[3] - b[1] for b in boxes))
        return sorted(boxes, key=lambda b: (round(b[1] / mh), b[0]))

    # Method 1: Uniform plot-frame rectangles (2..20 panels)
    cands: list[tuple[float, float, float, float]] = []
    for r in ir.rects:
        if r.width < max(42.0, 0.08 * bw) or r.height < max(35.0, 0.08 * bh) or (r.width * r.height) > 0.48 * barea:
            continue
        cx, cy = 0.5 * (r.x0 + r.x1), 0.5 * (r.y0 + r.y1)
        if not (bx0 - 5.0 <= cx <= bx1 + 5.0 and by0 - 5.0 <= cy <= by1 + 5.0):
            continue
        if not (r.stroked or (r.filled and r.fill_color is not None)):
            continue
        if max(r.width / max(1.0, r.height), r.height / max(1.0, r.width)) > 6.5:
            continue
        cands.append((r.x0, r.y0, r.x1, r.y1))
    if len(cands) >= 2:
        cands.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        best_grid: list[tuple[float, float, float, float]] = []
        for ref in cands:
            rw, rh = ref[2] - ref[0], ref[3] - ref[1]
            same_sz = [
                b for b in cands
                if 0.60 * rw <= (b[2] - b[0]) <= 1.65 * rw and 0.60 * rh <= (b[3] - b[1]) <= 1.65 * rh
            ]
            kept: list[tuple[float, float, float, float]] = []
            for b in same_sz:
                ba = (b[2] - b[0]) * (b[3] - b[1])
                if not any(
                    (max(0.0, min(b[2], k[2]) - max(b[0], k[0])) * max(0.0, min(b[3], k[3]) - max(b[1], k[1])))
                    / max(1.0, min(ba, (k[2] - k[0]) * (k[3] - k[1]))) > 0.15
                    for k in kept
                ):
                    kept.append(b)
            if 2 <= len(kept) <= 20 and (sum((b[2] - b[0]) * (b[3] - b[1]) for b in kept) / barea) >= 0.22:
                if len(kept) > len(best_grid):
                    best_grid = kept
        if len(best_grid) >= 2:
            return "rects", _sort_g(best_grid)

    # Method 2: Open-frame horizontal gridline clusters
    h_in = [
        s for s in ir.h_lines
        if max(45.0, 0.08 * bw) <= (s.x1 - s.x0) <= 0.78 * bw
        and bx0 - 5.0 <= 0.5 * (s.x0 + s.x1) <= bx1 + 5.0
        and by0 - 5.0 <= s.y0 <= by1 + 5.0
    ]
    x_groups: list[tuple[tuple[float, float], list[float]]] = []
    for s in h_in:
        placed = False
        for idx_g, ((gx0, gx1), ys_g) in enumerate(x_groups):
            if abs(s.x0 - gx0) <= 16.0 and abs(s.x1 - gx1) <= 16.0:
                ys_g.append(s.y0)
                x_groups[idx_g] = ((min(gx0, s.x0), max(gx1, s.x1)), ys_g)
                placed = True
                break
        if not placed:
            x_groups.append(((s.x0, s.x1), [s.y0]))
    h_frames: list[tuple[float, float, float, float]] = []
    for (gx0, gx1), ys in x_groups:
        ys_u: list[float] = []
        for y in sorted(ys):
            if not ys_u or (y - ys_u[-1]) > 3.5:
                ys_u.append(y)
        if len(ys_u) < 3:
            continue
        diffs = [ys_u[i + 1] - ys_u[i] for i in range(len(ys_u) - 1)]
        med_d = sorted(diffs)[len(diffs) // 2]
        if med_d < 4.0:
            continue
        runs: list[list[float]] = [[ys_u[0]]]
        for y in ys_u[1:]:
            if (y - runs[-1][-1]) > max(18.0, 1.42 * med_d):
                runs.append([y])
            else:
                runs[-1].append(y)
        for r in runs:
            if len(r) >= 3 and (r[-1] - r[0]) >= max(30.0, 0.06 * bh):
                h_frames.append((gx0, r[0], gx1, r[-1]))
    if len(h_frames) >= 2:
        h_frames.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        kept_h: list[tuple[float, float, float, float]] = []
        for b in h_frames:
            ba = (b[2] - b[0]) * (b[3] - b[1])
            if not any(
                (max(0.0, min(b[2], k[2]) - max(b[0], k[0])) * max(0.0, min(b[3], k[3]) - max(b[1], k[1])))
                / max(1.0, min(ba, (k[2] - k[0]) * (k[3] - k[1]))) > 0.15
                for k in kept_h
            ):
                kept_h.append(b)
        if 2 <= len(kept_h) <= 20:
            ws = [b[2] - b[0] for b in kept_h]
            if max(ws) / max(1.0, min(ws)) <= 3.6:
                return "hgrid", _sort_g(kept_h)

    # Method 3: Vertically stacked wide panels separated by header bands
    h_wide = [
        s for s in ir.h_lines
        if (s.x1 - s.x0) >= 0.45 * bw
        and bx0 - 5.0 <= 0.5 * (s.x0 + s.x1) <= bx1 + 5.0
        and by0 - 5.0 <= s.y0 <= by1 + 5.0
    ]
    if len(h_wide) >= 6:
        ys_w: list[float] = []
        for y in sorted(s.y0 for s in h_wide):
            if not ys_w or (y - ys_w[-1]) > 3.5:
                ys_w.append(y)
        if len(ys_w) >= 6:
            diffs_w = [ys_w[i + 1] - ys_w[i] for i in range(len(ys_w) - 1)]
            small_d = sorted(diffs_w)[max(0, len(diffs_w) // 3)]
            runs_w: list[list[float]] = [[ys_w[0]]]
            for y in ys_w[1:]:
                prev_y = runs_w[-1][-1]
                gap = y - prev_y
                has_hdr = False
                if gap >= max(28.0, 1.35 * small_d):
                    gw = [
                        w for w in ir.words
                        if bx0 <= 0.5 * (w.bbox[0] + w.bbox[2]) <= bx1
                        and prev_y + 3.0 <= 0.5 * (w.bbox[1] + w.bbox[3]) <= y - 3.0
                        and any(ch.isalpha() for ch in w.text)
                    ]
                    if len(gw) >= 1:
                        has_hdr = True
                if has_hdr:
                    runs_w.append([y])
                else:
                    runs_w[-1].append(y)
            good_runs = [r for r in runs_w if len(r) >= 3 and (r[-1] - r[0]) >= 35.0]
            if 2 <= len(good_runs) <= 5:
                wx0 = min(s.x0 for s in h_wide)
                wx1 = max(s.x1 for s in h_wide)
                return "vstack", [(wx0, r[0], wx1, r[-1]) for r in good_runs]
    return "none", []


def _expand_subpanel_boxes_norm(
    frames: list[tuple[float, float, float, float]],
    parent_bbox: tuple[float, float, float, float],
) -> list[tuple[float, float, float, float]]:
    bx0, by0, bx1, by1 = parent_bbox
    out: list[tuple[float, float, float, float]] = []
    for i, (fx0, fy0, fx1, fy1) in enumerate(frames):
        fw, fh = max(10.0, fx1 - fx0), max(10.0, fy1 - fy0)
        ex0 = max(bx0 - 10.0, fx0 - max(22.0, 0.20 * fw))
        ex1 = min(bx1 + 8.0, fx1 + max(5.0, 0.05 * fw))
        ey0 = max(by0 - 10.0, fy0 - max(22.0, 0.24 * fh))
        ey1 = min(by1 + 10.0, fy1 + max(16.0, 0.20 * fh))
        for j, (ox0, oy0, ox1, oy1) in enumerate(frames):
            if i == j:
                continue
            same_row = min(fy1, oy1) - max(fy0, oy0) > 0.30 * min(fh, max(1.0, oy1 - oy0))
            same_col = min(fx1, ox1) - max(fx0, ox0) > 0.30 * min(fw, max(1.0, ox1 - ox0))
            if same_row and ox1 <= fx0 + 4.0:
                ex0 = max(ex0, ox1 + 3.0)
            if same_row and ox0 >= fx1 - 4.0:
                ex1 = min(ex1, min(fx1 + 4.0, ox0 - 16.0) if (ox0 - fx1) >= 20.0 else (fx1 + 2.0))
            if same_col and oy1 <= fy0 + 4.0:
                ey0 = max(ey0, oy1 + 14.0 if (fy0 - oy1) >= 24.0 else (0.55 * oy1 + 0.45 * fy0))
            if same_col and oy0 >= fy1 - 4.0:
                ey1 = min(ey1, min(fy1 + 15.0, oy0 - 16.0) if (oy0 - fy1) >= 26.0 else (0.55 * fy1 + 0.45 * oy0))
        out.append((round(max(0.0, ex0), 2), round(max(0.0, ey0), 2), round(min(1000.0, ex1), 2), round(min(1000.0, ey1), 2)))
    return out


def _extract_panel_header_title_ir(
    ir: PdfPageIR | None,
    frame: tuple[float, float, float, float],
    crop_box: tuple[float, float, float, float],
) -> str:
    if ir is None or not ir.is_digital_pdf or not ir.words:
        return ""
    fx0, fy0, fx1, _ = frame
    _, ey0, _, _ = crop_box
    cand_ws = [
        (0.5 * (w.bbox[1] + w.bbox[3]), w.bbox[0], w.text.strip())
        for w in ir.words
        if (fx0 - 16.0) <= 0.5 * (w.bbox[0] + w.bbox[2]) <= (fx1 + 16.0)
        and max(ey0, fy0 - 30.0) <= 0.5 * (w.bbox[1] + w.bbox[3]) <= (fy0 + 2.0)
        and w.text.strip()
        and not _PANEL_NUM_ONLY_RE.match(w.text.strip())
        and w.text.strip() not in ("%", "%%", "USD", "$", "€", "£", "—", "-")
    ]
    if not cand_ws:
        return ""
    cand_ws.sort(key=lambda t: (round(t[0] / 6.0), t[1]))
    lines: list[tuple[float, list[tuple[float, str]]]] = []
    for wy, wx0, txt in cand_ws:
        if not lines or abs(wy - lines[-1][0]) > 7.5:
            lines.append((wy, [(wx0, txt)]))
        else:
            lines[-1][1].append((wx0, txt))
    good_lines = [ln for ln in lines if any(any(ch.isalpha() for ch in t) for _, t in ln[1])]
    if not good_lines:
        return ""
    best_line = good_lines[-1]
    parts = [t for _, t in sorted(best_line[1], key=lambda x: x[0])]
    if len(good_lines) >= 2 and (best_line[0] - good_lines[-2][0]) <= 14.0:
        prev_parts = [t for _, t in sorted(good_lines[-2][1], key=lambda x: x[0])]
        if len(prev_parts) <= 6 and len(parts) <= 6:
            parts = prev_parts + parts
    title = " ".join(parts).strip(" :;-")
    return title if (2 <= len(title) <= 90 and not _PANEL_NUM_ONLY_RE.match(title)) else ""


def _extract_tight_legend_strip_in_band_ir(
    ir: PdfPageIR,
    band: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float, float], list[str]] | None:
    """Detect a tight legend strip (rect/marker swatches OR colored horizontal line swatches) strictly inside `band`."""
    if band[3] - band[1] < 8.0 or band[2] - band[0] < 30.0:
        return None
    from .vector_chart_engine import _box_contains_center, _extract_legend_color_map_ir

    bwords = [w for w in ir.words if _box_contains_center(band, w.bbox, pad=3.0)]
    if not bwords:
        return None

    leg = _extract_legend_color_map_ir(ir, band, bwords)
    if len(leg) >= 2:
        leg_toks = {t.lower().strip(".,:;()[]") for lbl, _ in leg for t in lbl.split() if len(t.strip(".,:;()[]")) >= 2}
        lws = [w for w in bwords if any(tok in w.text.lower() for tok in leg_toks)]
        if lws:
            ly0 = max(0.0, min(w.bbox[1] for w in lws) - 7.0)
            ly1 = min(1000.0, max(w.bbox[3] for w in lws) + 7.0)
            lx0 = max(0.0, min(w.bbox[0] for w in lws) - 26.0)
            lx1 = min(1000.0, max(w.bbox[2] for w in lws) + 12.0)
            if 8.0 <= (ly1 - ly0) <= 95.0:
                return (round(lx0, 1), round(ly0, 1), round(lx1, 1), round(ly1, 1)), [lbl for lbl, _ in leg]

    segs: list[tuple[float, float, float, tuple[int, int, int]]] = []
    for hl in ir.h_lines:
        if hl.is_white:
            continue
        dx = hl.x1 - hl.x0
        if 5.0 <= dx <= 45.0 and band[0] - 8.0 <= hl.x0 and hl.x1 <= band[2] + 8.0 and band[1] - 4.0 <= hl.y0 <= band[3] + 4.0:
            col = hl.color or (0, 0, 0)
            if min(col) < 230:
                segs.append((hl.x0, hl.x1, hl.y0, col))
    for pl in ir.polylines:
        if len(pl.points) < 2 or not pl.stroked:
            continue
        xs = [p[0] for p in pl.points]
        ys = [p[1] for p in pl.points]
        dx, dy = max(xs) - min(xs), max(ys) - min(ys)
        if 5.0 <= dx <= 45.0 and dy <= 3.0:
            cy = 0.5 * (min(ys) + max(ys))
            if band[0] - 8.0 <= min(xs) and max(xs) <= band[2] + 8.0 and band[1] - 4.0 <= cy <= band[3] + 4.0:
                col = pl.stroke_color or (0, 0, 0)
                if min(col) < 230:
                    segs.append((min(xs), max(xs), cy, col))
    segs.sort(key=lambda t: (round(t[2], 1), t[0]))
    uniq_segs: list[tuple[float, float, float, tuple[int, int, int]]] = []
    for sg in segs:
        if not any(abs(sg[2] - u[2]) <= 4.0 and abs(sg[0] - u[0]) <= 12.0 for u in uniq_segs):
            uniq_segs.append(sg)
    if len(uniq_segs) >= 2:
        paired_items: list[tuple[float, float, float, float, str]] = []
        for sx0, sx1, sy, _ in uniq_segs:
            rw = [
                w
                for w in bwords
                if sx1 - 2.0 <= w.bbox[0] <= sx1 + 180.0
                and abs(0.5 * (w.bbox[1] + w.bbox[3]) - sy) <= 8.0
                and any(ch.isalpha() for ch in w.text)
            ]
            if not rw:
                continue
            rw.sort(key=lambda w: w.bbox[0])
            item_ws = [rw[0]]
            for w in rw[1:]:
                if (w.bbox[0] - item_ws[-1].bbox[2]) > 22.0:
                    break
                if any(sx1 + 4.0 < ox0 < w.bbox[0] and abs(oy - sy) <= 8.0 for ox0, _, oy, _ in uniq_segs):
                    break
                item_ws.append(w)
            lbl = " ".join(w.text for w in item_ws).strip()
            if len(lbl) >= 3 and not re.match(r"^(?:figure|fig\.?|source|note|notes) ", lbl, re.I):
                ix0 = min(sx0, min(w.bbox[0] for w in item_ws))
                ix1 = max(sx1, max(w.bbox[2] for w in item_ws))
                iy0 = min(sy - 3.0, min(w.bbox[1] for w in item_ws))
                iy1 = max(sy + 3.0, max(w.bbox[3] for w in item_ws))
                paired_items.append((ix0, iy0, ix1, iy1, lbl))
        if len(paired_items) >= 2:
            best_grp: list[tuple[float, float, float, float, str]] = []
            for p0 in paired_items:
                grp = [p for p in paired_items if abs(0.5 * (p[1] + p[3]) - 0.5 * (p0[1] + p0[3])) <= 28.0]
                if len(grp) > len(best_grp):
                    best_grp = grp
            if len(best_grp) >= 2:
                lx0 = max(0.0, min(g[0] for g in best_grp) - 10.0)
                ly0 = max(0.0, min(g[1] for g in best_grp) - 6.0)
                lx1 = min(1000.0, max(g[2] for g in best_grp) + 10.0)
                ly1 = min(1000.0, max(g[3] for g in best_grp) + 6.0)
                if 8.0 <= (ly1 - ly0) <= 75.0:
                    return (round(lx0, 1), round(ly0, 1), round(lx1, 1), round(ly1, 1)), [g[4] for g in best_grp]
    return None


def _has_multi_chromatic_vectors_ir(
    ir: PdfPageIR | None,
    bbox_norm: tuple[float, float, float, float],
) -> bool:
    """Return True if a digital chart bbox physically contains >=2 distinct chromatic vector primitives (or sparse vectors)."""
    if ir is None or not ir.is_digital_pdf or (len(ir.rects) + len(ir.polylines)) < 4:
        return True
    from .vector_chart_engine import _box_contains_center

    bx0, by0, bx1, by1 = bbox_norm
    bw = max(1.0, bx1 - bx0)
    chrom_cols: set[tuple[int, int, int]] = set()
    for rc in ir.rects:
        if rc.filled and rc.fill_color and (max(rc.fill_color) - min(rc.fill_color)) >= 22 and min(rc.fill_color) < 230:
            if _box_contains_center(bbox_norm, (rc.x0, rc.y0, rc.x1, rc.y1), pad=4.0) and rc.width < 0.70 * bw:
                chrom_cols.add((rc.fill_color[0] // 24 * 24, rc.fill_color[1] // 24 * 24, rc.fill_color[2] // 24 * 24))
    for pl in ir.polylines:
        pc = pl.fill_color if pl.filled else pl.stroke_color
        if pc and (max(pc) - min(pc)) >= 22 and min(pc) < 230 and pl.points:
            px = 0.5 * (min(p[0] for p in pl.points) + max(p[0] for p in pl.points))
            py = 0.5 * (min(p[1] for p in pl.points) + max(p[1] for p in pl.points))
            if bx0 <= px <= bx1 and by0 <= py <= by1:
                chrom_cols.add((pc[0] // 24 * 24, pc[1] // 24 * 24, pc[2] // 24 * 24))
    uniq_cc: list[tuple[int, int, int]] = []
    for cc in chrom_cols:
        if not any(abs(cc[0] - u[0]) + abs(cc[1] - u[1]) + abs(cc[2] - u[2]) <= 48 for u in uniq_cc):
            uniq_cc.append(cc)
    return len(uniq_cc) >= 2


def _find_shared_legend_strip_ir(
    ir: PdfPageIR | None,
    target_bbox: tuple[float, float, float, float],
    frames_or_siblings: list[tuple[float, float, float, float]],
    *,
    is_subpanel_grid: bool = True,
) -> tuple[float, float, float, float] | None:
    """Locate a shared legend strip outside subplot frames (or on a multi-chart page outside the target chart)."""
    if ir is None or not ir.is_digital_pdf or not frames_or_siblings:
        return None

    if is_subpanel_grid:
        gy0 = min(f[1] for f in frames_or_siblings)
        gy1 = max(f[3] for f in frames_or_siblings)
        bx0, by0, bx1, by1 = target_bbox
        cand_bands = [
            (max(0.0, bx0 - 15.0), max(0.0, by0 - 45.0), min(1000.0, bx1 + 15.0), min(1000.0, gy0 + 8.0)),
            (max(0.0, bx0 - 15.0), max(0.0, gy1 - 8.0), min(1000.0, bx1 + 15.0), min(1000.0, by1 + 75.0)),
        ]
        for band in cand_bands:
            res = _extract_tight_legend_strip_in_band_ir(ir, band)
            if res is not None:
                if len(frames_or_siblings) >= 2:
                    f1 = frames_or_siblings[1]
                    f1_band = (max(0.0, f1[0] - 6.0), max(0.0, f1[1] - 18.0), min(1000.0, f1[2] + 6.0), min(1000.0, f1[3] + 6.0))
                    f1_own = _extract_tight_legend_strip_in_band_ir(ir, f1_band)
                    if f1_own is not None and len(f1_own[1]) >= 2:
                        t0 = {t.lower() for s in res[1] for t in s.split() if len(t) >= 3}
                        t1 = {t.lower() for s in f1_own[1] for t in s.split() if len(t) >= 3}
                        if t0 and t1 and len(t0 & t1) / float(len(t0 | t1)) < 0.50:
                            return None
                return res[0]
        if len(frames_or_siblings) >= 2:
            f0, f1 = frames_or_siblings[0], frames_or_siblings[1]
            f1_band = (max(0.0, f1[0] - 6.0), max(0.0, f1[1] - 14.0), min(1000.0, f1[2] + 6.0), min(1000.0, f1[3] + 6.0))
            if _extract_tight_legend_strip_in_band_ir(ir, f1_band) is None:
                f0_band = (max(0.0, f0[0] - 8.0), max(0.0, f0[1] - 8.0), min(1000.0, f0[2] + 8.0), min(1000.0, f0[1] + 45.0))
                r0 = _extract_tight_legend_strip_in_band_ir(ir, f0_band)
                if r0 is not None:
                    return r0[0]
        return None

    own_res = _extract_tight_legend_strip_in_band_ir(ir, target_bbox)
    own_cnt = len(own_res[1]) if own_res is not None else 0
    ux0 = min(b[0] for b in frames_or_siblings)
    uy0 = min(b[1] for b in frames_or_siblings)
    ux1 = max(b[2] for b in frames_or_siblings)
    uy1 = max(b[3] for b in frames_or_siblings)
    cand_bands = [
        (max(0.0, ux0 - 15.0), max(0.0, uy0 - 10.0), min(1000.0, ux1 + 15.0), min(1000.0, uy0 + 55.0)),
        (max(0.0, ux0 - 15.0), max(0.0, uy0 - 80.0), min(1000.0, ux1 + 15.0), min(1000.0, uy0 + 35.0)),
        (max(0.0, ux0 - 15.0), max(0.0, uy1 - 45.0), min(1000.0, ux1 + 15.0), min(1000.0, uy1 + 80.0)),
    ]
    for ob in frames_or_siblings:
        if ob == target_bbox:
            continue
        cand_bands.append((ob[0], max(ob[1], ob[3] - 55.0), ob[2], ob[3] + 10.0))
        cand_bands.append((ob[0], ob[1] - 10.0, ob[2], min(ob[3], ob[1] + 55.0)))
    for band in cand_bands:
        res = _extract_tight_legend_strip_in_band_ir(ir, band)
        if res is not None and len(res[1]) >= 2:
            if own_cnt >= 2 and len(res[1]) < own_cnt + 2:
                continue
            return res[0]
    return None


def _compute_region_aware_expanded_bbox(
    bbox_norm: tuple[float, float, float, float],
    regions: list[dict[str, Any]],
) -> tuple[float, float, float, float]:
    """Expand chart bbox asymmetrically to recover clipped legends/titles and absorb directly-above `figure_title`."""
    x0, y0, x1, y1 = (float(bbox_norm[0]), float(bbox_norm[1]), float(bbox_norm[2]), float(bbox_norm[3]))
    bw, bh = max(10.0, x1 - x0), max(10.0, y1 - y0)
    ex0 = max(0.0, x0 - min(45.0, 0.08 * bw))
    ex1 = min(1000.0, x1 + min(45.0, 0.08 * bw))
    ey0 = max(0.0, y0 - min(85.0, 0.16 * bh))
    ey1 = min(1000.0, y1 + min(55.0, 0.10 * bh))
    for r in regions:
        if str(r.get("category") or "").lower() != "figure_title":
            continue
        rb = r.get("bbox")
        if not isinstance(rb, (list, tuple)) or len(rb) != 4:
            continue
        fx0, fy0, fx1, fy1 = (float(rb[0]), float(rb[1]), float(rb[2]), float(rb[3]))
        x_ov = max(0.0, min(x1, fx1) - max(x0, fx0)) / max(1.0, min(bw, max(1.0, fx1 - fx0)))
        if x_ov >= 0.25 and fy1 <= y0 + 18.0 and (y0 - fy1) <= 65.0:
            ey0 = min(ey0, max(0.0, fy0 - 8.0))
            ex0 = min(ex0, max(0.0, fx0 - 8.0))
            ex1 = max(ex1, min(1000.0, fx1 + 8.0))
    return (round(ex0, 2), round(ey0, 2), round(ex1, 2), round(ey1, 2))


class SingleWeightVllmParser:
    """Strictly subset-agnostic single-weight VLM parser over OpenAI-compatible vLLM."""

    def __init__(
        self,
        endpoint_url: str,
        model_name: str,
        *,
        full_page_dpi: float = DEFAULT_FULL_PAGE_DPI,
        full_page_max_side: int = DEFAULT_FULL_PAGE_MAX_SIDE,
        crop_dpi: float = DEFAULT_CROP_DPI,
        chart_crop_dpi: float = DEFAULT_CHART_CROP_DPI,
        timeout_sec: float = 180.0,
        enable_chart_crop_refine: bool = True,
        enable_dense_table_crop_refine: bool = True,
        enable_dualmode_pdf_grounding: bool = False,
        multiview_raster_charts: bool = False,
        enable_selective_vecview_charts: bool = True,
        enable_pure_vision_chart_consensus: bool = False,
        enable_pure_vision_self_ruler: bool = False,
        enable_pure_vision_deco_zoom: bool = False,
        enable_pdf_ir_inspection: bool = True,
        enable_tiny_font_zoom: bool = False,
        enable_dense_form_zoom: bool = False,
        enable_scan_rover: bool = False,
        enable_stage3_physics_cascades: bool = False,
        enable_stage3_charts: bool = True,
        enable_stage3_tables: bool = True,
        enable_stage3_text_fmt: bool = True,
    ) -> None:
        self.endpoint_url = endpoint_url.rstrip("/")
        self.model_name = model_name
        self.full_page_dpi = full_page_dpi
        self.full_page_max_side = full_page_max_side
        self.crop_dpi = crop_dpi
        self.chart_crop_dpi = chart_crop_dpi
        self.timeout_sec = timeout_sec
        self.enable_chart_crop_refine = enable_chart_crop_refine
        self.enable_pure_vision_deco_zoom = enable_pure_vision_deco_zoom
        self.enable_pure_vision_self_ruler = enable_pure_vision_self_ruler
        self.enable_dense_table_crop_refine = enable_dense_table_crop_refine
        self.enable_dualmode_pdf_grounding = enable_dualmode_pdf_grounding
        self.multiview_raster_charts = multiview_raster_charts
        self.enable_selective_vecview_charts = enable_selective_vecview_charts
        self.enable_pure_vision_chart_consensus = enable_pure_vision_chart_consensus
        self.enable_pdf_ir_inspection = enable_pdf_ir_inspection
        self.enable_tiny_font_zoom = enable_tiny_font_zoom
        self.enable_dense_form_zoom = enable_dense_form_zoom
        self.enable_scan_rover = enable_scan_rover
        self.enable_stage3_physics_cascades = enable_stage3_physics_cascades
        self.enable_stage3_charts = enable_stage3_charts
        self.enable_stage3_tables = enable_stage3_tables
        self.enable_stage3_text_fmt = enable_stage3_text_fmt
        is_local = ("127.0.0.1" in self.endpoint_url) or ("localhost" in self.endpoint_url)
        self._http_opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if is_local
            else urllib.request.build_opener()
        )

    def _chat_image(self, img: Image.Image, prompt: str, max_tokens: int = 16384, temperature: float = 0.0, repetition_penalty: float | None = None) -> tuple[str, str]:
        safe_prompt = prompt.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore").replace("\x00", "")
        cur_img = img
        cur_max_toks = max_tokens
        cur_rep_pen = repetition_penalty
        last_err: Exception | None = None
        for attempt in range(3):
            b64 = _encode_pil_png_b64(cur_img)
            payload = {
                "model": self.model_name,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                            {"type": "text", "text": safe_prompt},
                        ],
                    }
                ],
                "max_tokens": cur_max_toks,
                "temperature": float(temperature),
                "top_p": 0.90 if temperature > 0.0 else 1.0,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if cur_rep_pen is not None:
                payload["repetition_penalty"] = float(cur_rep_pen)
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{self.endpoint_url}/chat/completions",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with self._http_opener.open(req, timeout=self.timeout_sec) as r:
                    resp = json.loads(r.read().decode("utf-8"))
                ch = resp["choices"][0]
                return str(ch["message"].get("content") or ""), str(ch.get("finish_reason") or "stop")
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code == 400:
                    # Adaptive context-budget fallback for oversized pages/tables
                    nw = max(512, int(round(cur_img.width * 0.72)))
                    nh = max(512, int(round(cur_img.height * 0.72)))
                    cur_img = cur_img.resize((nw, nh), Image.LANCZOS)
                    cur_max_toks = max(4096, int(cur_max_toks * 0.75))
                time.sleep(1.5 * (attempt + 1))
            except Exception as exc:
                last_err = exc
                # Break autoregressive repetition loops immediately if a greedy decode timed out
                if "timed out" in str(exc).lower() or isinstance(exc, TimeoutError):
                    if cur_rep_pen is None:
                        cur_rep_pen = 1.06
                    cur_max_toks = min(cur_max_toks, 10240)
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"vLLM request failed after 3 attempts: {last_err}")

    def _two_band_split_rescue(self, page_img: Image.Image) -> list[dict[str, Any]] | None:
        """Universal 2-band vertical split rescue when full-page JSON truncates or loops."""
        w, h = page_img.size
        bands = [
            (0.0, 0.54, page_img.crop((0, 0, w, int(round(h * 0.54))))),
            (0.46, 1.0, page_img.crop((0, int(round(h * 0.46)), w, h))),
        ]
        merged: list[dict[str, Any]] = []
        for y_start, y_end, band_img in bands:
            raw, fin = self._chat_image(band_img, PROMPT_STRUCTURED_JSON, max_tokens=14336)
            regs = _parse_regions_json(raw)
            if not regs or fin == "length" or _has_repetition_loop(raw):
                raw2, fin2 = self._chat_image(band_img, PROMPT_STRUCTURED_JSON, max_tokens=14336, repetition_penalty=1.08)
                regs2 = _parse_regions_json(raw2)
                if regs2 and fin2 != "length" and not _has_repetition_loop(raw2):
                    raw, fin, regs = raw2, fin2, regs2
            span = y_end - y_start
            if not regs:
                # Only fall back to Markdown when JSON parse completely failed (avoid 3rd 8192-tok stall on dense bands)
                raw_md, fin_md = self._chat_image(band_img, PROMPT_MARKDOWN, max_tokens=14336, repetition_penalty=1.08)
                raw_md_c = close_truncated_html_table(raw_md.strip())
                if raw_md_c and not _has_repetition_loop(raw_md_c):
                    gy0 = round((0.0 if y_start == 0.0 else 0.50) * 1000.0, 2)
                    gy1 = round((0.50 if y_start == 0.0 else 1.0) * 1000.0, 2)
                    cat = "table" if "<table" in raw_md_c.lower() else "text"
                    if (
                        y_start > 0.0
                        and cat == "table"
                        and merged
                        and merged[-1]["category"] == "table"
                        and "<table" in str(merged[-1].get("content") or "").lower()
                    ):
                        merged[-1]["content"] = _merge_split_table_html(str(merged[-1]["content"]), raw_md_c)
                        merged[-1]["bbox"][3] = max(merged[-1]["bbox"][3], gy1)
                        continue
                    merged.append({"bbox": [0.0, gy0, 1000.0, gy1], "category": cat, "content": raw_md_c})
                    continue
                return None
            for r in regs:
                x0, by0, x1, by1 = r["bbox"]
                gy0 = round((y_start + (by0 / 1000.0) * span) * 1000.0, 2)
                gy1 = round((y_start + (by1 / 1000.0) * span) * 1000.0, 2)
                ymid = 0.5 * (gy0 + gy1)
                # Deduplicate overlap zone cleanly by midpoint ownership
                if y_start == 0.0 and ymid > 505.0:
                    continue
                if y_start > 0.0 and ymid <= 505.0:
                    continue
                # Seamlessly merge continuation table split across Band 1 and Band 2 (eliminates overlap row duplication!)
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

    def _dense_table_multiband_page_rescue(self, page_img: Image.Image) -> list[dict[str, Any]] | None:
        """Pure-vision 3-4 band header-preserving table rescue when a full-page dense table truncates."""
        _, h = page_img.size
        if h < 700:
            return None
        eff_band_h = min(1450, max(520, int(round(h * 0.36))))
        bands = split_tall_table_bands(page_img, max_band_height=eff_band_h, header_height_ratio=0.14, overlap_px=80)[:4]
        if len(bands) < 2:
            return None
        band_htmls: list[str] = []
        for bd in bands:
            try:
                braw, _ = self._chat_image(
                    bd, TABLE_CROP_PROMPT, max_tokens=6144, temperature=0.0, repetition_penalty=1.06
                )
                braw_c = close_truncated_html_table(braw)
                band_htmls.append(braw_c)
            finally:
                if bd is not page_img:
                    bd.close()
        stitched = stitch_banded_table_htmls(band_htmls)
        if not stitched or stitched.lower().count("<tr") < 6:
            return None
        return [{"bbox": [20.0, 20.0, 980.0, 980.0], "category": "table", "content": stitched}]

    def _render_crop_oriented(
        self,
        pdf_path: Path,
        bbox: tuple[float, float, float, float],
        page_index: int,
        *,
        dpi: float,
        pad_frac: float,
        max_side: int = 2400,
        derot_cw: int = 0,
    ) -> Image.Image:
        if derot_cw == 0:
            return _cap_img_side(
                render_pdf_crop_rgb(pdf_path, bbox, page_index=page_index, dpi=dpi, pad_frac=pad_frac, max_side=max_side),
                max_side,
            )
        full_hi = _rotate_pil_cw(
            render_pdf_page_rgb(pdf_path, page_index=page_index, dpi=dpi, max_side=4800), derot_cw
        )
        try:
            fw, fh = full_hi.size
            x0, y0, x1, y1 = bbox
            bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
            px, py = max(8.0, bw * pad_frac), max(8.0, bh * pad_frac)
            box = (
                max(0, int(round(max(0.0, x0 - px) / 1000.0 * fw))),
                max(0, int(round(max(0.0, y0 - py) / 1000.0 * fh))),
                min(fw, max(1, int(round(min(1000.0, x1 + px) / 1000.0 * fw)))),
                min(fh, max(1, int(round(min(1000.0, y1 + py) / 1000.0 * fh)))),
            )
            crop = full_hi.crop(box) if (box[2] > box[0] + 2 and box[3] > box[1] + 2) else full_hi.copy()
            return _cap_img_side(crop, max_side)
        finally:
            full_hi.close()

    def _refine_charts(
        self,
        pdf_path: Path,
        page_index: int,
        regions: list[dict[str, Any]],
        page_ir: PdfPageIR | None = None,
        *,
        derot_cw: int = 0,
        diag: dict[str, Any] | None = None,
    ) -> int:
        """3-tier 100% Apache-2.0 chart cascade on the exact same 0.85B single weight:
          Tier 1: 450 DPI lossless PNG base crop + guarded sub-panel split (100% pure-vision!)
          Tier 2: Clean 5-Lens (+ optional 2-Lens ISO-32000 vecprompt) Apache-2.0 Suite
                  (base450, calibrated visual ruler350, region-aware expanded400,
                   div350_t030, retry450_t045, [vecprompt450, vecprompt_ruler350])
          Tier 3: Clipped-legend expansion retry + uncovered `figure_title` gap rescue
        """
        refined = 0
        path_ir_loaded = bool(page_ir is not None and (page_ir.rects or page_ir.polylines or page_ir.h_lines))
        path_ir: PdfPageIR | None = page_ir if path_ir_loaded else None

        def _parse_chart_region(
            bbox: tuple[float, float, float, float], is_explicit: bool
        ) -> tuple[dict[str, Any] | None, list[dict[str, Any]], list[str]]:
            nonlocal path_ir_loaded, path_ir
            x0, y0, x1, y1 = bbox
            parsed: dict[str, Any] | None = None
            extra_views: list[dict[str, Any]] = []
            extra_tags: list[str] = []
            raw_base = ""
            ruler_img: Image.Image | None = None

            # Tier 1: 450 DPI crisp lossless PNG chart crop + pure-vision guarded sub-panel split
            crop_img = self._render_crop_oriented(
                pdf_path,
                (x0, y0, x1, y1),
                page_index,
                dpi=self.chart_crop_dpi,
                pad_frac=0.02,
                max_side=2400,
                derot_cw=derot_cw,
            )
            try:
                raw_base, _ = self._chat_image(crop_img, PROMPT_CHART_JSON, max_tokens=8192)
                p0 = _parse_chart_json(raw_base)
                if p0 is None:
                    raw_base_r, _ = self._chat_image(crop_img, PROMPT_CHART_JSON, max_tokens=8192, temperature=0.15)
                    p0 = _parse_chart_json(raw_base_r)
                if is_explicit and p0 is not None:
                    b_p0 = p0.get("values") if isinstance(p0.get("values"), dict) else p0.get("panels")
                    tot_p0, num_p0 = _count_chart_scalars(b_p0)
                    # Only attempt sub-panel split when full-crop `p0` is sparse/collapsed (V3.2.8c);
                    # NEVER overwrite a healthy full-crop single chart with synthetic Panel 1 / Panel 2 half-crops!
                    if tot_p0 < 6 or num_p0 < 4:
                        sub_boxes = detect_chart_subpanels(crop_img)
                        if (
                            len(sub_boxes) < 2
                            and derot_cw == 0
                            and page_ir is not None
                            and page_ir.is_digital_pdf
                        ):
                            if not path_ir_loaded:
                                path_ir_loaded = True
                                try:
                                    path_ir = extract_pdf_page_ir(
                                        pdf_path, page_index=page_index, extract_paths=True, extract_widgets=False
                                    )
                                except Exception:
                                    path_ir = page_ir
                            sub_boxes = _detect_vector_chart_subpanels_ir(path_ir, (x0, y0, x1, y1), crop_img.size)
                        if len(sub_boxes) >= 2:
                            panel_objs: list[dict[str, Any] | None] = []
                            for sb in sub_boxes:
                                scrop = crop_img.crop(sb)
                                try:
                                    sraw, _ = self._chat_image(scrop, PROMPT_CHART_JSON, max_tokens=8192)
                                    panel_objs.append(_parse_chart_json(sraw))
                                finally:
                                    scrop.close()
                            merged_mp, used_mp = merge_subpanel_chart_objs(p0, panel_objs)
                            if used_mp and merged_mp is not None:
                                p0 = merged_mp
                parsed = p0

                # Determine whether an `image` candidate actually parsed as a data chart before spending multi-view calls
                is_confirmed_chart = is_explicit
                if not is_confirmed_chart and parsed is not None:
                    b_chk = parsed.get("values") if isinstance(parsed.get("values"), dict) else parsed.get("panels")
                    tv_chk, nv_chk = _count_chart_scalars(b_chk)
                    if tv_chk >= 3 and nv_chk >= 2:
                        is_confirmed_chart = True

                # Tier 2: Clean Apache-2.0 Multi-Lens Suite (pure-vision lenses + optional ISO-32000 PDF lenses)
                # Keeps `parsed` 100% pure-vision (for strict Track 1 honesty!) and stores tagged `extra_views`
                # so Track 2 (`document_parser_full`) applies Vector-Lock / Data-Label / MBR / Median!
                run_multilens = is_confirmed_chart and (
                    self.enable_selective_vecview_charts
                    or self.multiview_raster_charts
                    or self.enable_pure_vision_chart_consensus
                )
                if run_multilens and pdf_path.suffix.lower() == ".pdf":
                    if (
                        self.enable_pdf_ir_inspection
                        and not path_ir_loaded
                        and page_ir is not None
                        and page_ir.is_digital_pdf
                    ):
                        path_ir_loaded = True
                        try:
                            path_ir = extract_pdf_page_ir(
                                pdf_path, page_index=page_index, extract_paths=True, extract_widgets=False
                            )
                        except Exception:
                            path_ir = page_ir
                    chk_ir = (path_ir if path_ir is not None else page_ir) if self.enable_pdf_ir_inspection else None

                    rescue_views: list[dict[str, Any]] = []
                    rescue_tags: list[str] = []
                    pure_vision_views: list[dict[str, Any]] = []
                    if p0 is not None:
                        p0_tagged = dict(p0)
                        p0_tagged["_lens_tag"] = "lens0_base450"
                        rescue_views.append(p0_tagged)
                        rescue_tags.append("lens0_base450")
                        pure_vision_views.append(p0)

                    # Lens 1: Calibrated Visual Ruler 350 DPI (Track 2 digital PDFs only; skips dual-Y!)
                    if (
                        self.enable_selective_vecview_charts
                        and self.enable_pdf_ir_inspection
                        and derot_cw == 0
                        and chk_ir is not None
                        and chk_ir.is_digital_pdf
                    ):
                        try:
                            axes_dual = detect_chart_linear_axes_ir(chk_ir, (x0, y0, x1, y1), allow_dual_y=True)
                            n_y_axes = sum(1 for ax in axes_dual if ax.orientation == "y")
                            if n_y_axes <= 1:
                                base_r_img = self._render_crop_oriented(
                                    pdf_path,
                                    (x0, y0, x1, y1),
                                    page_index,
                                    dpi=350.0,
                                    pad_frac=0.014,
                                    max_side=2400,
                                    derot_cw=0,
                                )
                                try:
                                    ruler_img, _ = overlay_calibrated_ruler_on_crop(
                                        base_r_img, chk_ir, (x0, y0, x1, y1), pad_frac=0.014
                                    )
                                finally:
                                    base_r_img.close()
                                if ruler_img is not None:
                                    r_raw, _ = self._chat_image(
                                        ruler_img, PROMPT_CHART_JSON, max_tokens=4096, temperature=0.0
                                    )
                                    r_p = _parse_chart_json(r_raw)
                                    if r_p is not None:
                                        r_p["_lens_tag"] = "lens1_ruler350"
                                        rescue_views.append(r_p)
                                        rescue_tags.append("lens1_ruler350")
                        except Exception:
                            pass

                    # Lens 1b: V3.2.10 100% Pure-Vision Self-Ruler 2.0 (narrow strip tick OCR -> sub-pixel comb-filter -> PIL ruler -> re-read)
                    if (
                        self.enable_pure_vision_self_ruler
                        and not self.enable_selective_vecview_charts
                        and crop_img.width >= 240
                        and crop_img.height >= 160
                    ):
                        pv_ruler_img: Image.Image | None = None
                        left_strip: Image.Image | None = None
                        bot_strip: Image.Image | None = None
                        try:
                            strip_w = max(80, int(round(crop_img.width * 0.14)))
                            left_strip = crop_img.crop((0, 0, strip_w, crop_img.height))
                            y_raw, _ = self._chat_image(left_strip, PROMPT_CHART_YTICKS, max_tokens=160, temperature=0.0)
                            pv_ruler_img, _ = overlay_self_calibrated_ruler_from_ticks(
                                crop_img, y_raw, orientation="y"
                            )
                            if pv_ruler_img is None:
                                strip_h = max(72, int(round(crop_img.height * 0.22)))
                                bot_strip = crop_img.crop((0, crop_img.height - strip_h, crop_img.width, crop_img.height))
                                x_raw, _ = self._chat_image(
                                    bot_strip, PROMPT_CHART_XTICKS, max_tokens=160, temperature=0.0
                                )
                                pv_ruler_img, _ = overlay_self_calibrated_ruler_from_ticks(
                                    crop_img, x_raw, orientation="x"
                                )
                            if pv_ruler_img is not None:
                                pr_raw, _ = self._chat_image(
                                    pv_ruler_img, PROMPT_CHART_JSON, max_tokens=4096, temperature=0.0
                                )
                                pr_p = _parse_chart_json(pr_raw)
                                if pr_p is not None:
                                    pure_vision_views.append(dict(pr_p))
                                    pr_p["_lens_tag"] = "pv_ruler350"
                                    rescue_views.append(pr_p)
                                    rescue_tags.append("pv_ruler350")
                        except Exception:
                            pass
                        finally:
                            if left_strip is not None:
                                left_strip.close()
                            if bot_strip is not None:
                                bot_strip.close()
                            if pv_ruler_img is not None:
                                pv_ruler_img.close()

                    # Lens 2: Region-Aware Expanded 400 DPI (pure vision — captures clipped legends & outer titles)
                    exp_bb = _compute_region_aware_expanded_bbox((x0, y0, x1, y1), regions)
                    exp_v_img = self._render_crop_oriented(
                        pdf_path, exp_bb, page_index, dpi=400.0, pad_frac=0.02, max_side=2400, derot_cw=derot_cw
                    )
                    try:
                        e_raw, _ = self._chat_image(exp_v_img, PROMPT_CHART_JSON, max_tokens=4096, temperature=0.0)
                        e_p = _parse_chart_json(e_raw)
                        if e_p is not None:
                            pure_vision_views.append(dict(e_p))
                            e_p["_lens_tag"] = "lens2_expanded400"
                            rescue_views.append(e_p)
                            rescue_tags.append("lens2_expanded400")
                    finally:
                        exp_v_img.close()

                    # Lens 3 & Lens 4: Pure-vision diverse-temperature crops for 3-agree median denoising
                    for tag_v, dpi_v, pad_f, temp_v in (
                        ("lens3_div350_t030", 350.0, 0.04, 0.30),
                        ("lens4_retry_t045", self.chart_crop_dpi, 0.05, 0.45),
                    ):
                        rv_img = self._render_crop_oriented(
                            pdf_path,
                            (x0, y0, x1, y1),
                            page_index,
                            dpi=dpi_v,
                            pad_frac=pad_f,
                            max_side=2400,
                            derot_cw=derot_cw,
                        )
                        try:
                            rv_raw, _ = self._chat_image(
                                rv_img,
                                PROMPT_CHART_JSON,
                                max_tokens=4096,
                                temperature=temp_v,
                            )
                            rv_p = _parse_chart_json(rv_raw)
                            if rv_p is not None:
                                rv_p["_lens_tag"] = tag_v
                                rescue_views.append(rv_p)
                                rescue_tags.append(tag_v)
                        finally:
                            rv_img.close()

                    # Lens 5: Pure-vision 450 DPI + 16px Half-Token Nyquist Phase-Shift (Track 1 & Track 2!)
                    nyq_img = ImageOps.expand(crop_img, border=16, fill=(255, 255, 255))
                    try:
                        nyq_raw, _ = self._chat_image(
                            nyq_img, PROMPT_CHART_JSON, max_tokens=4096, temperature=0.10
                        )
                        nyq_p = _parse_chart_json(nyq_raw)
                        if nyq_p is not None:
                            pure_vision_views.append(dict(nyq_p))
                            nyq_p["_lens_tag"] = "lens5_nyquist450_p16"
                            rescue_views.append(nyq_p)
                            rescue_tags.append("lens5_nyquist450_p16")
                            if diag is not None:
                                diag["s3_charts_nyquist"] = int(diag.get("s3_charts_nyquist", 0)) + 1
                    finally:
                        nyq_img.close()

                    # Lenses 6 & 7: ISO-32000 PDF-grounded chart prompt views (Track 2 ONLY!)
                    if (
                        self.enable_dualmode_pdf_grounding
                        and self.enable_pdf_ir_inspection
                        and derot_cw == 0
                        and chk_ir is not None
                        and chk_ir.is_digital_pdf
                    ):
                        try:
                            _vctx_res = extract_pdf_chart_vector_context_v2_ir(chk_ir, (x0, y0, x1, y1))
                            vctx = _vctx_res[0] if isinstance(_vctx_res, tuple) else _vctx_res
                            if not vctx:
                                ginfo = extract_pdf_chart_grounding_ir(chk_ir, bbox_norm=(x0, y0, x1, y1))
                                if ginfo.get("has_axes") or ginfo.get("has_vectors"):
                                    vctx = str(ginfo["context"])
                            if vctx:
                                vp_prompt = build_pdf_grounded_chart_prompt(PROMPT_CHART_JSON, vctx)
                                vp_raw, _ = self._chat_image(crop_img, vp_prompt, max_tokens=8192, temperature=0.0)
                                vp_p = _parse_chart_json(vp_raw)
                                if vp_p is not None:
                                    vp_p["_lens_tag"] = "lens5_vecprompt450"
                                    rescue_views.append(vp_p)
                                    rescue_tags.append("lens5_vecprompt450")
                                if ruler_img is not None:
                                    vpr_raw, _ = self._chat_image(
                                        ruler_img, vp_prompt, max_tokens=8192, temperature=0.0
                                    )
                                    vpr_p = _parse_chart_json(vpr_raw)
                                    if vpr_p is not None:
                                        vpr_p["_lens_tag"] = "lens6_vecprompt_ruler350"
                                        rescue_views.append(vpr_p)
                                        rescue_tags.append("lens6_vecprompt_ruler350")
                        except Exception:
                            pass

                    # Pure-vision multi-view consensus for Track 1 `parsed` (uses ZERO PDF-grounded views!)
                    if is_explicit and self.multiview_raster_charts and len(pure_vision_views) >= 2:
                        fused_pv = _fuse_multiview_charts(pure_vision_views)
                        if fused_pv is not None:
                            parsed = fused_pv

                    if rescue_views:
                        if parsed is None:
                            parsed = rescue_views[0]
                        if len(rescue_views) >= 2:
                            extra_views = rescue_views
                            extra_tags = rescue_tags
            finally:
                crop_img.close()
                if ruler_img is not None:
                    ruler_img.close()

            # Tier 3: Region-aware legend-expansion view (NON-DESTRUCTIVE: append as candidate view, never clobber base450!)
            if is_explicit and parsed is not None and needs_legend_expanded_crop(parsed):
                exp_box = _compute_region_aware_expanded_bbox((x0, y0, x1, y1), regions)
                exp_img = self._render_crop_oriented(
                    pdf_path, exp_box, page_index, dpi=min(400.0, self.chart_crop_dpi), pad_frac=0.02, max_side=2400, derot_cw=derot_cw
                )
                try:
                    raw_exp, _ = self._chat_image(exp_img, PROMPT_CHART_JSON, max_tokens=8192)
                    p_exp = _parse_chart_json(raw_exp)
                    if p_exp is not None and not needs_legend_expanded_crop(p_exp):
                        b_exp = p_exp.get("values") if isinstance(p_exp.get("values"), dict) else p_exp.get("panels")
                        b_old = parsed.get("values") if isinstance(parsed.get("values"), dict) else parsed.get("panels")
                        t_exp, n_exp = _count_chart_scalars(b_exp)
                        t_old, _ = _count_chart_scalars(b_old)
                        if n_exp >= 2 and t_exp >= max(2, int(t_old * 0.7)):
                            if not extra_views:
                                extra_views = [parsed, p_exp]
                                extra_tags = ["base450", "legend_expanded400"]
                            else:
                                extra_views.append(p_exp)
                                extra_tags.append("legend_expanded400")
                finally:
                    exp_img.close()

            return parsed, extra_views, extra_tags

        for reg in regions:
            cat = reg["category"]
            x0, y0, x1, y1 = reg["bbox"]
            is_explicit_chart = cat == "chart"
            is_figure_cand = False
            if not (is_explicit_chart or is_figure_cand):
                continue
            parsed, extra_views, extra_tags = _parse_chart_region((x0, y0, x1, y1), is_explicit_chart)
            if parsed is None:
                continue
            body_node = parsed.get("values") if isinstance(parsed.get("values"), dict) else parsed.get("panels")
            total_v, num_v = _count_chart_scalars(body_node)
            if not is_explicit_chart and (total_v < 3 or num_v < 2):
                continue
            if total_v >= 1:
                reg["category"] = "chart"
                reg["chart_json"] = parsed
                if extra_views:
                    reg["chart_views"] = extra_views
                    if extra_tags:
                        reg["chart_view_tags"] = extra_tags
                reg["chart_markdown"] = chart_json_to_html_markdown(parsed)
                refined += 1

        # Universal uncovered `figure_title` vertical gap rescue (catches Pass-1 missed charts under a figure caption!)
        if refined == 0 and not any(r.get("category") in ("chart", "image", "table") for r in regions):
            fig_titles = [(idx, r) for idx, r in enumerate(regions) if r.get("category") == "figure_title"]
            for idx_ft, ft in fig_titles[:2]:
                fx0, fy0, fx1, fy1 = ft["bbox"]
                # Find nearest region strictly below fy1
                below_ys = [float(r["bbox"][1]) for r in regions if float(r["bbox"][1]) >= fy1 - 2.0 and r is not ft]
                gap_y1 = min(below_ys) if below_ys else 940.0
                if gap_y1 - fy1 >= 150.0:
                    gx0, gy0, gx1, gy1 = max(20.0, min(fx0, 100.0)), fy1 + 2.0, min(980.0, max(fx1, 900.0)), gap_y1 - 4.0
                    parsed, extra_views, extra_tags = _parse_chart_region((gx0, gy0, gx1, gy1), is_explicit=False)
                    if parsed is not None:
                        body_node = parsed.get("values") if isinstance(parsed.get("values"), dict) else parsed.get("panels")
                        total_v, num_v = _count_chart_scalars(body_node)
                        if total_v >= 4 and num_v >= 3:
                            new_reg: dict[str, Any] = {
                                "bbox": [round(gx0, 2), round(gy0, 2), round(gx1, 2), round(gy1, 2)],
                                "category": "chart",
                                "content": f'<img src="images/bbox_{int(gx0)}_{int(gy0)}_{int(gx1)}_{int(gy1)}.jpg" />',
                                "chart_json": parsed,
                                "chart_markdown": chart_json_to_html_markdown(parsed),
                            }
                            if extra_views:
                                new_reg["chart_views"] = extra_views
                                if extra_tags:
                                    new_reg["chart_view_tags"] = extra_tags
                            regions.insert(idx_ft + 1, new_reg)
                            refined += 1
                            break

        # Unified Stage 3 Pure-Physics Charts Cascade (G1 multipanel, G2 shared-legend, G3 promotion, G4 broken rescue, VG)
        if self.enable_stage3_physics_cascades and self.enable_stage3_charts and pdf_path.suffix.lower() == ".pdf":
            if (
                self.enable_pdf_ir_inspection
                and not path_ir_loaded
                and page_ir is not None
                and page_ir.is_digital_pdf
                and any(str(r.get("category") or "").lower() in ("chart", "image", "table") for r in regions)
            ):
                path_ir_loaded = True
                try:
                    path_ir = extract_pdf_page_ir(
                        pdf_path, page_index=page_index, extract_paths=True, extract_widgets=False
                    )
                except Exception:
                    path_ir = page_ir
            from .stage3_physics_cascades import run_stage3_charts_cascade

            refined += run_stage3_charts_cascade(
                self,
                pdf_path,
                page_index,
                regions,
                path_ir if self.enable_pdf_ir_inspection else None,
                derot_cw=derot_cw,
                allow_pdf_ir=self.enable_pdf_ir_inspection,
                allow_dualmode=bool(self.enable_dualmode_pdf_grounding and self.enable_pdf_ir_inspection),
                diag=diag,
            )

        return refined

    def _refine_dense_tables(
        self,
        pdf_path: Path,
        page_index: int,
        regions: list[dict[str, Any]],
        page_ir: PdfPageIR | None = None,
        *,
        page_finish_reason: str | None = None,
        derot_cw: int = 0,
        stage1_only: bool = False,
    ) -> int:
        """Strictly monotonic Phase A-2 high-DPI table crop + tall-table band stitching + deterministic TTC."""
        def _clamp_sibling_bb(
            bb_in: tuple[float, float, float, float],
            sibs: list[tuple[float, float, float, float]],
            pad_x: float,
            pad_y: float,
        ) -> tuple[float, float, float, float]:
            bx0, by0, bx1, by1 = bb_in
            cx0, cy0 = max(0.0, bx0 - pad_x), max(0.0, by0 - pad_y)
            cx1, cy1 = min(1000.0, bx1 + pad_x), min(1000.0, by1 + pad_y)
            for sx0, sy0, sx1, sy1 in sibs:
                if min(bx1, sx1) - max(bx0, sx0) > 25.0:
                    if sy1 <= by0 + 2.0 and sy1 > cy0:
                        cy0 = max(cy0, 0.5 * (sy1 + by0))
                    if sy0 >= by1 - 2.0 and sy0 < cy1:
                        cy1 = min(cy1, 0.5 * (by1 + sy0))
                if min(by1, sy1) - max(by0, sy0) > 25.0:
                    if sx1 <= bx0 + 2.0 and sx1 > cx0:
                        cx0 = max(cx0, 0.5 * (sx1 + bx0))
                    if sx0 >= bx1 - 2.0 and sx0 < cx1:
                        cx1 = min(cx1, 0.5 * (bx1 + sx0))
            return (min(cx0, bx0), min(cy0, by0), max(cx1, bx1), max(cy1, by1))

        all_tbl_bbs = {
            idx_t: tuple(float(v) for v in r_t["bbox"])
            for idx_t, r_t in enumerate(regions)
            if r_t.get("category") == "table" and isinstance(r_t.get("bbox"), (list, tuple)) and len(r_t["bbox"]) == 4
        }
        refined = 0
        budget = 0
        for idx_reg, reg in enumerate(regions):
            if reg["category"] != "table" or budget >= 4:
                continue
            x0, y0, x1, y1 = [float(v) for v in reg["bbox"]]
            orig_content = str(reg.get("content") or "")
            # Checkbox-form protection: never let table crop/TTC drop checkbox alignment on form tables
            if any(ch in orig_content for ch in ("☐", "☑", "☒")):
                continue

            sib_bbs = [b for j_t, b in all_tbl_bbs.items() if j_t != idx_reg]
            vx0, vy0, vx1, vy1 = _clamp_sibling_bb((x0, y0, x1, y1), sib_bbs, pad_x=4.0, pad_y=4.0)
            gx0, gy0, gx1, gy1 = _clamp_sibling_bb((x0, y0, x1, y1), sib_bbs, pad_x=10.0, pad_y=10.0)

            # Extract digital PDF words inside sibling-clamped table bbox (zero multi-table bleed!)
            tbl_words: list[str] | None = None
            if page_ir is not None and page_ir.is_digital_pdf and page_ir.words and derot_cw == 0:
                tbl_words = [
                    w.text
                    for w in page_ir.words
                    if vx0 <= 0.5 * (w.bbox[0] + w.bbox[2]) <= vx1
                    and vy0 <= 0.5 * (w.bbox[1] + w.bbox[3]) <= vy1
                    and w.text.strip()
                ]
            _, orig_det = _table_deterministic_score(orig_content, tbl_words)
            orig_pdf_rec = float(orig_det["pdf_recall"]) if (tbl_words and len(tbl_words) >= 12) else None

            # Stage 1: Monotonic Phase A-2 high-DPI crop refinement (col_mismatch, dense_tall, broken/truncated, low_pdf_recall)
            should_a2, reason_a2 = needs_table_refinement(reg, page_finish_reason=page_finish_reason)
            if not should_a2 and tbl_words and len(tbl_words) >= 24 and float(orig_det.get("pdf_recall", 1.0)) < 0.62:
                should_a2, reason_a2 = True, "low_pdf_recall"
            crop_img: Image.Image | None = None
            stage1_hit_length = False
            try:
                if should_a2:
                    budget += 1
                    crop_img = self._render_crop_oriented(
                        pdf_path, (x0, y0, x1, y1), page_index, dpi=self.crop_dpi, pad_frac=0.045, max_side=2400, derot_cw=derot_cw
                    )
                    tbl_prompt = TABLE_CROP_PROMPT
                    if page_ir is not None and page_ir.is_digital_pdf and page_ir.tounicode_clean and not page_ir.is_garbled_text:
                        from .vector_table_engine import extract_pdf_table_grounding_a2
                        _g_ctx = extract_pdf_table_grounding_a2(page_ir, (gx0, gy0, gx1, gy1), pad_norm=0.0, derot_cw=derot_cw)
                        if _g_ctx.get("has_pdf_signal") and _g_ctx.get("context"):
                            tbl_prompt = (
                                f"{TABLE_CROP_PROMPT}\n\n"
                                "Use the ISO-32000 PDF table grounding below when present to verify every row, column value, "
                                "and verbatim cell text without skipping rows, while ALWAYS verifying exact multi-level header "
                                "colspan/rowspan hierarchy and empty-cell alignment against the table image:\n"
                                f"{_g_ctx['context']}"
                            )
                    cand_raw, fin_c = self._chat_image(crop_img, tbl_prompt, max_tokens=10240, temperature=0.0)
                    stage1_hit_length = fin_c == "length"
                    cand_html = close_truncated_html_table(cand_raw)
                    if (stage1_hit_length or not sanitize_table_html_no_th(cand_raw)) and crop_img.height >= 850:
                        eff_band_h = min(1650, max(520, int(round(crop_img.height * 0.45))))
                        bands = split_tall_table_bands(crop_img, max_band_height=eff_band_h)[:4]
                        if len(bands) >= 2:
                            band_htmls: list[str] = []
                            for bd in bands:
                                try:
                                    braw, _ = self._chat_image(
                                        bd, TABLE_CROP_PROMPT, max_tokens=6144, temperature=0.0, repetition_penalty=1.08
                                    )
                                    band_htmls.append(close_truncated_html_table(braw))
                                finally:
                                    if bd is not crop_img:
                                        bd.close()
                            stitched = stitch_banded_table_htmls(band_htmls)
                            if stitched:
                                cand_html = stitched
                    ref_pdf_rec = None
                    if orig_pdf_rec is not None:
                        clean_c = sanitize_table_html_no_th(cand_html)
                        if clean_c:
                            _, ref_det = _table_deterministic_score(clean_c, tbl_words)
                            ref_pdf_rec = float(ref_det["pdf_recall"])
                    chosen_html, accepted, _ = select_better_table_html(
                        orig_content,
                        cand_html,
                        reason_a2,
                        orig_pdf_recall=orig_pdf_rec,
                        ref_pdf_recall=ref_pdf_rec,
                    )
                    if accepted and not (orig_content.lower().count("<table") == 1 and chosen_html.lower().count("<table") != 1):
                        reg["content"] = chosen_html
                        refined += 1

                if stage1_only:
                    continue
                # Stage 2: Follow-on 0.1ms deterministic TTC Best-of-2 ONLY if a defect persists
                cur_content = str(reg.get("content") or "")
                tables_cur = _TABLE_BLOCK_RE.findall(cur_content)
                cur_html = "\n\n".join(tables_cur) if tables_cur else cur_content
                best_sc, diag = _table_deterministic_score(cur_html, tbl_words)
                low_rec_defect = bool(tbl_words and len(tbl_words) >= 24 and float(diag.get("pdf_recall", 1.0)) < 0.62)
                if diag.get("defect") and (not stage1_hit_length or low_rec_defect) and budget < 4:
                    if crop_img is None:
                        budget += 1
                        crop_img = self._render_crop_oriented(
                            pdf_path, (x0, y0, x1, y1), page_index, dpi=self.crop_dpi, pad_frac=0.045, max_side=2400, derot_cw=derot_cw
                        )
                    best_html = cur_html
                    cur_modal_w = int(diag.get("modal_w") or 0)
                    cur_pdf_rec = float(diag.get("pdf_recall", 1.0))
                    cur_num_rec = float(diag.get("num_recall", 1.0))
                    cur_spans = int(diag.get("span_count") or 0)
                    skip_stoch_ttc = (
                        bool(diag.get("closed"))
                        and bool(diag.get("header_ok"))
                        and float(diag.get("grid_parity", 0.0)) >= 0.82
                        and (tbl_words is None or cur_pdf_rec >= 0.80)
                        and float(diag.get("dup_row_rate", 0.0)) < 0.25
                    )
                    for temp in (() if skip_stoch_ttc else (0.25, 0.45)):
                        raw_t, fin_t = self._chat_image(
                            crop_img, TABLE_CROP_PROMPT, max_tokens=8192, temperature=temp, repetition_penalty=1.05
                        )
                        if fin_t == "length":
                            break
                        if _has_repetition_loop(raw_t):
                            continue
                        cands = _TABLE_BLOCK_RE.findall(raw_t)
                        if not cands:
                            continue
                        cand_html = "\n\n".join(cands)
                        sc, c_diag = _table_deterministic_score(cand_html, tbl_words)
                        old_rows = int(diag.get("n_rows") or 0)
                        cand_rows = int(c_diag.get("n_rows") or 0)
                        cand_modal_w = int(c_diag.get("modal_w") or 0)
                        cand_pdf_rec = float(c_diag.get("pdf_recall", 1.0))
                        cand_num_rec = float(c_diag.get("num_recall", 1.0))
                        cand_spans = int(c_diag.get("span_count") or 0)
                        if diag.get("closed") and cur_modal_w >= 3 and cand_modal_w < cur_modal_w and not low_rec_defect:
                            continue
                        if tbl_words is None and diag.get("closed") and cur_spans >= 2 and cand_spans < int(0.65 * cur_spans):
                            continue
                        if tbl_words and len(tbl_words) >= 12:
                            if cand_pdf_rec < cur_pdf_rec - 0.01 or cand_num_rec < cur_num_rec - 0.01:
                                continue
                            if diag.get("closed") and cand_pdf_rec < cur_pdf_rec + 0.015 and float(diag.get("grid_parity", 0.0)) >= 0.78:
                                continue
                        if sc > best_sc + 0.03 and c_diag.get("closed") and cand_rows >= max(2, int(old_rows * 0.88)):
                            best_sc = sc
                            best_html = cand_html
                            if not c_diag.get("defect") and sc >= 0.96:
                                break
                    if best_html != cur_html:
                        reg["content"] = best_html
                        refined += 1
            finally:
                if crop_img is not None:
                    crop_img.close()
        return refined

    def _rescue_zero_table_page(
        self,
        pdf_path: Path,
        page_index: int,
        regions: list[dict[str, Any]],
        page_ir: PdfPageIR | None,
        *,
        derot_cw: int = 0,
    ) -> int:
        """General 0-table visual/vector retry gate: retry TABLE_CROP_PROMPT at 360 DPI when strong grid/tabular density exists yet VLM emitted 0 tables."""
        if derot_cw != 0 or pdf_path.suffix.lower() != ".pdf" or not regions:
            return 0
        if any(
            "<table" in str(r.get("content") or "").lower()
            or r.get("category") == "table"
            or ("\n|" in str(r.get("content") or "") and "|---" in str(r.get("content") or ""))
            for r in regions
        ):
            return 0
        if any(str(r.get("category") or "").lower() == "chart" for r in regions):
            return 0
        if page_ir is None or not page_ir.is_digital_pdf or len(page_ir.words) < 40:
            return 0

        grid_bbox: tuple[float, float, float, float] | None = None
        try:
            p_ir = extract_pdf_page_ir(pdf_path, page_index=page_index, extract_paths=True, extract_widgets=False)
            long_h = [s for s in p_ir.h_lines if (s.x1 - s.x0) >= 240.0 and not s.is_white]
            long_v = [s for s in p_ir.v_lines if (s.y1 - s.y0) >= 80.0 and not s.is_white]
            if len(long_h) >= 4 and len(long_v) >= 3:
                hx0, hx1 = min(s.x0 for s in long_h), max(s.x1 for s in long_h)
                hy0, hy1 = min(s.y0 for s in long_h), max(s.y1 for s in long_h)
                inter_v = [v for v in long_v if hx0 - 10.0 <= v.x0 <= hx1 + 10.0 and v.y1 >= hy0 - 10.0 and v.y0 <= hy1 + 10.0]
                if len(inter_v) >= 3 and (hx1 - hx0) * (hy1 - hy0) >= 120000.0:
                    grid_bbox = (max(0.0, hx0 - 10.0), max(0.0, hy0 - 12.0), min(1000.0, hx1 + 10.0), min(1000.0, hy1 + 12.0))
        except Exception:
            grid_bbox = None

        if grid_bbox is None and len(page_ir.words) >= 80:
            num_ws = [w for w in page_ir.words if _NUM_RE.search(w.text)]
            if (len(num_ws) / float(len(page_ir.words))) >= 0.35:
                by_y: dict[int, list[float]] = {}
                for w in page_ir.words:
                    by_y.setdefault(round(0.5 * (w.bbox[1] + w.bbox[3]) / 10.0), []).append(w.bbox[0])
                multi_col_rows = sum(1 for xs in by_y.values() if len(xs) >= 4 and (max(xs) - min(xs)) >= 350.0)
                if multi_col_rows >= 8:
                    grid_bbox = (
                        max(0.0, min(w.bbox[0] for w in page_ir.words) - 10.0),
                        max(0.0, min(w.bbox[1] for w in page_ir.words) - 12.0),
                        min(1000.0, max(w.bbox[2] for w in page_ir.words) + 10.0),
                        min(1000.0, max(w.bbox[3] for w in page_ir.words) + 12.0),
                    )
        if grid_bbox is None:
            return 0

        gx0, gy0, gx1, gy1 = grid_bbox
        tbl_words = [
            w.text
            for w in page_ir.words
            if (gx0 - 10.0) <= 0.5 * (w.bbox[0] + w.bbox[2]) <= (gx1 + 10.0)
            and (gy0 - 10.0) <= 0.5 * (w.bbox[1] + w.bbox[3]) <= (gy1 + 10.0)
            and w.text.strip()
        ]
        crop_img = self._render_crop_oriented(
            pdf_path, grid_bbox, page_index, dpi=360.0, pad_frac=0.03, max_side=2800, derot_cw=0
        )
        try:
            raw_t, fin_t = self._chat_image(crop_img, TABLE_CROP_PROMPT, max_tokens=8192, temperature=0.0)
        finally:
            crop_img.close()
        if fin_t == "length" or _has_repetition_loop(raw_t):
            return 0
        cands = _TABLE_BLOCK_RE.findall(raw_t)
        if not cands:
            return 0
        cand_html = "\n\n".join(cands)
        _, diag = _table_deterministic_score(cand_html, tbl_words)
        if not (
            diag.get("closed")
            and int(diag.get("n_rows") or 0) >= 4
            and int(diag.get("modal_w") or 0) >= 3
            and float(diag.get("grid_parity", 0.0)) >= 0.75
            and float(diag.get("pdf_recall", 0.0)) >= 0.55
        ):
            return 0
        kept_regs: list[dict[str, Any]] = []
        inserted = False
        for r in regions:
            rb = r.get("bbox")
            if isinstance(rb, list) and len(rb) == 4:
                rcx, rcy = 0.5 * (float(rb[0]) + float(rb[2])), 0.5 * (float(rb[1]) + float(rb[3]))
                if gx0 <= rcx <= gx1 and gy0 <= rcy <= gy1:
                    if not inserted:
                        kept_regs.append({"bbox": [round(gx0, 2), round(gy0, 2), round(gx1, 2), round(gy1, 2)], "category": "table", "content": cand_html})
                        inserted = True
                    continue
            kept_regs.append(r)
        if not inserted:
            kept_regs.append({"bbox": [round(gx0, 2), round(gy0, 2), round(gx1, 2), round(gy1, 2)], "category": "table", "content": cand_html})
        regions[:] = kept_regs
        return 1

    def _refine_decorated_text_regions_pure_vision(
        self,
        pdf_path: Path,
        page_index: int,
        page_img: Image.Image,
        regions: list[dict[str, Any]],
        *,
        derot_cw: int = 0,
    ) -> int:
        """Pure-vision 400-DPI zoomed re-read on text regions containing interior thin horizontal strokes.

        ZERO PDF text/vector inspection: triggers strictly from rendered raster pixel morphology (or
        Pass-1 `~~`/`<u>` signal) to resolve thin 0.5pt strikethrough/underline lines above ViT patch
        Nyquist limit, and only updates `content` when plain-text word overlap >= 0.82 and `~~`/`<u>`
        markup is present (guaranteeing zero drift on plain text, tables, charts, forms, and layout).
        """
        if pdf_path.suffix.lower() != ".pdf" or not regions:
            return 0
        text_cats = {"text", "title", "section_header", "list_item", "paragraph"}
        page_gray = np.asarray(page_img.convert("L"), dtype=np.uint8)
        trig_idxs: list[int] = []
        for idx, reg in enumerate(regions):
            cat = str(reg.get("category") or "").lower()
            if cat not in text_cats:
                continue
            txt = str(reg.get("content") or "")
            if len(txt) < 15 or "<table" in txt.lower() or _CHK_GLYPH_RE.search(txt):
                continue
            bb = reg.get("bbox")
            if not (isinstance(bb, list) and len(bb) == 4):
                continue
            has_deco = ("~~" in txt) or ("<u>" in txt.lower())
            if has_deco or _region_has_interior_thin_h_stroke(page_gray, bb) >= 1:
                trig_idxs.append(idx)
        if not trig_idxs:
            return 0

        refined = 0
        if len(trig_idxs) >= 4:
            hi_img: Image.Image | None = None
            try:
                hi_img = render_pdf_page_rgb(pdf_path, page_index=page_index, dpi=380.0, max_side=4600)
                if derot_cw:
                    rot_hi = _rotate_pil_cw(hi_img, derot_cw)
                    hi_img.close()
                    hi_img = rot_hi
                hw, hh = hi_img.size
                z_pool: list[tuple[list[float], str]] = []
                for b_i, (ys, ye) in enumerate(((0.0, 0.36), (0.32, 0.68), (0.64, 1.0))):
                    band = hi_img.crop((0, int(round(hh * ys)), hw, int(round(hh * ye))))
                    try:
                        raw_z, fin_z = self._chat_image(band, PROMPT_STRUCTURED_JSON, max_tokens=8192)
                    finally:
                        band.close()
                    if fin_z == "length" or _has_repetition_loop(raw_z):
                        continue
                    z_regs = _parse_regions_json(raw_z) or []
                    span = ye - ys
                    for zr in z_regs:
                        zb = zr.get("bbox")
                        zc = str(zr.get("content") or "").strip()
                        if not zc or not (isinstance(zb, list) and len(zb) == 4):
                            continue
                        gy0 = (ys + (float(zb[1]) / 1000.0) * span) * 1000.0
                        gy1 = (ys + (float(zb[3]) / 1000.0) * span) * 1000.0
                        ym = 0.5 * (gy0 + gy1)
                        if b_i == 0 and ym > 340.0:
                            continue
                        if b_i == 1 and (ym <= 340.0 or ym > 660.0):
                            continue
                        if b_i == 2 and ym <= 660.0:
                            continue
                        z_pool.append(([float(zb[0]), gy0, float(zb[2]), gy1], zc))
                for idx in trig_idxs:
                    reg = regions[idx]
                    old_txt = str(reg.get("content") or "")
                    x0, y0, x1, y1 = [float(v) for v in reg["bbox"]]
                    matched = [
                        zc
                        for zb, zc in z_pool
                        if (0.5 * (zb[1] + zb[3]) >= y0 - 14.0 and 0.5 * (zb[1] + zb[3]) <= y1 + 14.0)
                        and (min(x1, zb[2]) - max(x0, zb[0]) > 0.25 * max(1.0, min(x1 - x0, zb[2] - zb[0])))
                    ]
                    if not matched:
                        continue
                    cand_txt = "\n\n".join(matched).strip()
                    if not cand_txt or _has_repetition_loop(cand_txt):
                        continue
                    if not (("~~" in cand_txt) or ("<u>" in cand_txt.lower()) or ("~~" in old_txt) or ("<u>" in old_txt.lower())):
                        continue
                    if _plain_word_overlap(old_txt, cand_txt) >= 0.82 and cand_txt != old_txt:
                        reg["content"] = cand_txt
                        refined += 1
            except Exception:
                return refined
            finally:
                if hi_img is not None:
                    hi_img.close()
            return refined

        for idx in trig_idxs[:4]:
            reg = regions[idx]
            old_txt = str(reg.get("content") or "")
            x0, y0, x1, y1 = [float(v) for v in reg["bbox"]]
            crop_img: Image.Image | None = None
            try:
                crop_img = self._render_crop_oriented(
                    pdf_path, (x0, y0, x1, y1), page_index, dpi=400.0, pad_frac=0.05, max_side=2400, derot_cw=derot_cw
                )
                raw_z, fin_z = self._chat_image(crop_img, PROMPT_STRUCTURED_JSON, max_tokens=4096)
                if fin_z == "length" or _has_repetition_loop(raw_z):
                    continue
                z_regs = _parse_regions_json(raw_z)
                cand_txt = (
                    "\n\n".join(str(x.get("content") or "").strip() for x in z_regs if str(x.get("content") or "").strip())
                    if z_regs
                    else ""
                )
                if not cand_txt or _has_repetition_loop(cand_txt):
                    continue
                if not (("~~" in cand_txt) or ("<u>" in cand_txt.lower()) or ("~~" in old_txt) or ("<u>" in old_txt.lower())):
                    continue
                if _plain_word_overlap(old_txt, cand_txt) >= 0.82 and cand_txt != old_txt:
                    reg["content"] = cand_txt
                    refined += 1
            except Exception:
                continue
            finally:
                if crop_img is not None:
                    crop_img.close()
        return refined

    def parse_pdf_page(self, pdf_path: Path, page_index: int = 0) -> CleanPageParseResult:
        """Parse one PDF page end-to-end with zero subset or filename awareness (100% Apache-2.0)."""
        t0 = time.perf_counter()
        # Fast lightweight pypdfium2 text-layer IR (paths=False, ~5ms) for auto-derotate, tiny-font DPI zoom & Table TTC
        # Strictly disabled when `enable_pdf_ir_inspection=False` (pure-vision mode: zero PDF inspection beyond raster render).
        page_ir: PdfPageIR | None = None
        if self.enable_pdf_ir_inspection and pdf_path.suffix.lower() == ".pdf":
            try:
                page_ir = extract_pdf_page_ir(pdf_path, page_index=page_index, extract_paths=False, extract_widgets=False)
            except Exception:
                page_ir = None

        eff_dpi = self.full_page_dpi
        eff_max_side = self.full_page_max_side
        if self.enable_tiny_font_zoom and page_ir is not None and page_ir.is_digital_pdf and len(page_ir.words) >= 80:
            fs_vals = sorted(float(w.font_size) for w in page_ir.words if float(getattr(w, "font_size", 0.0) or 0.0) > 1.0)
            if len(fs_vals) >= 40 and fs_vals[len(fs_vals) // 2] < 7.5:
                eff_dpi = max(eff_dpi, 360.0)
                eff_max_side = max(eff_max_side, 3800)

        if page_ir is not None and page_ir.width_pt > 0 and page_ir.height_pt > 0:
            _asp = max(page_ir.width_pt, page_ir.height_pt) / max(1.0, min(page_ir.width_pt, page_ir.height_pt))
            if _asp >= 2.2:
                # Preserve readable short-side width (>=1400px) on extreme tall/wide banners/tables
                eff_max_side = max(eff_max_side, min(6400, int(round(1450.0 * _asp))))

        page_img = render_pdf_page_rgb(
            pdf_path,
            page_index=page_index,
            dpi=eff_dpi,
            max_side=eff_max_side,
        )
        orig_pw, orig_ph = page_img.size

        derot_cw = int(getattr(page_ir, "auto_derotate_cw", 0) or 0) if page_ir is not None else 0
        if derot_cw:
            rot_img = _rotate_pil_cw(page_img, derot_cw)
            page_img.close()
            page_img = rot_img

        used_split = False
        used_md_fb = False
        if page_img.height >= 3600 and (page_img.height / max(1.0, float(page_img.width))) >= 2.2:
            # Ultra-tall continuous page: decode in clean vertical overlapping bands (avoids 16k overflow)
            n_tb = min(4, max(2, int(round(page_img.height / 2100.0))))
            w_p, h_p = page_img.size
            merged_tall: list[dict[str, Any]] = []
            step = 1.0 / float(n_tb)
            for bi in range(n_tb):
                ys = max(0.0, bi * step - (0.03 if bi > 0 else 0.0))
                ye = min(1.0, (bi + 1) * step + (0.03 if bi < n_tb - 1 else 0.0))
                own_lo = 0.0 if bi == 0 else (bi * step * 1000.0)
                own_hi = 1001.0 if bi == n_tb - 1 else ((bi + 1) * step * 1000.0)
                b_img = page_img.crop((0, int(round(h_p * ys)), w_p, int(round(h_p * ye))))
                try:
                    raw_b, fin_b = self._chat_image(b_img, PROMPT_STRUCTURED_JSON, max_tokens=12288)
                    regs_b = _parse_regions_json(raw_b)
                    if not regs_b or fin_b == "length" or _has_repetition_loop(raw_b):
                        raw_b2, fin_b2 = self._chat_image(b_img, PROMPT_STRUCTURED_JSON, max_tokens=12288, repetition_penalty=1.08)
                        regs_b2 = _parse_regions_json(raw_b2)
                        if regs_b2 and fin_b2 != "length" and not _has_repetition_loop(raw_b2):
                            regs_b = regs_b2
                finally:
                    b_img.close()
                if not regs_b:
                    continue
                span_b = ye - ys
                for rb in regs_b:
                    rx0, rby0, rx1, rby1 = rb["bbox"]
                    gy0 = round((ys + (rby0 / 1000.0) * span_b) * 1000.0, 2)
                    gy1 = round((ys + (rby1 / 1000.0) * span_b) * 1000.0, 2)
                    ymid = 0.5 * (gy0 + gy1)
                    if not (own_lo <= ymid < own_hi):
                        continue
                    if (
                        bi > 0
                        and rb["category"] == "table"
                        and merged_tall
                        and merged_tall[-1]["category"] == "table"
                        and "<table" in str(merged_tall[-1].get("content") or "").lower()
                        and "<table" in str(rb.get("content") or "").lower()
                    ):
                        merged_tall[-1]["content"] = _merge_split_table_html(str(merged_tall[-1]["content"]), str(rb["content"]))
                        pb = merged_tall[-1]["bbox"]
                        merged_tall[-1]["bbox"] = [min(pb[0], rx0), min(pb[1], gy0), max(pb[2], rx1), max(pb[3], gy1)]
                        continue
                    merged_tall.append({"bbox": [rx0, gy0, rx1, gy1], "category": rb["category"], "content": rb["content"]})
            if merged_tall:
                raw1, fin1, regions, used_split = "", "stop", merged_tall, True
            else:
                raw1, fin1 = self._chat_image(page_img, PROMPT_STRUCTURED_JSON, max_tokens=16384)
                regions = _parse_regions_json(raw1)
        else:
            raw1, fin1 = self._chat_image(page_img, PROMPT_STRUCTURED_JSON, max_tokens=16384)
            regions = _parse_regions_json(raw1)

        need_eos_rescue = False
        if regions and fin1 != "length":
            vlm_ch = sum(len(str(x.get("content") or "")) for x in regions)
            if (
                page_ir is not None
                and page_ir.is_digital_pdf
                and not page_ir.is_garbled_text
                and not any(x.get("category") in ("chart", "image") for x in regions)
            ):
                pdf_ch = sum(len(w.text) for w in page_ir.words)
                if pdf_ch >= 500 and vlm_ch < int(pdf_ch * 0.28):
                    need_eos_rescue = True
            elif page_ir is None and vlm_ch < 160 and _page_has_dense_ink(page_img):
                # 100% pure-vision premature EOS guard (zero PDF inspection)
                need_eos_rescue = True

        # Only trigger 2-band rescue on genuine parse failure, length truncation, non-table runaway loop, or digital EOS drop
        has_valid_html_table = bool(
            regions
            and any(
                r.get("category") == "table" and "</table>" in str(r.get("content") or "").lower()
                for r in regions
            )
        )
        severe_loop = _has_repetition_loop(raw1) and (
            fin1 == "length" or regions is None or (not has_valid_html_table and len(raw1) >= 6500)
        )
        if regions is None or fin1 == "length" or severe_loop or need_eos_rescue:
            rot_rescued = False
            if (page_ir is None or not page_ir.is_digital_pdf) and derot_cw == 0 and _detect_sideways_orientation_score(page_img) >= 1.32:
                best_rot_regs: list[dict[str, Any]] | None = None
                best_rot_len = 0
                for deg in (90, 270):
                    r_img = page_img.rotate(deg, expand=True)
                    raw_r, fin_r = self._chat_image(r_img, PROMPT_STRUCTURED_JSON, max_tokens=14336)
                    r_img.close()
                    regs_r = _parse_regions_json(raw_r)
                    if regs_r and fin_r != "length" and not _has_repetition_loop(raw_r):
                        rlen = sum(len(str(x.get("content") or "")) for x in regs_r)
                        if rlen > best_rot_len:
                            best_rot_len = rlen
                            best_rot_regs = regs_r
                if best_rot_regs and best_rot_len >= 60:
                    regions = best_rot_regs
                    rot_rescued = True
            if not rot_rescued:
                raw1_tr_cnt = raw1.lower().count("<tr") if "<table" in raw1.lower() else 0
                split_regs: list[dict[str, Any]] | None = None
                # V8.2: When Pass-1 ran at >215 DPI (e.g. 260 DPI) and hit length/loop truncation on a dense page,
                # attempt ONE clean 200-DPI single-pass render BEFORE fragmenting the page via 2-band/multi-band split!
                lo_dpi_rescued = False
                if (
                    pdf_path.suffix.lower() == ".pdf"
                    and eff_dpi > 215.0
                    and (fin1 == "length" or severe_loop or regions is None)
                ):
                    lo_img: Image.Image | None = None
                    try:
                        lo_img = render_pdf_page_rgb(pdf_path, page_index=page_index, dpi=200.0, max_side=2600)
                        if derot_cw:
                            lo_rot = _rotate_pil_cw(lo_img, derot_cw)
                            lo_img.close()
                            lo_img = lo_rot
                        raw_lo, fin_lo = self._chat_image(lo_img, PROMPT_STRUCTURED_JSON, max_tokens=16384)
                        regs_lo = _parse_regions_json(raw_lo)
                        if regs_lo and fin_lo != "length" and not _has_repetition_loop(raw_lo):
                            regions = regs_lo
                            fin1 = fin_lo
                            lo_dpi_rescued = True
                    except Exception:
                        pass
                    finally:
                        if lo_img is not None:
                            lo_img.close()
                if not lo_dpi_rescued:
                    # Huge full-page dense table (>=25 rows truncated at 16k tokens): go straight to 3-4 band
                    # header-preserving rescue so each band stays cleanly below 8192 tokens without double truncation.
                    if fin1 == "length" and raw1_tr_cnt >= 25:
                        split_regs = self._dense_table_multiband_page_rescue(page_img)
                    if not split_regs:
                        split_regs = self._two_band_split_rescue(page_img)
                        split_tr_cnt = (
                            sum(str(x.get("content") or "").lower().count("<tr") for x in split_regs) if split_regs else 0
                        )
                        if fin1 == "length" and raw1_tr_cnt >= 12 and split_tr_cnt < max(6, raw1_tr_cnt // 2):
                            tbl_band_regs = self._dense_table_multiband_page_rescue(page_img)
                            if tbl_band_regs and (
                                sum(str(x.get("content") or "").lower().count("<tr") for x in tbl_band_regs) > split_tr_cnt
                            ):
                                split_regs = tbl_band_regs
                    if split_regs:
                        if need_eos_rescue and regions:
                            old_c = sum(len(str(x.get("content") or "")) for x in regions)
                            new_c = sum(len(str(x.get("content") or "")) for x in split_regs)
                            if new_c >= max(int(old_c * 1.4), old_c + 150):
                                regions = split_regs
                                used_split = True
                        else:
                            regions = split_regs
                            used_split = True
                    elif not (need_eos_rescue and regions):
                        raw_md, _ = self._chat_image(page_img, PROMPT_MARKDOWN, max_tokens=16384)
                        raw_md_c = close_truncated_html_table(raw_md.strip())
                        if raw_md_c and not _has_repetition_loop(raw_md_c):
                            cat_fb = "table" if "<table" in raw_md_c.lower() else "text"
                            regions = [{"bbox": [0.0, 0.0, 1000.0, 1000.0], "category": cat_fb, "content": raw_md_c}]
                            used_md_fb = True
                        elif regions is None:
                            regions = [{"bbox": [0.0, 0.0, 1000.0, 1000.0], "category": "text", "content": raw_md_c}]
                            used_md_fb = True

        # Optional content-adaptive 320 DPI 2-band zoom (default OFF for 200-DPI layout/form parity)
        if (
            self.enable_dense_form_zoom
            and pdf_path.suffix.lower() == ".pdf"
            and not used_split
            and not used_md_fb
            and fin1 != "length"
            and regions
        ):
            all_txt = "\n".join(str(x.get("content") or "") for x in regions)
            n_chk = len(_CHK_GLYPH_RE.findall(all_txt))
            n_charts = sum(1 for x in regions if x.get("category") == "chart")
            text_heights = [
                float(x["bbox"][3]) - float(x["bbox"][1])
                for x in regions
                if isinstance(x.get("bbox"), list) and len(x["bbox"]) == 4
            ]
            med_h = sorted(text_heights)[len(text_heights) // 2] if text_heights else 999.0
            is_dense_form = (n_charts == 0) and (
                n_chk >= 3 or (len(regions) >= 16 and med_h <= 22.0 and len(all_txt) >= 1800)
            )
            if is_dense_form:
                try:
                    hi_page = render_pdf_page_rgb(pdf_path, page_index=page_index, dpi=320.0, max_side=3200)
                    if derot_cw:
                        hi_rot = _rotate_pil_cw(hi_page, derot_cw)
                        hi_page.close()
                        hi_page = hi_rot
                    try:
                        z_regs = self._two_band_split_rescue(hi_page)
                    finally:
                        hi_page.close()
                    if z_regs:
                        z_txt = "\n".join(str(x.get("content") or "") for x in z_regs)
                        z_chk = len(_CHK_GLYPH_RE.findall(z_txt))
                        if (z_chk > n_chk and len(z_txt) <= int(len(all_txt) * 1.25)) or (
                            n_chk == 0
                            and len(z_txt) >= int(len(all_txt) * 1.03)
                            and len(z_txt) <= int(len(all_txt) * 1.18)
                        ):
                            regions = z_regs
                            used_split = True
                except Exception:
                    pass

        page_diag: dict[str, Any] = {"auto_derotate_cw": derot_cw} if derot_cw else {}
        refined_charts = (
            self._refine_charts(pdf_path, page_index, regions, page_ir=page_ir, derot_cw=derot_cw, diag=page_diag)
            if self.enable_chart_crop_refine
            else 0
        )
        if self.enable_dense_table_crop_refine:
            z_resc = self._rescue_zero_table_page(pdf_path, page_index, regions, page_ir, derot_cw=derot_cw)
            if z_resc:
                page_diag["s3_tables_zero_rescued"] = int(z_resc)

        refined_tables = 0
        if self.enable_dense_table_crop_refine:
            # Stage 1 + Stage 2: Phase A-2 450-DPI table refine + deterministic TTC Best-of-2 when a defect persists.
            # V8.2: Keep Stage 2 active even when Stage 3 cascades are enabled (prevents complex-header TTC loss).
            refined_tables += self._refine_dense_tables(
                pdf_path,
                page_index,
                regions,
                page_ir=page_ir,
                page_finish_reason=fin1,
                derot_cw=derot_cw,
                stage1_only=False,
            )
            # Stage 3: Zero-bleed sibling-clamped Conservation Laws 1-6 + Scanned 420-DPI Bo3 + R2-B/R2-C
            if self.enable_stage3_physics_cascades and self.enable_stage3_tables:
                from .stage3_physics_cascades import run_stage3_tables_cascade

                refined_tables += run_stage3_tables_cascade(
                    self,
                    pdf_path,
                    page_index,
                    regions,
                    page_ir if self.enable_pdf_ir_inspection else None,
                    derot_cw=derot_cw,
                    allow_pdf_ir=self.enable_pdf_ir_inspection,
                    allow_dualmode=bool(self.enable_dualmode_pdf_grounding and self.enable_pdf_ir_inspection),
                    diag=page_diag,
                )

        if self.enable_stage3_physics_cascades and self.enable_stage3_text_fmt:
            from .stage3_physics_cascades import run_stage3_text_fmt_cascade

            run_stage3_text_fmt_cascade(
                self,
                pdf_path,
                page_index,
                regions,
                page_ir if self.enable_pdf_ir_inspection else None,
                derot_cw=derot_cw,
                allow_pdf_ir=self.enable_pdf_ir_inspection,
                diag=page_diag,
            )
        if self.enable_pure_vision_deco_zoom and not used_md_fb and regions:
            self._refine_decorated_text_regions_pure_vision(
                pdf_path, page_index, page_img, regions, derot_cw=derot_cw
            )

        if regions and not used_md_fb:
            try:
                tighten_bboxes_raster_ink(regions, np.asarray(page_img))
            except Exception:
                pass

        if derot_cw:
            for r in regions:
                if isinstance(r.get("bbox"), list) and len(r["bbox"]) == 4:
                    r["bbox"] = _inv_bbox_derot_cw(r["bbox"], derot_cw)

        for r in regions:
            c_r = str(r.get("content") or "")
            if "<table" in c_r.lower():
                r["content"] = close_truncated_html_table(c_r)

        md = regions_to_markdown(regions)
        if not md:
            raw_md, _ = self._chat_image(page_img, PROMPT_MARKDOWN, max_tokens=14336)
            md = raw_md.strip()
            used_md_fb = True

        page_img.close()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return CleanPageParseResult(
            regions=regions,
            markdown=md,
            page_width_px=orig_pw,
            page_height_px=orig_ph,
            latency_ms=dt_ms,
            used_split_rescue=used_split,
            used_markdown_fallback=used_md_fb,
            refined_charts=refined_charts,
            refined_tables=refined_tables,
            auto_derotate_cw=derot_cw,
            diagnostics=page_diag,
        )
