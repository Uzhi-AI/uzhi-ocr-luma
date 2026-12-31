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
from PIL import Image, ImageFilter, ImageOps

from .apache2_visual_ruler import detect_chart_linear_axes_ir, overlay_calibrated_ruler_on_crop
from .dualmode_prompts import build_pdf_grounded_chart_prompt, extract_pdf_chart_grounding_ir
from .pdf_page_ir import PdfPageIR, extract_pdf_page_ir, render_pdf_crop_rgb, render_pdf_page_rgb
from .vision_refiners import (
    TABLE_CROP_PROMPT,
    detect_chart_subpanels,
    merge_subpanel_chart_objs,
    needs_table_refinement,
    sanitize_table_html_no_th,
    select_better_table_html,
    split_tall_table_bands,
    stitch_banded_table_htmls,
)
from .visual_ruler_a2 import needs_legend_expanded_crop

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
    return round(score, 5), {
        "closed": has_close,
        "n_rows": len(rows),
        "modal_w": modal_w,
        "header_ok": header_ok,
        "grid_parity": round(grid_parity, 3),
        "pdf_recall": round(pdf_recall, 3),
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
    return False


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

    return json.loads(s, object_pairs_hook=_hook)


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
        for pname, panel in panels.items():
            if not isinstance(panel, dict):
                continue
            vals = panel.get("values") or panel.get("series")
            if isinstance(vals, dict):
                t = _c2h_panel_to_table([*fig_ctx, _c2h_title(pname)], vals)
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



def regions_to_markdown(regions: list[dict[str, Any]]) -> str:
    """Assemble clean reading-order Markdown from structured regions."""
    blocks: list[str] = []
    for reg in regions:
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
        v
        for v in views
        if isinstance(v, dict)
        and ((isinstance(v.get("values"), dict) and v["values"]) or (isinstance(v.get("panels"), dict) and v["panels"]))
        and "<table" in chart_json_to_html_markdown(v).lower()
    ]
    if not valid_all:
        return None
    if len(valid_all) == 1:
        return valid_all[0]

    # Deduplicate exact identical JSON views (keeps idx 0 = base, prevents identical views from double-voting in MBR)
    valid: list[dict[str, Any]] = []
    seen_js: set[str] = set()
    for v in valid_all:
        sig = json.dumps(v, sort_keys=True, ensure_ascii=False)
        if sig not in seen_js:
            seen_js.add(sig)
            valid.append(v)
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
    if _is_synthetic_split_panel(valid[0]):
        clean_nonpanel = [
            v for v in valid[1:] if isinstance(v.get("values"), dict) and bool(v["values"]) and "panels" not in v
        ]
        if clean_nonpanel:
            valid = clean_nonpanel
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
                "raw": v,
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

    b = scored[0]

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

    def _is_degen_vs_base(s: dict[str, Any]) -> bool:
        if s["idx"] == 0:
            return False
        if (s["rep"] and not b["rep"]) or (s["const"] and not b["const"]) or (s["empty_none"] and not b["empty_none"]) or (s["ident_clone"] and not b["ident_clone"]):
            return True
        if _has_scale_currency_conflict(s):
            return True
        if s["nc"] >= 6 and s["zero_frac"] >= 0.60 and b["zero_frac"] <= 0.40:
            return True
        return False

    # Rule 1: Born-Digital Vector-Lock Winner
    def _passes_rule1_upgrade(s: dict[str, Any]) -> bool:
        if s["idx"] == 0:
            return True
        if s["mpts"] < 4:
            return False
        if (s["ph"] and not b["ph"]) or (s["compound"] and not b["compound"]) or _is_degen_vs_base(s):
            return False
        if _is_inflated_hallucination(s) or _is_dual_y_collapse(s):
            return False
        if s["n_schema"] < b["n_schema"] and not (b["mpts"] == 0 and s["mpts"] >= 10 and s["m_ratio"] >= 0.50):
            return False
        if b["ph"] and not s["ph"] and s["mpts"] >= b["mpts"] and s["tf1"] >= b["tf1"]:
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
        key=lambda s: (s["daxes"], s["mpts"], not s["const"], s["mser"], round(s["tf1"], 3), -int(s["ph"]), s["nc"]),
    )
    chosen: dict[str, Any] | None = None
    if best_v["idx"] != 0:
        chosen = best_v
    elif b["mpts"] >= 4:
        chosen = b

    # Rule 2: Data-Labeled Digital PDF Dual-Signal Upgrade
    if chosen is None and has_p_nums:
        elig_d = [
            s
            for s in scored
            if not (s["ph"] and not b["ph"])
            and not (s["compound"] and not b["compound"])
            and not _is_degen_vs_base(s)
            and not _is_dual_y_collapse(s)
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
                    and not s["compound"]
                    and not _is_dual_y_collapse(s)
                    and s["n_schema"] >= b["n_schema"]
                    and s["dl"] >= b["dl"] - 0.01
                    and s["nc"] >= 0.80 * b["nc"]
                ):
                    chosen = s
                    break

    # Rule 3a: Pure-Math Grounded Minimum Bayes Risk (MBR) Consensus
    # Never let ungrounded MBR override a greedy base view that already matches >=70% of exact printed PDF numbers!
    if chosen is None and n >= 3 and not (has_p_nums and b["nf1"] >= 0.70):
        elig_m = [
            s
            for s in scored
            if not (s["ph"] and not b["ph"])
            and not (s["compound"] and not b["compound"])
            and not _is_degen_vs_base(s)
            and not _is_dual_y_collapse(s)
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
        if (not s["rep"]) and (not s["const"]) and (not s["empty_none"]) and (not s["ident_clone"]) and s["nc"] >= 2
    ]
    # Tier 3c-2: Cloned-curve autoregressive loop (`ident_clone`, >=4 sibling dicts with >=4 distinct values identical)
    if chosen["ident_clone"] and len(healthy_sc) >= 2:
        elig_cl = [s for s in healthy_sc if not _is_dual_y_collapse(s)]
        if len(elig_cl) >= 2:
            chosen = max(
                elig_cl,
                key=lambda s: (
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
    # Tier 3c-3: Single-series constant/stuck-value collapse (strictly point-count conserving >=2 healthy peers!)
    elif len(healthy_sc) >= 2 and chosen["const"]:
        conserved = [
            s
            for s in healthy_sc
            if int(0.90 * chosen["nc"]) <= s["nc"] <= max(30, int(3.0 * max(1, chosen["nc"])))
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
    elif len(healthy_sc) >= 3 and chosen["mpts"] < 4:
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

    out_obj = _finalize(chosen["raw"], b["raw"])
    if meta_fallback_raw is not b["raw"]:
        out_obj = _finalize(out_obj, meta_fallback_raw)

    # Rule 3b: Low-Spread Peer-Consensus Pointwise Median Fusion on non-printed-label charts
    if chosen["nf1"] < 0.35:
        w_keys = set(chosen["fmap"].keys())
        if len(w_keys) >= 3:
            peer_fmaps: list[dict[tuple[str, ...], str]] = []
            for s in scored:
                if s["idx"] == chosen["idx"] or _is_dual_y_collapse(s):
                    continue
                ov = len(w_keys & set(s["fmap"].keys())) / float(len(w_keys))
                if ov >= 0.80 and _pair_chart_value_sim(chosen["fmap"], s["fmap"]) >= 0.40:
                    peer_fmaps.append(s["fmap"])
            if len(peer_fmaps) >= 2:
                out_obj = _finalize(
                    _median_blend_fixed_anchor(out_obj, peer_fmaps, rel_tol=0.22, max_peer_spread=0.12),
                    b["raw"],
                )

    return out_obj


DEFAULT_FULL_PAGE_DPI: float = 260.0
DEFAULT_FULL_PAGE_MAX_SIDE: int = 2600
DEFAULT_CROP_DPI: float = 350.0
DEFAULT_CHART_CROP_DPI: float = 450.0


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
        enable_pdf_ir_inspection: bool = True,
    ) -> None:
        self.endpoint_url = endpoint_url.rstrip("/")
        self.model_name = model_name
        self.full_page_dpi = full_page_dpi
        self.full_page_max_side = full_page_max_side
        self.crop_dpi = crop_dpi
        self.chart_crop_dpi = chart_crop_dpi
        self.timeout_sec = timeout_sec
        self.enable_chart_crop_refine = enable_chart_crop_refine
        self.enable_dense_table_crop_refine = enable_dense_table_crop_refine
        self.enable_dualmode_pdf_grounding = enable_dualmode_pdf_grounding
        self.multiview_raster_charts = multiview_raster_charts
        self.enable_selective_vecview_charts = enable_selective_vecview_charts
        self.enable_pdf_ir_inspection = enable_pdf_ir_inspection

    def _chat_image(self, img: Image.Image, prompt: str, max_tokens: int = 16384, temperature: float = 0.0, repetition_penalty: float | None = None) -> tuple[str, str]:
        safe_prompt = prompt.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore").replace("\x00", "")
        cur_img = img
        cur_max_toks = max_tokens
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
            if repetition_penalty is not None:
                payload["repetition_penalty"] = float(repetition_penalty)
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{self.endpoint_url}/chat/completions",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as r:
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
            raw, fin = self._chat_image(band_img, PROMPT_STRUCTURED_JSON, max_tokens=8192)
            regs = _parse_regions_json(raw)
            if not regs or fin == "length" or _has_repetition_loop(raw):
                raw2, fin2 = self._chat_image(band_img, PROMPT_STRUCTURED_JSON, max_tokens=8192, repetition_penalty=1.08)
                regs2 = _parse_regions_json(raw2)
                if regs2 and fin2 != "length" and not _has_repetition_loop(raw2):
                    raw, fin, regs = raw2, fin2, regs2
            span = y_end - y_start
            if not regs:
                # Only fall back to Markdown when JSON parse completely failed (avoid 3rd 8192-tok stall on dense bands)
                raw_md, fin_md = self._chat_image(band_img, PROMPT_MARKDOWN, max_tokens=8192, repetition_penalty=1.08)
                if raw_md.strip() and not _has_repetition_loop(raw_md):
                    gy0 = round((0.0 if y_start == 0.0 else 0.50) * 1000.0, 2)
                    gy1 = round((0.50 if y_start == 0.0 else 1.0) * 1000.0, 2)
                    cat = "table" if "<table" in raw_md.lower() else "text"
                    merged.append({"bbox": [0.0, gy0, 1000.0, gy1], "category": cat, "content": raw_md.strip()})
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
                pad_frac=0.05,
                max_side=2400,
                derot_cw=derot_cw,
            )
            try:
                raw_base, _ = self._chat_image(crop_img, PROMPT_CHART_JSON, max_tokens=8192)
                p0 = _parse_chart_json(raw_base)
                if is_explicit and p0 is not None:
                    b_p0 = p0.get("values") if isinstance(p0.get("values"), dict) else p0.get("panels")
                    tot_p0, num_p0 = _count_chart_scalars(b_p0)
                    # Only attempt pure-vision whitespace-gutter sub-panel split when full-crop `p0` is sparse/collapsed;
                    # NEVER overwrite a healthy full-crop single chart with synthetic `Panel 1 / Panel 2` half-crops!
                    if tot_p0 < 6 or num_p0 < 4:
                        sub_boxes = detect_chart_subpanels(crop_img)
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
                if is_explicit and self.multiview_raster_charts and p0 is not None:
                    crop_wide = self._render_crop_oriented(
                        pdf_path,
                        (x0, y0, x1, y1),
                        page_index,
                        dpi=max(300.0, self.chart_crop_dpi - 100.0),
                        pad_frac=0.06,
                        max_side=2200,
                        derot_cw=derot_cw,
                    )
                    crop_crisp = ImageOps.autocontrast(crop_img.filter(ImageFilter.SHARPEN), cutoff=1)
                    try:
                        r1, _ = self._chat_image(crop_wide, PROMPT_CHART_JSON, max_tokens=8192)
                        r2, _ = self._chat_image(crop_crisp, PROMPT_CHART_JSON, max_tokens=8192)
                    finally:
                        crop_wide.close()
                        crop_crisp.close()
                    views = [v for v in (p0, _parse_chart_json(r1), _parse_chart_json(r2)) if v is not None]
                    parsed = _fuse_multiview_charts(views) or p0
                else:
                    parsed = p0

                # Determine whether an `image` candidate actually parsed as a data chart before spending multi-view calls
                is_confirmed_chart = is_explicit
                if not is_confirmed_chart and parsed is not None:
                    b_chk = parsed.get("values") if isinstance(parsed.get("values"), dict) else parsed.get("panels")
                    tv_chk, nv_chk = _count_chart_scalars(b_chk)
                    if tv_chk >= 3 and nv_chk >= 2:
                        is_confirmed_chart = True

                # Tier 2: Clean Apache-2.0 Multi-Lens Suite (5 core lenses + optional 2 ISO-32000 vecprompt lenses)
                # Keeps `parsed` 100% pure-vision (for strict `pure_vision` track honesty!) and stores
                # `extra_views` so `document_parser_full` applies ISO-32000 Vector-Lock / Data-Label / MBR / Median!
                if is_confirmed_chart and self.enable_selective_vecview_charts and pdf_path.suffix.lower() == ".pdf":
                    nonlocal path_ir_loaded, path_ir
                    if not path_ir_loaded and page_ir is not None and page_ir.is_digital_pdf:
                        path_ir_loaded = True
                        try:
                            path_ir = extract_pdf_page_ir(
                                pdf_path, page_index=page_index, extract_paths=True, extract_widgets=False
                            )
                        except Exception:
                            path_ir = page_ir
                    chk_ir = path_ir if path_ir is not None else page_ir

                    rescue_views: list[dict[str, Any]] = []
                    rescue_tags: list[str] = []
                    if parsed is not None:
                        rescue_views.append(parsed)
                        rescue_tags.append("base450")

                    # Lens 1: Calibrated Visual Ruler 350 DPI (100% Apache-2.0 pypdfium2; skips dual-Y charts!)
                    if derot_cw == 0 and chk_ir is not None and chk_ir.is_digital_pdf:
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
                                        rescue_views.append(r_p)
                                        rescue_tags.append("ruler350")
                        except Exception:
                            pass

                    # Lens 2: Region-Aware Expanded 400 DPI (captures clipped legends & directly-above `figure_title`)
                    exp_bb = _compute_region_aware_expanded_bbox((x0, y0, x1, y1), regions)
                    exp_v_img = self._render_crop_oriented(
                        pdf_path, exp_bb, page_index, dpi=400.0, pad_frac=0.02, max_side=2400, derot_cw=derot_cw
                    )
                    try:
                        e_raw, _ = self._chat_image(exp_v_img, PROMPT_CHART_JSON, max_tokens=4096, temperature=0.0)
                        e_p = _parse_chart_json(e_raw)
                        if e_p is not None:
                            rescue_views.append(e_p)
                            rescue_tags.append("expanded400")
                    finally:
                        exp_v_img.close()

                    # Lens 3 & Lens 4: Independent diverse-temperature crops for 3-agree median denoising
                    # (No repetition_penalty: avoids corrupting repeated JSON punctuation tokens!)
                    for tag_v, dpi_v, pad_f, temp_v in (
                        ("div350_t030", 350.0, 0.04, 0.30),
                        ("retry450_t045", self.chart_crop_dpi, 0.05, 0.45),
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
                                rescue_views.append(rv_p)
                                rescue_tags.append(tag_v)
                        finally:
                            rv_img.close()

                    # Optional Lenses 5 & 6: 100% Apache-2.0 ISO-32000 PDF-grounded chart prompt views
                    if (
                        self.enable_dualmode_pdf_grounding
                        and derot_cw == 0
                        and chk_ir is not None
                        and chk_ir.is_digital_pdf
                    ):
                        try:
                            ginfo = extract_pdf_chart_grounding_ir(chk_ir, bbox_norm=(x0, y0, x1, y1))
                            if ginfo.get("has_pdf_signal"):
                                vp_prompt = build_pdf_grounded_chart_prompt(PROMPT_CHART_JSON, str(ginfo["context"]))
                                vp_raw, _ = self._chat_image(crop_img, vp_prompt, max_tokens=4096, temperature=0.0)
                                vp_p = _parse_chart_json(vp_raw)
                                if vp_p is not None:
                                    rescue_views.append(vp_p)
                                    rescue_tags.append("vecprompt450")
                                if ruler_img is not None:
                                    vpr_raw, _ = self._chat_image(
                                        ruler_img, vp_prompt, max_tokens=4096, temperature=0.0
                                    )
                                    vpr_p = _parse_chart_json(vpr_raw)
                                    if vpr_p is not None:
                                        rescue_views.append(vpr_p)
                                        rescue_tags.append("vecprompt_ruler350")
                        except Exception:
                            pass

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

            # Tier 3: Legend-expansion retry if series names are generic color/placeholder labels (pure vision!)
            if is_explicit and parsed is not None and needs_legend_expanded_crop(parsed):
                exp_box = (max(0.0, x0 - 35.0), max(0.0, y0 - 95.0), min(1000.0, x1 + 35.0), min(1000.0, y1 + 85.0))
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
                            parsed = p_exp
                            if extra_views:
                                extra_views[0] = p_exp
                finally:
                    exp_img.close()

            return parsed, extra_views, extra_tags

        for reg in regions:
            cat = reg["category"]
            x0, y0, x1, y1 = reg["bbox"]
            bw, bh = (x1 - x0), (y1 - y0)
            area_frac = (bw * bh) / 1_000_000.0
            is_explicit_chart = cat == "chart"
            is_figure_cand = (cat == "image" and area_frac >= 0.035 and bw >= 110.0 and bh >= 75.0)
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
    ) -> int:
        """Strictly monotonic Phase A-2 high-DPI table crop + tall-table band stitching + deterministic TTC."""
        refined = 0
        budget = 0
        for reg in regions:
            if reg["category"] != "table" or budget >= 4:
                continue
            x0, y0, x1, y1 = [float(v) for v in reg["bbox"]]
            orig_content = str(reg.get("content") or "")

            # Extract digital PDF words inside this table bbox ONCE for both Stage 1 & Stage 2 guards
            tbl_words: list[str] | None = None
            if page_ir is not None and page_ir.is_digital_pdf and page_ir.words and derot_cw == 0:
                tbl_words = [
                    w.text
                    for w in page_ir.words
                    if (x0 - 15.0) <= 0.5 * (w.bbox[0] + w.bbox[2]) <= (x1 + 15.0)
                    and (y0 - 10.0) <= 0.5 * (w.bbox[1] + w.bbox[3]) <= (y1 + 10.0)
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
                    cand_raw, fin_c = self._chat_image(crop_img, TABLE_CROP_PROMPT, max_tokens=8192, temperature=0.0)
                    stage1_hit_length = fin_c == "length"
                    cand_html = cand_raw
                    if (stage1_hit_length or not sanitize_table_html_no_th(cand_html)) and crop_img.height > 1700:
                        bands = split_tall_table_bands(crop_img)[:3]
                        if len(bands) >= 2:
                            band_htmls: list[str] = []
                            for bd in bands:
                                try:
                                    braw, _ = self._chat_image(
                                        bd, TABLE_CROP_PROMPT, max_tokens=6144, temperature=0.0, repetition_penalty=1.08
                                    )
                                    band_htmls.append(braw)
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
                    if accepted:
                        reg["content"] = chosen_html
                        refined += 1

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
                    for temp in (0.25, 0.45):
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
                        # Guard against column clipping or PDF lexical drop on already-closed tables
                        if diag.get("closed") and cur_modal_w >= 3 and cand_modal_w < cur_modal_w and not low_rec_defect:
                            continue
                        if tbl_words and len(tbl_words) >= 12 and cand_pdf_rec < cur_pdf_rec - 0.03:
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

    def parse_pdf_page(self, pdf_path: Path, page_index: int = 0) -> CleanPageParseResult:
        """Parse one PDF page end-to-end with zero subset or filename awareness (100% Apache-2.0)."""
        t0 = time.perf_counter()
        page_img = render_pdf_page_rgb(
            pdf_path,
            page_index=page_index,
            dpi=self.full_page_dpi,
            max_side=self.full_page_max_side,
        )
        orig_pw, orig_ph = page_img.size

        # Fast lightweight pypdfium2 text-layer IR (paths=False, ~5ms) for auto-derotate & Table TTC
        # Strictly disabled when `enable_pdf_ir_inspection=False` (pure-vision mode: zero PDF inspection beyond raster render).
        page_ir: PdfPageIR | None = None
        if self.enable_pdf_ir_inspection and pdf_path.suffix.lower() == ".pdf":
            try:
                page_ir = extract_pdf_page_ir(pdf_path, page_index=page_index, extract_paths=False, extract_widgets=False)
            except Exception:
                page_ir = None

        derot_cw = int(getattr(page_ir, "auto_derotate_cw", 0) or 0) if page_ir is not None else 0
        if derot_cw:
            rot_img = _rotate_pil_cw(page_img, derot_cw)
            page_img.close()
            page_img = rot_img

        raw1, fin1 = self._chat_image(page_img, PROMPT_STRUCTURED_JSON, max_tokens=16384)
        regions = _parse_regions_json(raw1)
        used_split = False
        used_md_fb = False

        need_eos_rescue = False
        if regions and fin1 != "length" and page_ir is not None and page_ir.is_digital_pdf and not page_ir.is_garbled_text:
            pdf_ch = sum(len(w.text) for w in page_ir.words)
            vlm_ch = sum(len(str(x.get("content") or "")) for x in regions)
            if pdf_ch >= 400 and vlm_ch < int(pdf_ch * 0.35):
                need_eos_rescue = True

        # Only trigger 2-band rescue on genuine parse failure, length truncation, severe loop, or born-digital EOS drop
        severe_loop = _has_repetition_loop(raw1) and (fin1 == "length" or regions is None or len(raw1) >= 6500)
        if regions is None or fin1 == "length" or severe_loop or need_eos_rescue:
            rot_rescued = False
            if (page_ir is None or not page_ir.is_digital_pdf) and derot_cw == 0 and _detect_sideways_orientation_score(page_img) >= 1.32:
                best_rot_regs: list[dict[str, Any]] | None = None
                best_rot_len = 0
                for deg in (90, 270):
                    r_img = page_img.rotate(deg, expand=True)
                    raw_r, fin_r = self._chat_image(r_img, PROMPT_STRUCTURED_JSON, max_tokens=10240)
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
                split_regs = self._two_band_split_rescue(page_img)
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
                    if raw_md.strip() and not _has_repetition_loop(raw_md):
                        cat_fb = "table" if "<table" in raw_md.lower() else "text"
                        regions = [{"bbox": [0.0, 0.0, 1000.0, 1000.0], "category": cat_fb, "content": raw_md.strip()}]
                        used_md_fb = True
                    elif regions is None:
                        regions = [{"bbox": [0.0, 0.0, 1000.0, 1000.0], "category": "text", "content": raw_md.strip()}]
                        used_md_fb = True

        # Content-adaptive 320 DPI 2-band zoom for high-checkbox / dense small-text pages (purely visual!)
        if pdf_path.suffix.lower() == ".pdf" and not used_split and not used_md_fb and fin1 != "length" and regions:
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

        refined_charts = (
            self._refine_charts(pdf_path, page_index, regions, page_ir=page_ir, derot_cw=derot_cw)
            if self.enable_chart_crop_refine
            else 0
        )
        refined_tables = (
            self._refine_dense_tables(
                pdf_path,
                page_index,
                regions,
                page_ir=page_ir,
                page_finish_reason=fin1,
                derot_cw=derot_cw,
            )
            if self.enable_dense_table_crop_refine
            else 0
        )

        if derot_cw:
            for r in regions:
                if isinstance(r.get("bbox"), list) and len(r["bbox"]) == 4:
                    r["bbox"] = _inv_bbox_derot_cw(r["bbox"], derot_cw)

        md = regions_to_markdown(regions)
        if not md:
            raw_md, _ = self._chat_image(page_img, PROMPT_MARKDOWN, max_tokens=10240)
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
            diagnostics={"auto_derotate_cw": derot_cw} if derot_cw else {},
        )
