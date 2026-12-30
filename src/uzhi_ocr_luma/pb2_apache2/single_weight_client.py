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
import html
import io
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter, ImageOps

from .dualmode_prompts import (
    audit_table_html,
    build_pdf_grounded_chart_prompt,
    build_pdf_grounded_table_prompt,
    extract_pdf_chart_grounding_ir,
    extract_pdf_table_grounding_ir,
    strip_spurious_chart_pct_ir,
    table_pdf_num_recall_ir,
)
from .pdf_page_ir import PdfPageIR, extract_pdf_page_ir, render_pdf_crop_rgb, render_pdf_page_rgb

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
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _encode_pil_jpeg_b64(img: Image.Image, quality: int = 92) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


_SHORT_LOOP_RE = re.compile(r"(.{4,23}?)\1{11,}", re.DOTALL)
_LONG_LOOP_RE = re.compile(r"(.{24,120}?)\1{4,}", re.DOTALL)


def _has_repetition_loop(text: str) -> bool:
    """Detect consecutive degenerate autoregressive token repetition loops without false positives on HTML tables."""
    if len(text) < 400:
        return False
    tail = text[-1200:]
    if _LONG_LOOP_RE.search(tail):
        return True
    m = _SHORT_LOOP_RE.search(tail)
    if m and m.group(1).strip():
        return True
    return False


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
            obj = json.loads(cand)
            break
        except Exception:
            repaired = _repair_truncated_json_object(cand)
            if repaired:
                try:
                    obj = json.loads(repaired)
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


def chart_json_to_html_markdown(chart_obj: dict[str, Any]) -> str:
    """Render structured chart JSON into HTML table (prefers official Apache-2.0 `chart_description_to_html`)."""
    try:
        from parse_bench.evaluation.metrics.parse.chart_json_to_html import (  # type: ignore[import-not-found]
            chart_description_to_html,
        )

        rendered = chart_description_to_html(json.dumps(chart_obj, ensure_ascii=False))
        if isinstance(rendered, str) and rendered.strip():
            return rendered.strip()
    except Exception:
        pass

    parts: list[str] = []
    title = chart_obj.get("title")
    if isinstance(title, str) and title.strip() and title.strip().lower() != "none":
        parts.append(f"**{title.strip()}**")

    x_title = chart_obj.get("x_title")
    y_title = chart_obj.get("y_title")
    x_label = x_title.strip() if isinstance(x_title, str) and x_title.strip().lower() != "none" else ""
    if isinstance(y_title, list):
        y_parts = [str(y).strip() for y in y_title if str(y).strip() and str(y).strip().lower() != "none"]
        y_label = " / ".join(y_parts)
    elif isinstance(y_title, str) and y_title.strip().lower() != "none":
        y_label = y_title.strip()
    else:
        y_label = ""

    panels = chart_obj.get("panels")
    if isinstance(panels, dict) and panels and not isinstance(chart_obj.get("values"), dict):
        for pname, psub in panels.items():
            if isinstance(psub, dict):
                sub_obj = dict(psub)
                if not sub_obj.get("title") or str(sub_obj.get("title")).lower() == "none":
                    sub_obj["title"] = str(pname)
                sub_md = chart_json_to_html_markdown(sub_obj)
                if sub_md.strip():
                    parts.append(sub_md.strip())
        source = chart_obj.get("source")
        if isinstance(source, str) and source.strip() and source.strip().lower() != "none":
            parts.append(f"Source: {source.strip()}")
        return "\n\n".join(parts)

    values = chart_obj.get("values")
    if isinstance(values, dict) and values:
        first_val = next(iter(values.values()))
        # Case A: nested {series: {category: val}}
        if isinstance(first_val, dict):
            series_names = list(values.keys())
            all_cats: list[str] = []
            seen_cats: set[str] = set()
            for ser in series_names:
                sub = values.get(ser)
                if isinstance(sub, dict):
                    for k in sub.keys():
                        ks = str(k)
                        if ks not in seen_cats:
                            seen_cats.add(ks)
                            all_cats.append(ks)
            # Check for 3-level hierarchy {group: {series: {cat: val}}}
            is_3level = any(
                isinstance(values[s], dict) and any(isinstance(v, dict) for v in values[s].values())
                for s in series_names
            )
            if is_3level:
                rows_html: list[str] = []
                header_x = html.escape(x_label or "Category")
                rows_html.append(f"<tr><th>Group</th><th>Series</th><th>{header_x}</th><th>{html.escape(y_label or 'Value')}</th></tr>")
                for grp, sub1 in values.items():
                    if not isinstance(sub1, dict):
                        continue
                    for ser, sub2 in sub1.items():
                        if isinstance(sub2, dict):
                            for cat, val in sub2.items():
                                rows_html.append(
                                    f"<tr><td>{html.escape(str(grp))}</td><td>{html.escape(str(ser))}</td>"
                                    f"<td>{html.escape(str(cat))}</td><td>{html.escape(str(val))}</td></tr>"
                                )
                        else:
                            rows_html.append(
                                f"<tr><td>{html.escape(str(grp))}</td><td></td>"
                                f"<td>{html.escape(str(ser))}</td><td>{html.escape(str(sub2))}</td></tr>"
                            )
                parts.append("<table>\n<thead>\n" + rows_html[0] + "\n</thead>\n<tbody>\n" + "\n".join(rows_html[1:]) + "\n</tbody>\n</table>")
            else:
                col0 = x_label or "Category"
                hdr_cells = [f"<th>{html.escape(col0)}</th>"]
                for ser in series_names:
                    s_disp = str(ser).strip() or (y_label or "Value")
                    hdr_cells.append(f"<th>{html.escape(s_disp)}</th>")
                body_rows: list[str] = []
                for cat in all_cats:
                    cells = [f"<td>{html.escape(cat)}</td>"]
                    for ser in series_names:
                        sub = values.get(ser)
                        val = sub.get(cat, "") if isinstance(sub, dict) else ""
                        cells.append(f"<td>{html.escape('' if val is None else str(val))}</td>")
                    body_rows.append("<tr>" + "".join(cells) + "</tr>")
                parts.append(
                    "<table>\n<thead>\n<tr>"
                    + "".join(hdr_cells)
                    + "</tr>\n</thead>\n<tbody>\n"
                    + "\n".join(body_rows)
                    + "\n</tbody>\n</table>"
                )
        else:
            # Case B: flat {category: val}
            col0 = x_label or "Category"
            col1 = y_label or "Value"
            body_rows = [
                f"<tr><td>{html.escape(str(k))}</td><td>{html.escape('' if v is None else str(v))}</td></tr>"
                for k, v in values.items()
            ]
            parts.append(
                f"<table>\n<thead>\n<tr><th>{html.escape(col0)}</th><th>{html.escape(col1)}</th></tr>\n</thead>\n"
                "<tbody>\n" + "\n".join(body_rows) + "\n</tbody>\n</table>"
            )

    if y_label and y_label not in "\n".join(parts):
        parts.append(f"Y-axis: {y_label}")
    if x_label and x_label not in "\n".join(parts):
        parts.append(f"X-axis: {x_label}")

    source = chart_obj.get("source")
    if isinstance(source, str) and source.strip() and source.strip().lower() != "none":
        parts.append(f"Source: {source.strip()}")
    return "\n\n".join(parts)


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


class SingleWeightVllmParser:
    """Strictly subset-agnostic single-weight VLM parser over OpenAI-compatible vLLM."""

    def __init__(
        self,
        endpoint_url: str,
        model_name: str,
        *,
        full_page_dpi: float = 200.0,
        full_page_max_side: int = 4096,
        crop_dpi: float = 350.0,
        timeout_sec: float = 360.0,
        enable_chart_crop_refine: bool = True,
        enable_dense_table_crop_refine: bool = True,
        enable_dualmode_pdf_grounding: bool = False,
        multiview_raster_charts: bool = False,
    ) -> None:
        self.endpoint_url = endpoint_url.rstrip("/")
        self.model_name = model_name
        self.full_page_dpi = full_page_dpi
        self.full_page_max_side = full_page_max_side
        self.crop_dpi = crop_dpi
        self.timeout_sec = timeout_sec
        self.enable_chart_crop_refine = enable_chart_crop_refine
        self.enable_dense_table_crop_refine = enable_dense_table_crop_refine
        self.enable_dualmode_pdf_grounding = enable_dualmode_pdf_grounding
        self.multiview_raster_charts = multiview_raster_charts

    def _chat_image(self, img: Image.Image, prompt: str, max_tokens: int = 8192) -> tuple[str, str]:
        safe_prompt = prompt.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore").replace("\x00", "")
        cur_img = img
        cur_max_toks = max_tokens
        last_err: Exception | None = None
        for attempt in range(3):
            b64 = _encode_pil_jpeg_b64(cur_img, quality=92)
            payload = {
                "model": self.model_name,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                            {"type": "text", "text": safe_prompt},
                        ],
                    }
                ],
                "max_tokens": cur_max_toks,
                "temperature": 0.0,
                "top_p": 1.0,
            }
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
            raw, fin = self._chat_image(band_img, PROMPT_STRUCTURED_JSON, max_tokens=10240)
            regs = _parse_regions_json(raw)
            span = y_end - y_start
            if not regs or fin == "length" or _has_repetition_loop(raw):
                # Band itself truncated/looped (e.g. ultra-dense half-page table) -> Markdown rescue for this band
                raw_md, fin_md = self._chat_image(band_img, PROMPT_MARKDOWN, max_tokens=10240)
                if raw_md.strip() and not _has_repetition_loop(raw_md):
                    gy0 = round((0.0 if y_start == 0.0 else 0.50) * 1000.0, 2)
                    gy1 = round((0.50 if y_start == 0.0 else 1.0) * 1000.0, 2)
                    cat = "table" if "<table" in raw_md.lower() else "text"
                    merged.append({"bbox": [0.0, gy0, 1000.0, gy1], "category": cat, "content": raw_md.strip()})
                    continue
                if not regs:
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
                merged.append({"bbox": [x0, gy0, x1, gy1], "category": r["category"], "content": r["content"]})
        return merged if merged else None

    def _refine_charts(
        self,
        pdf_path: Path,
        page_index: int,
        regions: list[dict[str, Any]],
        page_ir: PdfPageIR | None = None,
    ) -> int:
        """Refine model-detected chart regions at high DPI using the exact same single weight."""
        refined = 0
        # Identify candidates purely from Pass-1 model output (zero subset awareness!)
        for reg in regions:
            cat = reg["category"]
            x0, y0, x1, y1 = reg["bbox"]
            bw, bh = (x1 - x0), (y1 - y0)
            area_frac = (bw * bh) / 1_000_000.0
            is_explicit_chart = cat == "chart"
            # Universal visual check: any non-tiny figure/image may be a data chart (catches side-by-side panels)
            is_figure_cand = (cat == "image" and area_frac >= 0.035 and bw >= 110.0 and bh >= 75.0)
            if not (is_explicit_chart or is_figure_cand):
                continue
            crop_img = render_pdf_crop_rgb(
                pdf_path, (x0, y0, x1, y1), page_index=page_index, dpi=self.crop_dpi, pad_frac=0.05
            )

            parsed: dict[str, Any] | None = None
            used_pdfg = False
            if self.enable_dualmode_pdf_grounding and page_ir is not None and page_ir.is_digital_pdf:
                cinfo = extract_pdf_chart_grounding_ir(page_ir, bbox_norm=(x0, y0, x1, y1), pad_pt=36.0)
                if cinfo.get("has_vectors") and int(cinfo.get("n_vec_series") or 0) >= 1:
                    g_prompt = build_pdf_grounded_chart_prompt(PROMPT_CHART_JSON, cinfo["context"])
                    raw_g, fin_g = self._chat_image(crop_img, g_prompt, max_tokens=8192)
                    if not _has_repetition_loop(raw_g):
                        cand_g = _parse_chart_json(raw_g)
                        if cand_g is not None:
                            strip_spurious_chart_pct_ir(cand_g, page_ir, (x0, y0, x1, y1))
                            parsed = cand_g
                            used_pdfg = True

            if parsed is None:
                raw_chart, _ = self._chat_image(crop_img, PROMPT_CHART_JSON, max_tokens=8192)
                p0 = _parse_chart_json(raw_chart)
                if is_explicit_chart and self.multiview_raster_charts and p0 is not None:
                    crop_wide = render_pdf_crop_rgb(
                        pdf_path, (x0, y0, x1, y1), page_index=page_index, dpi=max(300.0, self.crop_dpi - 70.0), pad_frac=0.06
                    )
                    crop_crisp = ImageOps.autocontrast(crop_img.filter(ImageFilter.SHARPEN), cutoff=1)
                    r1, _ = self._chat_image(crop_wide, PROMPT_CHART_JSON, max_tokens=8192)
                    r2, _ = self._chat_image(crop_crisp, PROMPT_CHART_JSON, max_tokens=8192)
                    views = [v for v in (p0, _parse_chart_json(r1), _parse_chart_json(r2)) if v is not None]
                    parsed = _fuse_multiview_charts(views) or p0
                else:
                    parsed = p0
                if parsed is not None and self.enable_dualmode_pdf_grounding and page_ir is not None:
                    strip_spurious_chart_pct_ir(parsed, page_ir, (x0, y0, x1, y1))
            if parsed is None:
                continue
            body_node = parsed.get("values") if isinstance(parsed.get("values"), dict) else parsed.get("panels")
            total_v, num_v = _count_chart_scalars(body_node)
            # For unlabeled `image` candidates, require genuine numeric chart data (>= 3 numeric values)
            if not is_explicit_chart and (total_v < 3 or num_v < 2):
                continue
            if total_v >= 1:
                reg["category"] = "chart"
                reg["chart_json"] = parsed
                reg["chart_pdf_grounded"] = used_pdfg
                reg["chart_markdown"] = chart_json_to_html_markdown(parsed)
                refined += 1
        return refined

    def _refine_dense_tables(
        self,
        pdf_path: Path,
        page_index: int,
        regions: list[dict[str, Any]],
        page_ir: PdfPageIR | None = None,
    ) -> int:
        """Re-read truncated/ragged tables (or tables missing >=15% PDF numbers in dual-mode) at high DPI."""
        refined = 0
        pdfg_used = 0
        for reg in regions:
            if reg["category"] != "table":
                continue
            content = str(reg.get("content") or "")
            x0, y0, x1, y1 = reg["bbox"]
            base_aud = audit_table_html(content)
            unbalanced = not base_aud.get("valid")
            ragged = base_aud.get("col_mismatch_rows", 0) > 0

            # Dual-mode ISO-32000 PDF table grounding (strictly monotonic acceptance!)
            if self.enable_dualmode_pdf_grounding and page_ir is not None and page_ir.is_digital_pdf and pdfg_used < 4:
                base_rec, n_pdf_nums = table_pdf_num_recall_ir(page_ir, (x0, y0, x1, y1), content)
                num_missing = n_pdf_nums >= 8 and base_rec < 0.85
                if unbalanced or ragged or num_missing:
                    tinfo = extract_pdf_table_grounding_ir(page_ir, bbox_norm=(x0, y0, x1, y1), pad_pt=16.0)
                    if tinfo.get("has_pdf_signal") and int(tinfo.get("n_rows") or 0) >= 2:
                        crop_img = render_pdf_crop_rgb(
                            pdf_path, (x0, y0, x1, y1), page_index=page_index, dpi=self.crop_dpi, pad_frac=0.05
                        )
                        tp = build_pdf_grounded_table_prompt(tinfo["context"])
                        raw_t, fin_t = self._chat_image(crop_img, tp, max_tokens=8192)
                        if fin_t != "length" and not _has_repetition_loop(raw_t):
                            tables = _TABLE_BLOCK_RE.findall(raw_t)
                            if tables:
                                cand_html = "\n\n".join(tables)
                                c_aud = audit_table_html(cand_html)
                                cand_rec, _ = table_pdf_num_recall_ir(page_ir, (x0, y0, x1, y1), cand_html)
                                accept_struct = (unbalanced or ragged) and c_aud.get("valid") and (
                                    unbalanced
                                    or (
                                        c_aud["n_rows"] >= int(base_aud["n_rows"] * 0.85)
                                        and c_aud["col_consistency"] >= base_aud["col_consistency"] - 0.05
                                    )
                                )
                                accept_num = (
                                    num_missing
                                    and c_aud.get("valid")
                                    and (cand_rec > base_rec + 0.05)
                                    and (c_aud["col_consistency"] >= base_aud["col_consistency"] - 0.05)
                                )
                                if accept_struct or accept_num:
                                    reg["content"] = cand_html
                                    reg["table_pdf_grounded"] = True
                                    pdfg_used += 1
                                    refined += 1
                                    continue

            # Pure-vision fallback: never overwrite an already-valid Pass-1 table unless truncated/broken!
            if not unbalanced:
                continue
            n_rows = len(_TR_RE.findall(content))
            n_cells = len(_CELL_RE.findall(content))
            crop_img = render_pdf_crop_rgb(
                pdf_path, (x0, y0, x1, y1), page_index=page_index, dpi=self.crop_dpi, pad_frac=0.06
            )
            raw_md, fin = self._chat_image(crop_img, PROMPT_MARKDOWN, max_tokens=6144)
            if fin == "length" or _has_repetition_loop(raw_md):
                continue
            tables = _TABLE_BLOCK_RE.findall(raw_md)
            if not tables:
                continue
            cand_html = "\n\n".join(tables)
            cand_rows = len(_TR_RE.findall(cand_html))
            cand_cells = len(_CELL_RE.findall(cand_html))
            if cand_rows >= max(2, n_rows) and cand_cells >= max(4, n_cells):
                reg["content"] = cand_html
                refined += 1
        return refined

    def parse_pdf_page(self, pdf_path: Path, page_index: int = 0) -> CleanPageParseResult:
        """Parse one PDF page end-to-end with zero subset or filename awareness."""
        t0 = time.perf_counter()
        page_img = render_pdf_page_rgb(
            pdf_path,
            page_index=page_index,
            dpi=self.full_page_dpi,
            max_side=self.full_page_max_side,
        )
        pw, ph = page_img.size

        page_ir: PdfPageIR | None = None
        if self.enable_dualmode_pdf_grounding and pdf_path.suffix.lower() == ".pdf":
            try:
                page_ir = extract_pdf_page_ir(pdf_path, page_index=page_index)
            except Exception:
                page_ir = None

        raw1, fin1 = self._chat_image(page_img, PROMPT_STRUCTURED_JSON, max_tokens=12288)
        regions = _parse_regions_json(raw1)
        used_split = False
        used_md_fb = False

        if regions is None or fin1 == "length" or _has_repetition_loop(raw1):
            split_regs = self._two_band_split_rescue(page_img)
            if split_regs:
                regions = split_regs
                used_split = True
            else:
                raw_md, _ = self._chat_image(page_img, PROMPT_MARKDOWN, max_tokens=12288)
                if raw_md.strip() and not _has_repetition_loop(raw_md):
                    cat_fb = "table" if "<table" in raw_md.lower() else "text"
                    regions = [{"bbox": [0.0, 0.0, 1000.0, 1000.0], "category": cat_fb, "content": raw_md.strip()}]
                    used_md_fb = True
                elif regions is None:
                    regions = [{"bbox": [0.0, 0.0, 1000.0, 1000.0], "category": "text", "content": raw_md.strip()}]
                    used_md_fb = True
        elif self.enable_dualmode_pdf_grounding and page_ir is not None and page_ir.is_digital_pdf:
            clean_pdf_len = sum(len(w.text) for w in page_ir.words)
            vlm_len = sum(len(str(r.get("content") or "")) for r in regions)
            if clean_pdf_len >= 250 and vlm_len < int(0.40 * clean_pdf_len):
                split_regs = self._two_band_split_rescue(page_img)
                if split_regs:
                    v2_len = sum(len(str(r.get("content") or "")) for r in split_regs)
                    if v2_len > int(vlm_len * 1.25) and v2_len <= int(clean_pdf_len * 3.0):
                        regions = split_regs
                        used_split = True

        refined_charts = self._refine_charts(pdf_path, page_index, regions, page_ir=page_ir) if self.enable_chart_crop_refine else 0
        refined_tables = (
            self._refine_dense_tables(pdf_path, page_index, regions, page_ir=page_ir)
            if self.enable_dense_table_crop_refine
            else 0
        )

        md = regions_to_markdown(regions)
        if not md:
            raw_md, _ = self._chat_image(page_img, PROMPT_MARKDOWN, max_tokens=8192)
            md = raw_md.strip()
            used_md_fb = True

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return CleanPageParseResult(
            regions=regions,
            markdown=md,
            page_width_px=pw,
            page_height_px=ph,
            latency_ms=dt_ms,
            used_split_rescue=used_split,
            used_markdown_fallback=used_md_fb,
            refined_charts=refined_charts,
            refined_tables=refined_tables,
        )
