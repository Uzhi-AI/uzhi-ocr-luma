"""Pure-vision, 100% Apache-2.0 chart/table/markdown test-time refinement & JSON/loop hygiene.

Zero PDF text-layer dependency, zero PyMuPDF/fitz, zero subset routing.
Works identically for Pure-Vision Open-Weight and Document Parser modes:
  1. Multi-panel chart whitespace-gutter detector (`detect_chart_subpanels`) + strictly
     monotonic panel merge (`merge_subpanel_chart_jsons`).
  2. Universal mechanical chart JSON sanitizer (`sanitize_chart_json_to_obj`):
     duplicate-container disambiguation, mixed-depth / depth>=4 tree canonicalization,
     scalar-list/dict loop trimming, syntax & truncation recovery.
  3. Universal autoregressive Markdown repetition-loop guard (`sanitize_markdown_repetition_loops`).
  4. Ultra-tall dense table band splitter (`split_tall_table_bands`) & header-dedup stitcher
     (`stitch_banded_table_htmls`) + deterministic W3C HTML grid-parity TTC scorer.
"""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
from PIL import Image

from .dualmode_prompts import audit_table_html

_CHART_TOP_KEYS = frozenset({"title", "source", "x_title", "y_title", "values", "panels", "additional_info"})
_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
_TH_OPEN_RE = re.compile(r"<th\b([^>]*)>", re.IGNORECASE)
_TH_CLOSE_RE = re.compile(r"</th>", re.IGNORECASE)
_ROW_RE = re.compile(r"<tr\b[^>]*>.*?</tr>", re.IGNORECASE | re.DOTALL)
_TAG_STRIP_RE = re.compile(r"<[^>]+>")


def _is_chart_scalar(val: Any) -> bool:
    return val is None or (isinstance(val, (str, int, float)) and not isinstance(val, bool))


def _loads_preserving_duplicates(s: str) -> tuple[Any, bool]:
    """Parse JSON without silently dropping duplicate series/panel dict or list containers."""
    had_dup = False

    def _hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        nonlocal had_dup
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k not in out:
                out[k] = v
                continue
            prev = out[k]
            if isinstance(prev, (dict, list)) and isinstance(v, (dict, list)):
                had_dup = True
                idx = 2
                while True:
                    cand = f"Series {idx}" if k == "" else f"{k} ({idx})"
                    if cand not in out:
                        out[cand] = v
                        break
                    idx += 1
            else:
                out[k] = v
        return out

    return json.loads(s, object_pairs_hook=_hook), had_dup


def _is_clean_scalar_dict(d: Any) -> bool:
    return isinstance(d, dict) and bool(d) and all(_is_chart_scalar(v) for v in d.values())


def _is_clean_panel_dict(d: Any) -> bool:
    return isinstance(d, dict) and bool(d) and all(_is_clean_scalar_dict(v) or isinstance(v, list) for v in d.values())


def _is_xy_point_list(node: Any) -> bool:
    return (
        isinstance(node, list)
        and bool(node)
        and all(
            isinstance(p, dict)
            and _is_chart_scalar(p.get("x"))
            and _is_chart_scalar(p.get("y"))
            and p.get("x") is not None
            and p.get("y") is not None
            for p in node
        )
    )


def _trim_scalar_list_loop(items: list[Any]) -> tuple[list[Any], bool]:
    n = len(items)
    if n < 20:
        return items, False
    tail_v = str(items[-1]).strip()
    k = n - 1
    while k > 0 and str(items[k - 1]).strip() == tail_v:
        k -= 1
    if n - k >= 10:
        return items[: k + 1], True
    norm = [str(x).strip() for x in items]
    for p in range(2, min(13, n // 5 + 1)):
        for drop in range(0, min(p, n - 5 * p)):
            end = n - drop
            unit = norm[end - p : end]
            reps = 1
            pos = end - p
            while pos - p >= 0 and norm[pos - p : pos] == unit:
                pos -= p
                reps += 1
            if reps >= 5:
                return items[: pos + p], True
    return items, False


def _trim_scalar_dict_loop(d: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    n = len(d)
    if n < 40 or not all(_is_chart_scalar(v) for v in d.values()):
        return d, False
    items = list(d.items())
    vals = [str(v).strip() for _, v in items]
    tail_v = vals[-1]
    k = n - 1
    while k > 0 and vals[k - 1] == tail_v:
        k -= 1
    if n - k >= 12:
        # Never trim legitimate zero-baseline runs (e.g. 50-year disaster charts with trailing 0.0)
        if tail_v not in ("0", "0.0", "0.00", "0%", "0.0%"):
            return dict(items[: k + 1]), True
    for p in range(2, min(11, n // 6 + 1)):
        for drop in range(0, min(p, n - 6 * p)):
            end = n - drop
            unit = vals[end - p : end]
            if all(u in ("0", "0.0", "0.00", "0%", "0.0%") for u in unit):
                continue
            reps = 1
            pos = end - p
            while pos - p >= 0 and vals[pos - p : pos] == unit:
                pos -= p
                reps += 1
            if reps >= 6:
                return dict(items[: pos + p]), True
    return d, False


def _canonicalize_chart_containers(obj: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    y_titles_raw = obj.get("y_title")
    y_titles = (
        [
            str(t).strip()
            for t in y_titles_raw
            if isinstance(t, str) and t.strip() and t.strip().lower() not in {"none", "null", "n/a"}
        ]
        if isinstance(y_titles_raw, list)
        else []
    )
    changed = False

    def _walk(node: Any) -> Any:
        nonlocal changed
        if isinstance(node, list):
            if _is_xy_point_list(node):
                return node
            if len(node) == 1 and _is_chart_scalar(node[0]):
                changed = True
                return node[0]
            if node and all(isinstance(x, dict) for x in node):
                merged: dict[str, Any] = {}
                for sub in node:
                    for sk, sv in sub.items():
                        key = str(sk)
                        if key in merged:
                            idx = 2
                            while f"{key} ({idx})" in merged:
                                idx += 1
                            key = f"{key} ({idx})"
                        merged[key] = _walk(sv)
                changed = True
                return merged
            if node and all(_is_chart_scalar(x) for x in node):
                trimmed, _ = _trim_scalar_list_loop(node)
                changed = True
                return {str(i + 1): v for i, v in enumerate(trimmed)}
            return [_walk(x) for x in node]

        if isinstance(node, dict):
            trimmed_d, did_trim = _trim_scalar_dict_loop(node)
            if did_trim:
                changed = True
                node = trimmed_d
            if len(node) >= 2 and all(
                isinstance(v, list) and 2 <= len(v) <= 8 and all(_is_chart_scalar(x) for x in v)
                for v in node.values()
            ):
                lens = {len(v) for v in node.values()}
                if len(lens) == 1:
                    k_len = next(iter(lens))
                    names = y_titles if len(y_titles) == k_len else [f"Series {i + 1}" for i in range(k_len)]
                    transposed: dict[str, dict[str, Any]] = {nm: {} for nm in names}
                    for cat_k, v_list in node.items():
                        for i, nm in enumerate(names):
                            transposed[nm][str(cat_k)] = v_list[i]
                    changed = True
                    return transposed
            return {k: _walk(v) for k, v in node.items()}
        return node

    out = dict(obj)
    if "values" in out and isinstance(out["values"], (dict, list)):
        out["values"] = _walk(out["values"])
    if "panels" in out and isinstance(out["panels"], dict):
        new_panels = {}
        for pk, pv in out["panels"].items():
            if isinstance(pv, dict) and isinstance(pv.get("values"), (dict, list)):
                npv = dict(pv)
                npv["values"] = _walk(pv["values"])
                new_panels[pk] = npv
            else:
                new_panels[pk] = pv
        out["panels"] = new_panels
    return (out, True) if changed else (obj, False)


def _normalize_nested_chart_values(obj: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    obj, cont_changed = _canonicalize_chart_containers(obj)
    if "panels" in obj:
        return obj, cont_changed
    vals = obj.get("values")
    if not isinstance(vals, dict) or not vals:
        return obj, cont_changed
    if _is_clean_scalar_dict(vals) or _is_clean_panel_dict(vals) or all(_is_clean_panel_dict(p) for p in vals.values()):
        return obj, cont_changed

    panels_map: dict[str, dict[str, Any]] = {}

    def _add_series(panel: str, series: str, data: Any) -> None:
        pdict = panels_map.setdefault(panel, {})
        sname = series
        idx = 2
        while sname in pdict:
            sname = f"{series} ({idx})"
            idx += 1
        pdict[sname] = data

    def _collect(node: dict[str, Any], path: list[str]) -> None:
        scalars = {str(k): v for k, v in node.items() if _is_chart_scalar(v)}
        subdicts = [(str(k), v) for k, v in node.items() if isinstance(v, dict) and v]
        sublists = [(str(k), v) for k, v in node.items() if isinstance(v, list) and v]
        if scalars:
            if not path:
                panel, series = "", "Values"
            elif len(path) == 1:
                panel, series = (path[0], "Summary") if (subdicts or sublists) else ("", path[0])
            else:
                panel, series = " / ".join(path[:-1]), path[-1]
            _add_series(panel, series, scalars)
        for k, lst in sublists:
            _add_series(" / ".join(path) if path else "", k, lst)
        for k, sub in subdicts:
            _collect(sub, path + [k])

    _collect(vals, [])
    if not panels_map:
        return obj, False
    cleaned = {k: v for k, v in obj.items() if k != "values"}
    if len(panels_map) == 1 and "" in panels_map:
        cleaned["values"] = panels_map[""]
    else:
        cleaned["panels"] = {
            (pname if pname else "General"): {"values": sdict} for pname, sdict in panels_map.items()
        }
    return cleaned, True


def _fold_spilled_chart_series(obj: dict[str, Any]) -> dict[str, Any]:
    vals = obj.get("values")
    if not isinstance(vals, dict):
        return obj
    extra_keys = [k for k in list(obj.keys()) if k not in _CHART_TOP_KEYS and isinstance(obj[k], (dict, list))]
    if not extra_keys:
        return obj
    merged_vals = dict(vals)
    cleaned_obj = dict(obj)
    for k in extra_keys:
        merged_vals[k] = cleaned_obj.pop(k)
    cleaned_obj["values"] = merged_vals
    return cleaned_obj


def sanitize_chart_json_to_obj(raw: str) -> dict[str, Any] | None:
    """Parse and mechanically repair a chart JSON string into a clean, lossless dict."""
    text = (raw or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text).strip()
    start = text.find("{")
    if start < 0:
        return None
    text = text[start:]

    def _finalize(s: str) -> dict[str, Any] | None:
        try:
            obj, _ = _loads_preserving_duplicates(s)
        except Exception:
            return None
        if not isinstance(obj, dict):
            return None
        folded = _fold_spilled_chart_series(obj)
        normed, _ = _normalize_nested_chart_values(folded)
        vals = normed.get("values")
        panels = normed.get("panels")
        if (isinstance(vals, dict) and vals) or (isinstance(panels, dict) and panels):
            return normed
        return None

    res = _finalize(text)
    if res is not None:
        return res

    cleaned = re.sub(r",\s*([}\]])", r"\1", text)
    res = _finalize(cleaned)
    if res is not None:
        return res

    # Mechanical syntax repairs ONLY when strict JSON parsing failed
    mech = re.sub(r'\}\}\s*,\s*"\s*"', '}, "', cleaned)
    mech = re.sub(r'\}\s*,\s*\{\s*("[^"\n]+")\s*:\s*\{', r"}, \1: {", mech)
    mech = re.sub(r'(,\s*"[^"\n:]+):\s*\{', r'\1": {', mech)
    mech = re.sub(r':\s*\{\s*("[^"\n:{},]+")\s*\}', r": \1", mech)
    mech = re.sub(r':\s*\{(\s*"[^"\n:{}\[\]]*"(?:\s*,\s*"[^"\n:{}\[\]]*")+\s*)\}', r": [\1]", mech)
    mech = re.sub(r'\[(\s*"[^"\n\[\]{}]*"\s*:\s*[^\[\]{}]*)\]', r"{\1}", mech)
    mech = re.sub(r'"\)\s*,', '"},', mech)
    mech = re.sub(r'"\)\s*\}', '"}}', mech)
    mech = re.sub(r",\s*([}\]])", r"\1", mech)
    if mech != cleaned:
        res = _finalize(mech)
        if res is not None:
            return res
        cleaned = mech

    def _close_unbalanced(s: str) -> str:
        in_str = False
        esc = False
        stack: list[str] = []
        for ch in s:
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch in "{[":
                stack.append("}" if ch == "{" else "]")
            elif ch in "}]" and stack and stack[-1] == ch:
                stack.pop()
        out = s
        if in_str:
            out += '"'
        out = re.sub(r",\s*$", "", out.rstrip())
        if stack:
            out += "".join(reversed(stack))
        return out

    res = _finalize(_close_unbalanced(cleaned))
    if res is not None:
        return res

    # Header glitch rescue before end-trimming
    val_match = re.search(r'"values"\s*:\s*\{', cleaned)
    if val_match is not None:
        title_m = re.search(r'"title"\s*:\s*("[^"\n]*")', cleaned[: val_match.start()])
        title_json = title_m.group(1) if title_m else '"None"'
        rescued = '{"title": ' + title_json + ", " + cleaned[val_match.start() :]
        for cand_str in (rescued, _close_unbalanced(rescued)):
            res = _finalize(cand_str)
            if res is not None:
                return res

    last_close = cleaned.rfind("}")
    while last_close > 0:
        res = _finalize(_close_unbalanced(cleaned[: last_close + 1]))
        if res is not None:
            return res
        last_close = cleaned.rfind("}", 0, last_close)

    last_comma = cleaned.rfind(",")
    for _ in range(4):
        if last_comma <= 0:
            break
        res = _finalize(_close_unbalanced(cleaned[:last_comma]))
        if res is not None:
            return res
        last_comma = cleaned.rfind(",", 0, last_comma)

    return None


def detect_chart_subpanels(
    crop: Image.Image,
    *,
    min_subpanel_px: int = 160,
    whitespace_ink_thresh: float = 0.008,
    min_gutter_px: int = 18,
) -> list[tuple[int, int, int, int]]:
    """Detect clean 1x2, 2x1, or 2x2 multi-panel chart layouts via near-blank whitespace gutters."""
    w, h = crop.size
    if w < 2 * min_subpanel_px + min_gutter_px and h < 2 * min_subpanel_px + min_gutter_px:
        return []
    gray = np.asarray(crop.convert("L"), dtype=np.float32)
    ink = gray < 235.0

    def _find_clean_split(profile: np.ndarray, total_len: int) -> int | None:
        if total_len < 2 * min_subpanel_px + min_gutter_px:
            return None
        margin = max(min_subpanel_px, int(0.28 * total_len))
        if total_len - margin <= margin:
            return None
        interior = profile[margin : total_len - margin]
        blank = interior <= whitespace_ink_thresh
        best_len = 0
        best_mid = -1
        run_start = -1
        for i, is_b in enumerate(blank):
            if is_b:
                if run_start < 0:
                    run_start = i
            else:
                if run_start >= 0:
                    rlen = i - run_start
                    if rlen > best_len:
                        best_len = rlen
                        best_mid = run_start + rlen // 2
                    run_start = -1
        if run_start >= 0:
            rlen = len(blank) - run_start
            if rlen > best_len:
                best_len = rlen
                best_mid = run_start + rlen // 2
        if best_len < min_gutter_px:
            return None
        split_pos = margin + best_mid
        if float(profile[:split_pos].mean()) < 0.012 or float(profile[split_pos:].mean()) < 0.012:
            return None
        return int(split_pos)

    vx = _find_clean_split(ink.mean(axis=0), w)
    hy = _find_clean_split(ink.mean(axis=1), h)
    if vx is not None and hy is not None:
        boxes = [(0, 0, vx, hy), (vx, 0, w, hy), (0, hy, vx, h), (vx, hy, w, h)]
    elif vx is not None:
        boxes = [(0, 0, vx, h), (vx, 0, w, h)]
    elif hy is not None:
        boxes = [(0, 0, w, hy), (0, hy, w, h)]
    else:
        return []

    valid = [
        (x1, y1, x2, y2)
        for x1, y1, x2, y2 in boxes
        if x2 - x1 >= min_subpanel_px
        and y2 - y1 >= min_subpanel_px
        and float(ink[y1:y2, x1:x2].mean()) >= 0.012
    ]
    return valid if len(valid) >= 2 else []


def count_chart_scalar_leaves(obj: dict[str, Any] | None) -> int:
    if not isinstance(obj, dict):
        return 0

    def _walk(node: Any) -> int:
        if isinstance(node, dict):
            return sum(_walk(v) for v in node.values())
        if isinstance(node, list):
            return sum(_walk(v) for v in node)
        if isinstance(node, (int, float)) and not isinstance(node, bool):
            return 1
        if isinstance(node, str) and node.strip() and node.strip().lower() not in ("none", "null", "n/a"):
            return 1
        return 0

    if isinstance(obj.get("panels"), dict):
        return sum(_walk(p.get("values")) for p in obj["panels"].values() if isinstance(p, dict))
    return _walk(obj.get("values"))


def merge_subpanel_chart_objs(
    full_obj: dict[str, Any] | None,
    panel_objs: list[dict[str, Any] | None],
) -> tuple[dict[str, Any] | None, bool]:
    """Merge subpanel chart dicts into `{"panels": ...}` strictly when recovering more scalar leaves."""
    full_cnt = count_chart_scalar_leaves(full_obj)
    parsed_panels: list[tuple[str, dict[str, Any]]] = []
    tot_cnt = 0
    for idx, pobj in enumerate(panel_objs):
        cnt = count_chart_scalar_leaves(pobj)
        if pobj and cnt > 0 and isinstance(pobj.get("values"), dict):
            ptitle = str(pobj.get("title") or "").strip()
            if not ptitle or ptitle.lower() in ("none", "null"):
                ptitle = f"Panel {idx + 1}"
            existing = {k for k, _ in parsed_panels}
            if ptitle in existing:
                ptitle = f"{ptitle} ({idx + 1})"
            parsed_panels.append((ptitle, pobj))
            tot_cnt += cnt

    if len(parsed_panels) < 2 or tot_cnt <= full_cnt:
        return full_obj, False

    merged = {
        "title": str((full_obj or {}).get("title") or "None"),
        "source": str((full_obj or {}).get("source") or "None"),
        "panels": {
            ptitle: {
                "x_title": pobj.get("x_title", "None"),
                "y_title": pobj.get("y_title", "None"),
                "values": pobj["values"],
            }
            for ptitle, pobj in parsed_panels
        },
    }
    return merged, True


def sanitize_table_html_no_th(html: str) -> str:
    """Extract first HTML `<table>...</table>` and normalize `<th>` -> `<td>` consistently."""
    m = _TABLE_RE.search((html or "").strip())
    if not m:
        return ""
    tbl = _TH_OPEN_RE.sub(r"<td\1>", m.group(0))
    return _TH_CLOSE_RE.sub("</td>", tbl)


def split_tall_table_bands(
    crop: Image.Image,
    *,
    max_band_height: int = 1650,
    header_height_ratio: float = 0.16,
    overlap_px: int = 90,
) -> list[Image.Image]:
    """Split an ultra-tall dense table crop along horizontal whitespace valleys with header carry-over."""
    w, h = crop.size
    if h <= max_band_height:
        return [crop]
    gray = np.asarray(crop.convert("L"), dtype=np.float32)
    ink = (gray < 230.0).mean(axis=1)
    header_end = max(80, min(int(h * header_height_ratio), 320))
    lo, hi = max(50, header_end - 50), min(h - 200, header_end + 50)
    if hi > lo:
        header_end = int(lo + np.argmin(ink[lo:hi]))
    header_img = crop.crop((0, 0, w, header_end))
    body_step = max(600, max_band_height - header_end - overlap_px)
    bands: list[Image.Image] = []
    cur_y = header_end
    first = True
    while cur_y < h - 40:
        target_end = min(h, cur_y + body_step)
        if target_end < h - 80:
            s_lo, s_hi = max(cur_y + 200, target_end - 80), min(h - 20, target_end + 80)
            if s_hi > s_lo:
                target_end = int(s_lo + np.argmin(ink[s_lo:s_hi]))
        if first:
            bands.append(crop.crop((0, 0, w, target_end)))
            first = False
        else:
            body_slice = crop.crop((0, max(header_end, cur_y - overlap_px), w, target_end))
            stitched = Image.new("RGB", (w, header_img.height + body_slice.height), (255, 255, 255))
            stitched.paste(header_img, (0, 0))
            stitched.paste(body_slice, (0, header_img.height))
            bands.append(stitched)
        if target_end >= h or len(bands) >= 4:
            break
        cur_y = target_end
    return bands


def stitch_banded_table_htmls(band_htmls: list[str]) -> str:
    """Merge multi-band parsed HTML tables by stripping repeated header & overlap rows."""
    cleaned = [sanitize_table_html_no_th(h) for h in band_htmls]
    cleaned = [h for h in cleaned if h]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]

    def _row_sig(tr: str) -> str:
        return re.sub(r"\s+", " ", _TAG_STRIP_RE.sub(" ", tr)).strip().lower()

    all_rows = _ROW_RE.findall(cleaned[0])
    seen_tail = {_row_sig(r) for r in all_rows[-6:]}
    headers = {_row_sig(r) for r in all_rows[:4]}
    for bh in cleaned[1:]:
        for idx, tr in enumerate(_ROW_RE.findall(bh)):
            sig = _row_sig(tr)
            if not sig:
                continue
            if idx < 5 and (sig in headers or sig in seen_tail):
                continue
            all_rows.append(tr)
            seen_tail.add(sig)
    return "<table>" + "".join(all_rows) + "</table>"


def table_grid_ttc_score(html: str) -> tuple[float, dict[str, Any]]:
    """Deterministic W3C virtual-grid audit score in [0, 1] for pure-vision Table TTC Best-of-3."""
    aud = audit_table_html(html)
    n_cells = len(re.findall(r"<t[dh]\b[^>]*>.*?</t[dh]>", html or "", re.IGNORECASE | re.DOTALL))
    if not aud.get("valid") or aud.get("n_rows", 0) < 2 or n_cells < 2:
        return 0.0, {"defect": True, "aud": aud, "n_cells": n_cells}
    cons = float(aud.get("col_consistency") or 0.0)
    rows_term = min(1.0, float(aud.get("n_rows") or 0) / 20.0)
    cells_term = min(1.0, float(n_cells) / 80.0)
    score = 0.70 * cons + 0.15 * rows_term + 0.15 * cells_term
    defect = aud.get("col_mismatch_rows", 0) > 0 and cons < 0.92
    return round(score, 4), {"defect": defect, "aud": aud, "n_cells": n_cells}


def _collapse_inline_repetition_loops(line: str) -> str:
    if len(line) < 160 or "<table" in line.lower() or "<tr>" in line.lower():
        return line

    def _dedup_match(m: re.Match[str]) -> str:
        unit, full = m.group(1), m.group(0)
        return unit if (unit.strip() and len(full) >= 120) else full

    out = re.sub(r"(.{4,120}?)(?:\1){5,}", _dedup_match, line)
    if len(out) >= 400:
        out = re.sub(r"(.{121,300}?)(?:\1){3,}", _dedup_match, out)
    return out


def sanitize_markdown_repetition_loops(md: str) -> str:
    """Collapse severe autoregressive inline and multi-line repetition loops outside HTML tables."""
    if not md or len(md) < 160:
        return md
    lines = [_collapse_inline_repetition_loops(ln) for ln in md.splitlines()]

    def _norm(s: str) -> str:
        return re.sub(r"\s+", " ", s.strip())

    def _is_tbl(s: str) -> bool:
        sl = s.lower()
        return "<table" in sl or "</table>" in sl or "<tr>" in sl or "<td>" in sl

    n = len(lines)
    out: list[str] = []
    i = 0
    while i < n:
        collapsed = False
        if not _is_tbl(lines[i]):
            max_p = min(24, (n - i) // 4)
            for p in range(1, max_p + 1):
                block = lines[i : i + p]
                if any(_is_tbl(x) for x in block):
                    continue
                unit = [_norm(x) for x in block]
                if not any(unit):
                    continue
                reps = 1
                pos = i + p
                while pos + p <= n and [_norm(x) for x in lines[pos : pos + p]] == unit:
                    reps += 1
                    pos += p
                tot_chars = sum(len(x) for x in lines[i:pos])
                if reps >= 4 and tot_chars >= 120:
                    out.extend(block)
                    i = pos
                    collapsed = True
                    break
        if not collapsed:
            out.append(lines[i])
            i += 1
    return "\n".join(out)
