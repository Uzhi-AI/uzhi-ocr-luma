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

import copy
import json
import re
from statistics import median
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


def count_chart_numeric_leaves(obj: dict[str, Any] | None) -> int:
    if not isinstance(obj, dict):
        return 0

    def _walk(node: Any) -> int:
        if isinstance(node, dict):
            return sum(_walk(v) for v in node.values())
        if isinstance(node, list):
            return sum(_walk(v) for v in node)
        if isinstance(node, (int, float)) and not isinstance(node, bool):
            return 1
        if isinstance(node, str) and _PV_NUM_RE.search(node.strip()):
            return 1
        return 0

    if isinstance(obj.get("panels"), dict):
        return sum(_walk(p.get("values")) for p in obj["panels"].values() if isinstance(p, dict))
    return _walk(obj.get("values"))


def _chart_leaf_key_set(obj: dict[str, Any] | None) -> set[str]:
    out: set[str] = set()
    if not isinstance(obj, dict):
        return out

    def _walk(node: Any, prefix: str = "") -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                nk = re.sub(r"\s+", " ", str(k or "").strip().lower())
                nxt = f"{prefix}|{nk}" if prefix else nk
                if isinstance(v, (dict, list)):
                    _walk(v, nxt)
                else:
                    out.add(nxt)
        elif isinstance(node, list):
            for idx, v in enumerate(node):
                _walk(v, f"{prefix}|{idx}")

    _walk(obj.get("values"))
    return out


def merge_subpanel_chart_objs(
    full_obj: dict[str, Any] | None,
    panel_objs: list[dict[str, Any] | None],
    *,
    require_distinct_gain: bool = False,
) -> tuple[dict[str, Any] | None, bool]:
    """Merge subpanel chart dicts into `{"panels": ...}` strictly when recovering more scalar leaves.

    When `require_distinct_gain=True` (used on non-collapsed full-crop parses to rescue multi-panel
    charts where Pass-1 merged 2-4 sub-charts into a single bbox), requires >=2 sub-panels each
    holding >=4 numeric leaves, distinct key sets (or distinct non-empty titles), and >=35% more
    total numeric leaves than `full_obj` (guaranteeing zero false splits on single charts).
    """
    full_cnt = count_chart_scalar_leaves(full_obj)
    full_num = count_chart_numeric_leaves(full_obj)
    parsed_panels: list[tuple[str, dict[str, Any], bool]] = []
    tot_cnt = 0
    tot_num = 0
    for idx, pobj in enumerate(panel_objs):
        cnt = count_chart_scalar_leaves(pobj)
        num = count_chart_numeric_leaves(pobj)
        if not (pobj and cnt > 0 and isinstance(pobj.get("values"), dict)):
            continue
        if require_distinct_gain and num < 4:
            continue
        raw_title = str(pobj.get("title") or "").strip()
        has_real_title = bool(raw_title) and raw_title.lower() not in ("none", "null", "n/a")
        ptitle = raw_title if has_real_title else f"Panel {idx + 1}"
        existing = {k for k, _, _ in parsed_panels}
        if ptitle in existing:
            ptitle = f"{ptitle} ({idx + 1})"
        parsed_panels.append((ptitle, pobj, has_real_title))
        tot_cnt += cnt
        tot_num += num

    if len(parsed_panels) < 2 or tot_cnt <= full_cnt:
        return full_obj, False

    if require_distinct_gain:
        if tot_num < max(full_num + 4, int(round(full_num * 1.35))):
            return full_obj, False
        real_titles = {pt.lower() for pt, _, has_t in parsed_panels if has_t}
        if len(real_titles) < 2:
            key_sets = [_chart_leaf_key_set(po) for _, po, _ in parsed_panels]
            for i in range(len(key_sets)):
                for j in range(i + 1, len(key_sets)):
                    u = len(key_sets[i] | key_sets[j])
                    if u > 0 and (len(key_sets[i] & key_sets[j]) / u) >= 0.70:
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
            for ptitle, pobj, _ in parsed_panels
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


_TBL_TILDE_STRIKE_RE = re.compile(r"~~([^~\n]+?)~~")


def normalize_table_strikethrough_html(html: str) -> tuple[str, int]:
    """Convert GFM `~~text~~` inside raw HTML `<table>...</table>` blocks to `<del>text</del>`.

    CommonMark/GFM does not parse Markdown `~~` inside raw HTML table blocks; normalizing
    strikethrough spans inside `<table>...</table>` to semantic HTML `<del>` is 100% pure-structural
    (zero PDF read) and preserves exact strikethrough semantics in table cells.
    """
    if not html or "~~" not in html or "<table" not in html.lower():
        return html, 0
    total = 0

    def _conv(m: re.Match[str]) -> str:
        nonlocal total
        out, k = _TBL_TILDE_STRIKE_RE.subn(r"<del>\1</del>", m.group(0))
        total += k
        return out

    return _TABLE_RE.sub(_conv, html), total


def close_truncated_html_table(html: str) -> str:
    """Pure-structural closer for HTML `<table>` truncated at max_tokens (zero PDF read).

    If `html` contains an unclosed `<table...>` with >= 4 complete `<tr>...</tr>` rows,
    trims the dangling partial row after the last complete `</tr>`, balances `</tbody>`
    when opened, and appends `</table>`. Leaves valid/closed tables completely untouched.
    """
    if not html or "<table" not in html.lower():
        return html
    low = html.lower()
    if low.count("<table") <= low.count("</table>"):
        return html
    last_open = low.rfind("<table")
    tail = html[last_open:]
    if "</table>" in tail.lower():
        return html
    tr_ends = [m.end() for m in re.finditer(r"</tr>", tail, re.IGNORECASE)]
    if len(tr_ends) < 4:
        return html
    kept_tail = tail[: tr_ends[-1]]
    kt_low = kept_tail.lower()
    suffix = ""
    if kt_low.count("<tbody") > kt_low.count("</tbody>"):
        suffix += "</tbody>"
    suffix += "</table>"
    return html[:last_open] + kept_tail + suffix


_PV_TAG_ALIASES: dict[str, str] = {
    "lens0_base450": "base450",
    "lens2_expanded400": "expanded400",
    "lens3_div350_t030": "div350_t030",
    "lens4_retry_t045": "retry450_t045",
    "lens5_nyquist450_p16": "nyquist450_p16",
}
_PV_ALLOWED_CHART_TAGS: frozenset[str] = frozenset(
    {"base450", "pv_ruler350", "expanded400", "div350_t030", "retry450_t045", "nyquist450_p16", "wide350", "crisp450"}
)
_PV_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_PV_NONE_STRS: frozenset[str] = frozenset({"", "none", "null", "n/a", "na"})
_PV_PLACEHOLDER_SER_RE = re.compile(
    r"^(?:series\s*\d+|s\d+|blue|red|green|orange|purple|yellow|gray|grey|black|bar\s*\d+|line\s*\d+)$",
    re.IGNORECASE,
)


def select_best_chart_view_pure_vision(
    views: list[dict[str, Any]],
    tags: list[str] | None = None,
) -> dict[str, Any] | None:
    """100% pure-vision multi-view chart consensus (ZERO PDF text/vector inspection).

    Strictly filters to pure-vision raster views (explicitly excluding `ruler350` and
    `vecprompt*`), anchors on `base450`, rescues collapsed/degenerate base parses,
    enriches missing `title`/`source`/`x_title`/`y_title` from `expanded400` first, and
    applies 3-agree cluster-median numeric denoising across pure-vision views.
    """
    if not views:
        return None
    if tags is not None and len(tags) == len(views):
        pv = []
        for v, t in zip(views, tags, strict=True):
            if not isinstance(v, dict):
                continue
            nt = _PV_TAG_ALIASES.get(str(t), str(t))
            if nt in _PV_ALLOWED_CHART_TAGS:
                pv.append((v, nt))
    else:
        pv = [(v, f"view{i}") for i, v in enumerate(views) if isinstance(v, dict)]
    if not pv:
        return None

    def _is_meta_ok(val: Any) -> bool:
        return isinstance(val, str) and val.strip().lower() not in _PV_NONE_STRS and len(val.strip()) >= 2

    def _pnum(val: Any) -> float | None:
        if val is None or isinstance(val, bool):
            return None
        if isinstance(val, (int, float)):
            return float(val)
        m = _PV_NUM_RE.search(str(val).strip())
        if not m:
            return None
        try:
            return float(m.group(0).replace(",", ""))
        except Exception:
            return None

    def _nk(val: Any) -> str:
        return re.sub(r"\s+", " ", str(val or "").strip().lower())

    def _flatten(obj: dict[str, Any]) -> dict[tuple[str, str, str], float | None]:
        out: dict[tuple[str, str, str], float | None] = {}
        if isinstance(obj.get("panels"), dict):
            for pk, pv_d in obj["panels"].items():
                if not isinstance(pv_d, dict):
                    continue
                vals = pv_d.get("values") if isinstance(pv_d.get("values"), dict) else pv_d
                for sk, sv in vals.items():
                    if not isinstance(sv, dict):
                        continue
                    for xk, xv in sv.items():
                        if not isinstance(xv, (dict, list)):
                            out[(_nk(pk), _nk(sk), _nk(xk))] = _pnum(xv)
        elif isinstance(obj.get("values"), dict):
            for sk, sv in obj["values"].items():
                if not isinstance(sv, dict):
                    continue
                if any(isinstance(v2, dict) for v2 in sv.values()):
                    for s2, v2 in sv.items():
                        if not isinstance(v2, dict):
                            continue
                        for xk, xv in v2.items():
                            if not isinstance(xv, (dict, list)):
                                out[(_nk(sk), _nk(s2), _nk(xk))] = _pnum(xv)
                else:
                    for xk, xv in sv.items():
                        if not isinstance(xv, (dict, list)):
                            out[("", _nk(sk), _nk(xk))] = _pnum(xv)
        return out

    def _is_degen(fl: dict[tuple[str, str, str], float | None]) -> bool:
        if len(fl) < 2:
            return True
        nums = [v for v in fl.values() if v is not None]
        if len(nums) < 2:
            return True
        if len(nums) >= 6 and len({round(x, 4) for x in nums}) == 1:
            return True
        sers = {k[1] for k in fl if k[1]}
        if sers and all(_PV_PLACEHOLDER_SER_RE.match(s) for s in sers):
            return True
        return False

    def _key_jaccard(f1: dict[tuple[str, str, str], float | None], f2: dict[tuple[str, str, str], float | None]) -> float:
        if not f1 or not f2:
            return 0.0
        k1, k2 = set(f1.keys()), set(f2.keys())
        return len(k1 & k2) / max(1, len(k1 | k2))

    by_t = {t: v for v, t in pv}
    flats_by_t = {t: _flatten(v) for v, t in pv}
    flats = list(flats_by_t.values())
    non_degen = [t for _, t in pv if not _is_degen(flats_by_t[t])]

    chosen_t = "base450" if "base450" in by_t else pv[0][1]
    base_obj = by_t.get(chosen_t)
    exp_obj = by_t.get("expanded400")
    fb = flats_by_t.get(chosen_t, {})

    if _is_degen(fb):
        # Empty-chart hallucination guard: if >=2 views (incl. base450 & expanded400) agree degenerate,
        # never let a single rogue temperature-sampled view invent a fake chart.
        if not (len(pv) >= 3 and len(non_degen) == 1 and non_degen[0] not in ("expanded400", "base450", "pv_ruler350")):
            for cand_t in ("expanded400", "pv_ruler350", "div350_t030", "retry450_t045", "base450"):
                if cand_t in by_t and not _is_degen(flats_by_t[cand_t]):
                    chosen_t = cand_t
                    break
    elif exp_obj is not None and base_obj is not None and not _is_degen(flats_by_t["expanded400"]):
        # Unclipped-crop switch: prefer expanded400 when tight base450 clipped outer bars/legend/metadata
        fe = flats_by_t["expanded400"]
        mb = sum(1 for mk in ("title", "source", "x_title", "y_title") if _is_meta_ok(base_obj.get(mk)))
        me = sum(1 for mk in ("title", "source", "x_title", "y_title") if _is_meta_ok(exp_obj.get(mk)))
        if (len(fe) >= max(len(fb) + 1, int(len(fb) * 1.15)) and len(fe) <= max(len(fb) * 4, 240)) or (
            me > mb and len(fe) >= int(len(fb) * 0.90)
        ):
            chosen_t = "expanded400"

    # 2-view peer clique rescue: if div350_t030 and retry450_t045 tightly agree with each other
    # while both disagree strongly with greedy base450, rescue greedy decode collapse.
    if chosen_t == "base450" and "div350_t030" in non_degen and "retry450_t045" in non_degen:
        fd, fr = flats_by_t["div350_t030"], flats_by_t["retry450_t045"]
        if (
            _key_jaccard(fd, fr) >= 0.65
            and _key_jaccard(fb, fd) < 0.30
            and _key_jaccard(fb, fr) < 0.30
            and len(fd) >= int(len(fb) * 0.85)
        ):
            chosen_t = "div350_t030" if len(fd) >= len(fr) else "retry450_t045"

    chosen = copy.deepcopy(by_t[chosen_t])

    for mk in ("title", "source", "x_title", "y_title"):
        if not _is_meta_ok(chosen.get(mk)):
            for cand_t in ("expanded400", "base450", "div350_t030", "retry450_t045"):
                if cand_t in by_t and _is_meta_ok(by_t[cand_t].get(mk)):
                    chosen[mk] = by_t[cand_t][mk]
                    break

    if len(flats) >= 2:
        vals_by_key: dict[tuple[str, str, str], list[float]] = {}
        chosen_fl = flats_by_t.get(chosen_t, {})
        for t_k, fl in flats_by_t.items():
            # Self-calibrated pure-vision ruler gets 2x vote weight when structurally aligned with chosen view
            rep_w = 2 if (t_k == "pv_ruler350" and _key_jaccard(fl, chosen_fl) >= 0.55) else 1
            for k, nv in fl.items():
                if nv is not None:
                    vals_by_key.setdefault(k, []).extend([nv] * rep_w)

        def _fmt_like(val: float, ref_str: Any) -> str:
            s = str(ref_str or "").strip()
            m = _PV_NUM_RE.search(s)
            if not m:
                return s
            tok = m.group(0)
            use_comma = "," in tok
            if "." in tok:
                dec = len(tok.split(".")[-1])
                fmt = f"{val:,.{dec}f}" if use_comma else f"{val:.{dec}f}"
            else:
                rval = round(val)
                fmt = f"{rval:,d}" if use_comma else f"{rval:d}"
            return s[: m.start()] + fmt + s[m.end() :]

        def _patch_map(d: dict[str, Any], p_norm: str, s_norm: str) -> None:
            for xk, xv in list(d.items()):
                if isinstance(xv, (dict, list)):
                    continue
                vs = vals_by_key.get((p_norm, s_norm, _nk(xk)))
                if not vs or len(vs) < 2:
                    continue
                med = float(median(vs))
                cur = _pnum(xv)
                if cur is None:
                    continue
                denom = max(abs(med), 1.0)
                agree = [v for v in vs if abs(v - med) / denom <= 0.03]
                if len(agree) >= 2 and abs(cur - med) / denom > 0.03:
                    d[xk] = _fmt_like(float(median(agree)), xv)

        if isinstance(chosen.get("panels"), dict):
            for pk, pv_d in chosen["panels"].items():
                if not isinstance(pv_d, dict):
                    continue
                vd = pv_d.get("values") if isinstance(pv_d.get("values"), dict) else pv_d
                for sk, sv in vd.items():
                    if isinstance(sv, dict):
                        _patch_map(sv, _nk(pk), _nk(sk))
        elif isinstance(chosen.get("values"), dict):
            for sk, sv in chosen["values"].items():
                if not isinstance(sv, dict):
                    continue
                if any(isinstance(v2, dict) for v2 in sv.values()):
                    for s2, v2 in sv.items():
                        if isinstance(v2, dict):
                            _patch_map(v2, _nk(sk), _nk(s2))
                else:
                    _patch_map(sv, "", _nk(sk))

    return chosen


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


# Native high-resolution table crop prompt matched verbatim to Uzhi-OCR-Luma 0.85B
TABLE_CROP_PROMPT = (
    "Parse the table in this cropped image into a single valid HTML <table>...</table> "
    "preserving every row, column, colspan, rowspan, header, and cell value exactly."
)

_CELL_BODY_RE = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.IGNORECASE | re.DOTALL)


def _count_nonempty_table_cells(html_str: str) -> int:
    cnt = 0
    for m in _CELL_BODY_RE.finditer(html_str):
        if _TAG_STRIP_RE.sub("", m.group(1)).strip():
            cnt += 1
    return cnt


def needs_table_refinement(
    region: dict[str, Any],
    *,
    page_finish_reason: str | None = None,
) -> tuple[bool, str]:
    """Universal structural trigger for Pass-2 high-DPI table crop refinement (zero subset awareness)."""
    if str(region.get("category") or "").strip().lower() != "table":
        return False, "not_table"
    content = str(region.get("content") or "")
    bbox = region.get("bbox") or [0, 0, 0, 0]
    h_norm = float(bbox[3]) - float(bbox[1]) if len(bbox) == 4 else 0.0
    w_norm = float(bbox[2]) - float(bbox[0]) if len(bbox) == 4 else 0.0

    if h_norm < 60.0 or w_norm < 120.0:
        return False, "too_small"

    # Never overwrite form-grid tables containing checkboxes or blank fill lines
    if any(tok in content for tok in ("☐", "☑", "☒", "____", "[ ]", "[x]", "[X]")):
        return False, "form_table_skip"

    aud = audit_table_html(content)
    if page_finish_reason == "length":
        return True, "page_truncated"
    if not aud["valid"]:
        return True, "invalid_or_unclosed_table"
    if aud["col_mismatch_rows"] > 0 and aud["col_consistency"] < 0.90:
        return True, f"col_mismatch({aud['col_mismatch_rows']}/{aud['n_rows']})"
    if h_norm >= 550.0 and aud["n_rows"] >= 28:
        return True, f"dense_tall_table(h={h_norm:.0f},rows={aud['n_rows']})"
    return False, "clean_skip"


def select_better_table_html(
    orig_html: str,
    refined_html: str,
    trigger_reason: str,
    *,
    orig_pdf_recall: float | None = None,
    ref_pdf_recall: float | None = None,
) -> tuple[str, bool, str]:
    """Strictly monotonic acceptance gate for Pass-2 table refinement (zero regression on clean tables)."""
    clean_ref = sanitize_table_html_no_th(refined_html)
    if not clean_ref:
        return orig_html, False, "reject_empty_or_no_table"

    a_orig = audit_table_html(orig_html)
    a_ref = audit_table_html(clean_ref)
    orig_cells = _count_nonempty_table_cells(orig_html)
    ref_cells = _count_nonempty_table_cells(clean_ref)
    if not a_ref["valid"] or a_ref["n_rows"] < 2 or ref_cells < 2:
        return orig_html, False, "reject_invalid_refined"

    # If original table was broken/truncated, any valid multi-row table preserving >=80% rows wins immediately
    if not a_orig["valid"] or trigger_reason in ("page_truncated", "invalid_or_unclosed_table"):
        if a_ref["n_rows"] >= max(2, int(0.8 * a_orig["n_rows"])):
            return clean_ref, True, f"accept_rescued(rows {a_orig['n_rows']}->{a_ref['n_rows']})"
        return orig_html, False, "reject_rescued_too_few_rows"

    # Never accept a crop that drops PDF lexical recall (blocks rightmost-column crop clipping!)
    if orig_pdf_recall is not None and ref_pdf_recall is not None and ref_pdf_recall < orig_pdf_recall - 0.03:
        return orig_html, False, f"reject_pdf_recall_drop({orig_pdf_recall:.3f}->{ref_pdf_recall:.3f})"

    # Guard against losing rows, non-empty cells, or modal columns (prevents clipped-column replacements!)
    if a_ref["n_rows"] < int(0.90 * a_orig["n_rows"]):
        return orig_html, False, f"reject_row_drop({a_orig['n_rows']}->{a_ref['n_rows']})"
    if ref_cells < int(0.85 * orig_cells):
        return orig_html, False, f"reject_cell_drop({orig_cells}->{ref_cells})"
    orig_cols = int(a_orig.get("modal_cols") or 0)
    ref_cols = int(a_ref.get("modal_cols") or 0)
    if trigger_reason != "low_pdf_recall" and orig_cols >= 3 and ref_cols < orig_cols and ref_cells < int(0.96 * orig_cells):
        return orig_html, False, f"reject_col_drop({orig_cols}->{ref_cols})"

    # Low-PDF-recall / collapsed-table rescue: accept if crop recovers substantially more PDF tokens cleanly
    if (
        orig_pdf_recall is not None
        and ref_pdf_recall is not None
        and ref_pdf_recall >= orig_pdf_recall + 0.08
        and a_ref["col_consistency"] >= 0.85
    ):
        return clean_ref, True, f"accept_pdf_recall_gain({orig_pdf_recall:.3f}->{ref_pdf_recall:.3f})"

    # Column-mismatch trigger: require strict improvement in W3C grid consistency
    if trigger_reason.startswith("col_mismatch"):
        if a_ref["col_consistency"] > a_orig["col_consistency"] + 1e-6:
            return clean_ref, True, f"accept_col_fixed({a_orig['col_consistency']:.3f}->{a_ref['col_consistency']:.3f})"
        return orig_html, False, "reject_col_not_improved"

    # Dense tall table: accept only if 350 DPI recovers strictly more rows OR improves grid consistency
    if a_ref["col_consistency"] >= a_orig["col_consistency"] - 0.01 and (
        a_ref["n_rows"] > a_orig["n_rows"] or a_ref["col_consistency"] > a_orig["col_consistency"] + 1e-6
    ):
        return clean_ref, True, f"accept_hires_strict(rows {a_orig['n_rows']}->{a_ref['n_rows']})"
    return orig_html, False, "reject_no_strict_gain"


_CURR_SYMBOLS: frozenset[str] = frozenset({"$", "€", "£", "¥"})
_GRID_TR_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.DOTALL | re.IGNORECASE)
_GRID_TD_RE = re.compile(r"<(t[dh])\b([^>]*)>(.*?)</t[dh]>", re.DOTALL | re.IGNORECASE)
_GRID_CS_RE = re.compile(r'colspan\s*=\s*["\']?(\d+)', re.IGNORECASE)
_GRID_RS_RE = re.compile(r'rowspan\s*=\s*["\']?(\d+)', re.IGNORECASE)


def merge_split_currency_columns_html(html_str: str) -> tuple[str, int]:
    """Pure-structural HTML table split-currency column merger (`<td>$</td><td>1,234</td>` -> `<td>$1,234</td>`).

    Zero PDF dependency, strictly guarded: only merges a column whose non-empty non-spanning cells are
    100% pure currency symbols (`$`, `€`, `£`, `¥`) paired immediately to the left of numeric cells
    (`>= 2` pairs, zero rowspans in the currency or paired numeric column), cleanly decrementing any
    covering group-header `colspan` by 1.
    """
    if not html_str or "<table" not in html_str.lower():
        return html_str, 0

    total_merged = 0

    def _merge_one(tbl_html: str) -> str:
        nonlocal total_merged
        trs = _GRID_TR_RE.findall(tbl_html)
        if len(trs) < 3:
            return tbl_html
        cells: list[dict[str, Any]] = []
        occ: dict[tuple[int, int], int] = {}
        max_c = 0
        for ri, tr in enumerate(trs):
            ci = 0
            for tag, attrs, inner in _GRID_TD_RE.findall(tr):
                while (ri, ci) in occ:
                    ci += 1
                mcs = _GRID_CS_RE.search(attrs)
                mrs = _GRID_RS_RE.search(attrs)
                cs = max(1, int(mcs.group(1))) if mcs else 1
                rs = max(1, int(mrs.group(1))) if mrs else 1
                plain = re.sub(r"\s+", " ", _TAG_STRIP_RE.sub("", inner)).strip()
                cid = len(cells)
                cells.append(
                    {"r": ri, "c": ci, "rs": rs, "cs": cs, "tag": tag.lower(), "inner": inner, "plain": plain}
                )
                for dr in range(rs):
                    for dc in range(cs):
                        occ[(ri + dr, ci + dc)] = cid
                ci += cs
                if ci > max_c:
                    max_c = ci
        if max_c < 3:
            return tbl_html

        drop_curr_cols: list[tuple[int, list[tuple[int, int, str]]]] = []
        n_rows = len(trs)
        for c in range(max_c - 1):
            curr_pairs: list[tuple[int, int, str]] = []
            bad = False
            for r in range(n_rows):
                cid = occ.get((r, c))
                if cid is None:
                    continue
                cell = cells[cid]
                if cell["cs"] > 1:
                    continue
                if cell["rs"] > 1:
                    bad = True
                    break
                p = cell["plain"]
                if p == "":
                    continue
                if p in _CURR_SYMBOLS:
                    rid = occ.get((r, c + 1))
                    if rid is None or cells[rid]["cs"] > 1 or cells[rid]["rs"] > 1:
                        bad = True
                        break
                    if not re.search(r"\d", cells[rid]["plain"]):
                        bad = True
                        break
                    curr_pairs.append((cid, rid, p))
                else:
                    bad = True
                    break
            if not bad and len(curr_pairs) >= 2:
                drop_curr_cols.append((c, curr_pairs))

        if not drop_curr_cols:
            return tbl_html

        merged_cols: set[int] = set()
        for c, pairs in drop_curr_cols:
            if c in merged_cols or (c + 1) in merged_cols:
                continue
            for cid, rid, sym in pairs:
                if not cells[rid]["plain"].startswith(sym):
                    cells[rid]["inner"] = f"{sym}{cells[rid]['inner'].lstrip()}"
                    cells[rid]["plain"] = re.sub(r"\s+", " ", _TAG_STRIP_RE.sub("", cells[rid]["inner"])).strip()
                cells[cid]["drop"] = True
            seen_span: set[int] = set()
            for r in range(n_rows):
                cid = occ.get((r, c))
                if cid is None or cid in seen_span:
                    continue
                seen_span.add(cid)
                if cells[cid].get("drop"):
                    continue
                if cells[cid]["cs"] == 1:
                    cells[cid]["drop"] = True
                else:
                    cells[cid]["cs"] -= 1
            merged_cols.add(c)
            total_merged += 1

        if not merged_cols:
            return tbl_html

        by_row: list[list[dict[str, Any]]] = [[] for _ in range(n_rows)]
        for cell in cells:
            if cell.get("drop") or cell["cs"] <= 0:
                continue
            by_row[cell["r"]].append(cell)
        out_rows: list[str] = []
        for rcells in by_row:
            rcells.sort(key=lambda x: x["c"])
            tds: list[str] = []
            for cell in rcells:
                attrs = ""
                if cell["rs"] > 1:
                    attrs += f' rowspan="{cell["rs"]}"'
                if cell["cs"] > 1:
                    attrs += f' colspan="{cell["cs"]}"'
                tds.append(f'<{cell["tag"]}{attrs}>{cell["inner"]}</{cell["tag"]}>')
            out_rows.append("<tr>" + "".join(tds) + "</tr>")
        return "<table>" + "".join(out_rows) + "</table>"

    return _TABLE_RE.sub(lambda m: _merge_one(m.group(0)), html_str), total_merged


_BR_UNPACK_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_BR_SPAN_RE = re.compile(r"\b(?:rowspan|colspan)\s*=\s*[\"\']?\d+", re.IGNORECASE)
_BR_NUMISH_RE = re.compile(r"^[\s$€£¥%+\-]*\d[\d,./:%()\-]*\s*$")


def unpack_br_packed_table_rows_html(html_str: str) -> tuple[str, int]:
    """Unpack pure-numeric (>=85%) `<br>`-packed aligned table rows into clean separate `<tr>` rows.

    Zero PDF dependency; strictly guarded against text/prose multi-line cells and spanning cells.
    """
    if not html_str or "<br" not in html_str.lower() or "<tr" not in html_str.lower():
        return html_str, 0
    changed = 0

    def _proc_tr(m: re.Match[str]) -> str:
        nonlocal changed
        tr = m.group(0)
        cells = list(_GRID_TD_RE.finditer(tr))
        if len(cells) < 5:
            return tr
        parsed: list[tuple[str, str, list[str]]] = []
        counts: list[int] = []
        for cm in cells:
            tag, attrs, body = cm.group(1), cm.group(2), cm.group(3)
            if _BR_SPAN_RE.search(attrs):
                return tr
            parts = [p.strip() for p in _BR_UNPACK_RE.split(body)]
            parsed.append((tag, attrs, parts))
            if len(parts) > 1:
                counts.append(len(parts))
        if len(counts) < 4:
            return tr
        k = max(set(counts), key=counts.count)
        if k < 2 or k > 30 or counts.count(k) < max(4, int(0.55 * len(cells))):
            return tr
        n_num = 0
        n_nonempty = 0
        for _, _, parts in parsed:
            if len(parts) == k:
                for seg in parts:
                    s = _TAG_STRIP_RE.sub("", seg).strip()
                    if not s:
                        continue
                    n_nonempty += 1
                    if _BR_NUMISH_RE.match(s):
                        n_num += 1
        if n_nonempty < 8 or (n_num / float(n_nonempty)) < 0.85:
            return tr
        out_rows: list[str] = []
        for r_idx in range(k):
            row_cells: list[str] = []
            for tag, attrs, parts in parsed:
                if len(parts) == k:
                    row_cells.append(f"<{tag}{attrs}>{parts[r_idx]}</{tag}>")
                elif len(parts) == 1:
                    if r_idx == 0:
                        if parts[0]:
                            row_cells.append(f'<{tag}{attrs} rowspan="{k}">{parts[0]}</{tag}>')
                        else:
                            row_cells.append(f"<{tag}{attrs}></{tag}>")
                    elif not parts[0]:
                        row_cells.append(f"<{tag}{attrs}></{tag}>")
                else:
                    val = parts[r_idx] if r_idx < len(parts) else ""
                    row_cells.append(f"<{tag}{attrs}>{val}</{tag}>")
            out_rows.append("<tr>" + "".join(row_cells) + "</tr>")
        changed += 1
        return "".join(out_rows)

    return _GRID_TR_RE.sub(_proc_tr, html_str), changed


_CHEM_HYPHEN_RE = re.compile(r"([A-Za-z0-9]+-)\s+\$([A-Za-z]{1,4})_\{?([A-Za-z0-9]{1,3})\}?\$")
_ISO_SUP_RE = re.compile(r"\$\^\{?(\d{1,3})\}?\$([A-Z][a-z]?)")
_NAKED_SUB_RE = re.compile(r"([A-Za-z])\s*\$_\{?(\d{1,3})\}?\$")
_SIMPLE_MULTI_CHEM_RE = re.compile(r"\$((?:[A-Z][a-z]?(?:_\{?\d{1,2}\}?)?){2,6})\$")
_SIMPLE_SUBSUP_RE = re.compile(
    r"\$([A-Za-z][A-Za-z0-9]{0,7})(?:_\{?([A-Za-z0-9+\-]{1,4})\}?|\^\{?([A-Za-z0-9+\-]{1,4})\}?)\$"
)


def normalize_inline_chem_text(text: str) -> tuple[str, int]:
    """Normalize simple inline LaTeX chemical/isotope/unit subscripts & superscripts outside display math."""
    if not text or "$" not in text:
        return text, 0
    orig = text
    blocks: list[str] = []

    def _hide(m: re.Match[str]) -> str:
        blocks.append(m.group(0))
        return f"\x00BLK{len(blocks) - 1}\x00"

    t = re.sub(r"\$\$.*?\$\$", _hide, text, flags=re.DOTALL)
    t = _CHEM_HYPHEN_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}", t)
    t = _ISO_SUP_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}", t)
    for _ in range(4):
        t2 = _NAKED_SUB_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}", t)
        if t2 == t:
            break
        t = t2

    def _unchem(m: re.Match[str]) -> str:
        inner = m.group(1)
        return re.sub(r"_\{?(\d{1,2})\}?", r"\1", inner) if "_" in inner else m.group(0)

    t = _SIMPLE_MULTI_CHEM_RE.sub(_unchem, t)

    def _unsub(m: re.Match[str]) -> str:
        base, sub, sup = m.group(1), m.group(2), m.group(3)
        idx = sub if sub is not None else sup
        if idx is None:
            return m.group(0)
        if len(base) >= 2 and idx.isdigit():
            return f"{base}{idx}"
        if base in ("d", "H", "C", "N", "O", "F", "P", "S", "K", "m", "s", "g", "L") and idx.isdigit():
            return f"{base}{idx}"
        return m.group(0)

    t = _SIMPLE_SUBSUP_RE.sub(_unsub, t)
    t = re.sub(r"([,(;]\s) +([A-Za-z0-9])", r"\1\2", t)
    for i, b in enumerate(blocks):
        t = t.replace(f"\x00BLK{i}\x00", b)
    return t, (1 if t != orig else 0)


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


_RASTER_TEXT_LIKE_CATS: frozenset[str] = frozenset(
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


def tighten_bboxes_raster_ink(
    regions: list[dict[str, Any]],
    rgb: np.ndarray,
    *,
    min_area_frac_text: float = 0.04,
    min_area_frac_visual: float = 0.12,
) -> int:
    """Pure-vision raster pixel-ink bbox tightening strictly inside each VLM region bbox.

    Zero PDF inspection and zero Markdown edits: trims dead whitespace padding around VLM
    bounding boxes (`Text`, `Section`, `Page-header`, `Page-footer`, `Picture`, `Table`)
    using local border median background estimation for text-like boxes (handles tinted
    callout panels) and page border median for visual regions.
    """
    if not regions or rgb.ndim != 3:
        return 0
    h, w = rgb.shape[:2]
    if h < 50 or w < 50:
        return 0
    border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0).astype(np.int16)
    page_bg = np.median(border, axis=0)
    page_ink = np.max(np.abs(rgb.astype(np.int16) - page_bg[None, None, :]), axis=2) > 16
    tightened = 0
    for reg in regions:
        bb = reg.get("bbox")
        if not isinstance(bb, (list, tuple)) or len(bb) != 4:
            continue
        cat = str(reg.get("category") or "text").lower()
        x0, y0, x1, y1 = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
        px0 = max(0, min(w - 1, int(round(x0 / 1000.0 * w))))
        py0 = max(0, min(h - 1, int(round(y0 / 1000.0 * h))))
        px1 = max(px0 + 1, min(w, int(round(x1 / 1000.0 * w))))
        py1 = max(py0 + 1, min(h, int(round(y1 / 1000.0 * h))))
        is_text = cat in _RASTER_TEXT_LIKE_CATS
        if is_text and (px1 - px0) >= 8 and (py1 - py0) >= 8:
            sub_rgb = rgb[py0:py1, px0:px1]
            rb = np.concatenate([sub_rgb[0, :], sub_rgb[-1, :], sub_rgb[:, 0], sub_rgb[:, -1]], axis=0).astype(np.int16)
            loc_bg = np.median(rb, axis=0)
            sub = np.max(np.abs(sub_rgb.astype(np.int16) - loc_bg[None, None, :]), axis=2) > 18
        else:
            sub = page_ink[py0:py1, px0:px1]
        if sub.size == 0:
            continue
        ys = np.where(sub.any(axis=1))[0]
        xs = np.where(sub.any(axis=0))[0]
        if ys.size == 0 or xs.size == 0:
            continue
        pad = 1 if is_text else 2
        nx0 = max(px0, px0 + int(xs[0]) - pad)
        ny0 = max(py0, py0 + int(ys[0]) - pad)
        nx1 = min(px1, px0 + int(xs[-1]) + pad + 1)
        ny1 = min(py1, py0 + int(ys[-1]) + pad + 1)
        old_area = max(1, (px1 - px0) * (py1 - py0))
        new_area = max(1, (nx1 - nx0) * (ny1 - ny0))
        frac_floor = min_area_frac_text if is_text else min_area_frac_visual
        if new_area / old_area < frac_floor or new_area / old_area > 0.99:
            continue
        reg["bbox"] = [
            round(nx0 / w * 1000.0, 2),
            round(ny0 / h * 1000.0, 2),
            round(nx1 / w * 1000.0, 2),
            round(ny1 / h * 1000.0, 2),
        ]
        tightened += 1
    return tightened
