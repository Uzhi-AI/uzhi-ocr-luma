"""Universal Apache-2.0 ISO-32000 Vector Chart Geometry Calibration Engine (`pypdfium2` only).

Zero PyMuPDF/fitz, zero subset routing, zero benchmark-specific labels or phrases.
Supports:
  1. Direct printed data-label verification against PDFium text words inside the chart bbox.
  2. Linear vertical & horizontal axis tick regression (`R^2 >= 0.998`).
  3. Single-series, grouped, and stacked vertical/horizontal vector bar calibration (`PdfRect`).
  4. Vector polyline / line-chart vertex calibration (`PdfPolyline`).
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any

import numpy as np

from .pdf_page_ir import PdfPageIR, PdfPolyline, PdfRect, PdfWord
from .single_weight_client import chart_json_to_html_markdown

_NUM_TOKEN_RE = re.compile(r"^[+-]?(?:\$|\u20ac|\u00a3)?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?$")


def _parse_num(s: str) -> float | None:
    raw = s.strip()
    if not raw:
        return None
    neg = False
    if raw.startswith("(") and raw.endswith(")"):
        neg = True
        raw = raw[1:-1].strip()
    clean = raw.replace(",", "").replace("$", "").replace("€", "").replace("£", "").replace("%", "").strip()
    if not clean:
        return None
    try:
        v = float(clean)
        if not math.isfinite(v):
            return None
        return -abs(v) if neg else v
    except Exception:
        return None


def _edit_dist(a: str, b: str) -> int:
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 2:
        return 9
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = cur
    return prev[-1]


def _box_contains_center(
    outer: tuple[float, float, float, float],
    inner: tuple[float, float, float, float],
    pad: float = 16.0,
) -> bool:
    cx = 0.5 * (inner[0] + inner[2])
    cy = 0.5 * (inner[1] + inner[3])
    return (outer[0] - pad) <= cx <= (outer[2] + pad) and (outer[1] - pad) <= cy <= (outer[3] + pad)


def _format_calibrated_value(geo_val: float, template: str) -> str:
    t = template.strip()
    prefix = ""
    for sym in ("$", "€", "£"):
        if t.startswith(sym):
            prefix = sym
            break
    suffix = "%" if t.endswith("%") else ""
    body = t.lstrip("$€£+-").rstrip("%")
    if "." in body:
        dec = min(3, len(body.split(".")[1]))
    else:
        dec = 0 if abs(geo_val - round(geo_val)) < 0.08 else 1
    if dec == 0:
        num_s = str(int(round(geo_val)))
    else:
        num_s = f"{round(geo_val, dec):.{dec}f}"
    if "," in body and abs(geo_val) >= 1000:
        parts = num_s.split(".")
        sign = "-" if parts[0].startswith("-") else ""
        digits = parts[0].lstrip("-")
        digits = f"{int(digits):,}"
        num_s = sign + digits + (("." + parts[1]) if len(parts) > 1 else "")
    return f"{prefix}{num_s}{suffix}"


def _fit_axis_ticks(
    cands: list[tuple[float, float, float]],  # (align_coord, scale_coord, value)
    align_tol: float = 18.0,
) -> tuple[float, float, float] | None:
    """Fit `value = a * scale_coord + b` on the strongest strictly monotonic collinear tick cluster."""
    if len(cands) < 3:
        return None
    best_fit: tuple[float, float, float] | None = None
    best_n = 0
    for anchor, _, _ in cands:
        col = [c for c in cands if abs(c[0] - anchor) <= align_tol]
        if len(col) < 3:
            continue
        col.sort(key=lambda c: c[1])
        # Deduplicate near-identical scale positions
        dedup: list[tuple[float, float, float]] = [col[0]]
        for item in col[1:]:
            if abs(item[1] - dedup[-1][1]) >= 4.0:
                dedup.append(item)
        if len(dedup) < 3:
            continue
        xs = np.array([c[1] for c in dedup], dtype=np.float64)
        vs = np.array([c[2] for c in dedup], dtype=np.float64)
        diffs = np.diff(vs)
        if not (np.all(diffs < -1e-9) or np.all(diffs > 1e-9)):
            continue
        # True chart axis ticks have strictly uniform numeric spacing (rejects random data labels!)
        abs_diffs = np.abs(diffs)
        step_mean = float(np.mean(abs_diffs))
        if step_mean <= 1e-9 or float(np.max(np.abs(abs_diffs - step_mean))) > step_mean * 0.02:
            continue
        # Reject calendar-year sequences (e.g. 2019, 2020, 2021, 2022, 2023) as numeric value axes
        if abs(step_mean - 1.0) < 1e-6 and float(np.min(vs)) >= 1950.0 and float(np.max(vs)) <= 2050.0:
            continue
        a, b = np.polyfit(xs, vs, 1)
        pred = a * xs + b
        ss_res = float(np.sum((vs - pred) ** 2))
        ss_tot = float(np.sum((vs - np.mean(vs)) ** 2))
        r2 = 1.0 - (ss_res / max(1e-12, ss_tot))
        if r2 >= 0.998 and len(dedup) > best_n:
            best_n = len(dedup)
            best_fit = (float(a), float(b), float(r2))
    return best_fit


def _fit_vertical_axis(words: list[PdfWord], box: tuple[float, float, float, float]) -> tuple[float, float, float] | None:
    cx0, _, cx1, _ = box
    cw = max(1.0, cx1 - cx0)
    left_c: list[tuple[float, float, float]] = []
    right_c: list[tuple[float, float, float]] = []
    for w in words:
        v = _parse_num(w.text)
        if v is None:
            continue
        wx = 0.5 * (w.bbox[0] + w.bbox[2])
        wy = 0.5 * (w.bbox[1] + w.bbox[3])
        if wx <= cx0 + cw * 0.28:
            left_c.append((wx, wy, v))
        elif wx >= cx1 - cw * 0.28:
            right_c.append((wx, wy, v))
    return _fit_axis_ticks(left_c) or _fit_axis_ticks(right_c)


def _fit_horizontal_axis(words: list[PdfWord], box: tuple[float, float, float, float]) -> tuple[float, float, float] | None:
    _, cy0, _, cy1 = box
    ch = max(1.0, cy1 - cy0)
    bot_c: list[tuple[float, float, float]] = []
    top_c: list[tuple[float, float, float]] = []
    for w in words:
        v = _parse_num(w.text)
        if v is None:
            continue
        wx = 0.5 * (w.bbox[0] + w.bbox[2])
        wy = 0.5 * (w.bbox[1] + w.bbox[3])
        if wy >= cy1 - ch * 0.28:
            bot_c.append((wy, wx, v))
        elif wy <= cy0 + ch * 0.28:
            top_c.append((wy, wx, v))
    return _fit_axis_ticks(bot_c) or _fit_axis_ticks(top_c)


def _is_nonwhite_color(rgb: tuple[int, int, int] | None) -> bool:
    if rgb is None:
        return False
    return not (rgb[0] >= 245 and rgb[1] >= 245 and rgb[2] >= 245)


def _quantize_rgb(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    return (rgb[0] // 12 * 12, rgb[1] // 12 * 12, rgb[2] // 12 * 12)


def _try_calibrate_series_with_geo(
    ser_map: dict[str, Any],
    geo_vals: list[float],
    min_corr: float = 0.985,
) -> int:
    """Calibrate one `{category: value}` series ONLY when `geo_vals` tightly matches VLM scale & order."""
    if len(geo_vals) != len(ser_map) or len(geo_vals) < 3:
        return 0
    keys = list(ser_map.keys())
    orig_strs = [str(ser_map[k]).strip() for k in keys]
    vlm_nums = [_parse_num(s) for s in orig_strs]
    if any(v is None for v in vlm_nums):
        return 0
    vv = np.array(vlm_nums, dtype=np.float64)
    gv = np.array(geo_vals, dtype=np.float64)
    if np.std(vv) < 1e-6 or np.std(gv) < 1e-6:
        return 0
    corr = float(np.corrcoef(vv, gv)[0, 1])
    if corr < min_corr:
        return 0
    # Guard strictly against scale/baseline/stacked-bar mismatches: every point must be within +/-18% of VLM read
    rel_errs = np.abs(gv - vv) / np.maximum(1.0, np.abs(vv))
    if float(np.median(rel_errs)) > 0.08 or float(np.max(rel_errs)) > 0.20:
        return 0
    updated = 0
    for k, g_val, orig_s in zip(keys, geo_vals, orig_strs, strict=True):
        fmt = _format_calibrated_value(g_val, orig_s)
        if fmt != orig_s:
            ser_map[k] = fmt
            updated += 1
    return updated


def calibrate_charts_universal(regions: list[dict[str, Any]], ir: PdfPageIR) -> int:
    """Apply universal ISO-32000 PDFium chart verification & geometric calibration."""
    if not ir.is_digital_pdf or not ir.words:
        return 0
    total_calibrated = 0

    for reg in regions:
        chart_obj = reg.get("chart_json")
        if not isinstance(chart_obj, dict) or not isinstance(chart_obj.get("values"), dict):
            continue
        rb = tuple(float(v) for v in reg["bbox"])
        c_words = [w for w in ir.words if _box_contains_center(rb, w.bbox, pad=20.0)]
        if not c_words:
            continue

        # Identify axis tick coordinates first so axis tick numbers are never mistaken for direct data labels
        v_fit = _fit_vertical_axis(c_words, rb)
        h_fit = _fit_horizontal_axis(c_words, rb)
        cw, ch = max(1.0, rb[2] - rb[0]), max(1.0, rb[3] - rb[1])

        def _is_axis_tick_word(
            w: PdfWord,
            _vf: tuple[float, float, float] | None = v_fit,
            _hf: tuple[float, float, float] | None = h_fit,
            _rb: tuple[float, float, float, float] = rb,
            _cw: float = cw,
            _ch: float = ch,
        ) -> bool:
            wx = 0.5 * (w.bbox[0] + w.bbox[2])
            wy = 0.5 * (w.bbox[1] + w.bbox[3])
            if _vf is not None and (wx <= _rb[0] + _cw * 0.24 or wx >= _rb[2] - _cw * 0.24):
                return True
            if _hf is not None and (wy >= _rb[3] - _ch * 0.24 or wy <= _rb[1] + _ch * 0.24):
                return True
            return False

        # 1) Direct PDF data-label exact snapping (excludes axis tick labels!)
        all_phys_nums = {w.text.strip() for w in c_words if _NUM_TOKEN_RE.match(w.text.strip())}
        all_phys_stripped = {s.rstrip("%").lstrip("$€£") for s in all_phys_nums}
        phys_nums = [w.text.strip() for w in c_words if not _is_axis_tick_word(w) and _NUM_TOKEN_RE.match(w.text.strip())]
        phys_floats = [(pn, _parse_num(pn)) for pn in phys_nums]
        changed = False

        def _is_round_axis_tick(s: str) -> bool:
            fv = _parse_num(s)
            if fv is None or "." in s:
                return False
            return abs(fv) <= 1000 and (fv % 10 == 0 or fv % 5 == 0)

        def snap_direct(
            node: Any,
            _all_phys: set[str] = all_phys_nums,
            _pfloats: list[tuple[str, float | None]] = phys_floats,
        ) -> Any:
            nonlocal total_calibrated, changed
            if isinstance(node, dict):
                return {k: snap_direct(v, _all_phys, _pfloats) for k, v in node.items()}
            if isinstance(node, str):
                s = node.strip()
                # Never snap short 1-2 digit integers against axis grid multiples (e.g. 69 -> 60!)
                if not s or s in _all_phys or not _NUM_TOKEN_RE.match(s):
                    return node
                if "." not in s and len(s.lstrip("+-").rstrip("%")) < 3:
                    return node
                fv = _parse_num(s)
                if fv is None:
                    return node
                cands = [
                    pn
                    for pn, pfv in _pfloats
                    if pfv is not None
                    and not _is_round_axis_tick(pn)
                    and len(pn) == len(s)
                    and pn.endswith("%") == s.endswith("%")
                    and _edit_dist(s, pn) == 1
                    and abs(pfv - fv) <= max(1.0, abs(fv) * 0.12)
                ]
                if len(set(cands)) == 1:
                    total_calibrated += 1
                    changed = True
                    return cands[0]
            return node

        values = snap_direct(chart_obj["values"])

        # Normalize to flat series dict `{series_name: {cat: val}}` where applicable
        series_maps: list[dict[str, Any]] = []
        if all(isinstance(v, dict) and all(not isinstance(sv, dict) for sv in v.values()) for v in values.values()):
            series_maps = [v for v in values.values() if isinstance(v, dict)]
        elif all(not isinstance(v, dict) for v in values.values()):
            series_maps = [values]

        def _series_has_printed_labels(
            smap: dict[str, Any],
            _all_phys: set[str] = all_phys_nums,
            _all_strip: set[str] = all_phys_stripped,
        ) -> bool:
            """Return True if this series already matches printed numeric labels anywhere in the chart."""
            vals = [str(v).strip() for v in smap.values() if str(v).strip()]
            if not vals:
                return True
            hits = sum(
                1
                for s in vals
                if s in _all_phys or s.rstrip("%").lstrip("$€£") in _all_strip
            )
            return (hits / len(vals)) >= 0.30

        # Only run geometric bar/polyline calibration on series WITHOUT printed PDF data labels!
        unlabeled_series = [smap for smap in series_maps if not _series_has_printed_labels(smap)]

        # 2) Vector Bar Geometry (vertical & horizontal, single-series & color-grouped)
        if unlabeled_series:

            chart_rects = [
                r
                for r in ir.rects
                if r.filled
                and _is_nonwhite_color(r.fill_color)
                and _box_contains_center(rb, (r.x0, r.y0, r.x1, r.y1), pad=6.0)
                and r.width < cw * 0.85
                and r.height < ch * 0.85
                and r.width >= 3.0
                and r.height >= 3.0
            ]
            by_color: dict[tuple[int, int, int], list[PdfRect]] = defaultdict(list)
            for r in chart_rects:
                if r.fill_color is not None:
                    by_color[_quantize_rgb(r.fill_color)].append(r)

            if v_fit is not None:
                a, b, _ = v_fit
                y_zero = (-b / a) if abs(a) > 1e-9 else None
                used_colors: set[tuple[int, int, int]] = set()
                for smap in unlabeled_series:
                    n_cat = len(smap)
                    if not (3 <= n_cat <= 32):
                        continue
                    for col_key, rects in by_color.items():
                        if col_key in used_colors or len(rects) != n_cat:
                            continue
                        srects = sorted(rects, key=lambda r: r.x0)
                        y1s = [r.y1 for r in srects]
                        y0s = [r.y0 for r in srects]
                        same_bottom = (max(y1s) - min(y1s)) <= 4.0
                        same_top = (max(y0s) - min(y0s)) <= 4.0
                        # Candidate values: baseline-anchored, bipolar around y_zero, or stacked segment height
                        cand_sets: list[list[float]] = []
                        if same_bottom:
                            cand_sets.append([a * r.y0 + b for r in srects])
                        elif same_top:
                            cand_sets.append([a * r.y1 + b for r in srects])
                        elif y_zero is not None and all(min(abs(r.y1 - y_zero), abs(r.y0 - y_zero)) <= 4.5 for r in srects):
                            cand_sets.append([
                                (a * r.y0 + b) if abs(r.y1 - y_zero) <= abs(r.y0 - y_zero) else (a * r.y1 + b)
                                for r in srects
                            ])
                        else:
                            # Accept stacked segments ONLY when each bar actually touches another colored rect vertically
                            touching = sum(
                                1
                                for r in srects
                                if any(
                                    o is not r
                                    and abs(o.x0 - r.x0) <= 3.5
                                    and abs(o.x1 - r.x1) <= 3.5
                                    and (abs(o.y1 - r.y0) <= 2.5 or abs(r.y1 - o.y0) <= 2.5)
                                    for o in chart_rects
                                )
                            )
                            if touching >= max(2, int(len(srects) * 0.7)):
                                cand_sets.append([abs(a) * (r.y1 - r.y0) for r in srects])

                        applied = 0
                        for gvals in cand_sets:
                            applied = _try_calibrate_series_with_geo(smap, gvals)
                            if applied > 0:
                                break
                        if applied > 0:
                            used_colors.add(col_key)
                            total_calibrated += applied
                            changed = True
                            break

            if h_fit is not None:
                a, b, _ = h_fit
                x_zero = (-b / a) if abs(a) > 1e-9 else None
                used_colors_h: set[tuple[int, int, int]] = set()
                for smap in unlabeled_series:
                    n_cat = len(smap)
                    if not (3 <= n_cat <= 32):
                        continue
                    for col_key, rects in by_color.items():
                        if col_key in used_colors_h or len(rects) != n_cat:
                            continue
                        srects = sorted(rects, key=lambda r: r.y0)
                        x0s = [r.x0 for r in srects]
                        if (max(x0s) - min(x0s)) <= 4.0:
                            gvals = [a * r.x1 + b for r in srects]
                        elif x_zero is not None and all(min(abs(r.x0 - x_zero), abs(r.x1 - x_zero)) <= 4.5 for r in srects):
                            gvals = [
                                (a * r.x1 + b) if abs(r.x0 - x_zero) <= abs(r.x1 - x_zero) else (a * r.x0 + b)
                                for r in srects
                            ]
                        else:
                            continue
                        u = _try_calibrate_series_with_geo(smap, gvals)
                        if u > 0:
                            used_colors_h.add(col_key)
                            total_calibrated += u
                            changed = True
                            break

            # 3) Vector Polyline / Line-Chart Calibration
            if v_fit is not None:
                a, b, _ = v_fit
                cand_polys: list[PdfPolyline] = [
                    pl
                    for pl in ir.polylines
                    if pl.stroked
                    and _is_nonwhite_color(pl.stroke_color)
                    and 3 <= len(pl.points) <= 40
                    and all(_box_contains_center(rb, (p[0], p[1], p[0], p[1]), pad=8.0) for p in pl.points)
                ]
                used_poly_idx: set[int] = set()
                for smap in unlabeled_series:
                    n_cat = len(smap)
                    if not (3 <= n_cat <= 40):
                        continue
                    for pi, pl in enumerate(cand_polys):
                        if pi in used_poly_idx or len(pl.points) != n_cat:
                            continue
                        # Points must progress monotonically left-to-right
                        xs = [p[0] for p in pl.points]
                        if not all(xs[i + 1] > xs[i] + 1.0 for i in range(len(xs) - 1)):
                            continue
                        gvals = [a * p[1] + b for p in pl.points]
                        u = _try_calibrate_series_with_geo(smap, gvals, min_corr=0.975)
                        if u > 0:
                            used_poly_idx.add(pi)
                            total_calibrated += u
                            changed = True
                            break

        if changed:
            chart_obj["values"] = values
            reg["chart_json"] = chart_obj
            reg["chart_markdown"] = chart_json_to_html_markdown(chart_obj)

    return total_calibrated
