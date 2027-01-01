"""Pure Apache-2.0 ISO-32000 Digital PDF Vector-to-Table Chart Context Engine (`pypdfium2` / `PdfPageIR` only).

Zero PyMuPDF (`fitz`) or GPL/AGPL dependencies.
Extracts compact, deterministic `[ISO-32000 PDF Vector Measurements]` contexts directly from `PdfPageIR`:
  1. Gridline-snapped `Y_LEFT`, `Y_RIGHT` (Dual Y-Axis), and `X-axis` linear calibration (`R^2 >= 0.9985`).
  2. Simultaneous Bar/Stacked-Segment + Stroked-Polyline extraction (Combo Bar+Line charts).
  3. Exact PDF legend RGB-to-name binding (maps swatch RGB to adjacent legend series names).
  4. Exact multi-word X-axis / Y-axis category label alignment (`2020=45.2`, `30-year average=4.6`).
  5. High-capacity dense chart support (up to 60 categories, `max_chars=4800`, zero premature truncation).
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any

from .pdf_page_ir import PdfPageIR

_NUM_RE = re.compile(r"^[\$\€\£]?-?\d[\d,]*(?:\.\d+)?%?$")


def _parse_num(tok: str) -> tuple[float, bool] | None:
    t = tok.strip().replace("\u2212", "-").replace("\u2013", "-")
    if not _NUM_RE.match(t):
        return None
    is_pct = t.endswith("%")
    s = re.sub(r"[\$\€\£,%\s]", "", t)
    try:
        return float(s), is_pct
    except Exception:
        return None


def _is_calendar_years(vals: list[float]) -> bool:
    if len(vals) < 3:
        return False
    return all(1900.0 <= v <= 2100.0 and abs(v - round(v)) < 1e-6 for v in vals)


def _fit_linear_axis(
    pts: list[tuple[float, float, str, bool]],
    *,
    expect_neg_slope: bool,
) -> tuple[float, float, list[tuple[float, float, str]], bool] | None:
    if len(pts) < 3:
        return None
    n = len(pts)
    best = None
    for i in range(n):
        for j in range(i + 1, n):
            dc = pts[j][0] - pts[i][0]
            dv = pts[j][1] - pts[i][1]
            if abs(dc) < 14.0 or abs(dv) < 1e-9:
                continue
            slope = dv / dc
            if expect_neg_slope and slope >= 0:
                continue
            if not expect_neg_slope and slope <= 0:
                continue
            intercept = pts[i][1] - slope * pts[i][0]
            tol = max(0.012 * abs(dv), 1e-4)
            inliers: list[tuple[float, float, str, bool]] = []
            for c, v, raw_t, ip in pts:
                if abs((slope * c + intercept) - v) <= tol:
                    inliers.append((c, v, raw_t, ip))
            uniq_v = {round(x[1], 4) for x in inliers}
            if len(inliers) < 3 or len(uniq_v) < 3:
                continue
            span = max(x[0] for x in inliers) - min(x[0] for x in inliers)
            if span < 35.0:
                continue
            vals = [x[1] for x in inliers]
            if _is_calendar_years(vals):
                continue
            mc = sum(x[0] for x in inliers) / len(inliers)
            mv = sum(vals) / len(vals)
            num = sum((x[0] - mc) * (x[1] - mv) for x in inliers)
            den = sum((x[0] - mc) ** 2 for x in inliers)
            if den < 1e-9:
                continue
            ls_slope = num / den
            ls_int = mv - ls_slope * mc
            ss_tot = sum((v - mv) ** 2 for v in vals)
            ss_res = sum((x[1] - (ls_slope * x[0] + ls_int)) ** 2 for x in inliers)
            r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
            if r2 < 0.9985:
                continue
            svals = sorted(uniq_v)
            diffs = [round(svals[k + 1] - svals[k], 5) for k in range(len(svals) - 1)]
            if not diffs:
                continue
            min_d = min(diffs)
            if min_d <= 0:
                continue
            max_mult = 1 if len(svals) == 3 else 2
            if not all((1 <= round(d / min_d) <= max_mult) and abs(d / min_d - round(d / min_d)) < 0.03 for d in diffs):
                continue
            exp10 = 10.0 ** math.floor(math.log10(min_d))
            mant = min_d / exp10
            if not any(abs(mant - nice) < 0.05 for nice in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 10.0)):
                continue
            score = (len(inliers), span, r2)
            if best is None or score > best[0]:
                pct_flag = sum(1 for x in inliers if x[3]) >= max(1, len(inliers) // 2)
                best = (score, ls_slope, ls_int, [(x[0], x[1], x[2]) for x in inliers], pct_flag)
    if best is None:
        return None
    return best[1], best[2], best[3], best[4]


def _fmt_calibrated_val(val: float, step: float, is_pct: bool) -> str:
    if step >= 20.0:
        s = f"{round(val):.0f}" if abs(val - round(val)) < 0.35 else f"{val:.1f}"
    elif step >= 2.0:
        s = f"{round(val):.0f}" if abs(val - round(val)) < 0.12 else f"{val:.1f}"
    elif step > 0.5:
        s = f"{val:.1f}"
    else:
        s = f"{val:.2f}"
    if s in ("-0", "-0.0", "-0.00"):
        s = "0"
    return (s + "%") if is_pct else s


def _rgb255_to_unit(col: tuple[int, int, int] | None) -> tuple[float, float, float] | None:
    if not col or len(col) < 3:
        return None
    return (
        round(max(0.0, min(1.0, float(col[0]) / 255.0)), 2),
        round(max(0.0, min(1.0, float(col[1]) / 255.0)), 2),
        round(max(0.0, min(1.0, float(col[2]) / 255.0)), 2),
    )


def _rgb_key(rgb: tuple[float, float, float]) -> str:
    r, g, b = [int(round(c * 255)) // 16 * 16 for c in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


def _rgb_dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _color_name_from_rgb(rgb: tuple[float, float, float]) -> str:
    r, g, b = rgb
    mx, mn = max(r, g, b), min(r, g, b)
    if mx - mn < 0.08:
        if mx < 0.25:
            return "Black"
        if mx < 0.65:
            return "DarkGray"
        return "Gray"
    if r >= g and r >= b:
        if g > 0.65 and b < 0.35:
            return "Yellow"
        if g > 0.38 and b < 0.35:
            return "Orange"
        if b > 0.45:
            return "Magenta"
        return "Red"
    if g >= r and g >= b:
        if b > 0.45:
            return "Teal"
        return "Green"
    if r > 0.45:
        return "Purple"
    return "Blue" if mx < 0.65 else "LightBlue"


def _norm_label_key(s: str) -> str:
    t = re.sub(r"\s+", " ", (s or "").strip()).lower()
    return t[:64]


def _extract_legend_color_map_ir(
    ir: PdfPageIR,
    bbox_norm_1000: list[float] | tuple[float, float, float, float],
) -> dict[str, tuple[float, float, float]]:
    """Map normalized PDF legend label text -> exact RGB color of its adjacent legend swatch (pure PdfPageIR)."""
    pw = float(ir.width_pt or 612.0)
    ph = float(ir.height_pt or 792.0)
    rx0 = max(0.0, float(bbox_norm_1000[0]) * pw / 1000.0 - 25.0)
    ry0 = max(0.0, float(bbox_norm_1000[1]) * ph / 1000.0 - 45.0)
    rx1 = min(pw, float(bbox_norm_1000[2]) * pw / 1000.0 + 25.0)
    ry1 = min(ph, float(bbox_norm_1000[3]) * ph / 1000.0 + 45.0)

    # 1. Collect small colored legend swatches (filled boxes OR short colored horizontal line segments)
    swatches: list[tuple[float, float, float, float, tuple[float, float, float]]] = []
    for rect in ir.rects:
        rgb = _rgb255_to_unit(rect.fill_color) if rect.filled else _rgb255_to_unit(rect.stroke_color)
        if rgb is None or all(c > 0.92 for c in rgb):
            continue
        x0, y0 = rect.x0 / 1000.0 * pw, rect.y0 / 1000.0 * ph
        x1, y1 = rect.x1 / 1000.0 * pw, rect.y1 / 1000.0 * ph
        w, h = x1 - x0, y1 - y0
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if rx0 <= cx <= rx1 and ry0 <= cy <= ry1:
            if 2.0 <= w <= 26.0 and 0.4 <= h <= 16.0:
                swatches.append((x0, y0, x1, y1, rgb))

    for seg in ir.h_lines:
        if seg.is_white:
            continue
        rgb = _rgb255_to_unit(seg.color)
        if rgb is None or all(c > 0.92 for c in rgb):
            continue
        x0, y0 = seg.x0 / 1000.0 * pw, seg.y0 / 1000.0 * ph
        x1, y1 = seg.x1 / 1000.0 * pw, seg.y1 / 1000.0 * ph
        w = abs(x1 - x0)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if rx0 <= cx <= rx1 and ry0 <= cy <= ry1 and 4.0 <= w <= 28.0:
            swatches.append((min(x0, x1), cy - 1.5, max(x0, x1), cy + 1.5, rgb))

    for poly in ir.polylines:
        rgb = _rgb255_to_unit(poly.stroke_color if poly.stroked else poly.fill_color)
        if rgb is None or all(c > 0.92 for c in rgb) or len(poly.points) < 2:
            continue
        xs = [p[0] / 1000.0 * pw for p in poly.points]
        ys = [p[1] / 1000.0 * ph for p in poly.points]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        w, h = x1 - x0, y1 - y0
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if rx0 <= cx <= rx1 and ry0 <= cy <= ry1:
            if 2.0 <= w <= 28.0 and h <= 14.0:
                swatches.append((x0, y0, x1, y1, rgb))

    if not swatches:
        return {}

    # Deduplicate overlapping swatches
    ded_sw: list[tuple[float, float, float, float, tuple[float, float, float]]] = []
    seen_sw: set[tuple[int, int, tuple[float, float, float]]] = set()
    for s in swatches:
        k = (int(round(0.5 * (s[0] + s[2]) / 2.0)), int(round(0.5 * (s[1] + s[3]) / 2.0)), s[4])
        if k not in seen_sw:
            seen_sw.add(k)
            ded_sw.append(s)
    swatches = ded_sw

    # 2. Collect PDF words inside expanded legend zone
    words: list[tuple[float, float, float, float, str]] = []
    for w in ir.words:
        wt = (w.text or "").strip()
        if not wt:
            continue
        wx0, wy0 = w.bbox[0] / 1000.0 * pw, w.bbox[1] / 1000.0 * ph
        wx1, wy1 = w.bbox[2] / 1000.0 * pw, w.bbox[3] / 1000.0 * ph
        cx, cy = 0.5 * (wx0 + wx1), 0.5 * (wy0 + wy1)
        if rx0 <= cx <= rx1 and ry0 <= cy <= ry1:
            words.append((wx0, wy0, wx1, wy1, wt))
    if not words:
        return {}

    # 3. For each swatch, gather words immediately to its right on the same horizontal row
    legend_map: dict[str, tuple[float, float, float]] = {}
    for _sx0, sy0, sx1, sy1, rgb in swatches:
        scy = 0.5 * (sy0 + sy1)
        next_sw_x = rx1
        for ox0, oy0, _ox1, oy1, _orgb in swatches:
            if ox0 > sx1 + 4.0 and abs(0.5 * (oy0 + oy1) - scy) <= 7.0:
                next_sw_x = min(next_sw_x, ox0)
        row_ws = [
            w_it
            for w_it in words
            if sx1 - 1.0 <= w_it[0] < next_sw_x - 1.0 and abs(0.5 * (w_it[1] + w_it[3]) - scy) <= 7.5
        ]
        if not row_ws:
            continue
        row_ws.sort(key=lambda t: t[0])
        if row_ws[0][0] - sx1 > 20.0:
            continue
        kept = [row_ws[0]]
        for w_it in row_ws[1:]:
            if w_it[0] - kept[-1][2] > 22.0:
                break
            kept.append(w_it)
        lbl = _norm_label_key(" ".join(t[4] for t in kept))
        if lbl and len(lbl) >= 2:
            legend_map[lbl] = rgb
    return legend_map


def _bind_rgb_to_series_name(
    rgb: tuple[float, float, float],
    legend_map: dict[str, tuple[float, float, float]],
) -> str:
    best_lbl = None
    best_d = 0.16
    for lbl, lrgb in legend_map.items():
        d = _rgb_dist(rgb, lrgb)
        if d < best_d:
            best_d = d
            best_lbl = lbl
    if best_lbl and any(ch.isalpha() for ch in best_lbl):
        return f'"{best_lbl}"'
    return f"{_color_name_from_rgb(rgb)}({_rgb_key(rgb)})"


def _fit_best_y_axis_in_zone(
    num_words: list[tuple[float, float, float, float, float, float, float, str, bool]],
    x_min_zone: float,
    x_max_zone: float,
) -> tuple[float, float, list[Any], bool, float, float, float, float] | None:
    sub = [w for w in num_words if x_min_zone <= w[4] <= x_max_zone]
    if len(sub) < 3:
        return None
    best_key = None
    best_fit = None
    for anc in sub:
        col = [w for w in sub if abs(w[2] - anc[2]) <= 10.0 or abs(w[0] - anc[0]) <= 10.0]
        col.sort(key=lambda x: x[5])
        dedup = []
        for w in col:
            if not dedup or abs(w[5] - dedup[-1][0]) > 4.0:
                dedup.append((w[5], w[6], w[7], w[8]))
        res = _fit_linear_axis(dedup, expect_neg_slope=True)
        if res is not None:
            sl, ic, inl, is_pct = res
            span = max(x[0] for x in inl) - min(x[0] for x in inl)
            key = (len(inl), span)
            if best_key is None or key > best_key:
                best_key = key
                svals = sorted({x[1] for x in inl})
                step = min(svals[k + 1] - svals[k] for k in range(len(svals) - 1)) if len(svals) >= 2 else 1.0
                axis_x = sum(w[4] for w in col) / len(col)
                best_fit = (sl, ic, inl, is_pct, step, axis_x, min(x[0] for x in inl), max(x[0] for x in inl))
    return best_fit


def _snap_y_axis_to_hgridlines_ir(
    y_fit: tuple[float, float, list[Any], bool, float, float, float, float],
    ir: PdfPageIR,
    pw: float,
    ph: float,
    px0: float,
    px1: float,
) -> tuple[float, float, list[Any], bool, float, float, float, float]:
    """Snap Y-axis linear fit to exact PDF horizontal gridline Y-coordinates."""
    sl, ic, inl, is_pct, step, axis_x, y_min, y_max = y_fit
    pw_plot = max(1.0, px1 - px0)
    hlines: list[float] = []

    for seg in ir.h_lines:
        x0, x1 = seg.x0 / 1000.0 * pw, seg.x1 / 1000.0 * pw
        hy = 0.5 * (seg.y0 + seg.y1) / 1000.0 * ph
        if abs(x1 - x0) >= pw_plot * 0.45 and max(x0, x1) >= px0 - 8.0 and min(x0, x1) <= px1 + 8.0:
            if y_min - 8.0 <= hy <= y_max + 8.0:
                hlines.append(hy)

    for rect in ir.rects:
        x0, y0 = rect.x0 / 1000.0 * pw, rect.y0 / 1000.0 * ph
        x1, y1 = rect.x1 / 1000.0 * pw, rect.y1 / 1000.0 * ph
        if (y1 - y0) <= 1.8 and (x1 - x0) >= pw_plot * 0.45 and x1 >= px0 - 8.0 and x0 <= px1 + 8.0:
            hy = 0.5 * (y0 + y1)
            if y_min - 8.0 <= hy <= y_max + 8.0:
                hlines.append(hy)

    for poly in ir.polylines:
        pts = poly.points
        for i in range(len(pts) - 1):
            x0, y0 = pts[i][0] / 1000.0 * pw, pts[i][1] / 1000.0 * ph
            x1, y1 = pts[i + 1][0] / 1000.0 * pw, pts[i + 1][1] / 1000.0 * ph
            if abs(y0 - y1) <= 0.8 and abs(x0 - x1) >= pw_plot * 0.45:
                hy = 0.5 * (y0 + y1)
                if y_min - 8.0 <= hy <= y_max + 8.0:
                    hlines.append(hy)

    if len(hlines) < 3:
        return y_fit
    hlines.sort()
    ded_h: list[float] = []
    for hy in hlines:
        if not ded_h or hy - ded_h[-1] > 1.5:
            ded_h.append(hy)
    matched: list[tuple[float, float, str, bool]] = []
    for ty, tv, tstr in inl:
        nearest = min(ded_h, key=lambda hy: abs(hy - ty))
        if abs(nearest - ty) <= 6.0:
            matched.append((nearest, tv, tstr, is_pct))
    if len(matched) >= 3:
        res2 = _fit_linear_axis(matched, expect_neg_slope=True)
        if res2 is not None:
            sl2, ic2, inl2, _ = res2
            if len(inl2) >= 3:
                return (sl2, ic2, inl2, is_pct, step, axis_x, min(x[0] for x in inl2), max(x[0] for x in inl2))
    return y_fit


def _cluster_x_category_labels(
    cwords: list[tuple[float, float, float, float, float, float, str]],
    px0: float,
    px1: float,
    y_max: float,
    by1: float,
) -> list[tuple[float, str]]:
    """Group multi-line / multi-word X-axis category labels by X-column center."""
    raw = [
        w
        for w in cwords
        if (y_max + 1.0) <= w[5] <= min(by1 + 8.0, y_max + 22.0) and (px0 + 2.0) <= w[4] <= (px1 + 10.0)
    ]
    if not raw:
        return []
    raw.sort(key=lambda w: (w[4], w[5]))
    top_y = min(w[5] for w in raw)
    row0 = sorted([w for w in raw if abs(w[5] - top_y) <= 8.0], key=lambda w: w[0])
    cols: list[list[tuple[float, float, float, float, float, float, str]]] = []
    for w in row0:
        if cols and (w[0] - cols[-1][-1][2]) <= 4.2:
            cols[-1].append(w)
        else:
            cols.append([w])
    col_centers = [0.5 * (min(w[0] for w in g) + max(w[2] for w in g)) for g in cols]
    col_boxes = [(min(w[0] for w in g), max(w[2] for w in g)) for g in cols]
    used_ids = {id(w) for g in cols for w in g}
    for w in raw:
        if id(w) in used_ids or not cols:
            continue
        best_i = min(range(len(col_centers)), key=lambda i: abs(w[4] - col_centers[i]))
        cx0, cx1 = col_boxes[best_i]
        if (cx0 - 12.0) <= w[4] <= (cx1 + 12.0):
            cols[best_i].append(w)
    out: list[tuple[float, str]] = []
    for g in cols:
        g.sort(key=lambda w: (round(w[5] / 6.0), w[0]))
        cx = 0.5 * (min(w[0] for w in g) + max(w[2] for w in g))
        lbl = " ".join(w[6] for w in g).strip()
        if lbl:
            out.append((cx, lbl[:28]))
    return out[:60]


def _interp_y_at_x(pts: list[tuple[float, float]], tx: float, max_extrap: float = 12.0) -> float | None:
    if not pts:
        return None
    if tx < pts[0][0] - max_extrap or tx > pts[-1][0] + max_extrap:
        return None
    if tx <= pts[0][0]:
        return pts[0][1]
    if tx >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if x0 <= tx <= x1:
            if abs(x1 - x0) < 1e-6:
                return 0.5 * (y0 + y1)
            t = (tx - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return None


def extract_pdf_chart_vector_context_v2_ir(
    ir: PdfPageIR | None,
    bbox_norm_1000: list[float] | tuple[float, float, float, float],
    *,
    max_chars: int = 4800,
) -> tuple[str, dict[str, Any]]:
    """Pure Apache-2.0 ISO-32000 chart vector measurement extractor from `PdfPageIR`.

    Returns `(context_text, stats)` with gridline-snapped dual-Y, combo bar+line, and
    legend-bound vector readings in the exact `[ISO-32000 PDF Vector Measurements]` schema.
    """
    stats: dict[str, Any] = {
        "mode": "none",
        "dual_y": False,
        "combo": False,
        "legend_bound": 0,
        "n_series": 0,
        "n_cats": 0,
    }
    if ir is None or not ir.is_digital_pdf or not ir.words:
        return "", stats

    pw = float(ir.width_pt or 612.0)
    ph = float(ir.height_pt or 792.0)
    bx0 = float(bbox_norm_1000[0]) / 1000.0 * pw
    by0 = float(bbox_norm_1000[1]) / 1000.0 * ph
    bx1 = float(bbox_norm_1000[2]) / 1000.0 * pw
    by1 = float(bbox_norm_1000[3]) / 1000.0 * ph
    bw = max(1.0, bx1 - bx0)

    cwords: list[tuple[float, float, float, float, float, float, str]] = []
    all_num_words: list[tuple[float, float, float, float, float, float, float, str, bool]] = []
    for w in ir.words:
        wt = (w.text or "").strip()
        if not wt:
            continue
        wx0, wy0 = w.bbox[0] / 1000.0 * pw, w.bbox[1] / 1000.0 * ph
        wx1, wy1 = w.bbox[2] / 1000.0 * pw, w.bbox[3] / 1000.0 * ph
        cx, cy = 0.5 * (wx0 + wx1), 0.5 * (wy0 + wy1)
        if (bx0 - 16.0) <= cx <= (bx1 + 16.0) and (by0 - 16.0) <= cy <= (by1 + 16.0):
            cwords.append((wx0, wy0, wx1, wy1, cx, cy, wt))
            p = _parse_num(wt)
            if p is not None:
                all_num_words.append((wx0, wy0, wx1, wy1, cx, cy, p[0], wt, p[1]))

    if len(all_num_words) < 3:
        return "", stats

    if (len(ir.rects) + len(ir.polylines) + len(ir.h_lines)) < 4:
        return "", stats

    # 1. Fit BOTH Left Y-axis and Right Y-axis (Dual Y-Axis)
    mid_x = 0.5 * (bx0 + bx1)
    y_left = _fit_best_y_axis_in_zone(all_num_words, bx0 - 16.0, mid_x - bw * 0.08)
    y_right = _fit_best_y_axis_in_zone(all_num_words, mid_x + bw * 0.08, bx1 + 16.0)

    if y_left is not None and y_right is not None:
        if len(y_right[2]) < 4 or (y_right[5] < bx0 + bw * 0.65):
            y_right = None

    x_fit = None
    if y_left is None and y_right is None:
        best_x_key = None
        for anc in all_num_words:
            row = [w for w in all_num_words if abs(w[5] - anc[5]) <= 6.0]
            row.sort(key=lambda x: x[4])
            dedup = []
            for w in row:
                if not dedup or abs(w[4] - dedup[-1][0]) > 6.0:
                    dedup.append((w[4], w[6], w[7], w[8]))
            res = _fit_linear_axis(dedup, expect_neg_slope=False)
            if res is not None:
                sl, ic, inl, is_pct = res
                span = max(x[0] for x in inl) - min(x[0] for x in inl)
                key = (len(inl), span)
                if best_x_key is None or key > best_x_key:
                    best_x_key = key
                    svals = sorted({x[1] for x in inl})
                    step = min(svals[k + 1] - svals[k] for k in range(len(svals) - 1)) if len(svals) >= 2 else 1.0
                    axis_y = sum(w[5] for w in row) / len(row)
                    x_fit = (sl, ic, inl, is_pct, step, axis_y, min(x[0] for x in inl), max(x[0] for x in inl))

    if y_left is None and y_right is None and x_fit is None:
        return "", stats

    legend_map = _extract_legend_color_map_ir(ir, bbox_norm_1000)
    lines: list[str] = ["[ISO-32000 PDF Vector Measurements]"]

    if y_left is not None or y_right is not None:
        stats["mode"] = "vertical"
        primary_y = y_left if y_left is not None else y_right
        assert primary_y is not None
        px0 = (max(bx0, y_left[5] + 4.0) if y_left is not None else bx0 + 4.0)
        px1 = (min(bx1, y_right[5] - 4.0) if y_right is not None else bx1 - 4.0)
        if px1 <= px0 + 15.0:
            px0, px1 = bx0 + 4.0, bx1 - 4.0
        pw_plot = max(1.0, px1 - px0)

        if y_left is not None:
            y_left = _snap_y_axis_to_hgridlines_ir(y_left, ir, pw, ph, px0, px1)
        if y_right is not None:
            y_right = _snap_y_axis_to_hgridlines_ir(y_right, ir, pw, ph, px0, px1)

        primary_y = y_left if y_left is not None else y_right
        assert primary_y is not None
        sl, ic, inl, is_pct, step, _ax, y_min, y_max = primary_y

        if y_left is not None and y_right is not None:
            stats["dual_y"] = True
            tl = ", ".join(x[2] for x in sorted(y_left[2], key=lambda z: z[1]))
            tr = ", ".join(x[2] for x in sorted(y_right[2], key=lambda z: z[1]))
            lines.append(f"Y_LEFT ticks: [{tl}] | Y_RIGHT ticks: [{tr}]")
        else:
            t_s = ", ".join(x[2] for x in sorted(inl, key=lambda z: z[1]))
            lines.append(f"Y-axis ticks: [{t_s}]")

        x_cats = _cluster_x_category_labels(cwords, px0, px1, y_max, by1)
        stats["n_cats"] = len(x_cats)
        if x_cats:
            lines.append(f"X categories ({len(x_cats)}): " + ", ".join(lbl for _, lbl in x_cats[:55]))

        def _fmt_x_pos(cx: float) -> str:
            if x_cats:
                best_cx, best_lbl = min(x_cats, key=lambda z: abs(z[0] - cx))
                if abs(best_cx - cx) <= max(14.0, pw_plot / max(4, len(x_cats)) * 0.65):
                    return best_lbl
            return f"{int(round((cx - px0) / pw_plot * 100))}%"

        y_zero = (0.0 - ic) / sl

        # A. Extract filled vertical bars from ir.rects
        bars_by_rgb: dict[tuple[float, float, float], list[tuple[float, float]]] = defaultdict(list)
        seen_b: set[tuple[int, int, int, int]] = set()
        for rect in ir.rects:
            if not rect.filled:
                continue
            rgb = _rgb255_to_unit(rect.fill_color)
            if rgb is None or all(c > 0.93 for c in rgb):
                continue
            rx0_p, ry0_p = rect.x0 / 1000.0 * pw, rect.y0 / 1000.0 * ph
            rx1_p, ry1_p = rect.x1 / 1000.0 * pw, rect.y1 / 1000.0 * ph
            rw_p, rh_p = rx1_p - rx0_p, ry1_p - ry0_p
            if rx0_p >= px0 - 3.0 and rx1_p <= px1 + 3.0 and ry0_p >= y_min - 5.0 and ry1_p <= y_max + 5.0:
                if 2.2 <= rw_p <= pw_plot * 0.24 and rh_p >= 2.2:
                    if rw_p <= 6.5 and rh_p <= 6.5 and abs(ry1_p - y_zero) > 4.5 and abs(ry0_p - y_zero) > 4.5:
                        continue  # skip tiny floating scatter/line point markers
                    bk = (round(rx0_p * 2), round(ry0_p * 2), round(rx1_p * 2), round(ry1_p * 2))
                    if bk in seen_b:
                        continue
                    seen_b.add(bk)
                    if abs(ry1_p - y_zero) <= 4.5:
                        val = sl * ry0_p + ic
                    elif abs(ry0_p - y_zero) <= 4.5:
                        val = sl * ry1_p + ic
                    else:
                        val = abs(sl * (ry1_p - ry0_p))
                    bars_by_rgb[rgb].append((0.5 * (rx0_p + rx1_p), val))

        # B. Extract stroked vector polylines simultaneously (handles Combo Bar+Line charts!)
        poly_by_rgb: dict[tuple[float, float, float], list[tuple[float, float]]] = defaultdict(list)
        for poly in ir.polylines:
            if poly.filled or not poly.stroked:
                continue
            rgb = _rgb255_to_unit(poly.stroke_color)
            if rgb is None or all(c > 0.88 for c in rgb):
                continue
            if max(rgb) - min(rgb) < 0.06 and max(rgb) > 0.25:
                continue  # skip gray gridlines
            pts_in_path: list[tuple[float, float]] = []
            raw_pts = [(p[0] / 1000.0 * pw, p[1] / 1000.0 * ph) for p in poly.points]
            for i in range(len(raw_pts) - 1):
                p1, p2 = raw_pts[i], raw_pts[i + 1]
                if abs(p1[1] - p2[1]) < 0.6 and abs(p1[0] - p2[0]) > pw_plot * 0.42:
                    continue
                pts_in_path.append(p1)
                pts_in_path.append(p2)
            valid_pts = [(x, y) for x, y in pts_in_path if px0 - 4.0 <= x <= px1 + 4.0 and y_min - 6.0 <= y <= y_max + 6.0]
            if len(valid_pts) >= 3 and (max(x for x, _ in valid_pts) - min(x for x, _ in valid_pts)) >= pw_plot * 0.12:
                poly_by_rgb[rgb].extend(valid_pts)

        if bars_by_rgb and poly_by_rgb:
            stats["combo"] = True

        if bars_by_rgb:
            lines.append("Bar series:")
            for rgb, items in sorted(bars_by_rgb.items(), key=lambda kv: -len(kv[1]))[:8]:
                items.sort(key=lambda z: z[0])
                sname = _bind_rgb_to_series_name(rgb, legend_map)
                if sname.startswith('"'):
                    stats["legend_bound"] += 1
                stats["n_series"] += 1
                pts_s = ", ".join(f"{_fmt_x_pos(cx)}={_fmt_calibrated_val(v, step, is_pct)}" for cx, v in items[:55])
                lines.append(f"  {sname}: {pts_s}")

        if poly_by_rgb:
            lines.append("Line series:")
            for rgb, pts in sorted(poly_by_rgb.items(), key=lambda kv: -len(kv[1]))[:8]:
                pts.sort(key=lambda z: z[0])
                ded: list[tuple[float, float]] = []
                for x, y in pts:
                    if not ded or abs(x - ded[-1][0]) >= 2.0:
                        ded.append((x, y))
                if len(ded) < 3:
                    continue
                sname = _bind_rgb_to_series_name(rgb, legend_map)
                if sname.startswith('"'):
                    stats["legend_bound"] += 1
                stats["n_series"] += 1
                if x_cats and len(x_cats) >= 3:
                    sampled_l = []
                    sampled_r = []
                    for cx, lbl in x_cats:
                        yy = _interp_y_at_x(ded, cx)
                        if yy is not None:
                            sampled_l.append(f"{lbl}={_fmt_calibrated_val(sl * yy + ic, step, is_pct)}")
                            if y_right is not None:
                                slr, icr, _, is_pct_r, stepr, *_ = y_right
                                sampled_r.append(f"{lbl}={_fmt_calibrated_val(slr * yy + icr, stepr, is_pct_r)}")
                    if sampled_l:
                        lines.append(f"  {sname} [Y_LEFT]: " + ", ".join(sampled_l[:55]))
                    if sampled_r:
                        lines.append(f"  {sname} [Y_RIGHT]: " + ", ".join(sampled_r[:55]))
                else:
                    step_k = max(1, len(ded) // 30)
                    sub = ded[::step_k]
                    if ded[-1] != sub[-1]:
                        sub.append(ded[-1])
                    pts_s = ", ".join(
                        f"{_fmt_x_pos(x)}={_fmt_calibrated_val(sl * y + ic, step, is_pct)}" for x, y in sub
                    )
                    lines.append(f"  {sname}: {pts_s}")
    else:
        # Horizontal bar chart
        stats["mode"] = "horizontal"
        assert x_fit is not None
        sl, ic, inl, is_pct, step, axis_y, x_min, x_max = x_fit
        ticks_s = ", ".join(x[2] for x in sorted(inl, key=lambda z: z[1]))
        lines.append(f"X-axis ticks: [{ticks_s}]")
        is_top = axis_y < 0.5 * (by0 + by1)
        py0 = max(by0, axis_y + 3.0) if is_top else by0 + 4.0
        py1 = by1 - 4.0 if is_top else min(by1, axis_y - 3.0)
        ph_plot = max(1.0, py1 - py0)
        x_zero = (0.0 - ic) / sl

        y_rows: list[tuple[float, str]] = []
        left_ws = sorted(
            [w for w in cwords if w[2] <= x_min + 6.0 and py0 - 6.0 <= w[5] <= py1 + 6.0],
            key=lambda w: (w[5], w[0]),
        )
        cur_row: list[Any] = []
        for w in left_ws:
            if cur_row and abs(w[5] - cur_row[0][5]) <= 6.5:
                cur_row.append(w)
            else:
                if cur_row:
                    cur_row.sort(key=lambda z: z[0])
                    y_rows.append((sum(z[5] for z in cur_row) / len(cur_row), " ".join(z[6] for z in cur_row)[:34]))
                cur_row = [w]
        if cur_row:
            cur_row.sort(key=lambda z: z[0])
            y_rows.append((sum(z[5] for z in cur_row) / len(cur_row), " ".join(z[6] for z in cur_row)[:34]))
        stats["n_cats"] = len(y_rows)

        def _fmt_y_pos(cy: float) -> str:
            if y_rows:
                by_y, bl = min(y_rows, key=lambda z: abs(z[0] - cy))
                if abs(by_y - cy) <= 14.0:
                    return bl
            return f"{int(round((cy - py0) / ph_plot * 100))}%"

        bars_by_rgb = defaultdict(list)
        seen_b = set()
        for rect in ir.rects:
            if not rect.filled:
                continue
            rgb = _rgb255_to_unit(rect.fill_color)
            if rgb is None or all(c > 0.93 for c in rgb):
                continue
            rx0_p, ry0_p = rect.x0 / 1000.0 * pw, rect.y0 / 1000.0 * ph
            rx1_p, ry1_p = rect.x1 / 1000.0 * pw, rect.y1 / 1000.0 * ph
            rw_p, rh_p = rx1_p - rx0_p, ry1_p - ry0_p
            if rx0_p >= x_min - 5.0 and rx1_p <= x_max + 5.0 and ry0_p >= py0 - 3.0 and ry1_p <= py1 + 3.0:
                if 2.2 <= rh_p <= ph_plot * 0.24 and rw_p >= 2.2:
                    bk = (round(rx0_p * 2), round(ry0_p * 2), round(rx1_p * 2), round(ry1_p * 2))
                    if bk in seen_b:
                        continue
                    seen_b.add(bk)
                    if abs(rx0_p - x_zero) <= 4.5:
                        val = sl * rx1_p + ic
                    elif abs(rx1_p - x_zero) <= 4.5:
                        val = sl * rx0_p + ic
                    else:
                        val = abs(sl * (rx1_p - rx0_p))
                    bars_by_rgb[rgb].append((0.5 * (ry0_p + ry1_p), val))
        if bars_by_rgb:
            lines.append("Horizontal bar series:")
            for rgb, items in sorted(bars_by_rgb.items(), key=lambda kv: -len(kv[1]))[:8]:
                items.sort(key=lambda z: z[0])
                sname = _bind_rgb_to_series_name(rgb, legend_map)
                if sname.startswith('"'):
                    stats["legend_bound"] += 1
                stats["n_series"] += 1
                pts_s = ", ".join(f"{_fmt_y_pos(cy)}={_fmt_calibrated_val(v, step, is_pct)}" for cy, v in items[:55])
                lines.append(f"  {sname}: {pts_s}")

    if stats["n_series"] == 0:
        return "", stats
    out = "\n".join(lines)
    return out[:max_chars], stats
