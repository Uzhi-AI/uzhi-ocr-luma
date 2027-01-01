"""100% Apache-2.0 ISO-32000 Calibrated Visual-Ruler Overlay & Legend-Context Detector for Charts.

Uses strictly `PdfPageIR` (`pypdfium2` Apache-2.0) + `PIL` (zero `fitz`/PyMuPDF, zero subset routing):
  1. Detects exact monotonically spaced linear Y-axis ticks (vertical bar/line/area/3D charts)
     and linear X-axis value ticks (horizontal bar charts, excluding calendar years) strictly
     from `PdfPageIR.words` inside a chart bounding box.
  2. Overlays subtle calibrated translucent major + midpoint/quarter ruler lines across the
     already-rendered `pypdfium2` chart crop with compact numeric value callouts in a clean
     non-occluding right/top margin strip, eliminating pixel-distance estimation drift for the
     single 0.85B weight on unlabeled charts.
  3. Detects clipped-legend color-placeholder or self-quoting chart JSONs (`needs_legend_expanded_crop`)
     so a pure-vision expanded legend-context crop can recover the real shared legend text.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .pdf_page_ir import PdfPageIR

_TICK_NUM_RE = re.compile(
    r"^\(?[-+\u2212\u2013\u2014]?[$€£¥]?\s*\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*[kKmMbB]?%?\)?$"
    r"|^\(?[-+\u2212\u2013\u2014]?[$€£¥]?\s*\d+(?:\.\d+)?\s*[kKmMbB]?%?\)?$"
)

_GENERIC_COLOR_SERIES = frozenset(
    {
        "red",
        "blue",
        "gray",
        "grey",
        "green",
        "yellow",
        "orange",
        "purple",
        "black",
        "gold",
        "teal",
        "pink",
        "brown",
        "cyan",
        "navy",
        "dark blue",
        "light blue",
        "dark gray",
        "light gray",
        "dark green",
        "light green",
        "dark red",
        "beige",
        "magenta",
        "violet",
        "olive",
        "maroon",
    }
)

_PLACEHOLDER_KEY_RE = re.compile(
    r"^(?:series|line|bar|group|category|item|legend|column|curve|segment|slice|unknown|unlabeled|unnamed)\s*\d*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class LinearAxisCalibration:
    orientation: str  # "y" (vertical axis -> horizontal ruler lines) or "x" (horizontal -> vertical lines)
    tick_coords_norm: tuple[float, ...]  # y_norm [0..1000] for "y", x_norm [0..1000] for "x"
    tick_values: tuple[float, ...]
    axis_anchor_norm: float  # x_norm of Y-axis tick right edge, or y_norm of X-axis tick edge
    is_percent: bool
    step_value: float
    step_norm: float


def _parse_tick_number(tok: str) -> tuple[float | None, bool]:
    s = tok.strip().replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
    neg_paren = s.startswith("(") and s.endswith(")")
    if neg_paren:
        s = s[1:-1].strip()
    is_pct = s.endswith("%")
    if is_pct:
        s = s[:-1].strip()
    mult = 1.0
    if s and s[-1] in ("k", "K"):
        mult = 1e3
        s = s[:-1].strip()
    elif s and s[-1] in ("m", "M"):
        mult = 1e6
        s = s[:-1].strip()
    elif s and s[-1] in ("b", "B"):
        mult = 1e9
        s = s[:-1].strip()
    cleaned = s.replace(",", "").replace("$", "").replace("€", "").replace("£", "").replace("¥", "").strip()
    try:
        v = float(cleaned) * mult
        return (-abs(v) if neg_paren else v), is_pct
    except ValueError:
        return None, False


def _format_tick_value(val: float, is_pct: bool) -> str:
    if abs(val - round(val)) <= 1e-4:
        s = f"{int(round(val)):,}" if abs(val) >= 10000 else str(int(round(val)))
    elif abs(val * 10 - round(val * 10)) <= 1e-3:
        s = f"{val:.1f}"
    else:
        s = f"{val:.2f}"
    return f"{s}%" if is_pct else s


def _longest_linear_tick_run(
    uniq: list[tuple[float, float, float, float, float, bool]],
    *,
    coord_idx: int,
    descending_vals: bool,
    min_ticks: int,
    min_step_norm: float,
) -> list[tuple[float, float, float, float, float, bool]]:
    """Find longest uniformly spaced arithmetic progression of axis ticks in `uniq`."""
    n = len(uniq)
    if n < min_ticks:
        return []

    def _is_valid_seq(seq: list[tuple[float, float, float, float, float, bool]]) -> bool:
        if len(seq) < min_ticks:
            return False
        vals = [c[4] for c in seq]
        cs = [c[coord_idx] for c in seq]
        dv = [vals[i] - vals[i + 1] if descending_vals else vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
        dc = [cs[i + 1] - cs[i] for i in range(len(cs) - 1)]
        span_v = max(1.0, abs(vals[0] - vals[-1]))
        if not (all(d > 0 for d in dv) and (max(dv) - min(dv)) <= 1e-3 * span_v + 1e-5):
            return False
        med_dc = sorted(dc)[len(dc) // 2]
        return med_dc > min_step_norm and all(abs(d - med_dc) <= max(3.5, 0.12 * med_dc) for d in dc)

    if _is_valid_seq(uniq):
        return uniq

    best: list[tuple[float, float, float, float, float, bool]] = []
    for i in range(n):
        for j in range(i + 1, n):
            dv0 = (uniq[i][4] - uniq[j][4]) if descending_vals else (uniq[j][4] - uniq[i][4])
            dc0 = uniq[j][coord_idx] - uniq[i][coord_idx]
            if dv0 <= 0 or dc0 <= min_step_norm:
                continue
            seq = [uniq[i], uniq[j]]
            last_v, last_c = uniq[j][4], uniq[j][coord_idx]
            for k in range(j + 1, n):
                exp_v = (last_v - dv0) if descending_vals else (last_v + dv0)
                exp_c = last_c + dc0
                if abs(uniq[k][4] - exp_v) <= max(1e-4, 1e-3 * abs(dv0)) and abs(uniq[k][coord_idx] - exp_c) <= max(
                    3.5, 0.12 * dc0
                ):
                    seq.append(uniq[k])
                    last_v, last_c = uniq[k][4], uniq[k][coord_idx]
            if len(seq) > len(best) and _is_valid_seq(seq):
                best = seq
    return best


def detect_chart_linear_axes_ir(
    ir: PdfPageIR,
    bbox_norm: list[float] | tuple[float, float, float, float],
    *,
    pad_norm: float = 18.0,
    min_ticks: int = 4,
    allow_dual_y: bool = False,
) -> list[LinearAxisCalibration]:
    """Detect exact linear Y-axis and/or X-axis value ticks inside `bbox_norm` using `PdfPageIR`."""
    if not ir.is_digital_pdf or not ir.words:
        return []
    rx0 = max(0.0, float(bbox_norm[0]) - pad_norm)
    ry0 = max(0.0, float(bbox_norm[1]) - pad_norm)
    rx1 = min(1000.0, float(bbox_norm[2]) + pad_norm)
    ry1 = min(1000.0, float(bbox_norm[3]) + pad_norm)

    # Collect words inside bbox and merge space-separated thousands ("1 000", "2 500")
    raw_words: list[tuple[float, float, float, float, str]] = []
    for w in ir.words:
        wx0, wy0, wx1, wy1 = w.bbox
        cx, cy = 0.5 * (wx0 + wx1), 0.5 * (wy0 + wy1)
        if rx0 <= cx <= rx1 and ry0 <= cy <= ry1:
            t = w.text.strip()
            if t:
                raw_words.append((wx0, wy0, wx1, wy1, t))
    raw_words.sort(key=lambda w: (round(0.5 * (w[1] + w[3]) / 4.0), w[0]))

    merged_words: list[tuple[float, float, float, float, str]] = []
    idx = 0
    while idx < len(raw_words):
        wx0, wy0, wx1, wy1, wt = raw_words[idx]
        if re.match(r"^\(?[-+\u2212\u2013\u2014]?[$€£¥]?\d{1,3}$", wt):
            parts = [wt]
            cur_x1 = wx1
            cur_y0, cur_y1 = wy0, wy1
            cy0 = 0.5 * (wy0 + wy1)
            j = idx + 1
            while j < len(raw_words):
                nx0, ny0, nx1, ny1, nt = raw_words[j]
                ncy = 0.5 * (ny0 + ny1)
                gap = nx0 - cur_x1
                font_h = max(5.0, cur_y1 - cur_y0)
                if abs(ncy - cy0) <= 4.0 and 0.0 <= gap <= min(7.0, 0.42 * font_h) and re.match(r"^\d{3}[kKmMbB]?%?\)?$", nt):
                    parts.append(nt)
                    cur_x1 = nx1
                    cur_y0 = min(cur_y0, ny0)
                    cur_y1 = max(cur_y1, ny1)
                    j += 1
                    if not nt.isdigit():
                        break
                else:
                    break
            if len(parts) >= 2:
                merged_words.append((wx0, cur_y0, cur_x1, cur_y1, ",".join(parts)))
                idx = j
                continue
        merged_words.append((wx0, wy0, wx1, wy1, wt))
        idx += 1

    nums: list[tuple[float, float, float, float, float, bool]] = []
    for wx0, wy0, wx1, wy1, wt in merged_words:
        cx, cy = 0.5 * (wx0 + wx1), 0.5 * (wy0 + wy1)
        if _TICK_NUM_RE.match(wt):
            val, is_pct = _parse_tick_number(wt)
            if val is not None:
                nums.append((wx0, wx1, cx, cy, val, is_pct))

    axes: list[LinearAxisCalibration] = []

    # 1. Vertical Y-axis ticks (aligned on right edge x1, left edge x0, or center cx)
    y_candidates: list[tuple[int, LinearAxisCalibration]] = []
    for ci_x in (1, 0, 2):
        for item in nums:
            col = [n for n in nums if abs(n[ci_x] - item[ci_x]) <= 8.5]
            if len(col) < min_ticks:
                continue
            col.sort(key=lambda t: t[3])
            uniq: list[tuple[float, float, float, float, float, bool]] = []
            for c in col:
                if not uniq or abs(c[3] - uniq[-1][3]) > 5.0:
                    uniq.append(c)
            run = _longest_linear_tick_run(
                uniq, coord_idx=3, descending_vals=True, min_ticks=min_ticks, min_step_norm=7.5
            )
            if not run:
                continue
            vals = [c[4] for c in run]
            ys = [c[3] for c in run]
            dy = [ys[i + 1] - ys[i] for i in range(len(ys) - 1)]
            med_dy = sorted(dy)[len(dy) // 2]
            is_pct = sum(1 for c in run if c[5]) >= len(run) // 2
            anchor = sum(c[1] for c in run) / float(len(run))
            cal = LinearAxisCalibration(
                orientation="y",
                tick_coords_norm=tuple(ys),
                tick_values=tuple(vals),
                axis_anchor_norm=anchor,
                is_percent=is_pct,
                step_value=vals[0] - vals[1],
                step_norm=med_dy,
            )
            y_candidates.append((len(run), cal))

    if y_candidates:
        y_candidates.sort(key=lambda t: (-t[0], t[1].axis_anchor_norm))
        best_y = y_candidates[0][1]
        axes.append(best_y)
        if allow_dual_y:
            for _sc, cal in y_candidates[1:]:
                if abs(cal.axis_anchor_norm - best_y.axis_anchor_norm) >= 65.0:
                    axes.append(cal)
                    break

    # 2. Horizontal X-axis value ticks (excluding calendar year axes)
    best_x: LinearAxisCalibration | None = None
    best_x_score = 0
    for item in nums:
        row = [n for n in nums if abs(n[3] - item[3]) <= 6.0]
        if len(row) < min_ticks:
            continue
        row.sort(key=lambda t: t[2])
        uniq = []
        for c in row:
            if not uniq or abs(c[2] - uniq[-1][2]) > 8.0:
                uniq.append(c)
        run = _longest_linear_tick_run(
            uniq, coord_idx=2, descending_vals=False, min_ticks=min_ticks, min_step_norm=10.0
        )
        if not run:
            continue
        vals = [c[4] for c in run]
        xs = [c[2] for c in run]
        if all(1900 <= v <= 2050 and abs(v - round(v)) < 1e-4 for v in vals):
            continue
        dx = [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]
        med_dx = sorted(dx)[len(dx) // 2]
        if len(run) > best_x_score:
            best_x_score = len(run)
            is_pct = sum(1 for c in run if c[5]) >= len(run) // 2
            anchor = sum(c[3] for c in run) / float(len(run))
            best_x = LinearAxisCalibration(
                orientation="x",
                tick_coords_norm=tuple(xs),
                tick_values=tuple(vals),
                axis_anchor_norm=anchor,
                is_percent=is_pct,
                step_value=vals[1] - vals[0],
                step_norm=med_dx,
            )
    if (not axes or allow_dual_y) and best_x is not None:
        axes.append(best_x)

    return axes


def _load_small_font(px: int) -> Any:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, px)
    return ImageFont.load_default()


def overlay_calibrated_ruler_on_crop(
    crop_img: Image.Image,
    ir: PdfPageIR,
    bbox_norm: tuple[float, float, float, float],
    *,
    pad_frac: float = 0.014,
) -> tuple[Image.Image | None, list[LinearAxisCalibration]]:
    """Overlay subtle calibrated translucent ruler lines onto a `render_pdf_crop_rgb` crop.

    Matches `render_pdf_crop_rgb`'s exact crop window `(cx0, cy0, cx1, cy1)` in normalized
    `[0, 1000)` space — zero extra PDF rendering, zero PyMuPDF dependency.
    """
    axes = detect_chart_linear_axes_ir(ir, bbox_norm)
    if not axes:
        return None, []

    x0, y0, x1, y1 = bbox_norm
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)
    px = max(8.0, bw * pad_frac)
    py = max(8.0, bh * pad_frac)
    cx0 = max(0.0, min(1000.0, x0 - px))
    cy0 = max(0.0, min(1000.0, y0 - py))
    cx1 = max(0.0, min(1000.0, x1 + px))
    cy1 = max(0.0, min(1000.0, y1 + py))
    span_x = max(1e-3, cx1 - cx0)
    span_y = max(1e-3, cy1 - cy0)

    cw, ch = crop_img.size
    if cw < 48 or ch < 48:
        return None, []

    def _nx(v: float) -> int:
        return int(round(((v - cx0) / span_x) * cw))

    def _ny(v: float) -> int:
        return int(round(((v - cy0) / span_y) * ch))

    axis = axes[0]
    font_sz = max(11, min(15, int(round(ch / 65.0))))
    font = _load_small_font(font_sz)
    crop_rgba = crop_img.convert("RGBA")

    if axis.orientation == "y":
        label_strip_w = 56
        canvas = Image.new("RGBA", (cw + label_strip_w, ch), (255, 255, 255, 255))
        canvas.paste(crop_rgba, (0, 0))
        overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        plot_x0 = max(4, min(cw - 20, _nx(axis.axis_anchor_norm) + 4))
        plot_x1 = cw - 2

        for i in range(len(axis.tick_coords_norm)):
            yc = _ny(axis.tick_coords_norm[i])
            if 0 <= yc < ch:
                draw.line([(plot_x0, yc), (plot_x1, yc)], fill=(30, 90, 175, 95), width=1)
                lbl = _format_tick_value(axis.tick_values[i], axis.is_percent)
                draw.text((cw + 4, max(0, yc - font_sz // 2 - 1)), lbl, fill=(20, 60, 130, 235), font=font)

            if i + 1 < len(axis.tick_coords_norm):
                ya, yb = axis.tick_coords_norm[i], axis.tick_coords_norm[i + 1]
                va, vb = axis.tick_values[i], axis.tick_values[i + 1]
                for frac, alpha, show_lbl in ((0.50, 75, True), (0.25, 42, False), (0.75, 42, False)):
                    ysub = _ny(ya + frac * (yb - ya))
                    if not (0 <= ysub < ch):
                        continue
                    for xx in range(plot_x0, plot_x1, 8):
                        draw.line([(xx, ysub), (min(plot_x1, xx + 3), ysub)], fill=(45, 110, 185, alpha), width=1)
                    if show_lbl and abs(_ny(yb) - _ny(ya)) >= font_sz * 1.9:
                        lbl = _format_tick_value(va + frac * (vb - va), axis.is_percent)
                        draw.text((cw + 4, max(0, ysub - font_sz // 2 - 1)), lbl, fill=(85, 110, 145, 220), font=font)

        return Image.alpha_composite(canvas, overlay).convert("RGB"), axes

    # Horizontal bar chart (X-axis value ticks -> vertical ruler lines + top label strip)
    label_strip_h = font_sz + 10
    canvas = Image.new("RGBA", (cw, ch + label_strip_h), (255, 255, 255, 255))
    canvas.paste(crop_rgba, (0, label_strip_h))
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    plot_y0 = label_strip_h + 2
    plot_y1 = max(plot_y0 + 20, min(ch + label_strip_h - 4, _ny(axis.axis_anchor_norm) + label_strip_h - 6))
    if plot_y1 - plot_y0 < ch * 0.35:
        plot_y1 = ch + label_strip_h - 4

    for i in range(len(axis.tick_coords_norm)):
        xc = _nx(axis.tick_coords_norm[i])
        if 0 <= xc < cw:
            draw.line([(xc, plot_y0), (xc, plot_y1)], fill=(30, 90, 175, 95), width=1)
            lbl = _format_tick_value(axis.tick_values[i], axis.is_percent)
            tw = draw.textbbox((0, 0), lbl, font=font)[2]
            draw.text((max(2, min(cw - tw - 2, xc - tw // 2)), 3), lbl, fill=(20, 60, 130, 235), font=font)

        if i + 1 < len(axis.tick_coords_norm):
            xa, xb = axis.tick_coords_norm[i], axis.tick_coords_norm[i + 1]
            va, vb = axis.tick_values[i], axis.tick_values[i + 1]
            xsub = _nx(0.5 * (xa + xb))
            if 0 <= xsub < cw:
                for yy in range(plot_y0, plot_y1, 8):
                    draw.line([(xsub, yy), (xsub, min(plot_y1, yy + 3))], fill=(45, 110, 185, 75), width=1)
                if abs(_nx(xb) - _nx(xa)) >= 44:
                    lbl = _format_tick_value(0.5 * (va + vb), axis.is_percent)
                    tw = draw.textbbox((0, 0), lbl, font=font)[2]
                    draw.text((max(2, min(cw - tw - 2, xsub - tw // 2)), 3), lbl, fill=(85, 110, 145, 220), font=font)

    return Image.alpha_composite(canvas, overlay).convert("RGB"), axes


def needs_legend_expanded_crop(chart_obj: dict[str, Any] | None, raw_text: str = "") -> bool:
    """Return True if a chart JSON uses color/placeholder series, empty values, self-quoting keys, or long loops."""
    if raw_text and len(raw_text) > 8000:
        return True
    if not isinstance(chart_obj, dict):
        if not raw_text:
            return False
        try:
            chart_obj = json.loads(raw_text)
        except Exception:
            return True
    if not isinstance(chart_obj, dict):
        return True
    vals = chart_obj.get("values") or chart_obj.get("panels")
    if not isinstance(vals, dict) or not vals:
        return True
    all_keys: set[str] = set()
    sq_cnt = 0
    tot_cnt = 0

    def _walk(d: Any) -> None:
        nonlocal sq_cnt, tot_cnt
        if not isinstance(d, dict):
            return
        for k, v in d.items():
            all_keys.add(str(k).strip().lower())
            if isinstance(v, dict):
                _walk(v)
            else:
                tot_cnt += 1
                ks = str(k).strip().lstrip("$€£").rstrip("%")
                vs = str(v).strip().lstrip("$€£").rstrip("%")
                if ks == vs and any(c.isdigit() for c in ks):
                    sq_cnt += 1

    _walk(vals)
    if tot_cnt == 0:
        return True
    if len(all_keys & _GENERIC_COLOR_SERIES) >= 2:
        return True
    if any(_PLACEHOLDER_KEY_RE.match(k) for k in all_keys):
        return True
    if tot_cnt >= 3 and sq_cnt >= 3 and sq_cnt / float(tot_cnt) >= 0.6:
        return True
    return False


def _raster_ink_row_bands(gray: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int, float]]:
    """Find contiguous horizontal ink bands inside pixel box `[x0:x1, y0:y1]` returning `(top, bot, y_center)`."""
    h, w = gray.shape
    px0 = max(0, min(w - 1, x0))
    py0 = max(0, min(h - 1, y0))
    px1 = max(px0 + 1, min(w, x1))
    py1 = max(py0 + 1, min(h, y1))
    sub = gray[py0:py1, px0:px1] < 215.0
    row_has = sub.sum(axis=1) >= 2
    bands: list[tuple[int, int, float]] = []
    i, n_r = 0, len(row_has)
    while i < n_r:
        if row_has[i]:
            j = i
            while j < n_r and (row_has[j] or (j + 1 < n_r and row_has[j + 1])):
                j += 1
            if j - i >= 3:
                bands.append((py0 + i, py0 + j - 1, py0 + 0.5 * (i + j - 1)))
            i = j
        else:
            i += 1
    return bands


def overlay_self_calibrated_ruler_on_crop(
    crop_img: Image.Image,
    strip_regions: list[dict[str, Any]],
    *,
    strip_frac: float = 0.26,
    min_ticks: int = 4,
) -> tuple[Image.Image | None, LinearAxisCalibration | None]:
    """100% pure-vision Self-Ruler TTC: calibrate a linear Y-axis strictly from the VLM's own
    OCR boxes on the left strip + sub-pixel raster ink centroids (ZERO PDF text/vector read!).
    """
    cw, ch = crop_img.size
    if cw < 180 or ch < 140 or not strip_regions:
        return None, None
    gray = np.asarray(crop_img.convert("L"), dtype=np.float32)

    # Collect (x0_norm, x1_norm, cx_norm, cy_norm, val, is_pct) in full-crop [0..1000] coordinates
    nums: list[tuple[float, float, float, float, float, bool]] = []
    for reg in strip_regions:
        bb = reg.get("bbox")
        if not isinstance(bb, (list, tuple)) or len(bb) != 4:
            continue
        sx0, sy0, sx1, sy1 = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
        # Map strip [0..1000] X coordinates into full-crop [0..1000]
        cx0 = max(0.0, min(1000.0, sx0 * strip_frac))
        cx1 = max(cx0 + 1.0, min(1000.0, sx1 * strip_frac))
        cy0 = max(0.0, min(1000.0, sy0))
        cy1 = max(cy0 + 1.0, min(1000.0, sy1))
        raw_txt = str(reg.get("content") or "").strip()
        if not raw_txt:
            continue
        lines = [ln.strip() for ln in raw_txt.splitlines() if ln.strip()]
        parsed_lines: list[tuple[float, bool]] = []
        for ln in lines:
            tok = ln.replace(" ", "") if re.match(r"^\d{1,3}(?:\s+\d{3})+$", ln) else ln
            if _TICK_NUM_RE.match(tok):
                v, is_p = _parse_tick_number(tok)
                if v is not None:
                    parsed_lines.append((v, is_p))
        if not parsed_lines:
            continue

        px0, py0 = int(round(cx0 / 1000.0 * cw)), int(round(cy0 / 1000.0 * ch))
        px1, py1 = int(round(cx1 / 1000.0 * cw)), int(round(cy1 / 1000.0 * ch))
        bands = _raster_ink_row_bands(gray, max(0, px0 - 4), max(0, py0 - 4), min(cw, px1 + 4), min(ch, py1 + 4))

        if len(parsed_lines) == 1:
            v, is_p = parsed_lines[0]
            if len(bands) == 1:
                cy_norm = bands[0][2] / float(ch) * 1000.0
            else:
                cy_norm = 0.5 * (cy0 + cy1)
            nums.append((cx0, cx1, 0.5 * (cx0 + cx1), cy_norm, v, is_p))
        else:
            k = len(parsed_lines)
            if len(bands) == k:
                for (v, is_p), b in zip(parsed_lines, bands, strict=True):
                    cy_norm = b[2] / float(ch) * 1000.0
                    nums.append((cx0, cx1, 0.5 * (cx0 + cx1), cy_norm, v, is_p))
            elif len(bands) >= 2:
                y_top = bands[0][2] / float(ch) * 1000.0
                y_bot = bands[-1][2] / float(ch) * 1000.0
                for idx_l, (v, is_p) in enumerate(parsed_lines):
                    frac = idx_l / float(max(1, k - 1))
                    nums.append((cx0, cx1, 0.5 * (cx0 + cx1), y_top + frac * (y_bot - y_top), v, is_p))

    if len(nums) < min_ticks:
        return None, None

    best_cal: LinearAxisCalibration | None = None
    best_len = 0
    for ci_x in (1, 0, 2):
        for item in nums:
            col = [n for n in nums if abs(n[ci_x] - item[ci_x]) <= 45.0]
            if len(col) < min_ticks:
                continue
            col.sort(key=lambda t: t[3])
            uniq: list[tuple[float, float, float, float, float, bool]] = []
            for c in col:
                if not uniq or abs(c[3] - uniq[-1][3]) > 15.0:
                    uniq.append(c)
            run = _longest_linear_tick_run(
                uniq, coord_idx=3, descending_vals=True, min_ticks=min_ticks, min_step_norm=35.0
            )
            if len(run) > best_len:
                vals = [c[4] for c in run]
                ys = [c[3] for c in run]
                dy = [ys[i + 1] - ys[i] for i in range(len(ys) - 1)]
                med_dy = sorted(dy)[len(dy) // 2]
                is_pct = sum(1 for c in run if c[5]) >= len(run) // 2
                anchor = max(c[1] for c in run)
                best_len = len(run)
                best_cal = LinearAxisCalibration(
                    orientation="y",
                    tick_coords_norm=tuple(ys),
                    tick_values=tuple(vals),
                    axis_anchor_norm=anchor,
                    is_percent=is_pct,
                    step_value=vals[0] - vals[1],
                    step_norm=med_dy,
                )

    if best_cal is None:
        return None, None

    font_sz = max(11, min(15, int(round(ch / 65.0))))
    font = _load_small_font(font_sz)
    crop_rgba = crop_img.convert("RGBA")
    label_strip_w = 56
    canvas = Image.new("RGBA", (cw + label_strip_w, ch), (255, 255, 255, 255))
    canvas.paste(crop_rgba, (0, 0))
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    plot_x0 = max(4, min(cw - 24, int(round((best_cal.axis_anchor_norm / 1000.0) * cw)) + 6))
    plot_x1 = cw - 2

    def _ny(v: float) -> int:
        return int(round((v / 1000.0) * ch))

    for i in range(len(best_cal.tick_coords_norm)):
        yc = _ny(best_cal.tick_coords_norm[i])
        if 0 <= yc < ch:
            draw.line([(plot_x0, yc), (plot_x1, yc)], fill=(30, 90, 175, 95), width=1)
            lbl = _format_tick_value(best_cal.tick_values[i], best_cal.is_percent)
            draw.text((cw + 4, max(0, yc - font_sz // 2 - 1)), lbl, fill=(20, 60, 130, 235), font=font)
        if i + 1 < len(best_cal.tick_coords_norm):
            ya, yb = best_cal.tick_coords_norm[i], best_cal.tick_coords_norm[i + 1]
            va, vb = best_cal.tick_values[i], best_cal.tick_values[i + 1]
            for frac, alpha, show_lbl in ((0.50, 75, True), (0.25, 42, False), (0.75, 42, False)):
                ysub = _ny(ya + frac * (yb - ya))
                if not (0 <= ysub < ch):
                    continue
                for xx in range(plot_x0, plot_x1, 8):
                    draw.line([(xx, ysub), (min(plot_x1, xx + 3), ysub)], fill=(45, 110, 185, alpha), width=1)
                if show_lbl and abs(_ny(yb) - _ny(ya)) >= font_sz * 1.9:
                    lbl = _format_tick_value(va + frac * (vb - va), best_cal.is_percent)
                    draw.text((cw + 4, max(0, ysub - font_sz // 2 - 1)), lbl, fill=(85, 110, 145, 220), font=font)

    return Image.alpha_composite(canvas, overlay).convert("RGB"), best_cal


_TICK_TOKEN_EXTRACT_RE = re.compile(r"[−–\-+]?[$£€¥]?\s*\d+(?:,\d{3})*(?:\.\d+)?%?")


def parse_arithmetic_tick_sequence(
    raw_text: str,
    *,
    descending: bool = True,
    min_ticks: int = 4,
    reject_year_axis: bool = False,
) -> list[tuple[float, bool]]:
    """Extract the longest strictly monotonic equal-step tick progression from raw VLM tick OCR text."""
    vals: list[tuple[float, bool]] = []
    for tok in _TICK_TOKEN_EXTRACT_RE.findall(raw_text or ""):
        t2 = tok.replace(" ", "")
        if _TICK_NUM_RE.match(t2):
            v, is_p = _parse_tick_number(t2)
            if v is not None:
                vals.append((v, is_p))
    if len(vals) < min_ticks:
        return []
    best: list[tuple[float, bool]] = []
    n = len(vals)
    for i in range(n):
        for j in range(i + 1, n):
            step = (vals[i][0] - vals[j][0]) if descending else (vals[j][0] - vals[i][0])
            if step <= 1e-9:
                continue
            seq = [vals[i], vals[j]]
            cur = vals[j][0]
            tol = max(1e-4, 0.015 * step)
            for k in range(j + 1, n):
                diff = (cur - vals[k][0]) if descending else (vals[k][0] - cur)
                if abs(diff - step) <= tol:
                    seq.append(vals[k])
                    cur = vals[k][0]
            if len(seq) > len(best):
                best = seq
    if len(best) < min_ticks:
        return []
    if reject_year_axis:
        min_v = min(v for v, _ in best)
        if min_v >= 1900.0 and not any(is_p for _, is_p in best):
            return []
    return best


def _locate_equally_spaced_tick_bands(
    strip_rgb: np.ndarray,
    k_ticks: int,
    *,
    is_x_axis: bool = False,
) -> tuple[list[float], float] | None:
    """Pure-vision neutral-ink comb-filter locating K equally-spaced tick centroids to sub-pixel precision.

    When `is_x_axis=True`, transposes the bottom strip so X-coordinates become the primary scan axis.
    Returns `(coords_px, plot_anchor_px)` in the strip's coordinate system, or `None`.
    """
    if k_ticks < 4:
        return None
    work = np.transpose(strip_rgb, (1, 0, 2)) if is_x_axis else strip_rgb
    h_scan, w_perp = work.shape[:2]
    if h_scan < 120 or w_perp < 24:
        return None

    border_px = np.concatenate([work[0, :], work[-1, :], work[:, 0]], axis=0).astype(np.int16)
    bg = np.median(border_px, axis=0)
    work_i16 = work.astype(np.int16)
    diff = np.max(np.abs(work_i16 - bg[None, None, :]), axis=2)
    sat = work_i16.max(axis=2) - work_i16.min(axis=2)
    ink = (diff > 28) & (sat < 60)

    h_lim = max(35, int(0.32 * w_perp))
    v_lim = max(35, int(0.10 * h_scan))
    ink_clean = ink.copy()
    for y in range(h_scan):
        row = ink[y]
        if int(row.sum()) > h_lim:
            d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
            for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0], strict=True):
                if (e - s) > h_lim:
                    ink_clean[y, s:e] = False
    for x in range(w_perp):
        col = ink[:, x]
        if int(col.sum()) > v_lim:
            d = np.diff(np.concatenate(([0], col.astype(np.int8), [0])))
            for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0], strict=True):
                if (e - s) > v_lim:
                    ink_clean[s:e, x] = False

    max_band_thick = max(90, int(0.085 * h_scan)) if is_x_axis else max(48, int(0.055 * h_scan))
    max_h_spread = 2.8 if is_x_axis else 0.65
    max_res = 4.0 if is_x_axis else 3.0
    min_span = 0.25 * h_scan
    best_fit: tuple[float, list[float], float] | None = None

    win_ws = sorted({max(24, int(w_perp * f)) for f in (0.28, 0.42, 0.60, 0.85, 1.0)})
    for ww in win_ws:
        step_x = max(12, ww // 3)
        for xa in range(0, max(1, w_perp - ww + 1), step_x):
            xb = min(w_perp, xa + ww)
            sub = ink_clean[:, xa:xb]
            row_cnt = sub.sum(axis=1)
            bands: list[tuple[float, int, int, int]] = []
            in_b, b0 = False, 0
            for y in range(h_scan):
                on = int(row_cnt[y]) >= 2
                if on and not in_b:
                    in_b = True
                    b0 = y
                elif (not on) and in_b:
                    in_b = False
                    bh = y - b0
                    if 5 <= bh <= max_band_thick:
                        patch = sub[b0:y, :]
                        w_y = patch.sum(axis=1).astype(np.float64)
                        cy = b0 + float((np.arange(patch.shape[0]) * w_y).sum() / max(1.0, float(w_y.sum())))
                        xs = np.where(patch.any(axis=0))[0]
                        if xs.size:
                            bands.append((cy, bh, xa + int(xs[0]), xa + int(xs[-1])))
            if len(bands) < k_ticks:
                continue
            cys = np.array([b[0] for b in bands], dtype=np.float64)
            n_b = len(bands)
            for i0 in range(n_b - k_ticks + 1):
                for i_last in range(i0 + k_ticks - 1, n_b):
                    span = float(cys[i_last] - cys[i0])
                    if span < min_span:
                        continue
                    step = span / float(k_ticks - 1)
                    if step < 18.0:
                        continue
                    picked: list[int] = []
                    for m in range(k_ticks):
                        exp_c = float(cys[i0]) + m * step
                        idx = int(np.argmin(np.abs(cys - exp_c)))
                        if abs(float(cys[idx]) - exp_c) > max(4.5, 0.065 * step):
                            picked = []
                            break
                        if picked and idx <= picked[-1]:
                            picked = []
                            break
                        picked.append(idx)
                    if len(picked) != k_ticks:
                        continue
                    xrs = [bands[p][3] for p in picked]
                    xls = [bands[p][2] for p in picked]
                    align_std = min(float(np.std(xrs)), float(np.std(xls)))
                    hs = [bands[p][1] for p in picked]
                    h_med = max(1.0, float(np.median(hs)))
                    h_spread = (max(hs) - min(hs)) / h_med
                    if h_med < 7.0 or align_std > 12.0 or h_spread > max_h_spread:
                        continue
                    ys_p = np.array([bands[p][0] for p in picked], dtype=np.float64)
                    ms = np.arange(k_ticks, dtype=np.float64)
                    slope, intercept = np.polyfit(ms, ys_p, 1)
                    res = float(np.max(np.abs(ys_p - (intercept + slope * ms))))
                    if res > max_res:
                        continue
                    sc = res + 0.15 * align_std - 0.002 * span
                    anchor_px = float(min(xls) if is_x_axis else max(xrs))
                    if best_fit is None or sc < best_fit[0]:
                        best_fit = (sc, [float(intercept + slope * m) for m in range(k_ticks)], anchor_px)

    if best_fit is None:
        return None
    return best_fit[1], best_fit[2]


def overlay_self_calibrated_ruler_from_ticks(
    crop_img: Image.Image,
    tick_text: str,
    *,
    orientation: str = "y",
    min_ticks: int = 4,
) -> tuple[Image.Image | None, LinearAxisCalibration | None]:
    """V3.2.10 Self-Ruler 2.0 (100% pure vision, ZERO PDF reads): calibrates linear Y or X axis from
    direct VLM tick-value OCR + sub-pixel neutral-ink comb-filter localization, then renders translucent
    major/half/quarter gridlines and outer-margin numeric callouts."""
    cw, ch = crop_img.size
    if cw < 180 or ch < 140 or not tick_text:
        return None, None
    is_x = orientation == "x"
    seq = parse_arithmetic_tick_sequence(
        tick_text, descending=(not is_x), min_ticks=min_ticks, reject_year_axis=is_x
    )
    if not seq:
        return None, None

    vals = [v for v, _ in seq]
    is_pct = sum(1 for _, p in seq if p) >= len(seq) // 2
    crop_rgb = np.asarray(crop_img.convert("RGB"), dtype=np.uint8)

    if not is_x:
        sw = max(80, int(round(cw * 0.18)))
        loc = _locate_equally_spaced_tick_bands(crop_rgb[:, :sw, :], len(seq), is_x_axis=False)
        if loc is None:
            return None, None
        ys_px, x_anchor_px = loc
        ys_norm = tuple(y / float(ch) * 1000.0 for y in ys_px)
        cal = LinearAxisCalibration(
            orientation="y",
            tick_coords_norm=ys_norm,
            tick_values=tuple(vals),
            axis_anchor_norm=x_anchor_px / float(cw) * 1000.0,
            is_percent=is_pct,
            step_value=vals[0] - vals[1],
            step_norm=(ys_norm[-1] - ys_norm[0]) / float(len(seq) - 1),
        )
        font_sz = max(11, min(15, int(round(ch / 65.0))))
        font = _load_small_font(font_sz)
        label_strip_w = 56
        canvas = Image.new("RGBA", (cw + label_strip_w, ch), (255, 255, 255, 255))
        canvas.paste(crop_img.convert("RGBA"), (0, 0))
        overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        plot_x0 = max(4, min(cw - 24, int(round(x_anchor_px)) + 6))
        plot_x1 = cw - 2
        for i, yc_f in enumerate(ys_px):
            yc = int(round(yc_f))
            if 0 <= yc < ch:
                draw.line([(plot_x0, yc), (plot_x1, yc)], fill=(30, 90, 175, 95), width=1)
                lbl = _format_tick_value(vals[i], is_pct)
                draw.text((cw + 4, max(0, yc - font_sz // 2 - 1)), lbl, fill=(20, 60, 130, 235), font=font)
            if i + 1 < len(ys_px):
                ya, yb = ys_px[i], ys_px[i + 1]
                va, vb = vals[i], vals[i + 1]
                for frac, alpha, show_lbl in ((0.50, 75, True), (0.25, 42, False), (0.75, 42, False)):
                    ysub = int(round(ya + frac * (yb - ya)))
                    if not (0 <= ysub < ch):
                        continue
                    for xx in range(plot_x0, plot_x1, 8):
                        draw.line([(xx, ysub), (min(plot_x1, xx + 3), ysub)], fill=(45, 110, 185, alpha), width=1)
                    if show_lbl and abs(yb - ya) >= font_sz * 1.9:
                        lbl = _format_tick_value(va + frac * (vb - va), is_pct)
                        draw.text((cw + 4, max(0, ysub - font_sz // 2 - 1)), lbl, fill=(85, 110, 145, 220), font=font)
        return Image.alpha_composite(canvas, overlay).convert("RGB"), cal

    # Horizontal X-axis Self-Ruler 2.0 (bottom 24% strip -> vertical translucent gridlines + top callouts)
    sh = max(72, int(round(ch * 0.24)))
    y_strip_top = max(0, ch - sh)
    loc = _locate_equally_spaced_tick_bands(crop_rgb[y_strip_top:ch, :, :], len(seq), is_x_axis=True)
    if loc is None:
        return None, None
    xs_px, y_anchor_rel = loc
    y_anchor_px = y_strip_top + y_anchor_rel
    xs_norm = tuple(x / float(cw) * 1000.0 for x in xs_px)
    cal = LinearAxisCalibration(
        orientation="x",
        tick_coords_norm=xs_norm,
        tick_values=tuple(vals),
        axis_anchor_norm=y_anchor_px / float(ch) * 1000.0,
        is_percent=is_pct,
        step_value=vals[1] - vals[0],
        step_norm=(xs_norm[-1] - xs_norm[0]) / float(len(seq) - 1),
    )
    font_sz = max(11, min(14, int(round(cw / 120.0))))
    font = _load_small_font(font_sz)
    label_strip_h = font_sz + 12
    canvas = Image.new("RGBA", (cw, ch + label_strip_h), (255, 255, 255, 255))
    canvas.paste(crop_img.convert("RGBA"), (0, label_strip_h))
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    plot_y0 = label_strip_h + 2
    plot_y1 = max(plot_y0 + 20, min(ch + label_strip_h - 4, label_strip_h + int(round(y_anchor_px)) - 4))
    for i, xc_f in enumerate(xs_px):
        xc = int(round(xc_f))
        if 0 <= xc < cw:
            draw.line([(xc, plot_y0), (xc, plot_y1)], fill=(30, 90, 175, 95), width=1)
            lbl = _format_tick_value(vals[i], is_pct)
            draw.text((max(0, min(cw - 36, xc - 10)), 4), lbl, fill=(20, 60, 130, 235), font=font)
        if i + 1 < len(xs_px):
            xa, xb = xs_px[i], xs_px[i + 1]
            va, vb = vals[i], vals[i + 1]
            for frac, alpha, show_lbl in ((0.50, 75, True), (0.25, 42, False), (0.75, 42, False)):
                xsub = int(round(xa + frac * (xb - xa)))
                if not (0 <= xsub < cw):
                    continue
                for yy in range(plot_y0, plot_y1, 8):
                    draw.line([(xsub, yy), (xsub, min(plot_y1, yy + 3))], fill=(45, 110, 185, alpha), width=1)
                if show_lbl and abs(xb - xa) >= font_sz * 3.8:
                    lbl = _format_tick_value(va + frac * (vb - va), is_pct)
                    draw.text((max(0, min(cw - 36, xsub - 10)), 4), lbl, fill=(85, 110, 145, 220), font=font)
    return Image.alpha_composite(canvas, overlay).convert("RGB"), cal
