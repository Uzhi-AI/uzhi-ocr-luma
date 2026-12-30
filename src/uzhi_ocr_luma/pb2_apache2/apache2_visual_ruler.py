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
