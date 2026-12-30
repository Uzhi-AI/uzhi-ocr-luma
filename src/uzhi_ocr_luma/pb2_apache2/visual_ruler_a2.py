"""100% Apache-2.0 Calibrated Visual-Ruler Chart Overlay & Legend-Expansion Guard (`pypdfium2` + `Pillow`).

Zero PyMuPDF/fitz, zero subset routing, zero external models.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .pdf_page_ir import PdfPageIR, render_pdf_crop_rgb

_GENERIC_COLOR_KEY_RE = re.compile(
    r"^(?:(?:light|dark|bright|pale|deep|medium|soft|muted)\s+)?"
    r"(?:red|blue|green|orange|yellow|purple|violet|pink|brown|black|white|gray|grey|cyan|magenta|teal|navy|maroon|olive|lime|aqua|silver|gold|beige|indigo|turquoise)"
    r"(?:\s+(?:bar|bars|line|lines|series|curve|area|column|columns|dot|dots|marker|markers|segment|slice))?$",
    re.IGNORECASE,
)
_PLACEHOLDER_KEY_RE = re.compile(
    r"^(?:series|line|bar|group|category|item|legend|column|curve|segment|slice|unknown|unlabeled|unnamed)\s*\d*$",
    re.IGNORECASE,
)


def _load_font(px: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, px)
            except Exception:
                pass
    return ImageFont.load_default()


def _fmt_tick(val: float, is_pct: bool) -> str:
    if abs(val) < 1e-9:
        s = "0"
    elif abs(val - round(val)) < 1e-4:
        s = f"{int(round(val))}"
    elif abs(val) >= 100:
        s = f"{val:.1f}".rstrip("0").rstrip(".")
    else:
        s = f"{val:.2f}".rstrip("0").rstrip(".")
    return f"{s}%" if is_pct else s


def render_calibrated_ruler_crop_a2(
    pdf_path: Path,
    page_ir: PdfPageIR | None,
    bbox_norm: tuple[float, float, float, float],
    *,
    page_index: int = 0,
    dpi: float = 400.0,
    pad_frac: float = 0.04,
) -> Image.Image | None:
    """Render 100% Apache-2.0 chart crop with translucent calibrated axis ruler lines + callouts."""
    if page_ir is None or not page_ir.is_digital_pdf or pdf_path.suffix.lower() != ".pdf":
        return None
    from .vector_chart_engine import _detect_dual_axes_norm
    y_left, y_right, x_axis = _detect_dual_axes_norm(page_ir.words, page_ir, bbox_norm)
    # Strict dual-Y-axis guard: NEVER draw a single-axis ruler on a dual-Y chart (prevents axis confusion!)
    if y_left is not None and y_right is not None:
        return None
    y_ax = y_left if y_left is not None else y_right
    if y_ax is None and x_axis is None:
        return None
    # Skip ruler if the chart interior already has >= 6 printed numeric data labels (VLM reads printed labels directly!)
    rx0, ry0, rx1, ry1 = bbox_norm
    interior_num = 0
    for w in page_ir.words:
        wb = w.ink_bbox if w.ink_bbox is not None else w.bbox
        cx, cy = 0.5 * (wb[0] + wb[2]), 0.5 * (wb[1] + wb[3])
        if (rx0 + 0.14 * (rx1 - rx0)) <= cx <= (rx1 - 0.10 * (rx1 - rx0)) and (ry0 + 0.10 * (ry1 - ry0)) <= cy <= (ry1 - 0.16 * (ry1 - ry0)):
            t = w.text.strip().replace(",", "").replace("%", "").lstrip("$€£¥+-−–")
            if t and all(ch.isdigit() or ch == "." for ch in t) and any(ch.isdigit() for ch in t):
                interior_num += 1
    if interior_num >= 6:
        return None

    x0, y0, x1, y1 = bbox_norm
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    px0 = max(0.0, x0 - bw * pad_frac)
    py0 = max(0.0, y0 - bh * pad_frac)
    px1 = min(1000.0, x1 + bw * pad_frac)
    py1 = min(1000.0, y1 + bh * pad_frac)

    crop = render_pdf_crop_rgb(pdf_path, bbox_norm, page_index=page_index, dpi=dpi, pad_frac=pad_frac)
    cw, ch = crop.size
    if cw < 120 or ch < 80:
        crop.close()
        return None

    scale_x = cw / max(1e-6, px1 - px0)
    scale_y = ch / max(1e-6, py1 - py0)
    font_sz = max(11, min(18, int(min(cw, ch) * 0.022)))
    font = _load_font(font_sz)

    # Vertical value axis (bars, lines, area charts)
    if y_ax is not None and not y_ax.is_log10 and len(y_ax.tick_coords) >= 3:
        ticks = sorted(zip(y_ax.tick_coords, y_ax.tick_vals, strict=True), key=lambda t: t[0])
        is_pct = bool(y_ax.is_percent)
        strip_w = max(56, font_sz * 5)
        canvas = Image.new("RGBA", (cw + strip_w, ch), (255, 255, 255, 255))
        canvas.paste(crop.convert("RGBA"), (0, 0))
        overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        plot_x0 = 4
        plot_x1 = cw - 2
        for i, (ty, tv) in enumerate(ticks):
            yc = int(round((ty - py0) * scale_y))
            if 0 <= yc < ch:
                draw.line([(plot_x0, yc), (plot_x1, yc)], fill=(30, 90, 175, 88), width=1)
                lbl = _fmt_tick(tv, is_pct)
                draw.text((cw + 4, max(0, min(ch - font_sz - 2, yc - font_sz // 2 - 1))), lbl, fill=(20, 60, 130, 235), font=font)
            if i + 1 < len(ticks):
                y_a, v_a = ticks[i]
                y_b, v_b = ticks[i + 1]
                ymid = int(round((0.5 * (y_a + y_b) - py0) * scale_y))
                if 0 <= ymid < ch:
                    for xx in range(plot_x0, plot_x1, 8):
                        draw.line([(xx, ymid), (min(plot_x1, xx + 3), ymid)], fill=(45, 110, 185, 70), width=1)
                    if abs(y_b - y_a) * scale_y >= font_sz * 1.9:
                        lbl = _fmt_tick(0.5 * (v_a + v_b), is_pct)
                        draw.text((cw + 4, max(0, min(ch - font_sz - 2, ymid - font_sz // 2 - 1))), lbl, fill=(85, 110, 145, 220), font=font)

        out = Image.alpha_composite(canvas, overlay).convert("RGB")
        crop.close()
        return out

    # Horizontal value axis (horizontal bar charts)
    if x_axis is not None and not x_axis.is_log10 and len(x_axis.tick_coords) >= 3:
        ticks = sorted(zip(x_axis.tick_coords, x_axis.tick_vals, strict=True), key=lambda t: t[0])
        is_pct = bool(x_axis.is_percent)
        strip_h = font_sz + 10
        canvas = Image.new("RGBA", (cw, ch + strip_h), (255, 255, 255, 255))
        canvas.paste(crop.convert("RGBA"), (0, strip_h))
        overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        plot_y0 = strip_h + 2
        plot_y1 = ch + strip_h - 4
        for i, (tx, tv) in enumerate(ticks):
            xc = int(round((tx - px0) * scale_x))
            if 0 <= xc < cw:
                draw.line([(xc, plot_y0), (xc, plot_y1)], fill=(30, 90, 175, 88), width=1)
                lbl = _fmt_tick(tv, is_pct)
                tw = draw.textbbox((0, 0), lbl, font=font)[2]
                draw.text((max(2, min(cw - tw - 2, xc - tw // 2)), 3), lbl, fill=(20, 60, 130, 235), font=font)
            if i + 1 < len(ticks):
                x_a, v_a = ticks[i]
                x_b, v_b = ticks[i + 1]
                xmid = int(round((0.5 * (x_a + x_b) - px0) * scale_x))
                if 0 <= xmid < cw:
                    for yy in range(plot_y0, plot_y1, 8):
                        draw.line([(xmid, yy), (xmid, min(plot_y1, yy + 3))], fill=(45, 110, 185, 70), width=1)
                    if abs(x_b - x_a) * scale_x >= 44:
                        lbl = _fmt_tick(0.5 * (v_a + v_b), is_pct)
                        tw = draw.textbbox((0, 0), lbl, font=font)[2]
                        draw.text((max(2, min(cw - tw - 2, xmid - tw // 2)), 3), lbl, fill=(85, 110, 145, 220), font=font)

        out = Image.alpha_composite(canvas, overlay).convert("RGB")
        crop.close()
        return out

    crop.close()
    return None


def needs_legend_expanded_crop(chart_obj: dict[str, Any] | None) -> bool:
    """Return True if parsed chart JSON uses generic color/placeholder series names or self-quoting keys."""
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
                ks = str(k).strip().lstrip("$€£¥").rstrip("%")
                vs = str(v).strip().lstrip("$€£¥").rstrip("%")
                if ks == vs and any(c.isdigit() for c in ks):
                    sq_cnt += 1

    _walk(vals)
    if tot_cnt == 0:
        return True
    if sum(1 for k in all_keys if _GENERIC_COLOR_KEY_RE.match(k)) >= 2:
        return True
    if any(_PLACEHOLDER_KEY_RE.match(k) for k in all_keys):
        return True
    if tot_cnt >= 3 and sq_cnt >= 3 and sq_cnt / float(tot_cnt) >= 0.6:
        return True
    return False
