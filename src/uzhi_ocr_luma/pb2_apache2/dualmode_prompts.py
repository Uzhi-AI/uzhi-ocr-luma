"""100% Apache-2.0 ISO-32000 Dual-Mode PDF Grounding Prompt Contexts (`pypdfium2` only).

Extracts compact, deterministic ISO-32000 PDF text and vector-geometry grounding contexts
from `PdfPageIR` (built solely on Apache-2.0 `pypdfium2`, ZERO `fitz`/PyMuPDF) to pair with
single-weight Uzhi-OCR-Luma 0.85B checkpoints:

  - Chart grounding (`[ISO-32000 PDF CHART GROUNDING]`):
    `AXES` (`Y_LEFT`, `Y_RIGHT`, `X_AXIS`), `PDF_TEXT_BY_ROW`, and `VECTOR_GEOMETRY`
    (`VBARS`, `VBARS_STACKED`, `HBARS`, `HBARS_STACKED`, `LINE_YLEFT`, `LINE_YRIGHT`).
  - Table grounding (`[ISO-32000 PDF TABLE GROUNDING]`):
    `GRID` (`hlines`, `vlines`, `v_x%`) and `PDF_TABLE_ROWS` (`R01: cell | cell | ...`),
    plus deterministic HTML structure & PDF numeric recall auditing.
  - Spurious chart `%` suffix guard: strips hallucinated `%` suffixes when the chart's
    embedded PDF text layer contains zero `%` characters.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from .pdf_page_ir import PdfPageIR

NO_PDF_CHART_LAYER_MSG = "(No embedded PDF text or vector geometry — read directly from image pixels.)"
NO_PDF_TABLE_LAYER_MSG = "(No native digital PDF text layer — read directly from table image pixels.)"

DEFAULT_TABLE_CROP_PROMPT = (
    "Transcribe this table completely and accurately into a single clean HTML <table>...</table>. "
    "Preserve every multi-level header (exact colspan and rowspan), every row, every column, "
    "and every number/unit verbatim without omitting any rows or columns."
)

_NAMED_COLORS: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("black", (0.05, 0.05, 0.05)),
    ("dark_gray", (0.35, 0.35, 0.35)),
    ("gray", (0.60, 0.60, 0.60)),
    ("light_gray", (0.82, 0.82, 0.82)),
    ("dark_blue", (0.10, 0.22, 0.52)),
    ("blue", (0.15, 0.45, 0.78)),
    ("light_blue", (0.48, 0.74, 0.92)),
    ("teal", (0.10, 0.62, 0.62)),
    ("dark_green", (0.12, 0.45, 0.18)),
    ("green", (0.20, 0.68, 0.28)),
    ("light_green", (0.58, 0.84, 0.48)),
    ("red", (0.82, 0.18, 0.18)),
    ("dark_red", (0.55, 0.10, 0.14)),
    ("orange", (0.94, 0.48, 0.10)),
    ("yellow", (0.94, 0.82, 0.18)),
    ("gold", (0.82, 0.64, 0.16)),
    ("purple", (0.56, 0.30, 0.72)),
    ("pink", (0.90, 0.46, 0.68)),
    ("brown", (0.55, 0.34, 0.22)),
)

_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?%?")
_TR_SPLIT_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
_CELL_TAG_RE = re.compile(r"<t[dh]\b([^>]*)>", re.IGNORECASE)
_COLSPAN_RE = re.compile(r'colspan\s*=\s*["\']?(\d+)', re.IGNORECASE)
_ROWSPAN_RE = re.compile(r'rowspan\s*=\s*["\']?(\d+)', re.IGNORECASE)
_TAG_STRIP_RE = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class LinearAxisIR:
    slope: float
    intercept: float
    r2: float
    tick_values: tuple[float, ...]
    min_coord: float
    max_coord: float
    is_percent: bool = False
    currency: str = ""

    @property
    def min_val(self) -> float:
        return min(self.tick_values) if self.tick_values else 0.0

    @property
    def max_val(self) -> float:
        return max(self.tick_values) if self.tick_values else 1.0

    @property
    def val_span(self) -> float:
        return max(1e-6, self.max_val - self.min_val)

    def val_at(self, coord: float) -> float:
        return self.slope * coord + self.intercept

    def coord_at(self, val: float) -> float:
        if abs(self.slope) < 1e-12:
            return self.min_coord
        return (val - self.intercept) / self.slope


def _rgb255_to_unit(rgb: tuple[int, int, int] | None) -> tuple[float, float, float] | None:
    if rgb is None:
        return None
    return (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)


def _is_near_white(rgb: tuple[float, float, float]) -> bool:
    return rgb[0] >= 0.94 and rgb[1] >= 0.94 and rgb[2] >= 0.94


def _color_bucket(rgb: tuple[float, float, float]) -> tuple[int, int, int]:
    return (int(round(rgb[0] * 12)), int(round(rgb[1] * 12)), int(round(rgb[2] * 12)))


def _color_label(rgb: tuple[float, float, float]) -> str:
    best_name = "gray"
    best_d = 1e9
    for name, ref in _NAMED_COLORS:
        d = (rgb[0] - ref[0]) ** 2 + (rgb[1] - ref[1]) ** 2 + (rgb[2] - ref[2]) ** 2
        if d < best_d:
            best_d = d
            best_name = name
    return best_name


def _fmt_val(v: float, span: float) -> str:
    if abs(v) < 1e-9:
        v = 0.0
    if span >= 200:
        return f"{round(v):d}" if abs(v - round(v)) < 0.15 else f"{v:.1f}"
    if span >= 20:
        return f"{v:.1f}".rstrip("0").rstrip(".") if "." in f"{v:.1f}" else f"{v:.1f}"
    return f"{v:.2f}".rstrip("0").rstrip(".") if "." in f"{v:.2f}" else f"{v:.2f}"


def _parse_tick_num(s: str) -> tuple[float, bool, str] | None:
    raw = s.strip()
    if not raw or len(raw) > 20:
        return None
    is_pct = raw.endswith("%")
    cur = ""
    for c in ("$", "€", "£", "¥"):
        if c in raw:
            cur = c
            break
    neg = raw.startswith("(") and raw.endswith(")")
    body = raw.strip("()").replace(",", "").replace("%", "").replace("$", "").replace("€", "").replace("£", "").replace("¥", "").strip()
    if not body:
        return None
    try:
        v = float(body)
        if not math.isfinite(v):
            return None
        return (-abs(v) if neg else v), is_pct, cur
    except Exception:
        return None


def _ols_linear_fit(coords: list[float], vals: list[float]) -> tuple[float, float, float, float] | None:
    if len(coords) < 3:
        return None
    xs = np.array(coords, dtype=np.float64)
    vs = np.array(vals, dtype=np.float64)
    if float(np.std(xs)) < 1e-6 or float(np.std(vs)) < 1e-9:
        return None
    slope, intercept = np.polyfit(xs, vs, 1)
    pred = slope * xs + intercept
    ss_res = float(np.sum((vs - pred) ** 2))
    ss_tot = float(np.sum((vs - np.mean(vs)) ** 2))
    r2 = 1.0 - (ss_res / max(1e-12, ss_tot))
    span = max(1e-6, float(np.max(vs) - np.min(vs)))
    max_res = float(np.max(np.abs(vs - pred))) / span
    return float(slope), float(intercept), float(r2), float(max_res)


def _longest_monotonic_linear_run(
    uniq: list[tuple[float, float, float, float, float, float, float, bool, str]],
    *,
    coord_idx: int,
    descending_vals: bool,
    min_ticks: int = 3,
    min_step_coord: float = 5.0,
    min_r2: float = 0.995,
) -> list[tuple[float, float, float, float, float, float, float, bool, str]]:
    """Find the longest uniformly spaced monotonic linear tick progression."""
    n = len(uniq)
    if n < min_ticks:
        return []

    def _valid(seq: list[tuple[float, float, float, float, float, float, float, bool, str]]) -> bool:
        if len(seq) < min_ticks:
            return False
        vals = [c[6] for c in seq]
        cs = [c[coord_idx] for c in seq]
        dv = [vals[i] - vals[i + 1] if descending_vals else vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
        dc = [cs[i + 1] - cs[i] for i in range(len(cs) - 1)]
        span_v = max(1.0, abs(vals[0] - vals[-1]))
        if not all(d > 0.0 for d in dv):
            return False
        if (max(dv) - min(dv)) > 1e-3 * span_v + 1e-5:
            return False
        med_dc = sorted(dc)[len(dc) // 2]
        if med_dc <= min_step_coord:
            return False
        if any(abs(d - med_dc) > max(2.8, 0.14 * med_dc) for d in dc):
            return False
        fit = _ols_linear_fit(cs, vals)
        if fit is None:
            return False
        slope, _intercept, r2, max_res = fit
        if descending_vals and slope >= 0.0:
            return False
        if not descending_vals and slope <= 0.0:
            return False
        return r2 >= min_r2 and max_res <= 0.015

    if _valid(uniq):
        return uniq

    best: list[tuple[float, float, float, float, float, float, float, bool, str]] = []
    for i in range(n):
        for j in range(i + 1, n):
            dv0 = (uniq[i][6] - uniq[j][6]) if descending_vals else (uniq[j][6] - uniq[i][6])
            dc0 = uniq[j][coord_idx] - uniq[i][coord_idx]
            if dv0 <= 0.0 or dc0 <= min_step_coord:
                continue
            seq = [uniq[i], uniq[j]]
            last_v = uniq[j][6]
            last_c = uniq[j][coord_idx]
            for k in range(j + 1, n):
                exp_v = (last_v - dv0) if descending_vals else (last_v + dv0)
                exp_c = last_c + dc0
                if abs(uniq[k][6] - exp_v) <= max(1e-4, 1e-3 * abs(dv0)) and abs(
                    uniq[k][coord_idx] - exp_c
                ) <= max(2.8, 0.14 * dc0):
                    seq.append(uniq[k])
                    last_v = uniq[k][6]
                    last_c = uniq[k][coord_idx]
            if len(seq) > len(best) and _valid(seq):
                best = seq
    return best


def _is_year_seq(vals: list[float]) -> bool:
    if len(vals) < 3:
        return False
    if not all(1900.0 <= v <= 2100.0 and abs(v - round(v)) < 1e-6 for v in vals):
        return False
    diffs = [abs(vals[i + 1] - vals[i]) for i in range(len(vals) - 1)]
    return all(d in (1.0, 2.0, 5.0, 10.0) for d in diffs) and min(vals) >= 1950.0


def _build_axis_from_run(
    run: list[tuple[float, float, float, float, float, float, float, bool, str]],
    *,
    coord_idx: int,
) -> tuple[LinearAxisIR, float] | None:
    cs = [c[coord_idx] for c in run]
    vs = [c[6] for c in run]
    fit = _ols_linear_fit(cs, vs)
    if fit is None:
        return None
    slope, intercept, r2, _ = fit
    is_pct = sum(1 for c in run if c[7]) * 2 >= len(run)
    curs = [c[8] for c in run if c[8]]
    anchor = float(np.median([c[4] if coord_idx == 5 else c[5] for c in run]))
    return (
        LinearAxisIR(
            slope=slope,
            intercept=intercept,
            r2=r2,
            tick_values=tuple(vs),
            min_coord=float(min(cs)),
            max_coord=float(max(cs)),
            is_percent=is_pct,
            currency=curs[0] if curs else "",
        ),
        anchor,
    )


def _detect_dual_axes_pts(
    words_pts: list[tuple[float, float, float, float, str]],
    rx0: float,
    ry0: float,
    rx1: float,
    ry1: float,
    *,
    min_ticks: int = 3,
    min_r2: float = 0.995,
) -> tuple[LinearAxisIR | None, LinearAxisIR | None, LinearAxisIR | None]:
    """Detect `(y_left, y_right, x_axis)` linear tick fits strictly from word coordinates."""
    bw, bh = max(1.0, rx1 - rx0), max(1.0, ry1 - ry0)
    nums: list[tuple[float, float, float, float, float, float, float, bool, str]] = []
    for wx0, wy0, wx1, wy1, wt in words_pts:
        cx, cy = 0.5 * (wx0 + wx1), 0.5 * (wy0 + wy1)
        if not (rx0 <= cx <= rx1 and ry0 <= cy <= ry1):
            continue
        parsed = _parse_tick_num(wt)
        if parsed is not None:
            val, is_pct, cur = parsed
            nums.append((wx0, wy0, wx1, wy1, cx, cy, val, is_pct, cur))
    if len(nums) < min_ticks:
        return None, None, None

    # 1. Vertical Y-axes (align by right edge x1, left edge x0, or center cx)
    align_tol_x = max(5.0, min(14.0, 0.02 * bw))
    min_step_y = max(5.0, 0.02 * bh)
    y_cands: list[tuple[tuple[int, float], LinearAxisIR, float]] = []
    for col_idx in (2, 0, 4):
        for item in nums:
            col = [n for n in nums if abs(n[col_idx] - item[col_idx]) <= align_tol_x]
            if len(col) < min_ticks:
                continue
            col.sort(key=lambda t: t[5])
            uniq: list[tuple[float, float, float, float, float, float, float, bool, str]] = []
            for c in col:
                if not uniq or abs(c[5] - uniq[-1][5]) > 4.0:
                    uniq.append(c)
            run = _longest_monotonic_linear_run(
                uniq, coord_idx=5, descending_vals=True, min_ticks=min_ticks, min_step_coord=min_step_y, min_r2=min_r2
            )
            if not run or _is_year_seq([c[6] for c in run]):
                continue
            built = _build_axis_from_run(run, coord_idx=5)
            if built is not None:
                ax_fit, anchor_x = built
                y_cands.append(((len(run), ax_fit.r2), ax_fit, anchor_x))

    y_left: LinearAxisIR | None = None
    y_right: LinearAxisIR | None = None
    if y_cands:
        y_cands.sort(key=lambda t: (-t[0][0], -t[0][1], t[2]))
        prim_ax, prim_x = y_cands[0][1], y_cands[0][2]
        selected = [(prim_x, prim_ax)]
        min_sep = max(40.0, 0.25 * bw)
        for _sc, cand_ax, cand_x in y_cands[1:]:
            if abs(cand_x - prim_x) >= min_sep:
                ov_lo = max(cand_ax.min_coord, prim_ax.min_coord)
                ov_hi = min(cand_ax.max_coord, prim_ax.max_coord)
                span_min = max(1.0, min(cand_ax.max_coord - cand_ax.min_coord, prim_ax.max_coord - prim_ax.min_coord))
                if (ov_hi - ov_lo) >= 0.50 * span_min:
                    selected.append((cand_x, cand_ax))
                    break
        if len(selected) == 2:
            selected.sort(key=lambda t: t[0])
            y_left, y_right = selected[0][1], selected[1][1]
        else:
            y_left = selected[0][1]

    # 2. Horizontal X-axis value ticks (excluding calendar years)
    align_tol_y = max(4.5, min(12.0, 0.025 * bh))
    min_step_x = max(7.0, 0.025 * bw)
    best_x: LinearAxisIR | None = None
    best_x_key: tuple[int, float] = (0, 0.0)
    for item in nums:
        row = [n for n in nums if abs(n[5] - item[5]) <= align_tol_y]
        if len(row) < min_ticks:
            continue
        row.sort(key=lambda t: t[4])
        uniq_x: list[tuple[float, float, float, float, float, float, float, bool, str]] = []
        for c in row:
            if not uniq_x or abs(c[4] - uniq_x[-1][4]) > 6.0:
                uniq_x.append(c)
        run_x = _longest_monotonic_linear_run(
            uniq_x, coord_idx=4, descending_vals=False, min_ticks=min_ticks, min_step_coord=min_step_x, min_r2=min_r2
        )
        if not run_x or _is_year_seq([c[6] for c in run_x]):
            continue
        built_x = _build_axis_from_run(run_x, coord_idx=4)
        if built_x is not None:
            ax_x, _ = built_x
            ck = (len(run_x), ax_x.r2)
            if ck > best_x_key:
                best_x_key = ck
                best_x = ax_x

    return y_left, y_right, best_x


def _ir_words_in_pts(ir: PdfPageIR) -> list[tuple[float, float, float, float, str]]:
    pw = float(ir.width_pt or 612.0)
    ph = float(ir.height_pt or 792.0)
    return [
        (
            w.bbox[0] / 1000.0 * pw,
            w.bbox[1] / 1000.0 * ph,
            w.bbox[2] / 1000.0 * pw,
            w.bbox[3] / 1000.0 * ph,
            w.text,
        )
        for w in ir.words
        if w.text.strip()
    ]


def _extract_spatial_text_lines_pts(
    words_pts: list[tuple[float, float, float, float, str]],
    rx0: float,
    ry0: float,
    rx1: float,
    ry1: float,
    *,
    max_chars: int = 1150,
) -> list[str]:
    rh = max(1.0, ry1 - ry0)
    inside = [
        w
        for w in words_pts
        if rx0 <= 0.5 * (w[0] + w[2]) <= rx1 and ry0 <= 0.5 * (w[1] + w[3]) <= ry1
    ]
    if not inside:
        return []
    inside.sort(key=lambda w: (0.5 * (w[1] + w[3]), w[0]))
    rows: list[list[tuple[float, float, float, float, str]]] = []
    for w in inside:
        wcy = 0.5 * (w[1] + w[3])
        wh = max(4.0, w[3] - w[1])
        if rows:
            last = rows[-1]
            lcy = sum(0.5 * (u[1] + u[3]) for u in last) / len(last)
            lh = sum(max(4.0, u[3] - u[1]) for u in last) / len(last)
            if abs(wcy - lcy) <= max(3.5, 0.52 * min(wh, lh)):
                last.append(w)
                continue
        rows.append([w])

    lines: list[str] = []
    used_chars = 0
    for r in rows:
        r.sort(key=lambda w: w[0])
        y_pct = max(0, min(100, int(round((sum(0.5 * (u[1] + u[3]) for u in r) / len(r) - ry0) / rh * 100.0))))
        phrases: list[str] = []
        cur: list[str] = []
        prev_x1 = r[0][0]
        for wx0, wy0, wx1, wy1, wt in r:
            fh = max(5.0, wy1 - wy0)
            if cur and (wx0 - prev_x1) > max(8.0, 1.15 * fh):
                phrases.append(" ".join(cur))
                cur = [wt]
            else:
                cur.append(wt)
            prev_x1 = wx1
        if cur:
            phrases.append(" ".join(cur))
        line_s = f"y={y_pct:02d}%: " + " | ".join(phrases)
        if used_chars + len(line_s) + 1 > max_chars:
            if len(lines) >= 4:
                lines.append("...")
                break
        lines.append(line_s)
        used_chars += len(line_s) + 1
    return lines


def extract_pdf_chart_grounding_ir(
    ir: PdfPageIR,
    bbox_norm: list[float] | tuple[float, float, float, float] | None = None,
    *,
    pad_pt: float = 28.0,
    max_total_chars: int = 2400,
    max_series_lines: int = 8,
    max_pts_per_series: int = 18,
) -> dict[str, Any]:
    """Extract deterministic Apache-2.0 ISO-32000 chart grounding context from `PdfPageIR`."""
    if not ir.is_digital_pdf or not ir.words:
        return {
            "context": f"[ISO-32000 PDF CHART GROUNDING]\n{NO_PDF_CHART_LAYER_MSG}",
            "has_pdf_signal": False,
            "has_text": False,
            "has_axes": False,
            "has_vectors": False,
            "n_text_lines": 0,
            "n_vec_series": 0,
            "chars": len(NO_PDF_CHART_LAYER_MSG),
        }

    pw = float(ir.width_pt or 612.0)
    ph = float(ir.height_pt or 792.0)
    if bbox_norm is None:
        rx0, ry0, rx1, ry1 = 0.0, 0.0, pw, ph
    else:
        rx0 = max(0.0, float(bbox_norm[0]) / 1000.0 * pw - pad_pt)
        ry0 = max(0.0, float(bbox_norm[1]) / 1000.0 * ph - pad_pt)
        rx1 = min(pw, float(bbox_norm[2]) / 1000.0 * pw + pad_pt)
        ry1 = min(ph, float(bbox_norm[3]) / 1000.0 * ph + pad_pt)
    rw, rh = max(1.0, rx1 - rx0), max(1.0, ry1 - ry0)

    words_pts = _ir_words_in_pts(ir)
    text_lines = _extract_spatial_text_lines_pts(words_pts, rx0, ry0, rx1, ry1, max_chars=1150)

    # Detect left Y, right Y, and X axes from collinear monotonic tick progressions
    y_left, y_right, x_axis = _detect_dual_axes_pts(words_pts, rx0, ry0, rx1, ry1)

    vec_lines: list[str] = []

    # 1. Vertical bars from `ir.rects`
    if y_left is not None and y_left.r2 >= 0.995:
        y_zero = y_left.coord_at(0.0) if (y_left.min_val <= 0.0 <= y_left.max_val) else y_left.max_coord
        vbars_by_col: dict[tuple[int, int, int], list[tuple[float, float, float, bool, tuple[float, float, float]]]] = defaultdict(list)
        for rect in ir.rects:
            if not rect.filled:
                continue
            rgb = _rgb255_to_unit(rect.fill_color)
            if rgb is None or _is_near_white(rgb):
                continue
            x0, y0 = rect.x0 / 1000.0 * pw, rect.y0 / 1000.0 * ph
            x1, y1 = rect.x1 / 1000.0 * pw, rect.y1 / 1000.0 * ph
            w, h = x1 - x0, y1 - y0
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            if not (rx0 <= cx <= rx1 and ry0 <= cy <= ry1):
                continue
            if w < 2.2 or h < 1.5 or w > 0.30 * rw or h > 0.92 * rh:
                continue
            v_top = y_left.val_at(y0)
            v_bot = y_left.val_at(y1)
            lo_b = y_left.min_val - 0.18 * y_left.val_span
            hi_b = y_left.max_val + 0.18 * y_left.val_span
            if not (lo_b <= min(v_top, v_bot) and max(v_top, v_bot) <= hi_b):
                continue
            is_grounded = (abs(y1 - y_zero) <= 4.0) or (abs(y0 - y_zero) <= 4.0)
            if abs(y1 - y_zero) <= 4.0:
                seg_val = v_top
            elif abs(y0 - y_zero) <= 4.0:
                seg_val = v_bot
            else:
                seg_val = abs(v_top - v_bot)
            vbars_by_col[_color_bucket(rgb)].append((cx, seg_val, v_top, is_grounded, rgb))

        for _bk, blist in sorted(vbars_by_col.items(), key=lambda kv: -len(kv[1]))[:max_series_lines]:
            blist.sort(key=lambda t: t[0])
            dedup_v: list[tuple[float, float, float, bool, tuple[float, float, float]]] = []
            for item in blist:
                if not dedup_v or abs(item[0] - dedup_v[-1][0]) >= 2.0 or abs(item[1] - dedup_v[-1][1]) >= 0.01 * y_left.val_span:
                    dedup_v.append(item)
            if len(dedup_v) < 2:
                continue
            cname = _color_label(dedup_v[0][4])
            if len(dedup_v) > max_pts_per_series:
                idxs = sorted({int(round(i * (len(dedup_v) - 1) / (max_pts_per_series - 1))) for i in range(max_pts_per_series)})
                shown = [dedup_v[i] for i in idxs]
            else:
                shown = dedup_v
            has_stacked = any(not it[3] for it in shown)
            parts = []
            for cx, seg_v, top_v, grounded, _ in shown:
                xp = max(0, min(100, int(round((cx - rx0) / rw * 100.0))))
                if grounded or not has_stacked:
                    parts.append(f"x={xp:02d}%:{_fmt_val(seg_v, y_left.val_span)}")
                else:
                    parts.append(f"x={xp:02d}%:seg={_fmt_val(seg_v, y_left.val_span)}(top={_fmt_val(top_v, y_left.val_span)})")
            tag = "VBARS_STACKED" if has_stacked else "VBARS"
            vec_lines.append(f"{tag}[{cname}](n={len(dedup_v)}): " + " | ".join(parts))

    # 2. Horizontal bars from `ir.rects`
    if x_axis is not None and x_axis.r2 >= 0.995:
        x_zero = x_axis.coord_at(0.0) if (x_axis.min_val <= 0.0 <= x_axis.max_val) else x_axis.min_coord
        hbars_by_col: dict[tuple[int, int, int], list[tuple[float, float, float, bool, tuple[float, float, float]]]] = defaultdict(list)
        for rect in ir.rects:
            if not rect.filled:
                continue
            rgb = _rgb255_to_unit(rect.fill_color)
            if rgb is None or _is_near_white(rgb):
                continue
            x0, y0 = rect.x0 / 1000.0 * pw, rect.y0 / 1000.0 * ph
            x1, y1 = rect.x1 / 1000.0 * pw, rect.y1 / 1000.0 * ph
            w, h = x1 - x0, y1 - y0
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            if not (rx0 <= cx <= rx1 and ry0 <= cy <= ry1):
                continue
            if h < 2.2 or w < 1.5 or h > 0.30 * rh or w > 0.92 * rw:
                continue
            # Exclude square legend swatches (e.g. top-margin color keys) from horizontal bars
            if w <= 14.0 and h <= 14.0 and 0.60 <= (w / max(0.1, h)) <= 1.65:
                continue
            if max(x0, x1) < x_axis.min_pos - 15.0 or min(x0, x1) > x_axis.max_pos + 15.0:
                continue
            v_r = x_axis.val_at(x1)
            v_l = x_axis.val_at(x0)
            lo_b = x_axis.min_val - 0.18 * x_axis.val_span
            hi_b = x_axis.max_val + 0.18 * x_axis.val_span
            if not (lo_b <= min(v_l, v_r) and max(v_l, v_r) <= hi_b):
                continue
            is_grounded = (abs(x0 - x_zero) <= 4.0) or (abs(x1 - x_zero) <= 4.0)
            if abs(x0 - x_zero) <= 4.0:
                seg_val = v_r
                end_val = v_r
            elif abs(x1 - x_zero) <= 4.0:
                seg_val = v_l
                end_val = v_l
            elif v_l <= 0.0 and v_r <= 0.0:
                # Negative-side stacked bar segment: preserve negative sign & outer left endpoint
                seg_val = -abs(v_r - v_l)
                end_val = v_l
            else:
                seg_val = abs(v_r - v_l)
                end_val = v_r
            hbars_by_col[_color_bucket(rgb)].append((cy, seg_val, end_val, is_grounded, rgb))

        for _bk, blist in sorted(hbars_by_col.items(), key=lambda kv: -len(kv[1]))[:max_series_lines]:
            blist.sort(key=lambda t: t[0])
            dedup_h: list[tuple[float, float, float, bool, tuple[float, float, float]]] = []
            for item in blist:
                if not dedup_h or abs(item[0] - dedup_h[-1][0]) >= 2.0 or abs(item[1] - dedup_h[-1][1]) >= 0.01 * x_axis.val_span:
                    dedup_h.append(item)
            if len(dedup_h) < 2:
                continue
            cname = _color_label(dedup_h[0][4])
            shown_h = dedup_h[:max_pts_per_series]
            has_st = any(not it[3] for it in shown_h)
            parts = []
            for cy, seg_v, r_v, grounded, _ in shown_h:
                yp = max(0, min(100, int(round((cy - ry0) / rh * 100.0))))
                if grounded or not has_st:
                    parts.append(f"y={yp:02d}%:{_fmt_val(seg_v, x_axis.val_span)}")
                else:
                    parts.append(f"y={yp:02d}%:seg={_fmt_val(seg_v, x_axis.val_span)}(end={_fmt_val(r_v, x_axis.val_span)})")
            tag = "HBARS_STACKED" if has_st else "HBARS"
            vec_lines.append(f"{tag}[{cname}](n={len(dedup_h)}): " + " | ".join(parts))

    # 3. Stroked polylines from `ir.polylines`
    if y_left is not None and y_left.r2 >= 0.995:
        poly_entries: list[tuple[int, str, list[tuple[float, float]]]] = []
        for poly in ir.polylines:
            if not poly.stroked or len(poly.points) < 3:
                continue
            rgb = _rgb255_to_unit(poly.stroke_color)
            if rgb is None or _is_near_white(rgb):
                continue
            clean_pts: list[tuple[float, float]] = []
            for nx, ny in poly.points:
                px, py = nx / 1000.0 * pw, ny / 1000.0 * ph
                if not (rx0 <= px <= rx1 and ry0 <= py <= ry1):
                    continue
                if not clean_pts or abs(px - clean_pts[-1][0]) >= 1.5:
                    clean_pts.append((px, py))
            if len(clean_pts) < 3:
                continue
            xs = [p[0] for p in clean_pts]
            if (max(xs) - min(xs)) < 0.14 * rw:
                continue
            if not (all(xs[i] < xs[i + 1] for i in range(len(xs) - 1)) or all(xs[i] > xs[i + 1] for i in range(len(xs) - 1))):
                continue
            if xs[0] > xs[-1]:
                clean_pts.reverse()
            ys = [p[1] for p in clean_pts]
            if max(ys) - min(ys) < 1.5:
                continue
            poly_entries.append((len(clean_pts), _color_label(rgb), clean_pts))

        poly_entries.sort(key=lambda t: -t[0])
        seen_sigs: set[tuple[str, int, int]] = set()
        emitted = 0
        for npts, cname, cpts in poly_entries:
            sig = (cname, npts, int(round(cpts[0][1] / 3.0)))
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            if len(cpts) > max_pts_per_series:
                idxs = sorted({int(round(i * (len(cpts) - 1) / (max_pts_per_series - 1))) for i in range(max_pts_per_series)})
                shown_p = [cpts[i] for i in idxs]
            else:
                shown_p = cpts
            parts_l = [
                f"x={max(0, min(100, int(round((px - rx0) / rw * 100.0)))):02d}%:{_fmt_val(y_left.val_at(py), y_left.val_span)}"
                for px, py in shown_p
            ]
            vec_lines.append(f"LINE_YLEFT[{cname}](n={npts}): " + " | ".join(parts_l))
            if y_right is not None and y_right.r2 >= 0.995:
                parts_r = [
                    f"x={max(0, min(100, int(round((px - rx0) / rw * 100.0)))):02d}%:{_fmt_val(y_right.val_at(py), y_right.val_span)}"
                    for px, py in shown_p
                ]
                vec_lines.append(f"LINE_YRIGHT[{cname}](n={npts}): " + " | ".join(parts_r))
            emitted += 1
            if emitted >= 6:
                break

    sections: list[str] = []
    has_axes = any(a is not None for a in (y_left, y_right, x_axis))
    if has_axes:
        ax_parts = []
        if y_left is not None:
            u = "%" if y_left.is_percent else y_left.currency
            tks = ",".join(_fmt_val(v, y_left.val_span) for v in y_left.tick_values[:10])
            ax_parts.append(f"Y_LEFT=[{tks}]{f' unit={u}' if u else ''}")
        if y_right is not None:
            u = "%" if y_right.is_percent else y_right.currency
            tks = ",".join(_fmt_val(v, y_right.val_span) for v in y_right.tick_values[:10])
            ax_parts.append(f"Y_RIGHT=[{tks}]{f' unit={u}' if u else ''}")
        if x_axis is not None:
            u = "%" if x_axis.is_percent else x_axis.currency
            tks = ",".join(_fmt_val(v, x_axis.val_span) for v in x_axis.tick_values[:10])
            ax_parts.append(f"X_AXIS=[{tks}]{f' unit={u}' if u else ''}")
        sections.append("AXES: " + " ; ".join(ax_parts))
    if text_lines:
        sections.append("PDF_TEXT_BY_ROW:\n" + "\n".join(text_lines))
    if vec_lines:
        sections.append("VECTOR_GEOMETRY:\n" + "\n".join(vec_lines))

    has_pdf_signal = bool(text_lines or vec_lines or has_axes)
    body = "\n".join(sections) if has_pdf_signal else NO_PDF_CHART_LAYER_MSG
    if len(body) > max_total_chars:
        body = body[: max_total_chars - 16] + "\n...[TRUNCATED]"

    return {
        "context": f"[ISO-32000 PDF CHART GROUNDING]\n{body}",
        "has_pdf_signal": has_pdf_signal,
        "has_text": bool(text_lines),
        "has_axes": has_axes,
        "has_vectors": bool(vec_lines),
        "n_text_lines": len(text_lines),
        "n_vec_series": len(vec_lines),
        "chars": len(body),
    }


def build_pdf_grounded_chart_prompt(base_chart_prompt: str, grounding_context: str | None = None) -> str:
    ctx = (grounding_context or "").strip()
    if not ctx:
        ctx = f"[ISO-32000 PDF CHART GROUNDING]\n{NO_PDF_CHART_LAYER_MSG}"
    return (
        f"{base_chart_prompt}\n\n"
        "Use the ISO-32000 PDF grounding below when present to verify exact titles, labels, series names, "
        "printed numbers, and vector bar/line heights, while ALWAYS verifying visual series/legend/layout "
        "alignment against the chart image and ignoring any non-chart margin noise:\n"
        f"{ctx}"
    )


def strip_spurious_chart_pct_ir(
    chart_obj: dict[str, Any],
    ir: PdfPageIR,
    bbox_norm: list[float] | tuple[float, float, float, float],
) -> bool:
    """Strip hallucinated `%` suffixes from chart values when the PDF chart bbox has zero `%` text."""
    if not ir.is_digital_pdf or not ir.words:
        return False
    x0, y0, x1, y1 = [float(v) for v in bbox_norm]
    pad = 25.0
    box_words = [
        w.text
        for w in ir.words
        if (x0 - pad) <= 0.5 * (w.bbox[0] + w.bbox[2]) <= (x1 + pad)
        and (y0 - pad) <= 0.5 * (w.bbox[1] + w.bbox[3]) <= (y1 + pad)
    ]
    if len(box_words) < 6:
        return False
    joined = " ".join(box_words)
    if "%" in joined or "percent" in joined.lower():
        return False
    y_title = str(chart_obj.get("y_title") or "").lower()
    title = str(chart_obj.get("title") or "").lower()
    if "%" in y_title or "percent" in y_title or "%" in title or "percent" in title:
        return False

    changed = False

    def _clean(node: Any) -> Any:
        nonlocal changed
        if isinstance(node, dict):
            return {k: _clean(v) for k, v in node.items()}
        if isinstance(node, list):
            return [_clean(v) for v in node]
        if isinstance(node, str) and node.strip().endswith("%"):
            cand = node.strip()[:-1].strip()
            if _NUM_RE.fullmatch(cand):
                changed = True
                return cand
        return node

    if isinstance(chart_obj.get("values"), dict):
        chart_obj["values"] = _clean(chart_obj["values"])
    if isinstance(chart_obj.get("panels"), dict):
        chart_obj["panels"] = _clean(chart_obj["panels"])
    return changed


def _cluster_coords(vals: list[float], tol: float = 2.5) -> list[float]:
    if not vals:
        return []
    vs = sorted(vals)
    out = [vs[0]]
    for v in vs[1:]:
        if v - out[-1] > tol:
            out.append(v)
    return out


def extract_pdf_table_grounding_ir(
    ir: PdfPageIR,
    bbox_norm: list[float] | tuple[float, float, float, float] | None = None,
    *,
    pad_pt: float = 16.0,
    max_total_chars: int = 3400,
) -> dict[str, Any]:
    """Extract deterministic Apache-2.0 ISO-32000 PDF table rows & ruling lines from `PdfPageIR`."""
    if not ir.is_digital_pdf or not ir.words:
        return {
            "context": f"[ISO-32000 PDF TABLE GROUNDING]\n{NO_PDF_TABLE_LAYER_MSG}",
            "has_pdf_signal": False,
            "n_rows": 0,
            "n_hlines": 0,
            "n_vlines": 0,
            "chars": len(NO_PDF_TABLE_LAYER_MSG),
        }

    pw = float(ir.width_pt or 612.0)
    ph = float(ir.height_pt or 792.0)
    if bbox_norm is None:
        rx0, ry0, rx1, ry1 = 0.0, 0.0, pw, ph
    else:
        rx0 = max(0.0, float(bbox_norm[0]) / 1000.0 * pw - pad_pt)
        ry0 = max(0.0, float(bbox_norm[1]) / 1000.0 * ph - pad_pt)
        rx1 = min(pw, float(bbox_norm[2]) / 1000.0 * pw + pad_pt)
        ry1 = min(ph, float(bbox_norm[3]) / 1000.0 * ph + pad_pt)
    rw, rh = max(1.0, rx1 - rx0), max(1.0, ry1 - ry0)

    inside = [
        w
        for w in _ir_words_in_pts(ir)
        if rx0 <= 0.5 * (w[0] + w[2]) <= rx1 and ry0 <= 0.5 * (w[1] + w[3]) <= ry1
    ]
    if len(inside) < 6:
        return {
            "context": f"[ISO-32000 PDF TABLE GROUNDING]\n{NO_PDF_TABLE_LAYER_MSG}",
            "has_pdf_signal": False,
            "n_rows": 0,
            "n_hlines": 0,
            "n_vlines": 0,
            "chars": len(NO_PDF_TABLE_LAYER_MSG),
        }

    inside.sort(key=lambda w: (0.5 * (w[1] + w[3]), w[0]))
    rows: list[list[tuple[float, float, float, float, str]]] = []
    for w in inside:
        wcy = 0.5 * (w[1] + w[3])
        wh = max(3.5, w[3] - w[1])
        if rows:
            last = rows[-1]
            lcy = sum(0.5 * (u[1] + u[3]) for u in last) / len(last)
            lh = sum(max(3.5, u[3] - u[1]) for u in last) / len(last)
            if abs(wcy - lcy) <= max(2.8, 0.48 * min(wh, lh)):
                last.append(w)
                continue
        rows.append([w])

    hlines: list[float] = []
    vlines: list[float] = []
    for s in ir.h_lines:
        x0, y0, x1, y1 = s.x0 / 1000.0 * pw, s.y0 / 1000.0 * ph, s.x1 / 1000.0 * pw, s.y1 / 1000.0 * ph
        if x1 >= rx0 and x0 <= rx1 and y1 >= ry0 and y0 <= ry1 and (x1 - x0) >= 0.20 * rw:
            hlines.append(0.5 * (y0 + y1))
    for s in ir.v_lines:
        x0, y0, x1, y1 = s.x0 / 1000.0 * pw, s.y0 / 1000.0 * ph, s.x1 / 1000.0 * pw, s.y1 / 1000.0 * ph
        if x1 >= rx0 and x0 <= rx1 and y1 >= ry0 and y0 <= ry1 and (y1 - y0) >= 0.15 * rh:
            vlines.append(0.5 * (x0 + x1))
    for rect in ir.rects:
        if not rect.stroked:
            continue
        x0, y0, x1, y1 = rect.x0 / 1000.0 * pw, rect.y0 / 1000.0 * ph, rect.x1 / 1000.0 * pw, rect.y1 / 1000.0 * ph
        if x1 >= rx0 and x0 <= rx1 and y1 >= ry0 and y0 <= ry1 and (x1 - x0) >= 12.0 and (y1 - y0) >= 8.0:
            hlines.extend([y0, y1])
            vlines.extend([x0, x1])
    hc = _cluster_coords(hlines, tol=2.5)
    vc = _cluster_coords(vlines, tol=2.5)

    sections: list[str] = []
    if hc or vc:
        v_pcts = [int(round((vx - rx0) / rw * 100.0)) for vx in vc[:18]]
        sections.append(f"GRID: hlines={len(hc)} vlines={len(vc)} v_x%={v_pcts}")

    row_strs: list[str] = []
    budget = max_total_chars - (len(sections[0]) + 40 if sections else 40)
    used = 0
    for ri, r in enumerate(rows, 1):
        r.sort(key=lambda w: w[0])
        cells: list[str] = []
        cur: list[str] = []
        prev_x1 = r[0][0]
        for wx0, wy0, wx1, wy1, wt in r:
            fh = max(4.5, wy1 - wy0)
            if cur and (wx0 - prev_x1) > max(6.5, 0.95 * fh):
                cells.append(" ".join(cur))
                cur = [wt]
            else:
                cur.append(wt)
            prev_x1 = wx1
        if cur:
            cells.append(" ".join(cur))
        ln = f"R{ri:02d}: " + " | ".join(cells)
        if used + len(ln) + 1 > budget:
            row_strs.append(f"...(total_pdf_rows={len(rows)})")
            break
        row_strs.append(ln)
        used += len(ln) + 1

    sections.append(f"PDF_TABLE_ROWS (total={len(rows)}):\n" + "\n".join(row_strs))
    body = "\n".join(sections)
    return {
        "context": f"[ISO-32000 PDF TABLE GROUNDING]\n{body}",
        "has_pdf_signal": True,
        "n_rows": len(rows),
        "n_hlines": len(hc),
        "n_vlines": len(vc),
        "chars": len(body),
    }


def build_pdf_grounded_table_prompt(grounding_context: str | None = None) -> str:
    ctx = (grounding_context or "").strip()
    if not ctx:
        ctx = f"[ISO-32000 PDF TABLE GROUNDING]\n{NO_PDF_TABLE_LAYER_MSG}"
    return (
        f"{DEFAULT_TABLE_CROP_PROMPT}\n\n"
        "Use the ISO-32000 PDF table grounding below when present to verify every row, column value, "
        "and verbatim cell text without skipping rows, while ALWAYS verifying exact multi-level header "
        "colspan/rowspan hierarchy and empty-cell alignment against the table image:\n"
        f"{ctx}"
    )


def audit_table_html(html_str: str) -> dict[str, Any]:
    """Deterministic HTML table structural quality audit (balanced tags + column consistency)."""
    low = html_str.lower()
    if "<table" not in low or low.count("<table") != low.count("</table>"):
        return {"valid": False, "n_rows": 0, "col_consistency": 0.0, "col_mismatch_rows": 999}
    tr_matches = _TR_SPLIT_RE.findall(html_str)
    if not tr_matches:
        return {"valid": False, "n_rows": 0, "col_consistency": 0.0, "col_mismatch_rows": 999}
    active_rowspans: dict[int, int] = {}
    row_widths: list[int] = []
    for row_body in tr_matches:
        col_idx = 0
        for m in _CELL_TAG_RE.finditer(row_body):
            while active_rowspans.get(col_idx, 0) > 0:
                col_idx += 1
            attrs = m.group(1) or ""
            cm = _COLSPAN_RE.search(attrs)
            rm = _ROWSPAN_RE.search(attrs)
            cs = max(1, min(30, int(cm.group(1)))) if cm else 1
            rs = max(1, min(30, int(rm.group(1)))) if rm else 1
            if rs > 1:
                for c in range(col_idx, col_idx + cs):
                    active_rowspans[c] = max(active_rowspans.get(c, 0), rs)
            col_idx += cs
        while active_rowspans.get(col_idx, 0) > 0:
            col_idx += 1
        row_widths.append(col_idx)
        for c in list(active_rowspans.keys()):
            active_rowspans[c] -= 1
            if active_rowspans[c] <= 0:
                del active_rowspans[c]

    if not row_widths:
        return {"valid": False, "n_rows": 0, "col_consistency": 0.0, "col_mismatch_rows": 999}
    # Modal column count
    counts: dict[int, int] = defaultdict(int)
    for w in row_widths:
        counts[w] += 1
    modal_w = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
    mismatches = sum(1 for w in row_widths if w != modal_w)
    consistency = (len(row_widths) - mismatches) / max(1, len(row_widths))
    return {
        "valid": True,
        "n_rows": len(row_widths),
        "modal_cols": modal_w,
        "col_consistency": round(consistency, 4),
        "col_mismatch_rows": mismatches,
    }


def table_pdf_num_recall_ir(
    ir: PdfPageIR,
    bbox_norm: list[float] | tuple[float, float, float, float],
    html_str: str,
) -> tuple[float, int]:
    """Compute numeric-token recall of `html_str` against PDFium words inside `bbox_norm`."""
    if not ir.is_digital_pdf or not ir.words:
        return 1.0, 0
    x0, y0, x1, y1 = [float(v) for v in bbox_norm]
    pad = 14.0
    pdf_nums: list[str] = []
    for w in ir.words:
        cx = 0.5 * (w.bbox[0] + w.bbox[2])
        cy = 0.5 * (w.bbox[1] + w.bbox[3])
        if (x0 - pad) <= cx <= (x1 + pad) and (y0 - pad) <= cy <= (y1 + pad):
            for m in _NUM_RE.findall(w.text):
                norm = m.replace(",", "").rstrip("%")
                if norm and any(ch.isdigit() for ch in norm):
                    pdf_nums.append(norm)
    if not pdf_nums:
        return 1.0, 0
    plain = _TAG_STRIP_RE.sub(" ", html_str)
    html_nums: dict[str, int] = defaultdict(int)
    for m in _NUM_RE.findall(plain):
        norm = m.replace(",", "").rstrip("%")
        if norm:
            html_nums[norm] += 1
    hit = 0
    rem = dict(html_nums)
    for n in pdf_nums:
        if rem.get(n, 0) > 0:
            hit += 1
            rem[n] -= 1
    return hit / max(1, len(pdf_nums)), len(pdf_nums)
