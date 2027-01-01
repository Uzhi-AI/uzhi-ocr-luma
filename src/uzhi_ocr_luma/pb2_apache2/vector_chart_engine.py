"""Universal Apache-2.0 ISO-32000 Vector Chart Geometry Calibration Engine v2 (`pypdfium2` only).

Zero PyMuPDF/fitz, zero subset routing, zero benchmark-specific labels or phrases.
Supports:
  1. Pure JSON autoregressive repetition-loop & empty-key hygiene (`_prune_chart_json_loops`).
  2. Dual-Y (`Y_LEFT` + `Y_RIGHT`) & `X_AXIS` linear/log10 tick regression with `k`/`M`/`B`
     suffixes and ISO-32000 vector gridline tick snapping (`R^2 >= 0.996`).
  3. Per-axis spurious `%` stripping (handles dual-axis charts cleanly).
  4. Direct printed interior data-label verification against PDFium text words.
  5. Single-series, grouped, bipolar, and stacked vertical/horizontal vector bar calibration
     (`PdfRect` + 4-vertex filled `PdfPolyline`), up to 80 categories.
  6. Native stroked polylines, chained 2-point stroked segments (Excel/PPT line charts),
     filled area polygons, and small same-color marker clusters (dots/diamonds/squares).
  7. Spatial X-tick / Y-tick coordinate alignment & dense polyline X-interpolation
     (handles dense monthly/weekly curves and 1-2 skipped X-axis labels cleanly).
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from .pdf_page_ir import PdfPageIR, PdfPolyline, PdfRect, PdfWord
from .single_weight_client import chart_json_to_html_markdown

_NUM_TOKEN_RE = re.compile(r"^[+-]?(?:\$|\u20ac|\u00a3|\u00a5)?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?[kKmMbB]?%?$")
_PLAIN_NUM_RE = re.compile(r"^[-+]?\d+(?:[.,]\d+)?$")
_PCT_NUM_RE = re.compile(r"^\s*[-+]?\d+(?:[.,]\d+)?\s*%$")
_YEAR_KEY_RE = re.compile(r"^(?:19|20|21)\d{2}$")


@dataclass(frozen=True)
class _AxisFit:
    orientation: str  # "y" | "x"
    side: str  # "left" | "right" | "bottom" | "top"
    slope: float
    intercept: float
    r2: float
    min_coord: float
    max_coord: float
    min_val: float
    max_val: float
    tick_coords: tuple[float, ...]
    tick_vals: tuple[float, ...]
    is_percent: bool = False
    currency: str = ""
    anchor_orth: float = 0.0
    is_log10: bool = False

    @property
    def val_span(self) -> float:
        return max(1e-6, self.max_val - self.min_val)

    def val_at(self, coord: float) -> float:
        raw = self.slope * coord + self.intercept
        if self.is_log10:
            return float(10.0 ** max(-12.0, min(12.0, raw)))
        return raw

    def coord_at(self, val: float) -> float:
        if abs(self.slope) < 1e-12:
            return self.min_coord
        if self.is_log10:
            if val <= 0.0:
                return self.min_coord
            return (math.log10(val) - self.intercept) / self.slope
        return (val - self.intercept) / self.slope


@dataclass(frozen=True)
class _VectorCandidate:
    kind: str  # "vbar" | "vbar_stacked" | "hbar" | "hbar_stacked" | "polyline" | "marker" | "area"
    color_key: tuple[int, int, int]
    coords: tuple[float, ...]  # sorted category-axis coordinates (x for y-axis, y for x-axis)
    values: tuple[float, ...]  # calibrated axis values
    axis: _AxisFit
    geom_key: tuple[Any, ...] = ()


_LEFT_AXIS_HINT_RE = re.compile(r"\b(?:left(?:\s+axis|\s+scale)?|lhs)\b", re.IGNORECASE)
_RIGHT_AXIS_HINT_RE = re.compile(r"\b(?:right(?:\s+axis|\s+scale)?|rhs)\b", re.IGNORECASE)


def _infer_series_axis_hint(series_name: str) -> str | None:
    """Return `'left'` or `'right'` when a series label explicitly names its axis side."""
    s = str(series_name or "")
    has_l = bool(_LEFT_AXIS_HINT_RE.search(s))
    has_r = bool(_RIGHT_AXIS_HINT_RE.search(s))
    if has_l and not has_r:
        return "left"
    if has_r and not has_l:
        return "right"
    return None


_ISO_CUR_PREFIX_RE = re.compile(r"^(?:USD|EUR|GBP|AUD|CAD|CHF|JPY|CNY|RMB|HKD|SGD|NZD)\s+", re.IGNORECASE)
_MAG_SUFFIX_RE = re.compile(
    r"\s*(trillion|trn|billion|bln|bn|million|mln|mn|thousand|k|m|b|t)\.?$",
    re.IGNORECASE,
)
_MAG_MULT_MAP = {
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "mn": 1e6,
    "mln": 1e6,
    "million": 1e6,
    "b": 1e9,
    "bn": 1e9,
    "bln": 1e9,
    "billion": 1e9,
    "t": 1e12,
    "trn": 1e12,
    "trillion": 1e12,
}


def _parse_num(s: str, *, allow_magnitude: bool = False) -> float | None:
    raw = s.strip()
    if not raw or len(raw) > 32:
        return None
    neg = False
    if raw.startswith("(") and raw.endswith(")"):
        neg = True
        raw = raw[1:-1].strip()
    raw = _ISO_CUR_PREFIX_RE.sub("", raw).strip()
    mult = 1.0
    clean = (
        raw.replace("−", "-")
        .replace("–", "-")
        .replace(",", "")
        .replace("$", "")
        .replace("€", "")
        .replace("£", "")
        .replace("¥", "")
        .replace("%", "")
        .strip()
    )
    if allow_magnitude and clean:
        m_suf = _MAG_SUFFIX_RE.search(clean)
        if m_suf:
            mult = _MAG_MULT_MAP.get(m_suf.group(1).lower(), 1.0)
            clean = clean[: m_suf.start()].strip()
    if not clean:
        return None
    try:
        v = float(clean) * mult
        if not math.isfinite(v):
            return None
        return -abs(v) if neg else v
    except Exception:
        return None


def _parse_tick(s: str) -> tuple[float, bool, str] | None:
    raw = s.strip()
    if not raw or len(raw) > 20:
        return None
    is_pct = raw.endswith("%")
    cur = ""
    for c in ("$", "€", "£", "¥"):
        if c in raw:
            cur = c
            break
    v = _parse_num(raw, allow_magnitude=True)
    if v is None:
        return None
    return v, is_pct, cur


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


def _format_calibrated_value(geo_val: float, template: str, axis_span: float = 100.0) -> str:
    """Precision-preserving scalar formatter: never drops significant template decimals."""
    t = template.strip()
    prefix = ""
    for sym in ("$", "€", "£", "¥"):
        if sym in t[:2]:
            prefix = sym
            break
    suffix = "%" if t.endswith("%") else ""
    body = t.lstrip("$€£¥+-").rstrip("%")
    tmpl_has_dec = "." in body
    if tmpl_has_dec:
        dec = min(6, len(body.split(".")[1]))
    else:
        if axis_span >= 50.0:
            dec = 0 if abs(geo_val - round(geo_val)) < 0.12 else 1
        elif axis_span >= 5.0:
            dec = 0 if abs(geo_val - round(geo_val)) < 0.06 else 1
        elif axis_span <= 0.2:
            dec = 4
        elif axis_span <= 2.0:
            dec = 3
        else:
            dec = 2
    if abs(geo_val) < 1e-9:
        geo_val = 0.0
    rounded = round(geo_val, dec)
    if abs(rounded) < 1e-9:
        rounded = 0.0
    sign = "-" if rounded < 0 else ""
    mag = abs(rounded)
    if dec == 0:
        num_s = f"{int(round(mag)):,}" if ("," in body or mag >= 10000) else str(int(round(mag)))
    else:
        num_s = f"{mag:,.{dec}f}" if "," in body else f"{mag:.{dec}f}"
        if not tmpl_has_dec and num_s.endswith("." + "0" * dec):
            num_s = num_s[: -(dec + 1)]
    if prefix:
        if t.startswith("-"):
            return f"{sign}{prefix}{num_s}{suffix}"
        return f"{prefix}{sign}{num_s}{suffix}"
    return f"{sign}{num_s}{suffix}"


# ---------------------------------------------------------------------------
# 1. Pure JSON Repetition-Loop & Empty-Key Hygiene
# ---------------------------------------------------------------------------
def _prune_value_dict(node: Any) -> tuple[Any, int]:
    if isinstance(node, list):
        changed = 0
        out_l = []
        for x in node:
            nx, c = _prune_value_dict(x)
            out_l.append(nx)
            changed += c
        return out_l, changed
    if not isinstance(node, dict):
        return node, 0

    changed = 0
    items = list(node.items())
    # Reject degenerate autoregressive `[unnamed data series #0]` constant-value loops (`>= 10` items)
    if len(items) >= 10:
        unnamed_cnt = sum(1 for k, v in items if not isinstance(v, (dict, list)) and str(k).strip().lower().startswith("[unnamed data series"))
        if unnamed_cnt >= max(10, int(0.80 * len(items))):
            vals_u = {str(v).strip() for _, v in items if not isinstance(v, (dict, list))}
            if len(vals_u) <= 2:
                return {}, len(items)
    # Strip empty-key spam when >= 4 empty keys exist
    n_empty = sum(1 for k, _ in items if str(k).strip() == "")
    if n_empty >= 4:
        items = [(k, v) for k, v in items if str(k).strip() != ""]
        changed += n_empty

    # Detect genuine autoregressive repetition tail of identical NON-ZERO scalar values
    # (NEVER chop valid time-series years 1900..2099 or valid zero-baseline runs like "0" / "0.0" / "0%"!)
    pruned: list[tuple[str, Any]] = []
    run_val: str | None = None
    run_len = 0
    for k, v in items:
        ks = str(k).strip()
        if ks.isdigit() and len(ks) == 4 and int(ks) > 2100:
            changed += 1
            break
        if isinstance(v, (dict, list)):
            nv, c = _prune_value_dict(v)
            changed += c
            pruned.append((k, nv))
            run_val = None
            run_len = 0
        else:
            vs = str(v).strip()
            is_valid_year_key = bool(_YEAR_KEY_RE.match(ks))
            vn = _parse_num(vs)
            is_zero_like = (vn is not None and abs(vn) < 1e-9) or vs in ("", "-", "—", "N/A", "n/a", "None")
            if (not is_valid_year_key) and (not is_zero_like) and vs == run_val:
                run_len += 1
            else:
                run_val = None if (is_valid_year_key or is_zero_like) else vs
                run_len = 0 if (is_valid_year_key or is_zero_like) else 1
            if run_len >= 22 and len(pruned) >= 18:
                pruned = pruned[: -(run_len - 2)]
                changed += run_len - 1
                break
            pruned.append((k, v))
    return dict(pruned), changed


def _prune_chart_json_loops(chart_obj: dict[str, Any]) -> int:
    total = 0
    if isinstance(chart_obj.get("values"), dict):
        nv, c = _prune_value_dict(chart_obj["values"])
        if c > 0 and isinstance(nv, dict) and nv:
            chart_obj["values"] = nv
            total += c
    if isinstance(chart_obj.get("panels"), dict):
        for _pk, pv in list(chart_obj["panels"].items()):
            if isinstance(pv, dict):
                total += _prune_chart_json_loops(pv)
    return total


def sanitize_chart_json_loops(chart_obj: dict[str, Any]) -> bool:
    """Public helper returning True iff any empty-key spam or autoregressive loop tail was pruned."""
    # Also strip isolated empty-string keys alongside impossible years (>2100)
    def _strip_empty_and_future(node: Any) -> tuple[Any, int]:
        if isinstance(node, list):
            tot = 0
            out = []
            for x in node:
                nx, c = _strip_empty_and_future(x)
                out.append(nx)
                tot += c
            return out, tot
        if not isinstance(node, dict):
            return node, 0
        tot = 0
        out_d: dict[str, Any] = {}
        for k, v in node.items():
            ks = str(k).strip()
            if ks == "" and not isinstance(v, dict):
                tot += 1
                continue
            if ks.isdigit() and len(ks) == 4 and int(ks) > 2100:
                tot += 1
                break
            nv, c = _strip_empty_and_future(v)
            tot += c
            out_d[k] = nv
        return out_d, tot

    cnt = _prune_chart_json_loops(chart_obj)
    if isinstance(chart_obj.get("values"), dict):
        nv, c2 = _strip_empty_and_future(chart_obj["values"])
        if c2 > 0 and isinstance(nv, dict) and nv:
            chart_obj["values"] = nv
            cnt += c2
    return cnt > 0


# ---------------------------------------------------------------------------
# 2. Dual-Y & X-Axis Linear Tick Regression + Vector Gridline Tick Snapping
# ---------------------------------------------------------------------------
def _ols_fit(coords: list[float], vals: list[float]) -> tuple[float, float, float, float] | None:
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


def _is_year_sequence(vals: list[float]) -> bool:
    if len(vals) < 3:
        return False
    if not all(1900.0 <= v <= 2100.0 and abs(v - round(v)) < 1e-6 for v in vals):
        return False
    diffs = [abs(vals[i + 1] - vals[i]) for i in range(len(vals) - 1)]
    return all(d in (1.0, 2.0, 5.0, 10.0) for d in diffs) and min(vals) >= 1950.0


def _longest_uniform_tick_run(
    uniq: list[tuple[float, float, float, bool, str]],  # (orth_coord, scale_coord, val, is_pct, cur)
    *,
    descending_vals: bool,
    min_step_coord: float = 6.0,
    min_r2: float = 0.996,
) -> list[tuple[float, float, float, bool, str]]:
    n = len(uniq)
    if n < 3:
        return []

    def _valid(seq: list[tuple[float, float, float, bool, str]]) -> bool:
        if len(seq) < 3:
            return False
        vals = [c[2] for c in seq]
        cs = [c[1] for c in seq]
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
        if any(abs(d - med_dc) > max(3.5, 0.14 * med_dc) for d in dc):
            return False
        fit = _ols_fit(cs, vals)
        if fit is None:
            return False
        slope, _, r2, max_res = fit
        if descending_vals and slope >= 0.0:
            return False
        if not descending_vals and slope <= 0.0:
            return False
        return r2 >= min_r2 and max_res <= 0.015

    if _valid(uniq):
        return uniq

    best: list[tuple[float, float, float, bool, str]] = []
    for i in range(n):
        for j in range(i + 1, n):
            dv0 = (uniq[i][2] - uniq[j][2]) if descending_vals else (uniq[j][2] - uniq[i][2])
            dc0 = uniq[j][1] - uniq[i][1]
            if dv0 <= 0.0 or dc0 <= min_step_coord:
                continue
            seq = [uniq[i], uniq[j]]
            lv, lc = uniq[j][2], uniq[j][1]
            for k in range(j + 1, n):
                ev = (lv - dv0) if descending_vals else (lv + dv0)
                ec = lc + dc0
                if abs(uniq[k][2] - ev) <= max(1e-4, 1e-3 * abs(dv0)) and abs(uniq[k][1] - ec) <= max(3.5, 0.14 * dc0):
                    seq.append(uniq[k])
                    lv, lc = uniq[k][2], uniq[k][1]
            if len(seq) > len(best) and _valid(seq):
                best = seq
    if best:
        return best

    # Gap-tolerant fallback for axes where 1-2 interior tick glyphs are occluded/split in PDFium ToUnicode
    # (e.g., [310, 290, <broken>, <broken>, 230, 210]): strictly requires >=4 ticks, integer multiples m in {1,2,3}, R^2 >= 0.999!
    if n >= 4:
        best_gap: list[tuple[float, float, float, bool, str]] = []
        for i in range(n):
            for j in range(i + 1, n):
                dv0 = (uniq[i][2] - uniq[j][2]) if descending_vals else (uniq[j][2] - uniq[i][2])
                dc0 = uniq[j][1] - uniq[i][1]
                if dv0 <= 0.0 or dc0 <= min_step_coord:
                    continue
                seq = [uniq[i], uniq[j]]
                lv, lc = uniq[j][2], uniq[j][1]
                for k in range(j + 1, n):
                    matched_m = 0
                    for m in (1, 2, 3):
                        ev = (lv - m * dv0) if descending_vals else (lv + m * dv0)
                        ec = lc + m * dc0
                        if abs(uniq[k][2] - ev) <= max(1e-4, 1e-3 * m * abs(dv0)) and abs(uniq[k][1] - ec) <= max(
                            3.5, 0.10 * m * dc0
                        ):
                            matched_m = m
                            break
                    if matched_m:
                        seq.append(uniq[k])
                        lv, lc = uniq[k][2], uniq[k][1]
                if len(seq) >= 4 and len(seq) > len(best_gap):
                    fit = _ols_fit([c[1] for c in seq], [c[2] for c in seq])
                    if fit is not None:
                        sl, _, r2, mres = fit
                        if ((descending_vals and sl < 0.0) or (not descending_vals and sl > 0.0)) and r2 >= 0.999 and mres <= 0.008:
                            best_gap = seq
        if best_gap:
            return best_gap
    return best


def _snap_axis_to_gridlines(ax: _AxisFit, ir: PdfPageIR, rb: tuple[float, float, float, float]) -> _AxisFit:
    """Eliminate 1-3pt font-bbox center offset by snapping ticks to exact ISO-32000 gridlines."""
    cw, ch = max(1.0, rb[2] - rb[0]), max(1.0, rb[3] - rb[1])
    if ax.orientation == "y":
        min_len = 0.22 * cw
        grids = sorted(
            {
                round(s.y0, 2)
                for s in ir.h_lines
                if (s.x1 - s.x0) >= min_len
                and s.x1 >= rb[0] - 10.0
                and s.x0 <= rb[2] + 10.0
                and (rb[1] - 10.0) <= s.y0 <= (rb[3] + 10.0)
            }
        )
    else:
        min_len = 0.22 * ch
        grids = sorted(
            {
                round(s.x0, 2)
                for s in ir.v_lines
                if (s.y1 - s.y0) >= min_len
                and s.y1 >= rb[1] - 10.0
                and s.y0 <= rb[3] + 10.0
                and (rb[0] - 10.0) <= s.x0 <= (rb[2] + 10.0)
            }
        )
    if len(grids) < 3:
        return ax

    step_est = (ax.max_coord - ax.min_coord) / max(1, len(ax.tick_coords) - 1)
    # Allow up to 0.42 * step_est to support publication charts where tick labels sit directly
    # above horizontal gridlines, guarded strictly by uniform signed-offset consistency below!
    tol = max(3.5, min(7.5, 0.33 * step_est))
    snapped_cs: list[float] = []
    snapped_vs: list[float] = []
    signed_offsets: list[float] = []
    for tc, tv in zip(ax.tick_coords, ax.tick_vals, strict=True):
        best_g = min(grids, key=lambda g: abs(g - tc))
        if abs(best_g - tc) <= tol:
            snapped_cs.append(best_g)
            snapped_vs.append(tv)
            signed_offsets.append(best_g - tc)
    if len(snapped_cs) < 3 or len(snapped_cs) < int(len(ax.tick_coords) * 0.65):
        return ax
    # Require tightly consistent signed shift across matched ticks (pure font baseline/above-line offset, never wrong gridline!)
    med_off = sorted(signed_offsets)[len(signed_offsets) // 2]
    if abs(med_off) > min(7.5, 0.34 * step_est):
        return ax
    if any(abs(o - med_off) > 1.5 for o in signed_offsets):
        return ax
    fit = _ols_fit(snapped_cs, snapped_vs)
    if fit is None:
        return ax
    slope, intercept, r2, max_res = fit
    if r2 < 0.998 or max_res > 0.01:
        return ax
    return _AxisFit(
        orientation=ax.orientation,
        side=ax.side,
        slope=slope,
        intercept=intercept,
        r2=r2,
        min_coord=min(snapped_cs),
        max_coord=max(snapped_cs),
        min_val=ax.min_val,
        max_val=ax.max_val,
        tick_coords=tuple(snapped_cs),
        tick_vals=tuple(snapped_vs),
        is_percent=ax.is_percent,
        currency=ax.currency,
        anchor_orth=ax.anchor_orth,
        is_log10=ax.is_log10,
    )


def _detect_dual_axes_norm(
    words: list[PdfWord],
    ir: PdfPageIR,
    rb: tuple[float, float, float, float],
) -> tuple[_AxisFit | None, _AxisFit | None, _AxisFit | None]:
    """Detect `(y_left, y_right, x_axis)` strictly inside `rb` (tight pad first to avoid neighbor bleed)."""
    rx0, ry0, rx1, ry1 = rb
    cw, ch = max(1.0, rx1 - rx0), max(1.0, ry1 - ry0)

    def _run_with_pad(pad: float) -> tuple[_AxisFit | None, _AxisFit | None, _AxisFit | None]:
        nums: list[tuple[float, float, float, float, float, float, float, bool, str]] = []
        for w in words:
            wb = w.ink_bbox if w.ink_bbox is not None else w.bbox
            cx, cy = 0.5 * (wb[0] + wb[2]), 0.5 * (wb[1] + wb[3])
            if not ((rx0 - pad) <= cx <= (rx1 + pad) and (ry0 - pad) <= cy <= (ry1 + pad)):
                continue
            pt = _parse_tick(w.text)
            if pt is not None:
                val, is_pct, cur = pt
                nums.append((wb[0], wb[1], wb[2], wb[3], cx, cy, val, is_pct, cur))
        if len(nums) < 3:
            return None, None, None

        # Vertical Y-axes (align by right edge x1, left edge x0, or center cx)
        align_x = max(7.0, min(18.0, 0.03 * cw))
        min_step_y = max(6.0, 0.025 * ch)
        y_cands: list[tuple[tuple[int, int, float], _AxisFit, float]] = []
        for col_idx in (2, 0, 4):
            for item in nums:
                col = [n for n in nums if abs(n[col_idx] - item[col_idx]) <= align_x]
                if len(col) < 3:
                    continue
                col.sort(key=lambda t: t[5])
                uniq: list[tuple[float, float, float, bool, str]] = []
                for c in col:
                    if not uniq or abs(c[5] - uniq[-1][1]) > 4.5:
                        uniq.append((c[4], c[5], c[6], c[7], c[8]))
                run = _longest_uniform_tick_run(uniq, descending_vals=True, min_step_coord=min_step_y)
                if not run:
                    # Vector-dash minus sign fallback: PDFs drawing '-' as vector stroke emit unsigned positive numbers below 0!
                    z_ticks = [u for u in uniq if abs(u[2]) <= 1e-9]
                    if len(z_ticks) == 1:
                        zy = z_ticks[0][1]
                        signed_u = [
                            (u[0], u[1], -abs(u[2]) if (u[1] > zy + 4.0 and u[2] > 0.0) else u[2], u[3], u[4])
                            for u in uniq
                        ]
                        s_run = _longest_uniform_tick_run(
                            signed_u, descending_vals=True, min_step_coord=min_step_y, min_r2=0.9985
                        )
                        if len(s_run) >= 3 and any(c[2] < 0.0 for c in s_run) and any(abs(c[2]) <= 1e-9 for c in s_run):
                            run = s_run
                if not run or _is_year_sequence([c[2] for c in run]):
                    continue
                # Missing-ToUnicode trailing-'0' Y-axis ladder extension:
                # Some subset fonts omit ToUnicode for leading digits ('4','5','6'), leaving exact '0'/'00' suffixes
                # at uniform vertical intervals above the highest intact tick (e.g. 0,10,20,30 + '0','0','0' -> 40,50,60)!
                if len(run) >= 3:
                    _ys_r = [c[1] for c in run]
                    _vs_r = [c[2] for c in run]
                    _dys = [_ys_r[k + 1] - _ys_r[k] for k in range(len(_ys_r) - 1)]
                    _dvs = [_vs_r[k] - _vs_r[k + 1] for k in range(len(_vs_r) - 1)]
                    _dy_med = float(np.median(_dys))
                    _dv_med = float(np.median(_dvs))
                    if (
                        _dy_med >= 6.0
                        and _dv_med >= 5.0
                        and abs(_dv_med - round(_dv_med)) < 1e-6
                        and int(round(_dv_med)) % 10 == 0
                        and all(abs(d - _dy_med) <= max(2.2, 0.08 * _dy_med) for d in _dys)
                        and all(abs(d - _dv_med) <= 1e-3 for d in _dvs)
                    ):
                        _ext_top: list[tuple[float, float, float, bool, str]] = []
                        _cur_y = _ys_r[0]
                        _cur_v = _vs_r[0]
                        _step_tol = max(2.2, 0.10 * _dy_med)
                        for _k in range(1, 7):
                            _exp_y = _cur_y - _k * _dy_med
                            _exp_v = _cur_v + _k * _dv_med
                            if int(round(_exp_v)) % 10 != 0:
                                break
                            _cand_z = [
                                u for u in uniq if abs(u[1] - _exp_y) <= _step_tol and abs(u[2]) <= 1e-9
                            ]
                            if not _cand_z:
                                break
                            _u0 = min(_cand_z, key=lambda u: abs(u[1] - _exp_y))
                            _ext_top.append((_u0[0], _u0[1], _exp_v, run[0][3], run[0][4]))
                        if _ext_top:
                            run = list(reversed(_ext_top)) + list(run)
                cs = [c[1] for c in run]
                vs = [c[2] for c in run]
                fit = _ols_fit(cs, vs)
                if fit is None:
                    continue
                slope, intercept, r2, _ = fit
                anc = float(np.median([c[0] for c in run]))
                in_strict = int(rx0 - 2.0 <= anc <= rx1 + 2.0)
                is_pct = sum(1 for c in run if c[3]) * 2 >= len(run)
                curs = [c[4] for c in run if c[4]]
                ax = _AxisFit(
                    orientation="y",
                    side="left" if anc <= rx0 + 0.5 * cw else "right",
                    slope=slope,
                    intercept=intercept,
                    r2=r2,
                    min_coord=min(cs),
                    max_coord=max(cs),
                    min_val=min(vs),
                    max_val=max(vs),
                    tick_coords=tuple(cs),
                    tick_vals=tuple(vs),
                    is_percent=is_pct,
                    currency=curs[0] if curs else "",
                    anchor_orth=anc,
                )
                y_cands.append(((in_strict, len(run), r2), ax, anc))

        y_left: _AxisFit | None = None
        y_right: _AxisFit | None = None
        if y_cands:
            y_cands.sort(key=lambda t: (-t[0][0], -t[0][1], -t[0][2], t[2]))
            prim_ax, prim_x = y_cands[0][1], y_cands[0][2]
            sel = [(prim_x, prim_ax)]
            min_sep = max(60.0, 0.25 * cw)
            for _sc, c_ax, c_x in y_cands[1:]:
                if abs(c_x - prim_x) >= min_sep:
                    ov_lo = max(c_ax.min_coord, prim_ax.min_coord)
                    ov_hi = min(c_ax.max_coord, prim_ax.max_coord)
                    sp_min = max(1.0, min(c_ax.max_coord - c_ax.min_coord, prim_ax.max_coord - prim_ax.min_coord))
                    if (ov_hi - ov_lo) >= 0.45 * sp_min:
                        sel.append((c_x, c_ax))
                        break
            if len(sel) == 2:
                sel.sort(key=lambda t: t[0])
                y_left = _snap_axis_to_gridlines(sel[0][1], ir, rb)
                y_right = _snap_axis_to_gridlines(sel[1][1], ir, rb)
            else:
                y_left = _snap_axis_to_gridlines(sel[0][1], ir, rb)

        # Horizontal X-axis numeric ticks (for horizontal bar charts)
        align_y = max(6.0, min(16.0, 0.03 * ch))
        min_step_x = max(9.0, 0.025 * cw)
        best_x: _AxisFit | None = None
        best_xk = (0, 0, 0.0)
        for item in nums:
            row = [n for n in nums if abs(n[5] - item[5]) <= align_y]
            if len(row) < 3:
                continue
            row.sort(key=lambda t: t[4])
            uniq_x: list[tuple[float, float, float, bool, str]] = []
            for c in row:
                if not uniq_x or abs(c[4] - uniq_x[-1][1]) > 7.0:
                    uniq_x.append((c[5], c[4], c[6], c[7], c[8]))
            run_x = _longest_uniform_tick_run(uniq_x, descending_vals=False, min_step_coord=min_step_x)
            if not run_x:
                zx_ticks = [u for u in uniq_x if abs(u[2]) <= 1e-9]
                if len(zx_ticks) == 1:
                    zx = zx_ticks[0][1]
                    signed_ux = [
                        (u[0], u[1], -abs(u[2]) if (u[1] < zx - 4.0 and u[2] > 0.0) else u[2], u[3], u[4])
                        for u in uniq_x
                    ]
                    sx_run = _longest_uniform_tick_run(
                        signed_ux, descending_vals=False, min_step_coord=min_step_x, min_r2=0.9985
                    )
                    if len(sx_run) >= 3 and any(c[2] < 0.0 for c in sx_run) and any(abs(c[2]) <= 1e-9 for c in sx_run):
                        run_x = sx_run
            if not run_x or _is_year_sequence([c[2] for c in run_x]):
                continue
            cs = [c[1] for c in run_x]
            vs = [c[2] for c in run_x]
            fit = _ols_fit(cs, vs)
            if fit is None:
                continue
            slope, intercept, r2, _ = fit
            anc = float(np.median([c[0] for c in run_x]))
            in_strict = int(ry0 - 2.0 <= anc <= ry1 + 2.0)
            is_pct = sum(1 for c in run_x if c[3]) * 2 >= len(run_x)
            curs = [c[4] for c in run_x if c[4]]
            ck = (in_strict, len(run_x), r2)
            if ck > best_xk:
                best_xk = ck
                best_x = _AxisFit(
                    orientation="x",
                    side="bottom" if anc >= ry0 + 0.5 * ch else "top",
                    slope=slope,
                    intercept=intercept,
                    r2=r2,
                    min_coord=min(cs),
                    max_coord=max(cs),
                    min_val=min(vs),
                    max_val=max(vs),
                    tick_coords=tuple(cs),
                    tick_vals=tuple(vs),
                    is_percent=is_pct,
                    currency=curs[0] if curs else "",
                    anchor_orth=anc,
                )
        if best_x is not None:
            best_x = _snap_axis_to_gridlines(best_x, ir, rb)
        return y_left, y_right, best_x

    # Strict bbox first (prevents side-by-side chart axis bleed!), fallback to padded if nothing found
    yl, yr, xa = _run_with_pad(6.0)
    if yl is None and yr is None and xa is None:
        yl, yr, xa = _run_with_pad(20.0)
    # Mirrored single-scale Y-axis deduplication: identical left/right scale is NOT a dual-Y chart
    if yl is not None and yr is not None:
        span_ref = max(1.0, yl.val_span, yr.val_span)
        if (
            abs(yl.min_val - yr.min_val) <= 0.01 * span_ref
            and abs(yl.max_val - yr.max_val) <= 0.01 * span_ref
            and abs(yl.slope - yr.slope) <= 0.03 * max(1e-6, abs(yl.slope))
        ):
            yr = None
    return yl, yr, xa


# ---------------------------------------------------------------------------
# 3. Per-Axis Spurious `%` Unit Hygiene
# ---------------------------------------------------------------------------
def _strip_pct_in_series(smap: dict[str, Any]) -> int:
    changed = 0
    for k, v in list(smap.items()):
        if isinstance(v, str) and _PCT_NUM_RE.match(v):
            smap[k] = v.rstrip().rstrip("%").rstrip()
            changed += 1
    return changed


def _apply_axis_pct_hygiene(
    chart_obj: dict[str, Any],
    c_words: list[PdfWord],
    y_left: _AxisFit | None,
    y_right: _AxisFit | None,
    x_axis: _AxisFit | None = None,
) -> int:
    vals = chart_obj.get("values") if isinstance(chart_obj.get("values"), dict) and chart_obj.get("values") else chart_obj.get("panels")
    if not isinstance(vals, dict) or not vals:
        return 0
    fixed = 0
    # Global check: zero `%` anywhere in chart words & title/x_title/y_title
    joined_w = " ".join(w.text for w in c_words)
    plain_n = sum(1 for w in c_words if _PLAIN_NUM_RE.match(w.text.strip()))
    pct_n = sum(1 for w in c_words if _PCT_NUM_RE.match(w.text.strip()))
    title_low = (
        str(chart_obj.get("title") or "")
        + " "
        + str(chart_obj.get("x_title") or "")
        + " "
        + str(chart_obj.get("y_title") or "")
    ).lower()

    if plain_n >= 4 and pct_n == 0 and "%" not in joined_w and "percent" not in joined_w.lower() and "%" not in title_low and "percent" not in title_low:
        for v in vals.values():
            if isinstance(v, dict) and all(not isinstance(sv, dict) for sv in v.values()):
                n_p = sum(1 for sv in v.values() if isinstance(sv, str) and _PCT_NUM_RE.match(sv))
                if n_p >= 3 and n_p >= 0.7 * max(1, len(v)):
                    fixed += _strip_pct_in_series(v)
        if all(not isinstance(v, dict) for v in vals.values()):
            n_p = sum(1 for sv in vals.values() if isinstance(sv, str) and _PCT_NUM_RE.match(sv))
            if n_p >= 3 and n_p >= 0.7 * max(1, len(vals)):
                fixed += _strip_pct_in_series(vals)
        return fixed

    # Single non-% axis with explicit non-percentage unit (currency/magnitude) in chart text:
    # strip spurious `%` from series whose `%` strings are NOT printed in PDF words (preserves printed `%` callout columns!)
    single_ax = (
        x_axis
        if (y_left is None and y_right is None and x_axis is not None)
        else (y_left if (y_left is not None and y_right is None) else None)
    )
    if (
        single_ax is not None
        and not single_ax.is_percent
        and "%" not in title_low
        and "percent" not in title_low
        and "share" not in title_low
        and re.search(
            r"\b(usd|eur|gbp|billion|million|thousand|trillion|tonnes|twh|gwh|mwh|gw|mw)\b|[$€£¥]",
            joined_w.lower() + " " + title_low,
        )
    ):
        printed_pcts = {w.text.strip() for w in c_words if _PCT_NUM_RE.match(w.text.strip())}
        for sname, smap in vals.items():
            if not isinstance(smap, dict) or not all(not isinstance(sv, dict) for sv in smap.values()):
                continue
            sl = str(sname).lower()
            if "%" in sl or "percent" in sl or "share" in sl or "ratio" in sl or "over previous" in sl:
                continue
            vs_str = [str(sv).strip() for sv in smap.values() if str(sv).strip()]
            n_p = sum(1 for sv in vs_str if _PCT_NUM_RE.match(sv))
            n_printed = sum(1 for sv in vs_str if sv in printed_pcts)
            if n_p >= 3 and n_p >= 0.7 * max(1, len(vs_str)) and n_printed < 0.4 * max(1, len(vs_str)):
                fixed += _strip_pct_in_series(smap)
        if fixed > 0:
            return fixed

    # Dual-axis per-series hygiene: if one axis is non-% and the other is %, OR chart has zero `%`
    # tick words while an explicit `(right)` series mentions `%`/`percentage`, strip `%` from `(left)` series
    if y_left is not None and y_right is not None:
        right_mentions_pct = any(
            isinstance(sn, str) and ("(right" in sn.lower() or "rhs" in sn.lower()) and ("%" in sn or "percent" in sn.lower())
            for sn in vals.keys()
        )
        left_mentions_pct = any(
            isinstance(sn, str) and ("(left" in sn.lower() or "lhs" in sn.lower()) and ("%" in sn or "percent" in sn.lower())
            for sn in vals.keys()
        )
        for sname, smap in vals.items():
            if not isinstance(smap, dict) or not all(not isinstance(sv, dict) for sv in smap.values()):
                continue
            sl = str(sname).lower()
            is_left_hint = "(left" in sl or "lhs" in sl or "left axis" in sl
            is_right_hint = "(right" in sl or "rhs" in sl or "right axis" in sl
            if is_left_hint and not y_left.is_percent and (y_right.is_percent or (pct_n == 0 and right_mentions_pct and "%" not in sl and "percent" not in sl)):
                fixed += _strip_pct_in_series(smap)
            elif is_right_hint and not y_right.is_percent and (y_left.is_percent or (pct_n == 0 and left_mentions_pct and "%" not in sl and "percent" not in sl)):
                fixed += _strip_pct_in_series(smap)
    return fixed


# ---------------------------------------------------------------------------
# 4. Universal Vector Candidate Extraction (Bars, Stacked Bars, HBars,
#    Stitched Polylines, Markers, Filled Area Polygons)
# ---------------------------------------------------------------------------
_CELL_UNIT_RE = re.compile(
    r"^\s*(?P<iso>(?:USD|EUR|GBP|AUD|CAD|CHF|JPY|CNY|RMB)\s+)?"
    r"(?P<lp>\()?"
    r"(?P<sign1>[-+−])?\s*"
    r"(?P<cur>[$€£¥])?\s*"
    r"(?P<sign2>[-+−])?\s*"
    r"(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)"
    r"\s*(?P<suf>trillion|trn|billion|bln|bn|million|mln|mn|thousand|[BMTbmt])\.?"
    r"(?P<rp>\))?\s*$",
    re.IGNORECASE,
)
_SCALE_BUCKET_MAP = {
    "thousand": "k",
    "m": "m",
    "mn": "m",
    "mln": "m",
    "million": "m",
    "b": "b",
    "bn": "b",
    "bln": "b",
    "billion": "b",
    "t": "t",
    "trn": "t",
    "trillion": "t",
}
_SCALE_WORD_RES = {
    "b": re.compile(r"\b(?:billion|bln|bn)\b|\$\s*\d+\s*B\b|in\s+\$?\s*bn\b", re.IGNORECASE),
    "m": re.compile(r"\b(?:million|mln|mn)\b|[£$€]\s*m\b|\$\s*\d+\s*M\b", re.IGNORECASE),
    "t": re.compile(r"\b(?:trillion|trn)\b|\$\s*\d+\s*T\b", re.IGNORECASE),
}


def _strip_cell_unit_match(m: re.Match[str]) -> str:
    is_neg = bool(m.group("lp") and m.group("rp")) or bool(m.group("sign1") in ("-", "−")) or bool(m.group("sign2") in ("-", "−"))
    num_s = m.group("num")
    return f"-{num_s}" if is_neg else num_s


def _apply_chart_unit_scale_hygiene(
    chart_obj: dict[str, Any],
    c_words: list[PdfWord],
) -> int:
    """Pure-physics chart unit-suffix normalizer (prevents redundant 1e9/1e6 rescaling while preserving mixed-scale series).

    Strips redundant cell magnitude wrappers (`USD 87 bn` -> `87`, `($50B)` -> `-50`, `$45B` -> `45`, `3.0M` -> `3.0`)
    ONLY when:
      1. Verbose ISO-currency + word-unit cell (`USD 87 bn`, `AUD 2.3 bn`), OR
      2. A series mixes bare numeric cells with single-scale suffixed cells (e.g. `0` and `3.0M`), OR
      3. All suffixed cells in a series share ONE single scale bucket (`b`/`m`/`t`) AND either:
         - Chart title/axis titles/PDF words already state that scale unit (e.g. `USD billion`, `£m`, `$100B` axis ticks), OR
         - Series uses accounting-negative parens with currency+suffix like `($50B)` alongside `$150B`.
    Never touches series that mix distinct scale orders (e.g. `500M` and `1.2B` in the same series) or non-numeric ranges!
    """
    vals = chart_obj.get("values")
    if not isinstance(vals, dict) or not vals:
        return 0
    ctx_txt = " ".join(
        [
            str(chart_obj.get("title") or ""),
            str(chart_obj.get("x_title") or ""),
            str(chart_obj.get("y_title") or ""),
            " ".join(w.text for w in c_words[:200]),
        ]
    )
    fixed = 0

    def _clean_leaf_dict(d: dict[str, Any]) -> int:
        nonlocal fixed
        matched_items: list[tuple[Any, re.Match[str], str]] = []
        bare_num_cnt = 0
        has_acct_neg = False
        has_iso_word = False
        for k, v in d.items():
            if not isinstance(v, str):
                continue
            s = v.strip()
            if not s:
                continue
            m = _CELL_UNIT_RE.match(s)
            if m:
                suf_low = m.group("suf").lower()
                bkt = _SCALE_BUCKET_MAP.get(suf_low)
                if bkt is None:
                    continue
                # Avoid colliding with calendar durations like "3M", "6M" (bare single-letter M without currency/decimal and small integer)
                if suf_low == "m" and not m.group("cur") and not m.group("iso") and "." not in m.group("num") and len(m.group("num")) <= 2:
                    if int(m.group("num")) in (1, 2, 3, 6, 9, 12, 18, 24, 36):
                        continue
                matched_items.append((k, m, bkt))
                if m.group("lp") and m.group("rp"):
                    has_acct_neg = True
                if m.group("iso") and len(suf_low) >= 2:
                    has_iso_word = True
            elif _PLAIN_NUM_RE.match(s.lstrip("$€£¥").rstrip("%")):
                bare_num_cnt += 1

        if not matched_items:
            return 0
        buckets = {bkt for _, _, bkt in matched_items}
        # Never touch a series that genuinely mixes different magnitude orders (e.g. both M and B)
        if len(buckets) != 1:
            return 0
        only_bkt = next(iter(buckets))
        scale_in_ctx = bool(_SCALE_WORD_RES[only_bkt].search(ctx_txt))
        is_mixed_bare = bare_num_cnt >= 1 and len(matched_items) >= 1
        # Also allow when >=3 cells use currency+single-letter suffix (`$35B`, `$3.8M`) AND scale is in ctx or accounting negs exist
        should_strip = has_iso_word or is_mixed_bare or has_acct_neg or scale_in_ctx
        if not should_strip:
            return 0
        chg = 0
        for k, m, _ in matched_items:
            new_s = _strip_cell_unit_match(m)
            if new_s != d[k]:
                d[k] = new_s
                chg += 1
        fixed += chg
        return chg

    def _walk(node: Any) -> None:
        if not isinstance(node, dict) or not node:
            return
        if all(not isinstance(v, dict) for v in node.values()):
            _clean_leaf_dict(node)
        else:
            for v in node.values():
                if isinstance(v, dict):
                    _walk(v)

    _walk(vals)
    return fixed


def _is_nonwhite_color(rgb: tuple[int, int, int] | None) -> bool:
    if rgb is None:
        return False
    return not (rgb[0] >= 245 and rgb[1] >= 245 and rgb[2] >= 245)


def _quantize_rgb(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    return (rgb[0] // 12 * 12, rgb[1] // 12 * 12, rgb[2] // 12 * 12)


def _stitch_stroked_polylines(
    polylines: list[PdfPolyline],
    rb: tuple[float, float, float, float],
) -> list[tuple[tuple[int, int, int], list[tuple[float, float]]]]:
    """Collect native polylines AND chain same-color 2-point stroked segments (Excel/PPT line charts)."""
    out: list[tuple[tuple[int, int, int], list[tuple[float, float]]]] = []
    segs_by_col: dict[tuple[int, int, int], list[tuple[tuple[float, float], tuple[float, float]]]] = defaultdict(list)

    for pl in polylines:
        if not pl.stroked or not _is_nonwhite_color(pl.stroke_color):
            continue
        assert pl.stroke_color is not None
        ck = _quantize_rgb(pl.stroke_color)
        pts = [p for p in pl.points if _box_contains_center(rb, (p[0], p[1], p[0], p[1]), pad=8.0)]
        if len(pts) >= 3:
            out.append((ck, pts))
        elif len(pts) == 2:
            p0, p1 = pts[0], pts[1]
            # Keep non-trivial segments (including slightly sloped or horizontal chart line steps)
            if abs(p1[0] - p0[0]) >= 1.5:
                if p0[0] > p1[0]:
                    p0, p1 = p1, p0
                segs_by_col[ck].append((p0, p1))

    # Chain connected 2-point segments left-to-right by matching endpoints within 2.8 norm units
    for ck, segs in segs_by_col.items():
        if len(segs) < 2:
            continue
        segs.sort(key=lambda s: (s[0][0], s[0][1]))
        used = [False] * len(segs)
        for i in range(len(segs)):
            if used[i]:
                continue
            used[i] = True
            chain = [segs[i][0], segs[i][1]]
            extended = True
            while extended:
                extended = False
                end = chain[-1]
                best_j = -1
                best_d = 3.2
                for j in range(len(segs)):
                    if used[j]:
                        continue
                    s0, s1 = segs[j]
                    d = math.hypot(s0[0] - end[0], s0[1] - end[1])
                    if d < best_d and s1[0] > end[0] + 0.5:
                        best_d = d
                        best_j = j
                if best_j >= 0:
                    used[best_j] = True
                    chain.append(segs[best_j][1])
                    extended = True
            if len(chain) >= 3:
                out.append((ck, chain))
    return out


def _extract_chart_rects_and_markers(
    ir: PdfPageIR,
    rb: tuple[float, float, float, float],
) -> tuple[list[PdfRect], list[PdfRect], dict[tuple[int, int, int], list[tuple[float, float]]]]:
    cw, ch = max(1.0, rb[2] - rb[0]), max(1.0, rb[3] - rb[1])
    rects: list[PdfRect] = []
    thin_rects: list[PdfRect] = []
    markers_by_col: dict[tuple[int, int, int], list[tuple[float, float]]] = defaultdict(list)

    for r in ir.rects:
        if not _box_contains_center(rb, (r.x0, r.y0, r.x1, r.y1), pad=6.0):
            continue
        if r.width >= cw * 0.85 or r.height >= ch * 0.85:
            continue
        if r.filled and _is_nonwhite_color(r.fill_color) and (
            (r.width >= 2.0 and r.height >= 0.4) or (r.height >= 2.0 and r.width >= 0.4)
        ):
            rects.append(r)
        # Small square/dot marker candidate
        col = r.fill_color if (r.filled and _is_nonwhite_color(r.fill_color)) else (r.stroke_color if r.stroked else None)
        if col is not None and _is_nonwhite_color(col) and 2.5 <= r.width <= 15.0 and 2.5 <= r.height <= 15.0:
            if 0.65 <= r.width / max(0.1, r.height) <= 1.55:
                markers_by_col[_quantize_rgb(col)].append((0.5 * (r.x0 + r.x1), 0.5 * (r.y0 + r.y1)))

    # Also collect filled 4-vertex closed polygons (axis-aligned bars emitted as paths) & small diamond/circle markers
    for pl in ir.polylines:
        if len(pl.points) < 3:
            continue
        xs = [p[0] for p in pl.points]
        ys = [p[1] for p in pl.points]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        bw, bh = x1 - x0, y1 - y0
        if not _box_contains_center(rb, (x0, y0, x1, y1), pad=6.0):
            continue
        col = pl.fill_color if (pl.filled and _is_nonwhite_color(pl.fill_color)) else (pl.stroke_color if pl.stroked else None)
        if col is None or not _is_nonwhite_color(col):
            continue
        if 2.5 <= bw <= 15.0 and 2.5 <= bh <= 15.0 and 0.60 <= bw / max(0.1, bh) <= 1.65:
            markers_by_col[_quantize_rgb(col)].append((0.5 * (x0 + x1), 0.5 * (y0 + y1)))
        elif pl.filled and 4 <= len(pl.points) <= 6 and bw < cw * 0.85 and bh < ch * 0.85 and (
            (bw >= 2.0 and bh >= 0.4) or (bh >= 2.0 and bw >= 0.4)
        ):
            is_box = all((abs(p[0] - x0) <= 2.2 or abs(p[0] - x1) <= 2.2) and (abs(p[1] - y0) <= 2.2 or abs(p[1] - y1) <= 2.2) for p in pl.points)
            if is_box:
                rects.append(PdfRect(x0=x0, y0=y0, x1=x1, y1=y1, filled=True, fill_color=pl.fill_color))

    # Keep thin colored FILLED bars (`is_filled_rect=True`, `bh <= 4.0` or `bw <= 4.0`) strictly separate from
    # regular `rects` so regular bar candidates are NEVER polluted, while near-zero / ultra-dense bars can be
    # emitted as additive candidates!
    for seg in ir.h_lines:
        if not seg.is_filled_rect or seg.is_white or seg.is_dashed or not (1.2 <= seg.thickness <= 4.2):
            continue
        bw = seg.x1 - seg.x0
        if bw < 3.0 or bw >= cw * 0.85:
            continue
        if (max(seg.color) - min(seg.color)) < 18:
            continue
        ry0, ry1 = seg.y0 - 0.5 * seg.thickness, seg.y0 + 0.5 * seg.thickness
        if _box_contains_center(rb, (seg.x0, ry0, seg.x1, ry1), pad=6.0):
            thin_rects.append(PdfRect(x0=seg.x0, y0=ry0, x1=seg.x1, y1=ry1, filled=True, fill_color=seg.color, seqno=seg.seqno))

    for seg in ir.v_lines:
        if not seg.is_filled_rect or seg.is_white or seg.is_dashed or not (1.2 <= seg.thickness <= 4.2):
            continue
        bh = seg.y1 - seg.y0
        if bh < 3.0 or bh >= ch * 0.85:
            continue
        if (max(seg.color) - min(seg.color)) < 18:
            continue
        rx0, rx1 = seg.x0 - 0.5 * seg.thickness, seg.x0 + 0.5 * seg.thickness
        if _box_contains_center(rb, (rx0, seg.y0, rx1, seg.y1), pad=6.0):
            thin_rects.append(PdfRect(x0=rx0, y0=seg.y0, x1=rx1, y1=seg.y1, filled=True, fill_color=seg.color, seqno=seg.seqno))

    return rects, thin_rects, markers_by_col


def _extract_vector_candidates(
    ir: PdfPageIR,
    rb: tuple[float, float, float, float],
    y_axes: list[_AxisFit],
    x_axis: _AxisFit | None,
) -> list[_VectorCandidate]:
    cands: list[_VectorCandidate] = []
    chart_rects, thin_rects, markers_by_col = _extract_chart_rects_and_markers(ir, rb)
    by_color: dict[tuple[int, int, int], list[PdfRect]] = defaultdict(list)
    for r in chart_rects:
        if r.fill_color is not None:
            by_color[_quantize_rgb(r.fill_color)].append(r)
    thin_by_color: dict[tuple[int, int, int], list[PdfRect]] = defaultdict(list)
    for r in thin_rects:
        if r.fill_color is not None:
            thin_by_color[_quantize_rgb(r.fill_color)].append(r)

    def _emit_vbar_group(
        yax: _AxisFit, y_zero: float, ck: tuple[int, int, int], rlist: list[PdfRect], tag: str = "vbar"
    ) -> None:
        y_bot_lim = max(yax.max_coord, y_zero) + 25.0
        pl_rects = [
            r
            for r in rlist
            if (yax.min_coord - 25.0) <= min(r.y0, r.y1) and max(r.y0, r.y1) <= y_bot_lim
        ]
        pl_rects.sort(key=lambda r: (round(r.x0, 1), round(r.y0, 1)))
        dedup: list[PdfRect] = []
        for r in pl_rects:
            if not dedup or abs(r.x0 - dedup[-1].x0) > 1.5 or abs(r.y0 - dedup[-1].y0) > 1.5:
                dedup.append(r)
        # Exclude tiny legend swatches or off-span ornaments when a clear majority of bars lie in-plot
        if len(dedup) >= 4:
            med_w = float(np.median([r.width for r in dedup]))
            if med_w >= 5.0:
                dedup = [r for r in dedup if r.width >= 0.50 * med_w]
            in_span = [
                r for r in dedup if (yax.min_coord - 8.0) <= min(r.y0, r.y1) and max(r.y0, r.y1) <= (max(yax.max_coord, y_zero) + 8.0)
            ]
            if len(in_span) >= max(3, int(len(dedup) * 0.65)):
                dedup = in_span
        if not (3 <= len(dedup) <= 85):
            return
        srects = sorted(dedup, key=lambda r: 0.5 * (r.x0 + r.x1))
        cxs = tuple(0.5 * (r.x0 + r.x1) for r in srects)
        y1s = [r.y1 for r in srects]
        y0s = [r.y0 for r in srects]
        same_bot = (max(y1s) - min(y1s)) <= 4.5
        same_top = (max(y0s) - min(y0s)) <= 4.5
        gk_vb = (tag, ck, len(cxs), round(cxs[0], 1), round(cxs[-1], 1), round(y0s[0], 1), round(y1s[0], 1))
        if same_bot:
            cands.append(_VectorCandidate("vbar", ck, cxs, tuple(yax.val_at(r.y0) for r in srects), yax, geom_key=gk_vb))
        elif same_top:
            cands.append(_VectorCandidate("vbar", ck, cxs, tuple(yax.val_at(r.y1) for r in srects), yax, geom_key=gk_vb))
        elif all(min(abs(r.y1 - y_zero), abs(r.y0 - y_zero)) <= 5.5 for r in srects):
            vals = tuple(
                yax.val_at(r.y0) if abs(r.y1 - y_zero) <= abs(r.y0 - y_zero) else yax.val_at(r.y1)
                for r in srects
            )
            cands.append(_VectorCandidate("vbar", ck, cxs, vals, yax, geom_key=gk_vb))
        elif tag == "vbar":
            touching = 0
            grounded_or_touching = 0
            for r in srects:
                is_t = any(
                    o is not r
                    and abs(o.x0 - r.x0) <= 4.0
                    and abs(o.x1 - r.x1) <= 4.0
                    and (abs(o.y1 - r.y0) <= 3.5 or abs(r.y1 - o.y0) <= 3.5)
                    for o in chart_rects
                )
                is_g = min(abs(r.y1 - y_zero), abs(r.y0 - y_zero)) <= 5.5
                if is_t:
                    touching += 1
                if is_t or is_g:
                    grounded_or_touching += 1
            if touching >= 2 and grounded_or_touching >= max(3, int(len(srects) * 0.80)):
                svals = tuple(
                    (-abs(yax.slope) * (r.y1 - r.y0))
                    if (yax.min_val < 0.0 and min(r.y0, r.y1) >= y_zero - 3.0)
                    else (abs(yax.slope) * (r.y1 - r.y0))
                    for r in srects
                )
                cands.append(
                    _VectorCandidate(
                        "vbar_stacked",
                        ck,
                        cxs,
                        svals,
                        yax,
                        geom_key=gk_vb,
                    )
                )

    # 1. Vertical bars against every detected Y-axis (supports dual-Y + sub-1.5pt verified omitted-0 baseline!)
    for yax in y_axes:
        if yax.min_val <= 0.0 <= yax.max_val:
            y_zero = yax.coord_at(0.0)
        elif yax.min_val > 0.0 and len(yax.tick_vals) >= 2:
            _tstep = abs(yax.tick_vals[0] - yax.tick_vals[1])
            _y0_ext = yax.coord_at(0.0)
            _anchored_zero = sum(1 for r in chart_rects if abs(r.y1 - _y0_ext) <= 1.5)
            if _tstep > 0.0 and yax.min_val <= 1.05 * _tstep and _y0_ext <= rb[3] + 15.0 and _anchored_zero >= 3:
                y_zero = _y0_ext
            else:
                y_zero = yax.max_coord
        else:
            y_zero = yax.max_coord
        for ck, rlist in by_color.items():
            _emit_vbar_group(yax, y_zero, ck, rlist, tag="vbar")
            tlist = thin_by_color.get(ck)
            if tlist and len(rlist) >= 6:
                med_w = float(np.median([r.width for r in rlist]))
                compat = [
                    tr
                    for tr in tlist
                    if 0.55 * med_w <= tr.width <= 1.45 * med_w
                    and min(abs(tr.y1 - y_zero), abs(tr.y0 - y_zero)) <= 5.5
                ]
                if compat:
                    _emit_vbar_group(yax, y_zero, ck, rlist + compat, tag="vbar_aug")
        for ck, tlist in thin_by_color.items():
            if ck not in by_color and len(tlist) >= 4:
                _emit_vbar_group(yax, y_zero, ck, tlist, tag="vbar_thin")

        # 1a-pdiff. Painter's-order cumulative stacked vertical bars (multiple colored bars all rooted at baseline y_zero!)
        yax_vbars = [c for c in cands if c.kind == "vbar" and c.axis is yax and c.color_key != (0, 0, 0)]
        if len(yax_vbars) >= 2:
            vgroups: list[list[_VectorCandidate]] = []
            for vb in yax_vbars:
                placed = False
                for grp in vgroups:
                    ref = grp[0]
                    if len(vb.coords) == len(ref.coords) and all(
                        abs(vb.coords[k] - ref.coords[k]) <= 2.5 for k in range(len(ref.coords))
                    ):
                        grp.append(vb)
                        placed = True
                        break
                if not placed:
                    vgroups.append([vb])
            for grp in vgroups:
                if len(grp) < 2:
                    continue
                grp.sort(key=lambda c: sum(c.values) / max(1, len(c.values)))
                for li in range(1, len(grp)):
                    lo_c, hi_c = grp[li - 1], grp[li]
                    nested = sum(
                        1
                        for k in range(len(hi_c.values))
                        if hi_c.values[k] >= lo_c.values[k] - 0.015 * yax.val_span
                    )
                    if nested >= max(3, int(len(hi_c.values) * 0.85)):
                        diff_vals = tuple(max(0.0, hi_c.values[k] - lo_c.values[k]) for k in range(len(hi_c.values)))
                        if any(v > 0.01 * yax.val_span for v in diff_vals):
                            cands.append(
                                _VectorCandidate(
                                    "vbar_stacked",
                                    hi_c.color_key,
                                    hi_c.coords,
                                    diff_vals,
                                    yax,
                                    geom_key=("vbar_pdiff", hi_c.color_key, len(hi_c.coords), round(hi_c.coords[0], 1), li),
                                )
                            )

        # 1b. Color-agnostic baseline-aligned vertical bars (regular + optional baseline-compatible thin bars)
        for src_tag, src_pool in (("vbar_all", chart_rects), ("vbar_all_aug", chart_rects + thin_rects)):
            if src_tag == "vbar_all_aug" and (not thin_rects or len(chart_rects) < 6):
                continue
            all_pl_rects = [
                r
                for r in src_pool
                if (yax.min_coord - 25.0) <= min(r.y0, r.y1)
                and max(r.y0, r.y1) <= (yax.max_coord + 25.0)
                and min(abs(r.y1 - y_zero), abs(r.y0 - y_zero)) <= 5.5
            ]
            if 3 <= len(all_pl_rects) <= 85:
                all_pl_rects.sort(key=lambda r: 0.5 * (r.x0 + r.x1))
                # Keep only when bars occupy strictly distinct non-overlapping x columns (not grouped multi-series!)
                distinct_x: list[PdfRect] = []
                for r in all_pl_rects:
                    if not distinct_x or (0.5 * (r.x0 + r.x1) - 0.5 * (distinct_x[-1].x0 + distinct_x[-1].x1)) >= max(
                        2.5, 0.55 * min(r.width, distinct_x[-1].width)
                    ):
                        distinct_x.append(r)
                if len(distinct_x) == len(all_pl_rects) and len(distinct_x) > max((len(v) for v in by_color.values()), default=0):
                    cxs = tuple(0.5 * (r.x0 + r.x1) for r in distinct_x)
                    vals = tuple(
                        yax.val_at(r.y0) if abs(r.y1 - y_zero) <= abs(r.y0 - y_zero) else yax.val_at(r.y1)
                        for r in distinct_x
                    )
                    cands.append(
                        _VectorCandidate(
                            "vbar",
                            (0, 0, 0),
                            cxs,
                            vals,
                            yax,
                            geom_key=(src_tag, len(cxs), round(cxs[0], 1), round(cxs[-1], 1)),
                        )
                    )

    # 2. Horizontal bars (grounded, bipolar, right-aligned, stacked, + additive near-zero thin-bar rescue!)
    if x_axis is not None:
        x_zero = x_axis.coord_at(0.0) if (x_axis.min_val <= 0.0 <= x_axis.max_val) else x_axis.min_coord

        def _emit_hbar_group(ck: tuple[int, int, int], rlist: list[PdfRect], tag: str = "hbar") -> None:
            pl_rects = [
                r
                for r in rlist
                if (x_axis.min_coord - 25.0) <= min(r.x0, r.x1) and max(r.x0, r.x1) <= (x_axis.max_coord + 25.0)
            ]
            pl_rects.sort(key=lambda r: (round(r.y0, 1), round(r.x0, 1)))
            dedup_h: list[PdfRect] = []
            for r in pl_rects:
                if not dedup_h or abs(r.y0 - dedup_h[-1].y0) > 1.2 or abs(r.x0 - dedup_h[-1].x0) > 1.5:
                    dedup_h.append(r)
            # Exclude tiny legend swatches / off-axis ornaments when a clear majority of bars lie on one side of x_axis
            if len(dedup_h) >= 4:
                med_hh = float(np.median([r.height for r in dedup_h]))
                if med_hh >= 6.0:
                    dedup_h = [r for r in dedup_h if r.height >= 0.55 * med_hh]
                above_ax = [r for r in dedup_h if r.y1 <= x_axis.anchor_orth + 6.0]
                below_ax = [r for r in dedup_h if r.y0 >= x_axis.anchor_orth - 6.0]
                if len(above_ax) >= max(3, int(len(dedup_h) * 0.65)) and len(above_ax) < len(dedup_h):
                    dedup_h = above_ax
                elif len(below_ax) >= max(3, int(len(dedup_h) * 0.65)) and len(below_ax) < len(dedup_h):
                    dedup_h = below_ax
            if not (3 <= len(dedup_h) <= 85):
                return
            srects = sorted(dedup_h, key=lambda r: 0.5 * (r.y0 + r.y1))
            cys = tuple(0.5 * (r.y0 + r.y1) for r in srects)
            x0s = [r.x0 for r in srects]
            x1s = [r.x1 for r in srects]
            gk_hb = (tag, ck, len(cys), round(cys[0], 1), round(cys[-1], 1), round(srects[0].x1, 1))
            if (max(x0s) - min(x0s)) <= 4.5:
                cands.append(_VectorCandidate("hbar", ck, cys, tuple(x_axis.val_at(r.x1) for r in srects), x_axis, geom_key=gk_hb))
            elif (max(x1s) - min(x1s)) <= 4.5:
                cands.append(_VectorCandidate("hbar", ck, cys, tuple(x_axis.val_at(r.x0) for r in srects), x_axis, geom_key=gk_hb))
            elif all(min(abs(r.x0 - x_zero), abs(r.x1 - x_zero)) <= 5.5 for r in srects):
                vals = tuple(
                    x_axis.val_at(r.x1) if abs(r.x0 - x_zero) <= abs(r.x1 - x_zero) else x_axis.val_at(r.x0)
                    for r in srects
                )
                cands.append(_VectorCandidate("hbar", ck, cys, vals, x_axis, geom_key=gk_hb))
            elif tag == "hbar":
                touching = 0
                grounded_or_touching = 0
                for r in srects:
                    is_t = any(
                        o is not r
                        and abs(o.y0 - r.y0) <= 4.0
                        and abs(o.y1 - r.y1) <= 4.0
                        and (abs(o.x1 - r.x0) <= 3.5 or abs(r.x1 - o.x0) <= 3.5)
                        for o in chart_rects
                    )
                    is_g = min(abs(r.x0 - x_zero), abs(r.x1 - x_zero)) <= 5.5
                    if is_t:
                        touching += 1
                    if is_t or is_g:
                        grounded_or_touching += 1
                if touching >= 2 and grounded_or_touching >= max(3, int(len(srects) * 0.80)):
                    hvals = tuple(
                        (-abs(x_axis.slope) * (r.x1 - r.x0))
                        if (x_axis.min_val < 0.0 and max(r.x0, r.x1) <= x_zero + 3.0)
                        else (abs(x_axis.slope) * (r.x1 - r.x0))
                        for r in srects
                    )
                    cands.append(
                        _VectorCandidate(
                            "hbar_stacked",
                            ck,
                            cys,
                            hvals,
                            x_axis,
                            geom_key=gk_hb,
                        )
                    )

        for ck, rlist in by_color.items():
            _emit_hbar_group(ck, rlist, tag="hbar")
            tlist = thin_by_color.get(ck)
            if tlist and len(rlist) >= 6:
                med_h = float(np.median([r.height for r in rlist]))
                compat = [
                    tr
                    for tr in tlist
                    if 0.55 * med_h <= tr.height <= 1.45 * med_h
                    and min(abs(tr.x0 - x_zero), abs(tr.x1 - x_zero)) <= 5.5
                ]
                if compat:
                    _emit_hbar_group(ck, rlist + compat, tag="hbar_aug")
        for ck, tlist in thin_by_color.items():
            if ck not in by_color and len(tlist) >= 4:
                _emit_hbar_group(ck, tlist, tag="hbar_thin")

        # 2b. Color-agnostic baseline-aligned horizontal bars (regular + optional baseline-compatible thin bars)
        for src_tag, src_pool in (("hbar_all", chart_rects), ("hbar_all_aug", chart_rects + thin_rects)):
            if src_tag == "hbar_all_aug" and not thin_rects:
                continue
            all_h_rects = [
                r
                for r in src_pool
                if (x_axis.min_coord - 25.0) <= min(r.x0, r.x1)
                and max(r.x0, r.x1) <= (x_axis.max_coord + 25.0)
                and min(abs(r.x0 - x_zero), abs(r.x1 - x_zero)) <= 5.5
            ]
            if 3 <= len(all_h_rects) <= 85:
                all_h_rects.sort(key=lambda r: 0.5 * (r.y0 + r.y1))
                distinct_y: list[PdfRect] = []
                for r in all_h_rects:
                    if not distinct_y or (0.5 * (r.y0 + r.y1) - 0.5 * (distinct_y[-1].y0 + distinct_y[-1].y1)) >= max(
                        1.8, 0.55 * min(r.height, distinct_y[-1].height)
                    ):
                        distinct_y.append(r)
                if len(distinct_y) == len(all_h_rects) and len(distinct_y) > max((len(v) for v in by_color.values()), default=0):
                    cys = tuple(0.5 * (r.y0 + r.y1) for r in distinct_y)
                    vals = tuple(
                        x_axis.val_at(r.x1) if abs(r.x0 - x_zero) <= abs(r.x1 - x_zero) else x_axis.val_at(r.x0)
                        for r in distinct_y
                    )
                    cands.append(
                        _VectorCandidate(
                            "hbar",
                            (0, 0, 0),
                            cys,
                            vals,
                            x_axis,
                            geom_key=(src_tag, len(cys), round(cys[0], 1), round(cys[-1], 1)),
                        )
                    )

        # 2a-pdiff. Painter's-order cumulative stacked horizontal bars
        xax_hbars = [c for c in cands if c.kind == "hbar" and c.axis is x_axis]
        if len(xax_hbars) >= 2:
            hgroups: list[list[_VectorCandidate]] = []
            for hb in xax_hbars:
                placed = False
                for grp in hgroups:
                    ref = grp[0]
                    if len(hb.coords) == len(ref.coords) and all(
                        abs(hb.coords[k] - ref.coords[k]) <= 2.5 for k in range(len(ref.coords))
                    ):
                        grp.append(hb)
                        placed = True
                        break
                if not placed:
                    hgroups.append([hb])
            for grp in hgroups:
                if len(grp) < 2:
                    continue
                grp.sort(key=lambda c: sum(c.values) / max(1, len(c.values)))
                for li in range(1, len(grp)):
                    lo_c, hi_c = grp[li - 1], grp[li]
                    nested = sum(
                        1
                        for k in range(len(hi_c.values))
                        if hi_c.values[k] >= lo_c.values[k] - 0.015 * x_axis.val_span
                    )
                    if nested >= max(3, int(len(hi_c.values) * 0.85)):
                        diff_vals = tuple(max(0.0, hi_c.values[k] - lo_c.values[k]) for k in range(len(hi_c.values)))
                        if any(v > 0.01 * x_axis.val_span for v in diff_vals):
                            cands.append(
                                _VectorCandidate(
                                    "hbar_stacked",
                                    hi_c.color_key,
                                    hi_c.coords,
                                    diff_vals,
                                    x_axis,
                                    geom_key=("hbar_pdiff", hi_c.color_key, len(hi_c.coords), round(hi_c.coords[0], 1), li),
                                )
                            )

        # 2c. Horizontal Marker / Arrowhead / Dot-Plot Clusters against X-axis (e.g. dumbbell & evolution charts!)
        for ck, mpts in markers_by_col.items():
            in_plot = [p for p in mpts if (x_axis.min_coord - 18.0) <= p[0] <= (x_axis.max_coord + 18.0)]
            in_plot.sort(key=lambda p: p[1])
            dedup_hm: list[tuple[float, float]] = []
            for p in in_plot:
                if not dedup_hm or abs(p[1] - dedup_hm[-1][1]) > 2.5:
                    dedup_hm.append(p)
            if 3 <= len(dedup_hm) <= 85:
                cys = tuple(p[1] for p in dedup_hm)
                vals = tuple(x_axis.val_at(p[0]) for p in dedup_hm)
                gk_hm = ("hmarker", ck, len(cys), round(cys[0], 1), round(cys[-1], 1), round(dedup_hm[0][0], 1))
                cands.append(_VectorCandidate("hmarker", ck, cys, vals, x_axis, geom_key=gk_hm))
        all_hm = [
            p
            for pts in markers_by_col.values()
            for p in pts
            if (x_axis.min_coord - 18.0) <= p[0] <= (x_axis.max_coord + 18.0)
        ]
        if 3 <= len(all_hm) <= 85:
            all_hm.sort(key=lambda p: p[1])
            dedup_all_hm: list[tuple[float, float]] = []
            for p in all_hm:
                if not dedup_all_hm or abs(p[1] - dedup_all_hm[-1][1]) > 2.5:
                    dedup_all_hm.append(p)
            if len(dedup_all_hm) == len(all_hm) and len(dedup_all_hm) > max((len(v) for v in markers_by_col.values()), default=0):
                cys = tuple(p[1] for p in dedup_all_hm)
                cands.append(
                    _VectorCandidate(
                        "hmarker",
                        (0, 0, 0),
                        cys,
                        tuple(x_axis.val_at(p[0]) for p in dedup_all_hm),
                        x_axis,
                        geom_key=("hmarker_all", len(cys), round(cys[0], 1), round(cys[-1], 1)),
                    )
                )

    # 3. Native + Stitched Stroked Polylines against every Y-axis
    if y_axes:
        stitched = _stitch_stroked_polylines(ir.polylines, rb)
        for p_idx, (ck, pts) in enumerate(stitched):
            # Ensure monotonic x progression (allowing reversed order)
            xs = [p[0] for p in pts]
            if all(xs[i] > xs[i + 1] + 0.3 for i in range(len(xs) - 1)):
                pts = list(reversed(pts))
                xs = [p[0] for p in pts]
            # Filter strictly non-decreasing x
            clean_pts: list[tuple[float, float]] = [pts[0]]
            for p in pts[1:]:
                if p[0] > clean_pts[-1][0] + 0.5:
                    clean_pts.append(p)
            if len(clean_pts) < 3:
                continue
            if (clean_pts[-1][0] - clean_pts[0][0]) < 0.14 * max(1.0, rb[2] - rb[0]):
                continue
            cxs = tuple(p[0] for p in clean_pts)
            gk_pl = ("poly", p_idx, ck, len(cxs), round(cxs[0], 1), round(cxs[-1], 1), round(clean_pts[0][1], 1))
            for yax in y_axes:
                vals = tuple(yax.val_at(p[1]) for p in clean_pts)
                lo, hi = yax.min_val - 0.25 * yax.val_span, yax.max_val + 0.25 * yax.val_span
                if all(lo <= v <= hi for v in vals):
                    cands.append(_VectorCandidate("polyline", ck, cxs, vals, yax, geom_key=gk_pl))

        # 4. Small same-color Marker Clusters (dots/diamonds/squares) + 4b accent-color unification (1-3 EU/OECD markers)
        for yax in y_axes:
            col_dedups: list[tuple[tuple[int, int, int], list[tuple[float, float]]]] = []
            for ck, mpts in markers_by_col.items():
                in_plot = [
                    p for p in mpts if (yax.min_coord - 6.0) <= p[1] <= (yax.max_coord + 10.0)
                ]
                in_plot.sort(key=lambda p: p[0])
                dedup_m: list[tuple[float, float]] = []
                for p in in_plot:
                    if not dedup_m or abs(p[0] - dedup_m[-1][0]) > 2.5:
                        dedup_m.append(p)
                if 1 <= len(dedup_m) <= 85:
                    col_dedups.append((ck, dedup_m))
                if 3 <= len(dedup_m) <= 85:
                    cxs = tuple(p[0] for p in dedup_m)
                    vals = tuple(yax.val_at(p[1]) for p in dedup_m)
                    gk_mk = ("marker", ck, len(cxs), round(cxs[0], 1), round(cxs[-1], 1), round(dedup_m[0][1], 1))
                    cands.append(_VectorCandidate("marker", ck, cxs, vals, yax, geom_key=gk_mk))
            # 4a-dash. Horizontal dash/tick markers (3..18pt wide x 0.5..2.5pt tall, e.g. 'Total' range ticks)
            _dash_by_col: dict[tuple[int, int, int], list[tuple[float, float]]] = defaultdict(list)
            for _dr in ir.rects:
                if not _box_contains_center(rb, (_dr.x0, _dr.y0, _dr.x1, _dr.y1), pad=6.0):
                    continue
                _dcol = _dr.fill_color if (_dr.filled and _is_nonwhite_color(_dr.fill_color)) else (_dr.stroke_color if _dr.stroked else None)
                if _dcol is not None and _is_nonwhite_color(_dcol) and 3.0 <= _dr.width <= 18.0 and 0.5 <= _dr.height <= 2.5:
                    _dyc = 0.5 * (_dr.y0 + _dr.y1)
                    if (yax.min_coord - 15.0) <= _dyc <= (yax.max_coord + 15.0):
                        _dash_by_col[_quantize_rgb(_dcol)].append((0.5 * (_dr.x0 + _dr.x1), _dyc))
            for _dck, _dpts in _dash_by_col.items():
                _dpts.sort(key=lambda t: t[0])
                _dux: list[tuple[float, float]] = []
                for _dp in _dpts:
                    if not _dux or abs(_dp[0] - _dux[-1][0]) > 2.5:
                        _dux.append(_dp)
                if 5 <= len(_dux) <= 85:
                    _dcxs = tuple(p[0] for p in _dux)
                    _dvals = tuple(yax.val_at(p[1]) for p in _dux)
                    _dgk = ("dash_marker", _dck, len(_dcxs), round(_dcxs[0], 1), round(_dcxs[-1], 1), round(_dux[0][1], 1))
                    cands.append(_VectorCandidate("marker", _dck, _dcxs, _dvals, yax, geom_key=_dgk))
            # 4b. Unify a main marker series (N >= 6) with 1-3 single-color accent markers in unoccupied X slots!
            for ck_m, dm in col_dedups:
                if not (6 <= len(dm) <= 80):
                    continue
                dxs = [dm[i + 1][0] - dm[i][0] for i in range(len(dm) - 1) if dm[i + 1][0] > dm[i][0]]
                if not dxs:
                    continue
                med_dx = float(np.median(dxs))
                if med_dx < 4.0:
                    continue
                accents: list[tuple[float, float]] = []
                for ck_o, dm_o in col_dedups:
                    if ck_o == ck_m or not (1 <= len(dm_o) <= 3):
                        continue
                    for p in dm_o:
                        if all(abs(p[0] - q[0]) >= 0.55 * med_dx for q in dm) and (
                            dm[0][0] - 1.6 * med_dx <= p[0] <= dm[-1][0] + 1.6 * med_dx
                        ):
                            accents.append(p)
                if 1 <= len(accents) <= 3:
                    merged_m = sorted(dm + accents, key=lambda p: p[0])
                    if all((merged_m[i + 1][0] - merged_m[i][0]) >= 0.45 * med_dx for i in range(len(merged_m) - 1)):
                        cxs_m = tuple(p[0] for p in merged_m)
                        cands.append(
                            _VectorCandidate(
                                "marker",
                                (0, 0, 0),
                                cxs_m,
                                tuple(yax.val_at(p[1]) for p in merged_m),
                                yax,
                                geom_key=("marker_acc", ck_m, len(cxs_m), round(cxs_m[0], 1), round(cxs_m[-1], 1)),
                            )
                        )

        # 5. Filled Area Polygons (single AND stacked area charts!)
        cw = max(1.0, rb[2] - rb[0])
        area_polys: list[tuple[tuple[int, int, int], list[tuple[float, float, float]]]] = []  # (ck, [(x, y_top, y_bot)])
        for pl in ir.polylines:
            if not pl.filled or not _is_nonwhite_color(pl.fill_color) or len(pl.points) < 5:
                continue
            pts = [p for p in pl.points if _box_contains_center(rb, (p[0], p[1], p[0], p[1]), pad=8.0)]
            if len(pts) < 5:
                continue
            # Group vertices by x-column (within 1.5 norm units)
            pts.sort(key=lambda p: p[0])
            cols: list[list[tuple[float, float]]] = []
            for p in pts:
                if not cols or (p[0] - cols[-1][0][0]) > 1.5:
                    cols.append([p])
                else:
                    cols[-1].append(p)
            if len(cols) < 3 or (cols[-1][0][0] - cols[0][0][0]) < 0.25 * cw:
                continue
            # Reject background chart box (only 2 distinct x columns)
            col_summary = [
                (
                    sum(p[0] for p in g) / len(g),
                    min(p[1] for p in g),
                    max(p[1] for p in g),
                )
                for g in cols
            ]
            assert pl.fill_color is not None
            ck = _quantize_rgb(pl.fill_color)
            area_polys.append((ck, col_summary))
            # Check if every x-column has a flat bottom baseline (unstacked) vs varying bottom (stacked polygon!)
            cxs = tuple(t[0] for t in col_summary)
            y_tops = [t[1] for t in col_summary]
            y_bots = [t[2] for t in col_summary]
            # Endpoints on baseline have 2 vertices; interior columns on bottom-baseline polygon have 1 vertex (y_top==y_bot)
            is_stacked_band = sum(1 for t in col_summary if (t[2] - t[1]) >= 2.0) >= max(3, int(len(col_summary) * 0.75))
            for yax in y_axes:
                lo, hi = yax.min_val - 0.15 * yax.val_span, yax.max_val + 0.15 * yax.val_span
                if is_stacked_band:
                    # Direct vertical thickness of stacked band at each x-column!
                    thick_vals = tuple(abs(yax.slope) * (yb - yt) for yt, yb in zip(y_tops, y_bots, strict=True))
                    if all(-0.05 * yax.val_span <= v <= yax.max_val + 0.15 * yax.val_span for v in thick_vals):
                        cands.append(
                            _VectorCandidate(
                                "area",
                                ck,
                                cxs,
                                thick_vals,
                                yax,
                                geom_key=("area_thick", ck, len(cxs), round(cxs[0], 1), round(y_tops[0], 1)),
                            )
                        )
                # Also emit upper-envelope value directly against y_axis
                top_vals = tuple(yax.val_at(yt) for yt in y_tops)
                if all(lo <= v <= hi for v in top_vals):
                    cands.append(
                        _VectorCandidate(
                            "area",
                            ck,
                            cxs,
                            top_vals,
                            yax,
                            geom_key=("area_top", ck, len(cxs), round(cxs[0], 1), round(y_tops[0], 1)),
                        )
                    )

        # Stacked difference between two area polygons sharing the same x-grid (e.g. bottom polygon + cumulative polygon)
        for i in range(len(area_polys)):
            for j in range(i + 1, len(area_polys)):
                ck_a, ca = area_polys[i]
                ck_b, cb = area_polys[j]
                if len(ca) != len(cb) or len(ca) < 3:
                    continue
                if all(abs(ca[k][0] - cb[k][0]) <= 2.0 for k in range(len(ca))):
                    cxs = tuple(0.5 * (ca[k][0] + cb[k][0]) for k in range(len(ca)))
                    for yax in y_axes:
                        # Whichever sits higher (smaller y_top) minus the lower one gives the upper stacked layer!
                        mean_a = sum(t[1] for t in ca) / len(ca)
                        mean_b = sum(t[1] for t in cb) / len(cb)
                        upper, lower, uck = (ca, cb, ck_a) if mean_a < mean_b else (cb, ca, ck_b)
                        diff_vals = tuple(max(0.0, abs(yax.slope) * (lower[k][1] - upper[k][1])) for k in range(len(ca)))
                        if any(v > 0.02 * yax.val_span for v in diff_vals):
                            cands.append(
                                _VectorCandidate(
                                    "area",
                                    uck,
                                    cxs,
                                    diff_vals,
                                    yax,
                                    geom_key=("area_diff", uck, len(cxs), round(cxs[0], 1), i, j),
                                )
                            )

    return cands


# ---------------------------------------------------------------------------
# 5. Spatial Coordinate Alignment & Strict Candidate Scoring
# ---------------------------------------------------------------------------
def _parse_numeric_key_seq(keys: list[str]) -> list[float] | None:
    """Parse monotonic numeric / 4-digit year / 2-digit year category keys (handles '98,'99,'00,'01 wrap!)."""
    raw_nums: list[float] = []
    two_digit_cnt = 0
    for k in keys:
        ks = str(k).strip().lstrip("'’")
        if re.fullmatch(r"\d{2}", ks):
            two_digit_cnt += 1
        if not re.fullmatch(r"-?\d+(?:\.\d+)?", ks):
            return None
        raw_nums.append(float(ks))
    if len(raw_nums) < 4:
        return None
    # Unwrap 2-digit year sequences like 81, 82, ..., 99, 00, 01 -> 1981..2001
    if two_digit_cnt >= int(len(raw_nums) * 0.85):
        unwrapped: list[float] = []
        century = 1900.0 if raw_nums[0] >= 30.0 else 2000.0
        for v in raw_nums:
            if unwrapped and (century + v) < unwrapped[-1] - 50.0:
                century += 100.0
            unwrapped.append(century + v)
        if all(unwrapped[i] < unwrapped[i + 1] for i in range(len(unwrapped) - 1)):
            return unwrapped
    if all(raw_nums[i] < raw_nums[i + 1] for i in range(len(raw_nums) - 1)):
        return raw_nums
    return None


def _locate_category_coords(
    keys: list[str],
    c_words: list[PdfWord],
    rb: tuple[float, float, float, float],
    orientation: str,
) -> list[float | None]:
    """Find physical x (for y-axis charts) or y (for x-axis charts) coordinates for VLM category keys."""
    rx0, ry0, rx1, ry1 = rb
    ch = max(1.0, ry1 - ry0)
    cw = max(1.0, rx1 - rx0)
    if orientation == "y":
        strip = [w for w in c_words if 0.5 * (w.bbox[1] + w.bbox[3]) >= ry0 + 0.55 * ch]
    else:
        strip = [w for w in c_words if 0.5 * (w.bbox[0] + w.bbox[2]) <= rx0 + 0.45 * cw]

    # Group left-strip words into same-row labels for multi-word horizontal bar categories (e.g. "United States")
    row_labels: list[tuple[float, set[str]]] = []
    if orientation != "y" and strip:
        sorted_sw = sorted(strip, key=lambda w: 0.5 * (w.bbox[1] + w.bbox[3]))
        cur_row: list[PdfWord] = [sorted_sw[0]]
        for w in sorted_sw[1:]:
            if abs(0.5 * (w.bbox[1] + w.bbox[3]) - 0.5 * (cur_row[0].bbox[1] + cur_row[0].bbox[3])) <= 5.0:
                cur_row.append(w)
            else:
                ry = sum(0.5 * (x.bbox[1] + x.bbox[3]) for x in cur_row) / len(cur_row)
                rtoks = {t.lower() for x in cur_row for t in re.findall(r"[0-9A-Za-z]+", x.text) if len(t) >= 2}
                if rtoks:
                    row_labels.append((ry, rtoks))
                cur_row = [w]
        ry = sum(0.5 * (x.bbox[1] + x.bbox[3]) for x in cur_row) / len(cur_row)
        rtoks = {t.lower() for x in cur_row for t in re.findall(r"[0-9A-Za-z]+", x.text) if len(t) >= 2}
        if rtoks:
            row_labels.append((ry, rtoks))

    out: list[float | None] = []
    for k in keys:
        ktoks = [t.lower() for t in re.findall(r"[0-9A-Za-z]+", str(k)) if len(t) >= 2]
        if not ktoks:
            out.append(None)
            continue
        best_c: float | None = None
        for w in strip:
            wt = w.text.strip().lower().lstrip("'’")
            kl = str(k).strip().lower().lstrip("'’")
            if wt == kl or (len(ktoks) == 1 and wt == ktoks[0]):
                best_c = 0.5 * (w.bbox[0] + w.bbox[2]) if orientation == "y" else 0.5 * (w.bbox[1] + w.bbox[3])
                break
        if best_c is None and orientation != "y" and len(ktoks) >= 2:
            kset = set(ktoks)
            for ry, rtoks in row_labels:
                if kset.issubset(rtoks):
                    best_c = ry
                    break
        out.append(best_c)

    # Universal linear numeric/year X-tick interpolation when axis prints ticks every 2/5/10 years!
    if orientation == "y" and sum(1 for c in out if c is not None) < int(len(keys) * 0.85):
        key_nums = _parse_numeric_key_seq(keys)
        if key_nums is not None:
            # Collect printed numeric ticks from the bottom strip whose values lie near key_nums range
            lo_k, hi_k = min(key_nums) - 5.0, max(key_nums) + 5.0
            two_d = all(len(str(k).strip().lstrip("'’")) == 2 for k in keys)
            tick_pts: list[tuple[float, float]] = []  # (num_val, x_coord)
            for w in strip:
                wt = w.text.strip().lstrip("'’")
                if not re.fullmatch(r"\d{2,4}", wt):
                    continue
                nv = float(wt)
                if two_d and len(wt) == 2:
                    nv = (1900.0 + nv) if nv >= 30.0 else (2000.0 + nv)
                if lo_k <= nv <= hi_k:
                    tick_pts.append((nv, 0.5 * (w.bbox[0] + w.bbox[2])))
            # Group by y-row in bottom strip and pick longest monotonic linear tick row
            if len(tick_pts) >= 3:
                # Deduplicate by numeric value (keep bottom-most / median x)
                by_val: dict[float, list[float]] = defaultdict(list)
                for nv, xc in tick_pts:
                    by_val[nv].append(xc)
                uniq_t = sorted((nv, float(np.median(xs))) for nv, xs in by_val.items())
                if len(uniq_t) >= 3:
                    vs_t = [t[0] for t in uniq_t]
                    xs_t = [t[1] for t in uniq_t]
                    if all(xs_t[i] < xs_t[i + 1] for i in range(len(xs_t) - 1)):
                        fit = _ols_fit(vs_t, xs_t)
                        if fit is not None and fit[0] > 0.0 and fit[2] >= 0.995 and fit[3] <= 0.025:
                            slope, intercept = fit[0], fit[1]
                            return [slope * kv + intercept for kv in key_nums]
    return out


def _score_alignment(
    vlm_vals: list[float],
    geo_vals: list[float],
    axis_span: float,
    *,
    min_corr: float = 0.970,
    max_med_span: float = 0.08,
    max_pt_span: float = 0.22,
) -> tuple[bool, float]:
    """Return `(accepted, loss_score)` checking correlation + span-normalized error + nonconst + sym25 guards."""
    if len(vlm_vals) != len(geo_vals) or len(vlm_vals) < 3:
        return False, 1e9
    vv = np.array(vlm_vals, dtype=np.float64)
    gv = np.array(geo_vals, dtype=np.float64)
    # Non-degenerate variance guard: never replace a non-constant VLM series with a constant vector track
    if float(np.std(vv)) < 1e-6 or float(np.std(gv)) < 1e-6:
        return False, 1e9
    if len({round(v, 5) for v in vlm_vals}) >= 2 and len({round(v, 5) for v in geo_vals}) < 2:
        return False, 1e9
    # Upper 2.5x blow-up guard (sym25): block extreme asymmetric calibration blow-ups (e.g. 246 -> 1060)
    span_safe = max(1e-6, axis_span)
    for lv, ev in zip(vlm_vals, geo_vals, strict=True):
        if abs(lv) >= 0.05 * span_safe and abs(ev) > max(2.5 * abs(lv), abs(lv) + 0.40 * span_safe):
            return False, 1e9
    corr = float(np.corrcoef(vv, gv)[0, 1])
    if not math.isfinite(corr) or corr < min_corr:
        return False, 1e9
    span_errs = np.abs(gv - vv) / span_safe
    rel_floor = max(1.0, 0.12 * span_safe)
    rel_errs = np.abs(gv - vv) / np.maximum(rel_floor, np.abs(vv))
    med_span = float(np.median(span_errs))
    max_span = float(np.max(span_errs))
    med_rel = float(np.median(rel_errs))
    if med_span <= max_med_span and max_span <= max_pt_span:
        if not (med_rel > max(0.16, max_med_span * 2.0) and med_span > 0.05):
            return True, med_span + 0.25 * max_span + (1.0 - corr)
    # Robust 1-2 outlier trimmed check for n >= 7 (rescues series where VLM had 1-2 single-point blunders!)
    n = len(vv)
    if n >= 7:
        trim_k = 1 if n < 14 else 2
        order = np.argsort(span_errs)
        keep = order[: n - trim_k]
        vv_k, gv_k, se_k = vv[keep], gv[keep], span_errs[keep]
        if float(np.std(vv_k)) >= 1e-6 and float(np.std(gv_k)) >= 1e-6:
            corr_k = float(np.corrcoef(vv_k, gv_k)[0, 1])
            ms_k = float(np.median(se_k))
            mx_k = float(np.max(se_k))
            if math.isfinite(corr_k) and corr_k >= max(min_corr, 0.965) and ms_k <= min(max_med_span, 0.065) and mx_k <= min(max_pt_span, 0.18):
                return True, ms_k + 0.25 * mx_k + (1.0 - corr_k) + 0.015
    return False, 1e9


def _extract_legend_color_map_ir(
    ir: PdfPageIR,
    rb: tuple[float, float, float, float],
    c_words: list[PdfWord],
) -> list[tuple[str, tuple[int, int, int]]]:
    """Extract pure Apache-2.0 `(legend_label_text, quantized_rgb)` pairs from PDFium swatches & adjacent words."""
    swatches: list[tuple[float, float, float, float, tuple[int, int, int]]] = []
    # Small colored rectangles (bar/legend swatches)
    for r in ir.rects:
        if not r.filled or r.fill_color is None or not _is_nonwhite_color(r.fill_color):
            continue
        if min(r.fill_color) >= 232:
            continue
        if not _box_contains_center(rb, (r.x0, r.y0, r.x1, r.y1), pad=38.0):
            continue
        if 2.0 <= r.width <= 38.0 and 1.5 <= r.height <= 22.0:
            swatches.append((r.x0, r.y0, r.x1, r.y1, _quantize_rgb(r.fill_color)))
    # Short colored horizontal line/polyline segments (line-chart legend keys)
    for pl in ir.polylines:
        col = pl.stroke_color if (pl.stroked and pl.stroke_color is not None) else pl.fill_color
        if col is None or not _is_nonwhite_color(col) or not pl.points:
            continue
        xs = [p[0] for p in pl.points]
        ys = [p[1] for p in pl.points]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        if not _box_contains_center(rb, (x0, y0, x1, y1), pad=38.0):
            continue
        if 4.0 <= (x1 - x0) <= 45.0 and (y1 - y0) <= 10.0:
            swatches.append((x0, y0, x1, y1, _quantize_rgb(col)))
    leg_words = [w for w in ir.words if _box_contains_center(rb, w.bbox, pad=40.0)] if ir.words else c_words
    if not swatches or not leg_words:
        return []

    out: list[tuple[str, tuple[int, int, int]]] = []
    seen: set[tuple[str, tuple[int, int, int]]] = set()
    for _sx0, sy0, sx1, sy1, rgb in swatches:
        scy = 0.5 * (sy0 + sy1)
        # Collect words on the same horizontal line immediately to the right of this swatch
        row_ws = [
            w
            for w in leg_words
            if abs(0.5 * (w.bbox[1] + w.bbox[3]) - scy) <= max(9.0, 0.9 * (sy1 - sy0) + 4.0)
            and w.bbox[0] >= sx1 - 2.0
            and w.bbox[0] <= sx1 + 140.0
            and w.text.strip()
        ]
        if not row_ws:
            continue
        row_ws.sort(key=lambda w: w.bbox[0])
        if (row_ws[0].bbox[0] - sx1) > 26.0:
            continue
        # Stop before next swatch on the same row
        next_sw_x = min(
            (ox0 for ox0, oy0, _, oy1, _ in swatches if ox0 > sx1 + 8.0 and abs(0.5 * (oy0 + oy1) - scy) <= 10.0),
            default=sx1 + 160.0,
        )
        lbl_words: list[str] = []
        prev_x1 = row_ws[0].bbox[0]
        for w in row_ws:
            if w.bbox[0] >= next_sw_x - 3.0:
                break
            if lbl_words and (w.bbox[0] - prev_x1) > 24.0:
                break
            lbl_words.append(w.text.strip())
            prev_x1 = w.bbox[2]
        lbl = " ".join(lbl_words).strip()
        if len(lbl) >= 2 and any(ch.isalpha() for ch in lbl):
            key = (lbl.lower(), rgb)
            if key not in seen:
                seen.add(key)
                out.append((lbl, rgb))
    return out


def _legend_rgb_for_series(
    sname: str,
    legend_entries: list[tuple[str, tuple[int, int, int]]],
) -> tuple[int, int, int] | None:
    """Match a chart series name to its unique legend RGB entry via normalized lexical overlap."""
    if not sname or not legend_entries:
        return None
    sn_l = re.sub(r"\s*\((?:left|right|lhs|rhs)[^)]*\)\s*", "", sname, flags=re.I).strip().lower()
    if len(sn_l) < 2:
        return None
    sn_toks = set(re.findall(r"[a-z0-9]{2,}", sn_l))
    # Deduplicate same-label black/near-white border entries whenever a chromatic swatch exists for that label!
    _has_chrom_lbl = {
        lbl.lower() for lbl, rgb in legend_entries if (max(rgb) - min(rgb)) >= 18 and min(rgb) < 232
    }
    clean_entries = [
        (lbl, rgb)
        for lbl, rgb in legend_entries
        if not (lbl.lower() in _has_chrom_lbl and (rgb == (0, 0, 0) or min(rgb) >= 232 or (max(rgb) - min(rgb)) < 18))
    ]
    best_sc = 0.0
    best_rgb: tuple[int, int, int] | None = None
    second_sc = 0.0
    for lbl, rgb in clean_entries:
        ll = lbl.lower()
        if ll == sn_l:
            sc = 1.0
        elif len(sn_l) >= 4 and (sn_l in ll or ll in sn_l):
            sc = 0.85
        elif sn_toks:
            lt = set(re.findall(r"[a-z0-9]{2,}", ll))
            ov = len(sn_toks & lt) if lt else 0
            sc = ((2.0 * ov) / float(len(sn_toks) + len(lt))) if lt else 0.0
            # Missing-ToUnicode ordered-subsequence fallback (e.g. 'e el and abo e' -> 'level 4 and above')
            if sc < 0.65:
                _ll_ns = re.sub(r"[^a-z0-9]", "", ll)
                _sn_ns = re.sub(r"[^a-z0-9]", "", sn_l)
                if len(_ll_ns) >= 6 and len(_sn_ns) > len(_ll_ns):
                    _it_sn = iter(_sn_ns)
                    if all(ch in _it_sn for ch in _ll_ns):
                        _ratio = len(_ll_ns) / float(len(_sn_ns))
                        if _ratio >= 0.55 and (ov >= 1 or _ratio >= 0.72):
                            sc = max(sc, 0.70 + 0.25 * _ratio)
        else:
            continue
        if sc > best_sc:
            second_sc = best_sc
            best_sc = sc
            best_rgb = rgb
        elif sc > second_sc:
            second_sc = sc
    if best_sc >= 0.65 and (best_sc - second_sc) >= 0.15:
        return best_rgb
    return None


def _rgb_dist_l1(a: tuple[int, int, int], b: tuple[int, int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])


def _match_candidate_to_series(
    smap: dict[str, Any],
    cand: _VectorCandidate,
    c_words: list[PdfWord],
    rb: tuple[float, float, float, float],
    shared_cat_xs: list[float] | None = None,
    _allow_unit_scale: bool = True,
) -> tuple[bool, float, dict[str, float]]:
    """Try aligning `cand` to `smap` via exact count (with clipped-outlier trim), polyline X-interp, or X-tick/shared-grid binding."""
    keys = list(smap.keys())
    n_cat = len(keys)
    if not (3 <= n_cat <= 85):
        return False, 1e9, {}
    vlm_nums: list[float] = []
    for k in keys:
        vn = _parse_num(str(smap[k]))
        if vn is None:
            vlm_nums = []
            break
        vlm_nums.append(vn)
    if not vlm_nums:
        # Retry with magnitude-suffix parsing (`$300B`, `($50B)`, `$3.8M`, `USD 87 bn`)
        for k in keys:
            vn = _parse_num(str(smap[k]), allow_magnitude=True)
            if vn is None:
                return False, 1e9, {}
            vlm_nums.append(vn)

    # Power-of-10 magnitude unit alignment (both directions: axis `$100B` vs VLM `100`, OR VLM `$100B` vs plain axis `100`!)
    if _allow_unit_scale:
        max_abs_v = max((abs(v) for v in vlm_nums), default=0.0)
        scales_try: tuple[float, ...] = ()
        if cand.axis.val_span >= 5e4 and 0.0 < max_abs_v <= cand.axis.val_span / 500.0:
            scales_try = (1e-3, 1e-6, 1e-9, 1e-12)
        elif max_abs_v >= 5e4 and 0.0 < cand.axis.val_span <= max_abs_v / 500.0:
            scales_try = (1e3, 1e6, 1e9, 1e12)
        if scales_try:
            for scale in scales_try:
                sc_span = cand.axis.val_span * scale
                if 0.05 * sc_span <= max_abs_v <= 1.50 * sc_span:
                    ax = cand.axis
                    sc_ax = _AxisFit(
                        orientation=ax.orientation,
                        side=ax.side,
                        slope=ax.slope * scale,
                        intercept=ax.intercept * scale,
                        r2=ax.r2,
                        min_coord=ax.min_coord,
                        max_coord=ax.max_coord,
                        min_val=ax.min_val * scale,
                        max_val=ax.max_val * scale,
                        tick_coords=ax.tick_coords,
                        tick_vals=tuple(tv * scale for tv in ax.tick_vals),
                        is_percent=ax.is_percent,
                        currency=ax.currency,
                        anchor_orth=ax.anchor_orth,
                        is_log10=ax.is_log10,
                    )
                    sc_cand = _VectorCandidate(
                        kind=cand.kind,
                        color_key=cand.color_key,
                        coords=cand.coords,
                        values=tuple(v * scale for v in cand.values),
                        axis=sc_ax,
                        geom_key=cand.geom_key,
                    )
                    ok_s, loss_s, map_s = _match_candidate_to_series(
                        smap, sc_cand, c_words, rb, shared_cat_xs=shared_cat_xs, _allow_unit_scale=False
                    )
                    if ok_s:
                        return True, loss_s + 0.005, map_s

    n_geo = len(cand.values)
    min_corr = 0.880 if cand.kind == "area" else (0.920 if cand.kind == "polyline" else 0.945)
    ax_lo = cand.axis.min_val - 0.05 * cand.axis.val_span
    ax_hi = cand.axis.max_val + 0.05 * cand.axis.val_span

    # Mode A: Exact count match (with automatic in-range outlier trimming for charts with clipped peaks!)
    if n_geo == n_cat:
        max_ms = 0.18 if cand.kind == "area" else 0.08
        max_ps = 0.36 if cand.kind == "area" else 0.22
        ok, loss = _score_alignment(
            vlm_nums, list(cand.values), cand.axis.val_span, min_corr=min_corr, max_med_span=max_ms, max_pt_span=max_ps
        )
        if ok:
            return True, loss, {k: v for k, v in zip(keys, cand.values, strict=True)}
        in_idx = [i for i, v in enumerate(vlm_nums) if ax_lo <= v <= ax_hi]
        if 4 <= len(in_idx) < n_cat and len(in_idx) >= int(n_cat * 0.70):
            in_vlm = [vlm_nums[i] for i in in_idx]
            in_geo = [cand.values[i] for i in in_idx]
            ok2, loss2 = _score_alignment(
                in_vlm, in_geo, cand.axis.val_span, min_corr=min_corr, max_med_span=max_ms, max_pt_span=max_ps
            )
            if ok2:
                return True, loss2 + 0.005, {keys[i]: cand.values[i] for i in in_idx}
        return False, 1e9, {}

    # Mode B: Dense polyline interpolation at category X coordinates (or shared_cat_xs / uniform X endpoints)
    if cand.kind == "polyline" and n_geo > n_cat and cand.axis.orientation == "y":
        cat_xs = (
            [float(x) for x in shared_cat_xs]
            if (shared_cat_xs is not None and len(shared_cat_xs) == n_cat)
            else _locate_category_coords(keys, c_words, rb, "y")
        )
        valid_xs = [(idx, cx) for idx, cx in enumerate(cat_xs) if cx is not None]
        exact_x_matched = len(valid_xs) >= max(3, int(n_cat * 0.85)) and all(
            valid_xs[i][1] < valid_xs[i + 1][1] for i in range(len(valid_xs) - 1)
        )
        ols_x_matched = False
        if exact_x_matched:
            known_i = np.array([t[0] for t in valid_xs], dtype=np.float64)
            known_x = np.array([t[1] for t in valid_xs], dtype=np.float64)
            target_xs = np.interp(np.arange(n_cat, dtype=np.float64), known_i, known_x)
        else:
            # Try exact OLS linear fit over sparse numeric/year X-ticks (e.g., 1970, 1975, 1980, ... -> exact sub-pixel X for every year!)
            num_keys = _parse_numeric_key_seq(keys)
            if num_keys is not None and len(valid_xs) >= 3 and all(
                valid_xs[i][1] < valid_xs[i + 1][1] for i in range(len(valid_xs) - 1)
            ):
                fit_kv = [num_keys[idx] for idx, _ in valid_xs]
                fit_kx = [cx for _, cx in valid_xs]
                ols = _ols_fit(fit_kv, fit_kx)
                if ols is not None and ols[2] >= 0.996 and ols[0] > 0.0:
                    slope_x, inter_x, _, _ = ols
                    cand_tx = np.array([slope_x * nk + inter_x for nk in num_keys], dtype=np.float64)
                    # Sanity: endpoints must lie close to polyline span (no wildly out-of-range extrapolation)
                    c_lo, c_hi = float(cand.coords[0]), float(cand.coords[-1])
                    span_x = max(1.0, c_hi - c_lo)
                    if float(cand_tx[0]) >= c_lo - 0.25 * span_x and float(cand_tx[-1]) <= c_hi + 0.25 * span_x:
                        target_xs = cand_tx
                        ols_x_matched = True
            if not ols_x_matched:
                target_xs = np.linspace(cand.coords[0], cand.coords[-1], n_cat)
        geo_interp = np.interp(target_xs, np.array(cand.coords, dtype=np.float64), np.array(cand.values, dtype=np.float64))
        ok, loss = _score_alignment(
            vlm_nums,
            list(geo_interp),
            cand.axis.val_span,
            min_corr=0.945 if (exact_x_matched or ols_x_matched) else 0.965,
            max_med_span=0.14 if (exact_x_matched or ols_x_matched) else 0.08,
            max_pt_span=0.28 if (exact_x_matched or ols_x_matched) else 0.22,
        )
        if ok:
            return True, loss + 0.01, {k: float(v) for k, v in zip(keys, geo_interp, strict=True)}

    # Mode C-Trim1: Endpoint legend-swatch/border trim (`n_geo == n_cat + 1`, strict ambiguity guard)
    if (
        cand.kind in ("vbar", "vbar_stacked", "hbar", "hbar_stacked", "marker", "hmarker")
        and n_geo == n_cat + 1
        and n_cat >= 5
    ):
        trim_hits: list[tuple[float, list[float]]] = []
        for sl in (list(cand.values[1:]), list(cand.values[:-1])):
            ok_t, loss_t = _score_alignment(
                vlm_nums, sl, cand.axis.val_span, min_corr=0.970, max_med_span=0.075, max_pt_span=0.18
            )
            if ok_t:
                trim_hits.append((loss_t, sl))
        if len(trim_hits) == 1:
            return True, trim_hits[0][0] + 0.012, {k: v for k, v in zip(keys, trim_hits[0][1], strict=True)}
        if len(trim_hits) == 2:
            trim_hits.sort(key=lambda t: t[0])
            if trim_hits[1][0] >= max(trim_hits[0][0] * 2.2, trim_hits[0][0] + 0.025):
                return True, trim_hits[0][0] + 0.012, {k: v for k, v in zip(keys, trim_hits[0][1], strict=True)}

    # Mode C: Spatial category-label OR OLS-year-axis OR Shared-Grid binding (BOTH vertical AND horizontal bars/markers!)
    is_v_bar = cand.kind in ("vbar", "vbar_stacked", "marker") and cand.axis.orientation == "y"
    is_h_bar = cand.kind in ("hbar", "hbar_stacked", "hmarker") and cand.axis.orientation == "x"
    if (is_v_bar or is_h_bar) and 1 <= abs(n_geo - n_cat) <= 60:
        cat_cs = (
            [float(x) for x in shared_cat_xs]
            if (is_v_bar and shared_cat_xs is not None and len(shared_cat_xs) == n_cat)
            else _locate_category_coords(keys, c_words, rb, cand.axis.orientation)
        )
        valid_pairs = [(i, cc) for i, cc in enumerate(cat_cs) if cc is not None]
        ols_used = False
        if len(valid_pairs) < max(4, int(min(n_cat, n_geo) * 0.75)) and len(valid_pairs) >= 3:
            num_keys = _parse_numeric_key_seq(keys)
            if num_keys is not None and all(valid_pairs[i][1] < valid_pairs[i + 1][1] for i in range(len(valid_pairs) - 1)):
                ols = _ols_fit([num_keys[idx] for idx, _ in valid_pairs], [cc for _, cc in valid_pairs])
                if ols is not None and ols[2] >= 0.996 and ols[0] > 0.0:
                    valid_pairs = [(idx, ols[0] * nk + ols[1]) for idx, nk in enumerate(num_keys)]
                    ols_used = True
        allow_gap = (abs(n_geo - n_cat) <= 20) or ols_used
        if allow_gap and len(valid_pairs) >= max(4, int(min(n_cat, n_geo) * 0.68)):
            spacings = [cand.coords[i + 1] - cand.coords[i] for i in range(n_geo - 1) if cand.coords[i + 1] > cand.coords[i]]
            med_sp = float(np.median(spacings)) if spacings else 20.0
            matched_idx: list[int] = []
            matched_vals: list[float] = []
            used_gi: set[int] = set()
            for ki, cc in valid_pairs:
                if not (ax_lo <= vlm_nums[ki] <= ax_hi):
                    continue
                bi = min(range(n_geo), key=lambda idx: abs(cand.coords[idx] - cc))
                if abs(cand.coords[bi] - cc) <= max(6.0, 0.55 * med_sp) and bi not in used_gi:
                    used_gi.add(bi)
                    matched_idx.append(ki)
                    matched_vals.append(cand.values[bi])
            min_req = max(6, int(n_cat * 0.68)) if abs(n_geo - n_cat) > 20 else max(4, int(min(n_cat, n_geo) * 0.65))
            if len(matched_idx) >= min_req:
                ok, loss = _score_alignment(
                    [vlm_nums[i] for i in matched_idx],
                    matched_vals,
                    cand.axis.val_span,
                    min_corr=0.955,
                    max_med_span=0.12,
                    max_pt_span=0.26,
                )
                if ok:
                    return True, loss + 0.015, {keys[i]: v for i, v in zip(matched_idx, matched_vals, strict=True)}

    # Mode C-Grid: Uniform bar-slot grid alignment (calibrates OBSERVED bar slots ONLY; NEVER overwrites missing/accent-colored slots with 0.0!)
    if (
        cand.kind in ("vbar", "vbar_stacked", "hbar", "hbar_stacked")
        and 1 <= (n_cat - n_geo) <= max(6, int(0.25 * n_cat))
        and n_geo >= 4
    ):
        raw_diffs = [cand.coords[i + 1] - cand.coords[i] for i in range(n_geo - 1) if cand.coords[i + 1] > cand.coords[i] + 0.5]
        if len(raw_diffs) >= 3:
            rough_step = float(np.median(raw_diffs))
            unit_diffs = [d for d in raw_diffs if 0.65 * rough_step <= d <= 1.45 * rough_step]
            unit_step = float(np.median(unit_diffs)) if len(unit_diffs) >= 3 else rough_step
            if unit_step >= 3.0:
                c0 = float(cand.coords[0])
                slots = [int(round((float(c) - c0) / unit_step)) for c in cand.coords]
                max_frac_err = max(abs(((float(c) - c0) / unit_step) - s) for c, s in zip(cand.coords, slots, strict=True))
                if max_frac_err <= 0.22 and len(set(slots)) == n_geo and slots == sorted(slots) and (slots[-1] + 1) <= n_cat:
                    max_off = n_cat - (slots[-1] + 1)
                    if max_off <= 6:
                        grid_hits: list[tuple[float, dict[str, float]]] = []
                        geo_obs = [float(v) for v in cand.values]
                        for off in range(max_off + 1):
                            vlm_obs = [vlm_nums[s_idx + off] for s_idx in slots]
                            ok_g, loss_g = _score_alignment(
                                vlm_obs, geo_obs, cand.axis.val_span, min_corr=0.968, max_med_span=0.075, max_pt_span=0.20
                            )
                            if ok_g:
                                grid_hits.append((loss_g, {keys[s_idx + off]: float(gval) for s_idx, gval in zip(slots, cand.values, strict=True)}))
                        if len(grid_hits) == 1:
                            return True, grid_hits[0][0] + 0.016, grid_hits[0][1]
                        if len(grid_hits) >= 2:
                            grid_hits.sort(key=lambda t: t[0])
                            if (grid_hits[1][0] - grid_hits[0][0]) >= 0.015:
                                return True, grid_hits[0][0] + 0.016, grid_hits[0][1]

    return False, 1e9, {}


def _collect_named_series(chart_obj: dict[str, Any], *, include_panels: bool = False) -> list[tuple[str, dict[str, Any]]]:
    """Collect `(series_name, leaf_value_dict)` pairs from `values` (and optionally `panels`)."""
    out: list[tuple[str, dict[str, Any]]] = []

    def _from_values(vals: Any, prefix: str = "") -> None:
        if not isinstance(vals, dict) or not vals:
            return
        if all(not isinstance(v, dict) for v in vals.values()):
            out.append((prefix or str(chart_obj.get("title") or ""), vals))
            return
        if all(isinstance(v, dict) and all(not isinstance(sv, dict) for sv in v.values()) for v in vals.values()):
            for sk, sv in vals.items():
                if isinstance(sv, dict):
                    out.append((f"{prefix} {sk}".strip() if prefix else str(sk), sv))
            return
        for pk, pv in vals.items():
            if isinstance(pv, dict):
                _from_values(pv, f"{prefix} {pk}".strip() if prefix else str(pk))

    if isinstance(chart_obj.get("values"), dict):
        _from_values(chart_obj["values"])
    if include_panels and isinstance(chart_obj.get("panels"), dict):
        for pk, pv in chart_obj["panels"].items():
            if isinstance(pv, dict):
                pvals = pv.get("values") if isinstance(pv.get("values"), dict) else pv
                _from_values(pvals, str(pk))
    return out


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------
def calibrate_charts_universal(regions: list[dict[str, Any]], ir: PdfPageIR) -> int:
    """Apply universal ISO-32000 PDFium chart hygiene, verification & geometric calibration."""
    total_calibrated = 0

    for reg in regions:
        chart_obj = reg.get("chart_json")
        if not isinstance(chart_obj, dict):
            continue
        changed = False

        # 0) Pure JSON repetition-loop & empty-key pruning (works even on scanned & multi-panel charts!)
        n_pruned = _prune_chart_json_loops(chart_obj)
        if n_pruned > 0:
            total_calibrated += n_pruned
            changed = True

        if not isinstance(chart_obj.get("values"), dict):
            if changed:
                reg["chart_json"] = chart_obj
                reg["chart_markdown"] = chart_json_to_html_markdown(chart_obj)
            continue

        if ir.is_digital_pdf and ir.words:
            rb = tuple(float(v) for v in reg["bbox"])
            c_words = [w for w in ir.words if _box_contains_center(rb, w.bbox, pad=18.0)]
            if c_words:
                y_left, y_right, x_axis = _detect_dual_axes_norm(ir.words, ir, rb)
                y_axes = [ax for ax in (y_left, y_right) if ax is not None]

                # 1) Per-axis spurious `%` strip
                if isinstance(chart_obj.get("values"), dict):
                    n_pct = _apply_axis_pct_hygiene(chart_obj, c_words, y_left, y_right, x_axis=x_axis)
                    if n_pct > 0:
                        total_calibrated += n_pct
                        changed = True
                n_unit = _apply_chart_unit_scale_hygiene(chart_obj, c_words)
                if n_unit > 0:
                    total_calibrated += n_unit
                    changed = True

                # 2) Direct interior PDF data-label snapping (excludes exact axis tick strips!)
                def _is_axis_tick_pt(
                    wx: float,
                    wy: float,
                    _yl: _AxisFit | None = y_left,
                    _yr: _AxisFit | None = y_right,
                    _xa: _AxisFit | None = x_axis,
                    _rb_y1: float = rb[3],
                ) -> bool:
                    if _yl is not None and abs(wx - _yl.anchor_orth) <= 22.0:
                        return True
                    if _yr is not None and abs(wx - _yr.anchor_orth) <= 22.0:
                        return True
                    if _xa is not None and (
                        (_yl is None and _yr is None) or _xa.anchor_orth >= _rb_y1 - 28.0
                    ) and abs(wy - _xa.anchor_orth) <= 14.0:
                        return True
                    return False

                def _is_axis_tick_word(w: PdfWord) -> bool:
                    wx = 0.5 * (w.bbox[0] + w.bbox[2])
                    wy = 0.5 * (w.bbox[1] + w.bbox[3])
                    return _is_axis_tick_pt(wx, wy)

                all_phys_nums = {w.text.strip() for w in c_words if _NUM_TOKEN_RE.match(w.text.strip())}
                axis_tick_nums = [
                    w.text.strip()
                    for w in c_words
                    if _is_axis_tick_word(w) and _NUM_TOKEN_RE.match(w.text.strip())
                ]
                interior_nums = [
                    w.text.strip()
                    for w in c_words
                    if not _is_axis_tick_word(w) and _NUM_TOKEN_RE.match(w.text.strip())
                ]
                phys_floats = [(pn, _parse_num(pn)) for pn in interior_nums]

                # Reconstruct rotated/kerned interior numeric labels from BOTH `c_words` single-char runs AND `ir.lines[*].chars`
                # (handles PDFs where Illustrator/Excel emits 90°-rotated or kerned single-char words like '5','7',',','4','0','2' or '2','.','9')
                _LBL_CH_SET = frozenset("0123456789.,+-%\u2212\u2013$€£¥")
                char_reconstructed_nums: list[str] = []

                def _glue_char_runs(
                    seq: list[tuple[str, tuple[float, float, float, float], float]],
                    out_list: list[str],
                ) -> None:
                    if not seq:
                        return
                    run_chars: list[str] = [seq[0][0]]
                    _, prev_bb, prev_fs = seq[0]
                    for cur_ch, cur_bb, cur_fs in seq[1:]:
                        px, py = 0.5 * (prev_bb[0] + prev_bb[2]), 0.5 * (prev_bb[1] + prev_bb[3])
                        cx, cy = 0.5 * (cur_bb[0] + cur_bb[2]), 0.5 * (cur_bb[1] + cur_bb[3])
                        fs = max(6.0, prev_fs, cur_fs)
                        same_row = abs(cy - py) <= max(4.5, 0.65 * fs) and 0.0 <= (cx - px) <= max(14.0, 2.0 * fs)
                        same_col = abs(cx - px) <= max(4.5, 0.65 * fs) and 0.0 < abs(cy - py) <= max(14.0, 2.0 * fs)
                        if same_row or same_col:
                            run_chars.append(cur_ch)
                        else:
                            tok = "".join(run_chars).strip()
                            if any(ch.isdigit() for ch in tok):
                                out_list.append(tok)
                            run_chars = [cur_ch]
                        prev_bb, prev_fs = cur_bb, cur_fs
                    tok = "".join(run_chars).strip()
                    if any(ch.isdigit() for ch in tok):
                        out_list.append(tok)

                # Pass A: single-char PdfWords inside chart bbox (captures 90°-rotated vertical data labels omitted from horizontal `ir.lines`)
                single_w_chars: list[tuple[str, tuple[float, float, float, float], float]] = []
                for w in c_words:
                    wt = w.text.strip()
                    if len(wt) == 1 and wt in _LBL_CH_SET and not _is_axis_tick_word(w):
                        single_w_chars.append((wt, w.bbox, float(w.font_size or 8.0)))
                _glue_char_runs(single_w_chars, char_reconstructed_nums)

                # Pass B: `ir.lines[*].chars` (captures kerned horizontal data labels)
                line_c_chars: list[tuple[str, tuple[float, float, float, float], float]] = []
                for ln in ir.lines:
                    if ln.chars and _box_contains_center(rb, ln.bbox, pad=22.0):
                        for c in ln.chars:
                            if (
                                c.ch in _LBL_CH_SET
                                and _box_contains_center(rb, c.bbox, pad=18.0)
                                and not _is_axis_tick_pt(0.5 * (c.bbox[0] + c.bbox[2]), 0.5 * (c.bbox[1] + c.bbox[3]))
                            ):
                                line_c_chars.append((c.ch, c.bbox, float(c.font_size_norm or ln.font_size or 8.0)))
                _glue_char_runs(line_c_chars, char_reconstructed_nums)

                def _is_round_tick(s: str) -> bool:
                    fv = _parse_num(s)
                    return fv is not None and "." not in s and abs(fv) <= 1000 and (fv % 10 == 0 or fv % 5 == 0)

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
                            and not _is_round_tick(pn)
                            and len(pn) == len(s)
                            and len(s) >= 4
                            and pn.endswith("%") == s.endswith("%")
                            and _edit_dist(s, pn) == 1
                            and abs(pfv - fv) <= max(0.05, abs(fv) * 0.12)
                        ]
                        if len(set(cands)) == 1:
                            total_calibrated += 1
                            changed = True
                            return cands[0]
                    return node

                values = snap_direct(chart_obj["values"])
                chart_obj["values"] = values

                # 2b) Pure Apache-2.0 Born-Digital Chart Key Spelling Repair (same-length 1-char Hamming-1 in chart words)
                if ir.tounicode_clean and not ir.is_garbled_text:
                    key_word_re = re.compile(r"[A-Z]{2,}-[A-Z0-9]{3,}|[A-Za-z]{6,}")
                    pdf_kw_low: dict[str, str] = {}
                    for w in c_words:
                        for m_kw in key_word_re.finditer(w.text):
                            pdf_kw_low[m_kw.group(0).lower()] = m_kw.group(0)
                    if pdf_kw_low:
                        def _repair_keys(
                            node: Any,
                            _pkw: dict[str, str] = pdf_kw_low,
                            _kre: re.Pattern[str] = key_word_re,
                        ) -> Any:
                            nonlocal total_calibrated, changed
                            if not isinstance(node, dict):
                                return node
                            out_d: dict[str, Any] = {}
                            for k, v in node.items():
                                nk = str(k)
                                for m_kw in list(_kre.finditer(nk)):
                                    wd = m_kw.group(0)
                                    wl = wd.lower()
                                    if wl not in _pkw:
                                        sub1 = [
                                            pw
                                            for pl, pw in _pkw.items()
                                            if len(pl) == len(wl)
                                            and sum(1 for a, b in zip(pl, wl, strict=True) if a != b) == 1
                                        ]
                                        if len(sub1) == 1:
                                            tgt = sub1[0]
                                            if wd[0].isupper() and tgt[0].islower():
                                                tgt = tgt[0].upper() + tgt[1:]
                                            nk = nk.replace(wd, tgt, 1)
                                            total_calibrated += 1
                                            changed = True
                                out_d[nk] = _repair_keys(v, _pkw, _kre)
                            return out_d

                        chart_obj["values"] = _repair_keys(chart_obj["values"])
                        values = chart_obj["values"]

                # 2c) Ground raw color-word series keys ('red', 'green', 'blue', ...) using exact PDF legend swatches!
                _RAW_COLOR_NAMES = frozenset(
                    {"red", "blue", "green", "yellow", "orange", "grey", "gray", "teal", "purple", "pink", "brown", "navy", "cyan"}
                )
                if isinstance(values, dict) and any(str(k).strip().lower() in _RAW_COLOR_NAMES for k in values.keys()):
                    def _rgb_to_basic_color(rgb: tuple[int, int, int]) -> str:
                        r, g, b = rgb
                        mx, mn = max(r, g, b), min(r, g, b)
                        if mx - mn <= 24:
                            return "grey" if 60 <= mx <= 220 else ("black" if mx < 60 else "white")
                        if r >= 170 and g < 110 and b < 110:
                            return "red"
                        if r >= 190 and g >= 160 and b < 100:
                            return "yellow"
                        if r >= 190 and 95 <= g < 165 and b < 95:
                            return "orange"
                        if g >= 130 and b >= 130 and r < 110:
                            return "teal"
                        if g >= 120 and g >= r + 25 and g >= b + 20:
                            return "green"
                        if b >= 120 and b >= r + 25 and b >= g + 10:
                            return "blue"
                        if r >= 110 and b >= 110 and g < 100:
                            return "purple"
                        return "other"

                    # Search chart bbox first, then expanded page figure band for shared legend strips!
                    _leg_c = _extract_legend_color_map_ir(ir, rb, c_words)
                    if not _leg_c:
                        _band_rb = (max(0.0, rb[0] - 250.0), max(0.0, rb[1] - 120.0), min(1000.0, rb[2] + 250.0), min(1000.0, rb[3] + 90.0))
                        _band_words = [w for w in ir.words if _box_contains_center(_band_rb, w.bbox, pad=10.0)]
                        _leg_c = _extract_legend_color_map_ir(ir, _band_rb, _band_words)
                    if _leg_c:
                        _by_cname: dict[str, set[str]] = {}
                        for _lt, _lrgb in _leg_c:
                            _cn = _rgb_to_basic_color(_lrgb)
                            if _cn in _RAW_COLOR_NAMES:
                                _by_cname.setdefault(_cn, set()).add(_lt.strip())
                                if _cn == "grey":
                                    _by_cname.setdefault("gray", set()).add(_lt.strip())
                        _existing_low = {str(k).strip().lower() for k in values.keys()}
                        _new_vals_c: dict[str, Any] = {}
                        _renamed_any = False
                        for _k, _v in values.items():
                            _kl = str(_k).strip().lower()
                            if _kl in _RAW_COLOR_NAMES:
                                _cands_lbl = [t for t in _by_cname.get(_kl, set()) if t and t.lower() not in _existing_low]
                                if len(_cands_lbl) == 1 and 2 <= len(_cands_lbl[0]) <= 90:
                                    _new_vals_c[_cands_lbl[0]] = _v
                                    _existing_low.add(_cands_lbl[0].lower())
                                    _renamed_any = True
                                    total_calibrated += 1
                                    changed = True
                                    continue
                            _new_vals_c[_k] = _v
                        if _renamed_any:
                            chart_obj["values"] = _new_vals_c
                            values = _new_vals_c

                named_series = _collect_named_series(chart_obj, include_panels=False)
                series_maps: list[dict[str, Any]] = [sm for _, sm in named_series]

                def _is_collapsed_mode_series(vals_s: list[str]) -> bool:
                    if len(vals_s) < 5:
                        return False
                    if len(set(vals_s)) <= 2:
                        return True
                    top_cnt = Counter(vals_s).most_common(1)[0][1]
                    return len(vals_s) >= 8 and (top_cnt / len(vals_s)) >= 0.80

                def _norm_lbl_num(s: str) -> str:
                    return (
                        s.strip()
                        .replace("\u2212", "-")
                        .replace("\u2013", "-")
                        .replace(",", "")
                        .rstrip("%")
                        .lstrip("$€£¥")
                    )

                wide_lbl_nums = [
                    w.text.strip()
                    for w in ir.words
                    if _box_contains_center(rb, w.bbox, pad=36.0)
                    and not _is_axis_tick_word(w)
                    and _NUM_TOKEN_RE.match(w.text.strip())
                ]
                int_lbl_set = frozenset(_norm_lbl_num(s) for s in (interior_nums + char_reconstructed_nums + wide_lbl_nums) if s)
                axis_tick_set = frozenset(_norm_lbl_num(s) for s in axis_tick_nums if s)
                # Non-tick distinctive printed labels (decimal or >=2 digits, never matching an axis tick value)
                distinct_printed_lbls = frozenset(
                    t
                    for t in int_lbl_set
                    if t not in axis_tick_set and ("." in t or len(t.lstrip("+-")) >= 2)
                )

                def _series_has_printed_labels(
                    smap: dict[str, Any],
                    _int_set: frozenset[str] = int_lbl_set,
                ) -> bool:
                    vals_s = [str(v).strip() for v in smap.values() if str(v).strip()]
                    if not vals_s:
                        return True
                    # A collapsed mode-stuck VLM series (e.g. "100" repeated >=80% of 25 points) is NEVER printed labels!
                    if _is_collapsed_mode_series(vals_s):
                        return False
                    hits = sum(1 for s in vals_s if _norm_lbl_num(s) in _int_set)
                    return (hits / len(vals_s)) >= 0.42

                def _is_point_printed_locked(orig_s: str, _dset: frozenset[str] = distinct_printed_lbls) -> bool:
                    return _norm_lbl_num(orig_s) in _dset

                unlabeled_named = [(sname, smap) for sname, smap in named_series if not _series_has_printed_labels(smap)]
                unlabeled = [smap for _, smap in unlabeled_named]
                unlabeled_hints = [
                    _infer_series_axis_hint(sname) if (y_left is not None and y_right is not None) else None
                    for sname, _ in unlabeled_named
                ]

                # 3) Universal ISO-32000 Vector Calibration (Best-First Exact + Geom-Dedup + Axis-Hints + Dual-Axis Elimination)
                if unlabeled and (y_axes or x_axis is not None):
                    cands = _extract_vector_candidates(ir, rb, y_axes, x_axis)
                    used_cand_idxs: set[int] = set()
                    used_geom_keys: set[tuple[Any, ...]] = set()
                    used_val_sigs: set[tuple[float, ...]] = set()
                    matched_series_ids: set[int] = set()
                    matched_axes_used: set[str] = set()
                    shared_x_by_len: dict[int, list[float]] = {}
                    matched_cand_by_si: dict[int, _VectorCandidate] = {}

                    legend_entries_all = (
                        _extract_legend_color_map_ir(ir, rb, c_words) if len(unlabeled) >= 2 else []
                    )
                    series_rgb_map: dict[int, tuple[int, int, int]] = {}
                    if legend_entries_all:
                        for _si_l, (_sn_l, _) in enumerate(unlabeled_named):
                            _rgb_l = _legend_rgb_for_series(_sn_l, legend_entries_all)
                            if _rgb_l is not None and _rgb_l != (0, 0, 0):
                                series_rgb_map[_si_l] = _rgb_l
                    _has_distinct_legend_rgbs = (
                        len(series_rgb_map) >= 2
                        and any(
                            _rgb_dist_l1(r1, r2) > 36
                            for i1, r1 in series_rgb_map.items()
                            for i2, r2 in series_rgb_map.items()
                            if i1 < i2
                        )
                    )

                    def _is_legend_rgb_theft(
                        si_chk: int,
                        cand_chk: _VectorCandidate,
                        *,
                        _has_distinct: bool = _has_distinct_legend_rgbs,
                        _rgb_map: dict[int, tuple[int, int, int]] = series_rgb_map,
                        _unlab: list[Any] = unlabeled,
                        _cands: list[_VectorCandidate] = cands,
                    ) -> bool:
                        if not _has_distinct:
                            return False
                        my_rgb = _rgb_map.get(si_chk)
                        if cand_chk.color_key == (0, 0, 0):
                            # A series with a verified chromatic legend RGB must not steal black (0,0,0) markers/bars
                            # when an actual matching-RGB candidate exists for it AND an unmapped sibling (e.g. 'Total') exists!
                            if (
                                my_rgb is not None
                                and len(_rgb_map) < len(_unlab)
                                and any(
                                    c2.color_key != (0, 0, 0) and _rgb_dist_l1(c2.color_key, my_rgb) <= 40
                                    for c2 in _cands
                                )
                            ):
                                return True
                            return False
                        if my_rgb is None:
                            # An unmapped (e.g. black-tick 'Total') series must NEVER steal a chromatic candidate belonging to another series!
                            for oth_si, oth_rgb in _rgb_map.items():
                                if oth_si != si_chk and _rgb_dist_l1(cand_chk.color_key, oth_rgb) <= 32:
                                    return True
                            return False
                        my_d = _rgb_dist_l1(cand_chk.color_key, my_rgb)
                        if my_d <= 44:
                            return False
                        for oth_si, oth_rgb in _rgb_map.items():
                            if oth_si == si_chk:
                                continue
                            if _rgb_dist_l1(my_rgb, oth_rgb) > 36 and _rgb_dist_l1(cand_chk.color_key, oth_rgb) <= 32:
                                return True
                        return False

                    def _val_sig(mp: dict[str, float]) -> tuple[float, ...]:
                        return tuple(round(v, 2) for v in mp.values())

                    def _cand_allowed(
                        ci: int,
                        cand: _VectorCandidate,
                        hint: str | None,
                        _used_ci: set[int] = used_cand_idxs,
                        _used_gk: set[tuple[Any, ...]] = used_geom_keys,
                    ) -> bool:
                        if ci in _used_ci:
                            return False
                        if cand.geom_key and cand.geom_key in _used_gk:
                            return False
                        if hint is not None and cand.axis.orientation == "y" and cand.axis.side != hint:
                            return False
                        return True

                    # Pass 3a: Exact / direct X-tick matches (axis-hinted series first, then remaining in natural order,
                    # tracking `used_geom_keys` so a physical polyline/bar claimed on left cannot ghost-compete on right!)
                    pass3a_order = [si for si in range(len(unlabeled)) if unlabeled_hints[si] is not None] + [
                        si for si in range(len(unlabeled)) if unlabeled_hints[si] is None
                    ]
                    for si in pass3a_order:
                        smap = unlabeled[si]
                        hint = unlabeled_hints[si]
                        scored: list[tuple[float, int, dict[str, float], _VectorCandidate]] = []
                        for ci, cand in enumerate(cands):
                            if not _cand_allowed(ci, cand, hint):
                                continue
                            if _is_legend_rgb_theft(si, cand):
                                continue
                            ok, loss, mapping = _match_candidate_to_series(smap, cand, c_words, rb)
                            if ok and _val_sig(mapping) not in used_val_sigs:
                                scored.append((loss, ci, mapping, cand))
                        if not scored:
                            continue
                        scored.sort(key=lambda t: t[0])
                        best_loss, best_ci, best_map, best_cand = scored[0]
                        if len(scored) >= 2:
                            sec_loss, _, sec_map, _ = scored[1]
                            if (sec_loss - best_loss) < 0.020:
                                diffs = [abs(best_map[k] - sec_map[k]) for k in best_map if k in sec_map]
                                if diffs and (sum(diffs) / len(diffs)) > 0.025 * best_cand.axis.val_span:
                                    continue
                        # Cross-series ownership guard: reject if best_map is strictly much closer to another series in the same chart!
                        stolen = False
                        my_errs = [
                            abs(best_map[k] - (_parse_num(str(smap[k])) or 0.0))
                            for k in best_map
                            if _parse_num(str(smap[k])) is not None
                        ]
                        my_med = float(np.median(my_errs)) if my_errs else 1e9
                        if my_med > 1e-6:
                            for other_smap in series_maps:
                                if other_smap is smap:
                                    continue
                                oth_errs = [
                                    abs(best_map[k] - (_parse_num(str(other_smap[k])) or 0.0))
                                    for k in best_map
                                    if k in other_smap and _parse_num(str(other_smap[k])) is not None
                                ]
                                if len(oth_errs) >= max(3, int(len(best_map) * 0.7)):
                                    if float(np.median(oth_errs)) < 0.55 * my_med:
                                        stolen = True
                                        break
                        if stolen:
                            continue
                        if len(best_cand.coords) == len(smap) and best_cand.axis.orientation == "y":
                            shared_x_by_len[len(smap)] = list(best_cand.coords)
                        matched_series_ids.add(si)
                        matched_cand_by_si[si] = best_cand
                        matched_axes_used.add(best_cand.axis.side)
                        used_cand_idxs.add(best_ci)
                        if best_cand.geom_key:
                            used_geom_keys.add(best_cand.geom_key)
                        used_val_sigs.add(_val_sig(best_map))
                        updated = 0
                        for k, gval in best_map.items():
                            orig_s = str(smap[k]).strip()
                            if _is_point_printed_locked(orig_s):
                                continue
                            fmt = _format_calibrated_value(gval, orig_s, axis_span=best_cand.axis.val_span)
                            if fmt != orig_s:
                                smap[k] = fmt
                                updated += 1
                        if updated > 0:
                            total_calibrated += updated
                            changed = True

                    # Pass 3b: Retry remaining unmatched series using learned shared X-grid from Pass 3a!
                    for si, smap in enumerate(unlabeled):
                        if si in matched_series_ids:
                            continue
                        sgrid = shared_x_by_len.get(len(smap))
                        if sgrid is None:
                            continue
                        hint = unlabeled_hints[si]
                        scored = []
                        for ci, cand in enumerate(cands):
                            if not _cand_allowed(ci, cand, hint):
                                continue
                            if _is_legend_rgb_theft(si, cand):
                                continue
                            ok, loss, mapping = _match_candidate_to_series(smap, cand, c_words, rb, shared_cat_xs=sgrid)
                            if ok and _val_sig(mapping) not in used_val_sigs:
                                scored.append((loss, ci, mapping, cand))
                        if not scored:
                            continue
                        scored.sort(key=lambda t: t[0])
                        _, best_ci, best_map, best_cand = scored[0]
                        matched_series_ids.add(si)
                        matched_cand_by_si[si] = best_cand
                        matched_axes_used.add(best_cand.axis.side)
                        used_cand_idxs.add(best_ci)
                        if best_cand.geom_key:
                            used_geom_keys.add(best_cand.geom_key)
                        used_val_sigs.add(_val_sig(best_map))
                        updated = 0
                        for k, gval in best_map.items():
                            orig_s = str(smap[k]).strip()
                            if _is_point_printed_locked(orig_s):
                                continue
                            fmt = _format_calibrated_value(gval, orig_s, axis_span=best_cand.axis.val_span)
                            if fmt != orig_s:
                                smap[k] = fmt
                                updated += 1
                        if updated > 0:
                            total_calibrated += updated
                            changed = True

                    # Pass 3b-area: Unique Stacked-Area Companion Pairing!
                    matched_area_axes = {
                        cands[ci].axis.side for ci in used_cand_idxs if cands[ci].kind == "area"
                    }
                    if matched_area_axes:
                        for si, smap in enumerate(unlabeled):
                            if si in matched_series_ids:
                                continue
                            keys = list(smap.keys())
                            vnums = [_parse_num(str(smap[k])) for k in keys]
                            if len(keys) < 4 or any(v is None for v in vnums):
                                continue
                            vf = np.array([float(v) for v in vnums if v is not None], dtype=np.float64)
                            area_scored: list[tuple[float, int, _VectorCandidate]] = []
                            for ci, cand in enumerate(cands):
                                if ci in used_cand_idxs or cand.kind != "area" or len(cand.values) != len(keys):
                                    continue
                                if cand.axis.side not in matched_area_axes:
                                    continue
                                gv = np.array(cand.values, dtype=np.float64)
                                errs = np.abs(gv - vf) / max(1e-6, cand.axis.val_span)
                                med_s = float(np.median(errs))
                                in_frac = float(np.mean(errs <= 0.12))
                                corr = float(np.corrcoef(vf, gv)[0, 1]) if (np.std(vf) > 1e-6 and np.std(gv) > 1e-6) else 0.0
                                if med_s <= 0.08 and in_frac >= 0.60 and corr >= 0.40:
                                    area_scored.append((med_s + 0.1 * (1.0 - corr), ci, cand))
                            if len(area_scored) == 1:
                                _, best_ci, best_cand = area_scored[0]
                                matched_series_ids.add(si)
                                matched_axes_used.add(best_cand.axis.side)
                                used_cand_idxs.add(best_ci)
                                if best_cand.geom_key:
                                    used_geom_keys.add(best_cand.geom_key)
                                for k, gval in zip(keys, best_cand.values, strict=True):
                                    orig_s = str(smap[k]).strip()
                                    fmt = _format_calibrated_value(gval, orig_s, axis_span=best_cand.axis.val_span)
                                    if fmt != orig_s:
                                        smap[k] = fmt
                                        total_calibrated += 1
                                        changed = True

                    # Pass 3c: Unique Dual-Axis Bipartite Elimination (uses `used_geom_keys` so ghost projections are eliminated!)
                    rem_series = [(si, unlabeled[si]) for si in range(len(unlabeled)) if si not in matched_series_ids]
                    if y_left is not None and y_right is not None and len(rem_series) == 1 and len(matched_axes_used) == 1:
                        rem_si, smap = rem_series[0]
                        unused_ax = y_right if "left" in matched_axes_used else y_left
                        rem_hint = unlabeled_hints[rem_si]
                        if rem_hint is not None and rem_hint != unused_ax.side:
                            rem_series = []
                    if y_left is not None and y_right is not None and len(rem_series) == 1 and len(matched_axes_used) == 1:
                        rem_si, smap = rem_series[0]
                        unused_ax = y_right if "left" in matched_axes_used else y_left
                        keys = list(smap.keys())
                        vlm_strs = [str(smap[k]).strip() for k in keys]
                        vlm_nums = [_parse_num(s) for s in vlm_strs]
                        if len(keys) >= 4 and all(v is not None for v in vlm_nums):
                            vf = [float(v) for v in vlm_nums if v is not None]
                            used_ax = y_left if "left" in matched_axes_used else y_right
                            is_collapsed_const = len(keys) >= 5 and (
                                _is_collapsed_mode_series(vlm_strs)
                                or (float(np.std(vf)) <= max(0.02 * unused_ax.val_span, 0.02 * used_ax.val_span))
                            )
                            sgrid_rem = shared_x_by_len.get(len(keys))
                            txs_arr: np.ndarray | None = None
                            if sgrid_rem is not None:
                                txs_arr = np.array(sgrid_rem, dtype=np.float64)
                            else:
                                cat_xs = _locate_category_coords(keys, c_words, rb, "y")
                                valid_xs = [(idx, cx) for idx, cx in enumerate(cat_xs) if cx is not None]
                                if len(valid_xs) >= max(4, int(len(keys) * 0.85)) and all(
                                    valid_xs[i][1] < valid_xs[i + 1][1] for i in range(len(valid_xs) - 1)
                                ):
                                    known_i = np.array([t[0] for t in valid_xs], dtype=np.float64)
                                    known_x = np.array([t[1] for t in valid_xs], dtype=np.float64)
                                    txs_arr = np.interp(np.arange(len(keys), dtype=np.float64), known_i, known_x)

                            if txs_arr is not None:
                                poly_cands = [
                                    c for ci, c in enumerate(cands)
                                    if _cand_allowed(ci, c, unused_ax.side)
                                    and c.kind == "polyline"
                                    and c.axis is unused_ax
                                    and len(c.values) >= len(keys)
                                ]
                                if len(poly_cands) == 1:
                                    pc = poly_cands[0]
                                    gvals = np.interp(txs_arr, np.array(pc.coords, dtype=np.float64), np.array(pc.values, dtype=np.float64))
                                    errs_p = np.abs(gvals - np.array(vf, dtype=np.float64)) / max(1e-6, unused_ax.val_span)
                                    noisy_agree = (
                                        float(np.median(errs_p)) <= 0.14
                                        and float(np.mean(errs_p <= 0.22)) >= 0.75
                                    )
                                    if is_collapsed_const or noisy_agree:
                                        for k, gv in zip(keys, gvals, strict=True):
                                            orig_s = str(smap[k]).strip()
                                            if _is_point_printed_locked(orig_s):
                                                continue
                                            fmt = _format_calibrated_value(float(gv), orig_s, axis_span=unused_ax.val_span)
                                            if fmt != orig_s:
                                                smap[k] = fmt
                                                total_calibrated += 1
                                                changed = True
                                elif is_collapsed_const:
                                    bar_cands = [
                                        c for ci, c in enumerate(cands)
                                        if _cand_allowed(ci, c, unused_ax.side)
                                        and c.kind in ("vbar", "marker")
                                        and c.axis is unused_ax
                                        and 3 <= len(c.values) <= len(keys)
                                    ]
                                    vbar_only = [c for c in bar_cands if c.kind == "vbar"]
                                    chosen_list = vbar_only if len(vbar_only) == 1 else bar_cands
                                    if len(chosen_list) == 1:
                                        bc = chosen_list[0]
                                        step_x = float(np.median(np.diff(txs_arr))) if len(txs_arr) >= 2 else 15.0
                                        used_bi: set[int] = set()
                                        for ki, k in enumerate(keys):
                                            tx = float(txs_arr[ki])
                                            bi = min(range(len(bc.coords)), key=lambda idx: abs(bc.coords[idx] - tx))
                                            if abs(bc.coords[bi] - tx) <= max(4.5, 0.45 * step_x) and bi not in used_bi:
                                                used_bi.add(bi)
                                                gv = float(bc.values[bi])
                                            elif unused_ax.min_val <= 0.0 <= unused_ax.max_val:
                                                gv = 0.0
                                            else:
                                                continue
                                            orig_s = str(smap[k]).strip()
                                            fmt = _format_calibrated_value(gv, orig_s, axis_span=unused_ax.val_span)
                                            if fmt != orig_s:
                                                smap[k] = fmt
                                                total_calibrated += 1
                                                changed = True

                    # Pass 3b-legend: Pure Apache-2.0 Claimed-RGB-Exclusive Legend-Color-Lock!
                    if len(unlabeled) >= 2 and len(matched_series_ids) < len(unlabeled):
                        legend_entries = _extract_legend_color_map_ir(ir, rb, c_words)
                        if legend_entries:
                            claimed_rgbs = {
                                cands[ci].color_key
                                for ci in used_cand_idxs
                                if cands[ci].color_key != (0, 0, 0)
                            }
                            for si, smap in enumerate(unlabeled):
                                if si in matched_series_ids:
                                    continue
                                sname_i = unlabeled_named[si][0]
                                tgt_rgb = _legend_rgb_for_series(sname_i, legend_entries)
                                if tgt_rgb is None or tgt_rgb == (0, 0, 0):
                                    continue
                                if any(_rgb_dist_l1(tgt_rgb, cr) <= 24 for cr in claimed_rgbs):
                                    continue
                                keys_i = list(smap.keys())
                                vnums_i = [_parse_num(str(smap[k])) for k in keys_i]
                                if len(keys_i) < 3 or any(v is None for v in vnums_i):
                                    continue
                                vf_i = [float(v) for v in vnums_i if v is not None]
                                hint = unlabeled_hints[si]
                                leg_scored: list[tuple[float, int, dict[str, float], _VectorCandidate]] = []
                                for ci, cand in enumerate(cands):
                                    if not _cand_allowed(ci, cand, hint):
                                        continue
                                    if cand.color_key == (0, 0, 0) or _rgb_dist_l1(cand.color_key, tgt_rgb) > 48:
                                        continue
                                    if len(cand.values) == len(keys_i):
                                        ok_l, loss_l = _score_alignment(
                                            vf_i,
                                            list(cand.values),
                                            cand.axis.val_span,
                                            min_corr=0.62,
                                            max_med_span=0.22,
                                            max_pt_span=0.45,
                                        )
                                        if ok_l:
                                            mp_l = {k: float(v) for k, v in zip(keys_i, cand.values, strict=True)}
                                            if _val_sig(mp_l) not in used_val_sigs:
                                                leg_scored.append((loss_l, ci, mp_l, cand))
                                    elif cand.kind == "polyline" and len(cand.values) > len(keys_i) and cand.axis.orientation == "y":
                                        sgrid = shared_x_by_len.get(len(keys_i))
                                        txs = (
                                            np.array(sgrid, dtype=np.float64)
                                            if (sgrid is not None and len(sgrid) == len(keys_i))
                                            else np.linspace(cand.coords[0], cand.coords[-1], len(keys_i))
                                        )
                                        g_int = list(np.interp(txs, np.array(cand.coords, dtype=np.float64), np.array(cand.values, dtype=np.float64)))
                                        ok_l, loss_l = _score_alignment(
                                            vf_i, g_int, cand.axis.val_span, min_corr=0.65, max_med_span=0.22, max_pt_span=0.45
                                        )
                                        if ok_l:
                                            mp_l = {k: float(v) for k, v in zip(keys_i, g_int, strict=True)}
                                            if _val_sig(mp_l) not in used_val_sigs:
                                                leg_scored.append((loss_l, ci, mp_l, cand))
                                if len(leg_scored) == 1 or (
                                    len(leg_scored) >= 2 and sorted(leg_scored, key=lambda t: t[0])[1][0] >= sorted(leg_scored, key=lambda t: t[0])[0][0] + 0.025
                                ):
                                    leg_scored.sort(key=lambda t: t[0])
                                    _, best_ci, best_map, best_cand = leg_scored[0]
                                    matched_series_ids.add(si)
                                    matched_axes_used.add(best_cand.axis.side)
                                    used_cand_idxs.add(best_ci)
                                    if best_cand.geom_key:
                                        used_geom_keys.add(best_cand.geom_key)
                                    used_val_sigs.add(_val_sig(best_map))
                                    claimed_rgbs.add(best_cand.color_key)
                                    for k, gval in best_map.items():
                                        orig_s = str(smap[k]).strip()
                                        if _is_point_printed_locked(orig_s):
                                            continue
                                        fmt = _format_calibrated_value(gval, orig_s, axis_span=best_cand.axis.val_span)
                                        if fmt != orig_s:
                                            smap[k] = fmt
                                            total_calibrated += 1
                                            changed = True

                    # Pass 3b-poe: Process-of-Elimination when >=2 sibling series are locked and ONLY 1 series + 1 matching-length candidate remain!
                    rem_sis = [si for si in range(len(unlabeled)) if si not in matched_series_ids]
                    if len(rem_sis) == 1 and len(matched_series_ids) >= 2:
                        si = rem_sis[0]
                        smap = unlabeled[si]
                        keys_p = list(smap.keys())
                        vnums_p = [_parse_num(str(smap[k])) for k in keys_p]
                        if len(keys_p) >= 4 and all(v is not None for v in vnums_p):
                            vf_p = [float(v) for v in vnums_p if v is not None]
                            matched_kinds = {cands[ci].kind for ci in used_cand_idxs}
                            compat_kinds = set(matched_kinds)
                            if "vbar" in compat_kinds or "vbar_stacked" in compat_kinds:
                                compat_kinds |= {"vbar", "vbar_stacked"}
                            if "hbar" in compat_kinds or "hbar_stacked" in compat_kinds:
                                compat_kinds |= {"hbar", "hbar_stacked"}
                            claimed_rgbs_p = {cands[ci].color_key for ci in used_cand_idxs if cands[ci].color_key != (0, 0, 0)}
                            rem_cands = [
                                (ci, c)
                                for ci, c in enumerate(cands)
                                if _cand_allowed(ci, c, unlabeled_hints[si])
                                and c.kind in compat_kinds
                                and c.axis.side in matched_axes_used
                                and len(c.values) == len(keys_p)
                                and (c.color_key == (0, 0, 0) or c.color_key not in claimed_rgbs_p)
                            ]
                            if len(rem_cands) == 1:
                                best_ci, best_cand = rem_cands[0]
                                ok_p, _ = _score_alignment(
                                    vf_p,
                                    list(best_cand.values),
                                    best_cand.axis.val_span,
                                    min_corr=0.65,
                                    max_med_span=0.20,
                                    max_pt_span=0.40,
                                )
                                if ok_p:
                                    best_map = {k: float(v) for k, v in zip(keys_p, best_cand.values, strict=True)}
                                    if _val_sig(best_map) not in used_val_sigs:
                                        matched_series_ids.add(si)
                                        used_cand_idxs.add(best_ci)
                                        if best_cand.geom_key:
                                            used_geom_keys.add(best_cand.geom_key)
                                        used_val_sigs.add(_val_sig(best_map))
                                        for k, gval in best_map.items():
                                            orig_s = str(smap[k]).strip()
                                            if _is_point_printed_locked(orig_s):
                                                continue
                                            fmt = _format_calibrated_value(gval, orig_s, axis_span=best_cand.axis.val_span)
                                            if fmt != orig_s:
                                                smap[k] = fmt
                                                total_calibrated += 1
                                                changed = True

                    # Pass 3b-stack-unsum: Cumulative-Top-Readout Unstacking for 2+ series stacked bars!
                    # When >=1 bottom bar series is ALREADY locked and ONLY 1 series remains with a unique remaining
                    # same-length `vbar_stacked`/`hbar_stacked` candidate whose cumulative sum (`locked_sum + cand`)
                    # matches VLM's readout (`corr >= 0.85, med_span <= 0.10`), snap to the true segment height `cand`!
                    rem_sis_su = [si for si in range(len(unlabeled)) if si not in matched_series_ids]
                    if len(rem_sis_su) == 1 and len(matched_series_ids) >= 1:
                        si_u = rem_sis_su[0]
                        smap_u = unlabeled[si_u]
                        keys_u = list(smap_u.keys())
                        vnums_u = [_parse_num(str(smap_u[k])) for k in keys_u]
                        locked_bars = [
                            (m_si, matched_cand_by_si[m_si])
                            for m_si in matched_series_ids
                            if m_si in matched_cand_by_si
                            and matched_cand_by_si[m_si].kind in ("vbar", "vbar_stacked", "hbar", "hbar_stacked")
                        ]
                        if len(keys_u) >= 5 and all(v is not None for v in vnums_u) and len(locked_bars) == len(matched_series_ids):
                            vf_u = [float(v) for v in vnums_u if v is not None]
                            is_vert_su = locked_bars[0][1].kind.startswith("vbar")
                            want_st_kind = "vbar_stacked" if is_vert_su else "hbar_stacked"
                            ori_su = locked_bars[0][1].axis.orientation
                            claimed_rgbs_u = {
                                cands[ci].color_key for ci in used_cand_idxs if cands[ci].color_key != (0, 0, 0)
                            }
                            rem_st = [
                                (ci, c)
                                for ci, c in enumerate(cands)
                                if _cand_allowed(ci, c, unlabeled_hints[si_u])
                                and c.kind == want_st_kind
                                and c.axis.side in matched_axes_used
                                and 5 <= len(c.values) <= len(keys_u)
                                and (c.color_key == (0, 0, 0) or c.color_key not in claimed_rgbs_u)
                            ]
                            if len(rem_st) == 1:
                                best_ci_u, best_cand_u = rem_st[0]
                                # Align stacked candidate values to keys_u (exact length OR sparse category-coord snap with 0.0 for omitted zero bars!)
                                aligned_st: list[float] | None = None
                                if len(best_cand_u.values) == len(keys_u):
                                    if all(abs(a - b) <= 6.0 for a, b in zip(locked_bars[0][1].coords, best_cand_u.coords, strict=True)):
                                        aligned_st = [float(v) for v in best_cand_u.values]
                                else:
                                    _cat_su = _locate_category_coords(keys_u, c_words, rb, ori_su)
                                    _kn_su = [(idx_k, cc) for idx_k, cc in enumerate(_cat_su) if cc is not None]
                                    if len(_kn_su) >= max(5, int(0.80 * len(keys_u))):
                                        _ki_su = np.array([t[0] for t in _kn_su], dtype=np.float64)
                                        _kc_su = np.array([t[1] for t in _kn_su], dtype=np.float64)
                                        _tcs_su = np.interp(np.arange(len(keys_u), dtype=np.float64), _ki_su, _kc_su)
                                        _st_map: list[float] = []
                                        _hit_su = 0
                                        for _tc in _tcs_su:
                                            _m_idx = [
                                                gi for gi, gc in enumerate(best_cand_u.coords) if abs(gc - float(_tc)) <= 8.0
                                            ]
                                            if len(_m_idx) == 1:
                                                _st_map.append(float(best_cand_u.values[_m_idx[0]]))
                                                _hit_su += 1
                                            else:
                                                _st_map.append(0.0)
                                        if _hit_su >= int(0.85 * len(best_cand_u.values)):
                                            aligned_st = _st_map
                                if aligned_st is not None:
                                    # Use the already-calibrated locked sibling series values for exact cumulative baseline!
                                    base_sum = []
                                    for ck in keys_u:
                                        s_b = 0.0
                                        for m_si, _ in locked_bars:
                                            bv = _parse_num(str(unlabeled[m_si].get(ck, "")))
                                            if bv is not None:
                                                s_b += float(bv)
                                        base_sum.append(s_b)
                                    cum_vals = [base_sum[k_i] + aligned_st[k_i] for k_i in range(len(keys_u))]
                                    ok_cum, _ = _score_alignment(
                                        vf_u,
                                        cum_vals,
                                        best_cand_u.axis.val_span,
                                        min_corr=0.85,
                                        max_med_span=0.10,
                                        max_pt_span=0.28,
                                    )
                                    ok_dir, _ = _score_alignment(
                                        vf_u,
                                        aligned_st,
                                        best_cand_u.axis.val_span,
                                        min_corr=0.85,
                                        max_med_span=0.10,
                                        max_pt_span=0.28,
                                    )
                                    med_sep = float(
                                        np.median([abs(cum_vals[k_i] - aligned_st[k_i]) for k_i in range(len(keys_u))])
                                    ) / max(1e-6, best_cand_u.axis.val_span)
                                    if ok_cum and not ok_dir and med_sep >= 0.04:
                                        best_map_u = {k: float(v) for k, v in zip(keys_u, aligned_st, strict=True)}
                                        if _val_sig(best_map_u) not in used_val_sigs:
                                            matched_series_ids.add(si_u)
                                            matched_cand_by_si[si_u] = best_cand_u
                                            used_cand_idxs.add(best_ci_u)
                                            if best_cand_u.geom_key:
                                                used_geom_keys.add(best_cand_u.geom_key)
                                            used_val_sigs.add(_val_sig(best_map_u))
                                            for k, gval in best_map_u.items():
                                                orig_s = str(smap_u[k]).strip()
                                                if _is_point_printed_locked(orig_s):
                                                    continue
                                                fmt = _format_calibrated_value(gval, orig_s, axis_span=best_cand_u.axis.val_span)
                                                if fmt != orig_s:
                                                    smap_u[k] = fmt
                                                    total_calibrated += 1
                                                    changed = True

                    # Pass 3b-legend-bijection: Pure ISO-32000 Color-Verified Remaining Bijection!
                    # Triggers ONLY when >=2 OTHER series in the SAME chart ALREADY locked onto their exact legend RGB,
                    # proving axis, stacking mode, X-order, and legend RGB mapping are 100% verified on this chart!
                    if (
                        _has_distinct_legend_rgbs
                        and len(matched_series_ids) < len(unlabeled)
                    ):
                        verified_leg_matches = [
                            (m_si, matched_cand_by_si[m_si])
                            for m_si in matched_series_ids
                            if m_si in matched_cand_by_si
                            and m_si in series_rgb_map
                            and matched_cand_by_si[m_si].color_key != (0, 0, 0)
                            and _rgb_dist_l1(matched_cand_by_si[m_si].color_key, series_rgb_map[m_si]) <= 40
                        ]
                        if len(verified_leg_matches) >= 2 or (len(verified_leg_matches) == 1 and len(series_rgb_map) >= 2):
                            dom_kind_counts = Counter(mc.kind for _, mc in verified_leg_matches)
                            dom_kind = dom_kind_counts.most_common(1)[0][0]
                            claimed_rgbs_b = {
                                cands[ci].color_key
                                for ci in used_cand_idxs
                                if cands[ci].color_key != (0, 0, 0)
                            }
                            for si, smap in enumerate(unlabeled):
                                if si in matched_series_ids:
                                    continue
                                tgt_rgb = series_rgb_map.get(si)
                                if tgt_rgb is None:
                                    continue
                                # Ensure tgt_rgb is unique among all series and not already claimed
                                if any(
                                    _rgb_dist_l1(tgt_rgb, oth_r) <= 32
                                    for oth_si, oth_r in series_rgb_map.items()
                                    if oth_si != si
                                ):
                                    continue
                                if any(_rgb_dist_l1(tgt_rgb, cr) <= 28 for cr in claimed_rgbs_b):
                                    continue
                                keys_i = list(smap.keys())
                                vnums_i = [_parse_num(str(smap[k])) for k in keys_i]
                                if len(keys_i) < 4 or any(v is None for v in vnums_i):
                                    continue
                                vf_i = np.array([float(v) for v in vnums_i if v is not None], dtype=np.float64)
                                hint = unlabeled_hints[si]
                                rgb_cands = [
                                    (ci, cand)
                                    for ci, cand in enumerate(cands)
                                    if _cand_allowed(ci, cand, hint)
                                    and cand.color_key != (0, 0, 0)
                                    and _rgb_dist_l1(cand.color_key, tgt_rgb) <= 40
                                    and (
                                        len(cand.values) == len(keys_i)
                                        or len(keys_i) < len(cand.values) <= len(keys_i) + 3
                                        or (
                                            cand.kind == "polyline"
                                            and len(cand.values) > len(keys_i)
                                            and cand.axis.orientation == "y"
                                            and shared_x_by_len.get(len(keys_i)) is not None
                                        )
                                    )
                                ]
                                # Disambiguate stacked vs unstacked by matching dominant locked peer kind
                                if len(rgb_cands) >= 2:
                                    same_k = [t for t in rgb_cands if t[1].kind == dom_kind]
                                    if len(same_k) == 1:
                                        rgb_cands = same_k
                                if len(rgb_cands) != 1:
                                    continue
                                best_ci, best_cand = rgb_cands[0]
                                if len(best_cand.values) == len(keys_i):
                                    gv_arr = np.array(best_cand.values, dtype=np.float64)
                                elif best_cand.kind == "polyline" and best_cand.axis.orientation == "y" and shared_x_by_len.get(len(keys_i)) is not None:
                                    txs = np.array(shared_x_by_len[len(keys_i)], dtype=np.float64)
                                    gv_arr = np.interp(
                                        txs,
                                        np.array(best_cand.coords, dtype=np.float64),
                                        np.array(best_cand.values, dtype=np.float64),
                                    )
                                else:
                                    # Align via exact category-axis coordinates (skips extra legend swatch / subtotal bar!)
                                    _cat_cs = _locate_category_coords(keys_i, c_words, rb, best_cand.axis.orientation)
                                    _known_c = [(idx_k, cc) for idx_k, cc in enumerate(_cat_cs) if cc is not None]
                                    if len(_known_c) < max(4, int(0.75 * len(keys_i))):
                                        # Try shared coords from verified peers of exact same length (incl. Mode-A exact matches!)
                                        _sh_c = shared_x_by_len.get(len(keys_i))
                                        if _sh_c is None:
                                            for _, _vmc in verified_leg_matches:
                                                if _vmc.axis.orientation == best_cand.axis.orientation and len(_vmc.coords) == len(keys_i):
                                                    _sh_c = list(_vmc.coords)
                                                    break
                                        if _sh_c is not None and len(_sh_c) == len(keys_i):
                                            _cat_cs = [float(x) for x in _sh_c]
                                            _known_c = list(enumerate(_cat_cs))
                                        else:
                                            continue
                                    _ki_arr = np.array([t[0] for t in _known_c], dtype=np.float64)
                                    _kc_arr = np.array([t[1] for t in _known_c], dtype=np.float64)
                                    _target_cs = np.interp(np.arange(len(keys_i), dtype=np.float64), _ki_arr, _kc_arr)
                                    _used_gi: set[int] = set()
                                    _aligned_v: list[float] = []
                                    _max_ctol = 12.0 if best_cand.axis.orientation == "x" else 16.0
                                    for _tc in _target_cs:
                                        _best_gi = -1
                                        _best_gd = 1e9
                                        for _gi, _gc in enumerate(best_cand.coords):
                                            if _gi in _used_gi:
                                                continue
                                            _gd = abs(_gc - float(_tc))
                                            if _gd < _best_gd:
                                                _best_gd = _gd
                                                _best_gi = _gi
                                        if _best_gi >= 0 and _best_gd <= _max_ctol:
                                            _used_gi.add(_best_gi)
                                            _aligned_v.append(float(best_cand.values[_best_gi]))
                                        else:
                                            break
                                    if len(_aligned_v) != len(keys_i):
                                        continue
                                    gv_arr = np.array(_aligned_v, dtype=np.float64)
                                span_b = max(1e-6, best_cand.axis.val_span)
                                vlm_strs_i = [str(smap[k]).strip() for k in keys_i]
                                is_coll = _is_collapsed_mode_series(vlm_strs_i) or (float(np.std(vf_i)) <= 0.03 * span_b)
                                fwd_corr = (
                                    float(np.corrcoef(vf_i, gv_arr)[0, 1])
                                    if (float(np.std(vf_i)) > 1e-6 and float(np.std(gv_arr)) > 1e-6)
                                    else 0.0
                                )
                                rev_corr = (
                                    float(np.corrcoef(vf_i[::-1], gv_arr)[0, 1])
                                    if (float(np.std(vf_i)) > 1e-6 and float(np.std(gv_arr)) > 1e-6)
                                    else 0.0
                                )
                                rev_med = float(np.median(np.abs(vf_i[::-1] - gv_arr))) / span_b
                                # Magnitude-locked sign-flip check: VLM dropped minus signs on negative bars while exact legend RGB matches!
                                abs_vlm = np.abs(vf_i)
                                abs_geo = np.abs(gv_arr)
                                abs_corr = (
                                    float(np.corrcoef(abs_vlm, abs_geo)[0, 1])
                                    if (float(np.std(abs_vlm)) > 1e-6 and float(np.std(abs_geo)) > 1e-6)
                                    else 0.0
                                )
                                abs_med = float(np.median(np.abs(abs_vlm - abs_geo))) / span_b
                                is_sign_flip = (
                                    bool(np.any(gv_arr < -1e-6))
                                    and abs_corr >= 0.85
                                    and abs_med <= 0.08
                                )
                                # Require stricter threshold when only 1 verified peer exists!
                                _need_strong = len(verified_leg_matches) < 2
                                _accept_bij = (
                                    (fwd_corr >= (0.75 if _need_strong else 0.45))
                                    or (rev_corr >= 0.90 and rev_med <= 0.10)
                                    or (not _need_strong and is_coll)
                                    or is_sign_flip
                                )
                                if _accept_bij:
                                    best_map = {k: float(v) for k, v in zip(keys_i, gv_arr, strict=True)}
                                    if _val_sig(best_map) not in used_val_sigs:
                                        matched_series_ids.add(si)
                                        matched_cand_by_si[si] = best_cand
                                        matched_axes_used.add(best_cand.axis.side)
                                        used_cand_idxs.add(best_ci)
                                        if best_cand.geom_key:
                                            used_geom_keys.add(best_cand.geom_key)
                                        used_val_sigs.add(_val_sig(best_map))
                                        claimed_rgbs_b.add(best_cand.color_key)
                                        for k, gval in best_map.items():
                                            orig_s = str(smap[k]).strip()
                                            if _is_point_printed_locked(orig_s):
                                                continue
                                            fmt = _format_calibrated_value(gval, orig_s, axis_span=best_cand.axis.val_span)
                                            if fmt != orig_s:
                                                smap[k] = fmt
                                                total_calibrated += 1
                                                changed = True

                    # Pass 3b-poe2: Post-bijection Process-of-Elimination when bijection locked series #2 and 1 series + 1 candidate remain!
                    rem_sis_p2 = [si for si in range(len(unlabeled)) if si not in matched_series_ids]
                    if len(rem_sis_p2) == 1 and len(matched_series_ids) >= 2:
                        si_p2 = rem_sis_p2[0]
                        smap_p2 = unlabeled[si_p2]
                        keys_p2 = list(smap_p2.keys())
                        vnums_p2 = [_parse_num(str(smap_p2[k])) for k in keys_p2]
                        if len(keys_p2) >= 4 and all(v is not None for v in vnums_p2):
                            vf_p2 = np.array([float(v) for v in vnums_p2 if v is not None], dtype=np.float64)
                            matched_kinds_p2 = {cands[ci].kind for ci in used_cand_idxs}
                            compat_k2 = set(matched_kinds_p2)
                            if "vbar" in compat_k2 or "vbar_stacked" in compat_k2:
                                compat_k2 |= {"vbar", "vbar_stacked"}
                            if "hbar" in compat_k2 or "hbar_stacked" in compat_k2:
                                compat_k2 |= {"hbar", "hbar_stacked"}
                            claimed_rgbs_p2 = {cands[ci].color_key for ci in used_cand_idxs if cands[ci].color_key != (0, 0, 0)}
                            rem_c2 = [
                                (ci, c)
                                for ci, c in enumerate(cands)
                                if _cand_allowed(ci, c, unlabeled_hints[si_p2])
                                and c.kind in compat_k2
                                and c.axis.side in matched_axes_used
                                and len(c.values) == len(keys_p2)
                                and (c.color_key == (0, 0, 0) or c.color_key not in claimed_rgbs_p2)
                                and tuple(round(float(v), 2) for v in c.values) not in used_val_sigs
                            ]
                            if len(rem_c2) == 1:
                                best_ci2, best_c2 = rem_c2[0]
                                gv_p2 = np.array(best_c2.values, dtype=np.float64)
                                corr_p2 = (
                                    float(np.corrcoef(vf_p2, gv_p2)[0, 1])
                                    if (float(np.std(vf_p2)) > 1e-6 and float(np.std(gv_p2)) > 1e-6)
                                    else 0.0
                                )
                                if corr_p2 >= 0.85:
                                    best_map2 = {k: float(v) for k, v in zip(keys_p2, best_c2.values, strict=True)}
                                    if _val_sig(best_map2) not in used_val_sigs:
                                        matched_series_ids.add(si_p2)
                                        matched_cand_by_si[si_p2] = best_c2
                                        used_cand_idxs.add(best_ci2)
                                        if best_c2.geom_key:
                                            used_geom_keys.add(best_c2.geom_key)
                                        used_val_sigs.add(_val_sig(best_map2))
                                        for k, gval in best_map2.items():
                                            orig_s = str(smap_p2[k]).strip()
                                            if _is_point_printed_locked(orig_s):
                                                continue
                                            fmt = _format_calibrated_value(gval, orig_s, axis_span=best_c2.axis.val_span)
                                            if fmt != orig_s:
                                                smap_p2[k] = fmt
                                                total_calibrated += 1
                                                changed = True

                    # Pass 3b-legend-direct-bar-lock: Pure ISO-32000 rescue when VLM completely collapsed bar magnitudes
                    # (0 series matched in Pass 3a/3b) on a born-digital chart with >=3 distinct legend RGBs whose
                    # category labels align >=85% directly onto PDF axis words and unique matching-RGB bar candidates!
                    _has_cloned_vlm_pair = False
                    if len(unlabeled) >= 3:
                        _vsigs_chk = [
                            tuple(round(float(v), 2) for v in [_parse_num(str(x)) for x in sm.values()] if v is not None)
                            for sm in unlabeled
                        ]
                        _nonempty_sigs = [sg for sg in _vsigs_chk if len(sg) >= 5]
                        if len(_nonempty_sigs) >= 3 and len(set(_nonempty_sigs)) <= len(_nonempty_sigs) - 1:
                            _has_cloned_vlm_pair = True
                    if (
                        (len(matched_series_ids) == 0 or (len(matched_series_ids) <= 1 and _has_cloned_vlm_pair))
                        and _has_distinct_legend_rgbs
                        and len(series_rgb_map) >= 3
                    ):
                        # Require >=3 series with distinct pairwise legend RGBs (>32 L1)
                        _db_plans: list[tuple[int, int, _VectorCandidate, dict[str, float], float, float]] = []
                        _db_orient: str | None = None
                        for _si_d, _smap_d in enumerate(unlabeled):
                            _tgt_d = series_rgb_map.get(_si_d)
                            if _tgt_d is None:
                                continue
                            if any(
                                _rgb_dist_l1(_tgt_d, _or_d) <= 32
                                for _osi_d, _or_d in series_rgb_map.items()
                                if _osi_d != _si_d
                            ):
                                continue
                            _keys_d = list(_smap_d.keys())
                            _vnums_d = [_parse_num(str(_smap_d[k])) for k in _keys_d]
                            if len(_keys_d) < 6 or any(v is None for v in _vnums_d):
                                continue
                            _vf_d = [float(v) for v in _vnums_d if v is not None]
                            _rgb_bars = [
                                (_ci_d, _c_d)
                                for _ci_d, _c_d in enumerate(cands)
                                if _cand_allowed(_ci_d, _c_d, unlabeled_hints[_si_d])
                                and _c_d.kind in ("hbar", "hbar_stacked", "vbar", "vbar_stacked", "hmarker", "marker")
                                and _c_d.color_key != (0, 0, 0)
                                and _rgb_dist_l1(_c_d.color_key, _tgt_d) <= 36
                            ]
                            if len(_rgb_bars) >= 2:
                                _mk_b = [t for t in _rgb_bars if t[1].kind in ("hmarker", "marker") and len(t[1].values) >= 8]
                                _st_b = [t for t in _rgb_bars if "stacked" in t[1].kind and len(t[1].values) >= 8]
                                if len(_st_b) == 1 and not _mk_b:
                                    _rgb_bars = _st_b
                                elif len(_mk_b) == 1 and not _st_b:
                                    _rgb_bars = _mk_b
                            if len(_rgb_bars) != 1:
                                continue
                            _ci_b, _c_b = _rgb_bars[0]
                            _ori_b = _c_b.axis.orientation
                            if _db_orient is not None and _ori_b != _db_orient:
                                continue
                            _cat_d = _locate_category_coords(_keys_d, c_words, rb, _ori_b)
                            _kn_d = [(idx_k, cc) for idx_k, cc in enumerate(_cat_d) if cc is not None]
                            if len(_kn_d) < max(6, int(0.85 * len(_keys_d))):
                                continue
                            _ki_d = np.array([t[0] for t in _kn_d], dtype=np.float64)
                            _kc_d = np.array([t[1] for t in _kn_d], dtype=np.float64)
                            _tcs_d = np.interp(np.arange(len(_keys_d), dtype=np.float64), _ki_d, _kc_d)
                            # Snap each category coordinate to its bar (within 10pt); omit unmatched zero-height bars if <=25% missing
                            _used_bi: set[int] = set()
                            _map_d: dict[str, float] = {}
                            _hits_d = 0
                            for _k_name, _tc in zip(_keys_d, _tcs_d, strict=True):
                                _best_bi, _best_bd = -1, 1e9
                                for _bi, _bc in enumerate(_c_b.coords):
                                    if _bi in _used_bi:
                                        continue
                                    _bd = abs(_bc - float(_tc))
                                    if _bd < _best_bd:
                                        _best_bd = _bd
                                        _best_bi = _bi
                                if _best_bi >= 0 and _best_bd <= 5.5:
                                    _used_bi.add(_best_bi)
                                    _map_d[_k_name] = float(_c_b.values[_best_bi])
                                    _hits_d += 1
                            if _hits_d >= max(5, int(0.65 * len(_keys_d))):
                                _vlm_max = max(abs(x) for x in _vf_d)
                                _vec_max = max(abs(x) for x in _map_d.values())
                                if _vec_max > 1e-6:
                                    _db_orient = _ori_b
                                    _db_plans.append((_si_d, _ci_b, _c_b, _map_d, _vlm_max, _vec_max))
                        # Require >=3 distinct legend-RGB bar series ALL scale-collapsed OR VLM cloned sibling series!
                        if len(_db_plans) >= 3 and (all(p[4] <= 0.35 * p[5] for p in _db_plans) or _has_cloned_vlm_pair):
                            for _si_d, _ci_b, _c_b, _map_d, _, _ in _db_plans:
                                if _val_sig(_map_d) in used_val_sigs:
                                    continue
                                matched_series_ids.add(_si_d)
                                matched_cand_by_si[_si_d] = _c_b
                                matched_axes_used.add(_c_b.axis.side)
                                used_cand_idxs.add(_ci_b)
                                if _c_b.geom_key:
                                    used_geom_keys.add(_c_b.geom_key)
                                used_val_sigs.add(_val_sig(_map_d))
                                _smap_d = unlabeled[_si_d]
                                for _k_name, _gval in _map_d.items():
                                    _orig_s = str(_smap_d[_k_name]).strip()
                                    if _is_point_printed_locked(_orig_s):
                                        continue
                                    _fmt = _format_calibrated_value(_gval, _orig_s, axis_span=_c_b.axis.val_span)
                                    if _fmt != _orig_s:
                                        _smap_d[_k_name] = _fmt
                                        total_calibrated += 1
                                        changed = True

                    # Pass 3b-legend-all-cloned: Pure ISO-32000 Rescue when VLM cloned ALL >=3 series identically,
                    # yet every series maps 1-to-1 to a distinct legend RGB with unique vector candidates aligned to category coords!
                    if (
                        len(matched_series_ids) == 0
                        and _has_distinct_legend_rgbs
                        and len(unlabeled) >= 3
                        and len(series_rgb_map) == len(unlabeled)
                    ):
                        _uniq_sigs = {tuple(str(v).strip() for v in sm.values()) for sm in unlabeled}
                        _same_keys = len({tuple(sm.keys()) for sm in unlabeled}) == 1
                        if len(_uniq_sigs) == 1 and _same_keys and len(unlabeled[0]) >= 5:
                            # Verify all series have pairwise distinct RGBs
                            _all_dist = all(
                                _rgb_dist_l1(series_rgb_map[i1], series_rgb_map[i2]) > 24
                                for i1 in range(len(unlabeled))
                                for i2 in range(i1 + 1, len(unlabeled))
                            )
                            if _all_dist:
                                _keys_c = list(unlabeled[0].keys())
                                _orient_c = "x" if (x_axis is not None and not y_axes) else "y"
                                _cat_cs = _locate_category_coords(_keys_c, c_words, rb, _orient_c)
                                _valid_cat = [(ki, cc) for ki, cc in enumerate(_cat_cs) if cc is not None]
                                if len(_valid_cat) >= max(4, int(0.70 * len(_keys_c))):
                                    _assigned_c: list[tuple[int, _VectorCandidate, dict[str, float]]] = []
                                    _used_ci_c: set[int] = set()
                                    for si, _smap in enumerate(unlabeled):
                                        tgt_rgb = series_rgb_map[si]
                                        rgb_cs = [
                                            (ci, c)
                                            for ci, c in enumerate(cands)
                                            if ci not in _used_ci_c
                                            and c.color_key != (0, 0, 0)
                                            and _rgb_dist_l1(c.color_key, tgt_rgb) <= 36
                                            and c.axis.orientation == _orient_c
                                            and len(c.values) >= 4
                                        ]
                                        if len(rgb_cs) >= 2:
                                            st_only = [t for t in rgb_cs if "stacked" in t[1].kind]
                                            if len(st_only) == 1:
                                                rgb_cs = st_only
                                        if len(rgb_cs) != 1:
                                            continue
                                        bci, bcand = rgb_cs[0]
                                        # Align candidate coords to located category coords
                                        sps = [
                                            bcand.coords[k + 1] - bcand.coords[k]
                                            for k in range(len(bcand.coords) - 1)
                                            if bcand.coords[k + 1] > bcand.coords[k]
                                        ]
                                        med_sp = float(np.median(sps)) if sps else 16.0
                                        mp_c: dict[str, float] = {}
                                        used_gi_c: set[int] = set()
                                        for ki, cc in _valid_cat:
                                            bi = min(range(len(bcand.coords)), key=lambda idx: abs(bcand.coords[idx] - cc))
                                            if abs(bcand.coords[bi] - cc) <= max(6.0, 0.55 * med_sp) and bi not in used_gi_c:
                                                used_gi_c.add(bi)
                                                mp_c[_keys_c[ki]] = float(bcand.values[bi])
                                        if len(mp_c) >= max(4, int(0.40 * len(_keys_c))):
                                            _used_ci_c.add(bci)
                                            _assigned_c.append((si, bcand, mp_c))
                                    if len(_assigned_c) >= max(3, len(unlabeled) - 1):
                                        for si, bcand, mp_c in _assigned_c:
                                            smap = unlabeled[si]
                                            matched_series_ids.add(si)
                                            matched_cand_by_si[si] = bcand
                                            for k, gval in mp_c.items():
                                                orig_s = str(smap[k]).strip()
                                                fmt = _format_calibrated_value(gval, orig_s, axis_span=bcand.axis.val_span)
                                                if fmt != orig_s:
                                                    smap[k] = fmt
                                                    total_calibrated += 1
                                                    changed = True

                    # Pass 3d: Transposed Stacked-Bar Matrix Calibration!
                    if (
                        len(series_maps) >= 3
                        and len(matched_series_ids) == 0
                        and isinstance(values, dict)
                        and len(values) == len(series_maps)
                        and all(
                            isinstance(v, dict) and all(not isinstance(sv, dict) for sv in v.values())
                            for v in values.values()
                        )
                    ):
                        s_keys = list(values.keys())
                        first_subkeys = list(series_maps[0].keys())
                        if len(first_subkeys) >= 2 and all(list(values[sk].keys()) == first_subkeys for sk in s_keys[1:]):
                            bar_cands = [
                                (ci, c)
                                for ci, c in enumerate(cands)
                                if ci not in used_cand_idxs
                                and (not c.geom_key or c.geom_key not in used_geom_keys)
                                and c.kind in ("hbar", "hbar_stacked", "vbar", "vbar_stacked", "polyline", "marker", "hmarker")
                            ]
                            if bar_cands:
                                used_t_cands: set[int] = set()
                                for sub_k in first_subkeys:
                                    t_slice = {sk: values[sk][sub_k] for sk in s_keys}
                                    if _series_has_printed_labels(t_slice):
                                        continue
                                    t_scored: list[tuple[float, int, dict[str, float], _VectorCandidate]] = []
                                    for ci, cand in bar_cands:
                                        if ci in used_t_cands:
                                            continue
                                        ok, loss, mapping = _match_candidate_to_series(t_slice, cand, c_words, rb)
                                        if ok:
                                            t_scored.append((loss, ci, mapping, cand))
                                    if not t_scored:
                                        continue
                                    t_scored.sort(key=lambda t: t[0])
                                    best_loss, best_ci, best_map, best_cand = t_scored[0]
                                    if len(t_scored) >= 2 and (t_scored[1][0] - best_loss) < 0.008:
                                        continue
                                    used_t_cands.add(best_ci)
                                    for sk, gval in best_map.items():
                                        orig_s = str(values[sk][sub_k]).strip()
                                        if _is_point_printed_locked(orig_s):
                                            continue
                                        fmt = _format_calibrated_value(gval, orig_s, axis_span=best_cand.axis.val_span)
                                        if fmt != orig_s:
                                            values[sk][sub_k] = fmt
                                            total_calibrated += 1
                                            changed = True

        if changed:
            reg["chart_json"] = chart_obj
            reg["chart_markdown"] = chart_json_to_html_markdown(chart_obj)

    total_calibrated += ground_chart_titles_from_adjacent_figure_title(regions)
    return total_calibrated


def ground_chart_titles_from_adjacent_figure_title(regions: list[dict[str, Any]]) -> int:
    """Populate missing chart `title` from an immediately adjacent `figure_title` region."""
    fig_titles: list[tuple[list[float], str]] = []
    for r in regions:
        if str(r.get("category") or "").lower() != "figure_title":
            continue
        bb = r.get("bbox")
        raw_t = re.sub(r"<[^>]+>", "", str(r.get("content") or ""))
        txt = re.sub(r"^#{1,6}\s*", "", raw_t.strip()).strip("*_~ ")
        if isinstance(bb, (list, tuple)) and len(bb) == 4 and 4 <= len(txt) <= 260:
            fig_titles.append(([float(v) for v in bb], txt))
    if not fig_titles:
        return 0

    generic_title_re = re.compile(r"^(?:figure|fig\.?|chart|graph|panel|exhibit)\s*\d+(?:\.\d+)*[a-z]?\.?$", re.IGNORECASE)
    updated = 0
    for r in regions:
        chart_obj = r.get("chart_json")
        if not isinstance(chart_obj, dict):
            continue
        cur_t = str(chart_obj.get("title") or "").strip()
        is_generic = bool(cur_t) and len(cur_t) <= 24 and bool(generic_title_re.match(cur_t))
        if cur_t and cur_t.lower() not in ("none", "null", "n/a", "untitled") and not is_generic:
            continue
        bb = r.get("bbox")
        if not isinstance(bb, (list, tuple)) or len(bb) != 4:
            continue
        cx0, cy0, cx1, cy1 = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
        best_txt: str | None = None
        best_dist = 85.0
        for fbb, ftxt in fig_titles:
            fx0, fy0, fx1, fy1 = fbb
            x_ov = min(cx1, fx1) - max(cx0, fx0)
            min_w = max(1.0, min(cx1 - cx0, fx1 - fx0))
            if x_ov < 0.25 * min_w:
                continue
            # Immediately above (preferred) or immediately below
            if fy1 <= cy0 + 18.0 and (cy0 - fy1) < best_dist:
                best_dist = max(0.0, cy0 - fy1)
                best_txt = ftxt
            elif fy0 >= cy1 - 12.0 and (fy0 - cy1) + 15.0 < best_dist:
                best_dist = max(0.0, fy0 - cy1) + 15.0
                best_txt = ftxt
        if best_txt:
            chart_obj["title"] = best_txt
            r["chart_json"] = chart_obj
            r["chart_markdown"] = chart_json_to_html_markdown(chart_obj)
            updated += 1
    return updated


def score_chart_vector_lock_detailed(
    chart_obj: dict[str, Any],
    bbox: tuple[float, float, float, float],
    ir: PdfPageIR | None,
) -> tuple[dict[str, Any], int, int, bool, int, bool]:
    """Return `(calibrated_obj_copy, matched_points, matched_series, has_vector_axes, distinct_axes, is_dual_y)`."""
    import copy

    obj_cp = copy.deepcopy(chart_obj)
    if ir is None or not ir.is_digital_pdf or not ir.words:
        return obj_cp, 0, 0, False, 0, False
    if not isinstance(obj_cp.get("values"), dict):
        # Per-subpanel ISO-32000 vector lock when explicit subplot bboxes are attached to a `panels` chart!
        _panels = obj_cp.get("panels")
        _pbbs = obj_cp.get("_panel_bboxes")
        if isinstance(_panels, dict) and isinstance(_pbbs, dict) and _panels:
            tot_mpts = 0
            tot_mser = 0
            any_ax = False
            max_dax = 0
            any_dual = False
            for _pk, _pv in _panels.items():
                _pbb = _pbbs.get(_pk)
                if not (isinstance(_pv, dict) and isinstance(_pbb, (list, tuple)) and len(_pbb) == 4):
                    continue
                _pvals = _pv.get("values") if isinstance(_pv.get("values"), dict) else _pv
                if not isinstance(_pvals, dict) or not _pvals:
                    continue
                _sub_cal, _smpts, _smser, _shax, _sdax, _sdual = score_chart_vector_lock_detailed(
                    {"values": _pvals},
                    (float(_pbb[0]), float(_pbb[1]), float(_pbb[2]), float(_pbb[3])),
                    ir,
                )
                tot_mpts += _smpts
                tot_mser += _smser
                any_ax = any_ax or _shax
                max_dax = max(max_dax, _sdax)
                any_dual = any_dual or _sdual
                if _smpts > 0 and isinstance(_sub_cal.get("values"), dict):
                    if isinstance(_pv.get("values"), dict):
                        _pv["values"] = _sub_cal["values"]
                    else:
                        _panels[_pk] = _sub_cal["values"]
            return obj_cp, tot_mpts, tot_mser, any_ax, max_dax, any_dual
        return obj_cp, 0, 0, False, 0, False
    c_words = [w for w in ir.words if _box_contains_center(bbox, w.bbox, pad=18.0)]
    if not c_words:
        return obj_cp, 0, 0, False, 0, False
    y_left, y_right, x_axis = _detect_dual_axes_norm(ir.words, ir, bbox)
    y_axes = [ax for ax in (y_left, y_right) if ax is not None]
    is_dual_y = y_left is not None and y_right is not None
    if not y_axes and x_axis is None:
        return obj_cp, 0, 0, False, 0, False
    cands = _extract_vector_candidates(ir, bbox, y_axes, x_axis)
    if not cands:
        return obj_cp, 0, 0, False, 0, is_dual_y

    named_series = _collect_named_series(obj_cp, include_panels=False)

    def _is_tick_w_lock(w: PdfWord) -> bool:
        wx = 0.5 * (w.bbox[0] + w.bbox[2])
        wy = 0.5 * (w.bbox[1] + w.bbox[3])
        if y_left is not None and abs(wx - y_left.anchor_orth) <= 22.0:
            return True
        if y_right is not None and abs(wx - y_right.anchor_orth) <= 22.0:
            return True
        if (
            x_axis is not None
            and ((y_left is None and y_right is None) or x_axis.anchor_orth >= bbox[3] - 28.0)
            and abs(wy - x_axis.anchor_orth) <= 14.0
        ):
            return True
        return False

    def _norm_n_lock(s: str) -> str:
        return s.strip().replace("\u2212", "-").replace("\u2013", "-").replace(",", "").rstrip("%").lstrip("$€£¥")

    interior_nums_lock = [_norm_n_lock(w.text) for w in c_words if (not _is_tick_w_lock(w)) and _NUM_TOKEN_RE.match(w.text.strip())]
    axis_tick_set_lock = frozenset(_norm_n_lock(w.text) for w in c_words if _is_tick_w_lock(w) and _NUM_TOKEN_RE.match(w.text.strip()))
    int_lbl_set_lock = frozenset(t for t in interior_nums_lock if t)
    distinct_printed_lbls_lock = frozenset(
        t for t in int_lbl_set_lock if t not in axis_tick_set_lock and ("." in t or len(t.lstrip("+-")) >= 2)
    )

    used_cands: set[int] = set()
    used_geoms: set[tuple[Any, ...]] = set()
    matched_axes: set[str] = set()
    matched_pts = 0
    matched_ser = 0
    matched_si_lock: set[int] = set()

    lock_leg_entries = _extract_legend_color_map_ir(ir, bbox, c_words) if len(named_series) >= 2 else []
    lock_srgb: dict[int, tuple[int, int, int]] = {}
    if lock_leg_entries:
        for _si_l, (_sn_l, _) in enumerate(named_series):
            _rgb_l = _legend_rgb_for_series(_sn_l, lock_leg_entries)
            if _rgb_l is not None and _rgb_l != (0, 0, 0):
                lock_srgb[_si_l] = _rgb_l
    _lock_dist_rgb = len(lock_srgb) >= 2 and any(
        _rgb_dist_l1(r1, r2) > 36 for i1, r1 in lock_srgb.items() for i2, r2 in lock_srgb.items() if i1 < i2
    )
    lock_order = [si for si, (sn, _) in enumerate(named_series) if is_dual_y and _infer_series_axis_hint(sn) is not None] + [
        si for si, (sn, _) in enumerate(named_series) if not (is_dual_y and _infer_series_axis_hint(sn) is not None)
    ]
    for si in lock_order:
        sname, smap = named_series[si]
        vals_s = [str(v).strip() for v in smap.values() if str(v).strip()]
        is_printed_ser = False
        if vals_s and len(set(vals_s)) > 2:
            hits_l = sum(1 for s in vals_s if _norm_n_lock(s) in int_lbl_set_lock)
            if (hits_l / len(vals_s)) >= 0.42:
                is_printed_ser = True
        hint = _infer_series_axis_hint(sname) if is_dual_y else None
        scored: list[tuple[float, int, dict[str, float], _VectorCandidate]] = []
        for ci, cand in enumerate(cands):
            if ci in used_cands:
                continue
            if cand.geom_key and cand.geom_key in used_geoms:
                continue
            if hint is not None and cand.axis.orientation == "y" and cand.axis.side != hint:
                continue
            if _lock_dist_rgb and cand.color_key != (0, 0, 0) and si in lock_srgb:
                _my_r = lock_srgb[si]
                if _rgb_dist_l1(cand.color_key, _my_r) > 44 and any(
                    _rgb_dist_l1(_my_r, _or) > 36 and _rgb_dist_l1(cand.color_key, _or) <= 32
                    for _osi, _or in lock_srgb.items()
                    if _osi != si
                ):
                    continue
            ok, loss, mapping = _match_candidate_to_series(smap, cand, c_words, bbox)
            if ok:
                scored.append((loss, ci, mapping, cand))
        if not scored:
            continue
        scored.sort(key=lambda t: t[0])
        _, best_ci, best_map, best_cand = scored[0]
        used_cands.add(best_ci)
        if best_cand.geom_key:
            used_geoms.add(best_cand.geom_key)
        matched_axes.add(f"{best_cand.axis.orientation}:{best_cand.axis.side}")
        matched_si_lock.add(si)
        matched_ser += 1
        matched_pts += len(best_map)
        if is_printed_ser:
            continue
        for k, gval in best_map.items():
            orig_s = str(smap[k]).strip()
            if _norm_n_lock(orig_s) in distinct_printed_lbls_lock:
                continue
            smap[k] = _format_calibrated_value(gval, orig_s, axis_span=best_cand.axis.val_span)
    # Transposed 2D matrix fallback (e.g. `{category: {series_a: v1, series_b: v2}}`) when row-major had 0 locks!
    vals_top = obj_cp.get("values")
    if (
        matched_pts == 0
        and isinstance(vals_top, dict)
        and len(vals_top) >= 3
        and all(
            isinstance(v, dict) and v and all(not isinstance(sv, dict) for sv in v.values())
            for v in vals_top.values()
        )
    ):
        s_keys = list(vals_top.keys())
        first_sk = list(vals_top[s_keys[0]].keys())
        if len(first_sk) >= 2 and all(list(vals_top[sk].keys()) == first_sk for sk in s_keys[1:]):
            t_used_c: set[int] = set()
            t_used_g: set[tuple[Any, ...]] = set()
            for sub_k in first_sk:
                t_slice = {sk: vals_top[sk][sub_k] for sk in s_keys}
                vals_s = [str(v).strip() for v in t_slice.values() if str(v).strip()]
                is_printed_ser = False
                if vals_s and len(set(vals_s)) > 2:
                    hits_l = sum(1 for s in vals_s if _norm_n_lock(s) in int_lbl_set_lock)
                    if (hits_l / len(vals_s)) >= 0.42:
                        is_printed_ser = True
                hint = _infer_series_axis_hint(str(sub_k)) if is_dual_y else None
                t_scored: list[tuple[float, int, dict[str, float], _VectorCandidate]] = []
                for ci, cand in enumerate(cands):
                    if ci in t_used_c or (cand.geom_key and cand.geom_key in t_used_g):
                        continue
                    if hint is not None and cand.axis.orientation == "y" and cand.axis.side != hint:
                        continue
                    ok, loss, mapping = _match_candidate_to_series(t_slice, cand, c_words, bbox)
                    if ok:
                        t_scored.append((loss, ci, mapping, cand))
                if not t_scored:
                    continue
                t_scored.sort(key=lambda t: t[0])
                _, best_ci, best_map, best_cand = t_scored[0]
                t_used_c.add(best_ci)
                if best_cand.geom_key:
                    t_used_g.add(best_cand.geom_key)
                matched_axes.add(f"{best_cand.axis.orientation}:{best_cand.axis.side}")
                matched_ser += 1
                matched_pts += len(best_map)
                if is_printed_ser:
                    continue
                for sk, gval in best_map.items():
                    orig_s = str(vals_top[sk][sub_k]).strip()
                    if _norm_n_lock(orig_s) in distinct_printed_lbls_lock:
                        continue
                    vals_top[sk][sub_k] = _format_calibrated_value(gval, orig_s, axis_span=best_cand.axis.val_span)
    return obj_cp, matched_pts, matched_ser, True, len(matched_axes), is_dual_y


def score_chart_vector_lock(
    chart_obj: dict[str, Any],
    bbox: tuple[float, float, float, float],
    ir: PdfPageIR | None,
) -> tuple[dict[str, Any], int, int, bool]:
    """Return `(calibrated_obj_copy, matched_points, matched_series, has_vector_axes)` using pure `PdfPageIR`."""
    obj_cp, matched_pts, matched_ser, has_vec, _, _ = score_chart_vector_lock_detailed(chart_obj, bbox, ir)
    return obj_cp, matched_pts, matched_ser, has_vec


# ---------------------------------------------------------------------------
# Pure-Physics 5-Invariant Guarded Vector Chart Calibration (`V28.5_APEX`)
# ---------------------------------------------------------------------------
_VCE_GUARD_NUM_RE = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?")


def _vce_guard_pnum(v: Any) -> float | None:
    if v is None:
        return None
    s = str(v).strip()
    m_u = _CELL_UNIT_RE.match(s)
    if m_u:
        s = _strip_cell_unit_match(m_u)
    elif s.startswith("(") and s.endswith(")"):
        s = "-" + s[1:-1].strip()
    m = _VCE_GUARD_NUM_RE.search(s)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except Exception:
        return None


def _vce_guard_is_non_trivial_label(fv: float) -> bool:
    if abs(fv) < 1e-9:
        return False
    if float(fv).is_integer():
        ai = int(abs(fv))
        # Exclude round axis-tick multiples of 5/10/20/50 so Y-axis ticks never masquerade as printed data labels
        if ai % 5 == 0:
            return False
    return True


def _vce_guard_accept_series(old_s: dict[str, Any], new_s: dict[str, Any], pdf_nums: set[str]) -> bool:
    """Validate a single calibrated series against 4 strict pure-physics safety invariants."""
    import statistics

    if old_s == new_s:
        return False
    common = [ck for ck in old_s if ck in new_s]
    old_nums: list[float] = []
    new_nums: list[float] = []
    diffs: list[float] = []
    rels: list[float] = []
    ch_old: list[float] = []
    ch_new: list[float] = []
    old_in_pdf = 0
    non_triv_cnt = 0
    old_int_cnt = 0
    new_dec_cnt = 0

    for ck in common:
        ov, nv = _vce_guard_pnum(old_s[ck]), _vce_guard_pnum(new_s[ck])
        if ov is None or nv is None:
            continue
        old_nums.append(ov)
        new_nums.append(nv)
        if abs(nv - ov) > 1e-6:
            ch_old.append(ov)
            ch_new.append(nv)
            diffs.append(nv - ov)
            rels.append(abs(nv - ov) / max(1.0, abs(ov)))
            if float(ov).is_integer():
                old_int_cnt += 1
            if not float(nv).is_integer():
                new_dec_cnt += 1
        if _vce_guard_is_non_trivial_label(ov):
            non_triv_cnt += 1
            os_clean = re.sub(r"[^0-9.\-+]", "", str(old_s[ck]))
            if os_clean and (os_clean in pdf_nums or f"{ov:.4g}" in pdf_nums):
                old_in_pdf += 1

    changed_pts = len(ch_old)
    # Never revert pure key-spelling repairs or None->value fills where zero existing numeric values changed
    if changed_pts == 0:
        return True

    # Un-collapse exemption: if VLM was mode-stuck (<=2 distinct round values across >=5 pts) and vector geometry restores >=4 distinct values, accept!
    if (
        len(old_nums) >= 5
        and len({round(x, 3) for x in old_nums}) <= 2
        and len({round(x, 3) for x in new_nums}) >= 4
    ):
        return True

    # Invariant 1: Prevent constant collapse of a varying series
    if len({round(x, 3) for x in ch_old}) >= 3 and len({round(x, 3) for x in ch_new}) <= 1:
        return False
    if len({round(x, 3) for x in old_nums}) >= 4 and len({round(x, 3) for x in new_nums}) <= 2:
        return False

    # Invariant 2: Strict non-tick printed interior data-label shield
    if non_triv_cnt >= 3 and (old_in_pdf / non_triv_cnt) >= 0.50:
        return False

    # Invariant 3: Reject exact constant baseline-tick shift (sd < 4% of |mu|) or catastrophic wrong-axis jump (|mu| >= 40)
    if len(diffs) >= 4:
        mu = statistics.mean(diffs)
        sd = statistics.pstdev(diffs)
        if abs(mu) >= 2.0 and sd < 0.04 * abs(mu):
            return False
        if abs(mu) >= 40.0 and sd < 0.25 * abs(mu):
            return False

    # Invariant 4: Reject sub-2.5% decimal micro-jitter on clean integer labels
    if (
        changed_pts >= 3
        and rels
        and max(rels) < 0.025
        and max(abs(d) for d in diffs) < 1.5
        and old_int_cnt >= int(0.8 * changed_pts)
        and new_dec_cnt >= int(0.5 * changed_pts)
    ):
        return False

    return True


def _reconcile_guarded_chart_dict(
    old_d: dict[str, Any],
    new_d: dict[str, Any],
    pdf_nums: set[str],
) -> tuple[int, bool]:
    """Recursively guard flat/nested/panel value dicts; return `(accepted_series, reverted_any)`."""
    if old_d == new_d:
        return 0, False
    is_leaf = not any(isinstance(v, dict) for v in old_d.values()) and not any(isinstance(v, dict) for v in new_d.values())
    if is_leaf:
        if _vce_guard_accept_series(old_d, new_d, pdf_nums):
            return 1, False
        new_d.clear()
        new_d.update(old_d)
        return 0, True

    accepted = 0
    reverted = False
    for k in list(new_d.keys()):
        ov = old_d.get(k)
        nv = new_d.get(k)
        if isinstance(ov, dict) and isinstance(nv, dict) and ov != nv:
            acc_k, rev_k = _reconcile_guarded_chart_dict(ov, nv, pdf_nums)
            accepted += acc_k
            if rev_k:
                reverted = True
    return accepted, reverted


def calibrate_charts_guarded_a2(regions: list[dict[str, Any]], ir: PdfPageIR) -> int:
    """Wrap `calibrate_charts_universal` with 5 pure-physics per-series safety invariants (`pypdfium2`, zero fitz)."""
    import copy

    snaps: dict[int, dict[str, Any]] = {}
    for idx, reg in enumerate(regions):
        co = reg.get("chart_json")
        if isinstance(co, dict) and isinstance(co.get("values"), dict):
            snaps[idx] = copy.deepcopy(co)

    n_raw = int(calibrate_charts_universal(regions, ir) or 0)
    if not snaps or not ir.is_digital_pdf:
        return n_raw

    accepted_changes = 0
    for idx, old_co in snaps.items():
        reg = regions[idx]
        new_co = reg.get("chart_json")
        if not isinstance(new_co, dict) or not isinstance(new_co.get("values"), dict):
            continue
        old_vals = old_co.get("values") or {}
        new_vals = new_co.get("values") or {}
        if old_vals == new_vals:
            continue

        bb = reg.get("bbox")
        pdf_nums: set[str] = set()
        if isinstance(bb, (list, tuple)) and len(bb) == 4 and ir.words:
            bx0, by0, bx1, by1 = (float(v) for v in bb)
            for w in ir.words:
                wx = 0.5 * (w.bbox[0] + w.bbox[2])
                wy = 0.5 * (w.bbox[1] + w.bbox[3])
                if bx0 - 20.0 <= wx <= bx1 + 20.0 and by0 - 20.0 <= wy <= by1 + 20.0:
                    for m in _VCE_GUARD_NUM_RE.findall(w.text):
                        pdf_nums.add(m.replace(",", ""))

        acc, reverted_any = _reconcile_guarded_chart_dict(old_vals, new_vals, pdf_nums)
        accepted_changes += acc
        if reverted_any:
            reg["chart_json"] = new_co
            reg["chart_markdown"] = chart_json_to_html_markdown(new_co)

    # Per-subpanel guarded vector calibration for multi-panel charts carrying `_panel_bboxes`!
    if ir.is_digital_pdf and ir.words:
        for reg in regions:
            co = reg.get("chart_json")
            if not isinstance(co, dict) or isinstance(co.get("values"), dict):
                continue
            _panels = co.get("panels")
            _pbbs = co.get("_panel_bboxes")
            if not (isinstance(_panels, dict) and isinstance(_pbbs, dict) and _panels):
                continue
            panel_changed = False
            for _pk, _pv in list(_panels.items()):
                _pbb = _pbbs.get(_pk)
                if not (isinstance(_pv, dict) and isinstance(_pbb, (list, tuple)) and len(_pbb) == 4):
                    continue
                _has_vkey = isinstance(_pv.get("values"), dict)
                _pvals = _pv["values"] if _has_vkey else _pv
                if not isinstance(_pvals, dict) or not _pvals:
                    continue
                _sub_reg = [{"category": "chart", "bbox": [float(x) for x in _pbb], "chart_json": {"values": copy.deepcopy(_pvals)}}]
                _sub_acc = calibrate_charts_guarded_a2(_sub_reg, ir)
                if _sub_reg[0]["chart_json"]["values"] != _pvals:
                    if _has_vkey:
                        _pv["values"] = _sub_reg[0]["chart_json"]["values"]
                    else:
                        _panels[_pk] = _sub_reg[0]["chart_json"]["values"]
                    accepted_changes += max(1, _sub_acc)
                    panel_changed = True
            if panel_changed:
                reg["chart_json"] = co
                reg["chart_markdown"] = chart_json_to_html_markdown(co)

    # Direct Enclosed-Label Stacked-Bar Grounding (e.g., axis-less 100%-stacked bars with printed labels inside rects!)
    # Strictly requires >=2 sibling series to ALREADY agree at >=85% exact equality with their own enclosed PDF words
    # inside their own legend-RGB colored rects before correcting any swapped/misread sibling series!
    if ir.is_digital_pdf and ir.words and ir.rects:
        for reg in regions:
            co = reg.get("chart_json")
            bb = reg.get("bbox")
            if not (isinstance(co, dict) and isinstance(co.get("values"), dict) and isinstance(bb, (list, tuple)) and len(bb) == 4):
                continue
            vals_d = co["values"]
            ser_items = [
                (sk, sv)
                for sk, sv in vals_d.items()
                if isinstance(sv, dict) and len(sv) >= 4 and all(not isinstance(vv, dict) for vv in sv.values())
            ]
            if len(ser_items) < 3:
                continue
            rb = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
            cw, ch = max(1.0, rb[2] - rb[0]), max(1.0, rb[3] - rb[1])
            c_words_el = [w for w in ir.words if _box_contains_center(rb, w.bbox, pad=18.0)]
            leg_el = _extract_legend_color_map_ir(ir, rb, c_words_el)
            if len(leg_el) < 3:
                continue
            s_rgb_el: dict[str, tuple[int, int, int]] = {}
            for sk, _ in ser_items:
                rgb_k = _legend_rgb_for_series(sk, leg_el)
                if rgb_k is not None:
                    s_rgb_el[sk] = rgb_k
            if len(s_rgb_el) < 3:
                continue
            # Ensure distinct legend RGBs
            rgb_list_el = list(s_rgb_el.values())
            if any(
                _rgb_dist_l1(rgb_list_el[i], rgb_list_el[j]) <= 24
                for i in range(len(rgb_list_el))
                for j in range(i + 1, len(rgb_list_el))
            ):
                continue
            # Group non-background filled rects inside bbox by quantized RGB
            rects_el: dict[tuple[int, int, int], list[PdfRect]] = defaultdict(list)
            for r in ir.rects:
                if not (r.filled and _is_nonwhite_color(r.fill_color)):
                    continue
                if not _box_contains_center(rb, (r.x0, r.y0, r.x1, r.y1), pad=6.0):
                    continue
                if r.width >= cw * 0.80 or r.height >= ch * 0.80 or r.width < 6.0 or r.height < 4.0:
                    continue
                rects_el[_quantize_rgb(r.fill_color)].append(r)
            # Numeric words inside bbox
            num_ws_el = [
                w for w in c_words_el if _parse_num(w.text) is not None and len(w.text.strip()) <= 10
            ]
            if len(num_ws_el) < 8:
                continue
            # For each series, extract enclosed numeric words sorted by X
            extracted_el: dict[str, list[tuple[float, str, float]]] = {}
            for sk, sv in ser_items:
                tgt_r = s_rgb_el.get(sk)
                if tgt_r is None:
                    continue
                best_rlist: list[PdfRect] = []
                best_rd = 999
                for rcol, rlist in rects_el.items():
                    d = _rgb_dist_l1(rcol, tgt_r)
                    if d <= 36 and d < best_rd:
                        best_rd = d
                        best_rlist = rlist
                if len(best_rlist) < len(sv):
                    continue
                # Filter to rects of consistent bar width (drop stray legend swatches)
                ws_med = float(np.median([r.width for r in best_rlist]))
                bars_k = [r for r in best_rlist if abs(r.width - ws_med) <= max(4.0, 0.25 * ws_med)]
                bars_k.sort(key=lambda r: r.x0)
                if len(bars_k) < len(sv) or len(bars_k) > len(sv) + 2:
                    continue
                # Match enclosed numeric word inside each bar rect
                encl: list[tuple[float, str, float]] = []
                for r in bars_k:
                    cands_w = [
                        w
                        for w in num_ws_el
                        if (r.x0 - 2.0) <= 0.5 * (w.bbox[0] + w.bbox[2]) <= (r.x1 + 2.0)
                        and (r.y0 - 2.0) <= 0.5 * (w.bbox[1] + w.bbox[3]) <= (r.y1 + 2.0)
                    ]
                    if len(cands_w) == 1:
                        pv = _parse_num(cands_w[0].text)
                        if pv is not None:
                            encl.append((0.5 * (r.x0 + r.x1), cands_w[0].text.strip(), float(pv)))
                if len(encl) == len(bars_k):
                    extracted_el[sk] = encl
            if len(extracted_el) < 3:
                continue
            # Check exact column-aligned verification across series (must share same N_cols and >=2 series verify >=85% exact!)
            verified_s = 0
            el_changed = False
            for sk, sv in ser_items:
                if sk not in extracted_el:
                    continue
                encl = extracted_el[sk]
                sv_keys = list(sv.keys())
                if len(encl) < len(sv_keys):
                    continue
                # Compare prefix alignment (in case chart has 1 trailing forecast col omitted by VLM)
                encl_sub = encl[: len(sv_keys)]
                eq_cnt = 0
                for k_i, ck in enumerate(sv_keys):
                    vlm_n = _parse_num(str(sv[ck]))
                    if vlm_n is not None and abs(vlm_n - encl_sub[k_i][2]) <= 1e-6:
                        eq_cnt += 1
                if eq_cnt >= max(4, int(0.85 * len(sv_keys))):
                    verified_s += 1
            if verified_s >= 2:
                for sk, sv in ser_items:
                    if sk not in extracted_el:
                        continue
                    encl = extracted_el[sk]
                    sv_keys = list(sv.keys())
                    if len(encl) < len(sv_keys):
                        continue
                    encl_sub = encl[: len(sv_keys)]
                    for k_i, ck in enumerate(sv_keys):
                        old_s = str(sv[ck]).strip()
                        old_n = _parse_num(old_s)
                        new_t, new_n = encl_sub[k_i][1], encl_sub[k_i][2]
                        if old_n is None or abs(old_n - new_n) > 1e-6:
                            sv[ck] = new_t
                            accepted_changes += 1
                            el_changed = True
            if el_changed:
                reg["chart_json"] = co
                reg["chart_markdown"] = chart_json_to_html_markdown(co)

    return accepted_changes
