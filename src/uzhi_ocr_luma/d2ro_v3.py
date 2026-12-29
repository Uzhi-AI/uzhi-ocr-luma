#!/usr/bin/env python3
"""Uzhi-Layout D2RO-v3 Universal Graph-Theoretic + Geometric + Neural Reading-Order Decoder.

Pure Python + NumPy (zero external dependencies), ~0.8-1.5 ms/page median latency on CPU.
Drop-in compatible with both:
  - ``uzhi_layout.detector.decode_d2ro_order(g_mat, s_mat, tie_keys, ...)``
  - ``uzhi_ocr_luma.uzhi_layout_v1.decode_uzhi_d2ro_order(g_mat, s_mat, tie_keys, ...)``

Algorithm overview (100% general geometric / graph-theoretic / probabilistic principles):
  1. Automatic Vertical-CJK Right-to-Left (RTL) detection (`median(h/w) >= 1.6` and `g_prob` R->L > 0.65).
  2. Certified Upright / Rotated Guard: uses optional `roll_deg` (or `deform_norm[0] * 35.0`) to certify
     upright pages (`|roll_deg| < 25 deg`) against false upright-agreement triggers while preserving
     genuine 180-deg inverted pages and never overriding vertical-CJK RTL layouts.
  3. Robustified Corroborated Global Priors `(Gy, Gx)`: extracts high-precision full-height vertical
     column gutters (`Gx`) and cross-gutter macro horizontal band barriers (`Gy`) corroborated by neural
     `d2ro_global` probabilities (with 90%-quantile outlier tolerance on dense pages).
  4. Multi-Hypothesis Structural Candidate Pool:
     - Raw D2RO 1-hop chain order (`o_d2`) with fastpath zero-penalty local inversion fix
     - Condensed 1-hop chain super-node tournament solved via Or-opt-1 + 2D-prefix block-swap (`o_chain05`)
     - Margin-Calibrated & Geometry/Gutter-Legalized Clean Chains (`o_chain_clean`, triggered whenever raw
       chains exhibit geometric penalty on `n >= 24` layouts), ordered via bounded-span Joint `(W_comp + S_comp)`
       Or-opt-1 + 2D-prefix block-swap with `sigmoid(s) + row-softmax(s)` bridge affinities
     - O(M^2) Cut-Flux D2RO-Consensus Recursive XY-Cut with spanning-edge peel (`o_xy_cons`)
     - Column-Aware Recursive XY-Cut (`o_xy_col`)
     - O(M^2) Corroborated Horizontal-Band-First -> Column-Inner XY-Cut (`o_xy_band`)
     - Container-Border-Isolated XY-Cut with Kemeny container insertion (`o_container`, when applicable)
     - Dense Aligned Row-Grid XY-Cut (`o_xy_row`, when >=12 horizontal cuts and `median_h <= 0.032`)
  5. Scale-Aware Joint MAP Variational Selection:
     Smoothly balances O(N^2) pairwise precedence (`sigmoid(g_anti / 3.0) - pen + Gy + Gx`) against O(N)
     1-hop successor continuity (`beta_s(n)` from 0.20 on small pages to 0.40 on dense pages; `lam_gy(n)`
     from 0.75 to 1.20), avoiding Goodhart selection bias from hill-climbed trees.
  6. Post-MAP Winner-Only Strict Local Polish: on dense aligned row-grids and vertical-CJK RTL layouts,
     runs an O(N) zero-penalty, zero-`Gx`/`Gy`-violation bounded Or-opt-1 + short-block swap pass.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

UZHI_DEFORM_ROLL_SCALE: float = 35.0
CHROME_TOP_LABELS: frozenset[str] = frozenset({"header", "page_header"})
CHROME_BOTTOM_LABELS: frozenset[str] = frozenset({"footer", "page_footer", "page_number", "page_footnote", "footnote"})

__all__ = [
    "UZHI_DEFORM_ROLL_SCALE",
    "CHROME_TOP_LABELS",
    "CHROME_BOTTOM_LABELS",
    "detect_rtl_vertical_page",
    "decode_d2ro_v3",
    "decode_d2ro_order",
    "decode_uzhi_d2ro_order",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _row_softmax_offdiag(s: np.ndarray) -> np.ndarray:
    n = int(s.shape[0])
    if n <= 1:
        return np.zeros((n, n), dtype=np.float64)
    m = s.astype(np.float64, copy=True)
    np.fill_diagonal(m, -1e9)
    mx = m.max(axis=1, keepdims=True)
    ex = np.exp(np.clip(m - mx, -40.0, 0.0))
    np.fill_diagonal(ex, 0.0)
    return ex / np.maximum(1e-12, ex.sum(axis=1, keepdims=True))


def _resolve_roll_deg(
    roll_deg: float | None,
    deform_norm: np.ndarray | Sequence[float] | None,
) -> float | None:
    if roll_deg is not None:
        val = float(roll_deg)
        return val if np.isfinite(val) else None
    if deform_norm is None:
        return None
    dv = np.asarray(deform_norm, dtype=np.float64).reshape(-1)
    if dv.size == 0 or not np.isfinite(dv[0]):
        return None
    return float(dv[0] * UZHI_DEFORM_ROLL_SCALE)


def _vlev_fast(idxs: list[int], by0: list[float], by1: list[float]) -> int:
    if len(idxs) <= 1:
        return len(idxs)
    ys = sorted((by0[i], by1[i]) for i in idxs)
    lv = 1
    ce = ys[0][1]
    for y0, y1 in ys[1:]:
        if y0 >= ce - 0.004:
            lv += 1
            ce = y1
        elif y1 > ce:
            ce = y1
    return lv


def _is_cross_gutter(ya: list[int], yb: list[int], xa: list[int], xb: list[int]) -> bool:
    xa_s = set(xa)
    xb_s = set(xb)
    return (
        any(i in xa_s for i in ya)
        and any(i in xb_s for i in ya)
        and any(i in xa_s for i in yb)
        and any(i in xb_s for i in yb)
    )


def _find_all_cuts(
    idxs: list[int],
    boxes: Sequence[tuple[float, float, float, float]],
    axis: int,
    min_gap: float = 0.0,
    allow_overlap_tol: float = 0.0,
) -> list[tuple[float, list[int], list[int]]]:
    if len(idxs) < 2:
        return []
    intervals = []
    for i in idxs:
        lo, hi = float(boxes[i][axis]), float(boxes[i][axis + 2])
        shrink = min(allow_overlap_tol, 0.18 * max(0.0, hi - lo))
        intervals.append((lo + shrink, hi - shrink, i))
    intervals.sort(key=lambda t: (t[0], t[1]))
    cuts: list[tuple[float, list[int], list[int]]] = []
    max_hi = intervals[0][1]
    for k in range(len(intervals) - 1):
        if intervals[k][1] > max_hi:
            max_hi = intervals[k][1]
        gap = intervals[k + 1][0] - max_hi
        if gap >= min_gap:
            cuts.append((gap, [t[2] for t in intervals[: k + 1]], [t[2] for t in intervals[k + 1 :]]))
    return cuts


def _find_best_cut(
    idxs: list[int],
    boxes: Sequence[tuple[float, float, float, float]],
    axis: int,
    min_gap: float = 0.0,
    allow_overlap_tol: float = 0.0,
) -> tuple[float, list[int], list[int]] | None:
    cuts = _find_all_cuts(idxs, boxes, axis=axis, min_gap=min_gap, allow_overlap_tol=allow_overlap_tol)
    return max(cuts, key=lambda c: c[0]) if cuts else None


def detect_rtl_vertical_page(
    boxes: Sequence[tuple[float, float, float, float]],
    g_prob: np.ndarray,
) -> bool:
    """Return True if page is vertical CJK / RTL column layout (median h/w >= 1.6 and D2RO votes R->L)."""
    n = len(boxes)
    if n < 3:
        return False
    arr = np.asarray(boxes, dtype=np.float64)
    ars = (arr[:, 3] - arr[:, 1]) / np.maximum(1e-5, arr[:, 2] - arr[:, 0])
    if float(np.median(ars)) < 1.6:
        return False
    right_mask = arr[:, 0:1] > (arr[None, :, 2] - 0.005)
    np.fill_diagonal(right_mask, False)
    if not bool(right_mask.any()):
        return False
    return float(g_prob[right_mask].mean()) > 0.65


def _geom_relations(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute vectorized same-column strict vertical dominance `vert_dom` and containment `ioa_j_in_i`."""
    x0, y0, x1, y1 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    w = np.maximum(1e-6, x1 - x0)
    h = np.maximum(1e-6, y1 - y0)
    area = w * h

    x_ov = np.minimum(x1[:, None], x1[None, :]) - np.maximum(x0[:, None], x0[None, :])
    y_ov = np.minimum(y1[:, None], y1[None, :]) - np.maximum(y0[:, None], y0[None, :])
    x_ov_ratio = x_ov / np.minimum(w[:, None], w[None, :])

    inter = np.maximum(0.0, x_ov) * np.maximum(0.0, y_ov)
    ioa_j_in_i = inter / np.maximum(1e-9, area[None, :])
    np.fill_diagonal(ioa_j_in_i, 0.0)

    same_col = x_ov_ratio >= 0.40
    np.fill_diagonal(same_col, False)
    vert_dom = same_col & (y1[:, None] <= (y0[None, :] + 0.006)) & (y0[:, None] < y0[None, :])
    vert_dom = vert_dom & (~vert_dom.T)
    return vert_dom, ioa_j_in_i


def _build_pair_penalty_matrix(
    boxes: Sequence[tuple[float, float, float, float]],
    *,
    rtl: bool = False,
    lam_vert_inv: float = 2.0,
    lam_same_row_rtl: float = 0.8,
    lam_col_backjump: float = 0.60,
) -> np.ndarray:
    """Precompute `[N, N]` geometric legality penalty for placing block `i` before block `j`."""
    arr = np.asarray(boxes, dtype=np.float64)
    x0, y0, x1, y1 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    w = np.maximum(1e-6, x1 - x0)
    h = np.maximum(1e-6, y1 - y0)

    x_ov = np.minimum(x1[:, None], x1[None, :]) - np.maximum(x0[:, None], x0[None, :])
    y_ov = np.minimum(y1[:, None], y1[None, :]) - np.maximum(y0[:, None], y0[None, :])
    same_col = (x_ov / np.minimum(w[:, None], w[None, :])) >= 0.45
    vert_inv = same_col & (y0[:, None] > (y1[None, :] - 0.004))

    back_x = (x0[None, :] > (x1[:, None] + 0.005)) if rtl else (x0[:, None] > (x1[None, :] + 0.005))
    not_same_col = ~same_col
    same_row = (y_ov / np.minimum(h[:, None], h[None, :])) >= 0.35
    same_row_rtl = not_same_col & back_x & same_row
    col_back = not_same_col & back_x & (~same_row) & (y1[:, None] > (y0[None, :] + 0.005))

    pen = (
        lam_vert_inv * vert_inv.astype(np.float64)
        + lam_same_row_rtl * same_row_rtl.astype(np.float64)
        + lam_col_backjump * col_back.astype(np.float64)
    )
    np.fill_diagonal(pen, 0.0)
    return pen


def _extract_corroborated_prior(
    boxes: Sequence[tuple[float, float, float, float]],
    g_prob_raw: np.ndarray,
    ioa_j_in_i: np.ndarray,
    *,
    rtl: bool = False,
    min_lr_agree: float = 0.85,
    min_lr_minrow: float = 0.65,
    robust_quantile: bool = True,
    macro_y_min: float = 0.10,
    macro_y_ratio: float = 3.0,
    min_xgap: float = 0.006,
) -> tuple[np.ndarray, np.ndarray]:
    """Robustified neural-corroborated column gutter (`Gx`) and cross-gutter macro band (`Gy`) prior."""
    n = len(boxes)
    Gy = np.zeros((n, n), dtype=np.float64)
    Gx = np.zeros((n, n), dtype=np.float64)
    if n < 4 or rtl:
        return Gy, Gx
    bx0 = [float(b[0]) for b in boxes]
    by0 = [float(b[1]) for b in boxes]
    bx1 = [float(b[2]) for b in boxes]
    by1 = [float(b[3]) for b in boxes]

    def _cuts(idxs: list[int], axis: int, min_gap: float):
        m = len(idxs)
        if m < 2:
            return []
        lo_a, hi_a = (bx0, bx1) if axis == 0 else (by0, by1)
        ivs = sorted((lo_a[i], hi_a[i], i) for i in idxs)
        out = []
        mh = ivs[0][1]
        for k in range(m - 1):
            if ivs[k][1] > mh:
                mh = ivs[k][1]
            gap = ivs[k + 1][0] - mh
            if gap >= min_gap:
                out.append((gap, [t[2] for t in ivs[: k + 1]], [t[2] for t in ivs[k + 1 :]]))
        return out

    def _rec(idxs: list[int], depth: int = 0) -> None:
        if len(idxs) < 4 or depth > 14:
            return
        yc = _cuts(idxs, 1, -0.001)
        xc = _cuts(idxs, 0, min_xgap)
        if not xc and not yc:
            rx0, ry0 = min(bx0[i] for i in idxs), min(by0[i] for i in idxs)
            rx1, ry1 = max(bx1[i] for i in idxs), max(by1[i] for i in idxs)
            ra = max(1e-6, (rx1 - rx0) * (ry1 - ry0))
            sub_a = np.asarray(idxs, dtype=np.int64)
            nch = (ioa_j_in_i[sub_a][:, sub_a] >= 0.85).sum(axis=1)
            conts = [
                i
                for k, i in enumerate(idxs)
                if int(nch[k]) >= 4 and (bx1[i] - bx0[i]) * (by1[i] - by0[i]) >= 0.50 * ra
            ]
            if conts and len(conts) < len(idxs) - 2:
                cset = set(conts)
                _rec([i for i in idxs if i not in cset], depth + 1)
            return
        if yc and not xc:
            _, ya, yb = max(yc, key=lambda c: c[0])
            _rec(ya, depth + 1)
            _rec(yb, depth + 1)
            return
        if xc and yc:
            gx, xa, xb = max(xc, key=lambda c: c[0])
            gy, ya, yb = max(yc, key=lambda c: c[0])
            if gy >= max(macro_y_min, macro_y_ratio * gx) and _is_cross_gutter(ya, yb, xa, xb):
                ia_y, ib_y = np.asarray(ya, dtype=np.int64), np.asarray(yb, dtype=np.int64)
                Gy[np.ix_(ia_y, ib_y)] = 1.0
                Gy[np.ix_(ib_y, ia_y)] = -1.0
                _rec(ya, depth + 1)
                _rec(yb, depth + 1)
                return
            hs = sorted(by1[i] - by0[i] for i in idxs)
            ld, rd = _vlev_fast(xa, by0, by1), _vlev_fast(xb, by0, by1)
            if len(yc) >= 10 and len(yc) >= 0.65 * max(ld, rd) and hs[len(hs) // 2] <= 0.028:
                return
        if xc:
            best_x = None
            for _gx, xa, xb in sorted(xc, key=lambda c: -c[0]):
                ld, rd = _vlev_fast(xa, by0, by1), _vlev_fast(xb, by0, by1)
                if ld >= 2 and rd >= 2:
                    ia, ib = np.asarray(xa, dtype=np.int64), np.asarray(xb, dtype=np.int64)
                    sub_p = g_prob_raw[ia][:, ib]
                    if float(sub_p.mean()) >= min_lr_agree:
                        r_means = sub_p.mean(axis=1)
                        c_means = sub_p.mean(axis=0)
                        if robust_quantile and (len(xa) >= 8 or len(xb) >= 8):
                            ok_rc = (
                                float(np.mean(r_means >= min_lr_minrow)) >= 0.90
                                and float(np.mean(c_means >= min_lr_minrow)) >= 0.90
                            )
                        else:
                            ok_rc = (
                                float(r_means.min()) >= min_lr_minrow
                                and float(c_means.min()) >= min_lr_minrow
                            )
                        if ok_rc:
                            best_x = (ia, ib, xa, xb)
                            break
            if best_x is not None:
                ia, ib, xa, xb = best_x
                Gx[np.ix_(ia, ib)] = 1.0
                Gx[np.ix_(ib, ia)] = -1.0
                _rec(xa, depth + 1)
                _rec(xb, depth + 1)
            elif yc:
                _, ya, yb = max(yc, key=lambda c: c[0])
                _rec(ya, depth + 1)
                _rec(yb, depth + 1)

    _rec(list(range(n)), 0)
    return Gy, Gx


def _break_cycles_and_extract_chains(n: int, out_edge: dict[int, tuple[int, float]]) -> list[list[int]]:
    """Break any directed cycles on their weakest edge and extract disjoint directed paths."""
    while True:
        state = [0] * n
        weakest: tuple[float, int] | None = None
        for start in range(n):
            if state[start] != 0:
                continue
            path: list[int] = []
            cur: int | None = start
            while cur is not None and state[cur] == 0:
                state[cur] = 1
                path.append(cur)
                nxt = out_edge.get(cur)
                if nxt is None:
                    cur = None
                    break
                if state[nxt[0]] == 1:
                    cyc = path[path.index(nxt[0]) :]
                    weakest = min((out_edge[x][1], x) for x in cyc)
                    break
                cur = nxt[0]
            for x in path:
                state[x] = 2
            if weakest is not None:
                break
        if weakest is None:
            break
        del out_edge[weakest[1]]

    has_in = {v for v, _ in out_edge.values()}
    comps: list[list[int]] = []
    visited = [False] * n
    for i in range(n):
        if not visited[i] and i not in has_in:
            chain: list[int] = []
            cur_i: int | None = i
            while cur_i is not None and not visited[cur_i]:
                visited[cur_i] = True
                chain.append(cur_i)
                cur_i = out_edge[cur_i][0] if cur_i in out_edge else None
            comps.append(chain)
    for i in range(n):
        if not visited[i]:
            comps.append([i])
            visited[i] = True
    return comps


def _extract_raw_chains(
    global_prec: np.ndarray,
    direct_succ: np.ndarray,
    succ_logit_thresh: float = 0.5,
) -> list[list[int]]:
    """Extract cycle-free directed 1-hop successor chains (`s_val > succ_logit_thresh` and `g[i,j] > 0`)."""
    n = int(global_prec.shape[0])
    if n <= 1:
        return [list(range(n))] if n == 1 else []
    cand_edges: list[tuple[float, int, int]] = []
    for i in range(n):
        row_s = direct_succ[i].astype(np.float64, copy=True)
        row_s[i] = -1e9
        j_best = int(np.argmax(row_s))
        s_val = float(row_s[j_best])
        if s_val > succ_logit_thresh and float(global_prec[i, j_best]) > 0.0:
            cand_edges.append((s_val, i, j_best))
    cand_edges.sort(reverse=True)
    out_edge: dict[int, tuple[int, float]] = {}
    in_used: set[int] = set()
    for s_val, u, v in cand_edges:
        if u not in out_edge and v not in in_used:
            out_edge[u] = (v, s_val)
            in_used.add(v)
    return _break_cycles_and_extract_chains(n, out_edge)


def _decode_d2ro_chains(
    global_prec: np.ndarray,
    direct_succ: np.ndarray,
    tie_keys: Sequence[tuple[float, float, int]],
    succ_logit_thresh: float = 3.0,
) -> list[int]:
    """Neural D2RO dual-relation chain + Copeland decoder (legacy / fallback contract)."""
    n = int(global_prec.shape[0])
    if n <= 1:
        return list(range(n))
    g_prob = _sigmoid(global_prec.astype(np.float64))
    components = _extract_raw_chains(global_prec, direct_succ, succ_logit_thresh=succ_logit_thresh)
    m = len(components)
    if m == 1:
        return components[0]
    comp_ind = np.zeros((m, n), dtype=np.float64)
    sizes = np.empty(m, dtype=np.float64)
    for a, ca in enumerate(components):
        comp_ind[a, ca] = 1.0
        sizes[a] = float(len(ca))
    comp_votes = ((comp_ind @ g_prob) @ comp_ind.T) / np.maximum(1.0, sizes[:, None] * sizes[None, :])
    np.fill_diagonal(comp_votes, 0.0)
    comp_score = np.sum(comp_votes, axis=1)
    comp_order = sorted(range(m), key=lambda c: (-float(comp_score[c]), tie_keys[components[c][0]]))
    return [x for c in comp_order for x in components[c]]


def _extract_legalized_clean_chains(
    g_anti: np.ndarray,
    s_mat: np.ndarray,
    arr: np.ndarray,
    vert_dom: np.ndarray,
    Gx: np.ndarray,
    Gy: np.ndarray,
    *,
    s_thresh: float = 0.5,
    same_col_margin: float = 0.50,
    cross_s_thresh: float = 0.8,
    cross_margin: float = 1.2,
    same_col_skip_margin: float = 1.2,
    rtl: bool = False,
) -> list[list[int]]:
    """Margin-calibrated & geometry/gutter-legalized 1-hop successor chain extraction."""
    n = int(arr.shape[0])
    if n <= 1:
        return [list(range(n))] if n == 1 else []
    vert_inv = vert_dom.T
    x0, y0, x1, y1 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    w = np.maximum(1e-6, x1 - x0)
    h = np.maximum(1e-6, y1 - y0)
    x_ov = np.minimum(x1[:, None], x1[None, :]) - np.maximum(x0[:, None], x0[None, :])
    y_ov = np.minimum(y1[:, None], y1[None, :]) - np.maximum(y0[:, None], y0[None, :])
    same_col = (x_ov / np.minimum(w[:, None], w[None, :])) >= 0.40
    np.fill_diagonal(same_col, False)
    same_row = (~same_col) & ((y_ov / np.minimum(h[:, None], h[None, :])) >= 0.35)
    back_x = (x1[:, None] < x0[None, :] - 0.005) if rtl else (x0[:, None] > x1[None, :] + 0.005)
    row_inv = same_row & back_x

    dy = y0[None, :] - y1[:, None]
    has_close_below = (same_col & (dy >= -0.008) & (dy <= 0.08) & (g_anti > -1.0)).any(axis=1)

    s_work = s_mat.astype(np.float64, copy=True)
    np.fill_diagonal(s_work, -1e9)
    top2 = np.argpartition(s_work, -2, axis=1)[:, -2:]
    r_idx = np.arange(n)
    a_idx, b_idx = top2[:, 0], top2[:, 1]
    a_val, b_val = s_work[r_idx, a_idx], s_work[r_idx, b_idx]
    swap = a_val > b_val
    j1_arr = np.where(swap, a_idx, b_idx)
    s1_arr = np.where(swap, a_val, b_val)
    s2_arr = np.where(swap, b_val, a_val)

    cand_edges: list[tuple[float, int, int]] = []
    for i in range(n):
        j1 = int(j1_arr[i])
        s1 = float(s1_arr[i])
        marg = s1 - float(s2_arr[i])
        if s1 <= s_thresh or float(g_anti[i, j1]) <= 0.0:
            continue
        if bool(vert_inv[i, j1]) or bool(row_inv[i, j1]):
            continue
        if float(Gx[i, j1]) < -0.5 or float(Gy[i, j1]) < -0.5:
            continue
        if bool(same_col[i, j1]):
            if marg < same_col_margin:
                continue
            if marg < same_col_skip_margin and y0[j1] > y1[i] + 0.005:
                inter = same_col[i] & same_col[:, j1] & (y0 >= y1[i] - 0.004) & (y1 <= y0[j1] + 0.004)
                inter[i] = False
                inter[j1] = False
                if bool(inter.any()):
                    continue
        else:
            if s1 < cross_s_thresh or marg < cross_margin:
                continue
            if bool(has_close_below[i]):
                jumping_left = (x1[j1] < x0[i] - 0.02) if not rtl else (x0[j1] > x1[i] + 0.02)
                if jumping_left or s1 < 4.5 or marg < 2.5:
                    continue
        cand_edges.append((s1 + 0.35 * marg, i, j1))

    cand_edges.sort(reverse=True)
    out_edge: dict[int, tuple[int, float]] = {}
    in_used: set[int] = set()
    for sc, u, v in cand_edges:
        if u not in out_edge and v not in in_used:
            out_edge[u] = (v, sc)
            in_used.add(v)
    return _break_cycles_and_extract_chains(n, out_edge)


def _order_comps_kemeny_bswap(
    g_anti: np.ndarray,
    s_mat: np.ndarray,
    boxes: Sequence[tuple[float, float, float, float]],
    net_node: np.ndarray,
    *,
    rtl: bool = False,
    succ_logit_thresh: float = 0.5,
) -> list[int]:
    """Condensed 1-hop chain super-node tournament solved via Or-opt-1 + O(M^2) 2D-prefix block-swap."""
    n = len(boxes)
    if n <= 1:
        return list(range(n))
    comps = _extract_raw_chains(g_anti, s_mat, succ_logit_thresh=succ_logit_thresh)
    m = len(comps)
    if m == 1:
        return comps[0]
    ind = np.zeros((m, n), dtype=np.float64)
    sizes = np.empty(m, dtype=np.float64)
    for a, ca in enumerate(comps):
        ind[a, ca] = 1.0
        sizes[a] = float(len(ca))
    w_pair = (ind @ net_node) @ ind.T
    np.fill_diagonal(w_pair, 0.0)
    c_sc = w_pair.sum(axis=1) / np.maximum(1.0, sizes * (float(n) - sizes))
    c_ord = np.array(
        sorted(
            range(m),
            key=lambda c: (
                -float(c_sc[c]),
                boxes[comps[c][0]][1],
                -boxes[comps[c][0]][0] if rtl else boxes[comps[c][0]][0],
            ),
        ),
        dtype=np.int64,
    )
    if m >= 3:
        adv = w_pair - w_pair.T
        pref = np.empty(m, dtype=np.float64)
        for _ in range(8):
            chg = False
            for k in range(m):
                elem = int(c_ord[k])
                rem = np.delete(c_ord, k)
                pref[0] = 0.0
                np.cumsum(adv[elem, rem], out=pref[1:])
                scores_p = float(pref[-1]) - 2.0 * pref
                bp = int(np.argmax(scores_p))
                if float(scores_p[bp]) > float(scores_p[k]) + 1e-6:
                    c_ord = np.insert(rem, bp, elem)
                    chg = True
            if m >= 4:
                for _sw in range(6):
                    M = adv[c_ord][:, c_ord]
                    P = np.zeros((m + 1, m + 1), dtype=np.float64)
                    P[1:, 1:] = np.cumsum(np.cumsum(M, axis=0), axis=1)
                    best_g = 1e-6
                    best_tr = None
                    for mid in range(1, m):
                        top = P[mid, mid + 1 : m + 1] - P[mid, mid]
                        sub = top[None, :] - (P[:mid, mid + 1 : m + 1] - P[:mid, mid : mid + 1])
                        mi = int(np.argmin(sub))
                        ws = m - mid
                        a = mi // ws
                        b = mid + 1 + (mi % ws)
                        gain = -2.0 * float(sub[a, b - (mid + 1)])
                        if gain > best_g:
                            best_g = gain
                            best_tr = (a, mid, b)
                    if best_tr is None:
                        break
                    a, mid, b = best_tr
                    c_ord = np.concatenate([c_ord[:a], c_ord[mid:b], c_ord[a:mid], c_ord[b:]])
                    chg = True
            if not chg:
                break
    return [x for c in c_ord for x in comps[int(c)]]


def _order_comps_joint_bswap(
    comps: list[list[int]],
    net_node: np.ndarray,
    s_comb: np.ndarray,
    boxes: Sequence[tuple[float, float, float, float]],
    *,
    rtl: bool = False,
    s_bridge_weight: float = 0.90,
    max_half_span: int = 24,
) -> list[int]:
    """Joint `(W_comp + S_comp)` Or-opt-1 + Bounded-Span 2D-Prefix Block-Swap super-node solver."""
    n = len(boxes)
    m = len(comps)
    if m == 1:
        return comps[0]
    ind = np.zeros((m, n), dtype=np.float64)
    sizes = np.empty(m, dtype=np.float64)
    for a, ca in enumerate(comps):
        ind[a, ca] = 1.0
        sizes[a] = float(len(ca))
    w_pair = (ind @ net_node) @ ind.T
    np.fill_diagonal(w_pair, 0.0)
    c_sc = w_pair.sum(axis=1) / np.maximum(1.0, sizes * (float(n) - sizes))
    c_ord = np.array(
        sorted(
            range(m),
            key=lambda c: (
                -float(c_sc[c]),
                boxes[comps[c][0]][1],
                -boxes[comps[c][0]][0] if rtl else boxes[comps[c][0]][0],
            ),
        ),
        dtype=np.int64,
    )
    if m >= 3:
        adv = w_pair - w_pair.T
        use_sb = s_bridge_weight > 0.0
        if use_sb:
            tails = np.array([ca[-1] for ca in comps], dtype=np.int64)
            heads = np.array([ca[0] for ca in comps], dtype=np.int64)
            S_comp = s_comb[tails][:, heads]
            np.fill_diagonal(S_comp, 0.0)
            avg_sz_sq = float(n * n) / max(1.0, float(m))
            s_scale = float(s_bridge_weight) * avg_sz_sq * 0.5
        else:
            S_comp = None
            s_scale = 0.0

        pref = np.empty(m, dtype=np.float64)
        for _ in range(5):
            chg = False
            for k in range(m):
                elem = int(c_ord[k])
                rem = np.delete(c_ord, k)
                pref[0] = 0.0
                np.cumsum(adv[elem, rem], out=pref[1:])
                scores_p = float(pref[-1]) - 2.0 * pref
                if use_sb and S_comp is not None:
                    s_ins = np.empty(m, dtype=np.float64)
                    s_ins[0] = S_comp[elem, rem[0]]
                    if m > 2:
                        s_ins[1 : m - 1] = (
                            S_comp[rem[:-1], elem] + S_comp[elem, rem[1:]] - S_comp[rem[:-1], rem[1:]]
                        )
                    s_ins[m - 1] = S_comp[rem[-1], elem]
                    scores_p = scores_p + s_scale * s_ins
                bp = int(np.argmax(scores_p))
                if float(scores_p[bp]) > float(scores_p[k]) + 1e-6:
                    c_ord = np.insert(rem, bp, elem)
                    chg = True
            if m >= 4:
                for _sw in range(4):
                    M = adv[c_ord][:, c_ord]
                    P = np.zeros((m + 1, m + 1), dtype=np.float64)
                    P[1:, 1:] = np.cumsum(np.cumsum(M, axis=0), axis=1)
                    if use_sb and S_comp is not None:
                        So = S_comp[c_ord][:, c_ord]
                        adj_s = So[np.arange(m - 1), np.arange(1, m)]
                    best_g = 1e-6
                    best_tr = None
                    for mid in range(1, m):
                        a0 = 0 if mid <= max_half_span else mid - max_half_span
                        b1 = m if (m - mid) <= max_half_span else mid + max_half_span
                        top = P[mid, mid + 1 : b1 + 1] - P[mid, mid]
                        sub = top[None, :] - (P[a0:mid, mid + 1 : b1 + 1] - P[a0:mid, mid : mid + 1])
                        gm = -2.0 * sub
                        if use_sb and S_comp is not None:
                            n_a = mid - a0
                            n_b = b1 - mid
                            ds_a = np.zeros(n_a, dtype=np.float64)
                            if a0 == 0:
                                if n_a > 1:
                                    ap = np.arange(1, mid)
                                    ds_a[1:] = So[ap - 1, mid] - adj_s[ap - 1]
                            else:
                                ap = np.arange(a0, mid)
                                ds_a[:] = So[ap - 1, mid] - adj_s[ap - 1]
                            ds_b = np.zeros(n_b, dtype=np.float64)
                            if b1 == m:
                                if n_b > 1:
                                    bv = np.arange(mid + 1, m)
                                    ds_b[:-1] = So[mid - 1, bv] - adj_s[bv - 1]
                            else:
                                bv = np.arange(mid + 1, b1 + 1)
                                ds_b[:] = So[mid - 1, bv] - adj_s[bv - 1]
                            bm1 = np.arange(mid, b1)
                            aa = np.arange(a0, mid)
                            ds_mid = So[bm1[None, :], aa[:, None]] - adj_s[mid - 1]
                            gm = gm + s_scale * (ds_a[:, None] + ds_b[None, :] + ds_mid)
                        mi = int(np.argmax(gm))
                        ws = b1 - mid
                        a_loc = mi // ws
                        b_loc = mi % ws
                        gain = float(gm[a_loc, b_loc])
                        if gain > best_g:
                            best_g = gain
                            best_tr = (a0 + a_loc, mid, mid + 1 + b_loc)
                    if best_tr is None:
                        break
                    a, mid, b = best_tr
                    c_ord = np.concatenate([c_ord[:a], c_ord[mid:b], c_ord[a:mid], c_ord[b:]])
                    chg = True
            if not chg:
                break
    return [x for c in c_ord for x in comps[int(c)]]


def _decode_xycut_col_aware(
    boxes: Sequence[tuple[float, float, float, float]],
    *,
    rtl: bool = False,
) -> list[int]:
    n = len(boxes)
    if n <= 1:
        return list(range(n))
    work = [(1.0 - float(b[2]), float(b[1]), 1.0 - float(b[0]), float(b[3])) for b in boxes] if rtl else boxes
    by0 = [float(b[1]) for b in work]
    by1 = [float(b[3]) for b in work]

    def _rec(idxs: list[int], depth: int = 0) -> list[int]:
        if len(idxs) <= 1 or depth > 45:
            return idxs
        y_cuts = _find_all_cuts(idxs, work, axis=1, min_gap=-0.001, allow_overlap_tol=0.0)
        x_cuts = _find_all_cuts(idxs, work, axis=0, min_gap=0.004, allow_overlap_tol=0.0)
        if not x_cuts:
            x_cuts = _find_all_cuts(idxs, work, axis=0, min_gap=0.0, allow_overlap_tol=0.004)
        if y_cuts and not x_cuts:
            by = max(y_cuts, key=lambda c: c[0])
            return _rec(by[1], depth + 1) + _rec(by[2], depth + 1)
        if x_cuts and not y_cuts:
            bx = max(x_cuts, key=lambda c: c[0])
            return _rec(bx[1], depth + 1) + _rec(bx[2], depth + 1)
        if x_cuts and y_cuts:
            bx = max(x_cuts, key=lambda c: c[0])
            by = max(y_cuts, key=lambda c: c[0])
            ld = _vlev_fast(bx[1], by0, by1)
            rd = _vlev_fast(bx[2], by0, by1)
            if (ld >= 2 and rd >= 2) or (max(ld, rd) >= 3 and min(ld, rd) >= 1):
                if by[0] > max(0.055, 3.0 * bx[0]):
                    return _rec(by[1], depth + 1) + _rec(by[2], depth + 1)
                return _rec(bx[1], depth + 1) + _rec(bx[2], depth + 1)
            return _rec(by[1], depth + 1) + _rec(by[2], depth + 1)
        y_soft = _find_best_cut(idxs, work, axis=1, min_gap=-0.005, allow_overlap_tol=0.005)
        if y_soft is not None:
            return _rec(y_soft[1], depth + 1) + _rec(y_soft[2], depth + 1)
        x_soft = _find_best_cut(idxs, work, axis=0, min_gap=-0.005, allow_overlap_tol=0.008)
        if x_soft is not None:
            return _rec(x_soft[1], depth + 1) + _rec(x_soft[2], depth + 1)
        return sorted(idxs, key=lambda i: (work[i][1], work[i][0]))

    return _rec(list(range(n)), 0)


def _decode_xycut_row_first(
    boxes: Sequence[tuple[float, float, float, float]],
    *,
    rtl: bool = False,
) -> list[int]:
    n = len(boxes)
    if n <= 1:
        return list(range(n))
    work = [(1.0 - float(b[2]), float(b[1]), 1.0 - float(b[0]), float(b[3])) for b in boxes] if rtl else boxes

    def _rec(idxs: list[int], depth: int = 0) -> list[int]:
        if len(idxs) <= 1 or depth > 45:
            return idxs
        cy = _find_best_cut(idxs, work, axis=1, min_gap=-0.002, allow_overlap_tol=0.0)
        if cy is not None:
            return _rec(cy[1], depth + 1) + _rec(cy[2], depth + 1)
        cx = _find_best_cut(idxs, work, axis=0, min_gap=-0.004, allow_overlap_tol=0.0)
        if cx is not None:
            return _rec(cx[1], depth + 1) + _rec(cx[2], depth + 1)
        return sorted(idxs, key=lambda i: (work[i][1], work[i][0]))

    return _rec(list(range(n)), 0)


def _decode_xycut_d2ro_consensus(
    g_mat: np.ndarray,
    s_mat: np.ndarray,
    boxes: Sequence[tuple[float, float, float, float]],
    *,
    g_prob: np.ndarray,
    rtl: bool = False,
) -> list[int]:
    """O(M^2) incremental cut-flux D2RO-consensus recursive XY-Cut with spanning-edge peel."""
    n = len(boxes)
    if n <= 1:
        return list(range(n))
    gp = g_prob
    gp_list = gp.tolist()
    bx0 = [float(b[0]) for b in boxes]
    by0 = [float(b[1]) for b in boxes]
    bx1 = [float(b[2]) for b in boxes]
    by1 = [float(b[3]) for b in boxes]
    bh = [by1[i] - by0[i] for i in range(n)]

    def _find_cuts_py(idxs: list[int], axis: int, min_gap: float, tol: float):
        m = len(idxs)
        if m < 2:
            return None, None
        lo_a, hi_a = (bx0, bx1) if axis == 0 else (by0, by1)
        if tol > 0.0:
            ivs = []
            for i in idxs:
                lo, hi = lo_a[i], hi_a[i]
                sh = min(tol, 0.2 * max(0.0, hi - lo))
                ivs.append((lo + sh, hi - sh, i))
        else:
            ivs = [(lo_a[i], hi_a[i], i) for i in idxs]
        ivs.sort()
        ord_ids = [t[2] for t in ivs]
        hits: list[tuple[int, float]] = []
        mh = ivs[0][1]
        for k in range(m - 1):
            hi_k = ivs[k][1]
            if hi_k > mh:
                mh = hi_k
            gap = ivs[k + 1][0] - mh
            if gap >= min_gap:
                hits.append((k, gap))
        return ord_ids, hits

    def _cuts_best(idxs: list[int], axis: int, min_gap: float, tol: float, is_x: bool):
        ord_ids, hits = _find_cuts_py(idxs, axis, min_gap, tol)
        if not hits:
            return None, 0
        m = len(ord_ids)
        nh = len(hits)
        if nh == 1:
            k, gap = hits[0]
            a, b = (ord_ids[k + 1 :], ord_ids[: k + 1]) if (is_x and rtl) else (ord_ids[: k + 1], ord_ids[k + 1 :])
            if m <= 12:
                s_val = sum(gp_list[i][j] for i in a for j in b)
                ag = s_val / float(len(a) * len(b))
            else:
                ag = float(gp[a][:, b].mean())
            return (gap, a, b, ag), 1
        if m <= 18:
            flux = [0.0] * (m - 1)
            cur = 0.0
            for k in range(m - 1):
                ik = ord_ids[k]
                row_k = gp_list[ik]
                cur += sum(row_k[ord_ids[j]] for j in range(k + 1, m)) - sum(gp_list[ord_ids[i]][ik] for i in range(k))
                flux[k] = cur
            best_sc, best_k, best_gap, best_ag = -1e18, 0, 0.0, 0.5
            for k, gap in hits:
                denom = float((k + 1) * (m - 1 - k))
                ag = (1.0 - flux[k] / denom) if (is_x and rtl) else (flux[k] / denom)
                sc = ag + 0.8 * (0.06 if gap > 0.06 else (0.0 if gap < 0.0 else gap))
                if sc > best_sc:
                    best_sc, best_k, best_gap, best_ag = sc, k, gap, ag
            if is_x and rtl:
                return (best_gap, ord_ids[best_k + 1 :], ord_ids[: best_k + 1], best_ag), nh
            return (best_gap, ord_ids[: best_k + 1], ord_ids[best_k + 1 :], best_ag), nh

        ia = np.asarray(ord_ids, dtype=np.int64)
        G = gp[ia][:, ia]
        U = np.triu(G, 1)
        f = np.cumsum(U.sum(axis=1) - U.sum(axis=0))[:-1]
        hk = np.asarray([h[0] for h in hits], dtype=np.int64)
        hg = np.asarray([h[1] for h in hits], dtype=np.float64)
        ks = hk + 1
        denom = ks.astype(np.float64) * (m - ks).astype(np.float64)
        ags = (1.0 - f[hk] / denom) if (is_x and rtl) else (f[hk] / denom)
        scs = ags + 0.8 * np.minimum(np.maximum(hg, 0.0), 0.06)
        bi = int(np.argmax(scs))
        k = int(hk[bi])
        if is_x and rtl:
            return (float(hg[bi]), ord_ids[k + 1 :], ord_ids[: k + 1], float(ags[bi])), nh
        return (float(hg[bi]), ord_ids[: k + 1], ord_ids[k + 1 :], float(ags[bi])), nh

    def _best_gap(idxs: list[int], axis: int, min_gap: float, tol: float):
        ord_ids, hits = _find_cuts_py(idxs, axis, min_gap, tol)
        if not hits:
            return None
        k, gap = max(hits, key=lambda t: t[1])
        return gap, ord_ids[: k + 1], ord_ids[k + 1 :]

    def _peel_edge(idxs: list[int]):
        if len(idxs) < 4 or rtl:
            return None
        reg_w = max(1e-6, max(bx1[i] for i in idxs) - min(bx0[i] for i in idxs))
        bot_e = max(idxs, key=lambda i: (by1[i], by0[i]))
        top_e = min(idxs, key=lambda i: (by0[i], by1[i]))
        for side, edge in (("bot", bot_e), ("top", top_e)):
            if (bx1[edge] - bx0[edge]) <= 0.30 * reg_w:
                continue
            rem = [i for i in idxs if i != edge]
            ok_pos = (
                by0[edge] >= max(by1[i] for i in rem) - 0.015
                if side == "bot"
                else by1[edge] <= min(by0[i] for i in rem) + 0.015
            )
            if not ok_pos:
                continue
            bx = _best_gap(rem, 0, 0.004, 0.002)
            if bx is not None and _vlev_fast(bx[1], by0, by1) >= 2 and _vlev_fast(bx[2], by0, by1) >= 2:
                return (rem, [edge]) if side == "bot" else ([edge], rem)
        return None

    def _rec(idxs: list[int], depth: int = 0) -> list[int]:
        m = len(idxs)
        if m <= 1 or depth > 50:
            return idxs
        if m == 2:
            i, j = idxs[0], idxs[1]
            y_ok = by0[j] >= by1[i] - 0.001 or by0[i] >= by1[j] - 0.001
            if y_ok:
                ya, yb = ([i], [j]) if (by0[i], by1[i], i) <= (by0[j], by1[j], j) else ([j], [i])
            x_ok = bx0[j] >= bx1[i] + 0.003 or bx0[i] >= bx1[j] + 0.003
            if not x_ok:
                shi = min(0.004, 0.2 * max(0.0, bx1[i] - bx0[i]))
                shj = min(0.004, 0.2 * max(0.0, bx1[j] - bx0[j]))
                x_ok = (bx0[j] + shj) >= (bx1[i] - shi) or (bx0[i] + shi) >= (bx1[j] - shj)
            if x_ok:
                xl, xr = ([i], [j]) if (bx0[i], bx1[i], i) <= (bx0[j], bx1[j], j) else ([j], [i])
                xa, xb = (xr, xl) if rtl else (xl, xr)
            if y_ok and not x_ok:
                return ya + yb
            if x_ok and not y_ok:
                return xa + xb
            if x_ok and y_ok:
                agy = gp_list[ya[0]][yb[0]]
                agx = gp_list[xa[0]][xb[0]]
                if agy >= 0.95 and agy - agx >= 0.08:
                    return ya + yb
                if agx >= 0.95 and agx - agy >= 0.08:
                    return xa + xb
                return ya + yb

        by, ny = _cuts_best(idxs, 1, -0.001, 0.0, False)
        bx, _ = _cuts_best(idxs, 0, 0.003, 0.0, True)
        if bx is None:
            bx, _ = _cuts_best(idxs, 0, 0.0, 0.004, True)
        if bx is None:
            peel = _peel_edge(idxs)
            if peel is not None:
                return _rec(peel[0], depth + 1) + _rec(peel[1], depth + 1)
        if by is not None and bx is None:
            return _rec(by[1], depth + 1) + _rec(by[2], depth + 1)
        if bx is not None and by is None:
            return _rec(bx[1], depth + 1) + _rec(bx[2], depth + 1)
        if bx is not None and by is not None:
            gx, xa, xb, agx = bx
            gy, ya, yb, agy = by
            ld = _vlev_fast(xa, by0, by1)
            rd = _vlev_fast(xb, by0, by1)
            is_multi_col = (ld >= 2 and rd >= 2) or (max(ld, rd) >= 3 and min(ld, rd) >= 1)
            hs = sorted(bh[i] for i in idxs)
            med_h = hs[m // 2] if (m & 1) else 0.5 * (hs[m // 2 - 1] + hs[m // 2])
            if ny >= 10 and ny >= 0.65 * max(ld, rd) and med_h <= 0.028:
                return _rec(ya, depth + 1) + _rec(yb, depth + 1)
            if agy >= 0.95 and agy - agx >= 0.08:
                return _rec(ya, depth + 1) + _rec(yb, depth + 1)
            if agx >= 0.95 and agx - agy >= 0.08:
                return _rec(xa, depth + 1) + _rec(xb, depth + 1)
            if is_multi_col:
                if gy > max(0.045, 3.0 * gx) and agy >= agx - 0.04:
                    return _rec(ya, depth + 1) + _rec(yb, depth + 1)
                return _rec(xa, depth + 1) + _rec(xb, depth + 1)
            return _rec(ya, depth + 1) + _rec(yb, depth + 1)

        xs = _best_gap(idxs, 0, -0.008, 0.012)
        ys = _best_gap(idxs, 1, -0.008, 0.008)
        if xs is not None and ys is not None:
            xa, xb = (xs[2], xs[1]) if rtl else (xs[1], xs[2])
            if float(gp[xa][:, xb].mean()) >= float(gp[ys[1]][:, ys[2]].mean()) - 0.02:
                return _rec(xa, depth + 1) + _rec(xb, depth + 1)
            return _rec(ys[1], depth + 1) + _rec(ys[2], depth + 1)
        if xs is not None:
            xa, xb = (xs[2], xs[1]) if rtl else (xs[1], xs[2])
            return _rec(xa, depth + 1) + _rec(xb, depth + 1)
        if ys is not None:
            return _rec(ys[1], depth + 1) + _rec(ys[2], depth + 1)

        tie = [(by0[i], -bx0[i] if rtl else bx0[i], k) for k, i in enumerate(idxs)]
        local = _decode_d2ro_chains(g_mat[np.ix_(idxs, idxs)], s_mat[np.ix_(idxs, idxs)], tie, succ_logit_thresh=3.0)
        return [idxs[k] for k in local]

    return _rec(list(range(n)), 0)


def _decode_xycut_band_first(
    boxes: Sequence[tuple[float, float, float, float]],
    g_prob: np.ndarray,
    *,
    rtl: bool = False,
    min_ag_y: float = 0.85,
) -> list[int]:
    """O(M^2) Corroborated Horizontal-Band-First -> Column-Inner XY-Cut."""
    n = len(boxes)
    if n <= 1:
        return list(range(n))
    work = [(1.0 - float(b[2]), float(b[1]), 1.0 - float(b[0]), float(b[3])) for b in boxes] if rtl else list(boxes)
    bx0 = [float(b[0]) for b in work]
    by0 = [float(b[1]) for b in work]
    by1 = [float(b[3]) for b in work]

    def _rec(idxs: list[int], depth: int = 0) -> list[int]:
        if len(idxs) <= 1 or depth > 50:
            return idxs
        y_cuts = _find_all_cuts(idxs, work, axis=1, min_gap=-0.001, allow_overlap_tol=0.0)
        x_cuts = _find_all_cuts(idxs, work, axis=0, min_gap=0.003, allow_overlap_tol=0.0)
        if not x_cuts:
            x_cuts = _find_all_cuts(idxs, work, axis=0, min_gap=0.0, allow_overlap_tol=0.004)
        if y_cuts and not x_cuts:
            by = max(y_cuts, key=lambda c: c[0])
            return _rec(by[1], depth + 1) + _rec(by[2], depth + 1)
        if x_cuts and not y_cuts:
            bx = max(x_cuts, key=lambda c: c[0])
            return _rec(bx[1], depth + 1) + _rec(bx[2], depth + 1)
        if x_cuts and y_cuts:
            bx = max(x_cuts, key=lambda c: c[0])
            xa_set = set(bx[1])
            y_ord = sorted(idxs, key=lambda i: (by0[i], by1[i], i))
            ia = np.asarray(y_ord, dtype=np.int64)
            G = g_prob[ia][:, ia]
            U = np.triu(G, 1)
            flux = np.cumsum(U.sum(axis=1) - U.sum(axis=0))[:-1]

            best_y = None
            best_y_sc = -1e9
            for gy, ya, yb in y_cuts:
                ya_l = sum(1 for i in ya if i in xa_set)
                yb_l = sum(1 for i in yb if i in xa_set)
                if not ((0 < ya_l < len(ya)) or (0 < yb_l < len(yb))):
                    continue
                k = len(ya) - 1
                agy = float(flux[k]) / float(len(ya) * len(yb))
                sc = agy + 1.5 * min(max(gy, 0.0), 0.05)
                if sc > best_y_sc:
                    best_y_sc = sc
                    best_y = (gy, ya, yb, agy)
            if best_y is not None:
                xa_o, xb_o = (bx[2], bx[1]) if rtl else (bx[1], bx[2])
                agx = float(g_prob[xa_o][:, xb_o].mean())
                if best_y[3] >= max(min_ag_y, agx - 0.02):
                    return _rec(best_y[1], depth + 1) + _rec(best_y[2], depth + 1)
            ld = _vlev_fast(bx[1], by0, by1)
            rd = _vlev_fast(bx[2], by0, by1)
            if (ld >= 2 and rd >= 2) or (max(ld, rd) >= 3 and min(ld, rd) >= 1):
                return _rec(bx[1], depth + 1) + _rec(bx[2], depth + 1)
            by = max(y_cuts, key=lambda c: c[0])
            return _rec(by[1], depth + 1) + _rec(by[2], depth + 1)

        y_soft = _find_best_cut(idxs, work, axis=1, min_gap=-0.005, allow_overlap_tol=0.005)
        if y_soft is not None:
            return _rec(y_soft[1], depth + 1) + _rec(y_soft[2], depth + 1)
        x_soft = _find_best_cut(idxs, work, axis=0, min_gap=-0.005, allow_overlap_tol=0.008)
        if x_soft is not None:
            return _rec(x_soft[1], depth + 1) + _rec(x_soft[2], depth + 1)
        return sorted(idxs, key=lambda i: (by0[i], bx0[i]))

    return _rec(list(range(n)), 0)


def _kemeny_insert_containers(interior_order: list[int], containers: list[int], W: np.ndarray) -> list[int]:
    ord_list = list(interior_order)
    for c in containers:
        if not ord_list:
            ord_list.append(c)
            continue
        rem = np.asarray(ord_list, dtype=np.int64)
        w_row = W[c, rem]
        pref = np.empty(len(ord_list) + 1, dtype=np.float64)
        pref[0] = 0.0
        np.cumsum(w_row, out=pref[1:])
        scores = pref[-1] - 2.0 * pref
        ord_list.insert(int(np.argmax(scores)), c)
    return ord_list


def _strict_local_polish(
    order: list[int],
    W_pol: np.ndarray,
    pen: np.ndarray,
    Gx: np.ndarray,
    Gy: np.ndarray,
    s_prob: np.ndarray,
    *,
    radius: int = 5,
    beta_s: float = 0.25,
    s_scale_cap: float = 1.8,
    min_gain: float = 0.65,
    allow_bswap2: bool = True,
    max_passes: int = 2,
) -> list[int]:
    """O(N * radius) strict zero-penalty, zero-Gx/Gy-violation Or-opt-1 + short adjacent block swap."""
    n = len(order)
    if n <= 2:
        return list(order)
    ord_arr = list(order)
    W_l = W_pol.tolist()
    P_l = pen.tolist()
    Gx_l = Gx.tolist()
    Gy_l = Gy.tolist()
    S_l = s_prob.tolist()
    s_scale = min(float(s_scale_cap), float(beta_s) * 0.5 * float(n))

    for _ in range(max_passes):
        chg = False
        for k in range(n):
            elem = ord_arr[k]
            lo = 0 if k <= radius else k - radius
            hi = (n - 1) if k + radius >= n - 1 else k + radius
            if hi <= lo:
                continue
            rem = ord_arr[:k] + ord_arr[k + 1 :]
            best_gain = float(min_gain)
            best_p = k
            rem_len = n - 1
            s_rem_old = (S_l[ord_arr[k - 1]][elem] if k > 0 else 0.0) + (S_l[elem][ord_arr[k + 1]] if k < n - 1 else 0.0)
            s_bridge_old = S_l[ord_arr[k - 1]][ord_arr[k + 1]] if (0 < k < n - 1) else 0.0
            W_e, P_e, Gx_e, Gy_e, S_e = W_l[elem], P_l[elem], Gx_l[elem], Gy_l[elem], S_l[elem]

            dw = dpen = dgx = dgy = 0.0
            for p in range(k - 1, lo - 1, -1):
                rp = rem[p]
                dw += 2.0 * W_e[rp]
                dpen += P_e[rp] - P_l[rp][elem]
                dgx += Gx_e[rp] - Gx_l[rp][elem]
                dgy += Gy_e[rp] - Gy_l[rp][elem]
                if dpen > 1e-9 or dgx < -1e-9 or dgy < -1e-9:
                    continue
                s_new = (S_l[rem[p - 1]][elem] if p > 0 else 0.0) + S_e[rp]
                s_brk = S_l[rem[p - 1]][rp] if p > 0 else 0.0
                gain = dw + s_scale * ((s_bridge_old - s_rem_old) + (s_new - s_brk))
                if gain > best_gain:
                    best_gain = gain
                    best_p = p

            dw = dpen = dgx = dgy = 0.0
            for p in range(k + 1, hi + 1):
                rp = rem[p - 1]
                dw += 2.0 * W_l[rp][elem]
                dpen += P_l[rp][elem] - P_e[rp]
                dgx += Gx_l[rp][elem] - Gx_e[rp]
                dgy += Gy_l[rp][elem] - Gy_e[rp]
                if dpen > 1e-9 or dgx < -1e-9 or dgy < -1e-9:
                    continue
                s_new = S_l[rp][elem] + (S_e[rem[p]] if p < rem_len else 0.0)
                s_brk = S_l[rp][rem[p]] if p < rem_len else 0.0
                gain = dw + s_scale * ((s_bridge_old - s_rem_old) + (s_new - s_brk))
                if gain > best_gain:
                    best_gain = gain
                    best_p = p

            if best_p != k:
                ord_arr = rem[:best_p] + [elem] + rem[best_p:]
                chg = True
        if not chg:
            break

    if allow_bswap2 and n >= 4:
        for _ in range(2):
            chg = False
            a = 0
            while a < n - 2:
                best_g = float(min_gain)
                best_mb = None
                for sz_l, sz_r in ((1, 2), (2, 1), (2, 2), (1, 3), (3, 1)):
                    b = a + sz_l + sz_r
                    if b > n:
                        continue
                    mid = a + sz_l
                    left = ord_arr[a:mid]
                    right = ord_arr[mid:b]
                    dpen = dgx = dgy = dw = 0.0
                    for u in left:
                        Pu, Gxu, Gyu, Wu = P_l[u], Gx_l[u], Gy_l[u], W_l[u]
                        for v in right:
                            dpen += P_l[v][u] - Pu[v]
                            dgx += Gx_l[v][u] - Gxu[v]
                            dgy += Gy_l[v][u] - Gyu[v]
                            dw -= 2.0 * Wu[v]
                    if dpen > 1e-9 or dgx < -1e-9 or dgy < -1e-9:
                        continue
                    ds = (
                        (S_l[ord_arr[a - 1]][right[0]] - S_l[ord_arr[a - 1]][left[0]] if a > 0 else 0.0)
                        + (S_l[right[-1]][left[0]] - S_l[left[-1]][right[0]])
                        + (S_l[left[-1]][ord_arr[b]] - S_l[right[-1]][ord_arr[b]] if b < n else 0.0)
                    )
                    g_val = dw + s_scale * ds
                    if g_val > best_g:
                        best_g = g_val
                        best_mb = (mid, b)
                if best_mb is not None:
                    mid, b = best_mb
                    ord_arr = ord_arr[:a] + ord_arr[mid:b] + ord_arr[a:mid] + ord_arr[b:]
                    chg = True
                    a = b
                else:
                    a += 1
            if not chg:
                break
    return ord_arr


def decode_d2ro_v3(
    g_mat: np.ndarray,
    s_mat: np.ndarray,
    boxes_norm: Sequence[tuple[float, float, float, float]],
    *,
    labels: Sequence[str] | None = None,
    roll_deg: float | None = None,
    deform_norm: np.ndarray | Sequence[float] | None = None,
    separate_chrome: bool = False,
    s_bridge_weight: float = 0.90,
    post_g_conf: float = 1.8,
    post_min_gain: float = 0.65,
    return_meta: bool = False,
) -> list[int] | tuple[list[int], dict[str, Any]]:
    """Decode universal SOTA reading order using D2RO-v3 (Graph + Geometry + Neural MAP).

    Args:
        g_mat: `[N, N]` pairwise global precedence logit matrix (`d2ro_global`).
        s_mat: `[N, N]` pairwise 1-hop direct successor logit matrix (`d2ro_succ`).
        boxes_norm: Sequence of `N` normalized `(x0, y0, x1, y1)` bounding boxes in `[0, 1]`.
        labels: Optional sequence of `N` class labels (used only when `separate_chrome=True`).
        roll_deg: Optional page roll angle in degrees (overrides `deform_norm` if both given).
        deform_norm: Optional raw model `deform_norm` vector (`roll_deg = deform_norm[0] * 35.0`).
        separate_chrome: If True and `labels` is provided, anchors headers before content and
            footers/page numbers after content before decoding the content submatrix.
        s_bridge_weight: Weight of `S_comp` chain-tail-to-head affinity in super-node ordering.
        post_g_conf: Minimum `|g_anti|` logit confidence for post-MAP strict local polish.
        post_min_gain: Minimum joint gain threshold for post-MAP strict local polish.
        return_meta: If True, returns `(order, meta_dict)` with chosen candidate and diagnostics.

    Returns:
        Permutation `order` of `range(N)` (or `(order, meta)` if `return_meta=True`).
    """
    n = len(boxes_norm)
    if n <= 1:
        order = list(range(n))
        return (order, {"chosen": "trivial", "rtl": False, "roll_deg": _resolve_roll_deg(roll_deg, deform_norm)}) if return_meta else order

    if separate_chrome and labels is not None and len(labels) == n:
        top_ids = [i for i, lb in enumerate(labels) if str(lb).lower() in CHROME_TOP_LABELS]
        bot_ids = [i for i, lb in enumerate(labels) if str(lb).lower() in CHROME_BOTTOM_LABELS]
        chrome_set = set(top_ids) | set(bot_ids)
        mid_ids = [i for i in range(n) if i not in chrome_set]
        top_ids.sort(key=lambda i: (float(boxes_norm[i][1]), float(boxes_norm[i][0]), i))
        bot_ids.sort(key=lambda i: (float(boxes_norm[i][1]), float(boxes_norm[i][0]), i))
        if len(mid_ids) >= 2 and chrome_set:
            mid_idx = np.asarray(mid_ids, dtype=np.int64)
            sub_res = decode_d2ro_v3(
                g_mat[np.ix_(mid_idx, mid_idx)],
                s_mat[np.ix_(mid_idx, mid_idx)],
                [boxes_norm[i] for i in mid_ids],
                labels=None,
                roll_deg=roll_deg,
                deform_norm=deform_norm,
                separate_chrome=False,
                s_bridge_weight=s_bridge_weight,
                post_g_conf=post_g_conf,
                post_min_gain=post_min_gain,
                return_meta=return_meta,
            )
            if return_meta:
                sub_ord, meta = sub_res  # type: ignore[misc]
                full_ord = top_ids + [mid_ids[k] for k in sub_ord] + bot_ids
                meta["chrome_top"] = len(top_ids)
                meta["chrome_bottom"] = len(bot_ids)
                return full_ord, meta
            return top_ids + [mid_ids[k] for k in sub_res] + bot_ids  # type: ignore[union-attr]
        if chrome_set:
            full_ord = top_ids + mid_ids + bot_ids
            return (full_ord, {"chosen": "chrome_only", "rtl": False}) if return_meta else full_ord

    eff_roll = _resolve_roll_deg(roll_deg, deform_norm)
    arr = np.asarray(boxes_norm, dtype=np.float64)
    g_f = np.asarray(g_mat, dtype=np.float64)
    g_anti = 0.5 * (g_f - g_f.T)
    s = np.asarray(s_mat, dtype=np.float64)
    g_prob_raw = _sigmoid(g_anti)
    g_prob = _sigmoid(g_anti / 3.0)
    s_prob = _sigmoid(s)
    np.fill_diagonal(s_prob, 0.0)

    rtl = detect_rtl_vertical_page(boxes_norm, g_prob_raw)
    vert_dom, ioa_j_in_i = _geom_relations(arr)
    tie = [(float(boxes_norm[i][1]), -float(boxes_norm[i][0]) if rtl else float(boxes_norm[i][0]), i) for i in range(n)]
    o_d2 = _decode_d2ro_chains(g_anti, s, tie, succ_logit_thresh=0.5)

    # Certified Upright / Rotated Guard (never override vertical-CJK RTL)
    if not rtl:
        if eff_roll is not None and abs(eff_roll) >= 135.0:
            return (o_d2, {"chosen": "d2ro_inverted_180", "rtl": False, "roll_deg": eff_roll}) if return_meta else o_d2
        if eff_roll is None or abs(eff_roll) >= 25.0:
            vd_tot = int(vert_dom.sum())
            if vd_tot >= 6:
                up_agree = float(int((vert_dom & (g_anti > 0.0)).sum())) / float(vd_tot)
                if up_agree < 0.35:
                    return (
                        o_d2,
                        {"chosen": "d2ro_rotated_guard", "rtl": False, "roll_deg": eff_roll, "up_agree": up_agree},
                    ) if return_meta else o_d2

    # Smooth scale-aware MAP weights: balance O(N^2) pairwise precedence vs O(N) 1-hop continuity
    t_n = min(1.0, max(0.0, (float(n) - 15.0) / 10.0))
    beta_s = 0.20 + 0.20 * t_n
    lam_gy = 0.75 + 0.45 * t_n
    lam_gx = 0.75

    pen = _build_pair_penalty_matrix(boxes_norm, rtl=rtl, lam_vert_inv=2.0, lam_same_row_rtl=0.8, lam_col_backjump=0.60)
    iu = np.triu_indices(n, k=1)
    tot = float(n * (n - 1) // 2)
    Gy, Gx = _extract_corroborated_prior(boxes_norm, g_prob_raw, ioa_j_in_i, rtl=rtl, robust_quantile=True)

    idx_d2 = np.asarray(o_d2, dtype=np.int64)
    pen_d2 = float(pen[idx_d2][:, idx_d2][iu].sum())
    if (
        pen_d2 <= 1e-9
        and float(g_prob_raw[idx_d2][:, idx_d2][iu].mean()) >= 0.95
        and float((Gy[idx_d2][:, idx_d2][iu] < 0.0).sum()) == 0.0
        and float((Gx[idx_d2][:, idx_d2][iu] < 0.0).sum()) == 0.0
    ):
        if bool((g_anti[idx_d2][:, idx_d2][iu] < -2.0).any()):
            W_safe = (g_prob_raw - 0.5) - 0.5 * (pen - pen.T)
            np.fill_diagonal(W_safe, 0.0)
            o_fp = _strict_local_polish(
                o_d2, W_safe, pen, Gx, Gy, s_prob,
                radius=min(n, 6), beta_s=0.10, s_scale_cap=1.5, min_gain=0.10, allow_bswap2=True, max_passes=3
            )
            idx_p = np.asarray(o_fp, dtype=np.int64)
            if float(pen[idx_p][:, idx_p][iu].sum()) <= 1e-9:
                sc0 = float(g_prob_raw[idx_d2][:, idx_d2][iu].mean()) + 0.10 * float(s_prob[idx_d2[:-1], idx_d2[1:]].mean())
                sc1 = float(g_prob_raw[idx_p][:, idx_p][iu].mean()) + 0.10 * float(s_prob[idx_p[:-1], idx_p[1:]].mean())
                if sc1 > sc0 + 0.005:
                    return (o_fp, {"chosen": "d2ro_fastpath_polished", "rtl": rtl, "roll_deg": eff_roll}) if return_meta else o_fp
        return (o_d2, {"chosen": "d2ro_fastpath", "rtl": rtl, "roll_deg": eff_roll}) if return_meta else o_d2

    net = g_prob - pen + 0.5 * lam_gy * Gy + 0.5 * lam_gx * Gx
    pen_ch = _build_pair_penalty_matrix(boxes_norm, rtl=rtl, lam_vert_inv=1.5, lam_same_row_rtl=0.8, lam_col_backjump=0.35)
    net_ch = g_prob - pen_ch + 0.5 * lam_gy * Gy + 0.5 * lam_gx * Gx

    o_chain05 = _order_comps_kemeny_bswap(g_anti, s, boxes_norm, net_ch, rtl=rtl, succ_logit_thresh=0.5)
    o_xyc = _decode_xycut_d2ro_consensus(g_anti, s, boxes_norm, g_prob=g_prob_raw, rtl=rtl)
    o_xycol = _decode_xycut_col_aware(boxes_norm, rtl=rtl)
    o_band = _decode_xycut_band_first(boxes_norm, g_prob_raw, rtl=rtl, min_ag_y=0.85)
    named_cands: list[tuple[str, list[int]]] = [
        ("d2ro_t05", o_d2),
        ("chain05_kemeny", o_chain05),
        ("xy_consensus", o_xyc),
        ("xy_col_aware", o_xycol),
        ("xy_band_first", o_band),
    ]

    idx_c05 = np.asarray(o_chain05, dtype=np.int64)
    pen_c05 = float(pen[idx_c05][:, idx_c05][iu].sum())
    if n >= 24 and (pen_d2 > 1e-9 or pen_c05 > 1e-9):
        comps_cln = _extract_legalized_clean_chains(
            g_anti, s, arr, vert_dom, Gx, Gy, same_col_margin=0.50, rtl=rtl
        )
        if len(comps_cln) <= max(64, int(0.75 * n)):
            s_comb = 0.5 * s_prob + 0.5 * _row_softmax_offdiag(s)
            np.fill_diagonal(s_comb, 0.0)
            o_ch_cln = _order_comps_joint_bswap(
                comps_cln, net, s_comb, boxes_norm, rtl=rtl, s_bridge_weight=s_bridge_weight
            )
            named_cands.append(("chain_clean_joint", o_ch_cln))

    rx0, ry0 = float(arr[:, 0].min()), float(arr[:, 1].min())
    rx1, ry1 = float(arr[:, 2].max()), float(arr[:, 3].max())
    r_area = max(1e-6, (rx1 - rx0) * (ry1 - ry0))
    areas = (arr[:, 2] - arr[:, 0]) * (arr[:, 3] - arr[:, 1])
    n_ch = (ioa_j_in_i >= 0.85).sum(axis=1)
    conts = [i for i in range(n) if int(n_ch[i]) >= 4 and float(areas[i]) >= 0.50 * r_area]
    if conts and len(conts) < n - 2:
        cset = set(conts)
        rem = [i for i in range(n) if i not in cset]
        o_rem = _decode_xycut_col_aware([boxes_norm[i] for i in rem], rtl=rtl)
        named_cands.append(
            ("container_isolated", _kemeny_insert_containers([rem[k] for k in o_rem], conts, 2.0 * g_prob - 1.0))
        )

    is_row_grid = False
    if not rtl:
        yc = _find_all_cuts(list(range(n)), boxes_norm, axis=1, min_gap=-0.001, allow_overlap_tol=0.0)
        if len(yc) >= 12 and float(np.median(arr[:, 3] - arr[:, 1])) <= 0.032:
            is_row_grid = True
            named_cands.append(("xy_row_grid", _decode_xycut_row_first(boxes_norm, rtl=False)))

    best_name, best_ord = named_cands[0]
    best_sc = -1e18
    scores_map: dict[str, float] = {}
    for cname, cand in named_cands:
        idx = np.asarray(cand, dtype=np.int64)
        sc = float(net[idx][:, idx][iu].sum() / tot) + beta_s * float(s_prob[idx[:-1], idx[1:]].mean())
        scores_map[cname] = round(sc, 6)
        if sc > best_sc:
            best_sc = sc
            best_name = cname
            best_ord = cand

    # Post-MAP winner-only strict local polish on dense row-grids and vertical-CJK RTL pages
    polished = False
    if is_row_grid or rtl:
        gp_pol = np.where(np.abs(g_anti) >= post_g_conf, g_prob, 0.5) if post_g_conf > 0.0 else g_prob
        net_pol = gp_pol - pen + 0.5 * lam_gy * Gy + 0.5 * lam_gx * Gx
        W_pol = 0.5 * (net_pol - net_pol.T)
        np.fill_diagonal(W_pol, 0.0)
        o_pol = _strict_local_polish(
            best_ord, W_pol, pen, Gx, Gy, s_prob,
            radius=5, beta_s=0.25, s_scale_cap=1.8, min_gain=post_min_gain, allow_bswap2=True, max_passes=2
        )
        if o_pol != best_ord:
            best_ord = o_pol
            polished = True

    if return_meta:
        return best_ord, {
            "chosen": best_name + ("+polish" if polished else ""),
            "rtl": rtl,
            "roll_deg": eff_roll,
            "is_row_grid": is_row_grid,
            "beta_s": round(beta_s, 4),
            "lam_gy": round(lam_gy, 4),
            "scores": scores_map,
        }
    return best_ord


def decode_d2ro_order(
    g_mat: np.ndarray,
    s_mat: np.ndarray,
    tie_keys: Sequence[tuple[float, float, int]],
    *,
    succ_logit_thresh: float | None = None,
    boxes_norm: Sequence[tuple[float, float, float, float]] | None = None,
    labels: Sequence[str] | None = None,
    roll_deg: float | None = None,
    deform_norm: np.ndarray | Sequence[float] | None = None,
    ro_profile: str = "d2ro_v3",
    separate_chrome: bool = False,
) -> list[int]:
    """Drop-in compatible reading-order entry point for `uzhi_layout.detector` & `uzhi_ocr_luma`.

    - When ``boxes_norm`` is provided and ``ro_profile != "legacy"``, dispatches to :func:`decode_d2ro_v3`.
    - When ``boxes_norm`` is None or ``ro_profile == "legacy"``, preserves exact legacy neural chain
      decoding (`succ_logit_thresh=3.0` by default) for full backwards compatibility.
    """
    n = int(np.asarray(g_mat).shape[0])
    if n <= 1:
        return list(range(n))
    if boxes_norm is not None and ro_profile.lower() != "legacy":
        return decode_d2ro_v3(  # type: ignore[return-value]
            g_mat,
            s_mat,
            boxes_norm,
            labels=labels,
            roll_deg=roll_deg,
            deform_norm=deform_norm,
            separate_chrome=separate_chrome,
            return_meta=False,
        )
    thr = 3.0 if succ_logit_thresh is None else float(succ_logit_thresh)
    return _decode_d2ro_chains(np.asarray(g_mat, dtype=np.float64), np.asarray(s_mat, dtype=np.float64), tie_keys, succ_logit_thresh=thr)


decode_uzhi_d2ro_order = decode_d2ro_order
