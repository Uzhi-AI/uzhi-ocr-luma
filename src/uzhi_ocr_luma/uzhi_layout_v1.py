"""Self-developed Apache-2.0 ``Uzhi-Layout-v1`` ONNX layout detector & HTTP sidecar.

Drop-in replacement for ``PPDocLayoutV4Detector`` / ``HTTPPPDocLayoutV4Client``
producing identical ``LayoutPageResult`` / ``LayoutBlock`` / ``DeformPrediction``
objects for ``AdaptiveHybrid1p5Engine`` and downstream document parsers:

1. 21 cleanroom document classes with 4-corner polygon coordinates;
2. Auto-detects both ``vfl_sigmoid_21`` (v0.2/v0.3/v0.4, 800x800) and
   ``ce_softmax_22`` (v0.1, 640x640) ONNX heads from output tensor shape;
3. Multi-table-friendly NMS (preserves stacked/adjacent tables via IoU-only
   suppression ``iou >= 0.55`` without IoA collapse);
4. Exact D2RO dual-relation neural reading-order decoder (global Copeland score
   + cycle-free local direct successor chain);
5. Native 6-DoF geometric ``deform`` head (``roll_deg``, ``shear_deg``,
   ``keystone_h/kx``, ``keystone_v/ky``, plus 3D book-warp ``curve_amp_x/y``);
6. Lazy ``onnxruntime`` import, RGBA/16-bit safe preprocessing, zero PIL handle
   leaks, thread-safe inference, and unified ``create_layout_detector`` factory.
"""

from __future__ import annotations

import base64
import io
import json
import os
import threading
import time
import urllib.request
from collections.abc import Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

try:
    import cv2  # type: ignore[import-not-found]
except Exception:  # noqa: BLE001
    cv2 = None  # type: ignore[assignment]

from uzhi_ocr_luma.adaptive_tile_v512 import (
    count_stage1_density_v512,
    fuse_layout_page_result_v512,
    rerank_fused_blocks_v512,
    select_adaptive_tile_plan_v512,
)
from uzhi_ocr_luma.config import (
    PP_DOCLAYOUT_V4_ALIASES,
    UZHI_LAYOUT_V1_ALIASES,
    UZHI_LAYOUT_V31_ALIASES,
    is_uzhi_layout_backend,
    normalize_layout_backend,
)
from uzhi_ocr_luma.pp_doclayout_v4 import (
    PPDOCV4_CATEGORY_PRIORITY,
    DeformPrediction,
    HTTPPPDocLayoutV4Client,
    LayoutPageResult,
    PPDocLayoutV4Detector,
    decode_d2ro_order,
)
from uzhi_ocr_luma.pp_doclayout_v4 import (
    PPDocLayoutV4Block as LayoutBlock,
)

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

UZHI_LAYOUT_21_CLASSES: tuple[str, ...] = (
    "text",
    "title",
    "table",
    "header",
    "footer",
    "page_number",
    "image",
    "list",
    "ref_text",
    "equation",
    "table_caption",
    "aside_text",
    "image_caption",
    "page_footnote",
    "table_footnote",
    "seal",
    "code",
    "image_footnote",
    "equation_block",
    "chart",
    "figure",
)

UZHI_LAYOUT_24_CLASSES: tuple[str, ...] = UZHI_LAYOUT_21_CLASSES + (
    "figure_caption",
    "formula_caption",
    "figure_footnote",
)

# Maps Uzhi-Layout native 21/24-class vocabulary to canonical AdaptiveHybrid1p5Engine categories
UZHI_TO_CANONICAL_CATEGORY: dict[str, str] = {
    "text": "text",
    "title": "paragraph_title",
    "table": "table",
    "header": "header",
    "footer": "footer",
    "page_number": "number",
    "image": "image",
    "list": "text",
    "ref_text": "reference_content",
    "equation": "display_formula",
    "equation_block": "display_formula",
    "table_caption": "figure_title",
    "aside_text": "aside_text",
    "image_caption": "figure_title",
    "page_footnote": "footnote",
    "table_footnote": "footnote",
    "image_footnote": "footnote",
    "seal": "seal",
    "code": "text",
    "chart": "chart",
    "figure": "image",
    "figure_caption": "figure_title",
    "formula_caption": "formula_number",
    "figure_footnote": "footnote",
}

UZHI_DEFORM_SCALES: tuple[float, ...] = (35.0, 12.0, 0.25, 0.25, 0.15, 0.20)
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
_UZHI_NON_CONTENT_RO_CATS: frozenset[str] = frozenset(
    {"header", "footer", "number", "footnote", "aside_text", "image", "chart"}
)

UZHI_LAYOUT_V31_DEFAULT_FILENAMES: tuple[str, ...] = (
    "uzhi_layout_v31_wiseft55_refv4_s1234_960_calv6_knee_perclass_int8.onnx",
    "uzhi_layout_v31_comp_wiseft_p4_refv3_960_calv6_knee_perclass_int8.onnx",
    "uzhi_layout_v31_supersoup_refv4_s1245_960_calv6_knee_perclass_int8.onnx",
    "uzhi_layout_v31_perclass_int8.onnx",
    "uzhi_layout_v31_wiseft55_refv4_s1234_960_calv6_knee_pcsafe_v2_int8.onnx",
    "uzhi_layout_v31_comp_wiseft_p4_refv3_960_calv6_knee_pcsafe_v2_int8.onnx",
    "uzhi_layout_v31_supersoup_refv4_s1245_960_calv6_knee_pcsafe_v2_int8.onnx",
    "uzhi_layout_v31_pcsafe_v2_int8.onnx",
    "uzhi_layout_v31.onnx",
)
UZHI_LAYOUT_V31_PCSAFE_FILENAMES: tuple[str, ...] = (
    "uzhi_layout_v31_wiseft55_refv4_s1234_960_calv6_knee_pcsafe_v2_int8.onnx",
    "uzhi_layout_v31_comp_wiseft_p4_refv3_960_calv6_knee_pcsafe_v2_int8.onnx",
    "uzhi_layout_v31_supersoup_refv4_s1245_960_calv6_knee_pcsafe_v2_int8.onnx",
    "uzhi_layout_v31_pcsafe_v2_int8.onnx",
    "uzhi_layout_v31_wiseft55_refv4_s1234_960_calv6_knee_perclass_int8.onnx",
    "uzhi_layout_v31_comp_wiseft_p4_refv3_960_calv6_knee_perclass_int8.onnx",
    "uzhi_layout_v31_supersoup_refv4_s1245_960_calv6_knee_perclass_int8.onnx",
    "uzhi_layout_v31_perclass_int8.onnx",
    "uzhi_layout_v31.onnx",
)
UZHI_LAYOUT_V1_DEFAULT_FILENAMES: tuple[str, ...] = (
    "uzhi_layout_v04.onnx",
    "uzhi_layout_v1.onnx",
)
DEFAULT_UZHI_LAYOUT_SEARCH_DIRS: tuple[Path, ...] = (
    Path("."),
    Path("/models/uzhi_layout_v31"),
    Path("/models/uzhi_layout"),
    Path("/models"),
)
DEFAULT_UZHI_LAYOUT_V31_ONNX = Path(
    os.environ.get("UZHI_LAYOUT_V31_ONNX", UZHI_LAYOUT_V31_DEFAULT_FILENAMES[0])
)
DEFAULT_UZHI_LAYOUT_V1_ONNX = Path(os.environ.get("UZHI_LAYOUT_V1_ONNX", "uzhi_layout_v04.onnx"))
UZHI_LAYOUT_RO_DECODER_ENV = "UZHI_LAYOUT_RO_DECODER"
DEFAULT_UZHI_RO_DECODER = "graph_v3"


def resolve_default_uzhi_layout_onnx(
    *,
    backend: str = "uzhi_layout_v31",
    variant: str | None = None,
    search_dirs: Sequence[str | Path] | None = None,
    include_v1_fallback: bool = True,
) -> Path | None:
    """Resolve an existing default Uzhi-Layout ONNX path, preferring ``v3.1`` before ``v1``.

    Checks ``UZHI_LAYOUT_V31_ONNX`` and standard model directories for certified ``v3.1``
    ``perclass_int8`` / ``pcsafe_v2_int8`` weights first, then optionally falls back to
    ``UZHI_LAYOUT_V1_ONNX`` / ``v1`` weights. Returns ``None`` when no default file is present
    on disk so callers preserve exact backward-compatible missing-sidecar handling.
    """
    raw_b = (backend or "").strip().lower()
    raw_v = (variant or os.environ.get("UZHI_LAYOUT_V31_VARIANT", "")).strip().lower()
    prefer_pcsafe = ("pcsafe" in raw_b) or ("pcsafe" in raw_v)
    v31_names = UZHI_LAYOUT_V31_PCSAFE_FILENAMES if prefer_pcsafe else UZHI_LAYOUT_V31_DEFAULT_FILENAMES

    env_v31 = os.environ.get("UZHI_LAYOUT_V31_ONNX", "").strip()
    if env_v31:
        p_env_v31 = Path(env_v31)
        if p_env_v31.is_file():
            return p_env_v31

    dirs = [Path(d) for d in (search_dirs if search_dirs is not None else DEFAULT_UZHI_LAYOUT_SEARCH_DIRS)]
    for base_dir in dirs:
        for fname in v31_names:
            cand = base_dir / fname
            if cand.is_file():
                return cand

    if include_v1_fallback:
        env_v1 = os.environ.get("UZHI_LAYOUT_V1_ONNX", "").strip()
        if env_v1:
            p_env_v1 = Path(env_v1)
            if p_env_v1.is_file():
                return p_env_v1
        for base_dir in dirs:
            for fname in UZHI_LAYOUT_V1_DEFAULT_FILENAMES:
                cand = base_dir / fname
                if cand.is_file():
                    return cand

    return None


def resolve_uzhi_ro_profile(ro_profile: str | None = None) -> str:
    """Resolve the effective Uzhi-Layout reading-order decoder profile.

    Precedence:
    1. Explicit non-empty ``ro_profile`` argument passed by caller.
    2. Environment variable ``UZHI_LAYOUT_RO_DECODER`` (e.g. ``"d2ro_v3"``,
       ``"graph_v3"``, ``"v56v2_map_t05"``, ``"legacy"``).
    3. Default ``"graph_v3"`` (zero-regression default).
    """
    if ro_profile is not None and str(ro_profile).strip():
        return str(ro_profile).strip().lower()
    env_val = os.environ.get(UZHI_LAYOUT_RO_DECODER_ENV, "").strip().lower()
    return env_val or DEFAULT_UZHI_RO_DECODER


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def _iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    aa = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-9, aa + ab - inter)


def _ioa_a_in_b(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    return (max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)) / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))


def _to_rgb_safe(image: Image.Image) -> tuple[Image.Image, bool]:
    """Convert any PIL mode (including RGBA/LA/16-bit) safely to white-composited RGB."""
    if image.mode == "RGB":
        return image, False
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        try:
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            try:
                bg.alpha_composite(rgba)
                return bg.convert("RGB"), True
            finally:
                bg.close()
        finally:
            rgba.close()
    if image.mode.startswith(("I", "F")):
        arr = np.asarray(image, dtype=np.float32)
        hi = float(np.max(arr)) if arr.size else 1.0
        lo = float(np.min(arr)) if arr.size else 0.0
        if hi > 255.0:
            arr = (arr - lo) / max(1e-6, hi - lo) * 255.0
        u8 = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        gray = Image.fromarray(u8, mode="L")
        try:
            return gray.convert("RGB"), True
        finally:
            gray.close()
    return image.convert("RGB"), True


def _extract_d2ro_chain_components(
    g_mat: np.ndarray,
    s_mat: np.ndarray,
    succ_logit_thresh: float = 0.5,
) -> list[list[int]]:
    """Extract cycle-free directed 1-hop successor chains (`s_val > succ_logit_thresh` and `g[i,j] > 0`)."""
    n = int(g_mat.shape[0])
    if n <= 1:
        return [list(range(n))] if n == 1 else []

    cand_edges: list[tuple[float, int, int]] = []
    for i in range(n):
        row_s = s_mat[i].astype(np.float64, copy=True)
        row_s[i] = -1e9
        j_best = int(np.argmax(row_s))
        s_val = float(row_s[j_best])
        if s_val > succ_logit_thresh and float(g_mat[i, j_best]) > 0.0:
            cand_edges.append((s_val, i, j_best))
    cand_edges.sort(reverse=True)

    out_edge: dict[int, tuple[int, float]] = {}
    in_used: set[int] = set()
    for s_val, u, v in cand_edges:
        if u not in out_edge and v not in in_used:
            out_edge[u] = (v, s_val)
            in_used.add(v)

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
    components: list[list[int]] = []
    visited = [False] * n
    for i in range(n):
        if not visited[i] and i not in has_in:
            chain: list[int] = []
            cur_i: int | None = i
            while cur_i is not None and not visited[cur_i]:
                visited[cur_i] = True
                chain.append(cur_i)
                cur_i = out_edge[cur_i][0] if cur_i in out_edge else None
            components.append(chain)
    for i in range(n):
        if not visited[i]:
            components.append([i])
            visited[i] = True
    return components


def _ro_find_all_cuts(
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
        lo, hi = boxes[i][axis], boxes[i][axis + 2]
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


def _ro_find_best_cut(
    idxs: list[int],
    boxes: Sequence[tuple[float, float, float, float]],
    axis: int,
    min_gap: float = 0.0,
    allow_overlap_tol: float = 0.0,
) -> tuple[float, list[int], list[int]] | None:
    cuts = _ro_find_all_cuts(idxs, boxes, axis=axis, min_gap=min_gap, allow_overlap_tol=allow_overlap_tol)
    return max(cuts, key=lambda c: c[0]) if cuts else None


def _ro_vertical_stack_levels(sub: list[int], boxes: Sequence[tuple[float, float, float, float]]) -> int:
    if len(sub) <= 1:
        return len(sub)
    ys = sorted((boxes[i][1], boxes[i][3]) for i in sub)
    levels = 1
    cur_end = ys[0][1]
    for y0, y1 in ys[1:]:
        if y0 >= cur_end - 0.004:
            levels += 1
            cur_end = y1
        else:
            cur_end = max(cur_end, y1)
    return levels


def _ro_detect_rtl_vertical_page(
    boxes: Sequence[tuple[float, float, float, float]],
    g_prob: np.ndarray,
) -> bool:
    """Return True if page is vertical CJK / RTL column layout (median h/w >= 1.6 and D2RO votes R->L)."""
    if len(boxes) < 3:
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


def _ro_build_pair_penalty_matrix(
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


def _ro_decode_xycut_col_aware(
    boxes: Sequence[tuple[float, float, float, float]],
    *,
    rtl: bool = False,
) -> list[int]:
    n = len(boxes)
    if n <= 1:
        return list(range(n))
    work = [(1.0 - b[2], b[1], 1.0 - b[0], b[3]) for b in boxes] if rtl else boxes

    def _rec(idxs: list[int], depth: int = 0) -> list[int]:
        if len(idxs) <= 1 or depth > 45:
            return idxs
        y_cuts = _ro_find_all_cuts(idxs, work, axis=1, min_gap=-0.001, allow_overlap_tol=0.0)
        x_cuts = _ro_find_all_cuts(idxs, work, axis=0, min_gap=0.004, allow_overlap_tol=0.0)
        if not x_cuts:
            x_cuts = _ro_find_all_cuts(idxs, work, axis=0, min_gap=0.0, allow_overlap_tol=0.004)
        if y_cuts and not x_cuts:
            by = max(y_cuts, key=lambda c: c[0])
            return _rec(by[1], depth + 1) + _rec(by[2], depth + 1)
        if x_cuts and not y_cuts:
            bx = max(x_cuts, key=lambda c: c[0])
            return _rec(bx[1], depth + 1) + _rec(bx[2], depth + 1)
        if x_cuts and y_cuts:
            bx = max(x_cuts, key=lambda c: c[0])
            by = max(y_cuts, key=lambda c: c[0])
            ld = _ro_vertical_stack_levels(bx[1], work)
            rd = _ro_vertical_stack_levels(bx[2], work)
            if (ld >= 2 and rd >= 2) or (max(ld, rd) >= 3 and min(ld, rd) >= 1):
                if by[0] > max(0.055, 3.0 * bx[0]):
                    return _rec(by[1], depth + 1) + _rec(by[2], depth + 1)
                return _rec(bx[1], depth + 1) + _rec(bx[2], depth + 1)
            return _rec(by[1], depth + 1) + _rec(by[2], depth + 1)
        y_soft = _ro_find_best_cut(idxs, work, axis=1, min_gap=-0.005, allow_overlap_tol=0.005)
        if y_soft is not None:
            return _rec(y_soft[1], depth + 1) + _rec(y_soft[2], depth + 1)
        x_soft = _ro_find_best_cut(idxs, work, axis=0, min_gap=-0.005, allow_overlap_tol=0.008)
        if x_soft is not None:
            return _rec(x_soft[1], depth + 1) + _rec(x_soft[2], depth + 1)
        return sorted(idxs, key=lambda i: (work[i][1], work[i][0]))

    return _rec(list(range(n)), 0)


def _ro_decode_xycut_row_first(
    boxes: Sequence[tuple[float, float, float, float]],
    *,
    rtl: bool = False,
) -> list[int]:
    n = len(boxes)
    if n <= 1:
        return list(range(n))
    work = [(1.0 - b[2], b[1], 1.0 - b[0], b[3]) for b in boxes] if rtl else boxes

    def _rec(idxs: list[int], depth: int = 0) -> list[int]:
        if len(idxs) <= 1 or depth > 45:
            return idxs
        cy = _ro_find_best_cut(idxs, work, axis=1, min_gap=-0.002, allow_overlap_tol=0.0)
        if cy is not None:
            return _rec(cy[1], depth + 1) + _rec(cy[2], depth + 1)
        cx = _ro_find_best_cut(idxs, work, axis=0, min_gap=-0.004, allow_overlap_tol=0.0)
        if cx is not None:
            return _rec(cx[1], depth + 1) + _rec(cx[2], depth + 1)
        return sorted(idxs, key=lambda i: (work[i][1], work[i][0]))

    return _rec(list(range(n)), 0)


def _ro_decode_xycut_d2ro_consensus(
    g_mat: np.ndarray,
    s_mat: np.ndarray,
    boxes: Sequence[tuple[float, float, float, float]],
    *,
    rtl: bool = False,
) -> list[int]:
    n = len(boxes)
    if n <= 1:
        return list(range(n))
    g_prob = _sigmoid(g_mat.astype(np.float64))

    def _ag(a: list[int], b: list[int]) -> float:
        return float(np.mean(g_prob[np.ix_(a, b)]))

    def _ox(left: list[int], right: list[int]) -> tuple[list[int], list[int]]:
        return (right, left) if rtl else (left, right)

    def _best_cut(cuts: list[tuple[float, list[int], list[int]]], is_x: bool) -> tuple[float, list[int], list[int], float]:
        best = (0.0, cuts[0][1], cuts[0][2], 0.5)
        best_sc = -1e9
        for gap, a0, b0 in cuts:
            a, b = _ox(a0, b0) if is_x else (a0, b0)
            ag = _ag(a, b)
            sc = ag + 0.8 * min(max(gap, 0.0), 0.06)
            if sc > best_sc:
                best_sc = sc
                best = (gap, a, b, ag)
        return best

    def _peel_edge(idxs: list[int]) -> tuple[list[int], list[int]] | None:
        if len(idxs) < 4 or rtl:
            return None
        by_y0 = sorted(idxs, key=lambda i: (boxes[i][1], boxes[i][3]))
        by_y1 = sorted(idxs, key=lambda i: (boxes[i][3], boxes[i][1]), reverse=True)
        reg_w = max(1e-6, max(boxes[i][2] for i in idxs) - min(boxes[i][0] for i in idxs))
        for side, edge in (("bot", by_y1[0]), ("top", by_y0[0])):
            rem = [i for i in idxs if i != edge]
            if (boxes[edge][2] - boxes[edge][0]) <= 0.30 * reg_w:
                continue
            ok_pos = (
                boxes[edge][1] >= max(boxes[i][3] for i in rem) - 0.015
                if side == "bot"
                else boxes[edge][3] <= min(boxes[i][1] for i in rem) + 0.015
            )
            if not ok_pos:
                continue
            xc = _ro_find_all_cuts(rem, boxes, axis=0, min_gap=0.004, allow_overlap_tol=0.002)
            if xc:
                bx = max(xc, key=lambda c: c[0])
                if _ro_vertical_stack_levels(bx[1], boxes) >= 2 and _ro_vertical_stack_levels(bx[2], boxes) >= 2:
                    return (rem, [edge]) if side == "bot" else ([edge], rem)
        return None

    def _rec(idxs: list[int], depth: int = 0) -> list[int]:
        if len(idxs) <= 1 or depth > 50:
            return idxs
        y_cuts = _ro_find_all_cuts(idxs, boxes, axis=1, min_gap=-0.001, allow_overlap_tol=0.0)
        x_cuts = _ro_find_all_cuts(idxs, boxes, axis=0, min_gap=0.003, allow_overlap_tol=0.0)
        if not x_cuts:
            x_cuts = _ro_find_all_cuts(idxs, boxes, axis=0, min_gap=0.0, allow_overlap_tol=0.004)
        if not x_cuts:
            peel = _peel_edge(idxs)
            if peel is not None:
                return _rec(peel[0], depth + 1) + _rec(peel[1], depth + 1)
        if y_cuts and not x_cuts:
            by = _best_cut(y_cuts, False)
            return _rec(by[1], depth + 1) + _rec(by[2], depth + 1)
        if x_cuts and not y_cuts:
            bx = _best_cut(x_cuts, True)
            return _rec(bx[1], depth + 1) + _rec(bx[2], depth + 1)
        if x_cuts and y_cuts:
            bx = _best_cut(x_cuts, True)
            by = _best_cut(y_cuts, False)
            gx, xa, xb, agx = bx
            gy, ya, yb, agy = by
            ld = _ro_vertical_stack_levels(xa, boxes)
            rd = _ro_vertical_stack_levels(xb, boxes)
            is_multi_col = (ld >= 2 and rd >= 2) or (max(ld, rd) >= 3 and min(ld, rd) >= 1)
            med_h = float(np.median([boxes[i][3] - boxes[i][1] for i in idxs]))
            if len(y_cuts) >= 10 and len(y_cuts) >= 0.65 * max(ld, rd) and med_h <= 0.028:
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

        xs = _ro_find_best_cut(idxs, boxes, axis=0, min_gap=-0.008, allow_overlap_tol=0.012)
        ys = _ro_find_best_cut(idxs, boxes, axis=1, min_gap=-0.008, allow_overlap_tol=0.008)
        if xs is not None and ys is not None:
            xa, xb = _ox(xs[1], xs[2])
            if _ag(xa, xb) >= _ag(ys[1], ys[2]) - 0.02:
                return _rec(xa, depth + 1) + _rec(xb, depth + 1)
            return _rec(ys[1], depth + 1) + _rec(ys[2], depth + 1)
        if xs is not None:
            xa, xb = _ox(xs[1], xs[2])
            return _rec(xa, depth + 1) + _rec(xb, depth + 1)
        if ys is not None:
            return _rec(ys[1], depth + 1) + _rec(ys[2], depth + 1)

        tie = [(boxes[i][1], -boxes[i][0] if rtl else boxes[i][0], k) for k, i in enumerate(idxs)]
        local = _ro_decode_d2ro_chains_fast(
            g_mat[np.ix_(idxs, idxs)], s_mat[np.ix_(idxs, idxs)], tie, succ_logit_thresh=3.0
        )
        return [idxs[k] for k in local]

    return _rec(list(range(n)), 0)


def _ro_decode_chain_component_geo(
    g_mat: np.ndarray,
    s_mat: np.ndarray,
    boxes: Sequence[tuple[float, float, float, float]],
    *,
    succ_logit_thresh: float = 0.5,
    rtl: bool = False,
) -> list[int]:
    """Order acyclic 1-hop D2RO successor chains with size-weighted geo-regularized Kemeny Or-opt."""
    n = len(boxes)
    if n <= 1:
        return list(range(n))
    g_prob = _sigmoid(g_mat.astype(np.float64))
    comps = _extract_d2ro_chain_components(g_mat, s_mat, succ_logit_thresh=succ_logit_thresh)
    m = len(comps)
    if m == 1:
        return comps[0]

    pen_mat = _ro_build_pair_penalty_matrix(
        boxes,
        rtl=rtl,
        lam_vert_inv=1.5,
        lam_same_row_rtl=0.8,
        lam_col_backjump=0.35,
    )
    net_node = g_prob - pen_mat

    comp_ind = np.zeros((m, n), dtype=np.float64)
    sizes = np.empty(m, dtype=np.float64)
    for a, ca in enumerate(comps):
        comp_ind[a, ca] = 1.0
        sizes[a] = float(len(ca))
    w_pair = (comp_ind @ net_node) @ comp_ind.T
    np.fill_diagonal(w_pair, 0.0)

    c_sc = w_pair.sum(axis=1) / np.maximum(1.0, sizes * (float(n) - sizes))
    c_ord = sorted(
        range(m),
        key=lambda c: (-float(c_sc[c]), boxes[comps[c][0]][1], -boxes[comps[c][0]][0] if rtl else boxes[comps[c][0]][0]),
    )

    if m >= 3:
        adv = w_pair - w_pair.T
        pref = np.empty(m, dtype=np.float64)
        for _ in range(10):
            chg = False
            for k in range(m):
                elem = c_ord[k]
                rem = c_ord[:k] + c_ord[k + 1 :]
                g_bef = adv[elem, rem]
                pref[0] = 0.0
                np.cumsum(g_bef, out=pref[1:])
                scores_p = float(pref[-1]) - 2.0 * pref
                best_p = int(np.argmax(scores_p))
                if float(scores_p[best_p]) > float(scores_p[k]) + 1e-6:
                    c_ord = rem[:best_p] + [elem] + rem[best_p:]
                    chg = True
            if not chg:
                break

    final: list[int] = []
    for c in c_ord:
        final.extend(comps[c])
    return final


def _ro_decode_d2ro_chains_fast(
    g_mat: np.ndarray,
    s_mat: np.ndarray,
    tie_keys: Sequence[tuple[float, float, int]],
    succ_logit_thresh: float = 3.0,
) -> list[int]:
    """Vectorized exact D2RO dual-relation decoder (bit-equivalent to ``decode_d2ro_order``)."""
    n = int(g_mat.shape[0])
    if n <= 1:
        return list(range(n))
    g_prob = _sigmoid(g_mat.astype(np.float64))
    components = _extract_d2ro_chain_components(g_mat, s_mat, succ_logit_thresh=succ_logit_thresh)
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
    final: list[int] = []
    for c in comp_order:
        final.extend(components[c])
    return final


def _ro_graph_v3_geom_relations(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute vectorized same-column vertical dominance `vert_dom` and containment `ioa_j_in_i`."""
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


def _ro_graph_v3_upright_agree(g_anti: np.ndarray, vert_dom: np.ndarray) -> float:
    tot = int(vert_dom.sum())
    return 1.0 if tot < 3 else float(int((vert_dom & (g_anti > 0.0)).sum())) / float(tot)


def _ro_graph_v3_kemeny_insert(interior_order: list[int], containers: list[int], W: np.ndarray) -> list[int]:
    ord_list = list(interior_order)
    for c in containers:
        if not ord_list:
            ord_list.append(c)
            continue
        rem = np.asarray(ord_list, dtype=np.int64)
        pref = np.empty(len(ord_list) + 1, dtype=np.float64)
        pref[0] = 0.0
        np.cumsum(W[c, rem], out=pref[1:])
        ord_list.insert(int(np.argmax(pref[-1] - 2.0 * pref)), c)
    return ord_list


def _ro_decode_xycut_d2ro_consensus_fast(
    g_mat: np.ndarray,
    s_mat: np.ndarray,
    boxes: Sequence[tuple[float, float, float, float]],
    *,
    g_prob: np.ndarray | None = None,
    rtl: bool = False,
) -> list[int]:
    """Exact-equivalent O(M^2) incremental cut-flux + pure-Python small-M consensus XY-Cut."""
    n = len(boxes)
    if n <= 1:
        return list(range(n))
    gp = _sigmoid(g_mat.astype(np.float64)) if g_prob is None else g_prob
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
            if is_x and rtl:
                a, b = ord_ids[k + 1 :], ord_ids[: k + 1]
            else:
                a, b = ord_ids[: k + 1], ord_ids[k + 1 :]
            if m <= 12:
                s_val = 0.0
                for i in a:
                    row = gp_list[i]
                    for j in b:
                        s_val += row[j]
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
                add_r = 0.0
                for j in range(k + 1, m):
                    add_r += row_k[ord_ids[j]]
                sub_c = 0.0
                for i in range(k):
                    sub_c += gp_list[ord_ids[i]][ik]
                cur += add_r - sub_c
                flux[k] = cur
            best_sc = -1e18
            best_k = 0
            best_gap = 0.0
            best_ag = 0.5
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

    def _vlev(idxs: list[int]) -> int:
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
            if bx is not None and _vlev(bx[1]) >= 2 and _vlev(bx[2]) >= 2:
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
        bx, nx = _cuts_best(idxs, 0, 0.003, 0.0, True)
        if bx is None:
            bx, nx = _cuts_best(idxs, 0, 0.0, 0.004, True)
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
            ld, rd = _vlev(xa), _vlev(xb)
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
        local = _ro_decode_d2ro_chains_fast(
            g_mat[np.ix_(idxs, idxs)], s_mat[np.ix_(idxs, idxs)], tie, succ_logit_thresh=3.0
        )
        return [idxs[k] for k in local]

    return _rec(list(range(n)), 0)


def _ro_extract_corroborated_gutter_and_band_prior(
    boxes: Sequence[tuple[float, float, float, float]],
    g_prob_raw: np.ndarray,
    ioa_j_in_i: np.ndarray,
    *,
    rtl: bool = False,
    min_lr_agree: float = 0.85,
    min_lr_minrow: float = 0.65,
    macro_y_min: float = 0.10,
    macro_y_ratio: float = 3.0,
    min_xgap: float = 0.006,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure 1D interval geometry + neural cross-cut corroboration returning `(Gy, Gx)`."""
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

    def _vlev(idxs: list[int]) -> int:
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

    def _rec(idxs: list[int], depth: int = 0) -> None:
        if len(idxs) < 4 or depth > 14:
            return
        yc = _cuts(idxs, 1, -0.001)
        xc = _cuts(idxs, 0, min_xgap)
        if not xc and not yc:
            rx0 = min(bx0[i] for i in idxs)
            ry0 = min(by0[i] for i in idxs)
            rx1 = max(bx1[i] for i in idxs)
            ry1 = max(by1[i] for i in idxs)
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
            if gy >= max(macro_y_min, macro_y_ratio * gx):
                xa_s, xb_s = set(xa), set(xb)
                cross_gutter = (
                    any(i in xa_s for i in ya)
                    and any(i in xb_s for i in ya)
                    and any(i in xa_s for i in yb)
                    and any(i in xb_s for i in yb)
                )
                if cross_gutter:
                    ia_y, ib_y = np.asarray(ya, dtype=np.int64), np.asarray(yb, dtype=np.int64)
                    Gy[np.ix_(ia_y, ib_y)] = 1.0
                    Gy[np.ix_(ib_y, ia_y)] = -1.0
                    _rec(ya, depth + 1)
                    _rec(yb, depth + 1)
                    return
            hs = sorted(by1[i] - by0[i] for i in idxs)
            ld, rd = _vlev(xa), _vlev(xb)
            if len(yc) >= 10 and len(yc) >= 0.65 * max(ld, rd) and hs[len(hs) // 2] <= 0.028:
                return
        if xc:
            best_x = None
            for _gx, xa, xb in sorted(xc, key=lambda c: -c[0]):
                ld, rd = _vlev(xa), _vlev(xb)
                if ld >= 2 and rd >= 2:
                    ia, ib = np.asarray(xa, dtype=np.int64), np.asarray(xb, dtype=np.int64)
                    sub_p = g_prob_raw[ia][:, ib]
                    if float(sub_p.mean()) >= min_lr_agree:
                        if min_lr_minrow <= 0.0 or (
                            float(sub_p.mean(axis=1).min()) >= min_lr_minrow
                            and float(sub_p.mean(axis=0).min()) >= min_lr_minrow
                        ):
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


def _ro_decode_chain_comp_kemeny_bswap(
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
    comps = _extract_d2ro_chain_components(g_anti, s_mat, succ_logit_thresh=succ_logit_thresh)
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


def decode_uzhi_d2ro_graph_v3(
    g_mat: np.ndarray,
    s_mat: np.ndarray,
    boxes_norm: Sequence[tuple[float, float, float, float]],
    *,
    succ_logit_thresh: float = 0.5,
    g_temp: float = 3.0,
    lam_v: float = 2.0,
    lam_sr: float = 0.8,
    lam_c: float = 0.60,
    beta_s: float = 0.20,
    lam_gx: float = 0.75,
    lam_gy: float = 0.75,
    min_lr_agree: float = 0.85,
    min_lr_minrow: float = 0.65,
    macro_y_min: float = 0.10,
    macro_y_ratio: float = 3.0,
) -> list[int]:
    """Wave-2 Graph-Theoretic Column-Aware Global D2RO Decoder (`graph_v3`)."""
    n = len(boxes_norm)
    if n <= 1:
        return list(range(n))

    arr = np.asarray(boxes_norm, dtype=np.float64)
    g_f = g_mat.astype(np.float64)
    g_anti = 0.5 * (g_f - g_f.T)
    s = s_mat.astype(np.float64)
    g_prob_raw = _sigmoid(g_anti)
    g_prob = _sigmoid(g_anti / g_temp) if g_temp != 1.0 else g_prob_raw
    s_prob = _sigmoid(s)
    rtl = _ro_detect_rtl_vertical_page(boxes_norm, g_prob_raw)
    vert_dom, ioa_j_in_i = _ro_graph_v3_geom_relations(arr)

    tie = [(boxes_norm[i][1], -boxes_norm[i][0] if rtl else boxes_norm[i][0], i) for i in range(n)]
    o_d2 = _ro_decode_d2ro_chains_fast(g_anti, s, tie, succ_logit_thresh=succ_logit_thresh)

    if _ro_graph_v3_upright_agree(g_anti, vert_dom) < 0.45:
        return o_d2

    pen = _ro_build_pair_penalty_matrix(
        boxes_norm, rtl=rtl, lam_vert_inv=lam_v, lam_same_row_rtl=lam_sr, lam_col_backjump=lam_c
    )
    iu = np.triu_indices(n, k=1)
    tot = float(n * (n - 1) // 2)
    idx_d2 = np.asarray(o_d2, dtype=np.int64)

    Gy, Gx = _ro_extract_corroborated_gutter_and_band_prior(
        boxes_norm,
        g_prob_raw,
        ioa_j_in_i,
        rtl=rtl,
        min_lr_agree=min_lr_agree,
        min_lr_minrow=min_lr_minrow,
        macro_y_min=macro_y_min,
        macro_y_ratio=macro_y_ratio,
    )

    if (
        float(pen[idx_d2][:, idx_d2][iu].sum()) <= 1e-9
        and float(g_prob_raw[idx_d2][:, idx_d2][iu].mean()) >= 0.95
        and (lam_gy <= 0.0 or float((Gy[idx_d2][:, idx_d2][iu] < 0.0).sum()) == 0.0)
        and (lam_gx <= 0.0 or float((Gx[idx_d2][:, idx_d2][iu] < 0.0).sum()) == 0.0)
    ):
        return o_d2

    net = g_prob - pen
    pen_ch = _ro_build_pair_penalty_matrix(
        boxes_norm, rtl=rtl, lam_vert_inv=1.5, lam_same_row_rtl=0.8, lam_col_backjump=0.35
    )
    net_ch = g_prob - pen_ch
    if lam_gy > 0.0:
        net = net + 0.5 * lam_gy * Gy
        net_ch = net_ch + 0.5 * lam_gy * Gy
    if lam_gx > 0.0:
        net = net + 0.5 * lam_gx * Gx
        net_ch = net_ch + 0.5 * lam_gx * Gx

    cands: list[list[int]] = [
        o_d2,
        _ro_decode_chain_comp_kemeny_bswap(g_anti, s, boxes_norm, net_ch, rtl=rtl, succ_logit_thresh=succ_logit_thresh),
        _ro_decode_xycut_d2ro_consensus_fast(g_anti, s, boxes_norm, g_prob=g_prob_raw, rtl=rtl),
        _ro_decode_xycut_col_aware(boxes_norm, rtl=rtl),
    ]

    rx0, ry0 = float(arr[:, 0].min()), float(arr[:, 1].min())
    rx1, ry1 = float(arr[:, 2].max()), float(arr[:, 3].max())
    r_area = max(1e-6, (rx1 - rx0) * (ry1 - ry0))
    areas = (arr[:, 2] - arr[:, 0]) * (arr[:, 3] - arr[:, 1])
    n_ch = (ioa_j_in_i >= 0.85).sum(axis=1)
    conts = [i for i in range(n) if int(n_ch[i]) >= 4 and float(areas[i]) >= 0.50 * r_area]
    if conts and len(conts) < n - 2:
        cset = set(conts)
        rem = [i for i in range(n) if i not in cset]
        o_rem = _ro_decode_xycut_col_aware([boxes_norm[i] for i in rem], rtl=rtl)
        cands.append(_ro_graph_v3_kemeny_insert([rem[k] for k in o_rem], conts, 2.0 * g_prob - 1.0))

    if not rtl:
        yc = _ro_find_all_cuts(list(range(n)), boxes_norm, axis=1, min_gap=-0.001, allow_overlap_tol=0.0)
        if len(yc) >= 12 and float(np.median(arr[:, 3] - arr[:, 1])) <= 0.028:
            cands.append(_ro_decode_xycut_row_first(boxes_norm, rtl=False))

    best_ord = cands[0]
    best_sc = -1e18
    for c in cands:
        idx = np.asarray(c, dtype=np.int64)
        sc = float(net[idx][:, idx][iu].sum() / tot)
        if beta_s > 0.0:
            sc += beta_s * float(s_prob[idx[:-1], idx[1:]].mean())
        if sc > best_sc:
            best_sc = sc
            best_ord = c
    return best_ord


def decode_uzhi_d2ro_v56_map(
    g_mat: np.ndarray,
    s_mat: np.ndarray,
    boxes_norm: Sequence[tuple[float, float, float, float]],
    *,
    succ_logit_thresh: float | None = None,
    profile: str | None = None,
    labels: Sequence[str] | None = None,
    roll_deg: float | None = None,
    deform_norm: np.ndarray | Sequence[float] | None = None,
    separate_chrome: bool = False,
) -> list[int]:
    """Decode Uzhi-Layout D2RO reading order via Graph-D2RO v3, D2RO-v3, or BCE-calibrated MAP + XY-Cut.

    Default (when ``profile=None`` and ``UZHI_LAYOUT_RO_DECODER`` is unset) resolves to
    ``"graph_v3"`` (:func:`decode_uzhi_d2ro_graph_v3`). Setting ``profile="d2ro_v3"`` or
    ``UZHI_LAYOUT_RO_DECODER=d2ro_v3`` dispatches to :func:`uzhi_ocr_luma.d2ro_v3.decode_d2ro_v3`
    (zero-dependency pure-NumPy Pillar-2 reading-order decoder with margin-calibrated legalized
    chains, band-first XY-Cut, scale-aware MAP selection, and certified roll guard).
    Legacy ``profile="v56v2_map_t05"``, ``"safe"``, and ``"aggressive_multicol"`` remain 100%
    supported and backward-compatible.
    """
    n = len(boxes_norm)
    if n <= 1:
        return list(range(n))

    prof = resolve_uzhi_ro_profile(profile)
    if prof in ("d2ro_v3", "decode_d2ro_v3"):
        from uzhi_ocr_luma.d2ro_v3 import decode_d2ro_v3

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
    if prof == "graph_v3":
        eff_succ_t = 0.5 if succ_logit_thresh is None else float(succ_logit_thresh)
        return decode_uzhi_d2ro_graph_v3(g_mat, s_mat, boxes_norm, succ_logit_thresh=eff_succ_t)
    is_v56v2 = prof == "v56v2_map_t05"
    if is_v56v2:
        eff_succ_t = 0.5 if succ_logit_thresh is None else float(succ_logit_thresh)
        lam_v, lam_c, lam_sr, lam_s = 2.0, 0.60, 0.8, 0.20
    elif prof in ("aggressive_multicol", "aggressive"):
        eff_succ_t = 3.0 if succ_logit_thresh is None else float(succ_logit_thresh)
        lam_v, lam_c, lam_sr, lam_s = 4.0, 1.20, 1.2, 0.0
    else:
        eff_succ_t = 3.0 if succ_logit_thresh is None else float(succ_logit_thresh)
        lam_v, lam_c, lam_sr, lam_s = 1.5, 0.35, 0.8, 0.0

    g_prob = _sigmoid(g_mat.astype(np.float64))
    s_prob = _sigmoid(s_mat.astype(np.float64)) if lam_s > 0.0 else None
    rtl = _ro_detect_rtl_vertical_page(boxes_norm, g_prob)
    tie_keys = [(boxes_norm[i][1], -boxes_norm[i][0] if rtl else boxes_norm[i][0], i) for i in range(n)]

    candidates: list[list[int]] = [
        _ro_decode_d2ro_chains_fast(g_mat, s_mat, tie_keys, succ_logit_thresh=eff_succ_t),
    ]
    if is_v56v2:
        candidates.append(
            _ro_decode_chain_component_geo(
                g_mat,
                s_mat,
                boxes_norm,
                succ_logit_thresh=eff_succ_t,
                rtl=rtl,
            )
        )
    candidates.append(_ro_decode_xycut_d2ro_consensus(g_mat, s_mat, boxes_norm, rtl=rtl))
    candidates.append(_ro_decode_xycut_col_aware(boxes_norm, rtl=rtl))
    if not rtl:
        y_cuts = _ro_find_all_cuts(list(range(n)), boxes_norm, axis=1, min_gap=-0.001, allow_overlap_tol=0.0)
        med_h = float(np.median([b[3] - b[1] for b in boxes_norm]))
        if len(y_cuts) >= 12 and med_h <= 0.028:
            candidates.append(_ro_decode_xycut_row_first(boxes_norm, rtl=False))

    net_mat = g_prob - _ro_build_pair_penalty_matrix(
        boxes_norm,
        rtl=rtl,
        lam_vert_inv=lam_v,
        lam_same_row_rtl=lam_sr,
        lam_col_backjump=lam_c,
    )
    tot = n * (n - 1) // 2
    iu = np.triu_indices(n, k=1)
    best_ord = candidates[0]
    best_sc = -1e9
    for cand_ord in candidates:
        idx = np.asarray(cand_ord, dtype=np.int64)
        sc = float(net_mat[np.ix_(idx, idx)][iu].sum() / tot)
        if lam_s > 0.0 and s_prob is not None:
            sc += lam_s * float(s_prob[idx[:-1], idx[1:]].mean())
        if sc > best_sc:
            best_sc = sc
            best_ord = cand_ord
    return best_ord


def decode_uzhi_d2ro_order(
    g_mat: np.ndarray,
    s_mat: np.ndarray,
    tie_keys: Sequence[tuple[float, float, int]],
    *,
    succ_logit_thresh: float | None = None,
    boxes_norm: Sequence[tuple[float, float, float, float]] | None = None,
    ro_profile: str = "legacy",
    labels: Sequence[str] | None = None,
    roll_deg: float | None = None,
    deform_norm: np.ndarray | Sequence[float] | None = None,
    separate_chrome: bool = False,
) -> list[int]:
    """Decode neural D2RO reading order via connected-component chains or MAP/D2RO-v3 consensus.

    By default (``ro_profile="legacy"`` / ``boxes_norm=None``), preserves exact backwards-compatible
    ``pp_doclayout_v4.decode_d2ro_order`` behavior with ``succ_logit_thresh=3.0``. When
    ``boxes_norm`` is provided with ``ro_profile="d2ro_v3"``, ``"graph_v3"``, ``"v56v2_map_t05"``,
    ``"safe"``, ``"aggressive_multicol"``, or ``"auto"`` (honoring ``UZHI_LAYOUT_RO_DECODER``),
    dispatches to :func:`decode_uzhi_d2ro_v56_map`.
    """
    prof = (ro_profile or "legacy").strip().lower()
    if prof == "auto":
        prof = resolve_uzhi_ro_profile(None)
    if boxes_norm is not None and prof != "legacy":
        return decode_uzhi_d2ro_v56_map(
            g_mat,
            s_mat,
            boxes_norm,
            succ_logit_thresh=succ_logit_thresh,
            profile=prof,
            labels=labels,
            roll_deg=roll_deg,
            deform_norm=deform_norm,
            separate_chrome=separate_chrome,
        )
    eff_thr = 3.0 if succ_logit_thresh is None else float(succ_logit_thresh)
    return decode_d2ro_order(g_mat, s_mat, tie_keys, succ_logit_thresh=eff_thr)


def _normalize_uzhi_roll_and_quadrant(raw_roll: float) -> tuple[float, float]:
    """Normalize Uzhi-Layout roll_deg and recover v2.0 fused 4-quadrant orientation.

    - Small-angle / upright pages (``|raw_roll| <= 44.0``): preserved verbatim with
      ``quadrant_prob = 0.0`` (bit-identical to v1 behavior).
    - Uzhi-Layout v2.0 fused 4-quadrant pages (``|raw_roll| >= 65.0`` within ``±25°``
      of ``±90°`` or ``±180°``): preserve exact 4-quadrant angle + residual skew
      (``+90°+r``, ``+180°+r``, or ``-90°+r``) with ``quadrant_prob = 0.95``.
    - Ambiguous mid-band angles (``44.0 < |raw_roll| < 65.0``) or excessive residuals:
      safely zeroed to ``(0.0, 0.0)`` (or folded if within ``±35°`` of ``0°/360°``).
    """
    if abs(raw_roll) <= 44.0:
        return raw_roll, 0.0
    if abs(raw_roll) >= 65.0:
        q_snap = round(raw_roll / 90.0) * 90.0
        residual = raw_roll - q_snap
        q_mod = int(round(q_snap)) % 360
        if q_mod in (90, 180, 270) and abs(residual) <= 25.0:
            base = 90.0 if q_mod == 90 else (180.0 if q_mod == 180 else -90.0)
            return base + residual, 0.95
        if q_mod == 0 and abs(residual) <= 35.0:
            return residual, 0.0
    return 0.0, 0.0


def _normalize_uzhi_roll_deg(raw_roll: float) -> float:
    """Return normalized roll_deg (preserving small angles and v2.0 fused 4-quadrant angles)."""
    return _normalize_uzhi_roll_and_quadrant(raw_roll)[0]


def _compute_highpass_ink_map(image: Image.Image, max_edge: int = 720) -> np.ndarray:
    """Extract normalized binary high-pass dark ink map invariant to lighting and margins."""
    gray_im = image.convert("L")
    try:
        w, h = gray_im.size
        scale = min(1.0, float(max_edge) / float(max(1, w, h)))
        if scale < 1.0:
            nw, nh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
            rs_im = gray_im.resize((nw, nh), Image.Resampling.BILINEAR)
            try:
                gray = np.asarray(rs_im, dtype=np.uint8)
            finally:
                rs_im.close()
        else:
            gray = np.asarray(gray_im, dtype=np.uint8)
    finally:
        gray_im.close()

    if cv2 is not None:
        blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=9.0).astype(np.float32)
    else:
        blur_im = Image.fromarray(gray, mode="L").filter(ImageFilter.GaussianBlur(radius=6.0))
        try:
            blur = np.asarray(blur_im, dtype=np.float32)
        finally:
            blur_im.close()

    diff = np.clip(blur - gray.astype(np.float32), 0.0, 255.0)
    thr = max(12.0, float(np.percentile(diff, 90)) * 0.45)
    ink = (diff > thr).astype(np.float32)
    hh, ww = ink.shape
    my, mx = max(2, int(hh * 0.03)), max(2, int(ww * 0.03))
    ink[:my, :] = 0.0
    ink[-my:, :] = 0.0
    ink[:, :mx] = 0.0
    ink[:, -mx:] = 0.0
    return ink


def _projection_sharpness(ink: np.ndarray, angle_deg: float) -> float:
    """Sum of mean squared finite differences of horizontal and vertical ink projections."""
    if abs(angle_deg) < 1e-4:
        rot = ink
    elif cv2 is not None:
        hh, ww = ink.shape
        mat = cv2.getRotationMatrix2D((ww * 0.5, hh * 0.5), -angle_deg, 1.0)
        rot = cv2.warpAffine(ink, mat, (ww, hh), flags=cv2.INTER_LINEAR, borderValue=0.0)
    else:
        im_u8 = Image.fromarray((ink * 255.0).astype(np.uint8), mode="L")
        try:
            rot_im = im_u8.rotate(-angle_deg, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0)
            try:
                rot = np.asarray(rot_im, dtype=np.float32) / 255.0
            finally:
                rot_im.close()
        finally:
            im_u8.close()
    rs = rot.sum(axis=1)
    cs = rot.sum(axis=0)
    return float(np.mean(np.diff(rs) ** 2) + np.mean(np.diff(cs) ** 2))


def should_apply_fine_deskew(
    image: Image.Image,
    pred_roll_deg: float,
    *,
    min_deg: float = 2.5,
    max_deg: float = 25.0,
    min_energy_ratio: float = 0.88,
    max_edge: int = 720,
) -> tuple[bool, str, dict[str, float]]:
    """Projection-profile fine-deskew gate (``min_deg <= |roll| <= max_deg``).

    Prevents false-positive fine rotations on upright digital pages (e.g. dense grids
    or 90°-rotated academic tables where ``0°`` horizontal/vertical line energy sharply
    dominates rotated projections), while preserving genuinely skewed scans where
    deskewing aligns text lines and borders.
    """
    r = float(pred_roll_deg)
    ar = abs(r)
    if ar < min_deg or ar > max_deg:
        return True, "outside_fine_band", {"pred_roll": round(r, 2)}

    ink = _compute_highpass_ink_map(image, max_edge=max_edge)
    ink_px = float(ink.sum())
    if ink_px < 80.0:
        return True, "sparse_ink_passthrough", {"pred_roll": round(r, 2), "ink_px": ink_px}

    e0 = _projection_sharpness(ink, 0.0)
    if e0 <= 1e-6:
        return True, "flat_proj_passthrough", {"pred_roll": round(r, 2)}

    sign = 1.0 if r >= 0.0 else -1.0
    probe_angles = sorted(
        {
            round(r, 2),
            round(0.75 * r, 2),
            round(0.50 * r, 2),
            round(r - 1.5 * sign, 2),
            round(r + 1.5 * sign, 2),
        }
    )
    probe_angles = [a for a in probe_angles if abs(a) >= 1.25]
    best_a = r
    best_e = -1.0
    e_exact = 0.0
    for a in probe_angles:
        ea = _projection_sharpness(ink, a)
        if abs(a - round(r, 2)) < 1e-3:
            e_exact = ea
        if ea > best_e:
            best_e = ea
            best_a = a

    ratio_best = best_e / e0
    ratio_exact = e_exact / e0
    meta = {
        "pred_roll": round(r, 2),
        "best_probe_ang": round(best_a, 2),
        "ratio_exact_vs_0": round(ratio_exact, 4),
        "ratio_best_vs_0": round(ratio_best, 4),
    }
    if ratio_best >= min_energy_ratio:
        return True, "physics_confirmed_skew", meta
    return False, "veto_upright_projection_peak", meta


def trim_table_box_side_overshoot(
    image: Image.Image,
    bbox_norm: tuple[float, float, float, float],
    *,
    min_box_width_ratio: float = 0.45,
    min_gutter_ratio: float = 0.020,
    min_gutter_px: int = 12,
    min_body_width_ratio: float = 0.55,
    min_body_rules: int = 2,
    min_body_vspan: float = 0.70,
    max_strip_vspan: float = 0.48,
    max_strip_bot: float = 0.60,
    pad_px: int = 4,
) -> tuple[tuple[float, float, float, float], dict[str, Any] | None]:
    """Trim unruled side-caption / margin overshoot outside a ruled table's horizontal rules.

    Physics invariant: In a ruled/booktabs table, top & bottom horizontal rules span all
    columns of the table, so no internal column gap can be ink-free over the full box height.
    A full-height ink-free vertical gutter separating a top-aligned unruled side strip (e.g.
    a side-mounted journal table caption or blank margin) from a multi-rule full-height table
    body proves the detector box overshot beyond the ruled table boundary.
    """
    w, h = image.size
    if w < 100 or h < 100:
        return bbox_norm, None
    x0, y0, x1, y1 = (float(bbox_norm[0]), float(bbox_norm[1]), float(bbox_norm[2]), float(bbox_norm[3]))
    px0 = max(0, int(round(x0 * w)))
    py0 = max(0, int(round(y0 * h)))
    px1 = min(w, int(round(x1 * w)))
    py1 = min(h, int(round(y1 * h)))
    cw, ch = px1 - px0, py1 - py0
    is_wide_horiz = (cw / float(w)) >= min_box_width_ratio
    is_tall_rot = ch >= 200 and (ch / float(max(1, cw))) >= 1.50 and (ch / float(h)) >= 0.45
    if cw < 120 or ch < 40 or (not is_wide_horiz and not is_tall_rot):
        return bbox_norm, None

    gray_im = image.convert("L")
    try:
        crop_im = gray_im.crop((px0, py0, px1, py1))
        try:
            gray = np.asarray(crop_im, dtype=np.uint8)
        finally:
            crop_im.close()
    finally:
        gray_im.close()

    bg = float(np.percentile(gray, 85))
    thr = min(215.0, max(120.0, bg - 38.0))
    ink = gray < thr
    empty = ink.sum(axis=0) <= 1
    min_gut = max(int(min_gutter_px), int(round(min_gutter_ratio * cw)))

    runs: list[tuple[int, int]] = []
    in_r = False
    rs = 0
    for c in range(cw):
        if empty[c] and not in_r:
            in_r = True
            rs = c
        elif not empty[c] and in_r:
            in_r = False
            if c - rs >= min_gut:
                runs.append((rs, c))
    if in_r and cw - rs >= min_gut:
        runs.append((rs, cw))
    if not runs:
        return bbox_norm, None

    def _region_stats(sub: np.ndarray) -> tuple[float, float, int]:
        sh, sw = sub.shape
        if sw < 16 or sh < 10:
            return 0.0, 0.0, 0
        rows_any = np.where(sub.any(axis=1))[0]
        if len(rows_any) == 0:
            return 0.0, 0.0, 0
        bot_r = float(rows_any[-1] + 1) / float(sh)
        span_r = float(rows_any[-1] - rows_any[0] + 1) / float(sh)
        rule_rows = sub.sum(axis=1) >= int(0.75 * sw)
        n_rules = 0
        in_band = False
        for v in rule_rows:
            if v and not in_band:
                in_band = True
                n_rules += 1
            elif not v and in_band:
                in_band = False
        return span_r, bot_r, n_rules

    # Check left side-caption / blank-margin overshoot (horizontal-ruled tables)
    if is_wide_horiz:
        for rs, re_ in runs:
            if 0.08 * cw <= rs and re_ <= 0.40 * cw:
                l_span, l_bot, l_rules = _region_stats(ink[:, :rs])
                r_span, _, r_rules = _region_stats(ink[:, re_:])
                r_w_frac = (cw - re_) / float(cw)
                if (
                    r_w_frac >= min_body_width_ratio
                    and r_rules >= min_body_rules
                    and r_span >= min_body_vspan
                    and l_rules == 0
                    and (l_span == 0.0 or (l_span <= max_strip_vspan and l_bot <= max_strip_bot))
                ):
                    new_px0 = max(px0, px0 + re_ - pad_px)
                    return (new_px0 / float(w), y0, x1, y1), {
                        "side": "left",
                        "old_x0": round(x0, 4),
                        "new_x0": round(new_px0 / float(w), 4),
                        "gut_px": int(re_ - rs),
                        "strip_vspan": round(l_span, 3),
                        "strip_bot": round(l_bot, 3),
                        "body_vspan": round(r_span, 3),
                        "body_rules": int(r_rules),
                    }

        # Symmetrically check right side-caption / blank-margin overshoot
        for rs, re_ in reversed(runs):
            if 0.60 * cw <= rs and re_ <= 0.92 * cw:
                l_span, _, l_rules = _region_stats(ink[:, :rs])
                r_span, r_bot, r_rules = _region_stats(ink[:, re_:])
                l_w_frac = rs / float(cw)
                if (
                    l_w_frac >= min_body_width_ratio
                    and l_rules >= min_body_rules
                    and l_span >= min_body_vspan
                    and r_rules == 0
                    and (r_span == 0.0 or (r_span <= max_strip_vspan and r_bot <= max_strip_bot))
                ):
                    new_px1 = min(px1, px0 + rs + pad_px)
                    return (x0, y0, new_px1 / float(w), y1), {
                        "side": "right",
                        "old_x1": round(x1, 4),
                        "new_x1": round(new_px1 / float(w), 4),
                        "gut_px": int(re_ - rs),
                        "strip_vspan": round(r_span, 3),
                        "strip_bot": round(r_bot, 3),
                        "body_vspan": round(l_span, 3),
                        "body_rules": int(l_rules),
                    }

    # Symmetric 90-deg rotated booktabs/vertical-ruled table side-caption overshoot trim
    if is_tall_rot:
        min_gut_rot = max(6, int(round(0.008 * cw)))
        rot_runs: list[tuple[int, int]] = []
        in_rr, rrs = False, 0
        for c in range(cw):
            if empty[c] and not in_rr:
                in_rr, rrs = True, c
            elif not empty[c] and in_rr:
                in_rr = False
                if c - rrs >= min_gut_rot:
                    rot_runs.append((rrs, c))
        if in_rr and cw - rrs >= min_gut_rot:
            rot_runs.append((rrs, cw))

        def _vrule_stats(sub: np.ndarray) -> tuple[float, int]:
            sh, sw = sub.shape
            if sw < 6 or sh < 40:
                return 0.0, 0
            rule_cols = sub.sum(axis=0) >= int(0.75 * sh)
            n_vr, in_b = 0, False
            for v in rule_cols:
                if v and not in_b:
                    in_b = True
                    n_vr += 1
                elif not v and in_b:
                    in_b = False
            rows_any = np.where(sub.any(axis=1))[0]
            vspan = float(rows_any[-1] - rows_any[0] + 1) / float(sh) if len(rows_any) else 0.0
            return vspan, n_vr

        for rs, re_ in rot_runs:
            if 0.02 * cw <= rs and re_ <= 0.22 * cw:
                _, l_vr = _vrule_stats(ink[:, :rs])
                r_vspan, r_vr = _vrule_stats(ink[:, re_:])
                r_w_frac = (cw - re_) / float(cw)
                edge_band = ink[:, re_ : min(cw, re_ + 8)]
                starts_with_vrule = bool((edge_band.sum(axis=0) >= int(0.75 * ch)).any())
                if r_w_frac >= 0.75 and r_vr >= 3 and r_vspan >= 0.70 and l_vr == 0 and starts_with_vrule:
                    new_px0 = max(px0, px0 + re_ - pad_px)
                    return (new_px0 / float(w), y0, x1, y1), {
                        "side": "left_rot90",
                        "old_x0": round(x0, 4),
                        "new_x0": round(new_px0 / float(w), 4),
                        "gut_px": int(re_ - rs),
                        "body_vspan": round(r_vspan, 3),
                        "body_vrules": int(r_vr),
                    }
        for rs, re_ in reversed(rot_runs):
            if 0.78 * cw <= rs and re_ <= 0.98 * cw:
                l_vspan, l_vr = _vrule_stats(ink[:, :rs])
                _, r_vr = _vrule_stats(ink[:, re_:])
                l_w_frac = rs / float(cw)
                edge_band = ink[:, max(0, rs - 8) : rs]
                ends_with_vrule = bool((edge_band.sum(axis=0) >= int(0.75 * ch)).any())
                if l_w_frac >= 0.75 and l_vr >= 3 and l_vspan >= 0.70 and r_vr == 0 and ends_with_vrule:
                    new_px1 = min(px1, px0 + rs + pad_px)
                    return (x0, y0, new_px1 / float(w), y1), {
                        "side": "right_rot90",
                        "old_x1": round(x1, 4),
                        "new_x1": round(new_px1 / float(w), 4),
                        "gut_px": int(re_ - rs),
                        "body_vspan": round(l_vspan, 3),
                        "body_vrules": int(l_vr),
                    }

    return bbox_norm, None


def _box_area_xyxy(b: tuple[float, float, float, float]) -> float:
    return max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))


def _exact_union_area_xyxy(boxes: Sequence[tuple[float, float, float, float]]) -> float:
    """Exact 2D union area of axis-aligned normalized rectangles via sweep-line."""
    if not boxes:
        return 0.0
    xs = sorted({float(b[0]) for b in boxes} | {float(b[2]) for b in boxes})
    total = 0.0
    for k in range(len(xs) - 1):
        x0, x1 = xs[k], xs[k + 1]
        dx = x1 - x0
        if dx <= 1e-9:
            continue
        xm = 0.5 * (x0 + x1)
        ys = sorted((float(b[1]), float(b[3])) for b in boxes if b[0] <= xm <= b[2] and b[3] > b[1])
        if not ys:
            continue
        cur_lo, cur_hi = ys[0]
        y_len = 0.0
        for lo, hi in ys[1:]:
            if lo <= cur_hi:
                if hi > cur_hi:
                    cur_hi = hi
            else:
                y_len += cur_hi - cur_lo
                cur_lo, cur_hi = lo, hi
        y_len += cur_hi - cur_lo
        total += dx * y_len
    return total


def _suppress_composite_table_wrappers(cands: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop spurious low/mid-conf table wrappers enclosing 2+ separated horizontal or vertical tables.

    Handles both:
      (a) Horizontally separated side-by-side inner tables (`x_gap >= 0.010`), and
      (b) Vertically separated stacked high-confidence inner tables (Fix T1a: `min_inner >= 0.75`,
          `y_gap >= 0.004`, `x_align >= 0.65`, `wrapper_conf <= min_inner - 0.25`), while preserving
          all single-table containment NMS (e.g. a full table wrapping partial row sub-slices).
    """
    tbl_idxs = [i for i, c in enumerate(cands) if c["canon_cls"] == "table"]
    if len(tbl_idxs) < 3:
        return cands
    drop_idxs: set[int] = set()
    for wi in tbl_idxs:
        w = cands[wi]
        wb = w["bbox_norm"]
        wx0, wy0, wx1, wy1 = wb
        ww = max(1e-6, wx1 - wx0)
        w_area = _box_area_xyxy(wb)
        if w_area <= 1e-9:
            continue
        h_inners: list[dict[str, Any]] = []
        v_inners: list[dict[str, Any]] = []
        for ci in tbl_idxs:
            if ci == wi:
                continue
            c = cands[ci]
            cb = c["bbox_norm"]
            c_area = _box_area_xyxy(cb)
            if c_area >= 0.92 * w_area:
                continue
            ioa_c = _ioa_a_in_b(cb, wb)
            if ioa_c >= 0.85 and c["confidence"] >= 0.32:
                cx0, cy0, cx1, cy1 = cb
                cw = max(1e-6, cx1 - cx0)
                y_inter = max(0.0, min(cy1, wy1) - max(cy0, wy0))
                y_union = max(1e-6, max(cy1, wy1) - min(cy0, wy0))
                if (y_inter / y_union) >= 0.75 and 0.22 * ww <= cw <= 0.70 * ww:
                    h_inners.append(c)
            if ioa_c >= 0.78 and c["confidence"] >= 0.75 and c_area <= 0.75 * w_area:
                v_inners.append(c)

        is_composite = False
        if len(h_inners) >= 2:
            for a_i in range(len(h_inners)):
                for b_i in range(a_i + 1, len(h_inners)):
                    a, b = h_inners[a_i], h_inners[b_i]
                    if a["bbox_norm"][0] > b["bbox_norm"][0]:
                        a, b = b, a
                    x_gap = b["bbox_norm"][0] - a["bbox_norm"][2]
                    cov_w = ((a["bbox_norm"][2] - a["bbox_norm"][0]) + (b["bbox_norm"][2] - b["bbox_norm"][0])) / ww
                    max_inner_c = max(a["confidence"], b["confidence"])
                    if x_gap >= 0.010 and cov_w >= 0.75 and max_inner_c >= 0.55 and max_inner_c > w["confidence"]:
                        is_composite = True
                        break
                if is_composite:
                    break

        if not is_composite and len(v_inners) >= 2:
            has_v_sep = False
            min_v_pair_conf = 0.0
            for a_i in range(len(v_inners)):
                a = v_inners[a_i]
                ab = a["bbox_norm"]
                for b_i in range(a_i + 1, len(v_inners)):
                    b = v_inners[b_i]
                    bb = b["bbox_norm"]
                    y_gap = max(bb[1] - ab[3], ab[1] - bb[3])
                    if y_gap < 0.004:
                        continue
                    x_int = max(0.0, min(ab[2], bb[2]) - max(ab[0], bb[0]))
                    x_uni = max(1e-6, max(ab[2], bb[2]) - min(ab[0], bb[0]))
                    if (x_int / x_uni) >= 0.65:
                        pair_min = min(a["confidence"], b["confidence"])
                        if pair_min > min_v_pair_conf:
                            min_v_pair_conf = pair_min
                        has_v_sep = True
            if has_v_sep and w["confidence"] <= min_v_pair_conf - 0.25:
                clipped = [
                    (
                        max(wx0, c["bbox_norm"][0]),
                        max(wy0, c["bbox_norm"][1]),
                        min(wx1, c["bbox_norm"][2]),
                        min(wy1, c["bbox_norm"][3]),
                    )
                    for c in v_inners
                ]
                if (_exact_union_area_xyxy(clipped) / w_area) >= 0.60:
                    is_composite = True

        if is_composite:
            drop_idxs.add(wi)
    if not drop_idxs:
        return cands
    return [c for i, c in enumerate(cands) if i not in drop_idxs]


def _can_outer_table_replace_kept(
    outer_conf: float,
    outer_box: tuple[float, float, float, float],
    enclosed_kept: Sequence[tuple[float, tuple[float, float, float, float]]],
) -> bool:
    """Fix T1b: Guard Stage-1 table replacement against swallowing >=2 separated tables or giant frames."""
    if not enclosed_kept:
        return True
    outer_area = _box_area_xyxy(outer_box)
    max_kept_conf = max(c for c, _ in enclosed_kept)
    min_kept_area = min(_box_area_xyxy(b) for _, b in enclosed_kept)
    if (
        outer_area >= 0.45
        and outer_conf < 0.65
        and max_kept_conf >= outer_conf + 0.15
        and min_kept_area <= 0.30 * outer_area
    ):
        return False
    if len(enclosed_kept) >= 2:
        for a_i in range(len(enclosed_kept)):
            ca, ab = enclosed_kept[a_i]
            for b_i in range(a_i + 1, len(enclosed_kept)):
                cb, bb = enclosed_kept[b_i]
                if max(bb[0] - ab[2], ab[0] - bb[2]) >= 0.008:
                    return False
                y_gap = max(bb[1] - ab[3], ab[1] - bb[3])
                if y_gap >= 0.004:
                    x_int = max(0.0, min(ab[2], bb[2]) - max(ab[0], bb[0]))
                    x_uni = max(1e-6, max(ab[2], bb[2]) - min(ab[0], bb[0]))
                    if (x_int / x_uni) >= 0.65 and min(ca, cb) >= 0.75 and outer_conf <= min(ca, cb) - 0.25:
                        return False
    return True


def _suppress_composite_equation_wrappers(
    cands: list[dict[str, Any]],
    *,
    min_wrapper_conf: float = 0.26,
    min_inner_conf: float = 0.35,
    min_ioa: float = 0.75,
    max_inner_area_ratio: float = 0.72,
    max_wrapper_margin: float = 0.10,
    inner_dedup_iou: float = 0.40,
    max_v_overlap: float = 0.008,
    min_union_y_cov: float = 0.55,
) -> list[dict[str, Any]]:
    """Fix E1: Suppress multi-line equation wrappers enclosing >=2 vertically separated inner equations.

    Runs BEFORE Stage-1 same-class NMS (`ioa >= 0.85`) so a mid-confidence multi-line wrapper
    never erases lower-confidence individual equation lines (Cleanroom-420p verified: +0 FP,
    +0.30 pp Eq F1; Omni-300p: +7 TP / -1 FP, +1.56 pp Eq F1).
    """
    eq_idxs = [i for i, c in enumerate(cands) if c["canon_cls"] == "display_formula"]
    if len(eq_idxs) < 3:
        return cands
    drop_idxs: set[int] = set()
    for wi in eq_idxs:
        w = cands[wi]
        w_conf = float(w["confidence"])
        if w_conf < min_wrapper_conf:
            continue
        wb = w["bbox_norm"]
        wh = max(1e-6, float(wb[3]) - float(wb[1]))
        w_area = _box_area_xyxy(wb)
        if w_area <= 1e-9:
            continue

        inners: list[tuple[int, float, tuple[float, float, float, float]]] = []
        for ci in eq_idxs:
            if ci == wi:
                continue
            c = cands[ci]
            c_conf = float(c["confidence"])
            if c_conf < min_inner_conf:
                continue
            cb = c["bbox_norm"]
            if _box_area_xyxy(cb) >= max_inner_area_ratio * w_area:
                continue
            if _ioa_a_in_b(cb, wb) < min_ioa:
                continue
            inners.append((ci, c_conf, cb))
        if len(inners) < 2:
            continue
        if max(cc for _, cc, _ in inners) < w_conf - max_wrapper_margin:
            continue

        sel: list[tuple[int, float, tuple[float, float, float, float]]] = []
        for it in sorted(inners, key=lambda x: x[1], reverse=True):
            if any(_iou_xyxy(it[2], s[2]) >= inner_dedup_iou for s in sel):
                continue
            sel.append(it)
        if len(sel) < 2:
            continue

        sel_y = sorted(sel, key=lambda x: x[2][1])
        has_v_sep = any(
            sel_y[k + 1][2][1] >= sel_y[k][2][3] - max_v_overlap for k in range(len(sel_y) - 1)
        )
        if not has_v_sep:
            continue

        ivs = sorted((max(wb[1], s[2][1]), min(wb[3], s[2][3])) for s in sel)
        cur_lo, cur_hi = ivs[0]
        y_cov = 0.0
        for lo, hi in ivs[1:]:
            if lo <= cur_hi:
                if hi > cur_hi:
                    cur_hi = hi
            else:
                y_cov += max(0.0, cur_hi - cur_lo)
                cur_lo, cur_hi = lo, hi
        y_cov += max(0.0, cur_hi - cur_lo)
        if (y_cov / wh) >= min_union_y_cov:
            drop_idxs.add(wi)
    if not drop_idxs:
        return cands
    return [c for i, c in enumerate(cands) if i not in drop_idxs]


def _promote_secondary_table_from_images(
    cands: list[dict[str, Any]],
    *,
    existing_tbl_min_conf: float = 0.38,
    # Tier B1: compact image/chart-shadowed table
    compact_min_tbl_prob: float = 0.35,
    compact_min_ratio: float = 0.50,
    compact_min_area: float = 0.003,
    compact_max_area: float = 0.08,
    # Tier B2 (Fix T2): high-conf non-compact image/chart-shadowed table
    large_min_tbl_prob: float = 0.40,
    large_min_img_conf: float = 0.49,
    large_min_ratio: float = 0.55,
    large_min_area: float = 0.08,
    large_max_area: float = 0.55,
    compete_iou_thr: float = 0.30,
    compete_ioa_thr: float = 0.60,
    dedup_iou_thr: float = 0.45,
    dedup_ioa_thr: float = 0.72,
) -> list[dict[str, Any]]:
    """Fix T2: Promote post-NMS image/chart blocks with strong secondary table prob (Cleanroom-420p +0 FP)."""
    if not cands:
        return cands
    existing_tbl_boxes = [
        c["bbox_norm"]
        for c in cands
        if c["canon_cls"] == "table" and float(c["confidence"]) >= existing_tbl_min_conf
    ]
    proposals: list[tuple[int, float, tuple[float, float, float, float]]] = []
    for i, c in enumerate(cands):
        if c["canon_cls"] not in ("image", "chart"):
            continue
        sec_tbl_p = float(c.get("tbl_prob", 0.0))
        img_conf = float(c["confidence"])
        if sec_tbl_p < compact_min_tbl_prob:
            continue
        box = c["bbox_norm"]
        area = _box_area_xyxy(box)
        ratio = sec_tbl_p / max(1e-6, img_conf)
        is_compact = (
            compact_min_area <= area < compact_max_area
            and sec_tbl_p >= compact_min_tbl_prob
            and ratio >= compact_min_ratio
        )
        is_large = (
            large_min_area <= area < large_max_area
            and img_conf >= large_min_img_conf
            and sec_tbl_p >= large_min_tbl_prob
            and ratio >= large_min_ratio
        )
        if not (is_compact or is_large):
            continue
        blocked = False
        for j, o in enumerate(cands):
            if j == i or o["canon_cls"] in ("image", "chart", "table"):
                continue
            if float(o["confidence"]) > sec_tbl_p:
                ob = o["bbox_norm"]
                if (
                    _iou_xyxy(box, ob) >= compete_iou_thr
                    or _ioa_a_in_b(box, ob) >= compete_ioa_thr
                    or _ioa_a_in_b(ob, box) >= compete_ioa_thr
                ):
                    blocked = True
                    break
        if not blocked:
            proposals.append((i, sec_tbl_p, box))

    if not proposals:
        return cands

    accepted_boxes = list(existing_tbl_boxes)
    promoted_boxes: list[tuple[float, tuple[float, float, float, float]]] = []
    for idx, sec_tbl_p, box in sorted(proposals, key=lambda x: x[1], reverse=True):
        if any(
            _iou_xyxy(box, eb) >= dedup_iou_thr
            or _ioa_a_in_b(box, eb) >= dedup_ioa_thr
            or _ioa_a_in_b(eb, box) >= dedup_ioa_thr
            for eb in accepted_boxes
        ):
            continue
        accepted_boxes.append(box)
        promoted_boxes.append((sec_tbl_p, box))
        cands[idx]["raw_cls"] = "table"
        cands[idx]["canon_cls"] = "table"
        cands[idx]["prio"] = PPDOCV4_CATEGORY_PRIORITY.get("table", 5)
        cands[idx]["confidence"] = sec_tbl_p

    if not promoted_boxes:
        return cands

    # Drop any lower-conf sub-threshold (<0.38) table duplicate now superseded by a promoted table
    drop_sub: set[int] = set()
    for i, c in enumerate(cands):
        if c["canon_cls"] != "table" or float(c["confidence"]) >= existing_tbl_min_conf:
            continue
        cb = c["bbox_norm"]
        for p_conf, pb in promoted_boxes:
            if float(c["confidence"]) < p_conf and (
                _iou_xyxy(cb, pb) >= 0.55 or _ioa_a_in_b(cb, pb) >= 0.72 or _ioa_a_in_b(pb, cb) >= 0.72
            ):
                drop_sub.add(i)
                break
    if drop_sub:
        cands = [c for i, c in enumerate(cands) if i not in drop_sub]
    return cands


def postprocess_uzhi_layout_v1_outputs(
    class_logits: np.ndarray,
    quad_norm: np.ndarray,
    d2ro_global: np.ndarray,
    d2ro_succ: np.ndarray,
    deform_norm: np.ndarray,
    image_width: int,
    image_height: int,
    *,
    conf_threshold: float = 0.30,
    class_thresholds: Mapping[str, float] | None = None,
    apply_nms: bool = True,
    elapsed_ms: float = 0.0,
    ro_profile: str | None = None,
) -> LayoutPageResult:
    """Pure-NumPy post-processor converting raw Uzhi-Layout-v1 outputs into ``LayoutPageResult``."""
    w = max(1, int(image_width))
    h = max(1, int(image_height))
    logits0 = np.asarray(class_logits, dtype=np.float32)
    if logits0.ndim == 3:
        logits0 = logits0[0]
    quad0 = np.asarray(quad_norm, dtype=np.float32)
    if quad0.ndim == 3:
        quad0 = quad0[0]
    g0 = np.asarray(d2ro_global, dtype=np.float32)
    if g0.ndim == 3:
        g0 = g0[0]
    s0 = np.asarray(d2ro_succ, dtype=np.float32)
    if s0.ndim == 3:
        s0 = s0[0]
    dv = np.asarray(deform_norm, dtype=np.float32)
    if dv.ndim == 2:
        dv = dv[0]

    if logits0.shape[-1] == len(UZHI_LAYOUT_24_CLASSES):
        active_classes = UZHI_LAYOUT_24_CLASSES
        probs = _sigmoid(logits0)
    elif logits0.shape[-1] == len(UZHI_LAYOUT_21_CLASSES):
        active_classes = UZHI_LAYOUT_21_CLASSES
        probs = _sigmoid(logits0)
    else:
        active_classes = UZHI_LAYOUT_21_CLASSES
        probs = _softmax(logits0, axis=-1)[:, : len(active_classes)]

    scores = probs.max(axis=-1)
    cls_ids = probs.argmax(axis=-1)
    tbl_cls_idx = active_classes.index("table")
    base_thr = float(conf_threshold)

    cands: list[dict[str, Any]] = []
    for q_i in range(int(scores.shape[0])):
        sc = float(scores[q_i])
        raw_cls = active_classes[int(cls_ids[q_i])]
        canon_cls = UZHI_TO_CANONICAL_CATEGORY.get(raw_cls, "text")
        thr = base_thr
        if class_thresholds is not None:
            if raw_cls in class_thresholds:
                thr = max(thr, float(class_thresholds[raw_cls]))
            elif canon_cls in class_thresholds:
                thr = max(thr, float(class_thresholds[canon_cls]))
        if sc < thr:
            continue
        q8 = np.clip(quad0[q_i], 0.0, 1.0)
        xs, ys = q8[0::2], q8[1::2]
        x0, y0, x1, y1 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
        if (x1 - x0) * w < 2.0 or (y1 - y0) * h < 2.0:
            continue
        cands.append(
            {
                "q_idx": q_i,
                "raw_cls": raw_cls,
                "canon_cls": canon_cls,
                "prio": PPDOCV4_CATEGORY_PRIORITY.get(canon_cls, 2),
                "bbox_norm": (x0, y0, x1, y1),
                "q8": q8,
                "confidence": sc,
                "tbl_prob": float(probs[q_i, tbl_cls_idx]),
            }
        )

    raw_roll = float(dv[0] * UZHI_DEFORM_SCALES[0]) if dv.size > 0 else 0.0
    norm_roll, quad_prob = _normalize_uzhi_roll_and_quadrant(raw_roll)
    residual_roll = norm_roll - round(norm_roll / 90.0) * 90.0
    near_upright = abs(residual_roll) < 5.0

    if apply_nms and len(cands) > 1:
        cands = _suppress_composite_equation_wrappers(cands)
        cands = _suppress_composite_table_wrappers(cands)
        cands.sort(key=lambda c: c["confidence"], reverse=True)
        kept: list[dict[str, Any]] = []
        for c in cands:
            drop = False
            for p in kept:
                iou = _iou_xyxy(c["bbox_norm"], p["bbox_norm"])
                ioa_c_in_p = _ioa_a_in_b(c["bbox_norm"], p["bbox_norm"])
                if c["canon_cls"] == p["canon_cls"]:
                    if c["canon_cls"] == "table":
                        # Multi-table friendly NMS: preserve stacked/adjacent tables AND narrow
                        # inner sub-tables, while suppressing full-width vertical slice fragments
                        # (IoA >= 0.85 AND horizontal span x_iou >= 0.85) inside a full table box.
                        if iou >= 0.55:
                            drop = True
                            break
                        cx0, _, cx1, _ = c["bbox_norm"]
                        px0, _, px1, _ = p["bbox_norm"]
                        x_inter = max(0.0, min(cx1, px1) - max(cx0, px0))
                        x_union = max(1e-6, max(cx1, px1) - min(cx0, px0))
                        if (x_inter / x_union) >= 0.85:
                            if ioa_c_in_p >= 0.85:
                                drop = True
                                break
                            if _ioa_a_in_b(p["bbox_norm"], c["bbox_norm"]) >= 0.85 and c["confidence"] >= 0.45:
                                enclosed_kept = [
                                    (kp["confidence"], kp["bbox_norm"])
                                    for kp in kept
                                    if kp["canon_cls"] == "table"
                                    and (kp is p or _ioa_a_in_b(kp["bbox_norm"], c["bbox_norm"]) >= 0.78)
                                ]
                                if not _can_outer_table_replace_kept(c["confidence"], c["bbox_norm"], enclosed_kept):
                                    drop = True
                                    break
                                p["bbox_norm"] = c["bbox_norm"]
                                p["q8"] = c["q8"]
                                p["q_idx"] = c["q_idx"]
                                p["confidence"] = max(p["confidence"], c["confidence"])
                                drop = True
                                break
                    elif iou >= 0.50 or ioa_c_in_p >= 0.85:
                        drop = True
                        break
                elif iou >= 0.75 or (
                    near_upright
                    and ioa_c_in_p >= 0.88
                    and c["prio"] < p["prio"]
                    and p["confidence"] >= 0.50
                ):
                    drop = True
                    break
            if not drop:
                kept.append(c)
        cands = _promote_secondary_table_from_images(kept)
    elif cands:
        cands = _promote_secondary_table_from_images(cands)

    blocks: list[LayoutBlock] = []
    if cands:
        if len(cands) > 1:
            q_ids = np.array([c["q_idx"] for c in cands], dtype=np.int64)
            tie_keys = [(c["bbox_norm"][1], c["bbox_norm"][0], i) for i, c in enumerate(cands)]
            order = _ro_decode_d2ro_chains_fast(
                g0[np.ix_(q_ids, q_ids)], s0[np.ix_(q_ids, q_ids)], tie_keys, succ_logit_thresh=3.0
            )
            cands = [cands[i] for i in order]
            prof_norm = resolve_uzhi_ro_profile(ro_profile)
            if prof_norm != "legacy":
                content_pos = [
                    pos for pos, c in enumerate(cands) if c["canon_cls"] not in _UZHI_NON_CONTENT_RO_CATS
                ]
                if len(content_pos) >= 2:
                    c_qids = np.array([cands[pos]["q_idx"] for pos in content_pos], dtype=np.int64)
                    c_boxes = [cands[pos]["bbox_norm"] for pos in content_pos]
                    c_labels = [cands[pos]["raw_cls"] for pos in content_pos]
                    c_ord = decode_uzhi_d2ro_v56_map(
                        g0[np.ix_(c_qids, c_qids)],
                        s0[np.ix_(c_qids, c_qids)],
                        c_boxes,
                        profile=prof_norm,
                        labels=c_labels,
                        deform_norm=dv if dv.size > 0 else None,
                    )
                    reordered = [cands[content_pos[k]] for k in c_ord]
                    for slot, item in zip(content_pos, reordered, strict=True):
                        cands[slot] = item
        for rank, c in enumerate(cands):
            q8 = c["q8"]
            poly = tuple((round(float(q8[2 * j] * w), 2), round(float(q8[2 * j + 1] * h), 2)) for j in range(4))
            blocks.append(
                LayoutBlock(
                    category=c["canon_cls"],
                    label=c["raw_cls"],
                    confidence=round(float(c["confidence"]), 5),
                    polygon=poly,
                    reading_order_rank=rank,
                )
            )

    raw_shear = float(np.clip(dv[1] * UZHI_DEFORM_SCALES[1], -25.0, 25.0)) if dv.size > 1 else 0.0
    raw_kh = float(np.clip(dv[2] * UZHI_DEFORM_SCALES[2], -0.5, 0.5)) if dv.size > 2 else 0.0
    raw_kv = float(np.clip(dv[3] * UZHI_DEFORM_SCALES[3], -0.5, 0.5)) if dv.size > 3 else 0.0
    deform = DeformPrediction(
        roll_deg=round(norm_roll, 4),
        quadrant_prob=round(quad_prob, 5),
        shear_deg=round(raw_shear, 4),
        keystone_h=round(raw_kh, 5),
        keystone_v=round(raw_kv, 5),
        curve_amp_x=round(float(dv[4] * UZHI_DEFORM_SCALES[4]), 5) if dv.size > 4 else 0.0,
        curve_amp_y=round(float(dv[5] * UZHI_DEFORM_SCALES[5]), 5) if dv.size > 5 else 0.0,
    )
    return LayoutPageResult(
        blocks=blocks,
        deform=deform,
        image_width=w,
        image_height=h,
        elapsed_ms=round(float(elapsed_ms), 2),
    )


def _cluster_1d_indices(idxs: np.ndarray, min_gap: int) -> list[tuple[int, int]]:
    if idxs.size == 0:
        return []
    out: list[list[int]] = [[int(idxs[0]), int(idxs[0])]]
    for val in idxs[1:]:
        iv = int(val)
        if iv - out[-1][1] <= min_gap:
            out[-1][1] = iv
        else:
            out.append([iv, iv])
    return [(c[0], c[1]) for c in out]


def _box_iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ix0 = max(float(a[0]), float(b[0]))
    iy0 = max(float(a[1]), float(b[1]))
    ix1 = min(float(a[2]), float(b[2]))
    iy1 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    return inter / max(1e-6, area_a + area_b - inter)


def _box_ioa_xyxy(inner: Sequence[float], outer: Sequence[float]) -> float:
    ix0 = max(float(inner[0]), float(outer[0]))
    iy0 = max(float(inner[1]), float(outer[1]))
    ix1 = min(float(inner[2]), float(outer[2]))
    iy1 = min(float(inner[3]), float(outer[3]))
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_in = max(1e-6, (float(inner[2]) - float(inner[0])) * (float(inner[3]) - float(inner[1])))
    return inter / area_in


def rescue_ruled_grid_wide_text_tables(
    image: Image.Image,
    blocks: Sequence[LayoutBlock],
    img_w: int,
    img_h: int,
) -> tuple[list[LayoutBlock], int]:
    """Promote wide ruled-grid ``text`` strips with explicit HxV border lines to ``table`` blocks.

    Pure-CPU OpenCV morphological H-line / V-line intersection detector:
    targets compact 1-row/2-row ruled tables misclassified as ``text`` while keeping
    0 false positives on ruled notebook lines or plain prose paragraphs (requires >=2
    contiguous H-lines spanning >=35% width, >=4 contiguous V-lines spanning >=45% height,
    and >=6 actual HxV intersections).
    """
    if cv2 is None or not blocks or img_w < 200 or img_h < 200:
        return list(blocks), 0
    existing_tbl_boxes = [b.aabb(img_w, img_h) for b in blocks if b.category == "table"]
    cands: list[tuple[int, LayoutBlock, list[int]]] = []
    for idx, blk in enumerate(blocks):
        if blk.category != "text":
            continue
        bx0, by0, bx1, by1 = blk.aabb(img_w, img_h)
        bw, bh = bx1 - bx0, by1 - by0
        if bw < 0.45 * img_w or bh < 40.0 or bh > 0.25 * img_h or (bw / max(1.0, bh)) < 4.0:
            continue
        bb = [bx0, by0, bx1, by1]
        if any(_box_iou_xyxy(bb, tb) >= 0.30 for tb in existing_tbl_boxes):
            continue
        # Trim shallow top/bottom boundary bleed into vertically adjacent existing tables
        tx0, ty0, tx1, ty1 = int(round(bx0)), int(round(by0)), int(round(bx1)), int(round(by1))
        for tb in existing_tbl_boxes:
            h_ov = max(0.0, min(bx1, tb[2]) - max(bx0, tb[0]))
            if h_ov < 0.50 * min(bw, max(1.0, tb[2] - tb[0])):
                continue
            if tb[1] > by0 + 0.55 * bh and tb[1] < by1:
                ty1 = min(ty1, int(round(tb[1])) - 2)
            elif tb[3] < by1 - 0.55 * bh and tb[3] > by0:
                ty0 = max(ty0, int(round(tb[3])) + 2)
        if (ty1 - ty0) < 35:
            continue
        cands.append((idx, blk, [max(0, tx0), max(0, ty0), min(img_w, tx1), min(img_h, ty1)]))
    if not cands:
        return list(blocks), 0

    gray = np.asarray(image.convert("L"))
    out_blocks = list(blocks)
    promoted = 0
    for idx, blk, (x0, y0, x1, y1) in cands:
        crop = gray[y0:y1, x0:x1]
        ch, cw = crop.shape
        if ch < 35 or cw < 200:
            continue
        bw_img = cv2.adaptiveThreshold(
            crop, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10
        )
        bg = float(np.percentile(crop, 85))
        bw_img = np.maximum(bw_img, ((crop < min(215.0, bg - 18.0)).astype(np.uint8) * 255))
        hk_len = max(60, int(0.35 * cw))
        vk_len = max(25, int(0.45 * ch))
        h_morph = cv2.morphologyEx(
            bw_img, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (hk_len, 1))
        )
        v_morph = cv2.morphologyEx(
            bw_img, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, vk_len))
        )
        h_rows = np.where(h_morph.mean(axis=1) > 80.0)[0]
        v_cols = np.where(v_morph.mean(axis=0) > 80.0)[0]
        hcl = _cluster_1d_indices(h_rows, max(5, int(0.08 * ch)))
        vcl = _cluster_1d_indices(v_cols, max(10, int(0.025 * cw)))
        if len(hcl) < 2 or len(vcl) < 4:
            continue
        h_dil = cv2.dilate(h_morph, np.ones((5, 5), np.uint8))
        v_dil = cv2.dilate(v_morph, np.ones((5, 5), np.uint8))
        n_cc, _ = cv2.connectedComponents(cv2.bitwise_and(h_dil, v_dil))
        n_junc = max(0, int(n_cc) - 1)
        h_span = (hcl[-1][1] - hcl[0][0]) / float(max(1, ch))
        v_span = (vcl[-1][1] - vcl[0][0]) / float(max(1, cw))
        if n_junc < 6 or h_span < 0.35 or v_span < 0.45:
            continue
        v_ys = np.where(v_morph.max(axis=1) > 0)[0]
        grid_y0 = min(hcl[0][0], int(v_ys[0])) if v_ys.size else hcl[0][0]
        grid_y1 = max(hcl[-1][1], int(v_ys[-1])) if v_ys.size else hcl[-1][1]
        sx0 = round(float(max(0, x0 + vcl[0][0] - 4)), 2)
        sy0 = round(float(max(0, y0 + grid_y0 - 4)), 2)
        sx1 = round(float(min(img_w, x0 + vcl[-1][1] + 4)), 2)
        sy1 = round(float(min(y1, y0 + grid_y1 + 4)), 2)
        out_blocks[idx] = LayoutBlock(
            category="table",
            label="table",
            confidence=max(0.80, float(blk.confidence)),
            polygon=((sx0, sy0), (sx1, sy0), (sx1, sy1), (sx0, sy1)),
            reading_order_rank=blk.reading_order_rank,
        )
        promoted += 1
    return out_blocks, promoted


def _nms_and_rank_tiled_blocks(
    raw_blocks: Sequence[LayoutBlock],
    img_w: int,
    img_h: int,
    *,
    iou_thresh: float = 0.45,
    ioa_thresh: float = 0.80,
) -> list[LayoutBlock]:
    """Class-aware NMS + containment dedup + clean XY reading-order ranking for tiled broadsheets."""
    by_cat: dict[str, list[tuple[LayoutBlock, tuple[float, float, float, float]]]] = {}
    for blk in raw_blocks:
        by_cat.setdefault(blk.category, []).append((blk, blk.aabb(img_w, img_h)))
    kept: list[tuple[LayoutBlock, tuple[float, float, float, float]]] = []
    for cat, items in by_cat.items():
        items.sort(key=lambda x: x[0].confidence, reverse=True)
        cat_kept: list[tuple[LayoutBlock, tuple[float, float, float, float]]] = []
        for blk, bb in items:
            dup = False
            for _, kbb in cat_kept:
                if _box_iou_xyxy(bb, kbb) >= iou_thresh:
                    dup = True
                    break
                if cat != "table" and (_box_ioa_xyxy(bb, kbb) >= ioa_thresh or _box_ioa_xyxy(kbb, bb) >= ioa_thresh):
                    dup = True
                    break
            if not dup:
                cat_kept.append((blk, bb))
        kept.extend(cat_kept)
    tbl_idxs = [i for i, (b, _) in enumerate(kept) if b.category == "table"]
    drop_idxs: set[int] = set()
    for wi in tbl_idxs:
        _, wbb = kept[wi]
        enclosed = []
        for ii in tbl_idxs:
            if ii == wi:
                continue
            _, ibb = kept[ii]
            if _box_ioa_xyxy(ibb, wbb) >= 0.80 and (
                (ibb[2] - ibb[0]) * (ibb[3] - ibb[1]) < 0.70 * (wbb[2] - wbb[0]) * (wbb[3] - wbb[1])
            ):
                enclosed.append(ii)
        if len(enclosed) >= 2:
            drop_idxs.add(wi)
    final_items = [item for i, item in enumerate(kept) if i not in drop_idxs]
    final_items.sort(key=lambda x: (int(x[1][1] // max(1.0, img_h * 0.02)), x[1][0]))
    return [
        LayoutBlock(
            category=blk.category,
            label=blk.label,
            confidence=blk.confidence,
            polygon=blk.polygon,
            reading_order_rank=rank,
        )
        for rank, (blk, _) in enumerate(final_items)
    ]


class UzhiLayoutV1Detector:
    """CPU ONNX wrapper for self-developed Apache-2.0 ``Uzhi-Layout-v1`` (v0.1–v0.4)."""

    model_version: str = "v1"

    def __init__(
        self,
        onnx_path: str | Path = DEFAULT_UZHI_LAYOUT_V1_ONNX,
        *,
        img_size: int = 800,
        num_threads: int = 4,
        providers: Sequence[str] = ("CPUExecutionProvider",),
        class_thresholds: Mapping[str, float] | None = None,
        apply_nms: bool = True,
        ro_profile: str | None = None,
        apply_fine_deskew_guard: bool = True,
        apply_table_side_trim: bool = True,
        apply_ruled_grid_table_rescue: bool = True,
        apply_broadsheet_2x2_fallback: bool = True,
        apply_adaptive_tile_v512: bool | None = None,
        adaptive_tile_conf_cap: float = 0.12,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.img_size = max(64, int(img_size))
        self.num_threads = max(1, int(num_threads))
        self.providers = list(providers)
        self.class_thresholds = dict(class_thresholds) if class_thresholds is not None else None
        self.apply_nms = bool(apply_nms)
        self.ro_profile = resolve_uzhi_ro_profile(ro_profile)
        self.apply_fine_deskew_guard = bool(apply_fine_deskew_guard)
        self.apply_table_side_trim = bool(apply_table_side_trim)
        self.apply_ruled_grid_table_rescue = bool(apply_ruled_grid_table_rescue)
        self.apply_broadsheet_2x2_fallback = bool(apply_broadsheet_2x2_fallback)
        # v3.1.22 unified: opt-in adaptive_tile_v512 via arg or UZHI_LAYOUT_ENABLE_ADAPTIVE_TILE_V512=1
        # (default False on clean Full-1,651; enabled on OOD camera/Real5 where tiling lifts Screen/Skew).
        if apply_adaptive_tile_v512 is None:
            self.apply_adaptive_tile_v512 = os.getenv("UZHI_LAYOUT_ENABLE_ADAPTIVE_TILE_V512", "0").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
        else:
            self.apply_adaptive_tile_v512 = bool(apply_adaptive_tile_v512)
        self.adaptive_tile_conf_cap = float(adaptive_tile_conf_cap)
        self._tls = threading.local()
        self.head_mode = "auto"
        self._sess: Any = None
        self._in_name: str = "image"
        self._lock = threading.Lock()

    @property
    def last_tile_stats(self) -> dict[str, Any]:
        stats = getattr(self._tls, "last_tile_stats", None)
        if stats is None:
            stats = {}
            self._tls.last_tile_stats = stats
        return stats

    @last_tile_stats.setter
    def last_tile_stats(self, value: dict[str, Any]) -> None:
        self._tls.last_tile_stats = value

    def _ensure_session(self) -> Any:
        if self._sess is None:
            with self._lock:
                if self._sess is None:
                    if not self.onnx_path.is_file():
                        raise FileNotFoundError(
                            f"Uzhi-Layout-{self.model_version} ONNX model not found: {self.onnx_path}"
                        )
                    import onnxruntime as ort  # lazy optional dependency

                    ort.set_default_logger_severity(3)
                    opts = ort.SessionOptions()
                    opts.intra_op_num_threads = self.num_threads
                    opts.inter_op_num_threads = 1
                    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    sess = ort.InferenceSession(
                        str(self.onnx_path),
                        sess_options=opts,
                        providers=self.providers,
                    )
                    inp = sess.get_inputs()[0]
                    self._in_name = str(inp.name)
                    if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and inp.shape[2] > 0:
                        self.img_size = int(inp.shape[2])
                    out0 = sess.get_outputs()[0]
                    if len(out0.shape) >= 3 and isinstance(out0.shape[-1], int):
                        self.head_mode = (
                            "vfl_sigmoid_21" if out0.shape[-1] == len(UZHI_LAYOUT_21_CLASSES) else "ce_softmax_22"
                        )
                    self._sess = sess
        return self._sess

    def _run_raw_rgb(self, rgb: Image.Image, *, conf_threshold: float) -> LayoutPageResult:
        t0 = time.perf_counter()
        sess = self._ensure_session()
        w, h = rgb.size
        im_r = rgb.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        try:
            arr = (np.asarray(im_r, dtype=np.float32) / 255.0).transpose(2, 0, 1)
            arr = ((arr - _IMAGENET_MEAN) / _IMAGENET_STD)[None, :, :, :]
        finally:
            im_r.close()
        with self._lock:
            cls_logits, quad_norm, d2ro_g, d2ro_s, deform_norm = sess.run(None, {self._in_name: arr})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return postprocess_uzhi_layout_v1_outputs(
            cls_logits,
            quad_norm,
            d2ro_g,
            d2ro_s,
            deform_norm,
            w,
            h,
            conf_threshold=conf_threshold,
            class_thresholds=self.class_thresholds,
            apply_nms=self.apply_nms,
            elapsed_ms=elapsed_ms,
            ro_profile=self.ro_profile,
        )

    def _run_2x2_tiled_blocks(
        self, rgb: Image.Image, *, conf_threshold: float, overlap_frac: float = 0.05
    ) -> list[LayoutBlock]:
        w, h = rgb.size
        ox, oy = int(w * overlap_frac), int(h * overlap_frac)
        mx, my = w // 2, h // 2
        tiles = (
            (0, 0, min(w, mx + ox), min(h, my + oy)),
            (max(0, mx - ox), 0, w, min(h, my + oy)),
            (0, max(0, my - oy), min(w, mx + ox), h),
            (max(0, mx - ox), max(0, my - oy), w, h),
        )
        mapped: list[LayoutBlock] = []
        for x0, y0, x1, y1 in tiles:
            sub = rgb.crop((x0, y0, x1, y1))
            try:
                sub_res = self._run_raw_rgb(sub, conf_threshold=conf_threshold)
            finally:
                sub.close()
            for blk in sub_res.blocks:
                poly = tuple((round(float(px + x0), 2), round(float(py + y0), 2)) for px, py in blk.polygon)
                mapped.append(
                    LayoutBlock(
                        category=blk.category,
                        label=blk.label,
                        confidence=blk.confidence,
                        polygon=poly,
                        reading_order_rank=blk.reading_order_rank,
                    )
                )
        return mapped

    def _run_adaptive_tiles_v512(
        self, rgb: Image.Image, tile_specs: Sequence[Any], *, conf_threshold: float
    ) -> list[tuple[LayoutPageResult, Any]]:
        """Run raw (non-recursive) Stage-1 inference on each v5.12 normalized tile spec."""
        w, h = rgb.size
        out: list[tuple[LayoutPageResult, Any]] = []
        for tspec in tile_specs:
            tx0, ty0, tx1, ty1 = (float(v) for v in tspec[:4])
            cx0 = max(0, min(w - 1, int(round(tx0 * w))))
            cy0 = max(0, min(h - 1, int(round(ty0 * h))))
            cx1 = max(cx0 + 2, min(w, int(round(tx1 * w))))
            cy1 = max(cy0 + 2, min(h, int(round(ty1 * h))))
            if (cx1 - cx0) < 64 or (cy1 - cy0) < 64:
                continue
            crop = rgb.crop((cx0, cy0, cx1, cy1))
            try:
                out.append((self._run_raw_rgb(crop, conf_threshold=conf_threshold), tspec))
            finally:
                crop.close()
        return out

    def _apply_adaptive_tile_v512(
        self, rgb: Image.Image, res: LayoutPageResult, *, conf_threshold: float
    ) -> tuple[LayoutPageResult | None, dict[str, Any]]:
        """3-tier adaptive tile plan + WBF fusion. Returns ``(None, stats)`` if no tier fires."""
        w, h = rgb.size
        n_b30, n_t30, curve_amp = count_stage1_density_v512(res)
        tier, specs = select_adaptive_tile_plan_v512(w, h, n_b30, n_t30, dewarped=False, curve_amp=curve_amp)
        stats: dict[str, Any] = {"v512_tile_tier": tier, "v512_n_b30": n_b30, "v512_n_t30": n_t30}
        if not tier or not specs:
            return None, stats
        tile_thr = min(float(conf_threshold), float(self.adaptive_tile_conf_cap))
        tiles = self._run_adaptive_tiles_v512(rgb, specs, conf_threshold=tile_thr)
        base = LayoutPageResult(
            blocks=sorted(res.blocks, key=lambda b: int(b.reading_order_rank)),
            deform=res.deform,
            image_width=w,
            image_height=h,
            elapsed_ms=res.elapsed_ms,
        )
        fused, fstats = fuse_layout_page_result_v512(base, tiles, w, h, tier_name=tier, n_t30=n_t30)
        stats.update(fstats)
        blocks = [b for b in rerank_fused_blocks_v512(fused, w, h) if float(b.confidence) >= float(conf_threshold)]
        if len(blocks) != len(fused.blocks):
            blocks = [
                LayoutBlock(
                    category=b.category,
                    label=b.label,
                    confidence=b.confidence,
                    polygon=b.polygon,
                    reading_order_rank=rank,
                )
                for rank, b in enumerate(blocks)
            ]
        return (
            LayoutPageResult(
                blocks=blocks,
                deform=res.deform,
                image_width=w,
                image_height=h,
                elapsed_ms=res.elapsed_ms,
            ),
            stats,
        )

    def detect(self, image: Image.Image, *, conf_threshold: float = 0.30) -> LayoutPageResult:
        """Run CPU Uzhi-Layout-v1 detection, D2RO reading order, and 6-DoF deform estimation."""
        t0 = time.perf_counter()
        self.last_tile_stats = {}
        if image.width < 8 or image.height < 8:
            return LayoutPageResult(blocks=[], image_width=image.width, image_height=image.height, elapsed_ms=0.0)
        rgb, owns_rgb = _to_rgb_safe(image)
        try:
            w, h = rgb.size
            res = self._run_raw_rgb(rgb, conf_threshold=conf_threshold)
            upright_ok = res.deform is None or not res.deform.needs_90_rotation()
            v512_fired = False
            if self.apply_adaptive_tile_v512 and upright_ok and res.blocks:
                fused_res, tstats = self._apply_adaptive_tile_v512(rgb, res, conf_threshold=conf_threshold)
                self.last_tile_stats = tstats
                if fused_res is not None:
                    v512_fired = True
                    if fused_res.blocks:
                        fused_res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        res = fused_res
            if (
                self.apply_broadsheet_2x2_fallback
                and not v512_fired
                and (w * h) >= 8_000_000
                and upright_ok
            ):
                tbls = [b for b in res.blocks if b.category == "table"]
                dense_multitable = len(tbls) >= 7 and len(res.blocks) >= 60
                if dense_multitable:
                    self.last_tile_stats = {**self.last_tile_stats, "u3b_broadsheet_2x2": True}
                    tiled_raw = self._run_2x2_tiled_blocks(rgb, conf_threshold=conf_threshold)
                    fused_blocks = _nms_and_rank_tiled_blocks(list(res.blocks) + tiled_raw, w, h)
                    if fused_blocks:
                        res = LayoutPageResult(
                            blocks=fused_blocks,
                            deform=res.deform,
                            image_width=w,
                            image_height=h,
                            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        )
        finally:
            if owns_rgb:
                rgb.close()

        if (
            self.apply_fine_deskew_guard
            and res.deform is not None
            and not res.deform.needs_90_rotation()
            and 2.5 <= abs(float(res.deform.roll_deg)) <= 25.0
        ):
            ok_skew, _, _ = should_apply_fine_deskew(image, float(res.deform.roll_deg))
            if not ok_skew:
                d = res.deform
                res = LayoutPageResult(
                    blocks=res.blocks,
                    deform=DeformPrediction(
                        roll_deg=0.0,
                        quadrant_prob=d.quadrant_prob,
                        shear_deg=d.shear_deg,
                        keystone_h=d.keystone_h,
                        keystone_v=d.keystone_v,
                        curve_amp_x=d.curve_amp_x,
                        curve_amp_y=d.curve_amp_y,
                    ),
                    image_width=res.image_width,
                    image_height=res.image_height,
                    elapsed_ms=res.elapsed_ms,
                )
        if (
            self.apply_ruled_grid_table_rescue
            and res.blocks
            and (
                res.deform is None
                or (not res.deform.needs_90_rotation() and abs(float(res.deform.roll_deg)) < 5.0)
            )
        ):
            rescued_blocks, n_promoted = rescue_ruled_grid_wide_text_tables(image, res.blocks, w, h)
            if n_promoted > 0:
                res = LayoutPageResult(
                    blocks=rescued_blocks,
                    deform=res.deform,
                    image_width=res.image_width,
                    image_height=res.image_height,
                    elapsed_ms=res.elapsed_ms,
                )
        if (
            self.apply_table_side_trim
            and res.blocks
            and (
                res.deform is None
                or (not res.deform.needs_90_rotation() and abs(float(res.deform.roll_deg)) < 5.0)
            )
        ):
            trimmed_blocks: list[LayoutBlock] | None = None
            for idx, blk in enumerate(res.blocks):
                if blk.category != "table":
                    continue
                bx0, by0, bx1, by1 = blk.aabb(w, h)
                bnorm = (bx0 / float(w), by0 / float(h), bx1 / float(w), by1 / float(h))
                new_bn, trim_info = trim_table_box_side_overshoot(image, bnorm)
                if trim_info is not None:
                    if trimmed_blocks is None:
                        trimmed_blocks = list(res.blocks)
                    nx0 = round(float(new_bn[0] * w), 2)
                    ny0 = round(float(new_bn[1] * h), 2)
                    nx1 = round(float(new_bn[2] * w), 2)
                    ny1 = round(float(new_bn[3] * h), 2)
                    trimmed_blocks[idx] = LayoutBlock(
                        category=blk.category,
                        label=blk.label,
                        confidence=blk.confidence,
                        polygon=((nx0, ny0), (nx1, ny0), (nx1, ny1), (nx0, ny1)),
                        reading_order_rank=blk.reading_order_rank,
                    )
            if trimmed_blocks is not None:
                res = LayoutPageResult(
                    blocks=trimmed_blocks,
                    deform=res.deform,
                    image_width=res.image_width,
                    image_height=res.image_height,
                    elapsed_ms=res.elapsed_ms,
                )
        # W3 (v3.1.18): Suppress physically impossible full-page false-table wrappers on >=8MP
        # broadsheets (width >= 95% and height >= 85% of page; audited 0/665 Full-1,651 GT FP
        # and 0 Real5 GT FP).
        if (w * h) >= 8_000_000 and res.blocks:
            kept_blocks: list[LayoutBlock] = []
            dropped_giant = False
            for blk in res.blocks:
                if blk.category == "table":
                    bx0, by0, bx1, by1 = blk.aabb(w, h)
                    if ((bx1 - bx0) / float(max(1, w))) >= 0.95 and ((by1 - by0) / float(max(1, h))) >= 0.85:
                        dropped_giant = True
                        continue
                kept_blocks.append(blk)
            if dropped_giant:
                res = LayoutPageResult(
                    blocks=[
                        LayoutBlock(
                            category=b.category,
                            label=b.label,
                            confidence=b.confidence,
                            polygon=b.polygon,
                            reading_order_rank=rk,
                        )
                        for rk, b in enumerate(kept_blocks)
                    ],
                    deform=res.deform,
                    image_width=res.image_width,
                    image_height=res.image_height,
                    elapsed_ms=res.elapsed_ms,
                )
        return res


class UzhiLayoutV31Detector(UzhiLayoutV1Detector):
    """CPU ONNX wrapper for self-developed Apache-2.0 ``Uzhi-Layout-v3.1`` (``perclass_int8`` / ``pcsafe_v2_int8``)."""

    model_version: str = "v3.1"

    def __init__(
        self,
        onnx_path: str | Path = DEFAULT_UZHI_LAYOUT_V31_ONNX,
        *,
        img_size: int = 960,
        num_threads: int = 4,
        providers: Sequence[str] = ("CPUExecutionProvider",),
        class_thresholds: Mapping[str, float] | None = None,
        apply_nms: bool = True,
        ro_profile: str | None = None,
        apply_fine_deskew_guard: bool = True,
        apply_table_side_trim: bool = True,
    ) -> None:
        super().__init__(
            onnx_path=onnx_path,
            img_size=img_size,
            num_threads=num_threads,
            providers=providers,
            class_thresholds=class_thresholds,
            apply_nms=apply_nms,
            ro_profile=ro_profile,
            apply_fine_deskew_guard=apply_fine_deskew_guard,
            apply_table_side_trim=apply_table_side_trim,
        )


def _normalize_sidecar_response(data: Mapping[str, Any], image_width: int, image_height: int) -> LayoutPageResult:
    """Parse either native ``Uzhi-Layout-v1`` sidecar schema or canonical ``LayoutPageResult`` JSON."""
    raw_blocks = data.get("blocks") or []
    blocks: list[LayoutBlock] = []
    for idx, b in enumerate(raw_blocks):
        if not isinstance(b, Mapping):
            continue
        if "category" in b and "polygon" in b:
            blocks.append(LayoutBlock.from_dict(b))
            continue
        raw_cls = str(b.get("block_type") or b.get("label") or "text")
        canon_cls = UZHI_TO_CANONICAL_CATEGORY.get(raw_cls, raw_cls)
        poly_raw = b.get("polygon_px") or b.get("polygon") or ()
        if poly_raw:
            poly = tuple((float(p[0]), float(p[1])) for p in poly_raw)
        else:
            bn = b.get("bbox_norm") or (0.0, 0.0, 0.0, 0.0)
            x0, y0, x1, y1 = (
                float(bn[0]) * image_width,
                float(bn[1]) * image_height,
                float(bn[2]) * image_width,
                float(bn[3]) * image_height,
            )
            poly = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        blocks.append(
            LayoutBlock(
                category=canon_cls,
                label=raw_cls,
                confidence=float(b.get("confidence", b.get("score", 0.0))),
                polygon=poly,
                reading_order_rank=int(b.get("reading_order_rank", idx)),
            )
        )
    return LayoutPageResult(
        blocks=blocks,
        deform=DeformPrediction.from_dict(data.get("deform")),
        image_width=int(data.get("w", image_width)),
        image_height=int(data.get("h", image_height)),
        elapsed_ms=float(data.get("elapsed_ms", 0.0)),
    )


class HTTPUzhiLayoutV1Client:
    """Zero-dependency HTTP client for a remote ``Uzhi-Layout-v1`` sidecar (``POST /detect``)."""

    def __init__(
        self,
        endpoint_url: str,
        *,
        timeout_s: float = 60.0,
        api_key: str = "",
        max_retries: int = 2,
    ) -> None:
        url = (endpoint_url or "").strip()
        if not url:
            raise ValueError("endpoint_url must not be empty")
        self.endpoint_url = url
        self.timeout_s = max(1.0, float(timeout_s))
        self.api_key = api_key
        self.max_retries = max(0, int(max_retries))

    def detect(self, image: Image.Image, *, conf_threshold: float = 0.30) -> LayoutPageResult:
        t0 = time.perf_counter()
        if image.width < 8 or image.height < 8:
            return LayoutPageResult(blocks=[], image_width=image.width, image_height=image.height, elapsed_ms=0.0)
        rgb, owns_rgb = _to_rgb_safe(image)
        try:
            w, h = rgb.size
            buf = io.BytesIO()
            rgb.save(buf, format="PNG", compress_level=1)
        finally:
            if owns_rgb:
                rgb.close()

        payload = {
            "image_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
            "conf_threshold": float(conf_threshold),
        }
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self.endpoint_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        data: Any = None
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                with _NO_PROXY_OPENER.open(req, timeout=self.timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(0.4 * (2**attempt))
                    continue
                raise
        if data is None and last_exc is not None:
            raise last_exc
        res = _normalize_sidecar_response(data if isinstance(data, Mapping) else {}, image_width=w, image_height=h)
        if res.elapsed_ms <= 0.0:
            res.elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return res


def create_layout_detector(
    *,
    backend: str = "uzhi_layout_v1",
    onnx_path: str | Path | None = None,
    endpoint_url: str | None = None,
    num_threads: int = 4,
    providers: Sequence[str] = ("CPUExecutionProvider",),
    timeout_s: float = 60.0,
    api_key: str = "",
    ro_profile: str | None = None,
    variant: str | None = None,
    search_dirs: Sequence[str | Path] | None = None,
) -> UzhiLayoutV1Detector | HTTPUzhiLayoutV1Client | PPDocLayoutV4Detector | HTTPPPDocLayoutV4Client:
    """Unified factory selecting ``uzhi_layout_v31`` / ``uzhi_layout_v1`` (default) or legacy ``pp_doclayout_v4``.

    When ``onnx_path`` is omitted for an Uzhi backend, searches default lookup paths for
    ``Uzhi-Layout-v3.1`` (``perclass_int8`` / ``pcsafe_v2_int8``) before falling back to
    ``Uzhi-Layout-v1`` so deployments upgrading weights gain ``v3.1`` automatically while
    remaining 100% backward-compatible when ``v3.1`` ONNX is not present.
    """
    raw_backend = (backend or "uzhi_layout_v1").strip().lower()
    norm = normalize_layout_backend(raw_backend)
    if norm in ("uzhi_layout_v31", "uzhi_layout_v1"):
        if endpoint_url:
            return HTTPUzhiLayoutV1Client(endpoint_url, timeout_s=timeout_s, api_key=api_key)
        is_v31 = norm == "uzhi_layout_v31"
        resolved_onnx: str | Path
        if onnx_path is not None:
            resolved_onnx = onnx_path
        else:
            found_v31 = resolve_default_uzhi_layout_onnx(
                backend=raw_backend,
                variant=variant,
                search_dirs=search_dirs,
                include_v1_fallback=False,
            )
            if found_v31 is not None:
                resolved_onnx = found_v31
                is_v31 = True
            else:
                found_v1 = resolve_default_uzhi_layout_onnx(
                    backend=raw_backend,
                    variant=variant,
                    search_dirs=search_dirs,
                    include_v1_fallback=True,
                )
                if found_v1 is not None:
                    resolved_onnx = found_v1
                    is_v31 = False
                elif is_v31:
                    prefer_pcsafe = ("pcsafe" in raw_backend) or ("pcsafe" in (variant or "").strip().lower())
                    fallback_name = (
                        UZHI_LAYOUT_V31_PCSAFE_FILENAMES[0]
                        if prefer_pcsafe
                        else UZHI_LAYOUT_V31_DEFAULT_FILENAMES[0]
                    )
                    resolved_onnx = Path(os.environ.get("UZHI_LAYOUT_V31_ONNX", fallback_name))
                else:
                    resolved_onnx = DEFAULT_UZHI_LAYOUT_V1_ONNX
        detector_cls = UzhiLayoutV31Detector if is_v31 else UzhiLayoutV1Detector
        return detector_cls(
            onnx_path=resolved_onnx,
            num_threads=num_threads,
            providers=providers,
            ro_profile=ro_profile,
        )
    if norm == "pp_doclayout_v4":
        if endpoint_url:
            return HTTPPPDocLayoutV4Client(endpoint_url, timeout_s=timeout_s, api_key=api_key)
        if onnx_path is None:
            raise ValueError("onnx_path is required for local pp_doclayout_v4 backend")
        return PPDocLayoutV4Detector(onnx_path=onnx_path, num_threads=num_threads, providers=providers)
    raise ValueError(
        f"Unsupported layout backend: {backend!r} "
        "(expected 'uzhi_layout_v31', 'uzhi_layout_v1', or 'pp_doclayout_v4')"
    )


def serve_uzhi_layout_v1_sidecar(
    *,
    onnx_path: str | Path = DEFAULT_UZHI_LAYOUT_V1_ONNX,
    host: str = "127.0.0.1",
    port: int = 42198,
    num_threads: int = 4,
    ro_profile: str | None = None,
) -> None:
    """Run a standalone Apache-2.0 HTTP sidecar serving ``GET /health`` and ``POST /detect``."""
    detector = UzhiLayoutV1Detector(onnx_path=onnx_path, num_threads=num_threads, ro_profile=ro_profile)
    detector._ensure_session()

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: Mapping[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": "Uzhi-Layout-v1",
                        "head_mode": detector.head_mode,
                        "img_size": detector.img_size,
                        "ro_profile": detector.ro_profile,
                        "onnx": str(detector.onnx_path),
                    },
                )
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.path != "/detect":
                self._send_json(404, {"error": "not_found"})
                return
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            conf = float(body.get("conf_threshold", 0.30))
            with Image.open(io.BytesIO(base64.b64decode(body["image_b64"]))) as im:
                res = detector.detect(im, conf_threshold=conf)
            self._send_json(200, res.to_dict())

        def log_message(self, fmt: str, *a: Any) -> None:
            return

    srv = ThreadingHTTPServer((host, int(port)), _Handler)
    srv.serve_forever()


__all__ = [
    "DEFAULT_UZHI_LAYOUT_SEARCH_DIRS",
    "DEFAULT_UZHI_LAYOUT_V1_ONNX",
    "DEFAULT_UZHI_LAYOUT_V31_ONNX",
    "DEFAULT_UZHI_RO_DECODER",
    "HTTPUzhiLayoutV1Client",
    "PP_DOCLAYOUT_V4_ALIASES",
    "UZHI_DEFORM_SCALES",
    "UZHI_LAYOUT_21_CLASSES",
    "UZHI_LAYOUT_RO_DECODER_ENV",
    "UZHI_LAYOUT_V1_ALIASES",
    "UZHI_LAYOUT_V1_DEFAULT_FILENAMES",
    "UZHI_LAYOUT_V31_ALIASES",
    "UZHI_LAYOUT_V31_DEFAULT_FILENAMES",
    "UZHI_LAYOUT_V31_PCSAFE_FILENAMES",
    "UZHI_TO_CANONICAL_CATEGORY",
    "UzhiLayoutV1Detector",
    "UzhiLayoutV31Detector",
    "create_layout_detector",
    "decode_uzhi_d2ro_graph_v3",
    "decode_uzhi_d2ro_order",
    "decode_uzhi_d2ro_v56_map",
    "is_uzhi_layout_backend",
    "normalize_layout_backend",
    "postprocess_uzhi_layout_v1_outputs",
    "resolve_default_uzhi_layout_onnx",
    "resolve_uzhi_ro_profile",
    "serve_uzhi_layout_v1_sidecar",
    "should_apply_fine_deskew",
    "trim_table_box_side_overshoot",
]
