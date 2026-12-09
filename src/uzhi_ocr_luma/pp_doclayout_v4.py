"""Apache-2.0 PP-DocLayoutV4 ONNX CPU layout detector wrapper and safe visual chrome masking.

Provides a lightweight (~33M params, CPU-only) layout sidecar around
``PaddlePaddle/PP-DocLayoutV4_onnx`` (Apache-2.0) for the opt-in 1.5-Stage Adaptive Hybrid
parsing mode (``pipeline_mode="adaptive_1p5"``):

1. 25 fine-grained layout classes with 4-corner polygons;
2. Exact D2RO dual-relation neural reading-order decoder with cycle breaking;
3. Built-in geometric ``deform`` head (``roll_deg``, ``quadrant_prob``, ``shear_deg``,
   ``keystone_h``, ``keystone_v``);
4. Safe visual running-chrome masking (``mask_running_chrome_image``) with strict
   zero-body-overlap guard (``IoU < 0.05``, ``area <= 20%``, 75th-percentile local
   paper fill) and gated CIELAB yellowed-paper enhancement;
5. Lazy ``onnxruntime`` import so core ``uzhi-ocr-luma`` installations run with zero extra
   runtime dependencies when local ONNX inference is unused.
"""

from __future__ import annotations

import base64
import heapq
import io
import json
import os
import queue
import threading
import time
import urllib.request
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

try:
    import cv2  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore[assignment]

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

PPDOCV4_LABELS: tuple[str, ...] = (
    "abstract",
    "algorithm",
    "aside_text",
    "chart",
    "content",
    "display_formula",
    "doc_title",
    "figure_title",
    "footer",
    "footer_image",
    "footnote",
    "formula_number",
    "header",
    "header_image",
    "image",
    "inline_formula",
    "number",
    "paragraph_title",
    "reference",
    "reference_content",
    "seal",
    "table",
    "text",
    "vertical_text",
    "vision_footnote",
)

PPDOCV4_DEFAULT_CLASS_THRESHOLDS: dict[str, float] = {
    "abstract": 0.45,
    "algorithm": 0.45,
    "aside_text": 0.45,
    "chart": 0.50,
    "content": 0.45,
    "display_formula": 0.42,
    "doc_title": 0.45,
    "figure_title": 0.48,
    "footer": 0.45,
    "footer_image": 0.45,
    "footnote": 0.45,
    "formula_number": 0.45,
    "header": 0.45,
    "header_image": 0.45,
    "image": 0.50,
    "inline_formula": 1.01,
    "number": 0.45,
    "paragraph_title": 0.45,
    "reference": 0.45,
    "reference_content": 0.45,
    "seal": 0.50,
    "table": 0.45,
    "text": 0.45,
    "vertical_text": 0.48,
    "vision_footnote": 0.48,
}

PPDOCV4_CATEGORY_PRIORITY: dict[str, int] = {
    "table": 5,
    "display_formula": 4,
    "algorithm": 3,
    "doc_title": 2,
    "paragraph_title": 2,
    "text": 2,
    "abstract": 2,
    "content": 2,
    "reference": 2,
    "reference_content": 2,
    "figure_title": 2,
    "seal": 2,
    "chart": 1,
    "image": 1,
}

RUNNING_CHROME_CLASSES: frozenset[str] = frozenset(
    {"header", "header_image", "footer", "footer_image", "number"}
)

PROTECTED_BODY_CLASSES: frozenset[str] = frozenset(
    c for c in PPDOCV4_LABELS if c not in RUNNING_CHROME_CLASSES and c != "inline_formula"
)


@dataclass(frozen=True)
class DeformPrediction:
    """Geometric deformation head output from PP-DocLayoutV4 or Uzhi-Layout-v1."""

    roll_deg: float = 0.0
    quadrant_prob: float = 0.0
    shear_deg: float = 0.0
    keystone_h: float = 0.0
    keystone_v: float = 0.0
    curve_amp_x: float = 0.0
    curve_amp_y: float = 0.0

    @property
    def quadrant_deg(self) -> int:
        return int(round(self.roll_deg / 90.0) * 90) % 360

    @property
    def curve_3d_mag(self) -> float:
        return float((self.curve_amp_x**2 + self.curve_amp_y**2) ** 0.5)

    def needs_90_rotation(self, prob_thresh: float = 0.90) -> bool:
        return self.quadrant_prob >= float(prob_thresh) and self.quadrant_deg in (90, 180, 270)

    def needs_skew_correction(self, skew_deg_thresh: float = 5.0, prob_thresh: float = 0.90) -> bool:
        if self.needs_90_rotation(prob_thresh=prob_thresh):
            return False
        return float(skew_deg_thresh) <= abs(self.roll_deg) < 45.0

    def to_dict(self) -> dict[str, float]:
        out = {
            "roll_deg": round(float(self.roll_deg), 4),
            "quadrant_prob": round(float(self.quadrant_prob), 5),
            "shear_deg": round(float(self.shear_deg), 4),
            "keystone_h": round(float(self.keystone_h), 5),
            "keystone_v": round(float(self.keystone_v), 5),
        }
        if self.curve_amp_x != 0.0 or self.curve_amp_y != 0.0:
            out["curve_amp_x"] = round(float(self.curve_amp_x), 5)
            out["curve_amp_y"] = round(float(self.curve_amp_y), 5)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> DeformPrediction:
        if not data:
            return cls()
        return cls(
            roll_deg=float(data.get("roll_deg", 0.0)),
            quadrant_prob=float(data.get("quadrant_prob", 0.0)),
            shear_deg=float(data.get("shear_deg", 0.0)),
            keystone_h=float(data.get("keystone_h", data.get("kx", 0.0))),
            keystone_v=float(data.get("keystone_v", data.get("ky", 0.0))),
            curve_amp_x=float(data.get("curve_amp_x", 0.0)),
            curve_amp_y=float(data.get("curve_amp_y", 0.0)),
        )


@dataclass(frozen=True)
class PPDocLayoutV4Block:
    """Single detected PP-DocLayoutV4 region with 4-corner polygon & D2RO reading-order rank."""

    category: str
    confidence: float
    polygon: tuple[tuple[float, float], ...]
    reading_order_rank: int = 0
    label: str = ""

    def __post_init__(self) -> None:
        if not self.label:
            object.__setattr__(self, "label", self.category)

    def aabb(self, img_w: int, img_h: int) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = quad_to_aabb(self.polygon, img_w, img_h)
        ix1 = max(0, min(img_w, int(round(x1))))
        iy1 = max(0, min(img_h, int(round(y1))))
        ix2 = max(ix1 + 1, min(img_w, int(round(x2))))
        iy2 = max(iy1 + 1, min(img_h, int(round(y2))))
        return ix1, iy1, ix2, iy2

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "label": self.label or self.category,
            "confidence": round(float(self.confidence), 5),
            "polygon": [[round(float(x), 2), round(float(y), 2)] for x, y in self.polygon],
            "reading_order_rank": int(self.reading_order_rank),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PPDocLayoutV4Block:
        cat = str(data.get("category") or data.get("label") or "text")
        poly = tuple((float(p[0]), float(p[1])) for p in data.get("polygon", ()))
        return cls(
            category=cat,
            label=str(data.get("label") or cat),
            confidence=float(data.get("confidence", data.get("score", 0.0))),
            polygon=poly,
            reading_order_rank=int(data.get("reading_order_rank", 0)),
        )


@dataclass
class LayoutPageResult:
    """Full-page PP-DocLayoutV4 inference output."""

    blocks: list[PPDocLayoutV4Block] = field(default_factory=list)
    deform: DeformPrediction = field(default_factory=DeformPrediction)
    image_width: int = 0
    image_height: int = 0
    elapsed_ms: float = 0.0

    def blocks_by_category(
        self,
        category: str | Sequence[str],
        *,
        min_conf: float = 0.0,
    ) -> list[PPDocLayoutV4Block]:
        cats = {category} if isinstance(category, str) else set(category)
        return [b for b in self.blocks if b.category in cats and b.confidence >= float(min_conf)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "blocks": [b.to_dict() for b in self.blocks],
            "deform": self.deform.to_dict(),
            "w": int(self.image_width),
            "h": int(self.image_height),
            "elapsed_ms": round(float(self.elapsed_ms), 2),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        image_width: int = 0,
        image_height: int = 0,
    ) -> LayoutPageResult:
        raw_blocks = data.get("blocks") or []
        blocks = [PPDocLayoutV4Block.from_dict(b) for b in raw_blocks if isinstance(b, Mapping)]
        return cls(
            blocks=blocks,
            deform=DeformPrediction.from_dict(data.get("deform")),
            image_width=int(data.get("w", image_width)),
            image_height=int(data.get("h", image_height)),
            elapsed_ms=float(data.get("elapsed_ms", 0.0)),
        )


@dataclass(frozen=True)
class ChromeMaskReport:
    """Telemetry from ``mask_running_chrome_image``."""

    masked_count: int
    skipped_overlap_count: int
    skipped_area_count: int
    masked_categories: tuple[str, ...] = ()


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def quad_to_aabb(
    pts: Sequence[Sequence[float]] | np.ndarray,
    img_w: int,
    img_h: int,
) -> tuple[float, float, float, float]:
    """Convert polygon vertices into a clipped float AABB ``(x1, y1, x2, y2)``."""
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if arr.size == 0:
        return 0.0, 0.0, 0.0, 0.0
    xs = np.clip(arr[:, 0], 0.0, float(max(0, img_w)))
    ys = np.clip(arr[:, 1], 0.0, float(max(0, img_h)))
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def aabb_iou_and_ioa(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float]:
    """Return ``(iou, inter / area_a, inter / area_b)`` for two AABBs."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0, 0.0, 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, area_a + area_b - inter), inter / area_a, inter / area_b


def _build_successor_chains(
    global_prec: np.ndarray,
    direct_succ: np.ndarray,
    succ_logit_thresh: float,
) -> dict[int, tuple[int, float]]:
    n = global_prec.shape[0]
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
    return out_edge


def _break_cycles(n: int, out_edge: dict[int, tuple[int, float]]) -> None:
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
                nxt_info = out_edge.get(cur)
                if nxt_info is None:
                    cur = None
                    break
                nxt, _ = nxt_info
                if state[nxt] == 1:
                    cyc = path[path.index(nxt) :]
                    weakest = min((out_edge[x][1], x) for x in cyc)
                    break
                cur = nxt
            for node in path:
                state[node] = 2
            if weakest is not None:
                break
        if weakest is None:
            return
        del out_edge[weakest[1]]


def _sort_connected_components(
    n: int,
    out_edge: dict[int, tuple[int, float]],
    g_score: np.ndarray,
    tie_keys: Sequence[tuple[float, float, int]],
) -> list[list[int]]:
    undir: dict[int, list[int]] = defaultdict(list)
    for u, (v, _) in out_edge.items():
        undir[u].append(v)
        undir[v].append(u)
    visited = [False] * n
    components: list[list[int]] = []
    for i in range(n):
        if visited[i]:
            continue
        comp: list[int] = []
        stack = [i]
        visited[i] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for nb in undir[u]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        comp_set = set(comp)
        indeg = {x: 0 for x in comp}
        for x in comp:
            if x in out_edge and out_edge[x][0] in comp_set:
                indeg[out_edge[x][0]] += 1
        heap: list[tuple[float, tuple[float, float, int], int]] = []
        for x in comp:
            if indeg[x] == 0:
                heapq.heappush(heap, (-float(g_score[x]), tie_keys[x], x))
        ordered: list[int] = []
        while heap:
            _, _, x = heapq.heappop(heap)
            ordered.append(x)
            if x in out_edge and out_edge[x][0] in comp_set:
                y = out_edge[x][0]
                indeg[y] -= 1
                if indeg[y] == 0:
                    heapq.heappush(heap, (-float(g_score[y]), tie_keys[y], y))
        components.append(ordered)
    return components


def decode_d2ro_order(
    global_prec: np.ndarray,
    direct_succ: np.ndarray,
    tie_keys: Sequence[tuple[float, float, int]],
    succ_logit_thresh: float = 0.0,
) -> list[int]:
    """Decode exact D2RO dual-relation reading order from global & local logits."""
    n = int(global_prec.shape[0])
    if n <= 1:
        return list(range(n))
    g_prob = _sigmoid(global_prec)
    g_score = np.sum(g_prob, axis=1) - np.diag(g_prob)
    out_edge = _build_successor_chains(global_prec, direct_succ, float(succ_logit_thresh))
    _break_cycles(n, out_edge)
    components = _sort_connected_components(n, out_edge, g_score, tie_keys)
    m = len(components)
    if m == 1:
        return components[0]
    comp_votes = np.zeros((m, m), dtype=np.float64)
    for a in range(m):
        for b in range(m):
            if a != b:
                comp_votes[a, b] = float(np.mean(g_prob[np.ix_(components[a], components[b])]))
    comp_score = np.sum(comp_votes, axis=1)
    comp_order = sorted(range(m), key=lambda c: (-float(comp_score[c]), tie_keys[components[c][0]]))
    final: list[int] = []
    for c in comp_order:
        final.extend(components[c])
    return final


def postprocess_ppdoclayout_v4_outputs(
    f0: np.ndarray,
    f2: np.ndarray,
    f3: np.ndarray,
    f4: np.ndarray,
    f5: np.ndarray,
    img_w: int,
    img_h: int,
    *,
    conf_threshold: float = 0.30,
    class_thresholds: Mapping[str, float] | None = None,
    elapsed_ms: float = 0.0,
) -> LayoutPageResult:
    """Decode raw PP-DocLayoutV4 ONNX tensors into a structured ``LayoutPageResult``."""
    thresholds = class_thresholds if class_thresholds is not None else PPDOCV4_DEFAULT_CLASS_THRESHOLDS
    raw_cands: list[dict[str, Any]] = []
    for row_idx in range(int(f0.shape[0])):
        cls_id = int(round(float(f0[row_idx, 0])))
        score = float(f0[row_idx, 1])
        if cls_id < 0 or cls_id >= len(PPDOCV4_LABELS):
            continue
        raw_label = PPDOCV4_LABELS[cls_id]
        if score < max(float(conf_threshold), float(thresholds.get(raw_label, 0.45))):
            continue
        pts = f0[row_idx, 2:10].reshape(4, 2).astype(np.float64)
        pts[:, 0] = np.clip(pts[:, 0], 0.0, float(img_w))
        pts[:, 1] = np.clip(pts[:, 1], 0.0, float(img_h))
        aabb = quad_to_aabb(pts, img_w, img_h)
        if (aabb[2] - aabb[0]) < 3.0 or (aabb[3] - aabb[1]) < 3.0:
            continue
        raw_cands.append(
            {
                "q_idx": int(f2[0, row_idx]),
                "label": raw_label,
                "score": score,
                "pts": pts,
                "aabb": aabb,
                "prio": PPDOCV4_CATEGORY_PRIORITY.get(raw_label, 2),
            }
        )

    raw_cands.sort(key=lambda c: c["score"], reverse=True)
    kept: list[dict[str, Any]] = []
    for cand in raw_cands:
        drop = False
        for prev in kept:
            iou, ioa_cand, _ = aabb_iou_and_ioa(cand["aabb"], prev["aabb"])
            if cand["label"] == prev["label"]:
                if iou >= 0.45 or ioa_cand >= 0.85:
                    drop = True
                    break
            elif iou >= 0.65 or (ioa_cand >= 0.88 and cand["prio"] <= prev["prio"]):
                drop = True
                break
        if not drop:
            kept.append(cand)

    if len(kept) > 1:
        q_idx = np.array([c["q_idx"] for c in kept], dtype=np.int64)
        tie_keys = [
            (round(c["aabb"][1] / max(1.0, float(img_h)), 4), round(c["aabb"][0] / max(1.0, float(img_w)), 4), i)
            for i, c in enumerate(kept)
        ]
        order = decode_d2ro_order(f3[0][np.ix_(q_idx, q_idx)], f4[0][np.ix_(q_idx, q_idx)], tie_keys)
        kept = [kept[i] for i in order]

    blocks = [
        PPDocLayoutV4Block(
            category=c["label"],
            label=c["label"],
            confidence=round(float(c["score"]), 5),
            polygon=tuple((round(float(x), 2), round(float(y), 2)) for x, y in c["pts"]),
            reading_order_rank=rank,
        )
        for rank, c in enumerate(kept)
    ]
    deform = DeformPrediction(
        roll_deg=round(float(f5[0, 0]), 4),
        quadrant_prob=round(float(f5[0, 1]), 5),
        shear_deg=round(float(f5[0, 2]), 4),
        keystone_h=round(float(f5[0, 3]), 5),
        keystone_v=round(float(f5[0, 4]), 5),
    )
    return LayoutPageResult(
        blocks=blocks,
        deform=deform,
        image_width=int(img_w),
        image_height=int(img_h),
        elapsed_ms=round(float(elapsed_ms), 2),
    )


def _sample_local_paper_color(
    arr_rgb: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    ring_px: int = 8,
    percentile: float = 75.0,
) -> tuple[int, int, int]:
    h, w = arr_rgb.shape[:2]
    x1, y1, x2, y2 = box
    patch = arr_rgb[max(0, y1 - ring_px) : min(h, y2 + ring_px), max(0, x1 - ring_px) : min(w, x2 + ring_px)]
    if patch.size == 0:
        return (255, 255, 255)
    vals = np.percentile(patch.reshape(-1, 3), percentile, axis=0)
    return (
        int(np.clip(round(float(vals[0])), 0, 255)),
        int(np.clip(round(float(vals[1])), 0, 255)),
        int(np.clip(round(float(vals[2])), 0, 255)),
    )


def mask_running_chrome_image(
    image: Image.Image,
    layout_result: LayoutPageResult,
    *,
    chrome_classes: frozenset[str] = RUNNING_CHROME_CLASSES,
    protected_classes: frozenset[str] = PROTECTED_BODY_CLASSES,
    min_confidence: float = 0.45,
    max_body_iou: float = 0.05,
    max_box_area_ratio: float = 0.20,
    margin_px: int = 3,
    fill_percentile: float = 75.0,
) -> tuple[Image.Image, ChromeMaskReport]:
    """Visually mask running headers/footers/page numbers with strict zero-body-overlap guard."""
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    w, h = rgb.size
    page_area = float(max(1, w * h))
    protected = [
        quad_to_aabb(b.polygon, w, h)
        for b in layout_result.blocks
        if b.category in protected_classes and b.confidence >= 0.35
    ]

    safe_boxes: list[tuple[PPDocLayoutV4Block, tuple[int, int, int, int]]] = []
    skipped_overlap = 0
    skipped_area = 0
    for blk in layout_result.blocks:
        if blk.category not in chrome_classes or blk.confidence < float(min_confidence):
            continue
        aabb = quad_to_aabb(blk.polygon, w, h)
        box_area = max(0.0, (aabb[2] - aabb[0]) * (aabb[3] - aabb[1]))
        if box_area <= 0.0 or (box_area / page_area) > float(max_box_area_ratio):
            skipped_area += 1
            continue
        if any(max(iou, ioa_b) >= float(max_body_iou) for iou, _, ioa_b in (aabb_iou_and_ioa(aabb, pb) for pb in protected)):
            skipped_overlap += 1
            continue
        pad = max(0, int(margin_px))
        safe_boxes.append(
            (
                blk,
                (
                    max(0, int(np.floor(aabb[0])) - pad),
                    max(0, int(np.floor(aabb[1])) - pad),
                    min(w, int(np.ceil(aabb[2])) + pad),
                    min(h, int(np.ceil(aabb[3])) + pad),
                ),
            )
        )

    if not safe_boxes:
        return rgb, ChromeMaskReport(0, skipped_overlap, skipped_area, ())

    out = rgb.copy()
    arr_rgb = np.asarray(out, dtype=np.uint8)
    draw = ImageDraw.Draw(out)
    cats: list[str] = []
    for blk, box in safe_boxes:
        draw.rectangle(box, fill=_sample_local_paper_color(arr_rgb, box, percentile=fill_percentile))
        cats.append(blk.category)
    return out, ChromeMaskReport(len(safe_boxes), skipped_overlap, skipped_area, tuple(cats))


def enhance_yellowed_paper_cielab(
    image: Image.Image,
    *,
    yellow_b_median_thresh: float = 138.0,
    dark_l_median_thresh: float = 180.0,
    low_contrast_l_std_thresh: float = 38.0,
    clip_limit: float = 2.0,
    tile_grid: tuple[int, int] = (8, 8),
) -> tuple[Image.Image, bool]:
    """Gated CIELAB contrast enhancement for aged/yellowed scans (bit-identical on clean white PDFs)."""
    if cv2 is None or image.width < 32 or image.height < 32:
        return image, False
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    owns_rgb = rgb is not image
    try:
        arr = np.asarray(rgb, dtype=np.uint8)
    finally:
        if owns_rgb:
            rgb.close()
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    med_l, med_b, std_l = float(np.median(l_ch)), float(np.median(b_ch)), float(np.std(l_ch))
    p90_l, p10_l = float(np.percentile(l_ch, 90)), float(np.percentile(l_ch, 10))
    is_yellowed = med_b >= float(yellow_b_median_thresh)
    is_dark_or_flat = med_l < float(dark_l_median_thresh) or (
        med_l < 235.0 and (p90_l - p10_l) < 85.0 and std_l < float(low_contrast_l_std_thresh)
    )
    if not (is_yellowed or is_dark_or_flat):
        return image, False
    l_eq = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid).apply(l_ch)
    if is_yellowed:
        b_shift = min(18.0, max(0.0, (med_b - 128.0) * 0.65))
        b_out = np.clip(b_ch.astype(np.float32) - b_shift, 0, 255).astype(np.uint8)
    else:
        b_out = b_ch
    out_rgb = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_out]), cv2.COLOR_LAB2RGB)
    return Image.fromarray(out_rgb, mode="RGB"), True


class PPDocLayoutV4Detector:
    """CPU ONNX wrapper for Apache-2.0 ``PP-DocLayoutV4_onnx`` with lazy ``onnxruntime`` import."""

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        num_threads: int = 4,
        pool_size: int | None = None,
        providers: Sequence[str] = ("CPUExecutionProvider",),
        class_thresholds: Mapping[str, float] | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.num_threads = max(1, int(num_threads))
        default_pool = min(4, max(1, (os.cpu_count() or 4) // 4))
        self.pool_size = max(1, int(pool_size)) if pool_size is not None else default_pool
        self.providers = list(providers)
        self.class_thresholds = (
            dict(class_thresholds) if class_thresholds is not None else dict(PPDOCV4_DEFAULT_CLASS_THRESHOLDS)
        )
        self._sess: Any = None
        self._lock = threading.Lock()
        self._session_pool: queue.LifoQueue[Any] = queue.LifoQueue(maxsize=self.pool_size)
        self._created_sessions = 0

    def _build_session(self) -> Any:
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"PP-DocLayoutV4 ONNX model not found: {self.onnx_path}")
        import onnxruntime as ort

        ort.set_default_logger_severity(3)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.num_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=self.providers)

    def _ensure_session(self) -> Any:
        if self._sess is None:
            with self._lock:
                if self._sess is None:
                    sess = self._build_session()
                    self._sess = sess
                    self._created_sessions = max(1, self._created_sessions)
                    try:
                        self._session_pool.put_nowait(sess)
                    except queue.Full:
                        pass
        return self._sess

    def _acquire_session(self) -> Any:
        try:
            return self._session_pool.get_nowait()
        except queue.Empty:
            pass
        need_new = False
        with self._lock:
            if self._created_sessions < self.pool_size:
                self._created_sessions += 1
                need_new = True
        if need_new:
            try:
                sess = self._build_session()
            except Exception:
                with self._lock:
                    self._created_sessions = max(0, self._created_sessions - 1)
                raise
            if self._sess is None:
                self._sess = sess
            return sess
        return self._session_pool.get()

    def _release_session(self, sess: Any) -> None:
        try:
            self._session_pool.put_nowait(sess)
        except queue.Full:
            pass

    def detect(self, image: Image.Image, *, conf_threshold: float = 0.30) -> LayoutPageResult:
        t0 = time.perf_counter()
        if image.width < 8 or image.height < 8:
            return LayoutPageResult(blocks=[], image_width=image.width, image_height=image.height, elapsed_ms=0.0)
        rgb = image if image.mode == "RGB" else image.convert("RGB")
        owns_rgb = rgb is not image
        try:
            w, h = rgb.size
            im_r = rgb.resize((800, 800), Image.Resampling.BILINEAR)
            try:
                arr = (np.asarray(im_r, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
            finally:
                im_r.close()
        finally:
            if owns_rgb:
                rgb.close()
        feeds = {
            "im_shape": np.array([[800.0, 800.0]], dtype=np.float32),
            "image": arr,
            "scale_factor": np.array([[800.0 / float(max(1, h)), 800.0 / float(max(1, w))]], dtype=np.float32),
        }
        sess = self._acquire_session()
        try:
            f0, _f1, f2, f3, f4, f5 = sess.run(None, feeds)
        finally:
            self._release_session(sess)
        return postprocess_ppdoclayout_v4_outputs(
            f0,
            f2,
            f3,
            f4,
            f5,
            w,
            h,
            conf_threshold=conf_threshold,
            class_thresholds=self.class_thresholds,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )


class HTTPPPDocLayoutV4Client:
    """Zero-dependency HTTP client for a remote PP-DocLayoutV4 sidecar (``POST /detect``)."""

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
        rgb = image if image.mode == "RGB" else image.convert("RGB")
        owns_rgb = rgb is not image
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
        res = LayoutPageResult.from_dict(data if isinstance(data, Mapping) else {}, image_width=w, image_height=h)
        if res.elapsed_ms <= 0.0:
            res.elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return res
