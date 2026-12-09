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
import heapq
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
from PIL import Image

from uzhi_ocr_luma.pp_doclayout_v4 import (
    DeformPrediction,
    HTTPPPDocLayoutV4Client,
    LayoutPageResult,
    PPDocLayoutV4Detector,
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

# Maps Uzhi-Layout-v1 native 21-class vocabulary to canonical AdaptiveHybrid1p5Engine categories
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
}

UZHI_DEFORM_SCALES: tuple[float, ...] = (35.0, 12.0, 0.25, 0.25, 0.15, 0.20)
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

DEFAULT_UZHI_LAYOUT_V1_ONNX = Path(os.environ.get("UZHI_LAYOUT_V1_ONNX", "uzhi_layout_v04.onnx"))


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


def decode_uzhi_d2ro_order(
    g_mat: np.ndarray,
    s_mat: np.ndarray,
    tie_keys: Sequence[tuple[float, float, int]],
) -> list[int]:
    """Decode neural D2RO reading order from global precedence and local successor logits."""
    n = int(g_mat.shape[0])
    if n <= 1:
        return list(range(n))
    g_prob = _sigmoid(g_mat)
    copeland = np.sum(g_prob, axis=1) - np.diag(g_prob)

    cands: list[tuple[float, int, int]] = []
    for i in range(n):
        row = np.asarray(s_mat[i], dtype=np.float64).copy()
        row[i] = -1e9
        j = int(np.argmax(row))
        if float(row[j]) > 0.0 and float(g_mat[i, j]) > 0.0:
            cands.append((float(row[j]), i, j))
    cands.sort(reverse=True)

    succ: dict[int, int] = {}
    pred: dict[int, int] = {}
    for _, i, j in cands:
        if i in succ or j in pred:
            continue
        cur = j
        cyc = False
        while cur in succ:
            cur = succ[cur]
            if cur == i:
                cyc = True
                break
        if not cyc:
            succ[i] = j
            pred[j] = i

    indeg = [0] * n
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in succ.items():
        adj[u].append(v)
        indeg[v] += 1

    heap: list[tuple[float, tuple[float, float, int], int]] = [
        (-float(copeland[i]), tie_keys[i], i) for i in range(n) if indeg[i] == 0
    ]
    heapq.heapify(heap)
    order: list[int] = []
    while heap:
        _, _, u = heapq.heappop(heap)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, (-float(copeland[v]), tie_keys[v], v))
    if len(order) < n:
        seen = set(order)
        rem = [i for i in range(n) if i not in seen]
        rem.sort(key=lambda i: (-float(copeland[i]), tie_keys[i]))
        order.extend(rem)
    return order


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

    n_cls = len(UZHI_LAYOUT_21_CLASSES)
    if logits0.shape[-1] == n_cls:
        probs = _sigmoid(logits0)
    else:
        probs = _softmax(logits0, axis=-1)[:, :n_cls]

    scores = probs.max(axis=-1)
    cls_ids = probs.argmax(axis=-1)
    base_thr = float(conf_threshold)

    cands: list[dict[str, Any]] = []
    for q_i in range(int(scores.shape[0])):
        sc = float(scores[q_i])
        raw_cls = UZHI_LAYOUT_21_CLASSES[int(cls_ids[q_i])]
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
                "bbox_norm": (x0, y0, x1, y1),
                "q8": q8,
                "confidence": sc,
            }
        )

    if apply_nms and len(cands) > 1:
        cands.sort(key=lambda c: c["confidence"], reverse=True)
        kept: list[dict[str, Any]] = []
        for c in cands:
            drop = False
            for p in kept:
                iou = _iou_xyxy(c["bbox_norm"], p["bbox_norm"])
                if c["raw_cls"] == p["raw_cls"]:
                    if c["raw_cls"] == "table":
                        # Multi-table friendly NMS: avoid collapsing stacked/adjacent tables via IoA
                        if iou >= 0.55:
                            drop = True
                            break
                    elif iou >= 0.50 or _ioa_a_in_b(c["bbox_norm"], p["bbox_norm"]) >= 0.85:
                        drop = True
                        break
                elif iou >= 0.75:
                    drop = True
                    break
            if not drop:
                kept.append(c)
        cands = kept

    blocks: list[LayoutBlock] = []
    if cands:
        if len(cands) > 1:
            q_ids = np.array([c["q_idx"] for c in cands], dtype=np.int64)
            tie_keys = [(c["bbox_norm"][1], c["bbox_norm"][0], i) for i, c in enumerate(cands)]
            order = decode_uzhi_d2ro_order(g0[np.ix_(q_ids, q_ids)], s0[np.ix_(q_ids, q_ids)], tie_keys)
            cands = [cands[i] for i in order]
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

    deform = DeformPrediction(
        roll_deg=round(float(dv[0] * UZHI_DEFORM_SCALES[0]), 4) if dv.size > 0 else 0.0,
        quadrant_prob=0.0,
        shear_deg=round(float(dv[1] * UZHI_DEFORM_SCALES[1]), 4) if dv.size > 1 else 0.0,
        keystone_h=round(float(dv[2] * UZHI_DEFORM_SCALES[2]), 5) if dv.size > 2 else 0.0,
        keystone_v=round(float(dv[3] * UZHI_DEFORM_SCALES[3]), 5) if dv.size > 3 else 0.0,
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


class UzhiLayoutV1Detector:
    """CPU ONNX wrapper for self-developed Apache-2.0 ``Uzhi-Layout-v1`` (v0.1–v0.4)."""

    def __init__(
        self,
        onnx_path: str | Path = DEFAULT_UZHI_LAYOUT_V1_ONNX,
        *,
        img_size: int = 800,
        num_threads: int = 4,
        providers: Sequence[str] = ("CPUExecutionProvider",),
        class_thresholds: Mapping[str, float] | None = None,
        apply_nms: bool = True,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.img_size = max(64, int(img_size))
        self.num_threads = max(1, int(num_threads))
        self.providers = list(providers)
        self.class_thresholds = dict(class_thresholds) if class_thresholds is not None else None
        self.apply_nms = bool(apply_nms)
        self.head_mode = "auto"
        self._sess: Any = None
        self._in_name: str = "image"
        self._lock = threading.Lock()

    def _ensure_session(self) -> Any:
        if self._sess is None:
            with self._lock:
                if self._sess is None:
                    if not self.onnx_path.is_file():
                        raise FileNotFoundError(f"Uzhi-Layout-v1 ONNX model not found: {self.onnx_path}")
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

    def detect(self, image: Image.Image, *, conf_threshold: float = 0.30) -> LayoutPageResult:
        """Run CPU Uzhi-Layout-v1 detection, D2RO reading order, and 6-DoF deform estimation."""
        t0 = time.perf_counter()
        if image.width < 8 or image.height < 8:
            return LayoutPageResult(blocks=[], image_width=image.width, image_height=image.height, elapsed_ms=0.0)
        sess = self._ensure_session()
        rgb, owns_rgb = _to_rgb_safe(image)
        try:
            w, h = rgb.size
            im_r = rgb.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
            try:
                arr = (np.asarray(im_r, dtype=np.float32) / 255.0).transpose(2, 0, 1)
                arr = ((arr - _IMAGENET_MEAN) / _IMAGENET_STD)[None, :, :, :]
            finally:
                im_r.close()
        finally:
            if owns_rgb:
                rgb.close()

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
) -> UzhiLayoutV1Detector | HTTPUzhiLayoutV1Client | PPDocLayoutV4Detector | HTTPPPDocLayoutV4Client:
    """Unified factory selecting self-developed ``uzhi_layout_v1`` (default) or legacy ``pp_doclayout_v4``."""
    norm = (backend or "uzhi_layout_v1").strip().lower()
    if norm in ("uzhi_layout_v1", "uzhi", "uzhi_v1", "uzhi_v04", "self"):
        if endpoint_url:
            return HTTPUzhiLayoutV1Client(endpoint_url, timeout_s=timeout_s, api_key=api_key)
        return UzhiLayoutV1Detector(
            onnx_path=onnx_path or DEFAULT_UZHI_LAYOUT_V1_ONNX,
            num_threads=num_threads,
            providers=providers,
        )
    if norm in ("pp_doclayout_v4", "ppdocv4", "pp_v4"):
        if endpoint_url:
            return HTTPPPDocLayoutV4Client(endpoint_url, timeout_s=timeout_s, api_key=api_key)
        if onnx_path is None:
            raise ValueError("onnx_path is required for local pp_doclayout_v4 backend")
        return PPDocLayoutV4Detector(onnx_path=onnx_path, num_threads=num_threads, providers=providers)
    raise ValueError(f"Unsupported layout backend: {backend!r} (expected 'uzhi_layout_v1' or 'pp_doclayout_v4')")


def serve_uzhi_layout_v1_sidecar(
    *,
    onnx_path: str | Path = DEFAULT_UZHI_LAYOUT_V1_ONNX,
    host: str = "127.0.0.1",
    port: int = 42198,
    num_threads: int = 4,
) -> None:
    """Run a standalone Apache-2.0 HTTP sidecar serving ``GET /health`` and ``POST /detect``."""
    detector = UzhiLayoutV1Detector(onnx_path=onnx_path, num_threads=num_threads)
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
    "DEFAULT_UZHI_LAYOUT_V1_ONNX",
    "HTTPUzhiLayoutV1Client",
    "UZHI_DEFORM_SCALES",
    "UZHI_LAYOUT_21_CLASSES",
    "UZHI_TO_CANONICAL_CATEGORY",
    "UzhiLayoutV1Detector",
    "create_layout_detector",
    "decode_uzhi_d2ro_order",
    "postprocess_uzhi_layout_v1_outputs",
    "serve_uzhi_layout_v1_sidecar",
]
