"""OpenAI-compatible vLLM client for Uzhi-OCR Luma 3.1 (Pure 1-Pass default + opt-in 1.5-Stage Adaptive Hybrid)."""

from __future__ import annotations

import asyncio
import base64
import collections
import importlib.util
import io
import json
import re
import shutil
import threading
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pypdfium2 as pdfium
from PIL import Image

from uzhi_ocr_luma.config import PDFIUM_RENDER_LOCK, UzhiOCRLumaConfig

Image.MAX_IMAGE_PIXELS = None

SUPPORTED_INPUT_SUFFIXES: frozenset[str] = frozenset(
    {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
)

DEFAULT_PROMPTS: dict[str, str] = {
    "document_markdown": (
        "Extract all readable content from the image in natural human reading order and output "
        "the result as a single Markdown document. For charts or images, represent them using an "
        'HTML image tag: <img src="images/bbox_{left}_{top}_{right}_{bottom}.jpg" />, where left, '
        "top, right, bottom are bounding box coordinates scaled to [0, 1000). Format formulas as "
        "LaTeX. Format tables as HTML: <table>...</table>. Transcribe all other text as standard "
        "Markdown. Preserve the original text without translation or paraphrasing."
    ),
    "plain_ocr": (
        "Transcribe all readable text in the image in natural human reading order. "
        "Output plain text only without translation, paraphrasing, or explanations."
    ),
    "formula_recognition": (
        "Transcribe the mathematical formula in the image as valid LaTeX. "
        "Output only the LaTeX expression."
    ),
}


class _VLMText(str):
    """String subclass carrying OpenAI ``finish_reason`` per response without altering str semantics."""

    finish_reason: str

    def __new__(cls, text: str, *, finish_reason: str = "") -> _VLMText:
        obj = super().__new__(cls, text)
        obj.finish_reason = finish_reason
        return obj


def _to_rgb(image: Image.Image) -> Image.Image:
    if image.mode == "RGB":
        return image
    if image.mode in {"RGBA", "LA"}:
        bg = Image.new("RGB", image.size, (255, 255, 255))
        bg.paste(image, mask=image.getchannel("A"))
        return bg
    return image.convert("RGB")


def _resize_long_edge(image: Image.Image, max_edge: int) -> Image.Image:
    w, h = image.size
    longest = max(w, h)
    if max_edge <= 0 or longest <= max_edge:
        return image
    scale = max_edge / float(longest)
    return image.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)


def _image_to_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG", compress_level=1)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def load_document_images(raw_bytes: bytes, *, is_pdf: bool, dpi: int = 200) -> list[Image.Image]:
    """Rasterize PDF bytes or decode a single image into RGB PIL images."""
    if not is_pdf:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return [_to_rgb(img).copy()]
    with PDFIUM_RENDER_LOCK:
        doc = pdfium.PdfDocument(raw_bytes)
        images: list[Image.Image] = []
        try:
            scale = max(72, int(dpi)) / 72.0
            for idx in range(len(doc)):
                page = doc[idx]
                try:
                    bitmap = page.render(scale=scale)
                    try:
                        images.append(_to_rgb(bitmap.to_pil()).copy())
                    finally:
                        bitmap.close()
                finally:
                    page.close()
        finally:
            doc.close()
    return images


_TABLE_OPEN_RE = re.compile(r"<table(?:\s|>|$)", re.IGNORECASE)
_TABLE_CLOSE_RE = re.compile(r"</table\s*>", re.IGNORECASE)
_TABLE_CELL_TAG_RE = re.compile(r"<(?:td|tr|th)(?:\s|>|$)", re.IGNORECASE)


def _detect_inline_alpha_loop(text: str, *, min_repeats: int = 12, max_unit: int = 24) -> str | None:
    """Return a trailing repeating unit (1..max_unit) containing an alphabetic/CJK char repeated >= min_repeats times.

    Non-alphabetic runs (TOC dot leaders ``......``, underlines ``______``, rules ``------``,
    digits/account numbers ``000000000000``, indentation spaces) are explicitly excluded.
    """
    n = len(text)
    if n < min_repeats:
        return None
    max_p = min(max_unit, n // min_repeats)
    for p in range(1, max_p + 1):
        unit = text[n - p :]
        if not any(ch.isalpha() for ch in unit):
            continue
        start = n - p * min_repeats
        if text[start:n] == unit * min_repeats:
            return unit
    return None


class _StreamLoopGuard:
    """Detect degenerate non-table repetition loops during pure_1pass VLM streaming to abort early."""

    def __init__(self, *, max_line_repeats: int = 8, min_inline_repeats: int = 12) -> None:
        self._max_line_repeats = max(3, int(max_line_repeats))
        self._min_inline_repeats = max(6, int(min_inline_repeats))
        self._buf = ""
        self._buf_checked_len = 0
        self._line_start_offset = 0
        self._in_table = 0
        self._last_line: str | None = None
        self._repeat_run = 0
        self.aborted = False
        self.loop_line: str | None = None
        self.inline_unit: str | None = None
        self._inline_line_offset: int | None = None

    def _is_table_line(self, line: str) -> bool:
        if self._in_table > 0 or "|" in line:
            return True
        if "<" in line and (
            _TABLE_OPEN_RE.search(line)
            or _TABLE_CLOSE_RE.search(line)
            or _TABLE_CELL_TAG_RE.search(line)
        ):
            return True
        return False

    def _update_table_depth(self, line: str) -> None:
        if "<" not in line:
            return
        opens = len(_TABLE_OPEN_RE.findall(line))
        closes = len(_TABLE_CLOSE_RE.findall(line))
        if opens or closes:
            self._in_table = max(0, self._in_table + opens - closes)

    def feed(self, delta: str) -> bool:
        if not delta or self.aborted:
            return self.aborted
        self._buf += delta
        while "\n" in self._buf:
            ln, rest = self._buf.split("\n", 1)
            line_offset = self._line_start_offset
            self._line_start_offset += len(ln) + 1
            self._buf = rest
            self._buf_checked_len = 0
            in_tbl = self._is_table_line(ln)
            self._update_table_depth(ln)
            s = ln.strip()
            if not s:
                continue
            if not in_tbl:
                if s == self._last_line:
                    self._repeat_run += 1
                    if self._repeat_run >= self._max_line_repeats:
                        self.aborted = True
                        self.loop_line = s
                        return True
                else:
                    self._last_line = s
                    self._repeat_run = 1
                unit = _detect_inline_alpha_loop(s, min_repeats=self._min_inline_repeats)
                if unit is not None:
                    self.aborted = True
                    self.inline_unit = unit
                    self._inline_line_offset = line_offset
                    return True
            else:
                self._last_line = None
                self._repeat_run = 0
        # Bounded O(1) tail scan for unbounded single-line inline loops without newlines outside tables
        buf_len = len(self._buf)
        if (
            self._in_table == 0
            and buf_len >= self._min_inline_repeats
            and (buf_len - self._buf_checked_len) >= 16
        ):
            self._buf_checked_len = buf_len
            if "|" not in self._buf and not (
                "<" in self._buf
                and (
                    _TABLE_OPEN_RE.search(self._buf)
                    or _TABLE_CLOSE_RE.search(self._buf)
                    or _TABLE_CELL_TAG_RE.search(self._buf)
                )
            ):
                tail_win = self._buf[-384:] if buf_len > 384 else self._buf
                unit = _detect_inline_alpha_loop(tail_win, min_repeats=self._min_inline_repeats)
                if unit is not None:
                    self.aborted = True
                    self.inline_unit = unit
                    self._inline_line_offset = self._line_start_offset
                    return True
        return False

    def trim(self, text: str) -> str:
        """Trim ONLY the trailing repetition tail that triggered abort; never mutates earlier content."""
        if not self.aborted:
            return text
        if self.loop_line is not None:
            lines = text.splitlines()
            idx = len(lines) - 1
            seen_target = 0
            while idx >= 0:
                s = lines[idx].strip()
                if not s:
                    idx -= 1
                elif s == self.loop_line:
                    seen_target += 1
                    idx -= 1
                else:
                    break
            if seen_target > 1:
                prefix_lines = lines[: idx + 1]
                # Preserve exact blank separator lines between prefix and the single retained copy
                first_target = idx + 1
                while first_target < len(lines) and not lines[first_target].strip():
                    prefix_lines.append(lines[first_target])
                    first_target += 1
                if first_target < len(lines):
                    prefix_lines.append(lines[first_target])
                return "\n".join(prefix_lines)
            return text
        if self.inline_unit is not None:
            u = self.inline_unit
            off = max(0, min(len(text), self._inline_line_offset or 0))
            prefix = text[:off]
            tail = text[off:]
            # Collapse only trailing >= min_inline_repeats run of u inside the offending tail line
            pat = re.escape(u)
            m = re.search(rf"(?:{pat}){{{self._min_inline_repeats},}}", tail)
            if m is not None:
                return prefix + tail[: m.start()] + u
        return text


class UzhiOCRLumaClient:
    """Async & sync document parsing client for Uzhi-OCR Luma 3.1 (Pure 1-Pass default + opt-in 1.5-Stage)."""

    def __init__(
        self,
        config: UzhiOCRLumaConfig | None = None,
        *,
        call_vlm_override: Callable[[Image.Image, str], str] | None = None,
        layout_detector_override: Any | None = None,
        table_visual_scorer_override: Any | None = None,
        formula_renderer_override: Any | None = None,
    ) -> None:
        self.config = config or UzhiOCRLumaConfig()
        self._call_vlm_override = call_vlm_override
        self._layout_detector_override = layout_detector_override
        self._table_visual_scorer_override = table_visual_scorer_override
        self._formula_renderer_override = formula_renderer_override
        self._urls = [u.strip().rstrip("/") for u in self.config.vllm_url.split(",") if u.strip()]
        self._rr = 0
        self._cache_lock = threading.Lock()
        self._ppdoc_detectors: dict[str, Any] = {}
        self._uvdoc_dewarpers: dict[str, Any] = {}
        self._warned_degraded_runtime = False

    def __enter__(self) -> UzhiOCRLumaClient:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        return None

    def _next_url(self) -> str:
        url = self._urls[self._rr % len(self._urls)]
        self._rr += 1
        return url

    def resolve_prompt(self, prompt_or_key: str | None = None) -> str:
        key = (prompt_or_key or self.config.task_prompt or "document_markdown").strip()
        return DEFAULT_PROMPTS.get(key, key)

    async def _call_page_async(
        self,
        http: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        image: Image.Image,
        prompt: str,
        *,
        max_tokens: int | None = None,
        model_override: str | None = None,
        resize_long_edge: bool = True,
        temperature: float | None = None,
        top_p: float | None = None,
        allow_stream_loop_abort: bool = False,
    ) -> str:
        rgb = _to_rgb(image)
        prepared = _resize_long_edge(rgb, self.config.max_image_edge) if resize_long_edge else rgb
        if self._call_vlm_override is not None:
            return self._call_vlm_override(prepared, prompt)

        payload: dict[str, Any] = {
            "model": (model_override or self.config.model_name).strip(),
            "temperature": float(self.config.temperature if temperature is None else temperature),
            "max_tokens": int(max_tokens if max_tokens is not None else self.config.max_tokens),
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": _image_to_data_url(prepared)}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        if top_p is not None and float(top_p) < 1.0:
            payload["top_p"] = float(top_p)
        if payload["temperature"] > 0.0:
            payload["seed"] = 0
        headers = {"Authorization": f"Bearer {self.config.api_key}"} if self.config.api_key else {}
        retryable_statuses = {429, 502, 503, 504}
        use_stream = bool(allow_stream_loop_abort and self.config.enable_stream_loop_abort)
        if use_stream:
            payload["stream"] = True
        async with sem:
            last_exc: Exception | None = None
            for attempt in range(3):
                try:
                    if use_stream:
                        guard = _StreamLoopGuard()
                        chunks: list[str] = []
                        finish_reason = ""
                        retry_after_close = False
                        non_sse_data: dict[str, Any] | None = None
                        async with http.stream(
                            "POST", f"{self._next_url()}/chat/completions", json=payload, headers=headers
                        ) as resp:
                            if resp.status_code in retryable_statuses and attempt < 2:
                                retry_after_close = True
                            elif resp.status_code >= 400:
                                await resp.aread()
                                resp.raise_for_status()
                            else:
                                ctype = (resp.headers.get("content-type") or "").lower()
                                if "text/event-stream" not in ctype:
                                    await resp.aread()
                                    try:
                                        parsed = resp.json()
                                    except (ValueError, json.JSONDecodeError) as exc:
                                        raise httpx.RemoteProtocolError(
                                            f"Invalid non-SSE JSON response from VLM: {exc}"
                                        ) from exc
                                    if not isinstance(parsed, dict):
                                        raise httpx.RemoteProtocolError("Non-object JSON response from VLM")
                                    non_sse_data = parsed
                                else:
                                    async for raw_line in resp.aiter_lines():
                                        if not raw_line.startswith("data:"):
                                            continue
                                        data_str = raw_line[5:].strip()
                                        if not data_str:
                                            continue
                                        if data_str == "[DONE]":
                                            break
                                        try:
                                            obj = json.loads(data_str)
                                        except json.JSONDecodeError as exc:
                                            raise httpx.RemoteProtocolError(
                                                f"Malformed SSE JSON chunk: {exc}"
                                            ) from exc
                                        if not isinstance(obj, dict):
                                            raise httpx.RemoteProtocolError("Non-object SSE JSON chunk")
                                        if obj.get("error") is not None:
                                            raise RuntimeError(f"VLM stream error: {obj['error']}")
                                        choices = obj.get("choices") or []
                                        if not choices or not isinstance(choices[0], dict):
                                            continue
                                        ch0 = choices[0]
                                        if ch0.get("finish_reason"):
                                            finish_reason = str(ch0["finish_reason"]).strip().lower()
                                        delta_obj = ch0.get("delta") or {}
                                        delta = delta_obj.get("content") if isinstance(delta_obj, dict) else None
                                        if delta:
                                            chunks.append(str(delta))
                                            if guard.feed(str(delta)):
                                                finish_reason = "loop_abort"
                                                break
                        if retry_after_close:
                            await asyncio.sleep(0.5 * (3**attempt))
                            continue
                        if non_sse_data is not None:
                            if non_sse_data.get("error") is not None:
                                raise RuntimeError(f"VLM error: {non_sse_data['error']}")
                            choice = non_sse_data["choices"][0]
                            text = str(choice["message"]["content"] or "").strip()
                            finish_reason = str(choice.get("finish_reason") or "").strip().lower()
                            return _VLMText(text, finish_reason=finish_reason)
                        text = guard.trim("".join(chunks)).strip()
                        return _VLMText(text, finish_reason=finish_reason)
                    resp = await http.post(f"{self._next_url()}/chat/completions", json=payload, headers=headers)
                    if resp.status_code in retryable_statuses and attempt < 2:
                        await asyncio.sleep(0.5 * (3**attempt))
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    choice = data["choices"][0]
                    text = str(choice["message"]["content"] or "").strip()
                    finish_reason = str(choice.get("finish_reason") or "").strip().lower()
                    return _VLMText(text, finish_reason=finish_reason)
                except (
                    httpx.ConnectTimeout,
                    httpx.ConnectError,
                    httpx.RemoteProtocolError,
                    httpx.ReadTimeout,
                    httpx.ReadError,
                ) as exc:
                    last_exc = exc
                    if attempt < 2:
                        await asyncio.sleep(0.5 * (3**attempt))
                        continue
                    raise
            if last_exc is not None:
                raise last_exc
            raise RuntimeError("VLM request failed after retries")

    def _resolve_hybrid_components(self) -> tuple[Any | None, Any | None, str]:
        """Lazily initialize optional layout sidecar (honoring ``layout_backend``) and UVDoc dewarper."""
        from uzhi_ocr_luma.pp_doclayout_v4 import HTTPPPDocLayoutV4Client, PPDocLayoutV4Detector
        from uzhi_ocr_luma.uzhi_layout_v1 import HTTPUzhiLayoutV1Client, UzhiLayoutV1Detector

        detector: Any | None = self._layout_detector_override
        resolved_backend = (
            "pp_doclayout_v4"
            if (self.config.layout_backend or "").strip().lower() == "pp_doclayout_v4"
            else "uzhi_layout_v1"
        )
        if detector is None and self.config.enable_layout_sidecar:
            def _try_uzhi() -> Any | None:
                if self.config.uzhi_layout_v1_url:
                    return HTTPUzhiLayoutV1Client(
                        self.config.uzhi_layout_v1_url,
                        timeout_s=self.config.timeout_sec,
                    )
                if self.config.uzhi_layout_v1_onnx_path:
                    onnx_key = f"uzhi:{self.config.uzhi_layout_v1_onnx_path}"
                    with self._cache_lock:
                        det = self._ppdoc_detectors.get(onnx_key)
                        if det is None:
                            det = UzhiLayoutV1Detector(self.config.uzhi_layout_v1_onnx_path)
                            self._ppdoc_detectors[onnx_key] = det
                        return det
                return None

            def _try_ppdoc() -> Any | None:
                if self.config.ppdoclayout_v4_url:
                    return HTTPPPDocLayoutV4Client(
                        self.config.ppdoclayout_v4_url,
                        timeout_s=self.config.timeout_sec,
                    )
                if self.config.ppdoclayout_v4_onnx_path:
                    onnx_key = self.config.ppdoclayout_v4_onnx_path
                    with self._cache_lock:
                        det = self._ppdoc_detectors.get(onnx_key)
                        if det is None:
                            det = PPDocLayoutV4Detector(onnx_key)
                            self._ppdoc_detectors[onnx_key] = det
                        return det
                return None

            order = (
                [("pp_doclayout_v4", _try_ppdoc), ("uzhi_layout_v1", _try_uzhi)]
                if resolved_backend == "pp_doclayout_v4"
                else [("uzhi_layout_v1", _try_uzhi), ("pp_doclayout_v4", _try_ppdoc)]
            )
            for backend_name, loader in order:
                cand = loader()
                if cand is not None:
                    detector = cand
                    resolved_backend = backend_name
                    break

        dewarper: Any | None = None
        if self.config.enable_uvdoc_dewarp and self.config.uvdoc_onnx_path:
            from uzhi_ocr_luma.uvdoc_dewarp import UVDocDewarper

            uv_key = self.config.uvdoc_onnx_path
            with self._cache_lock:
                dewarper = self._uvdoc_dewarpers.get(uv_key)
                if dewarper is None:
                    dewarper = UVDocDewarper(uv_key)
                    self._uvdoc_dewarpers[uv_key] = dewarper
        return detector, dewarper, resolved_backend

    def runtime_readiness(self) -> dict[str, Any]:
        """Inspect active 1.5-Stage sidecar and optional host dependencies for preflight visibility."""
        onnxruntime_ok = importlib.util.find_spec("onnxruntime") is not None
        cv2_ok = importlib.util.find_spec("cv2") is not None
        pdflatex_ok = shutil.which("pdflatex") is not None

        detector: Any | None = None
        dewarper: Any | None = None
        resolved_backend = (self.config.layout_backend or "uzhi_layout_v1").strip().lower()
        sidecar_error: str | None = None
        try:
            detector, dewarper, resolved_backend = self._resolve_hybrid_components()
        except Exception as exc:  # noqa: BLE001
            sidecar_error = f"{type(exc).__name__}: {exc}"

        sidecar_active = detector is not None
        sidecar_state = (
            f"ACTIVE({resolved_backend})"
            if sidecar_active
            else ("DISABLED" if not self.config.enable_layout_sidecar else "INACTIVE")
        )
        warnings_list: list[str] = []
        missing_required: list[str] = []
        if sidecar_error:
            warnings_list.append(f"Layout sidecar failed to load: {sidecar_error}")
            if self.config.pipeline_mode == "adaptive_1p5" and self.config.enable_layout_sidecar:
                missing_required.append("layout_sidecar")
        elif self.config.pipeline_mode == "adaptive_1p5" and self.config.enable_layout_sidecar and not sidecar_active:
            missing_required.append("layout_sidecar")
            warnings_list.append(
                "Layout sidecar is NOT loaded (detector=None) — Stage-0A geometry checks, "
                "layout-guided table rescue, and multi-column XY-Cut reading-order rescue will be skipped. "
                "Download PP-DocLayoutV4 ONNX via "
                "`huggingface-cli download PaddlePaddle/PP-DocLayoutV4_onnx --local-dir /models/pp_doclayout_v4_onnx` "
                "and pass `--ppdoclayout-v4-onnx /models/pp_doclayout_v4_onnx/inference.onnx` for full 1.5-Stage accuracy."
            )
        missing_py = [pkg for pkg, ok in (("onnxruntime", onnxruntime_ok), ("cv2", cv2_ok)) if not ok]
        if self.config.pipeline_mode == "adaptive_1p5" and missing_py:
            missing_required.extend(missing_py)
            warnings_list.append(
                f"Optional dependency missing ({', '.join(missing_py)}) — "
                'install full extras with `pip install -e ".[all]"`.'
            )
        if self.config.pipeline_mode == "adaptive_1p5" and not pdflatex_ok:
            missing_required.append("pdflatex")
            warnings_list.append(
                "`pdflatex` not found in PATH — Stage 4C display-formula compile verification & Render-Back "
                "formula rescue would be skipped, causing degraded Formula CDM scores. "
                "Install TeX Live (`apt-get update && apt-get install -y texlive-latex-base texlive-latex-extra`) "
                "on the inference host."
            )

        status_line = (
            f"sidecar={sidecar_state} | uvdoc={'ACTIVE' if dewarper is not None else 'OFF'} | "
            f"export_canon={'ON' if self.config.enable_export_canonicalization else 'OFF'} | "
            f"onnxruntime={'OK' if onnxruntime_ok else 'MISSING'} | "
            f"cv2={'OK' if cv2_ok else 'MISSING'} | "
            f"pdflatex={'OK' if pdflatex_ok else 'MISSING'}"
        )
        return {
            "pipeline_mode": self.config.pipeline_mode,
            "layout_backend": resolved_backend,
            "sidecar_active": sidecar_active,
            "sidecar_state": sidecar_state,
            "sidecar_error": sidecar_error,
            "uvdoc_active": dewarper is not None,
            "export_canonicalization": bool(self.config.enable_export_canonicalization),
            "onnxruntime": onnxruntime_ok,
            "cv2": cv2_ok,
            "pdflatex": pdflatex_ok,
            "strict_ok": len(missing_required) == 0,
            "missing_required": missing_required,
            "status_line": status_line,
            "warnings": warnings_list,
        }

    def assert_runtime_readiness(self, *, allow_degraded: bool = False) -> dict[str, Any]:
        """Validate 1.5-Stage runtime dependencies and raise ``RuntimeError`` when incomplete."""
        readiness = self.runtime_readiness()
        if (
            not allow_degraded
            and self.config.pipeline_mode == "adaptive_1p5"
            and readiness["missing_required"]
        ):
            missing_str = ", ".join(readiness["missing_required"])
            details = "\n  - ".join(readiness["warnings"])
            raise RuntimeError(
                f"Uzhi-OCR Luma 3.1 1.5-Stage preflight FAILED (missing: {missing_str}; "
                f"{readiness['status_line']}).\n"
                f"Refusing to silently emit degraded/inaccurate OCR results:\n  - {details}"
            )
        return readiness

    async def _parse_page_adaptive_1p5_async(
        self,
        http: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        image: Image.Image,
        prompt: str,
    ) -> tuple[str, dict[str, Any]]:
        """Run the unified 1.5-Stage Adaptive Hybrid Engine (gracefully runs without sidecar if unconfigured)."""
        try:
            from uzhi_ocr_luma.adaptive_hybrid_1p5 import AdaptiveHybrid1p5Engine, AdaptiveHybridConfig
        except ImportError as exc:
            raise RuntimeError(
                "pipeline_mode='adaptive_1p5' requires optional dependencies: "
                "install with `pip install 'uzhi-ocr-luma[hybrid]'`."
            ) from exc

        detector, dewarper, resolved_backend = self._resolve_hybrid_components()
        eng_cfg = AdaptiveHybridConfig(
            layout_backend=resolved_backend,
            enable_layout_sidecar=bool(self.config.enable_layout_sidecar),
            strip_running_headers_footers=bool(self.config.strip_running_headers_footers),
            strip_bbox_imgs=bool(self.config.strip_bbox_imgs),
            enable_uvdoc_dewarp=bool(self.config.enable_uvdoc_dewarp),
            default_prompt=prompt,
            max_tokens=max(self.config.max_tokens, 16384),
            enable_multiview_table_mbr=bool(self.config.enable_multiview_table_mbr),
            table_crop_lora_name=self.config.table_crop_lora_name,
            table_crop_fallback_lora_name=self.config.table_crop_fallback_lora_name,
            vjudge_lora_name=self.config.vjudge_lora_name,
            mbr_dense_min_tables=self.config.mbr_dense_min_tables,
            enable_multiview_formula_mbr=bool(self.config.enable_multiview_formula_mbr),
            enable_p9c_table_html_normalizer=bool(self.config.enable_p9c_table_html_normalizer),
            enable_zero_lora_v14plus_hardening=bool(self.config.enable_zero_lora_v14plus_hardening),
            enable_prose_byte_lock=bool(self.config.enable_prose_byte_lock),
            enable_prose_rejoin_v2=self.config.enable_prose_rejoin_v2,
            stage0_max_slide_sat=float(self.config.stage0_max_slide_sat),
            enable_zero_lora_v150_weapons=self.config.enable_zero_lora_v150_weapons,
            enable_v150_multiview_consensus=bool(self.config.enable_v150_multiview_consensus),
            enable_v150_renderback_table_rescue=bool(self.config.enable_v150_renderback_table_rescue),
            enable_v150_p4_rot90_rescue=bool(self.config.enable_v150_p4_rot90_rescue),
            enable_v150_formula_visual_rescue=bool(self.config.enable_v150_formula_visual_rescue),
            enable_table_visual_uncollapse=bool(self.config.enable_table_visual_uncollapse),
            enable_table_header_row_recovery=bool(self.config.enable_table_header_row_recovery),
            enable_table_compact_grid_recovery=bool(self.config.enable_table_compact_grid_recovery),
            enable_text_precision_rescue=bool(self.config.enable_text_precision_rescue),
            enable_export_canonicalization=bool(self.config.enable_export_canonicalization),
        )

        async def _vlm_fn(
            img: Image.Image,
            p_text: str,
            max_toks: int,
            *,
            temperature: float | None = None,
            top_p: float | None = None,
        ) -> str:
            return await self._call_page_async(
                http,
                sem,
                img,
                p_text,
                max_tokens=max_toks,
                resize_long_edge=False,
                temperature=temperature,
                top_p=top_p,
            )

        engine = AdaptiveHybrid1p5Engine(
            _vlm_fn,
            layout_detector=detector,
            uvdoc_dewarper=dewarper,
            config=eng_cfg,
            table_visual_scorer=self._table_visual_scorer_override,
            formula_renderer=self._formula_renderer_override,
        )
        res = await engine.process_page(_to_rgb(image))
        meta = {
            "mode": res.mode,
            "refined": res.refined,
            "vlm_calls": res.vlm_calls,
            "parallel_overlapped": res.parallel_overlapped,
            "layout_ms": res.layout_ms,
            "stage1_vlm_ms": res.stage1_vlm_ms,
            "refine_vlm_ms": res.refine_vlm_ms,
            "events": res.events,
        }
        return res.markdown, meta

    async def _parse_images_with_http(
        self,
        http: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        images: list[Image.Image],
        *,
        resolved_prompt: str,
        mode: str,
    ) -> dict[str, Any]:
        if mode == "adaptive_1p5":
            if self.config.strict_runtime_deps:
                readiness = self.assert_runtime_readiness(allow_degraded=False)
            else:
                readiness = self.runtime_readiness()
                if readiness["warnings"] and not self._warned_degraded_runtime:
                    self._warned_degraded_runtime = True
                    warnings.warn(
                        "Uzhi-OCR Luma 3.1 running in degraded 1.5-Stage environment "
                        f"({readiness['status_line']}): " + " | ".join(readiness["warnings"]),
                        RuntimeWarning,
                        stacklevel=2,
                    )
            results = await asyncio.gather(
                *(self._parse_page_adaptive_1p5_async(http, sem, img, resolved_prompt) for img in images)
            )
            pages_md = [md for md, _ in results]
            page_entries = [
                {"page_idx": i, "md_content": md, "adaptive_1p5": meta}
                for i, (md, meta) in enumerate(results)
            ]
            return {
                "model": self.config.model_name,
                "pipeline_mode": "adaptive_1p5",
                "zero_lora_v150_weapons": self.config.effective_zero_lora_v150_weapons(pipeline_mode="adaptive_1p5"),
                "text_precision_rescue": bool(self.config.enable_text_precision_rescue),
                "prose_rejoin_v2": self.config.effective_prose_rejoin_v2(pipeline_mode="adaptive_1p5"),
                "runtime_warnings": list(readiness["warnings"]),
                "num_pages": len(pages_md),
                "pages": page_entries,
                "md_content": "\n\n---\n\n".join(pages_md),
            }

        if self.config.enable_stream_loop_abort:
            pages = await asyncio.gather(
                *(
                    self._call_page_async(
                        http,
                        sem,
                        img,
                        resolved_prompt,
                        allow_stream_loop_abort=True,
                    )
                    for img in images
                )
            )
        else:
            pages = await asyncio.gather(*(self._call_page_async(http, sem, img, resolved_prompt) for img in images))
        if self.config.strip_bbox_imgs:
            from uzhi_ocr_luma.adaptive_hybrid_1p5 import strip_bbox_img_tags

            pages = [strip_bbox_img_tags(txt)[0] for txt in pages]
        return {
            "model": self.config.model_name,
            "pipeline_mode": "pure_1pass",
            "num_pages": len(pages),
            "pages": [{"page_idx": i, "md_content": txt} for i, txt in enumerate(pages)],
            "md_content": "\n\n---\n\n".join(pages),
        }

    async def parse_images_async(
        self,
        images: list[Image.Image],
        *,
        prompt: str | None = None,
        pipeline_mode: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        vlm_semaphore: asyncio.Semaphore | None = None,
    ) -> dict[str, Any]:
        resolved_prompt = self.resolve_prompt(prompt)
        mode = (pipeline_mode or self.config.pipeline_mode or "adaptive_1p5").strip().lower()
        if mode == "1pass":
            mode = "pure_1pass"
        sem = vlm_semaphore or asyncio.Semaphore(max(1, self.config.concurrency * 2))
        if http_client is not None:
            return await self._parse_images_with_http(
                http_client, sem, images, resolved_prompt=resolved_prompt, mode=mode
            )
        timeout = httpx.Timeout(connect=30.0, read=self.config.timeout_sec, write=60.0, pool=60.0)
        limits = httpx.Limits(
            max_connections=max(64, self.config.concurrency * 4),
            max_keepalive_connections=max(32, self.config.concurrency * 2),
        )
        async with httpx.AsyncClient(timeout=timeout, limits=limits) as http:
            return await self._parse_images_with_http(
                http, sem, images, resolved_prompt=resolved_prompt, mode=mode
            )

    async def parse_bytes_async(
        self,
        filename: str,
        raw_bytes: bytes,
        *,
        dpi: int | None = None,
        prompt: str | None = None,
        pipeline_mode: str | None = None,
    ) -> dict[str, Any]:
        is_pdf = filename.lower().endswith(".pdf") or raw_bytes[:5] == b"%PDF-"
        images = load_document_images(raw_bytes, is_pdf=is_pdf, dpi=dpi or self.config.default_dpi)
        try:
            return await self.parse_images_async(images, prompt=prompt, pipeline_mode=pipeline_mode)
        finally:
            for img in images:
                img.close()

    def parse_file(
        self,
        path: str | Path,
        *,
        dpi: int | None = None,
        prompt: str | None = None,
        pipeline_mode: str | None = None,
    ) -> dict[str, Any]:
        file_path = Path(path)
        return asyncio.run(
            self.parse_bytes_async(
                file_path.name,
                file_path.read_bytes(),
                dpi=dpi,
                prompt=prompt,
                pipeline_mode=pipeline_mode,
            )
        )

    async def parse_directory_async(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
        *,
        dpi: int | None = None,
        prompt: str | None = None,
        pipeline_mode: str | None = None,
        recursive: bool = False,
        skip_existing: bool = False,
        write_pages_json: bool = True,
    ) -> dict[str, Any]:
        """Parse every PDF/image in ``input_dir`` end-to-end into ``output_dir`` with shared HTTP pooling."""
        t0 = time.perf_counter()
        in_root = Path(input_dir)
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        candidates = sorted(
            p
            for p in (in_root.rglob("*") if recursive else in_root.iterdir())
            if p.is_file() and p.suffix.lower() in SUPPORTED_INPUT_SUFFIXES
        )
        resolved_prompt = self.resolve_prompt(prompt)
        mode = (pipeline_mode or self.config.pipeline_mode or "adaptive_1p5").strip().lower()
        if mode == "1pass":
            mode = "pure_1pass"

        sem = asyncio.Semaphore(max(32, self.config.concurrency * 2))
        file_sem = asyncio.Semaphore(max(1, self.config.concurrency))
        timeout = httpx.Timeout(connect=30.0, read=self.config.timeout_sec, write=60.0, pool=60.0)
        limits = httpx.Limits(
            max_connections=max(64, self.config.concurrency * 4),
            max_keepalive_connections=max(32, self.config.concurrency * 2),
        )
        resolved_dpi = dpi or self.config.default_dpi

        event_counts: collections.Counter[str] = collections.Counter()
        errors: list[dict[str, str]] = []
        succeeded = 0
        skipped = 0
        total_pages = 0

        async def _run_one(http: httpx.AsyncClient, src_path: Path) -> None:
            nonlocal succeeded, skipped, total_pages
            rel = src_path.relative_to(in_root)
            out_sub = out_root / rel.parent
            md_path = out_sub / f"{src_path.stem}.md"
            json_path = out_sub / f"{src_path.stem}_pages.json"
            if skip_existing and md_path.is_file() and md_path.stat().st_size > 0:
                skipped += 1
                return
            async with file_sem:
                try:
                    raw = await asyncio.to_thread(src_path.read_bytes)
                    is_pdf = src_path.suffix.lower() == ".pdf" or raw[:5] == b"%PDF-"
                    images = await asyncio.to_thread(load_document_images, raw, is_pdf=is_pdf, dpi=resolved_dpi)
                    try:
                        res = await self._parse_images_with_http(
                            http, sem, images, resolved_prompt=resolved_prompt, mode=mode
                        )
                    finally:
                        for img in images:
                            img.close()
                    out_sub.mkdir(parents=True, exist_ok=True)
                    await asyncio.to_thread(md_path.write_text, res["md_content"], encoding="utf-8")
                    if write_pages_json:
                        await asyncio.to_thread(
                            json_path.write_text,
                            json.dumps(res, ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )
                    succeeded += 1
                    total_pages += int(res.get("num_pages", 0))
                    for pg in res.get("pages") or []:
                        for ev in (pg.get("adaptive_1p5") or {}).get("events") or []:
                            pillar = str(ev.get("pillar") or "unknown")
                            if ev.get("accepted") or ev.get("applied") or ev.get("masked"):
                                event_counts[pillar] += 1
                except Exception as exc:  # noqa: BLE001
                    errors.append({"file": str(rel), "error": f"{type(exc).__name__}: {exc}"})

        async with httpx.AsyncClient(timeout=timeout, limits=limits) as http:
            await asyncio.gather(*(_run_one(http, p) for p in candidates))

        summary = {
            "model": self.config.model_name,
            "pipeline_mode": mode,
            "zero_lora_v150_weapons": self.config.effective_zero_lora_v150_weapons(pipeline_mode=mode),
            "text_precision_rescue": bool(self.config.enable_text_precision_rescue) if mode == "adaptive_1p5" else False,
            "prose_rejoin_v2": self.config.effective_prose_rejoin_v2(pipeline_mode=mode),
            "total_files": len(candidates),
            "succeeded": succeeded,
            "skipped": skipped,
            "failed": len(errors),
            "total_pages": total_pages,
            "stage_event_counts": dict(sorted(event_counts.items())),
            "errors": errors,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        (out_root / "run_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return summary

    def parse_directory(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
        *,
        dpi: int | None = None,
        prompt: str | None = None,
        pipeline_mode: str | None = None,
        recursive: bool = False,
        skip_existing: bool = False,
        write_pages_json: bool = True,
    ) -> dict[str, Any]:
        """Synchronously parse every PDF/image in ``input_dir`` into ``output_dir``."""
        return asyncio.run(
            self.parse_directory_async(
                input_dir,
                output_dir,
                dpi=dpi,
                prompt=prompt,
                pipeline_mode=pipeline_mode,
                recursive=recursive,
                skip_existing=skip_existing,
                write_pages_json=write_pages_json,
            )
        )
