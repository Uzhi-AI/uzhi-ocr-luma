"""OpenAI-compatible vLLM client for Uzhi-OCR Luma 3.1 (Pure 1-Pass default + opt-in 1.5-Stage Adaptive Hybrid)."""

from __future__ import annotations

import asyncio
import base64
import collections
import contextvars
import importlib.util
import inspect
import io
import json
import logging
import math
import os
import re
import shutil
import threading
import time
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary

import httpx
import pypdfium2 as pdfium
from PIL import Image, UnidentifiedImageError

from uzhi_ocr_luma.config import DEFAULT_MAX_RENDER_EDGE, PDFIUM_RENDER_LOCK, UzhiOCRLumaConfig
from uzhi_ocr_luma.priority_gate import (
    PRIORITY_NORMAL,
    AsyncPrioritySemaphore,
    resolve_request_priority,
)
from uzhi_ocr_luma.runaway_guard import (
    detect_semantic_or_structural_runaway,
    parse_fence_line,
    trim_runaway_tail,
)

logger = logging.getLogger(__name__)

Image.MAX_IMAGE_PIXELS = None


async def _map_pages_cpu_bounded(
    pages: list[str],
    fn: Callable[[str], str],
    *,
    min_parallel_pages: int = 4,
    max_workers: int = 4,
) -> list[str]:
    """Run CPU-bound per-page post-processing off the event loop in a single bounded pool."""
    if not pages:
        return []
    if len(pages) < min_parallel_pages:
        return await asyncio.to_thread(lambda: [fn(txt) for txt in pages])
    workers = max(1, min(int(max_workers), len(pages)))

    def _run_pool() -> list[str]:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(fn, pages))

    return await asyncio.to_thread(_run_pool)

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


def _as_nonneg_int(val: Any) -> int | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    if isinstance(val, float) and not math.isfinite(val):
        return None
    return max(0, int(val))


def _normalize_usage_dict(raw: Any) -> dict[str, int] | None:
    if not isinstance(raw, dict):
        return None
    pt = _as_nonneg_int(raw.get("prompt_tokens"))
    ct = _as_nonneg_int(raw.get("completion_tokens"))
    tt = _as_nonneg_int(raw.get("total_tokens"))
    if pt is None and ct is None and tt is None:
        return None
    p_int = pt if pt is not None else 0
    c_int = ct if ct is not None else 0
    t_int = tt if tt is not None else (p_int + c_int)
    return {"prompt_tokens": p_int, "completion_tokens": c_int, "total_tokens": t_int}


def _sum_usage_dicts(usages: Sequence[dict[str, int] | None]) -> dict[str, int] | None:
    p_sum, c_sum, t_sum, found = 0, 0, 0, False
    for raw in usages:
        norm = _normalize_usage_dict(raw)
        if norm is None:
            continue
        p_sum += norm["prompt_tokens"]
        c_sum += norm["completion_tokens"]
        t_sum += norm["total_tokens"]
        found = True
    if not found:
        return None
    return {"prompt_tokens": p_sum, "completion_tokens": c_sum, "total_tokens": t_sum}


class _VLMText(str):
    """String subclass carrying OpenAI ``finish_reason`` and optional ``usage`` without altering str semantics."""

    finish_reason: str
    usage: dict[str, int] | None

    def __new__(
        cls,
        text: str,
        *,
        finish_reason: str = "",
        usage: dict[str, int] | None = None,
    ) -> _VLMText:
        obj = super().__new__(cls, text)
        obj.finish_reason = finish_reason
        obj.usage = dict(usage) if usage is not None else None
        return obj


def _to_rgb(image: Image.Image) -> Image.Image:
    if image.mode == "RGB":
        return image
    if image.mode == "PA" or (image.mode == "P" and "transparency" in image.info):
        image = image.convert("RGBA")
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


def _image_to_data_url(
    image: Image.Image,
    *,
    image_format: str = "png",
    jpeg_quality: int = 92,
) -> str:
    fmt = (image_format or "png").strip().lower()
    rgb = _to_rgb(image)
    try:
        buf = io.BytesIO()
        if fmt in {"jpeg", "jpg"}:
            quality = max(70, min(98, int(jpeg_quality)))
            rgb.save(buf, format="JPEG", quality=quality, subsampling=0)
            mime = "image/jpeg"
        else:
            rgb.save(buf, format="PNG", compress_level=1)
            mime = "image/png"
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:{mime};base64,{b64}"
    finally:
        if rgb is not image:
            rgb.close()


class _RefCountedImageCloser:
    """Defer ``img.close()`` until caller unwind AND any in-flight worker threads finish reading."""

    def __init__(self, images: Sequence[Image.Image]) -> None:
        self._images = list(images)
        self._refs = 1
        self._closed = False
        self._lock = threading.Lock()

    def acquire(self) -> bool:
        with self._lock:
            if self._closed:
                return False
            self._refs += 1
            return True

    def release(self) -> None:
        to_close: list[Image.Image] = []
        with self._lock:
            if self._closed:
                return
            self._refs -= 1
            if self._refs <= 0:
                self._closed = True
                to_close = self._images
                self._images = []
        for img in to_close:
            try:
                img.close()
            except Exception:
                pass


_ACTIVE_IMAGE_GUARD: contextvars.ContextVar[_RefCountedImageCloser | None] = contextvars.ContextVar(
    "_uzhi_luma_active_image_guard", default=None
)


async def _gather_cancel_on_error(coros: Sequence[Any]) -> list[Any]:
    """Run coroutines concurrently; on first error or cancellation, cancel and drain all pending siblings."""
    tasks = [asyncio.create_task(coro) for coro in coros]
    if not tasks:
        return []
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def _load_images_cancel_safe(
    raw_bytes: bytes,
    *,
    is_pdf: bool,
    dpi: int,
    max_render_edge: int,
) -> list[Image.Image]:
    """Rasterize off-loop and close any orphaned PIL images if the caller cancels mid-render."""
    loop = asyncio.get_running_loop()
    fut = loop.run_in_executor(
        None,
        lambda: _load_document_images_compat(
            raw_bytes, is_pdf=is_pdf, dpi=dpi, max_render_edge=max_render_edge
        ),
    )
    try:
        return await asyncio.shield(fut)
    except BaseException:
        def _close_orphaned(done_fut: Any) -> None:
            if done_fut.cancelled():
                return
            try:
                imgs = done_fut.result()
            except BaseException:
                return
            if isinstance(imgs, list):
                for im in imgs:
                    try:
                        im.close()
                    except Exception:
                        pass

        fut.add_done_callback(_close_orphaned)
        raise


async def _run_image_thread(
    fn: Callable[..., Any],
    *args: Any,
    release_on_done: Callable[[], None] | None = None,
    **kwargs: Any,
) -> Any:
    """Run ``fn`` in the default executor while keeping active images open and holding any permit until exit."""
    img_guard = _ACTIVE_IMAGE_GUARD.get()
    acquired = False
    if img_guard is not None:
        acquired = img_guard.acquire()
        if not acquired:
            if release_on_done is not None:
                release_on_done()
            raise RuntimeError("Document images already closed before worker thread started")

    worker_started = False

    def _wrapped() -> Any:
        nonlocal worker_started
        worker_started = True
        try:
            return fn(*args, **kwargs)
        finally:
            if acquired and img_guard is not None:
                img_guard.release()

    loop = asyncio.get_running_loop()
    try:
        fut = loop.run_in_executor(None, _wrapped)
    except BaseException:
        if acquired and img_guard is not None:
            img_guard.release()
        if release_on_done is not None:
            release_on_done()
        raise

    if acquired and img_guard is not None:
        def _release_if_never_started(done_fut: Any) -> None:
            if done_fut.cancelled() and not worker_started:
                img_guard.release()

        fut.add_done_callback(_release_if_never_started)

    if release_on_done is not None:
        released = False

        def _release_once(_f: Any) -> None:
            nonlocal released
            if not released:
                released = True
                release_on_done()

        fut.add_done_callback(_release_once)
    try:
        return await asyncio.shield(fut)
    except BaseException:
        fut.add_done_callback(lambda f: f.exception() if not f.cancelled() else None)
        raise


def _image_needs_materialization(img: Image.Image) -> bool:
    """Return True if ``img`` may mutate internal state (lazy decode, seeked multi-frame tile, dirty palette)."""
    if not callable(getattr(img, "load", None)):
        return False
    img_dict = getattr(img, "__dict__", {})
    loaded = (img_dict["_im"] is not None) if "_im" in img_dict else (img_dict.get("im") is not None)
    if not loaded:
        return True
    if bool(getattr(img, "tile", None)):
        return True
    palette = getattr(img, "palette", None)
    return bool(palette is not None and getattr(palette, "dirty", False))


def _maybe_suppress_red_seal_rgb(image: Image.Image) -> Image.Image:
    from uzhi_ocr_luma.zero_lora_v150_pipeline import (
        detect_red_seal_in_crop,
        suppress_red_seal_rgb,
    )

    rgb = _to_rgb(image)
    cleaned: Image.Image | None = None
    try:
        has_red_seal, _, _ = detect_red_seal_in_crop(rgb, seal_overlap=False)
        if not has_red_seal:
            return image
        cleaned, _ = suppress_red_seal_rgb(rgb)
        return cleaned
    finally:
        if rgb is not image and rgb is not cleaned:
            rgb.close()


def _prepare_vlm_image(
    image: Image.Image,
    resize_long_edge: bool,
    max_image_edge: int,
    *,
    preprocess_red_seal: bool = False,
) -> Image.Image:
    cur = _to_rgb(image)
    try:
        if resize_long_edge:
            resized = _resize_long_edge(cur, max_image_edge)
            if resized is not cur:
                if cur is not image:
                    cur.close()
                cur = resized
        if preprocess_red_seal:
            cleaned = _maybe_suppress_red_seal_rgb(cur)
            if cleaned is not cur:
                if cur is not image:
                    cur.close()
                cur = cleaned
        return cur
    except BaseException:
        if cur is not image:
            cur.close()
        raise


def _prepare_image_data_url(
    image: Image.Image,
    resize_long_edge: bool,
    max_image_edge: int,
    *,
    image_format: str = "png",
    jpeg_quality: int = 92,
    preprocess_red_seal: bool = False,
) -> str:
    prepared = _prepare_vlm_image(
        image,
        resize_long_edge,
        max_image_edge,
        preprocess_red_seal=preprocess_red_seal,
    )
    try:
        return _image_to_data_url(prepared, image_format=image_format, jpeg_quality=jpeg_quality)
    finally:
        if prepared is not image:
            prepared.close()


class CorruptDocumentError(ValueError):
    """Raised when input PDF or image bytes cannot be decoded as a valid document."""


def load_document_images(
    raw_bytes: bytes,
    *,
    is_pdf: bool,
    dpi: int = 200,
    max_render_edge: int = DEFAULT_MAX_RENDER_EDGE,
) -> list[Image.Image]:
    """Rasterize PDF bytes or decode a single image into RGB PIL images.

    ``max_render_edge`` (default 2400 px; 0 disables) bounds PDFium render scale per
    page so oversized-MediaBox scanned PDFs do not explode into 60–80 MP bitmaps.
    """
    if not is_pdf:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                return [_to_rgb(img).copy()]
        except (UnidentifiedImageError, OSError, EOFError, SyntaxError, ValueError) as exc:
            raise CorruptDocumentError(f"Invalid or corrupted image: {exc}") from exc
    with PDFIUM_RENDER_LOCK:
        try:
            doc = pdfium.PdfDocument(raw_bytes)
        except (pdfium.PdfiumError, OSError, ValueError) as exc:
            raise CorruptDocumentError(f"Invalid or corrupted PDF: {exc}") from exc
        if hasattr(doc, "init_forms"):
            try:
                doc.init_forms()
            except Exception as exc:
                logger.debug("PDFium init_forms skipped: %s", exc)
        images: list[Image.Image] = []
        try:
            base_scale = max(72, int(dpi)) / 72.0
            cap = max(0, int(max_render_edge))
            for idx in range(len(doc)):
                page = doc[idx]
                try:
                    scale = base_scale
                    if cap > 0:
                        try:
                            pw, ph = page.get_size()
                            finite_dims = [
                                dim for dim in (float(pw), float(ph)) if math.isfinite(dim) and dim > 0.0
                            ]
                            longest_pt = max(finite_dims) if finite_dims else 0.0
                            if longest_pt > 0.0:
                                scale = min(scale, float(cap) / longest_pt)
                        except Exception as exc:
                            logger.debug("PDFium page.get_size() failed on page %d: %s", idx, exc)
                    scale = max(1e-4, scale)
                    bitmap = page.render(scale=scale)
                    try:
                        images.append(_to_rgb(bitmap.to_pil()).copy())
                    finally:
                        bitmap.close()
                finally:
                    page.close()
        except BaseException:
            for rendered in images:
                try:
                    rendered.close()
                except Exception:
                    pass
            raise
        finally:
            doc.close()
    return images


def _load_document_images_compat(
    raw_bytes: bytes,
    *,
    is_pdf: bool,
    dpi: int,
    max_render_edge: int,
) -> list[Image.Image]:
    """Invoke ``load_document_images`` while remaining compatible with 3-arg monkeypatched spies."""
    fn = load_document_images
    if is_pdf:
        try:
            sig = inspect.signature(fn)
            params = sig.parameters
            accepts_cap = "max_render_edge" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            accepts_cap = False
        if accepts_cap:
            return fn(raw_bytes, is_pdf=is_pdf, dpi=dpi, max_render_edge=max_render_edge)
    return fn(raw_bytes, is_pdf=is_pdf, dpi=dpi)


_STRUCTURED_BLOCK_RE = re.compile(
    r"(?P<table><table\b[^>]*>[\s\S]*?</table>)"
    r"|(?P<equation>\$\$[\s\S]*?\$\$)"
    r"|(?P<image><img\b[^>]*src=[\"']images/bbox_(\d+)_(\d+)_(\d+)_(\d+)[^\"']*[\"'][^>]*/?>)",
    re.IGNORECASE,
)
_HEADING_LINE_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")

_LAYOUT_CATEGORY_TO_CONTENT_TYPE: dict[str, str] = {
    "table": "table",
    "doc_title": "heading",
    "paragraph_title": "heading",
    "title": "heading",
    "heading": "heading",
    "display_formula": "equation",
    "equation": "equation",
    "equation_block": "equation",
    "formula": "equation",
    "image": "image",
    "chart": "image",
    "figure": "image",
    "text": "text",
    "abstract": "text",
    "content": "text",
    "reference": "text",
    "reference_content": "text",
    "aside_text": "text",
    "footnote": "text",
    "vision_footnote": "text",
    "figure_title": "text",
    "table_title": "text",
    "caption": "text",
    "header": "text",
    "footer": "text",
    "list": "text",
    "algorithm": "text",
    "code": "text",
    "vertical_text": "text",
}

_PRIMARY_PROSE_LAYOUT_CATEGORIES: frozenset[str] = frozenset(
    {
        "doc_title",
        "paragraph_title",
        "title",
        "heading",
        "text",
        "abstract",
        "content",
        "reference",
        "reference_content",
        "aside_text",
        "footnote",
        "vision_footnote",
        "figure_title",
        "table_title",
        "caption",
        "list",
        "algorithm",
        "code",
        "vertical_text",
    }
)
_CHROME_PROSE_LAYOUT_CATEGORIES: frozenset[str] = frozenset({"header", "footer", "number", "formula_number"})
_ANCHOR_LAYOUT_CATEGORY_TO_KIND: dict[str, str] = {
    "table": "table",
    "display_formula": "equation",
    "equation": "equation",
    "equation_block": "equation",
    "formula": "equation",
}
_FIRST_STRUCT_RE = re.compile(r"<table\b|\$\$", re.IGNORECASE)


def _iter_normalized_layout_blocks(
    layout: Any | None,
    page_w: int,
    page_h: int,
) -> list[tuple[int, int, str, float, list[int]]]:
    """Extract normalized `(idx, rank, category, confidence, norm_1000_bbox)` tuples from a page layout."""
    if layout is None:
        return []
    raw_blocks = getattr(layout, "blocks", None)
    if raw_blocks is None and isinstance(layout, Sequence) and not isinstance(layout, (str, bytes)):
        raw_blocks = layout
    if not raw_blocks:
        return []

    lay_w = int(getattr(layout, "image_width", 0) or 0)
    lay_h = int(getattr(layout, "image_height", 0) or 0)
    eff_w = lay_w if lay_w > 0 else page_w
    eff_h = lay_h if lay_h > 0 else page_h

    out: list[tuple[int, int, str, float, list[int]]] = []
    for idx, blk in enumerate(raw_blocks):
        if isinstance(blk, dict):
            cat = str(blk.get("category") or blk.get("type") or blk.get("label") or "").strip().lower()
            if not cat:
                continue
            conf = float(blk.get("confidence", blk.get("score", 1.0)))
            raw_rank = blk.get("reading_order_rank")
            try:
                rank = int(raw_rank) if raw_rank is not None else idx
            except (TypeError, ValueError):
                rank = idx
            raw_bb = blk.get("bbox")
            if raw_bb is None and blk.get("polygon"):
                poly = blk["polygon"]
                xs = [float(p[0]) for p in poly]
                ys = [float(p[1]) for p in poly]
                raw_bb = (min(xs), min(ys), max(xs), max(ys))
            if raw_bb is None or len(raw_bb) < 4:
                continue
            is_norm = str(blk.get("coord_space") or "").strip().lower() == "norm_1000"
            bb1000 = _scale_bbox_to_norm_1000(raw_bb, eff_w, eff_h, already_norm_1000=is_norm)
            out.append((idx, rank, cat, conf, bb1000))
        else:
            cat = str(getattr(blk, "category", "") or getattr(blk, "label", "")).strip().lower()
            if not cat:
                continue
            conf = float(getattr(blk, "confidence", 1.0))
            raw_rank = getattr(blk, "reading_order_rank", None)
            try:
                rank = int(raw_rank) if raw_rank is not None else idx
            except (TypeError, ValueError):
                rank = idx
            if hasattr(blk, "aabb") and eff_w > 0 and eff_h > 0:
                raw_bb = blk.aabb(eff_w, eff_h)
            elif getattr(blk, "polygon", None):
                poly = blk.polygon
                xs = [float(p[0]) for p in poly]
                ys = [float(p[1]) for p in poly]
                raw_bb = (min(xs), min(ys), max(xs), max(ys))
            else:
                continue
            bb1000 = _scale_bbox_to_norm_1000(raw_bb, eff_w, eff_h)
            out.append((idx, rank, cat, conf, bb1000))
    return out


def _layout_has_top_seal(
    layout: Any | None,
    *,
    page_w: int = 0,
    page_h: int = 0,
    top_band_ratio: float = 0.38,
    min_conf: float = 0.25,
) -> bool:
    """Return True iff layout contains a `seal` box located in the top `top_band_ratio` of the page."""
    if layout is None:
        return False
    limit_1000 = float(top_band_ratio) * 1000.0
    for _idx, _rank, cat, conf, bb1000 in _iter_normalized_layout_blocks(layout, page_w, page_h):
        if cat != "seal" or conf < min_conf:
            continue
        ymid = 0.5 * float(bb1000[1] + bb1000[3])
        if float(bb1000[1]) <= limit_1000 and ymid <= limit_1000:
            return True
    return False


def _norm_title_echo(text: str) -> str:
    s = re.sub(r"^#{1,6}\s+", "", (text or "").strip())
    s = s.replace("（", "(").replace("）", ")")
    return re.sub(r"\s+", "", s)


def _has_leading_duplicate_title_candidate(md_text: str) -> bool:
    """Fast O(1) pre-check for duplicate leading title lines/paragraphs before the first table/formula."""
    if not md_text:
        return False
    m_st = _FIRST_STRUCT_RE.search(md_text)
    prefix = md_text[: m_st.start()] if m_st is not None else md_text
    lines = prefix.splitlines()
    nonempty = [ln for ln in lines if ln.strip()]
    if len(nonempty) >= 2:
        n0 = _norm_title_echo(nonempty[0])
        n1 = _norm_title_echo(nonempty[1])
        if len(n0) >= 4 and n0 == n1:
            return True
    paras = [p.strip() for p in re.split(r"\n\s*\n", prefix.strip()) if p.strip()]
    if len(paras) >= 2:
        p0_lines = [ln.strip() for ln in paras[0].splitlines() if ln.strip()]
        p1_lines = [ln.strip() for ln in paras[1].splitlines() if ln.strip()]
        if p0_lines and len(p1_lines) >= len(p0_lines):
            p0_norm = _norm_title_echo("\n".join(p0_lines))
            p1_head_norm = _norm_title_echo("\n".join(p1_lines[: len(p0_lines)]))
            if len(p0_norm) >= 4 and p0_norm == p1_head_norm:
                return True
    return False


def dedup_top_red_seal_echo_title(
    md_text: str,
    layout: Any | None = None,
    *,
    page_w: int = 0,
    page_h: int = 0,
    top_band_ratio: float = 0.38,
    top_red_seal_detected: bool = False,
) -> tuple[str, bool]:
    """Remove a back-to-back duplicate leading title line caused by a top-of-page red seal echo.

    Only activates when `layout` has a `seal` box in the top `top_band_ratio` (default 38%) of the
    page or `top_red_seal_detected=True`, and ONLY inspects prose before the first `<table>`/`$$`
    (never mutating tables, display formulas, legitimate non-duplicate lines, or unsealed pages).
    """
    if not md_text:
        return md_text, False
    has_top_seal = bool(top_red_seal_detected) or _layout_has_top_seal(
        layout, page_w=page_w, page_h=page_h, top_band_ratio=top_band_ratio
    )
    if not has_top_seal:
        return md_text, False

    m_st = _FIRST_STRUCT_RE.search(md_text)
    prefix = md_text[: m_st.start()] if m_st is not None else md_text
    suffix = md_text[m_st.start() :] if m_st is not None else ""

    lines = prefix.splitlines(keepends=True)
    nonempty_idxs = [i for i, ln in enumerate(lines) if ln.strip()]
    if len(nonempty_idxs) >= 2:
        i0, i1 = nonempty_idxs[0], nonempty_idxs[1]
        n0 = _norm_title_echo(lines[i0])
        n1 = _norm_title_echo(lines[i1])
        if len(n0) >= 4 and n0 == n1:
            # Prefer preserving a markdown `#` heading line if only one carries heading syntax.
            l0_hdr = bool(_HEADING_LINE_RE.match(lines[i0].strip()))
            l1_hdr = bool(_HEADING_LINE_RE.match(lines[i1].strip()))
            if l0_hdr and not l1_hdr:
                new_lines = lines[: i0 + 1] + lines[i1 + 1 :]
            else:
                new_lines = lines[:i0] + lines[i1:]
            return "".join(new_lines) + suffix, True

    # Multi-line paragraph 0 duplicated verbatim at the start of paragraph 1 (within top 3 non-empty lines/paras)
    para_matches = list(re.finditer(r"(?:^|(?<=\n\n))[^\n][\s\S]*?(?=\n\s*\n|\Z)", prefix))
    if len(para_matches) >= 2:
        p0_m, p1_m = para_matches[0], para_matches[1]
        p0_lines = [ln.strip() for ln in p0_m.group(0).splitlines() if ln.strip()]
        p1_lines = [ln.strip() for ln in p1_m.group(0).splitlines() if ln.strip()]
        if p0_lines and len(p1_lines) >= len(p0_lines):
            p0_norm = _norm_title_echo("\n".join(p0_lines))
            p1_head_norm = _norm_title_echo("\n".join(p1_lines[: len(p0_lines)]))
            if len(p0_norm) >= 4 and p0_norm == p1_head_norm:
                new_prefix = prefix[: p0_m.start()] + prefix[p1_m.start() :]
                return new_prefix + suffix, True

    return md_text, False


def _scale_bbox_to_norm_1000(
    bbox: Sequence[float | int],
    page_w: int,
    page_h: int,
    *,
    already_norm_1000: bool = False,
) -> list[int]:
    if len(bbox) < 4:
        return [0, 0, 1000, 1000]
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    if already_norm_1000 or page_w <= 0 or page_h <= 0:
        nx1, ny1, nx2, ny2 = x1, y1, x2, y2
    else:
        nx1 = x1 * 1000.0 / float(page_w)
        ny1 = y1 * 1000.0 / float(page_h)
        nx2 = x2 * 1000.0 / float(page_w)
        ny2 = y2 * 1000.0 / float(page_h)
    ix1 = max(0, min(1000, int(round(nx1))))
    iy1 = max(0, min(1000, int(round(ny1))))
    ix2 = max(ix1, min(1000, int(round(nx2))))
    iy2 = max(iy1, min(1000, int(round(ny2))))
    return [ix1, iy1, ix2, iy2]


def _extract_layout_page_boxes(
    layout: Any | None,
    page_w: int,
    page_h: int,
) -> tuple[
    dict[str, collections.deque[list[int]]],
    list[tuple[int, int, list[int]]],
    list[tuple[int, int, list[int]]],
]:
    """Extract structural anchor queues (`table`, `equation`) and ranked prose/title boxes (`seal` excluded)."""
    anchor_queues: dict[str, collections.deque[list[int]]] = collections.defaultdict(collections.deque)
    primary_prose: list[tuple[int, int, list[int]]] = []
    chrome_prose: list[tuple[int, int, list[int]]] = []
    norm_blocks = _iter_normalized_layout_blocks(layout, page_w, page_h)
    if not norm_blocks:
        return anchor_queues, primary_prose, chrome_prose

    anchor_sortable: list[tuple[int, int, int, str, list[int]]] = []
    for idx, rank, cat, _conf, bb1000 in norm_blocks:
        if cat == "seal":
            continue
        akind = _ANCHOR_LAYOUT_CATEGORY_TO_KIND.get(cat)
        if akind is not None:
            anchor_sortable.append((rank, bb1000[1], bb1000[0], akind, bb1000))
        elif cat in _PRIMARY_PROSE_LAYOUT_CATEGORIES:
            primary_prose.append((idx, rank, bb1000))
        elif cat in _CHROME_PROSE_LAYOUT_CATEGORIES:
            chrome_prose.append((idx, rank, bb1000))

    anchor_sortable.sort(key=lambda item: (item[0], item[1], item[2]))
    for _rank, _y1, _x1, akind, bb1000 in anchor_sortable:
        anchor_queues[akind].append(bb1000)
    return anchor_queues, primary_prose, chrome_prose


def _parse_prose_segment_items(segment: str, page_idx: int) -> list[dict[str, Any]]:
    """Split a non-table/non-equation prose segment into ordered heading and text blocks."""
    out: list[dict[str, Any]] = []
    para_lines: list[str] = []

    def _flush_para() -> None:
        if not para_lines:
            return
        txt = "\n".join(para_lines).strip()
        para_lines.clear()
        if not txt:
            return
        out.append({"type": "text", "text": txt, "page_idx": page_idx})

    for raw_line in (segment or "").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            _flush_para()
            continue
        m_hdr = _HEADING_LINE_RE.match(stripped)
        if m_hdr is not None:
            _flush_para()
            out.append(
                {
                    "type": "heading",
                    "text": m_hdr.group(2).strip(),
                    "text_level": len(m_hdr.group(1)),
                    "page_idx": page_idx,
                }
            )
            continue
        para_lines.append(stripped)
    _flush_para()
    return out


def _assign_band_prose_bboxes(
    prose_items: list[dict[str, Any]],
    primary_prose: list[tuple[int, int, list[int]]],
    chrome_prose: list[tuple[int, int, list[int]]],
    used_ids: set[int],
    *,
    prev_anchor_bbox: list[int] | None,
    next_anchor_bbox: list[int] | None,
    band_tol: int = 25,
) -> None:
    """Assign `norm_1000` bboxes strictly within `[band_y_min, band_y_max]` sorted by D²RO `(rank, y1, x1)`."""
    if not prose_items:
        return
    band_y_min = float(prev_anchor_bbox[3] - band_tol) if prev_anchor_bbox is not None else -float(band_tol)
    band_y_max = float(next_anchor_bbox[1] + band_tol) if next_anchor_bbox is not None else 1000.0 + float(band_tol)
    if band_y_min > band_y_max:
        # Side-by-side two-column anchors: avoid inverted vertical band while still preventing reuse.
        band_y_min = -float(band_tol)
        band_y_max = 1000.0 + float(band_tol)

    def _in_band(boxes: list[tuple[int, int, list[int]]]) -> list[tuple[int, int, list[int]]]:
        matched: list[tuple[int, int, list[int]]] = []
        for bid, rank, bb in boxes:
            if bid in used_ids:
                continue
            ymid = 0.5 * float(bb[1] + bb[3])
            if band_y_min <= ymid <= band_y_max:
                matched.append((bid, rank, bb))
        return matched

    prim_band = _in_band(primary_prose)
    used_chrome = len(prim_band) < len(prose_items)
    if not used_chrome:
        pool = prim_band
    else:
        pool = prim_band + _in_band(chrome_prose)
    pool.sort(key=lambda item: (item[1], item[2][1], item[2][0]))
    unverified_band = used_chrome or len(prose_items) != len(pool)

    for entry, (bid, _rank, bb) in zip(prose_items, pool, strict=False):
        entry["bbox"] = bb
        entry["bbox_source"] = "layout_band_zip"
        if unverified_band:
            entry["bbox_unverified"] = True
        used_ids.add(bid)


def build_structured_content_list(
    pages_md: Sequence[str],
    page_layouts: Sequence[Any | None] | None = None,
    page_sizes: Sequence[tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:
    """Build Prism-compatible `content_list` items with vertical-band `norm_1000` layout bboxes."""
    items: list[dict[str, Any]] = []
    for page_idx, md_text in enumerate(pages_md):
        layout = page_layouts[page_idx] if (page_layouts is not None and page_idx < len(page_layouts)) else None
        if page_sizes is not None and page_idx < len(page_sizes):
            page_w, page_h = int(page_sizes[page_idx][0]), int(page_sizes[page_idx][1])
        else:
            page_w = int(getattr(layout, "image_width", 0) or 0) if layout is not None else 0
            page_h = int(getattr(layout, "image_height", 0) or 0) if layout is not None else 0

        anchor_queues, primary_prose, chrome_prose = _extract_layout_page_boxes(layout, page_w, page_h)
        text = md_text or ""
        page_entries: list[dict[str, Any]] = []
        anchor_positions: list[tuple[int, list[int]]] = []

        cursor = 0
        for m in _STRUCTURED_BLOCK_RE.finditer(text):
            if m.start() > cursor:
                page_entries.extend(_parse_prose_segment_items(text[cursor : m.start()], page_idx))
            if m.group("table") is not None:
                tbl_html = m.group("table").strip()
                entry: dict[str, Any] = {
                    "type": "table",
                    "table_body": tbl_html,
                    "page_idx": page_idx,
                }
                if anchor_queues["table"]:
                    bb_tbl = anchor_queues["table"].popleft()
                    entry["bbox"] = bb_tbl
                    entry["bbox_source"] = "layout_anchor"
                    anchor_positions.append((len(page_entries), bb_tbl))
                page_entries.append(entry)
            elif m.group("equation") is not None:
                eq_txt = m.group("equation").strip()
                entry = {
                    "type": "equation",
                    "text": eq_txt,
                    "text_format": "latex",
                    "page_idx": page_idx,
                }
                if anchor_queues["equation"]:
                    bb_eq = anchor_queues["equation"].popleft()
                    entry["bbox"] = bb_eq
                    entry["bbox_source"] = "layout_anchor"
                    anchor_positions.append((len(page_entries), bb_eq))
                page_entries.append(entry)
            elif m.group("image") is not None:
                bb_img = _scale_bbox_to_norm_1000(
                    (int(m.group(4)), int(m.group(5)), int(m.group(6)), int(m.group(7))),
                    1000,
                    1000,
                    already_norm_1000=True,
                )
                page_entries.append(
                    {
                        "type": "image",
                        "text": m.group("image").strip(),
                        "bbox": bb_img,
                        "bbox_source": "vlm_image_tag",
                        "page_idx": page_idx,
                    }
                )
            cursor = m.end()
        if cursor < len(text):
            page_entries.extend(_parse_prose_segment_items(text[cursor:], page_idx))

        # Assign prose/heading bboxes band-by-band between matched structural anchors so pre-table
        # titles/headings never cross a table boundary to steal post-table footer/signature bboxes.
        used_prose_ids: set[int] = set()
        band_bounds: list[tuple[int, int, list[int] | None, list[int] | None]] = []
        prev_idx = 0
        prev_bb: list[int] | None = None
        for anc_idx, anc_bb in anchor_positions:
            band_bounds.append((prev_idx, anc_idx, prev_bb, anc_bb))
            prev_idx = anc_idx + 1
            prev_bb = anc_bb
        band_bounds.append((prev_idx, len(page_entries), prev_bb, None))

        for start_i, end_i, prev_anc_bb, next_anc_bb in band_bounds:
            band_prose = [
                e for e in page_entries[start_i:end_i] if e.get("type") in ("text", "heading")
            ]
            _assign_band_prose_bboxes(
                band_prose,
                primary_prose,
                chrome_prose,
                used_prose_ids,
                prev_anchor_bbox=prev_anc_bb,
                next_anchor_bbox=next_anc_bb,
            )

        items.extend(page_entries)
    return items


def build_structured_tables(content_list: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract structured table objects (cell grid + spans + bbox) from `content_list`."""
    from uzhi_ocr_luma.zero_lora_v14plus_refiner import _cell_visible_text, _parse_table_dom_lossless

    tables: list[dict[str, Any]] = []
    per_page_idx: collections.Counter[int] = collections.Counter()
    for item in content_list:
        if item.get("type") != "table":
            continue
        page_idx = int(item.get("page_idx", 0))
        tidx = per_page_idx[page_idx]
        per_page_idx[page_idx] += 1
        html = str(item.get("table_body") or "")
        parsed = _parse_table_dom_lossless(html)
        rows_out: list[list[dict[str, Any]]] = []
        max_cols = 0
        if parsed is not None:
            _open_tag, dom_rows, _close_tag = parsed
            for r in dom_rows:
                row_cells: list[dict[str, Any]] = []
                row_w = 0
                for c in r:
                    row_cells.append(
                        {
                            "text": _cell_visible_text(c.inner_html),
                            "rowspan": c.rs,
                            "colspan": c.cs,
                            "is_header": c.tag == "th",
                        }
                    )
                    row_w += c.cs
                max_cols = max(max_cols, row_w)
                rows_out.append(row_cells)
        tbl_obj: dict[str, Any] = {
            "page_idx": page_idx,
            "table_idx": tidx,
            "html": html,
            "num_rows": len(rows_out),
            "num_cols": max_cols,
            "rows": rows_out,
        }
        if "bbox" in item:
            tbl_obj["bbox"] = item["bbox"]
        tables.append(tbl_obj)
    return tables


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
        self.runaway_reason: str | None = None
        self._runaway_cut_offset: int | None = None
        self._full_len = 0
        self._runaway_checked_len = 0
        self._tail_chunks: list[str] = []
        self._tail_len = 0
        self._tail_base_table_depth = 0
        self._tail_base_fence: tuple[str, int] | None = None
        self._in_fence: tuple[str, int] | None = None
        self._fence_open_offset = 0
        self._saved_table_depth = 0

    @staticmethod
    def _extract_fence_marker(line: str) -> str | None:
        parsed = parse_fence_line(line)
        return (parsed[0] * 3) if parsed is not None else None

    def _evict_tail_safely(self) -> None:
        full_tail = "".join(self._tail_chunks)
        target = len(full_tail) - 28_000
        if target <= 0:
            return
        # Align cut to a newline boundary (never bisecting `<table>` / `</table>` tags).
        cut = full_tail.rfind("\n", max(0, target - 4096), target + 1)
        if cut >= 0:
            cut += 1
        else:
            cut = target
            last_lt = full_tail.rfind("<", max(0, cut - 128), cut)
            if last_lt >= 0 and full_tail.find(">", last_lt, cut) == -1:
                cut = last_lt
        if cut <= 0:
            return
        evicted = full_tail[:cut]
        kept = full_tail[cut:]
        for raw_ln in evicted.splitlines():
            parsed_f = parse_fence_line(raw_ln)
            if parsed_f is not None:
                ch, run_len, has_info = parsed_f
                if self._tail_base_fence is None:
                    self._tail_base_fence = (ch, run_len)
                elif ch == self._tail_base_fence[0] and run_len >= self._tail_base_fence[1] and not has_info:
                    self._tail_base_fence = None
                continue
            if self._tail_base_fence is not None or "<" not in raw_ln:
                continue
            ev_opens = len(re.findall(r"<table(?:\s|>|$)", raw_ln, re.IGNORECASE))
            ev_closes = len(re.findall(r"</table\s*>", raw_ln, re.IGNORECASE))
            if ev_opens or ev_closes:
                self._tail_base_table_depth = max(0, self._tail_base_table_depth + ev_opens - ev_closes)
        self._tail_chunks = [kept]
        self._tail_len = len(kept)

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
        self._full_len += len(delta)
        self._tail_chunks.append(delta)
        self._tail_len += len(delta)
        if self._tail_len > 36_000:
            self._evict_tail_safely()
        while "\n" in self._buf:
            ln, rest = self._buf.split("\n", 1)
            line_offset = self._line_start_offset
            self._line_start_offset += len(ln) + 1
            self._buf = rest
            self._buf_checked_len = 0
            parsed_f = parse_fence_line(ln)
            if parsed_f is not None:
                ch, run_len, has_info = parsed_f
                if self._in_fence is None:
                    self._in_fence = (ch, run_len)
                    self._fence_open_offset = line_offset
                    self._saved_table_depth = self._in_table
                elif ch == self._in_fence[0] and run_len >= self._in_fence[1] and not has_info:
                    self._in_fence = None
                    self._in_table = self._saved_table_depth
                self._last_line = None
                self._repeat_run = 0
                continue
            if self._in_fence is not None and (line_offset - self._fence_open_offset) < 24_000:
                continue
            if self._in_fence is None:
                in_tbl = self._is_table_line(ln)
                self._update_table_depth(ln)
            else:
                in_tbl = False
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
        # Periodically check structural/entropic runaway (including unclosed <table> streams) in O(1) amortized time.
        in_bounded_fence = self._in_fence is not None and (self._full_len - self._fence_open_offset) < 24_000
        if not in_bounded_fence and (self._full_len - self._runaway_checked_len) >= 512 and self._tail_len >= 400:
            self._runaway_checked_len = self._full_len
            tail_str = "".join(self._tail_chunks)
            fence_prefix = f"{self._tail_base_fence[0] * self._tail_base_fence[1]}\n" if self._tail_base_fence is not None else ""
            syn_prefix = ("<table>" * self._tail_base_table_depth) + fence_prefix
            hit, reason, rel_cut = detect_semantic_or_structural_runaway(syn_prefix + tail_str)
            if hit:
                self.aborted = True
                self.runaway_reason = reason
                base_off = max(0, self._full_len - len(tail_str))
                if rel_cut is not None:
                    adj_rel = max(0, rel_cut - len(syn_prefix))
                    self._runaway_cut_offset = base_off + adj_rel
                else:
                    self._runaway_cut_offset = None
                return True
        return False

    def trim(self, text: str) -> str:
        """Trim ONLY the trailing repetition/runaway tail that triggered abort; never mutates earlier content."""
        if not self.aborted:
            return text
        if self.runaway_reason is not None:
            return trim_runaway_tail(text, cut_offset=self._runaway_cut_offset)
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
        self._physrectifiers: dict[str, Any] = {}
        self._warned_degraded_runtime = False
        self._shared_http: httpx.AsyncClient | None = None
        self._shared_http_loop: asyncio.AbstractEventLoop | None = None
        self._shared_http_managed = False
        self._global_sems: WeakKeyDictionary[asyncio.AbstractEventLoop, AsyncPrioritySemaphore] = WeakKeyDictionary()
        self._global_layout_sems: WeakKeyDictionary[asyncio.AbstractEventLoop, AsyncPrioritySemaphore] = WeakKeyDictionary()

    def _get_global_priority_sem(self) -> AsyncPrioritySemaphore:
        """Return a per-event-loop shared priority semaphore capping total in-flight vLLM pages."""
        loop = asyncio.get_running_loop()
        with self._cache_lock:
            existing = self._global_sems.get(loop)
            if existing is not None:
                return existing
            sem = AsyncPrioritySemaphore(
                max(1, int(self.config.concurrency)),
                aging_sec=float(self.config.priority_aging_sec),
            )
            self._global_sems[loop] = sem
            return sem

    def _get_global_layout_sem(self) -> AsyncPrioritySemaphore:
        """Return a per-event-loop priority gate capping concurrent CPU layout detection & RGB copies."""
        loop = asyncio.get_running_loop()
        with self._cache_lock:
            existing = self._global_layout_sems.get(loop)
            if existing is not None:
                return existing
            layout_cap = min(8, max(2, int(os.cpu_count() or 4)), int(self.config.concurrency))
            sem = AsyncPrioritySemaphore(
                max(1, layout_cap),
                aging_sec=float(self.config.priority_aging_sec),
            )
            self._global_layout_sems[loop] = sem
            return sem

    def queue_stats(self) -> dict[str, int]:
        """Return live in-flight and queued page counts across active loops for /health observability."""
        with self._cache_lock:
            active_sems = [s for lp, s in list(self._global_sems.items()) if not lp.is_closed()]
        max_inf = max(1, int(self.config.concurrency))
        if not active_sems:
            return {"max_inflight_pages": max_inf, "inflight_pages": 0, "queued_pages": 0}
        return {
            "max_inflight_pages": max_inf,
            "inflight_pages": sum(s.inflight for s in active_sems),
            "queued_pages": sum(s.queued for s in active_sems),
        }

    def _build_http_client(self) -> httpx.AsyncClient:
        timeout = httpx.Timeout(connect=30.0, read=self.config.timeout_sec, write=60.0, pool=60.0)
        limits = httpx.Limits(
            max_connections=max(64, self.config.concurrency * 4),
            max_keepalive_connections=max(32, self.config.concurrency * 2),
        )
        return httpx.AsyncClient(timeout=timeout, limits=limits)

    def _get_shared_http(self) -> httpx.AsyncClient | None:
        loop = asyncio.get_running_loop()
        with self._cache_lock:
            if not self._shared_http_managed:
                return None
            if self._shared_http is not None and not self._shared_http.is_closed:
                if self._shared_http_loop is loop:
                    return self._shared_http
                if self._shared_http_loop is not None and not self._shared_http_loop.is_closed():
                    return None
            self._shared_http = self._build_http_client()
            self._shared_http_loop = loop
            return self._shared_http

    async def aclose(self) -> None:
        client_to_close: httpx.AsyncClient | None = None
        with self._cache_lock:
            try:
                running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None
            client = self._shared_http
            bound_loop = self._shared_http_loop
            if client is None:
                self._shared_http_loop = None
                return
            can_release = bound_loop is None or running_loop is bound_loop or bound_loop.is_closed()
            if not can_release:
                return
            self._shared_http = None
            self._shared_http_loop = None
            if not client.is_closed and (bound_loop is None or running_loop is bound_loop):
                client_to_close = client
        if client_to_close is not None:
            await client_to_close.aclose()

    async def __aenter__(self) -> UzhiOCRLumaClient:
        with self._cache_lock:
            self._shared_http_managed = True
        return self

    async def __aexit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        with self._cache_lock:
            self._shared_http_managed = False
        await self.aclose()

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
        http: httpx.AsyncClient | None,
        sem: asyncio.Semaphore | AsyncPrioritySemaphore,
        image: Image.Image,
        prompt: str,
        *,
        max_tokens: int | None = None,
        model_override: str | None = None,
        resize_long_edge: bool = True,
        temperature: float | None = None,
        top_p: float | None = None,
        repetition_penalty: float | None = None,
        allow_stream_loop_abort: bool = False,
        priority: int = PRIORITY_NORMAL,
        preprocess_red_seal: bool = False,
    ) -> str:
        gate = sem.slot(priority) if isinstance(sem, AsyncPrioritySemaphore) else sem
        if self._call_vlm_override is not None:
            async with gate:
                prepared = await _run_image_thread(
                    _prepare_vlm_image,
                    image,
                    resize_long_edge,
                    self.config.max_image_edge,
                    preprocess_red_seal=preprocess_red_seal,
                )
                try:
                    return self._call_vlm_override(prepared, prompt)
                finally:
                    if prepared is not image:
                        prepared.close()
        if http is None:
            raise RuntimeError("httpx.AsyncClient is required when call_vlm_override is not configured")

        headers = {"Authorization": f"Bearer {self.config.api_key}"} if self.config.api_key else {}
        retryable_statuses = {429, 502, 503, 504}
        use_stream = bool(allow_stream_loop_abort and self.config.enable_stream_loop_abort)
        payload: dict[str, Any] | None = None
        last_exc: Exception | None = None
        loop_penalty_retried = False
        first_loop_text: str | None = None
        stream_options_fallback_used = False
        accumulated_usages: list[dict[str, int]] = []
        attempt = 0
        while attempt < 3:
            backoff_sleep: float | None = None
            retry_immediate = False
            async with gate:
                if payload is None:
                    data_url = await _run_image_thread(
                        _prepare_image_data_url,
                        image,
                        resize_long_edge,
                        self.config.max_image_edge,
                        image_format=self.config.ipc_image_format,
                        jpeg_quality=self.config.ipc_jpeg_quality,
                        preprocess_red_seal=preprocess_red_seal,
                    )
                    payload = {
                        "model": (model_override or self.config.model_name).strip(),
                        "temperature": float(self.config.temperature if temperature is None else temperature),
                        "max_tokens": int(max_tokens if max_tokens is not None else self.config.max_tokens),
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": data_url}},
                                    {"type": "text", "text": prompt},
                                ],
                            }
                        ],
                    }
                    if top_p is not None and float(top_p) < 1.0:
                        payload["top_p"] = float(top_p)
                    if repetition_penalty is not None and float(repetition_penalty) > 1.0:
                        payload["repetition_penalty"] = float(repetition_penalty)
                    if payload["temperature"] > 0.0:
                        payload["seed"] = 0
                    if use_stream:
                        payload["stream"] = True
                        payload["stream_options"] = {"include_usage": True}
                try:
                    if use_stream:
                        guard = _StreamLoopGuard()
                        chunks: list[str] = []
                        finish_reason = ""
                        stream_usage: dict[str, int] | None = None
                        retry_after_close = False
                        retry_without_stream_options = False
                        non_sse_data: dict[str, Any] | None = None
                        async with http.stream(
                            "POST", f"{self._next_url()}/chat/completions", json=payload, headers=headers
                        ) as resp:
                            if resp.status_code in retryable_statuses and attempt < 2:
                                retry_after_close = True
                            elif resp.status_code >= 400:
                                await resp.aread()
                                if (
                                    resp.status_code in (400, 422)
                                    and "stream_options" in payload
                                    and not stream_options_fallback_used
                                    and "stream_options" in (resp.text or "").lower()
                                ):
                                    retry_without_stream_options = True
                                elif loop_penalty_retried and first_loop_text is not None:
                                    return _VLMText(
                                        first_loop_text,
                                        finish_reason="loop_abort",
                                        usage=_sum_usage_dicts(accumulated_usages),
                                    )
                                else:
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
                                            if loop_penalty_retried and first_loop_text is not None:
                                                return _VLMText(
                                                    first_loop_text,
                                                    finish_reason="loop_abort",
                                                    usage=_sum_usage_dicts(accumulated_usages),
                                                )
                                            raise RuntimeError(f"VLM stream error: {obj['error']}")
                                        chunk_usage = _normalize_usage_dict(obj.get("usage"))
                                        if chunk_usage is not None:
                                            stream_usage = chunk_usage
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
                        if retry_without_stream_options:
                            stream_options_fallback_used = True
                            payload.pop("stream_options", None)
                            retry_immediate = True
                        elif retry_after_close:
                            backoff_sleep = 0.5 * (3**attempt)
                        elif non_sse_data is not None:
                            if non_sse_data.get("error") is not None:
                                if loop_penalty_retried and first_loop_text is not None:
                                    return _VLMText(
                                        first_loop_text,
                                        finish_reason="loop_abort",
                                        usage=_sum_usage_dicts(accumulated_usages),
                                    )
                                raise RuntimeError(f"VLM error: {non_sse_data['error']}")
                            choice = non_sse_data["choices"][0]
                            text = str(choice["message"]["content"] or "").strip()
                            finish_reason = str(choice.get("finish_reason") or "").strip().lower()
                            req_usage = _normalize_usage_dict(non_sse_data.get("usage"))
                            return _VLMText(
                                text,
                                finish_reason=finish_reason,
                                usage=_sum_usage_dicts([*accumulated_usages, req_usage]),
                            )
                        else:
                            if stream_usage is not None:
                                accumulated_usages.append(stream_usage)
                            text = guard.trim("".join(chunks)).strip()
                            if (
                                finish_reason == "loop_abort"
                                and bool(self.config.enable_stream_loop_penalty_retry)
                                and not loop_penalty_retried
                                and "repetition_penalty" not in payload
                                and attempt < 2
                            ):
                                first_loop_text = text
                                loop_penalty_retried = True
                                payload["repetition_penalty"] = 1.12
                                attempt += 1
                                retry_immediate = True
                            else:
                                return _VLMText(
                                    text,
                                    finish_reason=finish_reason,
                                    usage=_sum_usage_dicts(accumulated_usages),
                                )
                    else:
                        resp = await http.post(f"{self._next_url()}/chat/completions", json=payload, headers=headers)
                        if resp.status_code in retryable_statuses and attempt < 2:
                            backoff_sleep = 0.5 * (3**attempt)
                        else:
                            resp.raise_for_status()
                            data = resp.json()
                            choice = data["choices"][0]
                            text = str(choice["message"]["content"] or "").strip()
                            finish_reason = str(choice.get("finish_reason") or "").strip().lower()
                            req_usage = _normalize_usage_dict(data.get("usage"))
                            return _VLMText(text, finish_reason=finish_reason, usage=req_usage)
                except (
                    httpx.ConnectTimeout,
                    httpx.ConnectError,
                    httpx.RemoteProtocolError,
                    httpx.ReadTimeout,
                    httpx.ReadError,
                ) as exc:
                    last_exc = exc
                    if attempt < 2:
                        backoff_sleep = 0.5 * (3**attempt)
                    elif loop_penalty_retried and first_loop_text is not None:
                        return _VLMText(
                            first_loop_text,
                            finish_reason="loop_abort",
                            usage=_sum_usage_dicts(accumulated_usages),
                        )
                    else:
                        raise
            if retry_immediate:
                continue
            if backoff_sleep is not None:
                await asyncio.sleep(backoff_sleep)
                attempt += 1
                continue
        if loop_penalty_retried and first_loop_text is not None:
            return _VLMText(
                first_loop_text,
                finish_reason="loop_abort",
                usage=_sum_usage_dicts(accumulated_usages),
            )
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("VLM request failed after retries")

    async def warmup_async(
        self,
        *,
        http_client: httpx.AsyncClient | None = None,
        width: int = 1654,
        height: int = 2339,
        max_tokens: int = 16,
    ) -> float:
        """Send one synthetic document-aspect page to pre-compile vLLM multimodal kernels before traffic."""
        t0 = time.perf_counter()
        im = Image.new("RGB", (max(64, int(width)), max(64, int(height))), (255, 255, 255))
        # Draw a small high-contrast mark so the vision encoder exercises non-trivial patches
        for y in range(24, min(32, im.height)):
            for x in range(24, min(140, im.width)):
                im.putpixel((x, y), (32, 32, 32))
        sem = asyncio.Semaphore(1)
        try:
            if http_client is not None:
                await self._call_page_async(
                    http_client,
                    sem,
                    im,
                    "Transcribe text.",
                    max_tokens=max(1, int(max_tokens)),
                )
            else:
                timeout_s = min(max(float(self.config.timeout_sec), 60.0), 300.0)
                async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=30.0)) as http:
                    await self._call_page_async(
                        http,
                        sem,
                        im,
                        "Transcribe text.",
                        max_tokens=max(1, int(max_tokens)),
                    )
        finally:
            im.close()
        return round(time.perf_counter() - t0, 3)

    def _resolve_hybrid_components(self) -> tuple[Any | None, Any | None, str]:
        """Lazily initialize optional layout sidecar (honoring ``layout_backend``) and UVDoc dewarper."""
        from uzhi_ocr_luma.config import normalize_layout_backend
        from uzhi_ocr_luma.pp_doclayout_v4 import HTTPPPDocLayoutV4Client, PPDocLayoutV4Detector
        from uzhi_ocr_luma.uzhi_layout_v1 import (
            HTTPUzhiLayoutV1Client,
            UzhiLayoutV1Detector,
            UzhiLayoutV31Detector,
            resolve_default_uzhi_layout_onnx,
        )

        detector: Any | None = self._layout_detector_override
        resolved_backend = normalize_layout_backend(self.config.layout_backend)
        if resolved_backend not in ("pp_doclayout_v4", "uzhi_layout_v31", "uzhi_layout_v1"):
            resolved_backend = "uzhi_layout_v1"

        if detector is None and self.config.enable_layout_sidecar:
            def _load_uzhi_onnx(onnx_path: str, *, is_v31: bool) -> Any:
                prefix = "uzhi_v31" if is_v31 else "uzhi"
                onnx_key = f"{prefix}:{onnx_path}"
                with self._cache_lock:
                    det = self._ppdoc_detectors.get(onnx_key)
                    if det is None:
                        det_cls = UzhiLayoutV31Detector if is_v31 else UzhiLayoutV1Detector
                        det = det_cls(onnx_path)
                        self._ppdoc_detectors[onnx_key] = det
                    return det

            def _try_uzhi_v31_explicit() -> Any | None:
                if self.config.uzhi_layout_v31_url:
                    return HTTPUzhiLayoutV1Client(
                        self.config.uzhi_layout_v31_url,
                        timeout_s=self.config.timeout_sec,
                    )
                if self.config.uzhi_layout_v31_onnx_path:
                    return _load_uzhi_onnx(self.config.uzhi_layout_v31_onnx_path, is_v31=True)
                return None

            def _try_uzhi_v31_default() -> Any | None:
                found_v31 = resolve_default_uzhi_layout_onnx(
                    backend="uzhi_layout_v31",
                    variant=self.config.uzhi_layout_v31_variant or None,
                    include_v1_fallback=False,
                )
                if found_v31 is not None:
                    return _load_uzhi_onnx(str(found_v31), is_v31=True)
                return None

            def _try_uzhi_v1_explicit() -> Any | None:
                if self.config.uzhi_layout_v1_url:
                    return HTTPUzhiLayoutV1Client(
                        self.config.uzhi_layout_v1_url,
                        timeout_s=self.config.timeout_sec,
                    )
                if self.config.uzhi_layout_v1_onnx_path:
                    return _load_uzhi_onnx(self.config.uzhi_layout_v1_onnx_path, is_v31=False)
                return None

            def _try_uzhi_v1_default() -> Any | None:
                found_v1 = resolve_default_uzhi_layout_onnx(
                    backend="uzhi_layout_v1",
                    include_v1_fallback=True,
                )
                if found_v1 is not None:
                    return _load_uzhi_onnx(str(found_v1), is_v31=False)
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

            if resolved_backend == "pp_doclayout_v4":
                order = [
                    ("pp_doclayout_v4", _try_ppdoc),
                    ("uzhi_layout_v31", _try_uzhi_v31_explicit),
                    ("uzhi_layout_v1", _try_uzhi_v1_explicit),
                ]
            elif resolved_backend == "uzhi_layout_v31":
                order = [
                    ("uzhi_layout_v31", _try_uzhi_v31_explicit),
                    ("uzhi_layout_v31", _try_uzhi_v31_default),
                    ("uzhi_layout_v1", _try_uzhi_v1_explicit),
                    ("pp_doclayout_v4", _try_ppdoc),
                    ("uzhi_layout_v1", _try_uzhi_v1_default),
                ]
            else:
                order = [
                    ("uzhi_layout_v1", _try_uzhi_v1_explicit),
                    ("uzhi_layout_v31", _try_uzhi_v31_explicit),
                    ("pp_doclayout_v4", _try_ppdoc),
                    ("uzhi_layout_v31", _try_uzhi_v31_default),
                    ("uzhi_layout_v1", _try_uzhi_v1_default),
                ]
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

    def _resolve_physrectifier(self) -> Any | None:
        """Return a cached pure-CPU Zero-UVDoc PhysRectifier when enabled and legacy UVDoc is inactive."""
        if not self.config.enable_uzhi_physrect:
            return None
        if self.config.enable_uvdoc_dewarp and self.config.uvdoc_onnx_path:
            return None
        if importlib.util.find_spec("cv2") is None:
            return None
        profile = self.config.uzhi_physrect_profile
        with self._cache_lock:
            rectifier = self._physrectifiers.get(profile)
            if rectifier is None:
                from uzhi_ocr_luma.physrect import PhysRectifier

                rectifier = PhysRectifier(profile=profile)
                self._physrectifiers[profile] = rectifier
            return rectifier

    def runtime_readiness(self) -> dict[str, Any]:
        """Inspect active 1.5-Stage sidecar and optional host dependencies for preflight visibility."""
        onnxruntime_ok = importlib.util.find_spec("onnxruntime") is not None
        cv2_ok = importlib.util.find_spec("cv2") is not None
        pdflatex_ok = shutil.which("pdflatex") is not None

        detector: Any | None = None
        dewarper: Any | None = None
        from uzhi_ocr_luma.config import normalize_layout_backend

        resolved_backend = normalize_layout_backend(self.config.layout_backend)
        sidecar_error: str | None = None
        try:
            detector, dewarper, resolved_backend = self._resolve_hybrid_components()
        except Exception as exc:  # noqa: BLE001
            sidecar_error = f"{type(exc).__name__}: {exc}"

        physrect: Any | None = None
        try:
            physrect = self._resolve_physrectifier()
        except Exception:  # noqa: BLE001
            physrect = None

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
        needs_pdflatex = (
            self.config.pipeline_mode == "adaptive_1p5"
            and self.config.effective_zero_lora_v150_weapons()
            and bool(self.config.enable_v150_formula_visual_rescue)
        )
        if needs_pdflatex and not pdflatex_ok:
            missing_required.append("pdflatex")
            warnings_list.append(
                "`pdflatex` not found in PATH — Stage 4C display-formula compile verification & Render-Back "
                "formula rescue would be skipped, causing degraded Formula CDM scores. "
                "Install TeX Live (`apt-get update && apt-get install -y texlive-latex-base texlive-latex-extra`) "
                "on the inference host, or switch to `--profile high_precision_table` / `--profile lean_fast`."
            )

        is_adaptive = (self.config.pipeline_mode or "adaptive_1p5").strip().lower() == "adaptive_1p5"
        physrect_active = bool(is_adaptive and physrect is not None)
        uvdoc_active = bool(
            is_adaptive
            and self.config.enable_layout_sidecar
            and dewarper is not None
            and bool(getattr(dewarper, "available", True))
        )
        physrect_state = f"ON({self.config.uzhi_physrect_profile})" if physrect_active else "OFF"
        deskew_active = self.config.effective_optical_deskew()
        flat_field_active = self.config.effective_flat_field_shadow_restore()
        stage0_preproc_active = bool(
            physrect_active or uvdoc_active or deskew_active or flat_field_active
        )
        status_line = (
            f"sidecar={sidecar_state} | physrect={physrect_state} | "
            f"uvdoc={'ACTIVE' if uvdoc_active else 'OFF'} | "
            f"deskew={'ON' if deskew_active else 'OFF'} | "
            f"flat_field={'ON' if flat_field_active else 'OFF'} | "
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
            "uzhi_physrect_active": physrect_active,
            "uzhi_physrect_profile": self.config.uzhi_physrect_profile,
            "uvdoc_active": uvdoc_active,
            "optical_deskew_active": deskew_active,
            "flat_field_active": flat_field_active,
            "stage0_preproc_active": stage0_preproc_active,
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
        http: httpx.AsyncClient | None,
        sem: asyncio.Semaphore | AsyncPrioritySemaphore,
        image: Image.Image,
        prompt: str,
        *,
        priority: int = PRIORITY_NORMAL,
    ) -> tuple[str, dict[str, Any], Any | None, float]:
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
            uzhi_strip_chrome_bands=bool(self.config.uzhi_strip_chrome_bands),
            strip_bbox_imgs=bool(self.config.strip_bbox_imgs),
            enable_uvdoc_dewarp=bool(self.config.enable_uvdoc_dewarp),
            enable_optical_deskew=self.config.enable_optical_deskew,
            enable_flat_field_shadow_restore=self.config.enable_flat_field_shadow_restore,
            default_prompt=prompt,
            max_tokens=int(self.config.max_tokens),
            max_page_wall_sec=float(self.config.max_page_wall_sec),
            max_recovery_calls_per_page=int(self.config.max_recovery_calls_per_page),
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
            enable_v150_table_consensus=self.config.enable_v150_table_consensus,
            enable_v150_formula_consensus=self.config.enable_v150_formula_consensus,
            v150_formula_consensus_syntactic_only=bool(self.config.v150_formula_consensus_syntactic_only),
            enable_v150_renderback_table_rescue=bool(self.config.enable_v150_renderback_table_rescue),
            v150_renderback_broadsheet_trigger=bool(self.config.v150_renderback_broadsheet_trigger),
            v150_renderback_require_low_rb_or_dom=bool(self.config.v150_renderback_require_low_rb_or_dom),
            v150_renderback_max_views=int(self.config.v150_renderback_max_views),
            enable_financial_table_fastpath=bool(self.config.enable_financial_table_fastpath),
            v150_max_table_rescue_calls_per_page=int(self.config.v150_max_table_rescue_calls_per_page),
            enable_v150_highres_ondemand_recovery=bool(self.config.enable_v150_highres_ondemand_recovery),
            enable_v150_p4_rot90_rescue=bool(self.config.enable_v150_p4_rot90_rescue),
            enable_v150_formula_visual_rescue=bool(self.config.enable_v150_formula_visual_rescue),
            enable_pathb_hygiene=bool(self.config.enable_pathb_hygiene),
            enable_export_canonicalization=bool(self.config.enable_export_canonicalization),
            split_max_pp_tables=int(self.config.split_max_pp_tables),
            enable_p3b_merged_table_split=bool(self.config.enable_p3b_merged_table_split),
            enable_p3c_broadsheet_clusters=bool(self.config.enable_p3c_broadsheet_clusters),
            enable_p3c_crop_upgrade=bool(self.config.enable_p3c_crop_upgrade),
            enable_p3d_ragged_fullpage=bool(self.config.enable_p3d_ragged_fullpage),
            enable_p5b_formula_refinement=bool(self.config.enable_p5b_formula_refinement),
            enable_p5_2mp_formula_upscale=bool(self.config.enable_p5_2mp_formula_upscale),
            enable_p3_nyquist_38mp_table=bool(self.config.enable_p3_nyquist_38mp_table),
            enable_table_visual_uncollapse=bool(self.config.enable_table_visual_uncollapse),
            enable_table_header_row_recovery=bool(self.config.enable_table_header_row_recovery),
            enable_table_compact_grid_recovery=bool(self.config.enable_table_compact_grid_recovery),
            enable_multitable_bipartite_pairing=bool(self.config.enable_multitable_bipartite_pairing),
            enable_text_precision_rescue=bool(self.config.enable_text_precision_rescue),
            enable_broadsheet_strips_p2=bool(self.config.enable_broadsheet_strips_p2),
            p2_min_chars=int(self.config.p2_min_chars),
            p2_min_body_blocks=int(self.config.p2_min_body_blocks),
            p2_min_strips=int(self.config.p2_min_strips),
            enable_visual_diff_table_refiner=bool(self.config.enable_visual_diff_table_refiner),
            visual_diff_url=self.config.visual_diff_url,
            visual_diff_model=self.config.visual_diff_model,
            visual_diff_primary_vllm_url=self._urls[0] if self._urls else self.config.vllm_url,
            visual_diff_api_key=self.config.api_key,
            visual_diff_trigger_mode=self.config.visual_diff_trigger_mode,
            visual_diff_timeout_sec=float(self.config.timeout_sec),
            enable_seal_table_guard=bool(self.config.enable_seal_table_guard),
            enable_chrome_denoise=bool(self.config.enable_chrome_denoise),
            enable_long_page_guard=bool(self.config.enable_long_page_guard),
            enable_document_postproc_v46=bool(self.config.enable_document_postproc_v46),
            enable_table_paradigm_prover=bool(self.config.enable_table_paradigm_prover),
            table_grid_field_onnx_path=self.config.table_grid_field_onnx_path,
        )

        page_usages: list[dict[str, int]] = []

        async def _vlm_fn(
            img: Image.Image,
            p_text: str,
            max_toks: int,
            *,
            temperature: float | None = None,
            top_p: float | None = None,
        ) -> str:
            if self.config.enable_stream_loop_abort:
                txt = await self._call_page_async(
                    http,
                    sem,
                    img,
                    p_text,
                    max_tokens=max_toks,
                    resize_long_edge=False,
                    temperature=temperature,
                    top_p=top_p,
                    allow_stream_loop_abort=True,
                    priority=priority,
                )
            else:
                txt = await self._call_page_async(
                    http,
                    sem,
                    img,
                    p_text,
                    max_tokens=max_toks,
                    resize_long_edge=False,
                    temperature=temperature,
                    top_p=top_p,
                    priority=priority,
                )
            u = _normalize_usage_dict(getattr(txt, "usage", None))
            if u is not None:
                page_usages.append(u)
            return txt

        engine = AdaptiveHybrid1p5Engine(
            _vlm_fn,
            layout_detector=detector,
            uvdoc_dewarper=dewarper,
            config=eng_cfg,
            table_visual_scorer=self._table_visual_scorer_override,
            formula_renderer=self._formula_renderer_override,
            visual_diff_http_client=http,
        )
        img_guard = _ACTIVE_IMAGE_GUARD.get()
        acquired = False
        if img_guard is not None:
            acquired = img_guard.acquire()
            if not acquired:
                raise RuntimeError("Document images already closed before adaptive_1p5 started")
        rgb_img = _to_rgb(image)
        work_img = rgb_img
        physrect_event: dict[str, Any] | None = None
        try:
            physrect = self._resolve_physrectifier()
            if physrect is not None and dewarper is None:
                rect_img, pr_receipt = await asyncio.to_thread(physrect.rectify_pil, rgb_img)
                if rect_img is not rgb_img:
                    work_img = rect_img
                    physrect_event = {
                        "pillar": "stage0_uzhi_physrect",
                        "applied": True,
                        "profile": self.config.uzhi_physrect_profile,
                        "runtime_ms": round(float(pr_receipt.total_runtime_ms), 2),
                        "stages": [k for k, st in pr_receipt.stages.items() if st.triggered],
                    }
            res = await engine.process_page(work_img)
        finally:
            if work_img is not rgb_img:
                work_img.close()
            if rgb_img is not image:
                rgb_img.close()
            if acquired and img_guard is not None:
                img_guard.release()
        page_usage = _sum_usage_dicts(page_usages)
        page_events = ([physrect_event] if physrect_event is not None else []) + list(res.events)
        meta: dict[str, Any] = {
            "mode": res.mode,
            "refined": res.refined or (physrect_event is not None),
            "vlm_calls": res.vlm_calls,
            "parallel_overlapped": res.parallel_overlapped,
            "layout_ms": res.layout_ms,
            "stage1_vlm_ms": res.stage1_vlm_ms,
            "refine_vlm_ms": res.refine_vlm_ms,
            "elapsed_ms": res.elapsed_ms,
            "events": page_events,
        }
        if page_usage is not None:
            meta["usage"] = page_usage
        return res.markdown, meta, res.layout_result, float(res.elapsed_ms)

    def _resolve_pure_1pass_layout_detector(self) -> Any | None:
        """Fail-open lookup for optional warm layout sidecar during ``pure_1pass``."""
        if not self.config.enable_pure_1pass_layout_bboxes:
            return None
        if self._layout_detector_override is None and not self.config.enable_layout_sidecar:
            return None
        try:
            detector, _, _ = self._resolve_hybrid_components()
            return detector
        except Exception as exc:
            logger.debug("pure_1pass parallel layout sidecar unavailable (fail-open): %s", exc)
            return None

    async def _parse_images_with_http(
        self,
        http: httpx.AsyncClient | None,
        sem: asyncio.Semaphore | AsyncPrioritySemaphore,
        images: list[Image.Image],
        *,
        resolved_prompt: str,
        mode: str,
        doc_name: str | None = None,
        return_md: bool = True,
        return_content_list: bool = True,
        return_tables_structured: bool = False,
        priority: int = PRIORITY_NORMAL,
    ) -> dict[str, Any]:
        page_sizes = [(int(img.width), int(img.height)) for img in images]
        doc_key = (Path(doc_name).stem if doc_name else "") or "document"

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
            page_results = await _gather_cancel_on_error(
                [
                    self._parse_page_adaptive_1p5_async(http, sem, img, resolved_prompt, priority=priority)
                    for img in images
                ]
            )
            pages_md = [
                dedup_top_red_seal_echo_title(
                    md,
                    lay,
                    page_w=sz[0],
                    page_h=sz[1],
                )[0]
                for (md, _, lay, _), sz in zip(page_results, page_sizes, strict=True)
            ]
            page_layouts = [lay for _, _, lay, _ in page_results]
            page_elapsed_ms = [ems for _, _, _, ems in page_results]
            page_usages = [_normalize_usage_dict(meta.get("usage")) for _, meta, _, _ in page_results]
            page_entries: list[dict[str, Any]] = []
            for i, (md, (_, meta, _, _), pu) in enumerate(zip(pages_md, page_results, page_usages, strict=True)):
                entry: dict[str, Any] = {"page_idx": i, "md_content": md, "adaptive_1p5": meta}
                if pu is not None:
                    entry["usage"] = dict(pu)
                page_entries.append(entry)
            md_content = "\n\n---\n\n".join(pages_md)
            content_list = build_structured_content_list(pages_md, page_layouts, page_sizes)
            page_metrics: list[dict[str, Any]] = []
            for i, ((w, h), ems, pu) in enumerate(zip(page_sizes, page_elapsed_ms, page_usages, strict=True)):
                metric: dict[str, Any] = {
                    "page_idx": i,
                    "width": w,
                    "height": h,
                    "elapsed_ms": round(float(ems), 2),
                }
                if pu is not None:
                    metric["usage"] = dict(pu)
                page_metrics.append(metric)
            doc_usage = _sum_usage_dicts(page_usages)
            shape_a_entry: dict[str, Any] = {
                "num_pages": len(pages_md),
                "page_metrics": page_metrics,
            }
            if doc_usage is not None:
                shape_a_entry["usage"] = dict(doc_usage)
            if return_md:
                shape_a_entry["md_content"] = md_content
            if return_content_list:
                shape_a_entry["content_list"] = content_list
            out: dict[str, Any] = {
                "model": self.config.model_name,
                "pipeline_mode": "adaptive_1p5",
                "serve_profile": self.config.serve_profile,
                "zero_lora_v150_weapons": self.config.effective_zero_lora_v150_weapons(pipeline_mode="adaptive_1p5"),
                "text_precision_rescue": bool(self.config.enable_text_precision_rescue),
                "prose_rejoin_v2": self.config.effective_prose_rejoin_v2(pipeline_mode="adaptive_1p5"),
                "runtime_warnings": list(readiness["warnings"]),
                "num_pages": len(pages_md),
                "pages": page_entries,
                "content_list": content_list,
                "page_metrics": page_metrics,
                "results": {doc_key: shape_a_entry},
            }
            if doc_usage is not None:
                out["usage"] = dict(doc_usage)
            if return_md:
                out["md_content"] = md_content
            if return_tables_structured:
                tables_structured = build_structured_tables(content_list)
                shape_a_entry["tables_structured"] = tables_structured
                out["tables_structured"] = tables_structured
            return out

        pure_layout_detector = (
            self._resolve_pure_1pass_layout_detector() if (return_content_list or return_tables_structured) else None
        )
        layout_sem = self._get_global_layout_sem() if pure_layout_detector is not None else None

        def _detect_layout_image(src_img: Image.Image) -> Any | None:
            rgb_copy: Image.Image | None = None
            try:
                rgb = _to_rgb(src_img)
                rgb_copy = rgb.copy() if rgb is src_img else rgb
                return pure_layout_detector.detect(rgb_copy)
            except Exception as exc:
                logger.debug("pure_1pass parallel layout detect skipped (fail-open): %s", exc)
                return None
            finally:
                if rgb_copy is not None and rgb_copy is not src_img:
                    rgb_copy.close()

        async def _run_layout_gated(img: Image.Image) -> Any | None:
            assert layout_sem is not None
            await layout_sem.acquire(priority)
            return await _run_image_thread(_detect_layout_image, img, release_on_done=layout_sem.release)

        async def _timed_1pass(img: Image.Image) -> tuple[str, float, dict[str, int] | None, Any | None]:
            t_p0 = time.perf_counter()
            if pure_layout_detector is not None and _image_needs_materialization(img):
                await _run_image_thread(img.load)

            async def _run_vlm() -> str:
                return await self._call_page_async(
                    http,
                    sem,
                    img,
                    resolved_prompt,
                    allow_stream_loop_abort=bool(self.config.enable_stream_loop_abort),
                    priority=priority,
                    preprocess_red_seal=bool(self.config.enable_pure_1pass_red_seal_preprocess),
                )

            if pure_layout_detector is not None:
                txt, page_layout = await _gather_cancel_on_error([_run_vlm(), _run_layout_gated(img)])
            else:
                txt, page_layout = await _run_vlm(), None
            page_usage = _normalize_usage_dict(getattr(txt, "usage", None))
            return str(txt), round((time.perf_counter() - t_p0) * 1000.0, 2), page_usage, page_layout

        raw_1pass = await _gather_cancel_on_error([_timed_1pass(img) for img in images])
        pages = [txt for txt, _, _, _ in raw_1pass]
        page_elapsed_ms = [ems for _, ems, _, _ in raw_1pass]
        page_usages = [u for _, _, u, _ in raw_1pass]
        page_layouts = [lay for _, _, _, lay in raw_1pass]
        def _first_text(fn: Callable[[str], tuple[str, Any]]) -> Callable[[str], str]:
            def _wrapped(txt: str) -> str:
                return fn(txt)[0]
            return _wrapped

        postproc_fns: list[Callable[[str], str]] = []
        if self.config.strip_bbox_imgs:
            from uzhi_ocr_luma.adaptive_hybrid_1p5 import strip_bbox_img_tags

            postproc_fns.append(_first_text(strip_bbox_img_tags))
        if self.config.enable_chrome_denoise:
            from uzhi_ocr_luma.webpage_chrome_filter import denoise_webpage_chrome

            postproc_fns.append(_first_text(denoise_webpage_chrome))
        if self.config.enable_document_postproc_v46:
            from uzhi_ocr_luma.document_postproc_v46 import apply_document_postproc_v46

            postproc_fns.append(_first_text(apply_document_postproc_v46))
        if self.config.enable_table_paradigm_prover:
            from uzhi_ocr_luma.table_paradigm_prover import apply_table_paradigm_prover

            postproc_fns.append(_first_text(apply_table_paradigm_prover))
        if postproc_fns:
            def _apply_fused(txt: str) -> str:
                out_t = txt
                for stage_fn in postproc_fns:
                    out_t = stage_fn(out_t)
                return out_t

            pages = await _map_pages_cpu_bounded(pages, _apply_fused)
        md_content = "\n\n---\n\n".join(pages)
        content_list = build_structured_content_list(pages, page_layouts, page_sizes)
        page_entries = []
        for i, (txt, pu) in enumerate(zip(pages, page_usages, strict=True)):
            entry = {"page_idx": i, "md_content": txt}
            if pu is not None:
                entry["usage"] = dict(pu)
            page_entries.append(entry)
        page_metrics = []
        for i, ((w, h), ems, pu) in enumerate(zip(page_sizes, page_elapsed_ms, page_usages, strict=True)):
            metric = {"page_idx": i, "width": w, "height": h, "elapsed_ms": round(float(ems), 2)}
            if pu is not None:
                metric["usage"] = dict(pu)
            page_metrics.append(metric)
        doc_usage = _sum_usage_dicts(page_usages)
        shape_a_entry = {
            "num_pages": len(pages),
            "page_metrics": page_metrics,
        }
        if doc_usage is not None:
            shape_a_entry["usage"] = dict(doc_usage)
        if return_md:
            shape_a_entry["md_content"] = md_content
        if return_content_list:
            shape_a_entry["content_list"] = content_list
        out = {
            "model": self.config.model_name,
            "pipeline_mode": "pure_1pass",
            "serve_profile": self.config.serve_profile,
            "num_pages": len(pages),
            "pages": page_entries,
            "content_list": content_list,
            "page_metrics": page_metrics,
            "results": {doc_key: shape_a_entry},
        }
        if doc_usage is not None:
            out["usage"] = dict(doc_usage)
        if return_md:
            out["md_content"] = md_content
        if return_tables_structured:
            tables_structured = build_structured_tables(content_list)
            shape_a_entry["tables_structured"] = tables_structured
            out["tables_structured"] = tables_structured
        return out

    async def parse_images_async(
        self,
        images: list[Image.Image],
        *,
        prompt: str | None = None,
        pipeline_mode: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        vlm_semaphore: asyncio.Semaphore | AsyncPrioritySemaphore | None = None,
        doc_name: str | None = None,
        return_md: bool = True,
        return_content_list: bool = True,
        return_tables_structured: bool = False,
        priority: int | None = None,
    ) -> dict[str, Any]:
        resolved_prompt = self.resolve_prompt(prompt)
        mode = (pipeline_mode or self.config.pipeline_mode or "adaptive_1p5").strip().lower()
        if mode == "1pass":
            mode = "pure_1pass"
        eff_priority = priority if priority is not None else resolve_request_priority(None, len(images))
        sem = vlm_semaphore or self._get_global_priority_sem()
        if http_client is not None:
            return await self._parse_images_with_http(
                http_client,
                sem,
                images,
                resolved_prompt=resolved_prompt,
                mode=mode,
                doc_name=doc_name,
                return_md=return_md,
                return_content_list=return_content_list,
                return_tables_structured=return_tables_structured,
                priority=eff_priority,
            )
        if self._call_vlm_override is not None and not self.config.enable_visual_diff_table_refiner:
            return await self._parse_images_with_http(
                None,
                sem,
                images,
                resolved_prompt=resolved_prompt,
                mode=mode,
                doc_name=doc_name,
                return_md=return_md,
                return_content_list=return_content_list,
                return_tables_structured=return_tables_structured,
                priority=eff_priority,
            )
        shared_http = self._get_shared_http()
        if shared_http is not None:
            return await self._parse_images_with_http(
                shared_http,
                sem,
                images,
                resolved_prompt=resolved_prompt,
                mode=mode,
                doc_name=doc_name,
                return_md=return_md,
                return_content_list=return_content_list,
                return_tables_structured=return_tables_structured,
                priority=eff_priority,
            )
        async with self._build_http_client() as ephemeral_http:
            return await self._parse_images_with_http(
                ephemeral_http,
                sem,
                images,
                resolved_prompt=resolved_prompt,
                mode=mode,
                doc_name=doc_name,
                return_md=return_md,
                return_content_list=return_content_list,
                return_tables_structured=return_tables_structured,
                priority=eff_priority,
            )

    async def parse_bytes_async(
        self,
        filename: str,
        raw_bytes: bytes,
        *,
        dpi: int | None = None,
        prompt: str | None = None,
        pipeline_mode: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        return_md: bool = True,
        return_content_list: bool = True,
        return_tables_structured: bool = False,
        priority: int | None = None,
    ) -> dict[str, Any]:
        is_pdf = filename.lower().endswith(".pdf") or raw_bytes[:5] == b"%PDF-"
        images = await _load_images_cancel_safe(
            raw_bytes,
            is_pdf=is_pdf,
            dpi=dpi or self.config.default_dpi,
            max_render_edge=self.config.max_render_edge,
        )
        img_guard = _RefCountedImageCloser(images)
        guard_token = _ACTIVE_IMAGE_GUARD.set(img_guard)
        try:
            return await self.parse_images_async(
                images,
                prompt=prompt,
                pipeline_mode=pipeline_mode,
                http_client=http_client,
                doc_name=filename,
                return_md=return_md,
                return_content_list=return_content_list,
                return_tables_structured=return_tables_structured,
                priority=priority,
            )
        finally:
            _ACTIVE_IMAGE_GUARD.reset(guard_token)
            img_guard.release()

    def parse_file(
        self,
        path: str | Path,
        *,
        dpi: int | None = None,
        prompt: str | None = None,
        pipeline_mode: str | None = None,
        return_md: bool = True,
        return_content_list: bool = True,
        return_tables_structured: bool = False,
    ) -> dict[str, Any]:
        file_path = Path(path)
        return asyncio.run(
            self.parse_bytes_async(
                file_path.name,
                file_path.read_bytes(),
                dpi=dpi,
                prompt=prompt,
                pipeline_mode=pipeline_mode,
                return_md=return_md,
                return_content_list=return_content_list,
                return_tables_structured=return_tables_structured,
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
                    images = await _load_images_cancel_safe(
                        raw,
                        is_pdf=is_pdf,
                        dpi=resolved_dpi,
                        max_render_edge=self.config.max_render_edge,
                    )
                    img_guard = _RefCountedImageCloser(images)
                    guard_token = _ACTIVE_IMAGE_GUARD.set(img_guard)
                    try:
                        res = await self._parse_images_with_http(
                            http, sem, images, resolved_prompt=resolved_prompt, mode=mode
                        )
                    finally:
                        _ACTIVE_IMAGE_GUARD.reset(guard_token)
                        img_guard.release()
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
