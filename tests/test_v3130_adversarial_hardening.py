"""Regression tests for v3.1.30 adversarial hardening (corrupt 422, sibling cancel, multi-file page_idx, adaptive_1p5 guard)."""

from __future__ import annotations

import asyncio
import io
import json
import threading
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from uzhi_ocr_luma.client import UzhiOCRLumaClient, _load_images_cancel_safe
from uzhi_ocr_luma.config import UzhiOCRLumaConfig
from uzhi_ocr_luma.serve import create_app


def _make_png_bytes(w: int = 80, h: int = 80) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (250, 250, 250)).save(buf, format="PNG")
    return buf.getvalue()


def test_serve_corrupt_pdf_and_corrupt_image_return_422_not_500() -> None:
    cfg = UzhiOCRLumaConfig(
        vllm_url="http://mock-vllm/v1", pipeline_mode="pure_1pass", strict_runtime_deps=False
    )
    app = create_app(client=UzhiOCRLumaClient(cfg, call_vlm_override=lambda _im, _p: "ok"))
    with TestClient(app) as tc:
        r_pdf = tc.post("/parse", files={"file": ("broken.pdf", b"%PDF-1.4\n1 0 obj<<broken", "application/pdf")})
        assert r_pdf.status_code == 422
        r_img = tc.post("/parse", files={"file": ("broken.png", b"not-an-image-bytes", "image/png")})
        assert r_img.status_code == 422


def test_serve_transient_vlm_oserror_not_misclassified_as_422() -> None:
    """Network/timeout OSError during VLM inference must NOT be mapped to non-retryable HTTP 422."""
    cfg = UzhiOCRLumaConfig(
        vllm_url="http://mock-vllm/v1", pipeline_mode="pure_1pass", strict_runtime_deps=False
    )

    def _boom(_im: Any, _p: str) -> str:
        raise TimeoutError("upstream vllm timed out")

    app = create_app(client=UzhiOCRLumaClient(cfg, call_vlm_override=_boom))
    with TestClient(app, raise_server_exceptions=False) as tc:
        r = tc.post("/parse", files={"file": ("valid.png", _make_png_bytes(64, 64), "image/png")})
        assert r.status_code == 500


def test_serve_multifile_reindexes_page_idx_sequentially_and_preserves_small_auto_priority() -> None:
    seen_priorities: list[int | None] = []
    cfg = UzhiOCRLumaConfig(
        vllm_url="http://mock-vllm/v1",
        pipeline_mode="pure_1pass",
        enable_pure_1pass_layout_bboxes=False,
        strict_runtime_deps=False,
    )
    client = UzhiOCRLumaClient(cfg, call_vlm_override=lambda _im, _p: "hello world")
    orig_parse = client.parse_bytes_async

    async def _spy_parse(*args: Any, **kwargs: Any) -> dict[str, Any]:
        seen_priorities.append(kwargs.get("priority"))
        return await orig_parse(*args, **kwargs)

    client.parse_bytes_async = _spy_parse  # type: ignore[method-assign]
    app = create_app(client=client)
    p1 = _make_png_bytes(64, 64)
    p2 = _make_png_bytes(64, 64)
    with TestClient(app) as tc:
        r = tc.post(
            "/parse",
            files=[("files", ("a.png", p1, "image/png")), ("files", ("b.png", p2, "image/png"))],
        )
        assert r.status_code == 200
        body = r.json()
    assert [p["page_idx"] for p in body["pages"]] == [0, 1]
    assert [m["page_idx"] for m in body["page_metrics"]] == [0, 1]
    assert all(c["page_idx"] in (0, 1) for c in body["content_list"])
    assert len({c["page_idx"] for c in body["content_list"]}) == 2
    # <=5 uploads with no X-Priority leave priority=None so each file auto-scores by its own page count
    assert seen_priorities == [None, None]


@pytest.mark.asyncio
async def test_pure_1pass_partial_page_error_cancels_siblings_cleanly() -> None:
    """When page 0 fails with HTTP 400, queued sibling pages must be cancelled and drained (no detached errors)."""
    calls = {"count": 0}
    sibling_cancelled = asyncio.Event()

    async def _handler(_req: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] == 1:
            return httpx.Response(400, text="bad page 0")
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            sibling_cancelled.set()
            raise
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            content=json.dumps({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}).encode(),
        )

    cfg = UzhiOCRLumaConfig(
        vllm_url="http://mock-vllm/v1",
        pipeline_mode="pure_1pass",
        concurrency=4,
        enable_pure_1pass_layout_bboxes=False,
        strict_runtime_deps=False,
    )
    imgs = [Image.new("RGB", (64, 64), (255, 255, 255)) for _ in range(3)]
    async with UzhiOCRLumaClient(cfg) as client:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
            with pytest.raises(httpx.HTTPStatusError):
                await client.parse_images_async(imgs, http_client=http)
        assert client._get_global_priority_sem().inflight == 0
    for im in imgs:
        im.close()


@pytest.mark.asyncio
async def test_load_images_cancel_safe_closes_orphaned_images_on_disconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    """If caller cancels mid-load_document_images, late-completing PIL images must still be closed."""
    import uzhi_ocr_luma.client as client_mod

    started = threading.Event()
    release = threading.Event()
    closed_flags: list[bool] = []

    class _TrackedImg:
        def close(self) -> None:
            closed_flags.append(True)

    def _slow_load(_raw: bytes, *, is_pdf: bool, dpi: int = 200, max_render_edge: int = 2400) -> list[Any]:
        _ = (is_pdf, dpi, max_render_edge)
        started.set()
        release.wait(timeout=3.0)
        return [_TrackedImg(), _TrackedImg()]

    monkeypatch.setattr(client_mod, "_load_document_images_compat", _slow_load)
    task = asyncio.create_task(_load_images_cancel_safe(b"%PDF-fake", is_pdf=True, dpi=200, max_render_edge=2400))
    for _ in range(50):
        if started.is_set():
            break
        await asyncio.sleep(0.01)
    assert started.is_set()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    for _ in range(50):
        if len(closed_flags) == 2:
            break
        await asyncio.sleep(0.02)
    assert len(closed_flags) == 2
