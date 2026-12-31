"""Regression tests for v3.1.29 PDF render edge cap, priority-gated red-seal preprocess, and off-loop layout copy."""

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

from uzhi_ocr_luma.client import (
    UzhiOCRLumaClient,
    _prepare_vlm_image,
    load_document_images,
)
from uzhi_ocr_luma.config import DEFAULT_MAX_RENDER_EDGE, UzhiOCRLumaConfig
from uzhi_ocr_luma.priority_gate import PRIORITY_HIGH, PRIORITY_LOW
from uzhi_ocr_luma.serve import create_app


def _make_blank_pdf_bytes(width_pt: float, height_pt: float, pages: int = 1) -> bytes:
    """Create a minimal valid PDF with explicit MediaBox dimensions (no external deps)."""
    objects: list[bytes] = []
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    kids = " ".join(f"{3 + i} 0 R" for i in range(pages))
    objects.append(f"2 0 obj\n<< /Type /Pages /Kids [ {kids} ] /Count {pages} >>\nendobj\n".encode())
    for i in range(pages):
        obj_id = 3 + i
        objects.append(
            f"{obj_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width_pt:.2f} {height_pt:.2f}] >>\nendobj\n".encode()
        )
    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(buf.tell())
        buf.write(obj)
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode())
    buf.write(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode())
    return buf.getvalue()


def test_load_document_images_caps_oversized_mediabox_pdf() -> None:
    """Giant scanned PDFs (e.g. 2407x3483 pt GB standards) must be capped at max_render_edge instead of 78 MP."""
    giant_pdf = _make_blank_pdf_bytes(2407.0, 3483.0, pages=2)
    imgs = load_document_images(giant_pdf, is_pdf=True, dpi=220)
    try:
        assert len(imgs) == 2
        for img in imgs:
            assert max(img.size) <= DEFAULT_MAX_RENDER_EDGE + 2
            assert max(img.size) >= DEFAULT_MAX_RENDER_EDGE - 10
            # Aspect ratio preserved (~0.691)
            assert abs((img.width / img.height) - (2407.0 / 3483.0)) < 0.02
    finally:
        for img in imgs:
            img.close()


def test_load_document_images_leaves_standard_a4_untouched_and_supports_disable() -> None:
    """Standard A4 @ 200 DPI (1653x2339) is unaffected by default 2400 cap; max_render_edge=0 disables capping."""
    a4_pdf = _make_blank_pdf_bytes(595.0, 842.0, pages=1)
    imgs_a4 = load_document_images(a4_pdf, is_pdf=True, dpi=200)
    try:
        assert len(imgs_a4) == 1
        assert abs(imgs_a4[0].width - 1653) <= 3
        assert abs(imgs_a4[0].height - 2339) <= 3
    finally:
        for img in imgs_a4:
            img.close()

    # Explicitly overriding cap to 1200 caps even A4
    imgs_small = load_document_images(a4_pdf, is_pdf=True, dpi=200, max_render_edge=1200)
    try:
        assert max(imgs_small[0].size) <= 1202
    finally:
        for img in imgs_small:
            img.close()

    # Explicitly setting 0 disables cap (use moderate 1000x1400 pt @ 200 DPI -> 2778x3889 > 2400)
    med_pdf = _make_blank_pdf_bytes(1000.0, 1400.0, pages=1)
    imgs_uncapped = load_document_images(med_pdf, is_pdf=True, dpi=200, max_render_edge=0)
    try:
        assert max(imgs_uncapped[0].size) > 3500
    finally:
        for img in imgs_uncapped:
            img.close()


def test_prepare_vlm_image_runs_red_seal_on_resized_image(monkeypatch: pytest.MonkeyPatch) -> None:
    """Red-seal detection must inspect the downscaled <= max_image_edge image, not the raw multi-megapixel scan."""
    seen_sizes: list[tuple[int, int]] = []

    import uzhi_ocr_luma.zero_lora_v150_pipeline as pipe_mod

    def _fake_detect(img: Image.Image, *, seal_overlap: bool = False) -> tuple[bool, float, Any]:
        _ = seal_overlap
        seen_sizes.append(img.size)
        return False, 0.0, None

    monkeypatch.setattr(pipe_mod, "detect_red_seal_in_crop", _fake_detect)

    big = Image.new("RGB", (3200, 4600), (255, 255, 255))
    try:
        out = _prepare_vlm_image(big, resize_long_edge=True, max_image_edge=1792, preprocess_red_seal=True)
        try:
            assert seen_sizes == [(1247, 1792)]
            assert out.size == (1247, 1792)
        finally:
            if out is not big:
                out.close()
    finally:
        big.close()


@pytest.mark.asyncio
async def test_pure_1pass_red_seal_preprocess_is_priority_gated_and_runs_once_across_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HIGH-priority pages must preempt queued LOW-priority pages BEFORE LOW runs red-seal CPU preprocess."""
    import uzhi_ocr_luma.zero_lora_v150_pipeline as pipe_mod

    seal_events: list[str] = []
    first_slot_entered = asyncio.Event()
    release_first_slot = asyncio.Event()
    retry_attempts = {"low_retry": 0}

    def _fake_detect(img: Image.Image, *, seal_overlap: bool = False) -> tuple[bool, float, Any]:
        _ = seal_overlap
        tag = f"{img.width}x{img.height}"
        seal_events.append(tag)
        return False, 0.0, None

    monkeypatch.setattr(pipe_mod, "detect_red_seal_in_crop", _fake_detect)

    async def _handler(req: httpx.Request) -> httpx.Response:
        # Distinguish requests by payload marker in prompt text
        body = json.loads(req.content.decode())
        prompt_text = body["messages"][0]["content"][1]["text"]
        if prompt_text == "blocker":
            first_slot_entered.set()
            await release_first_slot.wait()
        elif prompt_text == "low_retry":
            retry_attempts["low_retry"] += 1
            if retry_attempts["low_retry"] == 1:
                return httpx.Response(503, text="busy")
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            content=json.dumps({"choices": [{"message": {"content": prompt_text}, "finish_reason": "stop"}]}).encode(),
        )

    cfg = UzhiOCRLumaConfig(
        vllm_url="http://mock-vllm/v1",
        pipeline_mode="pure_1pass",
        concurrency=1,
        max_image_edge=1000,
        enable_pure_1pass_red_seal_preprocess=True,
        enable_pure_1pass_layout_bboxes=False,
        strict_runtime_deps=False,
    )
    img_blocker = Image.new("RGB", (300, 400), (255, 255, 255))
    img_low = Image.new("RGB", (500, 600), (255, 255, 255))
    img_high = Image.new("RGB", (700, 800), (255, 255, 255))

    async with UzhiOCRLumaClient(cfg) as client:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
            t_blocker = asyncio.create_task(
                client.parse_images_async([img_blocker], prompt="blocker", http_client=http, priority=PRIORITY_LOW)
            )
            await first_slot_entered.wait()
            # Enqueue LOW first, then HIGH while slot 1 is occupied
            t_low = asyncio.create_task(
                client.parse_images_async([img_low], prompt="low_retry", http_client=http, priority=PRIORITY_LOW)
            )
            await asyncio.sleep(0.02)
            t_high = asyncio.create_task(
                client.parse_images_async([img_high], prompt="high", http_client=http, priority=PRIORITY_HIGH)
            )
            await asyncio.sleep(0.02)
            # Neither LOW nor HIGH should have run red-seal CPU work while waiting behind blocker!
            assert seal_events == ["300x400"]

            release_first_slot.set()
            res_blocker, res_high, res_low = await asyncio.gather(t_blocker, t_high, t_low)

    assert res_blocker["md_content"] == "blocker"
    assert res_high["md_content"] == "high"
    assert res_low["md_content"] == "low_retry"
    # HIGH (700x800) must have run red-seal BEFORE LOW (500x600), and LOW ran red-seal ONLY ONCE despite 503 retry!
    assert seal_events == ["300x400", "700x800", "500x600"]
    assert retry_attempts["low_retry"] == 2


@pytest.mark.asyncio
async def test_pure_1pass_layout_copy_runs_off_event_loop_with_lazy_image() -> None:
    """Layout RGB copy must run off uvicorn's event loop and stay safe with an unloaded lazy PIL.Image."""
    main_tid = threading.get_ident()
    layout_tids: list[int] = []

    class _FakeDetector:
        def detect(self, img: Image.Image) -> Any:
            layout_tids.append(threading.get_ident())
            assert img.mode == "RGB"
            return []

    buf = io.BytesIO()
    Image.new("RGBA", (120, 160), (240, 240, 240, 255)).save(buf, format="PNG")
    buf.seek(0)
    lazy_img = Image.open(buf)
    img_dict = lazy_img.__dict__
    assert (img_dict["_im"] is None) if "_im" in img_dict else (img_dict.get("im") is None)  # genuinely lazy / unloaded

    cfg = UzhiOCRLumaConfig(
        vllm_url="http://mock-vllm/v1",
        pipeline_mode="pure_1pass",
        enable_pure_1pass_layout_bboxes=True,
        strict_runtime_deps=False,
    )
    async with UzhiOCRLumaClient(cfg, call_vlm_override=lambda img, _p: f"ok-{img.size[0]}x{img.size[1]}") as client:
        client._resolve_pure_1pass_layout_detector = lambda: _FakeDetector()  # type: ignore[method-assign]
        res = await client.parse_images_async([lazy_img])
    lazy_img.close()
    assert res["md_content"] == "ok-120x160"
    assert layout_tids and all(tid != main_tid for tid in layout_tids)


def test_health_exposes_max_render_edge() -> None:
    cfg = UzhiOCRLumaConfig(vllm_url="http://mock-vllm/v1", max_render_edge=2400, strict_runtime_deps=False)
    app = create_app(client=UzhiOCRLumaClient(cfg))
    with TestClient(app) as tc:
        r = tc.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["capabilities"]["max_render_edge"] == 2400


def test_config_clamps_negative_max_render_edge_and_preserves_production_1p5_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Negative max_render_edge clamps to 0; production_1p5 preserves full A4 @ 240 DPI (~1983x2807)."""
    monkeypatch.delenv("UZHI_OCR_LUMA_MAX_RENDER_EDGE", raising=False)
    monkeypatch.delenv("UZHI_OCR_LUMA_DEFAULT_DPI", raising=False)
    monkeypatch.delenv("UZHI_OCR_LUMA_MAX_IMAGE_EDGE", raising=False)

    neg_cfg = UzhiOCRLumaConfig(vllm_url="http://mock-vllm/v1", max_render_edge=-5, strict_runtime_deps=False)
    assert neg_cfg.max_render_edge == 0

    prod_cfg = UzhiOCRLumaConfig(
        vllm_url="http://mock-vllm/v1", serve_profile="production_1p5", strict_runtime_deps=False
    )
    assert prod_cfg.default_dpi == 240
    assert prod_cfg.max_image_edge == 2800
    assert prod_cfg.max_render_edge >= 2807

    a4_pdf = _make_blank_pdf_bytes(595.0, 842.0, pages=1)
    imgs = load_document_images(a4_pdf, is_pdf=True, dpi=prod_cfg.default_dpi, max_render_edge=prod_cfg.max_render_edge)
    try:
        assert abs(imgs[0].width - 1983) <= 4
        assert abs(imgs[0].height - 2807) <= 4
    finally:
        for im in imgs:
            im.close()


def test_load_document_images_caps_extreme_100k_pt_cad_pdf() -> None:
    """Extreme CAD MediaBox (100,000x100,000 pt) must still respect max_render_edge (not 5000px floor bypass)."""
    cad_pdf = _make_blank_pdf_bytes(100_000.0, 100_000.0, pages=1)
    imgs = load_document_images(cad_pdf, is_pdf=True, dpi=200, max_render_edge=2400)
    try:
        assert len(imgs) == 1
        assert max(imgs[0].size) <= 2402
        assert max(imgs[0].size) >= 2390
    finally:
        for im in imgs:
            im.close()


def test_prepare_vlm_image_has_red_seal_true_replaces_resized_and_keeps_caller_image_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When has_red_seal=True on RGBA input, cleaned image replaces intermediate without closing caller's image."""
    import uzhi_ocr_luma.zero_lora_v150_pipeline as pipe_mod

    monkeypatch.setattr(pipe_mod, "detect_red_seal_in_crop", lambda img, seal_overlap=False: (True, 0.05, None))
    # Also verify suppress_red_seal_rgb returning same object does not close it!
    monkeypatch.setattr(pipe_mod, "suppress_red_seal_rgb", lambda rgb: (rgb, {"applied": True}))

    rgba = Image.new("RGBA", (2400, 3200), (255, 255, 255, 255))
    try:
        out = _prepare_vlm_image(rgba, resize_long_edge=True, max_image_edge=1600, preprocess_red_seal=True)
        try:
            assert out.mode == "RGB"
            assert out.size == (1200, 1600)
            assert out.getpixel((0, 0)) == (255, 255, 255)
        finally:
            if out is not rgba:
                out.close()
        # Caller's original RGBA image must remain open and readable
        assert rgba.getpixel((0, 0)) == (255, 255, 255, 255)
    finally:
        rgba.close()


@pytest.mark.asyncio
async def test_cancellation_and_vlm_error_preserve_layout_sem_cap_and_prevent_use_after_close() -> None:
    """Reproduces both Red-Team MAJORs: (1) VLM 400 error mid-layout must not close img underneath active thread;
    (2) cancelling layout tasks must NOT release layout_sem until the underlying OS thread exits.
    """
    active_lock = threading.Lock()
    active_in_detect = 0
    max_active_in_detect = 0
    worker_errors: list[BaseException] = []
    entered = threading.Event()
    allow_finish = threading.Event()

    class _SlowBlockingDetector:
        def detect(self, img: Image.Image) -> Any:
            nonlocal active_in_detect, max_active_in_detect
            with active_lock:
                active_in_detect += 1
                max_active_in_detect = max(max_active_in_detect, active_in_detect)
            entered.set()
            try:
                allow_finish.wait(timeout=3.0)
                # Touch pixels to prove image is NOT closed underneath this thread!
                _ = img.getpixel((0, 0))
                return []
            except BaseException as exc:  # noqa: BLE001
                worker_errors.append(exc)
                raise
            finally:
                with active_lock:
                    active_in_detect -= 1

    async def _fail_400(_req: httpx.Request) -> httpx.Response:
        # Give layout thread a moment to enter detect() before failing VLM with HTTP 400
        await asyncio.sleep(0.03)
        return httpx.Response(400, text="bad request")

    cfg = UzhiOCRLumaConfig(
        vllm_url="http://mock-vllm/v1",
        pipeline_mode="pure_1pass",
        concurrency=1,
        enable_pure_1pass_layout_bboxes=True,
        strict_runtime_deps=False,
    )
    pdf_bytes = _make_blank_pdf_bytes(595.0, 842.0, pages=1)
    async with UzhiOCRLumaClient(cfg) as client:
        client._resolve_pure_1pass_layout_detector = lambda: _SlowBlockingDetector()  # type: ignore[method-assign]
        layout_sem = client._get_global_layout_sem()
        async with httpx.AsyncClient(transport=httpx.MockTransport(_fail_400)) as http:
            # 1) Sibling VLM 400 failure while layout thread is active
            with pytest.raises(httpx.HTTPStatusError):
                await client.parse_bytes_async("a4.pdf", pdf_bytes, http_client=http)
            assert entered.is_set()
            # Permit MUST remain held while thread is still running!
            assert layout_sem.inflight == 1

            # 2) Enqueue a second request and cancel it while first thread still holds the single permit
            t2 = asyncio.create_task(client.parse_bytes_async("a4.pdf", pdf_bytes, http_client=http))
            await asyncio.sleep(0.05)
            t2.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t2

            # Release the first thread and wait briefly for executor done_callback
            allow_finish.set()
            for _ in range(50):
                if layout_sem.inflight == 0:
                    break
                await asyncio.sleep(0.02)

        assert layout_sem.inflight == 0
    assert max_active_in_detect == 1
    assert worker_errors == []


@pytest.mark.asyncio
async def test_multiframe_tiff_and_dirty_palette_materialize_safely_before_parallel_layout() -> None:
    """Multi-frame seeked TIFF (non-empty tile) and dirty-palette P-mode image materialize before parallel threads."""
    from uzhi_ocr_luma.client import _image_needs_materialization

    # 1) Multi-frame TIFF after load() + seek(1) keeps _im non-None while tile is repopulated
    tiff_buf = io.BytesIO()
    f0 = Image.new("RGB", (64, 64), (200, 200, 200))
    f1 = Image.new("RGB", (64, 64), (100, 120, 140))
    f0.save(tiff_buf, format="TIFF", save_all=True, append_images=[f1])
    f0.close()
    f1.close()
    tiff_buf.seek(0)
    tiff_img = Image.open(tiff_buf)
    tiff_img.load()
    tiff_img.seek(1)
    assert _image_needs_materialization(tiff_img) is True

    # 2) Dirty-palette P-mode image
    pal_img = Image.new("P", (64, 64), 0)
    pal_img.putpalette([i % 256 for i in range(768)])
    assert pal_img.palette is not None
    pal_img.palette.dirty = 1
    assert _image_needs_materialization(pal_img) is True

    class _DummyDet:
        def detect(self, img: Image.Image) -> Any:
            assert img.mode == "RGB"
            _ = img.getpixel((0, 0))
            return []

    cfg = UzhiOCRLumaConfig(
        vllm_url="http://mock-vllm/v1",
        pipeline_mode="pure_1pass",
        enable_pure_1pass_layout_bboxes=True,
        strict_runtime_deps=False,
    )
    async with UzhiOCRLumaClient(cfg, call_vlm_override=lambda im, _p: f"ok-{im.mode}-{im.getpixel((0, 0))}") as client:
        client._resolve_pure_1pass_layout_detector = lambda: _DummyDet()  # type: ignore[method-assign]
        res_tiff = await client.parse_images_async([tiff_img])
        res_pal = await client.parse_images_async([pal_img])
    assert res_tiff["md_content"] == "ok-RGB-(100, 120, 140)"
    assert res_pal["md_content"].startswith("ok-RGB-")
    assert pal_img.getpixel((0, 0)) == 0
    tiff_img.close()
    pal_img.close()

