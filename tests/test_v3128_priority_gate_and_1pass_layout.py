"""Regression & adversarial tests for v3.1.28: Global AsyncPrioritySemaphore & pure_1pass parallel layout bboxes."""

from __future__ import annotations

import asyncio
import io
import time
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from uzhi_ocr_luma.client import UzhiOCRLumaClient
from uzhi_ocr_luma.config import UzhiOCRLumaConfig
from uzhi_ocr_luma.pp_doclayout_v4 import LayoutPageResult, PPDocLayoutV4Block
from uzhi_ocr_luma.priority_gate import (
    PRIORITY_HIGH,
    PRIORITY_LOW,
    PRIORITY_NORMAL,
    AsyncPrioritySemaphore,
    parse_priority_header,
    resolve_request_priority,
)
from uzhi_ocr_luma.serve import create_app


def _make_png_bytes(w: int = 400, h: int = 500) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def test_priority_header_and_page_count_autoscoring() -> None:
    assert parse_priority_header("high") == PRIORITY_HIGH
    assert parse_priority_header("URGENT") == PRIORITY_HIGH
    assert parse_priority_header("normal") == PRIORITY_NORMAL
    assert parse_priority_header("low") == PRIORITY_LOW
    assert parse_priority_header("25") == 25
    assert parse_priority_header("-5") == 0
    assert parse_priority_header("999") == 100
    assert parse_priority_header("garbage") is None
    assert parse_priority_header(None) is None

    assert resolve_request_priority(None, 1) == PRIORITY_HIGH
    assert resolve_request_priority(None, 4) == PRIORITY_HIGH
    assert resolve_request_priority(None, 5) == PRIORITY_NORMAL
    assert resolve_request_priority(None, 20) == PRIORITY_NORMAL
    assert resolve_request_priority(None, 21) == PRIORITY_LOW
    assert resolve_request_priority("low", 1) == PRIORITY_LOW
    assert resolve_request_priority("high", 50) == PRIORITY_HIGH


@pytest.mark.asyncio
async def test_priority_semaphore_ordering_aging_and_cancellation_safety() -> None:
    sem = AsyncPrioritySemaphore(limit=1, aging_sec=10.0)
    order: list[str] = []

    await sem.acquire(PRIORITY_NORMAL)
    assert sem.inflight == 1 and sem.queued == 0

    async def _worker(label: str, prio: int) -> None:
        async with sem.slot(prio):
            order.append(label)
            await asyncio.sleep(0.005)

    t_low1 = asyncio.create_task(_worker("low1", PRIORITY_LOW))
    t_low2 = asyncio.create_task(_worker("low2", PRIORITY_LOW))
    t_norm = asyncio.create_task(_worker("norm", PRIORITY_NORMAL))
    t_high = asyncio.create_task(_worker("high", PRIORITY_HIGH))
    t_cancel = asyncio.create_task(_worker("cancelled", PRIORITY_HIGH))
    await asyncio.sleep(0.01)
    assert sem.queued == 5

    # Cancel a queued high-priority waiter before release -> never leaks a slot
    t_cancel.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t_cancel
    assert sem.queued == 4

    sem.release()
    await asyncio.gather(t_low1, t_low2, t_norm, t_high)
    assert order == ["high", "norm", "low1", "low2"]
    assert sem.inflight == 0 and sem.queued == 0

    # Anti-starvation aging: fast aging_sec=0.05 lets an old LOW waiter overtake a fresh HIGH waiter
    sem_aging = AsyncPrioritySemaphore(limit=1, aging_sec=0.05)
    aging_order: list[str] = []
    await sem_aging.acquire(PRIORITY_NORMAL)

    async def _aging_worker(label: str, prio: int) -> None:
        async with sem_aging.slot(prio):
            aging_order.append(label)

    # Low priority 90 waiting ~0.12s -> ages by -2.4, wait enough to beat priority 12? Use 20 vs 18 for fast test!
    t_old = asyncio.create_task(_aging_worker("old_low", 20))
    await asyncio.sleep(0.15)  # effective prio = 20 - 3.0 = 17 < 18
    t_new = asyncio.create_task(_aging_worker("new_high", 18))
    await asyncio.sleep(0.005)
    sem_aging.release()
    await asyncio.gather(t_old, t_new)
    assert aging_order == ["old_low", "new_high"]
    assert sem_aging.inflight == 0 and sem_aging.queued == 0

    # Handed-off slot cancellation safety: cancel task AFTER set_result before it resumes
    sem_handoff = AsyncPrioritySemaphore(limit=1)
    await sem_handoff.acquire()
    t_handoff = asyncio.create_task(sem_handoff.acquire(PRIORITY_HIGH))
    await asyncio.sleep(0.005)
    sem_handoff.release()  # Transfers slot to t_handoff.fut (not yet resumed)
    t_handoff.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t_handoff
    # Slot MUST be returned cleanly instead of leaking!
    assert sem_handoff.inflight == 0 and sem_handoff.queued == 0


@pytest.mark.asyncio
async def test_client_global_priority_cap_across_concurrent_requests() -> None:
    peak_inflight = 0
    cur_inflight = 0
    seen_order: list[str] = []

    async def _mock_vllm(request: httpx.Request) -> httpx.Response:
        nonlocal peak_inflight, cur_inflight
        cur_inflight += 1
        peak_inflight = max(peak_inflight, cur_inflight)
        try:
            body = request.content.decode("utf-8", errors="ignore")
            tag = "SMALL" if "TAG_SMALL" in body else "LARGE"
            seen_order.append(tag)
            await asyncio.sleep(0.05)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": f"ok_{tag}"}, "finish_reason": "stop"}]},
            )
        finally:
            cur_inflight -= 1

    cfg = UzhiOCRLumaConfig(
        vllm_url="http://mock-vllm/v1",
        pipeline_mode="pure_1pass",
        concurrency=2,
        enable_layout_sidecar=False,
        strict_runtime_deps=False,
    )
    client = UzhiOCRLumaClient(cfg)
    imgs_large = [Image.new("RGB", (200, 200), (255, 255, 255)) for _ in range(6)]
    imgs_small = [Image.new("RGB", (200, 200), (255, 255, 255))]
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_vllm)) as http:
            t_large = asyncio.create_task(
                client.parse_images_async(
                    imgs_large, prompt="TAG_LARGE", http_client=http, priority=PRIORITY_LOW
                )
            )
            await asyncio.sleep(0.01)  # Large grabs both slots (2/6 running, 4/6 queued at LOW)
            t_small = asyncio.create_task(
                client.parse_images_async(
                    imgs_small, prompt="TAG_SMALL", http_client=http, priority=PRIORITY_HIGH
                )
            )
            res_large, res_small = await asyncio.gather(t_large, t_small)
        assert res_small["num_pages"] == 1
        assert res_large["num_pages"] == 6
        assert peak_inflight <= 2
        # Small high-priority page must preempt remaining 4 queued large pages (runs 3rd, not 7th!)
        assert seen_order.index("SMALL") <= 3
        assert client.queue_stats() == {"max_inflight_pages": 2, "inflight_pages": 0, "queued_pages": 0}
    finally:
        for im in imgs_large + imgs_small:
            im.close()


@pytest.mark.asyncio
async def test_pure_1pass_runs_layout_in_parallel_and_emits_real_bboxes() -> None:
    vlm_started = 0.0
    layout_started = 0.0

    class _FakeDetector:
        def __init__(self, *, should_fail: bool = False) -> None:
            self.calls = 0
            self.should_fail = should_fail

        def detect(self, img: Image.Image) -> LayoutPageResult:
            nonlocal layout_started
            self.calls += 1
            layout_started = time.perf_counter()
            time.sleep(0.14)
            if self.should_fail:
                raise RuntimeError("simulated onnx error")
            return LayoutPageResult(
                blocks=[
                    PPDocLayoutV4Block(
                        category="doc_title",
                        confidence=0.96,
                        polygon=((80.0, 40.0), (720.0, 40.0), (720.0, 100.0), (80.0, 100.0)),
                        reading_order_rank=0,
                    ),
                    PPDocLayoutV4Block(
                        category="table",
                        confidence=0.98,
                        polygon=((60.0, 160.0), (740.0, 160.0), (740.0, 460.0), (60.0, 460.0)),
                        reading_order_rank=1,
                    ),
                ],
                image_width=img.width,
                image_height=img.height,
            )

    async def _slow_vllm(_req: httpx.Request) -> httpx.Response:
        nonlocal vlm_started
        vlm_started = time.perf_counter()
        await asyncio.sleep(0.24)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "# 标题\n\n<table><tr><td>营收</td><td>100</td></tr></table>"},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    det = _FakeDetector()
    cfg = UzhiOCRLumaConfig(
        vllm_url="http://mock-vllm/v1",
        pipeline_mode="pure_1pass",
        enable_layout_sidecar=True,
        enable_pure_1pass_layout_bboxes=True,
        strict_runtime_deps=False,
    )
    client = UzhiOCRLumaClient(cfg, layout_detector_override=det)
    im = Image.new("RGB", (800, 1000), (255, 255, 255))
    try:
        t0 = time.perf_counter()
        async with httpx.AsyncClient(transport=httpx.MockTransport(_slow_vllm)) as http:
            res = await client.parse_images_async([im], http_client=http, doc_name="scan.png")
        wall = time.perf_counter() - t0
        assert det.calls == 1
        # Parallel overlap: wall time stays close to max(0.24, 0.14), well under serial 0.38+
        assert wall < 0.34
        assert abs(layout_started - vlm_started) < 0.12
        cl = res["content_list"]
        assert len(cl) == 2
        assert cl[0]["type"] == "heading" and cl[0]["bbox"] == [100, 40, 900, 100]
        assert cl[0]["bbox_source"] == "layout_band_zip" and "bbox_unverified" not in cl[0]
        assert cl[1]["type"] == "table" and cl[1]["bbox_source"] == "layout_anchor"
        assert cl[1]["bbox"] == [75, 160, 925, 460]

        # Fail-open when layout detector raises
        bad_det = _FakeDetector(should_fail=True)
        client_bad = UzhiOCRLumaClient(cfg, layout_detector_override=bad_det)
        async with httpx.AsyncClient(transport=httpx.MockTransport(_slow_vllm)) as http:
            res_bad = await client_bad.parse_images_async([im], http_client=http, doc_name="scan.png")
        assert res_bad["num_pages"] == 1 and "bbox" not in res_bad["content_list"][0]

        # Opt-out flag skips layout sidecar completely
        cfg_off = UzhiOCRLumaConfig(
            vllm_url="http://mock-vllm/v1",
            pipeline_mode="pure_1pass",
            enable_pure_1pass_layout_bboxes=False,
            strict_runtime_deps=False,
        )
        det_off = _FakeDetector()
        client_off = UzhiOCRLumaClient(cfg_off, layout_detector_override=det_off)
        async with httpx.AsyncClient(transport=httpx.MockTransport(_slow_vllm)) as http:
            res_off = await client_off.parse_images_async([im], http_client=http, doc_name="scan.png")
        assert det_off.calls == 0 and "bbox" not in res_off["content_list"][0]

        # return_content_list=False + return_tables_structured=True MUST still run layout and emit table bboxes
        det_tbl = _FakeDetector()
        client_tbl = UzhiOCRLumaClient(cfg, layout_detector_override=det_tbl)
        async with httpx.AsyncClient(transport=httpx.MockTransport(_slow_vllm)) as http:
            res_tbl = await client_tbl.parse_images_async(
                [im], http_client=http, doc_name="scan.png", return_content_list=False, return_tables_structured=True
            )
        assert det_tbl.calls == 1
        assert res_tbl["tables_structured"][0]["bbox"] == [75, 160, 925, 460]
    finally:
        im.close()


@pytest.mark.asyncio
async def test_retry_backoff_releases_global_permit_for_high_priority_requests() -> None:
    events: list[str] = []
    low_attempts = [0]

    async def _mock_vllm(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8", errors="ignore")
        if "LOW_RETRY" in body:
            low_attempts[0] += 1
            events.append(f"low_attempt_{low_attempts[0]}")
            if low_attempts[0] == 1:
                return httpx.Response(503, text="busy")
            return httpx.Response(200, json={"choices": [{"message": {"content": "low_ok"}, "finish_reason": "stop"}]})
        events.append("high_ok")
        return httpx.Response(200, json={"choices": [{"message": {"content": "high_ok"}, "finish_reason": "stop"}]})

    cfg = UzhiOCRLumaConfig(
        vllm_url="http://mock-vllm/v1",
        pipeline_mode="pure_1pass",
        concurrency=1,
        enable_layout_sidecar=False,
        strict_runtime_deps=False,
    )
    client = UzhiOCRLumaClient(cfg)
    im = Image.new("RGB", (120, 120), (255, 255, 255))
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_vllm)) as http:
            t_low = asyncio.create_task(
                client.parse_images_async([im], prompt="LOW_RETRY", http_client=http, priority=PRIORITY_LOW)
            )
            await asyncio.sleep(0.05)  # LOW hits 503 and enters 0.5s backoff sleep -> MUST release slot!
            t0 = time.perf_counter()
            res_high = await client.parse_images_async([im], prompt="HIGH_NOW", http_client=http, priority=PRIORITY_HIGH)
            high_wall = time.perf_counter() - t0
            res_low = await t_low
        assert res_high["md_content"] == "high_ok" and res_low["md_content"] == "low_ok"
        assert high_wall < 0.35
        assert events == ["low_attempt_1", "high_ok", "low_attempt_2"]
    finally:
        im.close()


def test_serve_health_capabilities_and_x_priority_header() -> None:
    seen_priorities: list[int | None] = []
    cfg = UzhiOCRLumaConfig(
        pipeline_mode="pure_1pass",
        concurrency=12,
        enable_layout_sidecar=False,
        strict_runtime_deps=False,
        enable_startup_warmup=False,
    )
    client = UzhiOCRLumaClient(cfg, call_vlm_override=lambda _img, _prompt: "hello")
    orig_parse_bytes = client.parse_bytes_async

    async def _spy_parse_bytes(*args: Any, **kwargs: Any) -> dict[str, Any]:
        seen_priorities.append(kwargs.get("priority"))
        return await orig_parse_bytes(*args, **kwargs)

    client.parse_bytes_async = _spy_parse_bytes  # type: ignore[method-assign]
    app = create_app(client)
    with TestClient(app) as tc:
        h = tc.get("/health").json()
        assert h["capabilities"]["max_inflight_pages"] == 12
        assert h["capabilities"]["inflight_pages"] == 0
        assert h["capabilities"]["queued_pages"] == 0
        assert h["capabilities"]["priority_queue"] is True

        png = _make_png_bytes()
        r1 = tc.post("/parse", files={"file": ("a.png", png, "image/png")}, headers={"X-Priority": "high"})
        assert r1.status_code == 200
        r2 = tc.post("/parse", files={"file": ("b.png", png, "image/png")}, headers={"X-Priority": "low"})
        assert r2.status_code == 200
        r3 = tc.post("/parse", files={"file": ("c.png", png, "image/png")})
        assert r3.status_code == 200
        # Multi-file upload without X-Priority must NOT masquerade as PRIORITY_HIGH
        r4 = tc.post(
            "/parse",
            files=[("files", (f"f{i}.png", png, "image/png")) for i in range(6)],
        )
        assert r4.status_code == 200

    assert seen_priorities[:3] == [PRIORITY_HIGH, PRIORITY_LOW, None]
    assert seen_priorities[3:] == [PRIORITY_LOW] * 6
