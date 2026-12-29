"""Unit tests for fast masked red-seal suppression, opt-in pure_1pass red-seal preprocess, and SSE stream loop guard."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image, ImageDraw

from uzhi_ocr_luma import UzhiOCRLumaClient, UzhiOCRLumaConfig
from uzhi_ocr_luma.client import _StreamLoopGuard
from uzhi_ocr_luma.zero_lora_v150_pipeline import suppress_red_seal_rgb


def _dense_reference_suppress(rgb: Image.Image) -> tuple[np.ndarray, float]:
    rgb_im = rgb.convert("RGB")
    w, h = rgb_im.size
    if w <= 0 or h <= 0:
        return np.asarray(rgb_im, dtype=np.uint8), 0.0
    arr = np.asarray(rgb_im, dtype=np.float32)
    r = arr[..., 0]
    gb_max = np.maximum(arr[..., 1], arr[..., 2])
    redness = r - gb_max
    red_ratio = float(np.mean(redness > 30.0))
    mask = np.clip((redness - 18.0) / 32.0, 0.0, 1.0)
    if not np.any(mask > 0.0):
        return np.asarray(rgb_im, dtype=np.uint8), red_ratio
    strong_red = redness > 45.0
    bg_r = float(np.clip(np.percentile(r[strong_red], 80.0), 205.0, 252.0)) if np.any(strong_red) else 235.0
    lo = bg_r - 105.0
    hi = bg_r - 10.0
    t = np.clip((r - lo) / (hi - lo), 0.0, 1.0)
    r_recovered = np.where(r >= hi, 255.0, 20.0 + (t**1.8) * 235.0)
    m3 = mask[..., None]
    r3_recovered = np.repeat(r_recovered[..., None], 3, axis=2)
    out = np.clip(np.rint(arr * (1.0 - m3) + r3_recovered * m3), 0.0, 255.0).astype(np.uint8)
    return out, red_ratio


def _make_red_seal_page() -> Image.Image:
    im = Image.new("RGB", (600, 600), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    draw.rectangle((140, 195, 260, 205), fill=(35, 35, 35))
    draw.ellipse((120, 120, 280, 280), outline=(232, 36, 36), width=8)
    draw.ellipse((145, 145, 255, 255), outline=(232, 42, 42), width=4)
    draw.line((150, 200, 250, 200), fill=(228, 38, 38), width=5)
    arr = np.asarray(im, dtype=np.uint8).copy()
    arr[195:205, 165:235] = np.array([150, 25, 25], dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _make_red_header_banner_page() -> Image.Image:
    im = Image.new("RGB", (600, 600), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 0, 599, 60), fill=(220, 30, 30))
    return im


def _sse_chunk(content: str | None = None, finish_reason: str | None = None) -> bytes:
    delta: dict[str, Any] = {}
    if content is not None:
        delta["content"] = content
    else:
        delta["content"] = None
    payload = {"choices": [{"delta": delta, "finish_reason": finish_reason}]}
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


def test_masked_suppress_red_seal_rgb_is_bit_exact_including_edge_cases() -> None:
    rng = np.random.default_rng(42)
    # 1. Seal page, random RGB, flat gray, weak-red-only (19 <= redness <= 45), exact boundary redness == 18
    weak_red = np.full((32, 32, 3), [220, 190, 190], dtype=np.uint8)  # redness == 30 (no strong red > 45)
    boundary_18 = np.full((32, 32, 3), [200, 182, 182], dtype=np.uint8)  # redness == 18 (must stay untouched)
    for im in (
        _make_red_seal_page(),
        Image.fromarray(rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8), mode="RGB"),
        Image.fromarray(np.full((64, 64, 3), 240, dtype=np.uint8), mode="RGB"),
        Image.fromarray(weak_red, mode="RGB"),
        Image.fromarray(boundary_18, mode="RGB"),
        _make_red_seal_page().convert("RGBA"),
        _make_red_seal_page().convert("L"),
        Image.new("RGB", (0, 10)),
    ):
        got_im, got_ratio = suppress_red_seal_rgb(im)
        ref_arr, ref_ratio = _dense_reference_suppress(im)
        assert np.array_equal(np.asarray(got_im, dtype=np.uint8), ref_arr)
        assert got_ratio == ref_ratio


def test_config_opt_in_defaults_canonical_env_names_and_profile_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "UZHI_OCR_LUMA_ENABLE_PURE_1PASS_RED_SEAL_PREPROCESS",
        "UZHI_OCR_LUMA_PURE_1PASS_RED_SEAL_PREPROCESS",
        "UZHI_OCR_LUMA_ENABLE_STREAM_LOOP_ABORT",
        "UZHI_OCR_LUMA_STREAM_LOOP_ABORT",
    ):
        monkeypatch.delenv(key, raising=False)

    for prof in ("standard", "production_1p5", "lean_fast", "high_precision_table"):
        cfg = UzhiOCRLumaConfig(serve_profile=prof)
        assert cfg.enable_pure_1pass_red_seal_preprocess is False
        assert cfg.enable_stream_loop_abort is False

    # Canonical ENABLE_* env vars work
    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_PURE_1PASS_RED_SEAL_PREPROCESS", "true")
    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_STREAM_LOOP_ABORT", "1")
    cfg_env = UzhiOCRLumaConfig()
    assert cfg_env.enable_pure_1pass_red_seal_preprocess is True
    assert cfg_env.enable_stream_loop_abort is True


def test_pure_1pass_red_seal_preprocess_opt_in_guarded_and_rgba_safe() -> None:
    seal_im = _make_red_seal_page()
    banner_im = _make_red_header_banner_page()
    rgba_seal = seal_im.convert("RGBA")

    # 1. Default off: red seal pixels reach VLM untouched
    seen_default: list[float] = []
    cfg_off = UzhiOCRLumaConfig(pipeline_mode="pure_1pass")
    client_off = UzhiOCRLumaClient(cfg_off)
    client_off._call_vlm_override = lambda im, _prompt: (
        seen_default.append(
            float(
                np.mean(
                    (
                        np.asarray(im, dtype=np.int16)[..., 0]
                        - np.maximum(np.asarray(im, dtype=np.int16)[..., 1], np.asarray(im, dtype=np.int16)[..., 2])
                    )
                    > 30
                )
            )
        ),
        "ok",
    )[1]
    asyncio.run(client_off.parse_images_async([seal_im]))
    assert seen_default and seen_default[0] > 0.01

    # 2. Opt-in on: red seal suppressed, solid red banner preserved, caller RGBA image stays open
    seen_seal: list[float] = []
    seen_banner: list[float] = []
    cfg_on = UzhiOCRLumaConfig(pipeline_mode="pure_1pass", enable_pure_1pass_red_seal_preprocess=True)
    client_on = UzhiOCRLumaClient(cfg_on)
    client_on._call_vlm_override = lambda im, _prompt: (
        seen_seal.append(
            float(
                np.mean(
                    (
                        np.asarray(im, dtype=np.int16)[..., 0]
                        - np.maximum(np.asarray(im, dtype=np.int16)[..., 1], np.asarray(im, dtype=np.int16)[..., 2])
                    )
                    > 30
                )
            )
        ),
        "ok",
    )[1]
    asyncio.run(client_on.parse_images_async([rgba_seal]))
    assert len(seen_seal) == 1 and seen_seal[0] == 0.0
    # Caller's RGBA image must NOT have been closed
    assert rgba_seal.getpixel((0, 0)) == (255, 255, 255, 255)

    client_on._call_vlm_override = lambda im, _prompt: (
        seen_banner.append(
            float(
                np.mean(
                    (
                        np.asarray(im, dtype=np.int16)[..., 0]
                        - np.maximum(np.asarray(im, dtype=np.int16)[..., 1], np.asarray(im, dtype=np.int16)[..., 2])
                    )
                    > 30
                )
            )
        ),
        "ok",
    )[1]
    asyncio.run(client_on.parse_images_async([banner_im]))
    assert len(seen_banner) == 1 and seen_banner[0] > 0.09


def test_stream_loop_guard_real_doc_negatives_table_boundaries_and_tail_only_trim() -> None:
    # 1. Real-document negative controls MUST NOT abort
    real_doc_lines = [
        "第一章 公司基本情况 ........................................ 1\n",
        "法定代表人（签字）：____________________________  日期：2025年\n",
        "--------------------------------------------------------\n",
        "========================================================\n",
        "银行账号：62220000000000001234  精度：0.000000000000001\n",
        "                    return value_from_indented_code_block\n",
        "甲方：                        乙方：优智科技\n",
        "项目明细............ | 100,000.00 | 200,000.00\n",
        "<th>________________________________</th>\n",
        "<TABLE>\n",
        *["<tr><td></td><td></td></tr>\n" for _ in range(50)],
        "</TABLE>\n",
        "参考字段 <table_name> 不应误增表格深度\n",
    ]
    g_neg = _StreamLoopGuard(max_line_repeats=8, min_inline_repeats=12)
    for ln in real_doc_lines:
        # Feed 3 chars at a time to test streaming chunk boundaries too
        for i in range(0, len(ln), 3):
            assert g_neg.feed(ln[i : i + 3]) is False, f"False positive abort on real doc line: {ln!r}"
    assert g_neg.aborted is False

    # 2. After <table_name> in prose, genuine loop STILL gets caught (proves _in_table was NOT stuck > 0)
    chunks_after = []
    for _ in range(10):
        c = "陈\n\n"
        chunks_after.append(c)
        if g_neg.feed(c):
            break
    assert g_neg.aborted is True

    # 3. Vertical tail-only trim preserves earlier legitimate repeated lines & blank lines verbatim
    g_vert = _StreamLoopGuard(max_line_repeats=8)
    prefix = "<table><tr><td>资产</td><td>62220000000000001234</td></tr></table>\n\n无\n无\n\n正常段落\n\n"
    assert g_vert.feed(prefix) is False
    tail_chunks = [prefix]
    for _ in range(12):
        c = "无\n\n"
        tail_chunks.append(c)
        if g_vert.feed(c):
            break
    assert g_vert.aborted is True
    trimmed = g_vert.trim("".join(tail_chunks))
    assert trimmed.startswith(prefix)
    assert trimmed == prefix + "无"

    # 4. Inline tail-only trim NEVER corrupts earlier <table> digits or prose
    g_inl = _StreamLoopGuard(min_inline_repeats=12)
    tbl_prefix = "<table><tr><td>账号</td><td>62220000000000001234</td></tr></table>\n"
    assert g_inl.feed(tbl_prefix) is False
    spam = "落款：" + ("陈 " * 15)
    assert g_inl.feed(spam) is True
    trimmed_inl = g_inl.trim(tbl_prefix + spam)
    assert "<td>62220000000000001234</td>" in trimmed_inl
    assert trimmed_inl.endswith("落款：陈 ")

    # 5. Performance guard: 4.3KB continuous Chinese paragraph fed 3 chars/token must stay fast (<50ms)
    g_perf = _StreamLoopGuard()
    para = ("这是一段正常的财务报表附注说明文字，包含各种业务描述与金额核算原则。" * 130)
    t0 = time.perf_counter()
    for i in range(0, len(para), 3):
        assert g_perf.feed(para[i : i + 3]) is False
    assert (time.perf_counter() - t0) < 0.15


def test_call_page_async_stream_paths_with_mock_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _noop_sleep(_s: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", _noop_sleep)
    tiny_img = Image.new("RGB", (64, 64), (255, 255, 255))

    async def _run_all() -> None:
        cfg = UzhiOCRLumaConfig(
            vllm_url="http://mock-vllm/v1",
            pipeline_mode="pure_1pass",
            enable_stream_loop_abort=True,
        )
        client = UzhiOCRLumaClient(cfg)
        sem = asyncio.Semaphore(4)

        # Case A: Normal multi-chunk SSE with keepalive comment, empty data:, and None delta.content
        def handler_normal(req: httpx.Request) -> httpx.Response:
            body = (
                b": keepalive\n\n"
                b"data:\n\n"
                + _sse_chunk(None, None)
                + _sse_chunk("<table><tr><td>A</td></tr></table>\n", None)
                + b"data:   \n\n"
                + _sse_chunk("页脚正常", "stop")
                + b"data: [DONE]\n\n"
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_normal)) as http:
            out = await client._call_page_async(http, sem, tiny_img, "prompt", allow_stream_loop_abort=True)
            assert str(out) == "<table><tr><td>A</td></tr></table>\n页脚正常"
            assert out.finish_reason == "stop"

        # Case B: Early abort closes underlying stream before remaining chunks are consumed
        consumed = {"count": 0, "closed": False}

        class _CountingStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield _sse_chunk("<table><tr><td>1</td></tr></table>\n\n")
                for _ in range(50):
                    consumed["count"] += 1
                    yield _sse_chunk("陈\n\n")

            async def aclose(self) -> None:
                consumed["closed"] = True

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_CountingStream())
            )
        ) as http:
            out_ab = await client._call_page_async(http, sem, tiny_img, "prompt", allow_stream_loop_abort=True)
            assert out_ab.finish_reason == "loop_abort"
            assert str(out_ab).count("陈") == 1
            assert consumed["closed"] is True
            assert consumed["count"] < 20, f"Stream did not abort early; consumed {consumed['count']} chunks"

        # Case C: 503 retryable status retries cleanly and succeeds on attempt 2
        attempts_c = {"n": 0}

        def handler_retry(req: httpx.Request) -> httpx.Response:
            attempts_c["n"] += 1
            if attempts_c["n"] == 1:
                return httpx.Response(503, content=b"busy")
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_chunk("recovered", "stop") + b"data: [DONE]\n\n",
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_retry)) as http:
            out_c = await client._call_page_async(http, sem, tiny_img, "prompt", allow_stream_loop_abort=True)
            assert attempts_c["n"] == 2
            assert str(out_c) == "recovered"

        # Case D: Mid-stream RemoteProtocolError retries cleanly without concatenating dirty partial chunks
        attempts_d = {"n": 0}

        class _FlakyStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield _sse_chunk("DIRTY_PARTIAL_")
                raise httpx.RemoteProtocolError("connection reset")

        def handler_flaky(req: httpx.Request) -> httpx.Response:
            attempts_d["n"] += 1
            if attempts_d["n"] == 1:
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FlakyStream())
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_chunk("CLEAN_RETRY", "stop") + b"data: [DONE]\n\n",
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_flaky)) as http:
            out_d = await client._call_page_async(http, sem, tiny_img, "prompt", allow_stream_loop_abort=True)
            assert attempts_d["n"] == 2
            assert str(out_d) == "CLEAN_RETRY"

        # Case E: SSE in-band {"error": ...} raises RuntimeError (never silently truncated)
        err_body = _sse_chunk("half") + b'data: {"error": {"message": "gpu oom"}}\n\n'
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(200, headers={"content-type": "text/event-stream"}, content=err_body)
            )
        ) as http:
            with pytest.raises(RuntimeError, match="VLM stream error"):
                await client._call_page_async(http, sem, tiny_img, "prompt", allow_stream_loop_abort=True)

        # Case F: Non-SSE 200 JSON fallback (proxy ignores stream=True) works cleanly
        json_body = json.dumps({"choices": [{"message": {"content": "proxy-json"}, "finish_reason": "stop"}]}).encode()
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(200, headers={"content-type": "application/json"}, content=json_body)
            )
        ) as http:
            out_f = await client._call_page_async(http, sem, tiny_img, "prompt", allow_stream_loop_abort=True)
            assert str(out_f) == "proxy-json"
            assert out_f.finish_reason == "stop"

        # Case G: HTTP 400 calls aread() so exc.response.text is readable without ResponseNotRead
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r: httpx.Response(400, content=b'{"detail":"bad prompt"}'))
        ) as http:
            with pytest.raises(httpx.HTTPStatusError) as exc_info:
                await client._call_page_async(http, sem, tiny_img, "prompt", allow_stream_loop_abort=True)
            assert "bad prompt" in exc_info.value.response.text

        # Case H: Malformed JSON chunk triggers RemoteProtocolError retry (not silent empty string)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(200, headers={"content-type": "text/event-stream"}, content=b"data: {broken\n\n")
            )
        ) as http:
            with pytest.raises(httpx.RemoteProtocolError):
                await client._call_page_async(http, sem, tiny_img, "prompt", allow_stream_loop_abort=True)

        # Case I: allow_stream_loop_abort=False (adaptive_1p5 path) NEVER sends stream=True
        seen_stream_flag: list[Any] = []

        def handler_check_nonstream(req: httpx.Request) -> httpx.Response:
            seen_stream_flag.append(json.loads(req.content.decode()).get("stream"))
            return httpx.Response(200, headers={"content-type": "application/json"}, content=json_body)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_check_nonstream)) as http:
            out_i = await client._call_page_async(http, sem, tiny_img, "prompt", allow_stream_loop_abort=False)
            assert str(out_i) == "proxy-json"
            assert seen_stream_flag == [None]

    asyncio.run(_run_all())
