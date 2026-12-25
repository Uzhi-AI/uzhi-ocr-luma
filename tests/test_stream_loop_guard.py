"""Unit tests for pure_1pass streaming repetition-loop guard (_StreamLoopGuard)."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from uzhi_ocr_luma.cli import build_config_from_args, build_parser
from uzhi_ocr_luma.client import UzhiOCRLumaClient, _detect_inline_alpha_loop, _StreamLoopGuard
from uzhi_ocr_luma.config import UzhiOCRLumaConfig
from uzhi_ocr_luma.serve import create_app


def _sse_stream_bytes(deltas: list[str], *, finish_reason: str = "stop") -> bytes:
    lines: list[str] = []
    for delta in deltas:
        chunk = {"choices": [{"delta": {"content": delta}, "finish_reason": None}]}
        lines.append(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n")
    done_chunk = {"choices": [{"delta": {}, "finish_reason": finish_reason}]}
    lines.append(f"data: {json.dumps(done_chunk, ensure_ascii=False)}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def test_stream_loop_guard_aborts_repeated_lines_and_trims_cleanly() -> None:
    guard = _StreamLoopGuard(max_line_repeats=5)
    prefix = "# Title\n\nClean paragraph.\n\n"
    repeated = "noisy repeated screen line\n"
    chunks = [prefix]
    assert guard.feed(prefix) is False
    aborted_at = None
    for i in range(1, 10):
        chunks.append(repeated)
        if guard.feed(repeated):
            aborted_at = i
            break
    assert aborted_at == 5
    assert guard.aborted is True
    assert guard.loop_line == "noisy repeated screen line"
    trimmed = guard.trim("".join(chunks))
    assert trimmed == "# Title\n\nClean paragraph.\n\nnoisy repeated screen line"


def test_stream_loop_guard_aborts_inline_alpha_and_cjk_loops_without_false_positives() -> None:
    # Non-alphabetic runs must never trigger abort
    assert _detect_inline_alpha_loop("Chapter 1 " + "." * 60) is None
    assert _detect_inline_alpha_loop("Amount: " + "0" * 40) is None
    assert _detect_inline_alpha_loop("Signature: " + "_" * 40) is None
    assert _detect_inline_alpha_loop("-" * 40) is None
    assert _detect_inline_alpha_loop(" " * 40) is None

    # Alphabetic and CJK inline loops are caught and trimmed cleanly
    assert _detect_inline_alpha_loop("prefix " + "abc" * 12) == "abc"
    assert _detect_inline_alpha_loop("正文：" + "重复" * 12) == "重复"

    # Unbounded single-line stream without newline aborts mid-line and trims only the tail
    guard = _StreamLoopGuard(min_inline_repeats=12)
    text = "Header\nClean start: "
    assert guard.feed(text) is False
    emitted = [text]
    for _ in range(20):
        delta = "重复"
        emitted.append(delta)
        if guard.feed(delta):
            break
    assert guard.aborted is True
    assert guard.inline_unit == "重复"
    assert guard.trim("".join(emitted)) == "Header\nClean start: 重复"


def test_stream_loop_guard_protects_html_and_markdown_tables() -> None:
    guard = _StreamLoopGuard(max_line_repeats=4)
    html_table = (
        "<table>\n"
        + "<tr><td>Same</td><td>Value</td></tr>\n" * 12
        + "</table>\n"
    )
    assert guard.feed(html_table) is False
    assert guard.aborted is False

    md_table = "| col1 | col2 |\n" + "| same | row |\n" * 12
    assert guard.feed(md_table) is False
    assert guard.aborted is False

    # Loops after exiting the table still abort properly
    for _ in range(4):
        guard.feed("post-table loop\n")
    assert guard.aborted is True
    assert guard.loop_line == "post-table loop"


def test_pure_1pass_streaming_abort_and_non_sse_fallback() -> None:
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    seen_payloads: list[dict[str, object]] = []

    def _looping_handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        deltas = ["# Slide Title\n\nGood text.\n"] + ["stuck line\n"] * 20
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream; charset=utf-8"},
            content=_sse_stream_bytes(deltas),
        )

    async def _run_loop_abort() -> dict[str, object]:
        cfg = UzhiOCRLumaConfig(
            vllm_url="http://mock-vllm/v1",
            pipeline_mode="pure_1pass",
            enable_stream_loop_abort=True,
        )
        client = UzhiOCRLumaClient(cfg)
        async with httpx.AsyncClient(transport=httpx.MockTransport(_looping_handler)) as http:
            return await client.parse_images_async([img], pipeline_mode="pure_1pass", http_client=http)

    res = asyncio.run(_run_loop_abort())
    assert seen_payloads[-1].get("stream") is True
    assert res["pipeline_mode"] == "pure_1pass"
    assert res["md_content"] == "# Slide Title\n\nGood text.\nstuck line"
    assert getattr(res["pages"][0]["md_content"], "finish_reason", "") == "loop_abort"

    # Non-SSE JSON response fallback still works cleanly when enable_stream_loop_abort=True
    def _json_fallback_handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={"choices": [{"message": {"content": "Clean JSON fallback"}, "finish_reason": "stop"}]},
        )

    async def _run_json_fallback() -> dict[str, object]:
        cfg = UzhiOCRLumaConfig(
            vllm_url="http://mock-vllm/v1",
            pipeline_mode="pure_1pass",
            enable_stream_loop_abort=True,
        )
        client = UzhiOCRLumaClient(cfg)
        async with httpx.AsyncClient(transport=httpx.MockTransport(_json_fallback_handler)) as http:
            return await client.parse_images_async([img], pipeline_mode="pure_1pass", http_client=http)

    res_json = asyncio.run(_run_json_fallback())
    assert seen_payloads[-1].get("stream") is True
    assert res_json["md_content"] == "Clean JSON fallback"
    assert getattr(res_json["pages"][0]["md_content"], "finish_reason", "") == "stop"

    # Default (enable_stream_loop_abort=False) preserves non-streaming POST without stream=True
    async def _run_default_non_stream() -> dict[str, object]:
        cfg = UzhiOCRLumaConfig(
            vllm_url="http://mock-vllm/v1",
            pipeline_mode="pure_1pass",
            enable_stream_loop_abort=False,
        )
        client = UzhiOCRLumaClient(cfg)
        async with httpx.AsyncClient(transport=httpx.MockTransport(_json_fallback_handler)) as http:
            return await client.parse_images_async([img], pipeline_mode="pure_1pass", http_client=http)

    res_non_stream = asyncio.run(_run_default_non_stream())
    assert "stream" not in seen_payloads[-1]
    assert res_non_stream["md_content"] == "Clean JSON fallback"


def test_stream_loop_abort_retries_on_503_and_malformed_sse() -> None:
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    calls = {"n": 0}

    def _flaky_handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, text="busy")
        if calls["n"] == 2:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=b"data: {bad json\n\n",
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_stream_bytes(["Recovered ", "cleanly"]),
        )

    async def _run() -> dict[str, object]:
        cfg = UzhiOCRLumaConfig(
            vllm_url="http://mock-vllm/v1",
            pipeline_mode="pure_1pass",
            enable_stream_loop_abort=True,
        )
        client = UzhiOCRLumaClient(cfg)
        async with httpx.AsyncClient(transport=httpx.MockTransport(_flaky_handler)) as http:
            return await client.parse_images_async([img], pipeline_mode="pure_1pass", http_client=http)

    res = asyncio.run(_run())
    assert calls["n"] == 3
    assert res["md_content"] == "Recovered cleanly"


def test_config_cli_and_health_expose_stream_loop_abort(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("UZHI_OCR_LUMA_ENABLE_STREAM_LOOP_ABORT", raising=False)
    monkeypatch.delenv("UZHI_OCR_LUMA_STREAM_LOOP_ABORT", raising=False)
    assert UzhiOCRLumaConfig().enable_stream_loop_abort is False

    monkeypatch.setenv("UZHI_OCR_LUMA_STREAM_LOOP_ABORT", "true")
    assert UzhiOCRLumaConfig().enable_stream_loop_abort is True

    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_STREAM_LOOP_ABORT", "false")
    assert UzhiOCRLumaConfig().enable_stream_loop_abort is False

    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_STREAM_LOOP_ABORT", "1")
    assert UzhiOCRLumaConfig().enable_stream_loop_abort is True

    monkeypatch.delenv("UZHI_OCR_LUMA_ENABLE_STREAM_LOOP_ABORT", raising=False)
    monkeypatch.delenv("UZHI_OCR_LUMA_STREAM_LOOP_ABORT", raising=False)
    args = build_parser().parse_args(["parse", "doc.pdf", "--pipeline-mode", "pure_1pass", "--enable-stream-loop-abort"])
    cfg = build_config_from_args(args)
    assert cfg.pipeline_mode == "pure_1pass"
    assert cfg.enable_stream_loop_abort is True

    client = UzhiOCRLumaClient(
        UzhiOCRLumaConfig(
            pipeline_mode="pure_1pass",
            enable_stream_loop_abort=True,
            strict_runtime_deps=False,
        ),
        call_vlm_override=lambda _img, _prompt: "ok",
    )
    app = create_app(client)
    with TestClient(app) as tc:
        health = tc.get("/health").json()
        assert health["pipeline_mode"] == "pure_1pass"
        assert health["enable_stream_loop_abort"] is True
