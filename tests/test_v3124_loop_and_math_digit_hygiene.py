"""Regression tests for IDPDEV-702 (single-char VLM repetition loops & penalty retry) and TJZG-2936 (split math decimals)."""

from __future__ import annotations

import asyncio
import json
import time

import httpx
from PIL import Image

from uzhi_ocr_luma.adaptive_hybrid_1p5 import detect_severe_repetition_loop, truncate_tail_repetition_loop
from uzhi_ocr_luma.client import UzhiOCRLumaClient
from uzhi_ocr_luma.config import UzhiOCRLumaConfig
from uzhi_ocr_luma.export_canon import apply_export_canonicalization, normalize_split_math_decimals


def test_detect_and_truncate_single_char_repetition_loop_idpdev702() -> None:
    prefix = "<table><tr><th>项目</th><th>金额</th></tr><tr><td>货币资金</td><td>100.00</td></tr></table>\n\n法定代表人：\n\n"
    loop_md = prefix + "\n\n".join(["陈"] * 120)
    is_loop, diag = detect_severe_repetition_loop(loop_md, min_chars=100)
    assert is_loop is True
    assert diag["short_run_max"] >= 120

    trimmed = truncate_tail_repetition_loop(loop_md)
    assert trimmed.count("陈") == 1
    assert "货币资金" in trimmed and "法定代表人" in trimmed


def test_unclosed_table_does_not_mask_trailing_short_loop() -> None:
    unclosed = "<table><tr><td>项目</td><td>金额</td></tr>\n" + "\n\n".join(["陈某"] * 25)
    is_loop, diag = detect_severe_repetition_loop(unclosed, min_chars=50)
    assert is_loop is True
    assert diag["short_run_max"] >= 25
    trimmed = truncate_tail_repetition_loop(unclosed)
    assert trimmed.count("陈某") == 1


def test_single_char_guard_preserves_table_and_short_legit_lines() -> None:
    table_md = (
        "<table>\n"
        + "\n".join(f"<tr><td>项目{i}</td><td>是</td></tr>" for i in range(1, 21))
        + "\n</table>\n\n注：通过。"
    )
    is_loop, _ = detect_severe_repetition_loop(table_md, min_chars=50)
    assert is_loop is False
    assert truncate_tail_repetition_loop(table_md) == table_md


def _sse(chunks: list[str], finish_reason: str = "stop") -> bytes:
    lines = []
    for ch in chunks:
        lines.append("data: " + json.dumps({"choices": [{"delta": {"content": ch}}]}))
    lines.append("data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": finish_reason}]}))
    lines.append("data: [DONE]")
    return ("\n\n".join(lines) + "\n\n").encode("utf-8")


def test_stream_loop_abort_retries_once_with_repetition_penalty() -> None:
    seen_payloads: list[dict] = []

    async def _handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        if len(seen_payloads) == 1:
            body = _sse(["法定代表人：\n\n"] + ["陈\n\n"] * 20, finish_reason="length")
        else:
            body = _sse(["法定代表人：陈某\n主管会计工作负责人：李某\n会计机构负责人：王某"], finish_reason="stop")
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    cfg = UzhiOCRLumaConfig(
        vllm_url="http://mock-vllm/v1",
        enable_stream_loop_abort=True,
        enable_stream_loop_penalty_retry=True,
    )
    client = UzhiOCRLumaClient(config=cfg)
    img = Image.new("RGB", (64, 64), (255, 255, 255))

    async def _run() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
            return await client._call_page_async(
                http, asyncio.Semaphore(1), img, "parse", allow_stream_loop_abort=True
            )

    out = asyncio.run(_run())
    assert len(seen_payloads) == 2
    assert "repetition_penalty" not in seen_payloads[0]
    assert seen_payloads[1]["repetition_penalty"] == 1.12
    assert "法定代表人：陈某" in out and "会计机构负责人：王某" in out


def test_stream_loop_abort_on_final_attempt_and_failed_penalty_retry_fallback() -> None:
    # Case 1: loop_abort on attempt 2 (after two 503s) returns trimmed text cleanly instead of RuntimeError
    calls1 = 0

    async def _h_final(request: httpx.Request) -> httpx.Response:
        nonlocal calls1
        calls1 += 1
        if calls1 < 3:
            return httpx.Response(503, text="busy")
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse(["正文内容。\n\n"] + ["陈\n\n"] * 20, finish_reason="length"),
        )

    cfg = UzhiOCRLumaConfig(
        vllm_url="http://mock-vllm/v1",
        enable_stream_loop_abort=True,
        enable_stream_loop_penalty_retry=True,
    )
    client = UzhiOCRLumaClient(config=cfg)
    img = Image.new("RGB", (64, 64), (255, 255, 255))

    async def _run(handler) -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            return await client._call_page_async(
                http, asyncio.Semaphore(1), img, "parse", allow_stream_loop_abort=True
            )

    out1 = asyncio.run(_run(_h_final))
    assert calls1 == 3
    assert "正文内容" in out1

    # Case 2: penalty retry returns 400 (unsupported param) -> falls back to first_loop_text
    calls2 = 0

    async def _h_400(request: httpx.Request) -> httpx.Response:
        nonlocal calls2
        calls2 += 1
        if calls2 == 1:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse(["首轮有效内容。\n\n"] + ["陈\n\n"] * 20, finish_reason="length"),
            )
        return httpx.Response(400, text="unsupported repetition_penalty")

    out2 = asyncio.run(_run(_h_400))
    assert calls2 == 2
    assert "首轮有效内容" in out2

    # Case 3: penalty retry returns SSE JSON {"error": ...} -> falls back cleanly to first_loop_text
    calls3 = 0

    async def _h_sse_err(request: httpx.Request) -> httpx.Response:
        nonlocal calls3
        calls3 += 1
        if calls3 == 1:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse(["首轮SSE内容。\n\n"] + ["陈\n\n"] * 20, finish_reason="length"),
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b'data: {"error": "backend overloaded"}\n\ndata: [DONE]\n\n',
        )

    out3 = asyncio.run(_run(_h_sse_err))
    assert calls3 == 2
    assert "首轮SSE内容" in out3


def test_normalize_split_math_decimals_and_adversarial_controls() -> None:
    assert normalize_split_math_decimals(r"P = 1 0 . 9 \times 0 . 1 2 5") == r"P = 10.9 \times 0.125"
    assert normalize_split_math_decimals(r"10 . 9 + 0. 5") == r"10.9 + 0.5"
    # Adversarial negative controls: exponents, macro args, vectors/tuples, newlines, currency prose
    assert normalize_split_math_decimals(r"x^2 0.5") == r"x^2 0.5"
    assert normalize_split_math_decimals(r"x^2 0 . 5") == r"x^2 0.5"
    assert normalize_split_math_decimals(r"\sqrt 2 0.5") == r"\sqrt 2 0.5"
    assert normalize_split_math_decimals(r"\sqrt 2 0 . 5") == r"\sqrt 2 0.5"
    assert normalize_split_math_decimals(r"(0.5 1 2)") == r"(0.5 1 2)"
    assert normalize_split_math_decimals("1\n2.3\n4") == "1\n2.3\n4"
    assert normalize_split_math_decimals(r"\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}") == r"\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}"

    # ReDoS bound: 60KB of spaced digits without dots must finish in < 50ms
    redos_payload = "1 2 " * 15000 + "0"
    t0 = time.perf_counter()
    assert normalize_split_math_decimals(redos_payload) == redos_payload
    assert (time.perf_counter() - t0) < 0.05

    md = (
        "Costs $50 for step 1. 2 weeks later $80.\n\n"
        "系数为 $k = 0 . 5 5$，单值 $10 . 9$，公式：\n\n"
        "$$ y = 1 0 . 9 x + 2 . 0 5 $$\n\n"
        "代码块 `1 0 . 9` 不变。"
    )
    fixed, counts = apply_export_canonicalization(md)
    assert "Costs $50 for step 1. 2 weeks later $80." in fixed
    assert "$k = 0.55$" in fixed
    assert "$10.9$" in fixed
    assert "$$ y = 10.9 x + 2.05 $$" in fixed
    assert "`1 0 . 9`" in fixed
    assert counts["split_numbers"] == 3
    # Strictly idempotent
    fixed2, counts2 = apply_export_canonicalization(fixed)
    assert fixed2 == fixed and counts2 == {}
