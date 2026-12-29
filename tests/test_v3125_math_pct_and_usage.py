"""Regression tests for v3.1.25: inline/display math `%` repair (ZXWD-289) & real vLLM `usage` wiring (ZXWD-334)."""

from __future__ import annotations

import asyncio
import io
import json
import time
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from uzhi_ocr_luma.client import UzhiOCRLumaClient
from uzhi_ocr_luma.config import UzhiOCRLumaConfig
from uzhi_ocr_luma.export_canon import apply_export_canonicalization, normalize_math_percent
from uzhi_ocr_luma.serve import create_app


def _make_png_bytes(width: int = 64, height: int = 64) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def _sse_payload(
    chunks: list[str],
    *,
    finish_reason: str = "stop",
    usage: dict[str, Any] | None = None,
) -> bytes:
    lines: list[str] = []
    for ch in chunks:
        lines.append("data: " + json.dumps({"choices": [{"delta": {"content": ch}, "finish_reason": None}], "usage": None}))
    lines.append("data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": finish_reason}], "usage": None}))
    if usage is not None:
        # Real vLLM / OpenAI SSE sends final token usage in a trailing chunk with empty choices.
        lines.append("data: " + json.dumps({"choices": [], "usage": usage}))
    lines.append("data: [DONE]")
    return ("\n\n".join(lines) + "\n\n").encode("utf-8")


def test_normalize_math_percent_positive_idempotent_and_rowbreak_negative_controls() -> None:
    # Positive repairs: unescaped % and double-escaped numeric/group \\%
    assert normalize_math_percent(r"80\\%") == r"80\%"
    assert normalize_math_percent("80%") == r"80\%"
    assert normalize_math_percent(r"12.5\\%") == r"12.5\%"
    assert normalize_math_percent(r"(1 + r)\\%") == r"(1 + r)\%"
    assert normalize_math_percent(r"\frac{1}{2}\\%") == r"\frac{1}{2}\%"
    assert normalize_math_percent(r"a = 15% + 20\\%") == r"a = 15\% + 20\%"

    # Idempotent on already valid LaTeX \%
    assert normalize_math_percent(r"80\%") == r"80\%"
    assert normalize_math_percent(r"12.5\%") == r"12.5\%"

    # Explicit negative controls: NEVER eat LaTeX row breaks `\\` before `% comment` or valid `\\\%`
    row_break_comment = "a = 1 \\\\% comment\nb = 2"
    assert normalize_math_percent(row_break_comment) == row_break_comment
    var_row_break_comment = "a = x\\\\% comment\nb = y"
    assert normalize_math_percent(var_row_break_comment) == var_row_break_comment
    assert normalize_math_percent(r"10\\\%") == r"10\\\%"

    # End-to-end Markdown canonicalization: positive inline & display + idempotency
    src = (
        r"保单贷款最高不超过现金价值的 $80\\%$ ，且 $80%$、$12.5\\%$ 与已有 $80\%$ 均应规范，"
        r"公式 $$r = 10\\% + 5%$$ 。"
    )
    fixed, stats = apply_export_canonicalization(src)
    assert stats.get("math_percent", 0) == 4
    assert r"$80\%$" in fixed
    assert r"$12.5\%$" in fixed
    assert r"$$r = 10\% + 5\%$$" in fixed
    assert r"\\%" not in fixed

    fixed_again, stats_again = apply_export_canonicalization(fixed)
    assert fixed_again == fixed
    assert stats_again.get("math_percent", 0) == 0

    # Display aligned/array row breaks before `% comment` remain intact
    for block in (
        "$$ \\begin{align*}\na &= 1 \\\\% comment\nb &= 2\n\\end{align*} $$",
        "$$ \\begin{array}{l}\na = 1 \\\\% comment\nb = 2\n\\end{array} $$",
    ):
        out_block, block_stats = apply_export_canonicalization(block)
        assert out_block == block
        assert block_stats.get("math_percent", 0) == 0

    # Currency prose & non-math percentages MUST NOT be mutated
    for prose in (
        "The price is $50 with 20% discount down to $40 and tax is 8%.",
        "Total cost $50 for 20% fee $ today.",
    ):
        out_prose, prose_stats = apply_export_canonicalization(prose)
        assert out_prose == prose
        assert prose_stats.get("math_percent", 0) == 0


def test_normalize_math_percent_linear_time_no_redos() -> None:
    adversarial_expr = ("10\\\\%+" * 800) + "5"
    t0 = time.perf_counter()
    fixed_expr = normalize_math_percent(adversarial_expr)
    elapsed_expr = time.perf_counter() - t0
    assert fixed_expr.count(r"10\%+") == 800
    assert elapsed_expr < 0.1

    backslash_storm = ("\\" * 20000) + "%"
    t_bs = time.perf_counter()
    assert normalize_math_percent(backslash_storm) == backslash_storm
    assert (time.perf_counter() - t_bs) < 0.05

    adversarial_md = "$" + ("10%+" * 60) + "5$ " + ("$abc def ghi 50% " * 100)
    t1 = time.perf_counter()
    fixed_md, stats = apply_export_canonicalization(adversarial_md)
    elapsed_md = time.perf_counter() - t1
    assert stats.get("math_percent", 0) == 1
    assert r"10\%+" in fixed_md
    assert elapsed_md < 0.2


def test_e2e_nonstreaming_usage_via_real_client_and_serve_parse_and_file_parse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_payloads: list[dict[str, Any]] = []
    usages_by_call = [
        {"prompt_tokens": 120, "completion_tokens": 35, "total_tokens": 155},
        {"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250},
        {"prompt_tokens": 90, "completion_tokens": 10},  # missing total_tokens -> derived 100
    ]

    def _handler(request: httpx.Request) -> httpx.Response:
        idx = len(seen_payloads)
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={
                "choices": [{"message": {"content": f"Page text #{idx}"}, "finish_reason": "stop"}],
                "usage": usages_by_call[idx],
            },
        )

    cfg = UzhiOCRLumaConfig(
        vllm_url="http://mock-vllm/v1",
        pipeline_mode="pure_1pass",
        enable_stream_loop_abort=False,
        enable_startup_warmup=False,
        strict_runtime_deps=False,
    )
    luma_client = UzhiOCRLumaClient(cfg)
    monkeypatch.setattr(
        luma_client,
        "_build_http_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
    )
    png = _make_png_bytes()

    with TestClient(create_app(luma_client)) as tc:
        r1 = tc.post("/parse", files={"file": ("doc1.png", png, "image/png")})
        assert r1.status_code == 200
        b1 = r1.json()
        expected1 = {"prompt_tokens": 120, "completion_tokens": 35, "total_tokens": 155}
        assert b1["usage"] == expected1
        assert b1["results"]["doc1"]["usage"] == expected1
        assert b1["pages"][0]["usage"] == expected1
        assert b1["page_metrics"][0]["usage"] == expected1
        assert "stream" not in seen_payloads[0]
        assert "stream_options" not in seen_payloads[0]

        r2 = tc.post(
            "/file_parse",
            files=[
                ("files", ("doc2.png", png, "image/png")),
                ("files", ("doc3.png", png, "image/png")),
            ],
        )
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["usage"] == {"prompt_tokens": 290, "completion_tokens": 60, "total_tokens": 350}
        assert b2["results"]["doc2"]["usage"] == {"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250}
        assert b2["results"]["doc3"]["usage"] == {"prompt_tokens": 90, "completion_tokens": 10, "total_tokens": 100}
        assert b2["pages"][0]["usage"] == {"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250}
        assert b2["pages"][1]["usage"] == {"prompt_tokens": 90, "completion_tokens": 10, "total_tokens": 100}
        assert b2["page_metrics"][0]["usage"] == {"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250}
        assert b2["page_metrics"][1]["usage"] == {"prompt_tokens": 90, "completion_tokens": 10, "total_tokens": 100}


def test_e2e_streaming_sse_usage_capture_via_real_client_and_serve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_payloads: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        body = _sse_payload(
            ["# 财报摘要\n\n", "营业收入增长 $12.5\\%$ 。"],
            finish_reason="stop",
            usage={"prompt_tokens": 180, "completion_tokens": 42, "total_tokens": 222},
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    cfg = UzhiOCRLumaConfig(
        vllm_url="http://mock-vllm/v1",
        pipeline_mode="pure_1pass",
        enable_stream_loop_abort=True,
        enable_startup_warmup=False,
        strict_runtime_deps=False,
    )
    luma_client = UzhiOCRLumaClient(cfg)
    monkeypatch.setattr(
        luma_client,
        "_build_http_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
    )
    png = _make_png_bytes()

    with TestClient(create_app(luma_client)) as tc:
        resp = tc.post("/parse", files={"file": ("sse_report.png", png, "image/png")})
        assert resp.status_code == 200
        body = resp.json()
        expected = {"prompt_tokens": 180, "completion_tokens": 42, "total_tokens": 222}
        assert len(seen_payloads) == 1
        assert seen_payloads[0]["stream"] is True
        assert seen_payloads[0]["stream_options"] == {"include_usage": True}
        assert "财报摘要" in body["md_content"]
        assert body["usage"] == expected
        assert body["results"]["sse_report"]["usage"] == expected
        assert body["pages"][0]["usage"] == expected
        assert body["page_metrics"][0]["usage"] == expected


@pytest.mark.parametrize("reject_status", [400, 422])
def test_e2e_streaming_stream_options_fallback_on_400_422(
    monkeypatch: pytest.MonkeyPatch,
    reject_status: int,
) -> None:
    seen_payloads: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        if "stream_options" in payload:
            return httpx.Response(
                reject_status,
                headers={"content-type": "application/json"},
                json={"error": {"message": "Extra inputs are not permitted: stream_options"}},
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_payload(["Fallback SSE OK"], finish_reason="stop", usage=None),
        )

    cfg = UzhiOCRLumaConfig(
        vllm_url="http://mock-vllm/v1",
        pipeline_mode="pure_1pass",
        enable_stream_loop_abort=True,
        enable_startup_warmup=False,
        strict_runtime_deps=False,
    )
    luma_client = UzhiOCRLumaClient(cfg)
    monkeypatch.setattr(
        luma_client,
        "_build_http_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
    )
    png = _make_png_bytes()

    with TestClient(create_app(luma_client)) as tc:
        resp = tc.post("/parse", files={"file": ("legacy_srv.png", png, "image/png")})
        assert resp.status_code == 200
        body = resp.json()
        assert len(seen_payloads) == 2
        assert seen_payloads[0]["stream_options"] == {"include_usage": True}
        assert "stream_options" not in seen_payloads[1]
        assert seen_payloads[1]["stream"] is True
        assert body["md_content"] == "Fallback SSE OK"
        # Negative control: no fabricated usage when upstream omits usage
        assert "usage" not in body
        assert "usage" not in body["results"]["legacy_srv"]
        assert "usage" not in body["pages"][0]
        assert "usage" not in body["page_metrics"][0]


def test_e2e_adaptive_1p5_multistage_sums_usage_across_stage1_and_refiner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_payloads: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        if len(seen_payloads) == 1:
            # Stage 1 hits max_tokens truncation (finish_reason=length) -> triggers long_page_guard Stage 2 retry
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "choices": [
                        {
                            "message": {"content": "<table><tr><td>项目</td><td>金额</td></tr><tr><td>现金</td>"},
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 4096, "total_tokens": 4596},
                },
            )
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={
                "choices": [
                    {
                        "message": {
                            "content": "<table><tr><td>项目</td><td>金额</td></tr><tr><td>现金</td><td>100.00</td></tr></table>"
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 500, "completion_tokens": 1100, "total_tokens": 1600},
            },
        )

    cfg = UzhiOCRLumaConfig(
        vllm_url="http://mock-vllm/v1",
        pipeline_mode="adaptive_1p5",
        enable_layout_sidecar=False,
        enable_stream_loop_abort=False,
        enable_long_page_guard=True,
        max_tokens=4096,
        enable_startup_warmup=False,
        strict_runtime_deps=False,
    )
    luma_client = UzhiOCRLumaClient(cfg)
    monkeypatch.setattr(
        luma_client,
        "_build_http_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
    )
    png = _make_png_bytes()

    with TestClient(create_app(luma_client)) as tc:
        resp = tc.post("/parse", files={"file": ("multistage.png", png, "image/png")})
        assert resp.status_code == 200
        body = resp.json()
        expected_sum = {"prompt_tokens": 1000, "completion_tokens": 5196, "total_tokens": 6196}
        assert len(seen_payloads) == 2
        assert seen_payloads[1]["max_tokens"] > seen_payloads[0]["max_tokens"]
        assert body["pages"][0]["adaptive_1p5"]["vlm_calls"] == 2
        assert body["pages"][0]["adaptive_1p5"]["usage"] == expected_sum
        assert body["pages"][0]["usage"] == expected_sum
        assert body["page_metrics"][0]["usage"] == expected_sum
        assert body["results"]["multistage"]["usage"] == expected_sum
        assert body["usage"] == expected_sum


def test_e2e_multipage_adaptive_1p5_and_absent_usage_omission() -> None:
    call_idx = 0

    def _handler_multipage(_request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            u = {"prompt_tokens": 110, "completion_tokens": 25, "total_tokens": 135}
        else:
            u = {"prompt_tokens": 140, "completion_tokens": 30, "total_tokens": 170}
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={
                "choices": [{"message": {"content": f"Paragraph page {call_idx}."}, "finish_reason": "stop"}],
                "usage": u,
            },
        )

    cfg = UzhiOCRLumaConfig(
        vllm_url="http://mock-vllm/v1",
        pipeline_mode="adaptive_1p5",
        enable_layout_sidecar=False,
        enable_stream_loop_abort=False,
        strict_runtime_deps=False,
    )
    client = UzhiOCRLumaClient(cfg)
    imgs = [Image.new("RGB", (64, 64), (255, 255, 255)), Image.new("RGB", (80, 90), (255, 255, 255))]

    async def _run() -> tuple[dict[str, Any], dict[str, Any]]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler_multipage)) as http_ok:
            res_ok = await client.parse_images_async(imgs, pipeline_mode="adaptive_1p5", http_client=http_ok, doc_name="two_pages.pdf")
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(
                    200,
                    headers={"content-type": "application/json"},
                    json={"choices": [{"message": {"content": "No usage text."}, "finish_reason": "stop"}]},
                )
            )
        ) as http_no:
            res_no = await client.parse_images_async(imgs[:1], pipeline_mode="pure_1pass", http_client=http_no, doc_name="no_usage.png")
        return res_ok, res_no

    res_ok, res_no = asyncio.run(_run())
    assert res_ok["usage"] == {"prompt_tokens": 250, "completion_tokens": 55, "total_tokens": 305}
    assert res_ok["results"]["two_pages"]["usage"] == {"prompt_tokens": 250, "completion_tokens": 55, "total_tokens": 305}
    assert res_ok["pages"][0]["usage"]["total_tokens"] + res_ok["pages"][1]["usage"]["total_tokens"] == 305
    assert res_ok["page_metrics"][0]["usage"] == res_ok["pages"][0]["usage"]
    assert res_ok["page_metrics"][1]["usage"] == res_ok["pages"][1]["usage"]

    assert "usage" not in res_no
    assert "usage" not in res_no["results"]["no_usage"]
    assert "usage" not in res_no["pages"][0]
    assert "usage" not in res_no["page_metrics"][0]
