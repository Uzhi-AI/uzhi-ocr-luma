"""Unit tests for opt-in multimodal startup warmup in Uzhi-OCR-Luma serve."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from uzhi_ocr_luma import UzhiOCRLumaClient, UzhiOCRLumaConfig
from uzhi_ocr_luma.serve import create_app


def test_startup_warmup_defaults_disabled_and_profile_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("UZHI_OCR_LUMA_ENABLE_STARTUP_WARMUP", raising=False)
    for prof in ("standard", "production_1p5", "lean_fast", "high_precision_table"):
        assert UzhiOCRLumaConfig(serve_profile=prof).enable_startup_warmup is False

    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_STARTUP_WARMUP", "true")
    assert UzhiOCRLumaConfig().enable_startup_warmup is True


def test_serve_lifespan_skips_warmup_when_disabled() -> None:
    calls: list[tuple[int, int]] = []
    cfg = UzhiOCRLumaConfig(pipeline_mode="pure_1pass", strict_runtime_deps=False, enable_startup_warmup=False)
    client = UzhiOCRLumaClient(cfg, call_vlm_override=lambda im, _p: (calls.append(im.size), "ok")[1])
    app = create_app(client)
    with TestClient(app) as tc:
        r = tc.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["startup_warmup"] == {"enabled": False, "completed": False, "elapsed_sec": None, "error": None}
    assert calls == []


def test_serve_lifespan_runs_warmup_when_enabled_and_exposes_health() -> None:
    seen_payloads: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(req.content.decode()))
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            content=json.dumps({"choices": [{"message": {"content": "Warmup"}, "finish_reason": "stop"}]}).encode(),
        )

    cfg = UzhiOCRLumaConfig(
        vllm_url="http://mock-vllm/v1",
        pipeline_mode="pure_1pass",
        strict_runtime_deps=False,
        enable_startup_warmup=True,
    )
    client = UzhiOCRLumaClient(cfg)

    orig_warmup = client.warmup_async

    async def _warmup_with_mock() -> float:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            return await orig_warmup(http_client=http, width=128, height=192, max_tokens=16)

    client.warmup_async = _warmup_with_mock  # type: ignore[method-assign]
    app = create_app(client)
    with TestClient(app) as tc:
        r = tc.get("/health")
        assert r.status_code == 200
        wu = r.json()["startup_warmup"]
        assert wu["enabled"] is True
        assert wu["completed"] is True
        assert isinstance(wu["elapsed_sec"], float) and wu["elapsed_sec"] >= 0.0
        assert wu["error"] is None
    assert len(seen_payloads) == 1
    assert seen_payloads[0]["max_tokens"] == 16
    assert any(p.get("type") == "image_url" for p in seen_payloads[0]["messages"][0]["content"])


def test_serve_lifespan_warmup_error_does_not_block_startup() -> None:
    cfg = UzhiOCRLumaConfig(pipeline_mode="pure_1pass", strict_runtime_deps=False, enable_startup_warmup=True)
    client = UzhiOCRLumaClient(cfg)

    async def _failing_warmup() -> float:
        raise RuntimeError("vllm temporarily unreachable")

    client.warmup_async = _failing_warmup  # type: ignore[method-assign]
    app = create_app(client)
    with TestClient(app) as tc:
        r = tc.get("/health")
        assert r.status_code == 200
        wu = r.json()["startup_warmup"]
        assert wu["enabled"] is True
        assert wu["completed"] is False
        assert "RuntimeError: vllm temporarily unreachable" in str(wu["error"])
