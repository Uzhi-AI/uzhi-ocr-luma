"""Stateless FastAPI HTTP server for Uzhi-OCR-Luma-3.1."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from uzhi_ocr_luma import __version__
from uzhi_ocr_luma.client import UzhiOCRLumaClient
from uzhi_ocr_luma.config import UzhiOCRLumaConfig


def create_app(client: UzhiOCRLumaClient | None = None) -> FastAPI:
    active_client = client or UzhiOCRLumaClient(UzhiOCRLumaConfig())
    if active_client.config.strict_runtime_deps:
        active_client.assert_runtime_readiness(allow_degraded=False)
    app = FastAPI(
        title="Uzhi-OCR-Luma-3.1 Document Parsing API",
        description="Uzhi-OCR-Luma-3.1 (by KingdomAI / 优智科技) unified 1.5-Stage Zero-LoRA document parsing API.",
        version=__version__,
    )

    @app.get("/health")
    @app.get("/healthz", include_in_schema=False)
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "uzhi-ocr-luma",
            "brand": "Uzhi-OCR-Luma-3.1",
            "organization": "KingdomAI",
            "version": __version__,
            "model": active_client.config.model_name,
            "pipeline_mode": active_client.config.pipeline_mode,
            "enable_stream_loop_abort": bool(active_client.config.enable_stream_loop_abort),
            "adaptive_1p5_supported": True,
            "runtime_readiness": active_client.runtime_readiness(),
        }

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": active_client.config.model_name, "object": "model", "owned_by": "uzhi-ai"}],
        }

    @app.post("/parse")
    async def parse_document(
        file: Annotated[UploadFile, File()],
        dpi: Annotated[int | None, Form()] = None,
        task: Annotated[str | None, Form()] = None,
        pipeline_mode: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if pipeline_mode is not None:
            mode_val = pipeline_mode.strip().lower()
            if mode_val == "1pass":
                mode_val = "pure_1pass"
            if mode_val not in {"pure_1pass", "adaptive_1p5"}:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid pipeline_mode; expected 'pure_1pass' (or '1pass') or 'adaptive_1p5'.",
                )
            pipeline_mode = mode_val
        return await active_client.parse_bytes_async(
            file.filename or "upload.bin",
            raw,
            dpi=dpi,
            prompt=task,
            pipeline_mode=pipeline_mode,
        )

    return app
