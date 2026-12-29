"""Stateless FastAPI HTTP server for Uzhi-OCR-Luma-3.1."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile

from uzhi_ocr_luma import __version__
from uzhi_ocr_luma.client import CorruptDocumentError, UzhiOCRLumaClient, _normalize_usage_dict
from uzhi_ocr_luma.config import UzhiOCRLumaConfig
from uzhi_ocr_luma.priority_gate import PRIORITY_LOW, parse_priority_header

logger = logging.getLogger(__name__)


def _extract_result_usage(res: dict[str, Any]) -> dict[str, int] | None:
    """Return normalized top-level or page-aggregated vLLM token usage when present."""
    direct = _normalize_usage_dict(res.get("usage"))
    if direct is not None:
        return direct
    p_sum, c_sum, t_sum, found = 0, 0, 0, False
    for seq_key in ("pages", "page_metrics"):
        items = res.get(seq_key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            cand = _normalize_usage_dict(item.get("usage"))
            if cand is None and isinstance(item.get("adaptive_1p5"), dict):
                cand = _normalize_usage_dict(item["adaptive_1p5"].get("usage"))
            if cand is not None:
                p_sum += cand["prompt_tokens"]
                c_sum += cand["completion_tokens"]
                t_sum += cand["total_tokens"]
                found = True
        if found:
            break
    if found:
        return {"prompt_tokens": p_sum, "completion_tokens": c_sum, "total_tokens": t_sum}
    sub_results = res.get("results")
    if isinstance(sub_results, dict):
        for entry in sub_results.values():
            if isinstance(entry, dict) and (cand := _normalize_usage_dict(entry.get("usage"))) is not None:
                p_sum += cand["prompt_tokens"]
                c_sum += cand["completion_tokens"]
                t_sum += cand["total_tokens"]
                found = True
        if found:
            return {"prompt_tokens": p_sum, "completion_tokens": c_sum, "total_tokens": t_sum}
    return None


def _attach_usage_if_available(res: dict[str, Any]) -> dict[str, int] | None:
    usage = _extract_result_usage(res)
    if usage is None:
        return None
    res["usage"] = dict(usage)
    sub_results = res.get("results")
    if isinstance(sub_results, dict) and len(sub_results) == 1:
        only_entry = next(iter(sub_results.values()))
        if isinstance(only_entry, dict) and "usage" not in only_entry:
            only_entry["usage"] = dict(usage)
    return usage


def create_app(client: UzhiOCRLumaClient | None = None) -> FastAPI:
    active_client = client or UzhiOCRLumaClient(UzhiOCRLumaConfig())
    if active_client.config.strict_runtime_deps:
        active_client.assert_runtime_readiness(allow_degraded=False)
    warmup_state: dict[str, Any] = {
        "enabled": bool(active_client.config.enable_startup_warmup),
        "completed": False,
        "elapsed_sec": None,
        "error": None,
    }

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        async with active_client:
            if active_client.config.enable_startup_warmup:
                logger.info("[uzhi-ocr-luma] Running multimodal startup warmup...")
                try:
                    elapsed = await active_client.warmup_async()
                    warmup_state["completed"] = True
                    warmup_state["elapsed_sec"] = round(float(elapsed), 3)
                    logger.info("[uzhi-ocr-luma] Multimodal startup warmup completed in %.2fs.", elapsed)
                except Exception as exc:
                    warmup_state["error"] = f"{type(exc).__name__}: {exc}"
                    logger.warning("[uzhi-ocr-luma] Multimodal startup warmup failed (serving anyway): %s", exc)
            yield

    app = FastAPI(
        title="Uzhi-OCR-Luma-3.1 Document Parsing API",
        description="Uzhi-OCR-Luma-3.1 (by KingdomAI / 优智科技) unified 1.5-Stage Zero-LoRA document parsing API.",
        version=__version__,
        lifespan=_lifespan,
    )

    @app.get("/health")
    @app.get("/healthz", include_in_schema=False)
    async def health() -> dict[str, Any]:
        readiness = await asyncio.to_thread(active_client.runtime_readiness)
        qstats = active_client.queue_stats()
        return {
            "status": "ok",
            "service": "uzhi-ocr-luma",
            "brand": "Uzhi-OCR-Luma-3.1",
            "organization": "KingdomAI",
            "version": __version__,
            "model": active_client.config.model_name,
            "pipeline_mode": active_client.config.pipeline_mode,
            "serve_profile": active_client.config.serve_profile,
            "adaptive_1p5_supported": True,
            "startup_warmup": dict(warmup_state),
            "runtime_readiness": readiness,
            "capabilities": {
                **qstats,
                "priority_queue": True,
                "max_render_edge": active_client.config.max_render_edge,
                "pure_1pass_layout_bboxes": bool(
                    active_client.config.enable_pure_1pass_layout_bboxes and readiness.get("sidecar_active")
                ),
            },
        }

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": active_client.config.model_name, "object": "model", "owned_by": "uzhi-ai"}],
        }

    @app.post("/parse")
    @app.post("/file_parse")
    async def parse_document(
        file: Annotated[UploadFile | None, File()] = None,
        files: Annotated[list[UploadFile] | None, File()] = None,
        dpi: Annotated[int | None, Form()] = None,
        task: Annotated[str | None, Form()] = None,
        pipeline_mode: Annotated[str | None, Form()] = None,
        return_md: Annotated[bool, Form()] = True,
        return_content_list: Annotated[bool, Form()] = True,
        return_tables_structured: Annotated[bool, Form()] = False,
        x_priority: Annotated[str | None, Header(alias="X-Priority")] = None,
    ) -> dict[str, Any]:
        req_priority = parse_priority_header(x_priority)
        uploads: list[UploadFile] = []
        if files:
            uploads.extend(files)
        if file is not None:
            uploads.append(file)
        if not uploads:
            raise HTTPException(status_code=400, detail="No file uploaded; provide 'file' or 'files'.")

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

        async def _parse_upload_or_422(fname: str, raw: bytes, prio: int | None) -> dict[str, Any]:
            try:
                return await active_client.parse_bytes_async(
                    fname,
                    raw,
                    dpi=dpi,
                    prompt=task,
                    pipeline_mode=pipeline_mode,
                    return_md=return_md,
                    return_content_list=return_content_list,
                    return_tables_structured=return_tables_structured,
                    priority=prio,
                )
            except CorruptDocumentError as exc:
                raise HTTPException(status_code=422, detail=f"Invalid or corrupted document '{fname}': {exc}") from exc

        if len(uploads) == 1:
            up = uploads[0]
            raw = await up.read()
            if not raw:
                raise HTTPException(status_code=400, detail="Uploaded file is empty.")
            res = await _parse_upload_or_422(up.filename or "upload.bin", raw, req_priority)
            res.setdefault("backend", "uzhi-ocr-luma")
            res.setdefault("version", __version__)
            _attach_usage_if_available(res)
            return res

        merged_results: dict[str, Any] = {}
        all_pages: list[dict[str, Any]] = []
        all_content_list: list[dict[str, Any]] = []
        all_page_metrics: list[dict[str, Any]] = []
        all_tables_structured: list[dict[str, Any]] = []
        md_parts: list[str] = []
        total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        has_any_usage = False
        resolved_mode = pipeline_mode or active_client.config.pipeline_mode

        batch_priority = req_priority if req_priority is not None else (None if len(uploads) <= 5 else PRIORITY_LOW)
        page_offset = 0
        for idx, up in enumerate(uploads):
            raw = await up.read()
            if not raw:
                raise HTTPException(status_code=400, detail=f"Uploaded file #{idx + 1} is empty.")
            fname = up.filename or f"upload_{idx}.bin"
            res = await _parse_upload_or_422(fname, raw, batch_priority)
            file_usage = _attach_usage_if_available(res)
            if file_usage is not None:
                total_usage["prompt_tokens"] += file_usage["prompt_tokens"]
                total_usage["completion_tokens"] += file_usage["completion_tokens"]
                total_usage["total_tokens"] += file_usage["total_tokens"]
                has_any_usage = True
            resolved_mode = str(res.get("pipeline_mode") or resolved_mode)
            stem = Path(fname).stem or f"document_{idx}"
            key = stem if stem not in merged_results else f"{stem}_{idx}"
            sub_results = res.get("results") or {}
            merged_results[key] = next(iter(sub_results.values())) if sub_results else {}
            if return_md and "md_content" in res:
                md_parts.append(str(res["md_content"]))
            file_pages = res.get("pages") or []
            for p_entry in file_pages:
                if isinstance(p_entry, dict) and "page_idx" in p_entry:
                    all_pages.append({**p_entry, "page_idx": int(p_entry["page_idx"]) + page_offset})
                else:
                    all_pages.append(p_entry)
            for c_entry in res.get("content_list") or []:
                if isinstance(c_entry, dict) and "page_idx" in c_entry:
                    all_content_list.append({**c_entry, "page_idx": int(c_entry["page_idx"]) + page_offset})
                else:
                    all_content_list.append(c_entry)
            for m_entry in res.get("page_metrics") or []:
                if isinstance(m_entry, dict) and "page_idx" in m_entry:
                    all_page_metrics.append({**m_entry, "page_idx": int(m_entry["page_idx"]) + page_offset})
                else:
                    all_page_metrics.append(m_entry)
            if return_tables_structured:
                for t_entry in res.get("tables_structured") or []:
                    if isinstance(t_entry, dict) and "page_idx" in t_entry:
                        all_tables_structured.append({**t_entry, "page_idx": int(t_entry["page_idx"]) + page_offset})
                    else:
                        all_tables_structured.append(t_entry)
            page_offset += int(res.get("num_pages") or len(file_pages))

        combined: dict[str, Any] = {
            "backend": "uzhi-ocr-luma",
            "version": __version__,
            "model": active_client.config.model_name,
            "pipeline_mode": resolved_mode,
            "serve_profile": active_client.config.serve_profile,
            "num_files": len(uploads),
            "num_pages": len(all_pages),
            "pages": all_pages,
            "content_list": all_content_list,
            "page_metrics": all_page_metrics,
            "results": merged_results,
        }
        if has_any_usage:
            combined["usage"] = total_usage
        if return_md:
            combined["md_content"] = "\n\n---\n\n".join(md_parts)
        if return_tables_structured:
            combined["tables_structured"] = all_tables_structured
        return combined

    return app
