"""Drop-in Apache-2.0 `run-llama/ParseBench` provider for Uzhi-OCR-Luma & Uzhi Clean Doc Parser.

Supports explicit, 100% open-source reproducible pipelines using the exact same single
standalone 0.85B BF16 open-weight vLLM endpoint and pure Apache-2.0 `pypdfium2` runtime
(zero PyMuPDF/fitz, zero subset routing, zero benchmark-specific phrases):

  1. `pure_vision` (Category: Open Weight — Vision-Only):
     Single 0.85B BF16 weight served via vLLM with ZERO PDF text/path/widget inspection
     beyond `pypdfium2` raster rendering (`enable_pdf_ir_inspection=False`).
  2. `open_weight_layout_only` (Category: Open Weight — OCRia-1 Layout Parity):
     Zero Markdown mutation (100% verbatim VLM Markdown) + lightweight `pypdfium2` visual-ink
     bounding-box tightening ONLY for layout coordinates (`enable_pdf_ir_inspection=False`
     during VLM transcription, zero external GPU layout server).
  3. `open_weight_grounding` (Hybrid Open-Weight + Apache-2.0 PDFium Layout/Style Alignment):
     Adds Apache-2.0 `pypdfium2` ink bbox snapping and vector strikeout/underline/heading alignment.
  4. `document_parser_full` (Category: Document Parsers):
     Single 0.85B BF16 weight + full universal Apache-2.0 ISO-32000 physical grounding
     (PDFium text/style/layout + AcroForm/checkbox + vector table verification + selective
     multi-view / unlabeled-series vector chart calibration).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .apache2_grounding import apply_apache2_grounding
from .pdf_page_ir import get_pdf_page_count
from .single_weight_client import (
    DEFAULT_CHART_CROP_DPI,
    DEFAULT_CROP_DPI,
    DEFAULT_FULL_PAGE_DPI,
    DEFAULT_FULL_PAGE_MAX_SIDE,
    CleanPageParseResult,
    SingleWeightVllmParser,
    build_parsebench2_multipage_record,
)


class UzhiCleanApache2Provider:
    """Standalone provider facade compatible with `run-llama/ParseBench` Parse pipelines."""

    def __init__(
        self,
        *,
        endpoint_url: str | None = None,
        model_name: str | None = None,
        grounding_mode: str | None = None,
        pipeline_name: str = "uzhi_ocr_luma_085b",
        full_page_dpi: float = DEFAULT_FULL_PAGE_DPI,
        full_page_max_side: int = DEFAULT_FULL_PAGE_MAX_SIDE,
        crop_dpi: float = DEFAULT_CROP_DPI,
        chart_crop_dpi: float = DEFAULT_CHART_CROP_DPI,
        max_pages: int = 20,
        enable_dualmode_pdf_grounding: bool | None = None,
        enable_pure_vision_chart_consensus: bool | None = None,
        enable_pure_vision_deco_zoom: bool | None = None,
        enable_stage3_physics_cascades: bool | None = None,
    ) -> None:
        self.endpoint_url = (endpoint_url or os.getenv("UZHI_ENDPOINT_URL") or "http://127.0.0.1:8000/v1").rstrip("/")
        self.model_name = model_name or os.getenv("UZHI_MODEL") or "uzhi-ocr-luma-clean"
        self.grounding_mode = grounding_mode or os.getenv("UZHI_GROUNDING_MODE") or "open_weight_layout_only"
        if self.grounding_mode not in (
            "pure_vision",
            "open_weight_layout_only",
            "open_weight_grounding",
            "document_parser_full",
        ):
            raise ValueError(f"Unsupported UZHI_GROUNDING_MODE: {self.grounding_mode!r}")
        if enable_dualmode_pdf_grounding is None:
            env_dm = (os.getenv("UZHI_DUALMODE_PDF_GROUNDING") or "").strip().lower()
            if env_dm:
                enable_dualmode_pdf_grounding = env_dm in ("1", "true", "yes", "on")
            else:
                enable_dualmode_pdf_grounding = self.grounding_mode == "document_parser_full"
        self.pipeline_name = pipeline_name
        self.max_pages = max(1, int(max_pages))
        allow_pdf_ir = self.grounding_mode in ("open_weight_grounding", "document_parser_full")
        if enable_pure_vision_chart_consensus is None:
            env_pv_cc = (os.getenv("UZHI_PURE_VISION_CHART_CONSENSUS") or "").strip().lower()
            enable_pure_vision_chart_consensus = (
                env_pv_cc in ("1", "true", "yes", "on") if env_pv_cc else (not allow_pdf_ir)
            )
        if enable_pure_vision_deco_zoom is None:
            env_pv_dz = (os.getenv("UZHI_PURE_VISION_DECO_ZOOM") or "").strip().lower()
            enable_pure_vision_deco_zoom = env_pv_dz in ("1", "true", "yes", "on") if env_pv_dz else True
        if enable_stage3_physics_cascades is None:
            env_s3 = (os.getenv("UZHI_STAGE3_PHYSICS_CASCADES") or "").strip().lower()
            enable_stage3_physics_cascades = env_s3 in ("1", "true", "yes", "on") if env_s3 else False
        self.client = SingleWeightVllmParser(
            endpoint_url=self.endpoint_url,
            model_name=self.model_name,
            full_page_dpi=full_page_dpi,
            full_page_max_side=full_page_max_side,
            crop_dpi=crop_dpi,
            chart_crop_dpi=chart_crop_dpi,
            enable_dualmode_pdf_grounding=bool(enable_dualmode_pdf_grounding and allow_pdf_ir),
            multiview_raster_charts=True,
            enable_pdf_ir_inspection=allow_pdf_ir,
            enable_selective_vecview_charts=(self.grounding_mode == "document_parser_full"),
            enable_pure_vision_chart_consensus=bool(enable_pure_vision_chart_consensus),
            enable_pure_vision_deco_zoom=bool(enable_pure_vision_deco_zoom),
            enable_stage3_physics_cascades=bool(enable_stage3_physics_cascades),
        )

    def parse_file(self, source_path: str | Path, *, example_id: str | None = None) -> dict[str, Any]:
        """Parse a single PDF (single- or multi-page) or raster image file with zero subset awareness."""
        path = Path(source_path)
        n_pages = min(self.max_pages, get_pdf_page_count(path))
        page_results: list[CleanPageParseResult] = []
        for p_idx in range(n_pages):
            raw_res = self.client.parse_pdf_page(path, page_index=p_idx)
            regs, md, _stats = apply_apache2_grounding(
                raw_res.regions,
                path,
                page_index=p_idx,
                mode=self.grounding_mode,
                auto_derotate_cw=raw_res.auto_derotate_cw,
            )
            page_results.append(
                CleanPageParseResult(
                    regions=regs,
                    markdown=md,
                    page_width_px=raw_res.page_width_px,
                    page_height_px=raw_res.page_height_px,
                    latency_ms=raw_res.latency_ms,
                    used_split_rescue=raw_res.used_split_rescue,
                    used_markdown_fallback=raw_res.used_markdown_fallback,
                    refined_charts=raw_res.refined_charts,
                    refined_tables=raw_res.refined_tables,
                    auto_derotate_cw=raw_res.auto_derotate_cw,
                )
            )
        return build_parsebench2_multipage_record(
            example_id=example_id or path.stem,
            pipeline_name=self.pipeline_name,
            page_results=page_results,
        )
