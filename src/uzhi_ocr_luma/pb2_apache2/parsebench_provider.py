"""Drop-in Apache-2.0 `run-llama/ParseBench` provider for Uzhi-OCR-Luma & Uzhi Clean Doc Parser.

Supports two explicit, 100% open-source reproducible pipelines using the exact same single
open-weight vLLM endpoint and pure Apache-2.0 `pypdfium2` runtime (zero PyMuPDF/fitz,
zero subset routing, zero benchmark-specific phrases):

  1. `uzhi_ocr_luma_085b` (Category: Open Weight):
     Single 0.85B BF16 weight served via vLLM + optional `OCRia-1`-parity Apache-2.0
     PDFium layout bbox snapping & vector style alignment (`UZHI_GROUNDING_MODE=open_weight_grounding`,
     or set `pure_vision` for zero PDF inspection beyond image rendering).
  2. `uzhi_doc_parser_apache2` (Category: Document Parsers):
     Single 0.85B BF16 weight + full universal Apache-2.0 ISO-32000 physical grounding
     (`UZHI_GROUNDING_MODE=document_parser_full`: PDFium text/style/layout + AcroForm/checkbox
     + vector table verification + strict unlabeled-series vector chart calibration).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .apache2_grounding import apply_apache2_grounding
from .single_weight_client import (
    CleanPageParseResult,
    SingleWeightVllmParser,
    build_parsebench2_record,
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
        full_page_dpi: float = 200.0,
        full_page_max_side: int = 4096,
        crop_dpi: float = 420.0,
        enable_dualmode_pdf_grounding: bool | None = None,
    ) -> None:
        self.endpoint_url = (endpoint_url or os.getenv("UZHI_ENDPOINT_URL") or "http://127.0.0.1:8000/v1").rstrip("/")
        self.model_name = model_name or os.getenv("UZHI_MODEL") or "uzhi-ocr-luma-clean"
        self.grounding_mode = grounding_mode or os.getenv("UZHI_GROUNDING_MODE") or "open_weight_grounding"
        if self.grounding_mode not in ("pure_vision", "open_weight_grounding", "document_parser_full"):
            raise ValueError(f"Unsupported UZHI_GROUNDING_MODE: {self.grounding_mode!r}")
        if enable_dualmode_pdf_grounding is None:
            env_dm = (os.getenv("UZHI_DUALMODE_PDF_GROUNDING") or "").strip().lower()
            enable_dualmode_pdf_grounding = env_dm in ("1", "true", "yes", "on")
        self.pipeline_name = pipeline_name
        self.client = SingleWeightVllmParser(
            endpoint_url=self.endpoint_url,
            model_name=self.model_name,
            full_page_dpi=full_page_dpi,
            full_page_max_side=full_page_max_side,
            crop_dpi=crop_dpi,
            enable_dualmode_pdf_grounding=bool(enable_dualmode_pdf_grounding and self.grounding_mode != "pure_vision"),
        )

    def parse_file(self, source_path: str | Path, *, example_id: str | None = None) -> dict[str, Any]:
        """Parse a single PDF or raster image file with zero subset or filename awareness."""
        path = Path(source_path)
        raw_res = self.client.parse_pdf_page(path, page_index=0)
        regs, md, _stats = apply_apache2_grounding(
            raw_res.regions,
            path,
            page_index=0,
            mode=self.grounding_mode,
        )
        final_res = CleanPageParseResult(
            regions=regs,
            markdown=md,
            page_width_px=raw_res.page_width_px,
            page_height_px=raw_res.page_height_px,
            latency_ms=raw_res.latency_ms,
            used_split_rescue=raw_res.used_split_rescue,
            used_markdown_fallback=raw_res.used_markdown_fallback,
            refined_charts=raw_res.refined_charts,
            refined_tables=raw_res.refined_tables,
        )
        return build_parsebench2_record(
            example_id=example_id or path.stem,
            pipeline_name=self.pipeline_name,
            result=final_res,
        )
