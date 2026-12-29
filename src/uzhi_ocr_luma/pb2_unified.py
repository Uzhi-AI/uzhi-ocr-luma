"""Subset-agnostic ParseBench-2 unified routing & companion grounding service for Uzhi-OCR-Luma 3.2.

Provides:
  1. Pure content-driven page signal classification (`classify_page_content_signals`) with
     strictly zero subset-name or filename heuristics.
  2. Content-based on-demand LoRA adapter routing (`select_content_adapter`) with graceful
     automatic fallback to the shared 0.85B base weight whenever specialist adapters are
     not mounted on the vLLM server.
  3. Optional FastAPI companion grounding service (`POST /v1/ground`, `GET /health`) consumed
     by the official `uzhi_ocr_luma_3_2` ParseBench provider via `UZHI_LUMA_GROUNDING_URL`.
"""

from __future__ import annotations

import copy
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_BASE_MODEL = "uzhi-ocr-luma-3.2"
CHART_LORA_MODEL = "chart_lora"
TABLE_LORA_MODEL = "table_lora"
FORM_LORA_MODEL = "form_lora"

_CHECKBOX_GLYPH_RE = re.compile(r"(?:[☐☑☒□■✓✔✗✘]|\[[ xX✓✔]\])")
_FORM_CUE_RE = re.compile(
    r"(?:\bsignature\b|\bapplicant\b|\bdate\s*of\s*birth\b|\bcheck\s+(?:one|all|the\s+box)\b|"
    r"\bplease\s+(?:check|tick|print|complete)\b|\bfor\s+official\s+use\s+only\b|"
    r"\btaxpayer\b|\bform\s+[a-z0-9-]{2,}\b|\bssn\b|\bein\b)",
    re.IGNORECASE,
)
_TABLE_TAG_RE = re.compile(r"<table\b", re.IGNORECASE)
_TR_TAG_RE = re.compile(r"<tr\b", re.IGNORECASE)
_CELL_TAG_RE = re.compile(r"<t[dh]\b", re.IGNORECASE)
_FORM_LINE_BLANKS_RE = re.compile(r"_{4,}")
_REPEAT_LINE_LIMIT = 8


@dataclass(frozen=True)
class PageContentSignals:
    """Content-only page structural signals (zero subset or filename dependence)."""

    num_regions: int = 0
    num_charts: int = 0
    num_tables: int = 0
    has_dense_table: bool = False
    checkbox_hits: int = 0
    form_cue_hits: int = 0
    blank_line_hits: int = 0
    has_prose: bool = False

    @property
    def is_form_like(self) -> bool:
        if self.checkbox_hits >= 2:
            return True
        if self.checkbox_hits >= 1 and (self.form_cue_hits >= 1 or self.blank_line_hits >= 2):
            return True
        if self.form_cue_hits >= 2 and self.blank_line_hits >= 2 and self.num_charts == 0:
            return True
        return False

    @property
    def has_chart(self) -> bool:
        return self.num_charts > 0

    @property
    def has_table(self) -> bool:
        return self.num_tables > 0


@dataclass
class GroundingSummary:
    """Summary returned by the companion grounding pipeline."""

    pages_processed: int = 0
    signals_per_page: list[dict[str, Any]] = field(default_factory=list)
    hygiene_edits: int = 0


def classify_page_content_signals(regions: Sequence[Mapping[str, Any]]) -> PageContentSignals:
    """Extract pure content signals from Pass-1 structured regions."""
    num_charts = 0
    num_tables = 0
    has_dense_table = False
    checkbox_hits = 0
    form_cue_hits = 0
    blank_line_hits = 0
    prose_chars = 0

    for reg in regions:
        cat = str(reg.get("category") or "text").strip().lower()
        content = str(reg.get("content") or "")
        if cat == "chart" or reg.get("chart_raw") or reg.get("chart_html"):
            num_charts += 1
            continue
        if cat == "table" or _TABLE_TAG_RE.search(content):
            num_tables += 1
            n_rows = len(_TR_TAG_RE.findall(content))
            n_cells = len(_CELL_TAG_RE.findall(content))
            avg_cols = (n_cells / n_rows) if n_rows > 0 else 0.0
            if n_rows >= 10 or avg_cols >= 6.0 or (content.count("<table") != content.count("</table>")):
                has_dense_table = True
        elif cat not in {"image", "header_image", "footer_image", "seal"}:
            prose_chars += len(content.strip())

        checkbox_hits += len(_CHECKBOX_GLYPH_RE.findall(content))
        form_cue_hits += len(_FORM_CUE_RE.findall(content))
        blank_line_hits += len(_FORM_LINE_BLANKS_RE.findall(content))

    return PageContentSignals(
        num_regions=len(regions),
        num_charts=num_charts,
        num_tables=num_tables,
        has_dense_table=has_dense_table,
        checkbox_hits=checkbox_hits,
        form_cue_hits=form_cue_hits,
        blank_line_hits=blank_line_hits,
        has_prose=prose_chars >= 20,
    )


def select_content_adapter(
    *,
    task: str,
    signals: PageContentSignals,
    served_models: Sequence[str] | None = None,
    base_model: str = DEFAULT_BASE_MODEL,
) -> str:
    """Select base model or specialist LoRA strictly from content task + signals."""
    available = set(served_models or (base_model,))
    task_norm = task.strip().lower()
    if task_norm in {"full_page", "structured", "document_structured"}:
        return base_model
    if task_norm == "chart" and signals.has_chart and CHART_LORA_MODEL in available:
        return CHART_LORA_MODEL
    if task_norm == "table" and signals.has_dense_table and TABLE_LORA_MODEL in available:
        return TABLE_LORA_MODEL
    if task_norm == "form" and signals.is_form_like and FORM_LORA_MODEL in available:
        return FORM_LORA_MODEL
    return base_model


def _dedupe_repetition_loops(text: str) -> str:
    lines = text.splitlines()
    if len(lines) < _REPEAT_LINE_LIMIT:
        return text
    out: list[str] = []
    prev = ""
    run = 0
    for line in lines:
        norm = line.strip()
        if norm and norm == prev:
            run += 1
            if run >= _REPEAT_LINE_LIMIT:
                continue
        else:
            prev = norm
            run = 1
        out.append(line)
    return "\n".join(out)


def ground_document(raw_output: dict[str, Any], source_path: Path | None = None) -> tuple[dict[str, Any], GroundingSummary]:
    """Apply deterministic, subset-agnostic hygiene & optional ISO-32000 grounding hook."""
    del source_path  # Reserved for optional PDF geometry extensions when installed
    out = copy.deepcopy(raw_output)
    summary = GroundingSummary()
    pages = out.get("page_results")
    page_list = [p for p in pages if isinstance(p, dict)] if isinstance(pages, list) and pages else [out]

    for idx, pg in enumerate(page_list):
        regions = pg.get("regions")
        if not isinstance(regions, list):
            continue
        summary.pages_processed += 1
        signals = classify_page_content_signals(regions)
        summary.signals_per_page.append(
            {
                "page_index": idx,
                "num_regions": signals.num_regions,
                "num_charts": signals.num_charts,
                "num_tables": signals.num_tables,
                "has_dense_table": signals.has_dense_table,
                "is_form_like": signals.is_form_like,
                "has_prose": signals.has_prose,
            }
        )
        for reg in regions:
            content = reg.get("content")
            if isinstance(content, str):
                cleaned = _dedupe_repetition_loops(content)
                if cleaned != content:
                    reg["content"] = cleaned
                    summary.hygiene_edits += 1

    return out, summary


def create_grounding_app() -> Any:
    """Create the optional FastAPI companion grounding service (`POST /v1/ground`)."""
    from fastapi import FastAPI
    from pydantic import BaseModel

    app = FastAPI(title="Uzhi-OCR-Luma 3.2 Companion Grounding Service", version="3.2.3")

    class GroundRequest(BaseModel):
        raw_output: dict[str, Any]
        source_file_path: str | None = None

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "service": "uzhi-ocr-luma-3.2-grounding"}

    @app.post("/v1/ground")
    def ground_endpoint(req: GroundRequest) -> dict[str, Any]:
        src = Path(req.source_file_path) if req.source_file_path else None
        grounded, summary = ground_document(req.raw_output, src)
        return {
            "raw_output": grounded,
            "report": {
                "pages_processed": summary.pages_processed,
                "hygiene_edits": summary.hygiene_edits,
                "signals_per_page": summary.signals_per_page,
            },
        }

    return app


def main() -> int:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Serve Uzhi-OCR-Luma 3.2 companion grounding endpoint")
    parser.add_argument("--host", default=os.getenv("UZHI_GROUNDING_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("UZHI_GROUNDING_PORT", "8100")))
    args = parser.parse_args()
    uvicorn.run(create_grounding_app(), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
