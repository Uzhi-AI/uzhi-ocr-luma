"""Unit tests for v3.2.3 subset-agnostic ParseBench-2 unified router & grounding module."""

from __future__ import annotations

import inspect

from uzhi_ocr_luma.pb2_unified import (
    CHART_LORA_MODEL,
    DEFAULT_BASE_MODEL,
    FORM_LORA_MODEL,
    TABLE_LORA_MODEL,
    PageContentSignals,
    classify_page_content_signals,
    ground_document,
    select_content_adapter,
)


def test_pb2_unified_has_zero_subset_params() -> None:
    for fn in (classify_page_content_signals, select_content_adapter, ground_document):
        params = set(inspect.signature(fn).parameters)
        assert "subset" not in params
        assert "dataset_group" not in params


def test_pb2_unified_routing_and_hygiene() -> None:
    regions = [
        {"bbox": [10, 10, 900, 400], "category": "chart", "content": "<img/>", "chart_raw": "{}"},
        {"bbox": [10, 450, 900, 800], "category": "text", "content": "\n".join(["repeat line"] * 12)},
    ]
    sig = classify_page_content_signals(regions)
    assert sig.has_chart
    assert not sig.is_form_like
    assert select_content_adapter(task="chart", signals=sig, served_models=[DEFAULT_BASE_MODEL, CHART_LORA_MODEL]) == CHART_LORA_MODEL
    assert select_content_adapter(task="chart", signals=sig, served_models=[DEFAULT_BASE_MODEL]) == DEFAULT_BASE_MODEL
    assert select_content_adapter(task="table", signals=PageContentSignals(num_tables=1, has_dense_table=True), served_models=[DEFAULT_BASE_MODEL, TABLE_LORA_MODEL]) == TABLE_LORA_MODEL
    assert select_content_adapter(task="form", signals=PageContentSignals(checkbox_hits=3), served_models=[DEFAULT_BASE_MODEL, FORM_LORA_MODEL]) == FORM_LORA_MODEL

    grounded, summary = ground_document({"regions": regions})
    assert summary.pages_processed == 1
    assert summary.hygiene_edits == 1
    assert grounded["regions"][1]["content"].count("repeat line") < 12
