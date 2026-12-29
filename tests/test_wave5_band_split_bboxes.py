"""Wave 5 regression tests for layout chrome categories (`number`, `formula_number`) and honest band mismatch signaling."""

from __future__ import annotations

from uzhi_ocr_luma.client import _CHROME_PROSE_LAYOUT_CATEGORIES, build_structured_content_list


def test_number_and_formula_number_layout_categories_are_retained_in_chrome_pool() -> None:
    assert "number" in _CHROME_PROSE_LAYOUT_CATEGORIES
    assert "formula_number" in _CHROME_PROSE_LAYOUT_CATEGORIES
    md = "Body paragraph.\n\n12"
    layout = [
        {"category": "text", "bbox": [50, 100, 950, 300], "coord_space": "norm_1000", "reading_order_rank": 0},
        {"category": "number", "bbox": [480, 930, 520, 960], "coord_space": "norm_1000", "reading_order_rank": 1},
    ]
    items = build_structured_content_list([md], page_layouts=[layout], page_sizes=[(1000, 1000)])
    assert len(items) == 2
    assert items[0]["bbox"] == [50, 100, 950, 300]
    assert items[1]["bbox"] == [480, 930, 520, 960]
    assert items[1].get("bbox_unverified") is True


def test_clean_1to1_band_stays_verified_zip() -> None:
    md = "First paragraph.\n\nSecond paragraph."
    layout = [
        {"category": "text", "bbox": [50, 100, 950, 300], "coord_space": "norm_1000", "reading_order_rank": 0},
        {"category": "text", "bbox": [50, 350, 950, 550], "coord_space": "norm_1000", "reading_order_rank": 1},
    ]
    items = build_structured_content_list([md], page_layouts=[layout], page_sizes=[(1000, 1000)])
    assert len(items) == 2
    assert all(it.get("bbox_source") == "layout_band_zip" and not it.get("bbox_unverified") for it in items)
