"""Regression tests for Uzhi-OCR-Luma D²RO reading-order prose ranking and bbox provenance tagging."""

from __future__ import annotations

from uzhi_ocr_luma.client import build_structured_content_list
from uzhi_ocr_luma.pp_doclayout_v4 import LayoutPageResult, PPDocLayoutV4Block


def _blk(cat: str, x1: float, y1: float, x2: float, y2: float, *, rank: int) -> PPDocLayoutV4Block:
    return PPDocLayoutV4Block(
        category=cat,
        confidence=0.95,
        polygon=[(x1, y1), (x2, y1), (x2, y2), (x1, y2)],
        reading_order_rank=rank,
    )


def test_two_column_prose_bboxes_follow_d2ro_rank_not_raw_y_order() -> None:
    md = "Left para 1\n\nLeft para 2\n\nRight para 1\n\nRight para 2"
    # Right column starts slightly higher (y=90) than left para 2 (y=260),
    # so raw (y1, x1) sorting would swap Left para 2 and Right para 1.
    layout = LayoutPageResult(
        blocks=[
            _blk("text", 50, 100, 450, 220, rank=0),
            _blk("text", 50, 260, 450, 380, rank=1),
            _blk("text", 540, 90, 940, 210, rank=2),
            _blk("text", 540, 250, 940, 370, rank=3),
        ],
        image_width=1000,
        image_height=1000,
    )
    cl = build_structured_content_list([md], [layout], [(1000, 1000)])
    assert [it["bbox"] for it in cl] == [
        [50, 100, 450, 220],
        [50, 260, 450, 380],
        [540, 90, 940, 210],
        [540, 250, 940, 370],
    ]
    assert all(it["bbox_source"] == "layout_band_zip" for it in cl)
    assert all("bbox_unverified" not in it for it in cl)


def test_count_mismatch_marks_bbox_unverified_and_preserves_anchor_tags() -> None:
    md = (
        "# Heading\n\n"
        "Para A\n\n"
        "Para B\n\n"
        "<table><tr><td>X</td></tr></table>\n\n"
        "$$a + b = c$$\n\n"
        '<img src="images/bbox_100_700_400_900.png"/>'
    )
    layout = LayoutPageResult(
        blocks=[
            _blk("doc_title", 100, 50, 800, 90, rank=0),
            _blk("text", 100, 120, 800, 220, rank=1),
            # Only 2 pre-table prose boxes for 3 prose items -> mismatch!
            _blk("table", 80, 260, 920, 520, rank=2),
            _blk("display_formula", 200, 560, 700, 640, rank=3),
        ],
        image_width=1000,
        image_height=1000,
    )
    cl = build_structured_content_list([md], [layout], [(1000, 1000)])
    assert [it["type"] for it in cl] == ["heading", "text", "text", "table", "equation", "image"]
    assert cl[0]["bbox_source"] == "layout_band_zip" and cl[0]["bbox_unverified"] is True
    assert cl[1]["bbox_source"] == "layout_band_zip" and cl[1]["bbox_unverified"] is True
    assert "bbox" not in cl[2]  # Never crosses table anchor
    assert cl[3]["bbox_source"] == "layout_anchor" and cl[3]["bbox"] == [80, 260, 920, 520]
    assert cl[4]["bbox_source"] == "layout_anchor" and cl[4]["bbox"] == [200, 560, 700, 640]
    assert cl[5]["bbox_source"] == "vlm_image_tag" and cl[5]["bbox"] == [100, 700, 400, 900]


def test_mixing_chrome_prose_marks_band_unverified_even_when_total_count_matches() -> None:
    md = "Title\n\nBody paragraph"
    layout = LayoutPageResult(
        blocks=[
            _blk("header", 50, 10, 950, 45, rank=0),
            _blk("text", 50, 120, 950, 220, rank=1),
        ],
        image_width=1000,
        image_height=1000,
    )
    cl = build_structured_content_list([md], [layout], [(1000, 1000)])
    assert len(cl) == 2
    assert all(it.get("bbox_unverified") is True for it in cl)

    # Non-numeric reading_order_rank degrades cleanly to block index without raising ValueError
    dict_layout = [{"category": "text", "bbox": [50, 100, 450, 200], "reading_order_rank": "bad"}]
    cl_bad_rank = build_structured_content_list(["Only para"], [dict_layout], [(1000, 1000)])
    assert len(cl_bad_rank) == 1 and cl_bad_rank[0]["bbox"] == [50, 100, 450, 200]

