"""Unit & wiring tests for v3.1.15 unclosed HTML <table> cluster/strip repair (0/1,651 FP)."""

from __future__ import annotations

import asyncio
import pathlib

from PIL import Image

from uzhi_ocr_luma import (
    has_unclosed_table_html as pkg_has_unclosed_table_html,
)
from uzhi_ocr_luma import (
    repair_unclosed_table_html_fragment as pkg_repair_fragment,
)
from uzhi_ocr_luma import (
    repair_unclosed_tables_before_next_block as pkg_repair_doc,
)
from uzhi_ocr_luma.adaptive_hybrid_1p5 import (
    AdaptiveHybrid1p5Engine,
    AdaptiveHybridConfig,
    has_unclosed_table_html,
    repair_unclosed_table_html_fragment,
    repair_unclosed_tables_before_next_block,
)
from uzhi_ocr_luma.pp_doclayout_v4 import LayoutPageResult, PPDocLayoutV4Block


def test_top_level_and_adaptive_hybrid_exports_match() -> None:
    assert pkg_has_unclosed_table_html is has_unclosed_table_html
    assert pkg_repair_fragment is repair_unclosed_table_html_fragment
    assert pkg_repair_doc is repair_unclosed_tables_before_next_block


def test_balanced_table_byte_identity() -> None:
    doc = (
        "Intro text.\n\n"
        "<table border=1><tr><th>A</th><th>B</th></tr>"
        "<tr><td colspan=2>Merged</td></tr></table>\n\n"
        "Outro text."
    )
    frag, did = repair_unclosed_table_html_fragment(doc)
    assert not did
    assert frag == doc
    fixed, n_rep = repair_unclosed_tables_before_next_block(doc)
    assert n_rep == 0
    assert fixed == doc


def test_balanced_multiparagraph_table_zero_fp() -> None:
    doc = (
        "Intro text.\n\n"
        "<table><tr><td>Row 1</td></tr>\n\n"
        "<tr><td>Row 2</td></tr></table>\n\n"
        "Outro text."
    )
    assert not has_unclosed_table_html(doc)
    fixed, n_rep = repair_unclosed_tables_before_next_block(doc)
    assert n_rep == 0
    assert fixed == doc


def test_exact_warping_chitrib019_mid_tag_cut() -> None:
    doc = (
        "<table><tr><td>CLOSE</td></tr><tr><td>Mybly Inc</td><td>5.50</\n\n"
        "MARKET ROUNDUP\n\n"
        "<table border=1><tr><td>FUTURES</td><td>AUG</td></tr></table>"
    )
    assert has_unclosed_table_html(doc)
    fixed, n_rep = repair_unclosed_tables_before_next_block(doc)
    assert n_rep == 1
    assert not has_unclosed_table_html(fixed)
    assert "<td>5.50</td></tr></table>\n\nMARKET ROUNDUP\n\n<table border=1>" in fixed
    # Strictly idempotent
    assert repair_unclosed_tables_before_next_block(fixed) == (fixed, 0)


def test_exact_scanning_chitrib019_empty_tail_row() -> None:
    doc = (
        "<table><tr><td>Ad</td><td>Ad</td><td>43.04</td><td>-53</td></tr><tr><td>\n\n"
        "Illness\n\nat risk of developing severe cases."
    )
    fixed, n_rep = repair_unclosed_tables_before_next_block(doc)
    assert n_rep == 1
    assert not has_unclosed_table_html(fixed)
    assert "<td>-53</td></tr></table>\n\nIllness" in fixed
    assert "<tr><td></td></tr>" not in fixed


def test_exact_p4_ep02_scanning_chitrib019_mid_cell() -> None:
    doc = (
        "<table><tr><td>Nvidia Corporation</td><td>140.\n\n"
        "Donna Feaster prepares to administer a flu shot."
    )
    fixed, n_rep = repair_unclosed_tables_before_next_block(doc)
    assert n_rep == 1
    assert not has_unclosed_table_html(fixed)
    assert "<td>140.</td></tr></table>\n\nDonna Feaster" in fixed


def test_newspaper_eof_mid_tag() -> None:
    doc = "<table><tr><td>A</td><td>B</td></tr><"
    fixed, n_rep = repair_unclosed_tables_before_next_block(doc)
    assert n_rep == 1
    assert fixed == "<table><tr><td>A</td><td>B</td></tr></table>"
    assert not has_unclosed_table_html(fixed)


def test_multiparagraph_unclosed_table_and_w3c_tbody_repair() -> None:
    doc = (
        "<table><tbody><tr><td>Row 1</td></tr>\n\n"
        "<tr><td>Row 2</td><td>99.5</\n\n"
        "Subsequent paragraph."
    )
    fixed, n_rep = repair_unclosed_tables_before_next_block(doc)
    assert n_rep == 1
    assert not has_unclosed_table_html(fixed)
    assert "<tr><td>Row 1</td></tr>\n\n<tr><td>Row 2</td><td>99.5</td></tr></tbody></table>\n\nSubsequent paragraph." in fixed
    assert repair_unclosed_tables_before_next_block(fixed) == (fixed, 0)


def test_p1_1_fragment_stack_scan_finds_actual_unclosed_table() -> None:
    """repair_unclosed_table_html_fragment must locate the unclosed table via stack, not max(open)."""
    frag = (
        "<table><tr><td>Mybly Inc</td><td>5.50</\n\n"
        "MARKET ROUNDUP\n\n"
        "<table border=1><tr><td>FUTURES</td><td>AUG</td></tr></table>"
    )
    fixed, did = repair_unclosed_table_html_fragment(frag)
    assert did is True
    assert not has_unclosed_table_html(fixed)
    assert fixed.endswith("</td></tr></table>")
    assert repair_unclosed_table_html_fragment(fixed) == (fixed, False)


def test_p1_2_balanced_multiparagraph_table_preserved_with_later_unclosed_table() -> None:
    """Already-balanced multi-paragraph tables must stay byte-identical even with a later unclosed table."""
    balanced_tbl = "<table><tr><td>Para 1\n\nPara 2</td></tr></table>"
    doc = f"{balanced_tbl}\n\n<table><tr><td>Broken"
    fixed, n_rep = repair_unclosed_tables_before_next_block(doc)
    assert n_rep == 1
    assert not has_unclosed_table_html(fixed)
    assert fixed == f"{balanced_tbl}\n\n<table><tr><td>Broken</td></tr></table>"
    assert repair_unclosed_tables_before_next_block(fixed) == (fixed, 0)


def test_p1_2_nested_unclosed_tables_w3c_tags_and_strict_idempotence() -> None:
    """Nested unclosed tables & W3C tbody/thead/tfoot/caption/colgroup close ALL levels LIFO and are idempotent."""
    nested = (
        "<table><tbody><tr><td>Outer"
        "<table><thead><tr><th>Inner\n\n"
        "Prose after nested."
    )
    fixed_nested, n_rep = repair_unclosed_tables_before_next_block(nested)
    assert n_rep == 1
    assert not has_unclosed_table_html(fixed_nested)
    assert (
        "<th>Inner</th></tr></thead></table></td></tr></tbody></table>\n\nProse after nested."
        in fixed_nested
    )
    assert repair_unclosed_tables_before_next_block(fixed_nested) == (fixed_nested, 0)

    # Multi-paragraph nested unclosed tables
    nested_mp = (
        "<table><tr><td>Outer<table><tr><td>Row 1</td></tr>\n\n"
        "<tr><td>Row 2\n\n"
        "After."
    )
    fixed_mp, n_mp = repair_unclosed_tables_before_next_block(nested_mp)
    assert n_mp == 1
    assert not has_unclosed_table_html(fixed_mp)
    assert fixed_mp.endswith("<td>Row 2</td></tr></table></td></tr></table>\n\nAfter.")
    assert repair_unclosed_tables_before_next_block(fixed_mp) == (fixed_mp, 0)

    # W3C tfoot, caption, colgroup closure
    tfoot_doc = "<table><tfoot><tr><td>Total\n\nFooter prose"
    fixed_tf, _ = repair_unclosed_tables_before_next_block(tfoot_doc)
    assert fixed_tf == "<table><tfoot><tr><td>Total</td></tr></tfoot></table>\n\nFooter prose"

    cap_doc = "<table><caption>Truncated cap\n\nNext"
    fixed_cap, _ = repair_unclosed_tables_before_next_block(cap_doc)
    assert fixed_cap == "<table><caption>Truncated cap</caption></table>\n\nNext"

    cg_doc = "<table><colgroup><col>\n\nNext"
    fixed_cg, _ = repair_unclosed_tables_before_next_block(cg_doc)
    assert fixed_cg == "<table><colgroup><col></colgroup></table>\n\nNext"


def test_p1_2_caption_continuation_stays_inside_table() -> None:
    """A <caption> following blank line inside <table> must remain inside that table."""
    doc = "<table>\n\n<caption>Financial Highlights</caption>\n\n<tr><td>Rev</td><td>100\n\nOutro"
    fixed, n_rep = repair_unclosed_tables_before_next_block(doc)
    assert n_rep == 1
    assert not has_unclosed_table_html(fixed)
    assert (
        fixed
        == "<table>\n\n<caption>Financial Highlights</caption>\n\n<tr><td>Rev</td><td>100</td></tr></table>\n\nOutro"
    )
    assert repair_unclosed_tables_before_next_block(fixed) == (fixed, 0)


def test_p1_2_tail_tag_strip_handles_attrs_and_preserves_math() -> None:
    """Cut HTML tag attributes (<td colspan="2) are stripped while math ($n<M) is NEVER stripped."""
    attr_cut = '<table><tr><td>Header</td></tr><tr><td>Val</td><td colspan="2\n\nProse'
    fixed_attr, n_attr = repair_unclosed_tables_before_next_block(attr_cut)
    assert n_attr == 1
    assert fixed_attr == "<table><tr><td>Header</td></tr><tr><td>Val</td></tr></table>\n\nProse"

    math_doc = "<table><tr><td>$n<M\n\nProse"
    fixed_math, n_math = repair_unclosed_tables_before_next_block(math_doc)
    assert n_math == 1
    assert fixed_math == "<table><tr><td>$n<M</td></tr></table>\n\nProse"

    math_var = "<table><tr><td>x<a\n\nProse"
    fixed_var, _ = repair_unclosed_tables_before_next_block(math_var)
    assert fixed_var == "<table><tr><td>x<a</td></tr></table>\n\nProse"


def test_p1_1_cluster_does_not_swallow_trailing_prose_or_second_table() -> None:
    """Multi-block clusters with unclosed table + prose/second table must close Table 1 before prose."""
    img = Image.new("RGB", (1000, 1400), (255, 255, 255))
    blocks: list[PPDocLayoutV4Block] = []
    for i in range(6):
        y0, y1 = 50.0 + i * 200.0, 210.0 + i * 200.0
        blocks.append(
            PPDocLayoutV4Block(
                category="table" if i == 0 else "text",
                label="table" if i == 0 else "text",
                confidence=0.92,
                polygon=((40.0, y0), (460.0, y0), (460.0, y1), (40.0, y1)),
                reading_order_rank=i,
            )
        )
    for i in range(6):
        y0, y1 = 50.0 + i * 200.0, 210.0 + i * 200.0
        blocks.append(
            PPDocLayoutV4Block(
                category="table" if i == 0 else "text",
                label="table" if i == 0 else "text",
                confidence=0.92,
                polygon=((540.0, y0), (960.0, y0), (960.0, y1), (540.0, y1)),
                reading_order_rank=6 + i,
            )
        )
    layout = LayoutPageResult(blocks=blocks, image_width=1000, image_height=1400)

    cluster_outputs = [
        (
            "<table><tr><td>Nvidia Corporation</td><td>140.\n\n"
            "Donna Feaster prepares to administer a flu shot."
        ),
        (
            "<table><tr><td>Mybly Inc</td><td>5.50</\n\n"
            "MARKET ROUNDUP\n\n"
            "<table border=1><tr><td>FUTURES</td><td>AUG</td></tr></table>"
        ),
    ]
    idx = 0

    async def _multiblock_cluster_vlm(_im: Image.Image, _prompt: str, _max_tokens: int) -> str:
        nonlocal idx
        out = cluster_outputs[min(idx, len(cluster_outputs) - 1)]
        idx += 1
        return out

    eng = AdaptiveHybrid1p5Engine(
        _multiblock_cluster_vlm,
        config=AdaptiveHybridConfig(
            layout_backend="uzhi_layout_v31",
            loop_dense_min_blocks=8,
            enable_p1_universal_retry=False,
        ),
    )
    events: list[dict[str, object]] = []
    out_md, _ = asyncio.run(
        eng._run_p1_loop(img, "<table><tr><td>Trunc", layout, events, finish_reason="length")
    )
    assert not has_unclosed_table_html(out_md)
    assert "<td>140.</td></tr></table>\n\nDonna Feaster prepares to administer a flu shot." in out_md
    assert (
        "<td>5.50</td></tr></table>\n\nMARKET ROUNDUP\n\n"
        "<table border=1><tr><td>FUTURES</td><td>AUG</td></tr></table>"
    ) in out_md
    img.close()


def test_p1_loop_d2ro_clusters_and_fallback_close_unclosed_table() -> None:
    """Verify _run_p1_loop closes truncated cluster tables before joining siblings and on fallback exit."""
    img = Image.new("RGB", (1000, 1400), (255, 255, 255))
    # Build two spatially distinct multi-block columns so build_d2ro_reading_clusters produces >=2 clusters
    blocks: list[PPDocLayoutV4Block] = []
    for i in range(6):
        y0, y1 = 50.0 + i * 200.0, 210.0 + i * 200.0
        blocks.append(
            PPDocLayoutV4Block(
                category="table" if i == 0 else "text",
                label="table" if i == 0 else "text",
                confidence=0.92,
                polygon=((40.0, y0), (460.0, y0), (460.0, y1), (40.0, y1)),
                reading_order_rank=i,
            )
        )
    for i in range(6):
        y0, y1 = 50.0 + i * 200.0, 210.0 + i * 200.0
        blocks.append(
            PPDocLayoutV4Block(
                category="table" if i == 0 else "text",
                label="table" if i == 0 else "text",
                confidence=0.92,
                polygon=((540.0, y0), (960.0, y0), (960.0, y1), (540.0, y1)),
                reading_order_rank=6 + i,
            )
        )
    layout = LayoutPageResult(blocks=blocks, image_width=1000, image_height=1400)

    call_idx = 0

    async def _cluster_vlm(_im: Image.Image, _prompt: str, _max_tokens: int) -> str:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return "<table><tr><td>Mybly Inc</td><td>5.50</"
        return "MARKET ROUNDUP\n\n<table border=1><tr><td>FUTURES</td><td>AUG</td></tr></table>"

    eng = AdaptiveHybrid1p5Engine(
        _cluster_vlm,
        config=AdaptiveHybridConfig(
            layout_backend="uzhi_layout_v31",
            loop_dense_min_blocks=8,
            enable_p1_universal_retry=False,
        ),
    )
    events: list[dict[str, object]] = []
    out_md, n_calls = asyncio.run(
        eng._run_p1_loop(
            img,
            "<table><tr><td>Truncated",
            layout,
            events,
            finish_reason="length",
        )
    )
    assert n_calls >= 2
    assert not has_unclosed_table_html(out_md)
    assert "<td>5.50</td></tr></table>\n\nMARKET ROUNDUP" in out_md

    # Fallback exit when layout is absent and retry still fails to close the table
    async def _still_unclosed_vlm(_im: Image.Image, _prompt: str, _max_tokens: int) -> str:
        return "<table><tr><td>Still cut</"

    eng_fb = AdaptiveHybrid1p5Engine(
        _still_unclosed_vlm,
        config=AdaptiveHybridConfig(enable_p1_universal_retry=False),
    )
    fb_events: list[dict[str, object]] = []
    fb_md, _ = asyncio.run(
        eng_fb._run_p1_loop(
            img,
            "<table><tr><td>Row 1</td><td>12.3</\n\nTrailing prose.",
            None,
            fb_events,
            finish_reason="stop",
        )
    )
    assert not has_unclosed_table_html(fb_md)
    assert "<td>12.3</td></tr></table>\n\nTrailing prose." in fb_md
    assert any(ev.get("pillar") == "p1_unclosed_table_repair" for ev in fb_events)
    img.close()


def test_zero_fp_on_real_full1651_and_exact_real5_tp() -> None:
    base = pathlib.Path(
        "/data1/kidoc_bundle/runs/luma_layout_opt/world1_pillars_20261217/pillar3_luma_e2e_9755"
    )
    full_dir = (
        base
        / "eval/selfowned_v3116_3way040_v31_wiseft55_refv4_s1234_perclass_d2rov3_npu6/cold1/predictions"
    )
    if full_dir.exists():
        n_mod = sum(
            1
            for f in full_dir.glob("*.md")
            if repair_unclosed_tables_before_next_block(f.read_text(encoding="utf-8", errors="ignore"))[1] > 0
        )
        assert n_mod == 0

    real5_root = (
        base / "crossbench/selfowned_v3116_3way040_v31_wiseft55_refv4_s1234_perclass_real5_npu5/real5"
    )
    if real5_root.exists():
        hits = []
        for f in real5_root.rglob("*.md"):
            if "/predictions/" not in str(f):
                continue
            fixed, n_rep = repair_unclosed_tables_before_next_block(
                f.read_text(encoding="utf-8", errors="ignore")
            )
            if n_rep > 0:
                hits.append((f.name, not has_unclosed_table_html(fixed)))
        assert len(hits) == 1
        assert "Chicago Tribune" in hits[0][0]
        assert hits[0][1] is True
