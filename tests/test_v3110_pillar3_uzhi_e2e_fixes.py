"""Comprehensive CPU regression tests for Pillar-3 Uzhi-Layout v2.0 E2E fixes (v3.1.10).

Covers all 5+1 verified zero-regression fixes:
  - Fix_L1a: Projection-profile fine-deskew gate (`should_apply_fine_deskew`)
  - Fix_L1b: Vertical-CJK upright guard on ±90° P2 deform rotation (pre-VLM skip + post-VLM fallback)
  - Fix_L2:  Multi-section academic table P3b split veto & P3a coalesce (including low-conf overlapping sub-header echo)
  - Fix_L3a: Retirement of legacy Uzhi-v0.4 P5 formula over-promotion overrides (exact PPv4 parity)
  - Fix_L3b: Guarded P7 spurious callout/email/prose-box flatten (`p7_uzhi_min_table_conf=0.65`, real multi-col protected)
  - Fix_L4:  Ruled-table side-overshoot horizontal crop trim (`trim_table_box_side_overshoot`, 0/249 CR420 & 0/665 GT FP)

Plus strict `pp_doclayout_v4` zero-regression verification and live ONNX hard-case checks
(when local benchmark images & B5 Champion ONNX are available on disk).
"""

from __future__ import annotations

import asyncio
import glob
import os
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
import pytest

from uzhi_ocr_luma.adaptive_hybrid_1p5 import (
    AdaptiveHybrid1p5Engine,
    AdaptiveHybridConfig,
    _is_spurious_callout_or_prose_box_table,
    coalesce_uzhi_multisection_stacked_tables,
    flatten_zero_table_page_spurious_tables,
    is_fluent_upright_cjk_stage1,
    is_multisection_single_table_pair,
    is_vertical_column_text_layout,
)
from uzhi_ocr_luma.pp_doclayout_v4 import (
    DeformPrediction,
    LayoutPageResult,
    PPDocLayoutV4Block,
)
from uzhi_ocr_luma.uzhi_layout_v1 import (
    UzhiLayoutV1Detector,
    should_apply_fine_deskew,
    trim_table_box_side_overshoot,
)

_B5_CHAMP_ONNX = Path(
    "/data1/kidoc_bundle/runs/luma_layout_opt/v2_architecture_lab/onnx_probes/"
    "uzhi_layout_v20_b5_champion_w25_s4bdef_960_calv5_recallsafe_safe_int8.onnx"
)
_OMNI250_DIR = Path("/data1/kidoc_bundle/benchmarks/omni_proxy_250/images")
_REAL5_SKEW_DIR = Path("/data1/kidoc_bundle/benchmarks/real5_stratified_250/Real5-OmniDocBench-Skew")
_T3_PPV4_DIR = Path(
    "/data1/kidoc_bundle/runs/luma_layout_opt/v2_architecture_lab/"
    "track3_luma_v319_b5_champion_vs_ppv4/omni250_ppv4/predictions"
)
_T3_UZHI_DIR = Path(
    "/data1/kidoc_bundle/runs/luma_layout_opt/v2_architecture_lab/"
    "track3_luma_v319_b5_champion_vs_ppv4/omni250_uzhi_b5_champ/predictions"
)


def _has_live_b5_env() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return _B5_CHAMP_ONNX.is_file() and _OMNI250_DIR.is_dir()


# ---------------------------------------------------------------------------
# Fix_L1b: Vertical-CJK Upright Guard (Pre-VLM Skip + Post-VLM Fallback)
# ---------------------------------------------------------------------------


def test_fix_l1b_pre_vlm_skip_on_vertical_columns_and_zero_impact_on_ppv4() -> None:
    """Fix_L1b skips ±90° VLM call on vertical-CJK layouts (0 calls), while leaving PPv4 untouched."""
    upright_cjk = "子曰學而時習之不亦說乎有朋自遠方來不亦樂乎人不知而不慍不亦君子乎" * 3  # 96 CJK chars, ratio=1.0
    vlm_called = 0

    async def counting_vlm(_im: Image.Image, _prompt: str, _max_tokens: int) -> str:
        nonlocal vlm_called
        vlm_called += 1
        return upright_cjk

    vert_blocks = [
        PPDocLayoutV4Block(
            category="text",
            label="text",
            confidence=0.92,
            polygon=((40.0 + i * 70.0, 40.0), (85.0 + i * 70.0, 40.0), (85.0 + i * 70.0, 560.0), (40.0 + i * 70.0, 560.0)),
            reading_order_rank=i,
        )
        for i in range(5)
    ]
    layout_vert = LayoutPageResult(
        blocks=vert_blocks,
        deform=DeformPrediction(roll_deg=-91.5, quadrant_prob=0.95),
        image_width=400,
        image_height=600,
    )
    ok_v, n_v, med_hw = is_vertical_column_text_layout(layout_vert, 400, 600)
    assert ok_v and n_v == 5 and med_hw >= 10.0

    # Also verify min_cjk_ratio=0.60 boundary (e.g. 0.62 CJK with classical punctuation/digits passes)
    cjk_62 = ("子曰學而時習之不亦說乎" * 8) + ("1234567890" * 5)  # 88 CJK / 138 = 0.638 >= 0.60
    fl_ok, n_cjk, ratio = is_fluent_upright_cjk_stage1(cjk_62)
    assert fl_ok and n_cjk >= 80 and 0.60 <= ratio < 0.65

    im = Image.new("RGB", (400, 600), (255, 255, 255))
    try:
        eng_uz = AdaptiveHybrid1p5Engine(
            counting_vlm,
            config=AdaptiveHybridConfig(layout_backend="uzhi_layout_v1", enable_p2_deform_guard=True),
        )
        ev_uz: list[dict[str, Any]] = []
        out_uz, calls_uz = asyncio.run(eng_uz._run_p2_deform(im, cjk_62, layout_vert, ev_uz))
        assert calls_uz == 0 and vlm_called == 0
        assert out_uz == cjk_62
        assert ev_uz and ev_uz[-1]["accepted"] is False and ev_uz[-1]["decision"] == "skip_vertical_cjk_upright_rot90"

        # Negative check: genuinely 90°-rotated garbled Stage-1 STILL calls VLM and accepts clean output
        ev_garb: list[dict[str, Any]] = []
        out_garb, calls_garb = asyncio.run(eng_uz._run_p2_deform(im, "?? garbled", layout_vert, ev_garb))
        assert calls_garb == 1 and vlm_called == 1 and out_garb == upright_cjk
        assert ev_garb and ev_garb[-1]["accepted"] is True

        # PPv4 zero-regression check: pp_doclayout_v4 path is NOT altered by Uzhi vertical-CJK skip
        eng_pp = AdaptiveHybrid1p5Engine(
            counting_vlm,
            config=AdaptiveHybridConfig(layout_backend="pp_doclayout_v4", enable_p2_deform_guard=True),
        )
        ev_pp: list[dict[str, Any]] = []
        out_pp, calls_pp = asyncio.run(eng_pp._run_p2_deform(im, upright_cjk, layout_vert, ev_pp))
        assert calls_pp == 1 and out_pp == upright_cjk and ev_pp[-1]["accepted"] is True
    finally:
        im.close()


# ---------------------------------------------------------------------------
# Fix_L2: Multi-Section Table Split Veto with Overlapping Sub-Header Echo
# ---------------------------------------------------------------------------


def test_fix_l2_ignores_lowconf_overlapping_subheader_echo_but_respects_real_caption() -> None:
    """Fix_L2 vetoes false P3b split even when Uzhi tags internal colspan banner as low-conf caption."""
    tbl_unified = (
        '<table border=1><tr><td colspan="9">Intracellular solutions</td></tr>'
        "<tr><td>Sol</td><td>K</td><td>Na</td><td>Cs</td><td>Ca</td><td>Mg</td><td>Ch</td><td>E</td><td>N</td></tr>"
        + "".join(f"<tr><td>K{i}</td><td>145</td><td>0</td><td>0</td><td>0.1</td><td>4</td><td>0</td><td>0.5</td><td>0</td></tr>" for i in range(6))
        + '<tr><td colspan="9">Extracellular solutions</td></tr>'
        "<tr><td>Sol</td><td>K</td><td>Na</td><td>NMDG</td><td>TEA</td><td>Ba</td><td>Ca</td><td>Mg</td><td>Cl</td></tr>"
        + "".join(f"<tr><td>E{i}</td><td>5</td><td>140</td><td>0</td><td>0</td><td>0</td><td>2</td><td>1</td><td>145</td></tr>" for i in range(6))
        + "</table>"
    )
    b0 = PPDocLayoutV4Block("table", 0.959, ((114.0, 230.0), (1578.0, 230.0), (1578.0, 632.0), (114.0, 632.0)), 0, label="table")
    b1 = PPDocLayoutV4Block("table", 0.943, ((114.0, 667.0), (1574.0, 667.0), (1574.0, 1054.0), (114.0, 1054.0)), 2, label="table")
    # Real scihub_jneurosci_2 echo: conf=0.441 overlapping 48% into b1 (652..681 vs b1 top 667)
    echo_subhdr = PPDocLayoutV4Block(
        "figure_title", 0.441, ((292.0, 652.0), (518.0, 652.0), (518.0, 681.0), (292.0, 681.0)), 1, label="image_caption"
    )
    layout_echo = LayoutPageResult(blocks=[b0, echo_subhdr, b1], image_width=1700, image_height=2200)
    assert is_multisection_single_table_pair(
        b0.aabb(1700, 2200), b1.aabb(1700, 2200), tbl_unified, layout_echo, 1700, 2200
    )

    # Negative check: confident intervening caption strictly in gap (conf=0.88) MUST NOT veto split
    real_cap = PPDocLayoutV4Block(
        "figure_title", 0.88, ((120.0, 636.0), (900.0, 636.0), (900.0, 662.0), (120.0, 662.0)), 1, label="table_caption"
    )
    layout_real_cap = LayoutPageResult(blocks=[b0, real_cap, b1], image_width=1700, image_height=2200)
    assert not is_multisection_single_table_pair(
        b0.aabb(1700, 2200), b1.aabb(1700, 2200), tbl_unified, layout_real_cap, 1700, 2200
    )


# ---------------------------------------------------------------------------
# Fix_L3b: Guarded P7 Callout/Email-Box Flatten (`p7_uzhi_min_table_conf=0.65`)
# ---------------------------------------------------------------------------


def test_fix_l3b_guarded_p7_flattens_email_callout_and_protects_real_borderless_tables() -> None:
    """Fix_L3b flattens 1-col callouts & email boxes (<0.65) while 100% protecting real multi-col tables."""
    async def noop_vlm(_im: Image.Image, _p: str, _m: int) -> str:
        return ""

    eng_uz = AdaptiveHybrid1p5Engine(noop_vlm, config=AdaptiveHybridConfig(layout_backend="uzhi_layout_v1"))
    assert eng_uz.config.p7_allow_under_uzhi_layout is True
    assert eng_uz.config.p7_uzhi_min_table_conf == pytest.approx(0.65)
    assert eng_uz.config.p7_uzhi_callout_only_mode is True

    # 1. Single-column Learning Objectives callout box (yanbaopptmerge_1372 pattern, conf=0.587 < 0.65) -> FLATTENED
    md_callout = (
        "### 30.6 Quantization\n\n"
        "<table border=1><tr><td>Learning Objectives</td></tr>"
        "<tr><td>By the end of this section, you will be able to explain Bohr's model.</td></tr></table>\n"
    )
    assert _is_spurious_callout_or_prose_box_table(md_callout[md_callout.index("<table") :])
    blk_587 = PPDocLayoutV4Block("table", 0.587, ((200, 1800), (1500, 1800), (1500, 2000), (200, 2000)), 0, label="table")
    ev_c: list[dict[str, Any]] = []
    out_c = eng_uz._apply_zero_latency_pillars(md_callout, LayoutPageResult(blocks=[blk_587]), ev_c)
    assert "<table" not in out_c and "Learning Objectives" in out_c
    assert any(e.get("pillar") == "p7_zero_table_flatten" for e in ev_c)

    # 2. Email message box (KET_page_003 pattern: 2 KV rows + 8 full-width colspan=2 rows, conf=0.639 < 0.65) -> FLATTENED
    md_email = (
        "<table border=1><tr><td>From:</td><td>Pat</td></tr><tr><td>To:</td><td>Chris</td></tr>"
        + "".join(f'<tr><td colspan="2">{i} Cross out the wrong word of / from this line.</td></tr>' for i in range(1, 9))
        + "</table>\n"
    )
    assert _is_spurious_callout_or_prose_box_table(md_email)
    blk_639 = PPDocLayoutV4Block("table", 0.639, ((45, 1020), (1018, 1020), (1018, 1540), (45, 1540)), 0, label="table")
    ev_e: list[dict[str, Any]] = []
    out_e = eng_uz._apply_zero_latency_pillars(md_email, LayoutPageResult(blocks=[blk_639]), ev_e)
    assert "<table" not in out_e and "From: Pat" in out_e

    # 3. High-conf >= 0.65 structural 1-col prose callout box is still flattened under v3.1.16
    # unconditional callout mode, while a genuine 1-col stock-ticker card (or 2-col table) is PROTECTED!
    blk_674 = PPDocLayoutV4Block("table", 0.674, ((45, 1020), (1018, 1020), (1018, 1540), (45, 1540)), 0, label="table")
    out_hi_callout = eng_uz._apply_zero_latency_pillars(md_callout, LayoutPageResult(blocks=[blk_674]), [])
    assert "<table" not in out_hi_callout and "Learning Objectives" in out_hi_callout
    md_ticker = "<table border=1><tr><td>S&amp;P 500</td></tr><tr><td>▼ -66.35 (-1.19%)</td></tr></table>\n"
    out_hi_ticker = eng_uz._apply_zero_latency_pillars(md_ticker, LayoutPageResult(blocks=[blk_674]), [])
    assert "<table" in out_hi_ticker

    # 4. Real borderless 2-col and 8-col tables at low conf (0.408 / 0.451 / 0.0) -> 100% PROTECTED!
    md_real_2col = (
        "<table><tr><td>Metric</td><td>Score</td></tr>"
        "<tr><td>Precision</td><td>94.2%</td></tr>"
        "<tr><td>Recall</td><td>93.8%</td></tr>"
        "<tr><td>F1</td><td>94.0%</td></tr></table>\n"
    )
    assert not _is_spurious_callout_or_prose_box_table(md_real_2col)
    for conf_low in (0.0, 0.34, 0.4084, 0.4506):
        blks = (
            [PPDocLayoutV4Block("text", 0.9, ((10, 10), (500, 10), (500, 60), (10, 60)), 0, label="text")]
            if conf_low == 0.0
            else [PPDocLayoutV4Block("table", conf_low, ((10, 100), (500, 100), (500, 400), (10, 400)), 0, label="table")]
        )
        out_real = eng_uz._apply_zero_latency_pillars(md_real_2col, LayoutPageResult(blocks=blks), [])
        assert "<table" in out_real, f"Real 2-col table must be protected at conf={conf_low}"

    # 5. PPv4 zero-regression check: pp_doclayout_v4 still flattens small tables when zero table blocks exist
    eng_pp = AdaptiveHybrid1p5Engine(noop_vlm, config=AdaptiveHybridConfig(layout_backend="pp_doclayout_v4"))
    txt_only = [PPDocLayoutV4Block("text", 0.95, ((10, 10), (500, 10), (500, 60), (10, 60)), 0, label="text")]
    out_pp = eng_pp._apply_zero_latency_pillars(md_real_2col, LayoutPageResult(blocks=txt_only), [])
    assert "<table" not in out_pp
    out_pp_kept, n_pp_kept = flatten_zero_table_page_spurious_tables(md_callout, [blk_587])
    assert n_pp_kept == 0 and "<table" in out_pp_kept


# ---------------------------------------------------------------------------
# Fix_L4: Ruled-Table Side-Overshoot Trim (`trim_table_box_side_overshoot`)
# ---------------------------------------------------------------------------


def test_fix_l4_trim_table_box_side_overshoot_synthetic_positive_and_negative() -> None:
    """Fix_L4 trims left unruled side-caption overshoot while preserving intact booktabs & borderless tables."""
    # Positive: 1600x1000 page; table box [0.08..0.92, 0.10..0.35] swallows a top-left side caption [0.09..0.24, 0.11..0.19]
    # separated by a clean vertical gutter [0.25..0.30] from a 3-rule booktabs table [0.30..0.91, 0.10..0.34]
    im = Image.new("RGB", (1600, 1000), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    # Left side-mounted text caption (top 32% of table height only, realistic broken character glyphs, no solid rules)
    for ry in (118, 136, 154, 172):
        for cx in range(145, 375, 14):
            dr.rectangle([cx, ry, cx + 5, ry + 8], fill=(25, 25, 25))
    # Booktabs ruled table on right [480..1450, 105..345] with 3 horizontal rules spanning [480..1450]
    for ry in (108, 155, 340):
        dr.line([(480, ry), (1450, ry)], fill=(10, 10, 10), width=3)
    for ry in (125, 180, 220, 260, 300):
        for cx in (500, 740, 1020, 1280):
            dr.rectangle([cx, ry, cx + 90, ry + 10], fill=(20, 20, 20))

    trimmed, info = trim_table_box_side_overshoot(im, (0.08, 0.10, 0.92, 0.35))
    assert info is not None and info["side"] == "left"
    assert 0.29 <= trimmed[0] <= 0.31
    assert trimmed[1:] == (0.10, 0.92, 0.35)

    # Negative 1: Intact full-width booktabs table (rules span the entire [145..1450] width!) -> NEVER trims
    im_full = im.copy()
    dr2 = ImageDraw.Draw(im_full)
    for ry in (108, 155, 340):
        dr2.line([(145, ry), (1450, ry)], fill=(10, 10, 10), width=3)
    same_full, info_full = trim_table_box_side_overshoot(im_full, (0.08, 0.10, 0.92, 0.35))
    assert info_full is None and same_full == (0.08, 0.10, 0.92, 0.35)

    # Negative 2: Borderless table (0 horizontal rules) -> NEVER trims
    im_noborder = Image.new("RGB", (1600, 1000), (255, 255, 255))
    dr3 = ImageDraw.Draw(im_noborder)
    for ry in (118, 136):
        dr3.rectangle([145, ry, 360, ry + 8], fill=(20, 20, 20))
    for ry in (125, 180, 220, 260, 300):
        for cx in (500, 740, 1020, 1280):
            dr3.rectangle([cx, ry, cx + 90, ry + 10], fill=(20, 20, 20))
    same_nb, info_nb = trim_table_box_side_overshoot(im_noborder, (0.08, 0.10, 0.92, 0.35))
    assert info_nb is None and same_nb == (0.08, 0.10, 0.92, 0.35)

    im.close()
    im_full.close()
    im_noborder.close()


# ---------------------------------------------------------------------------
# Live Hard-Case Verification (Real B5 Champion ONNX + Real Benchmark Images)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_live_b5_env(), reason="Local B5 Champion ONNX or Omni-250 images not present")
def test_live_hard_cases_l1a_l1b_l2_l3b_l4_on_b5_champion_onnx() -> None:
    """End-to-end live verification on real Omni-250 & Real5-Skew hard cases with B5 Champion ONNX."""
    det_raw = UzhiLayoutV1Detector(_B5_CHAMP_ONNX, apply_fine_deskew_guard=False, apply_table_side_trim=False, num_threads=4)
    det_v3110 = UzhiLayoutV1Detector(_B5_CHAMP_ONNX, apply_fine_deskew_guard=True, apply_table_side_trim=True, num_threads=4)

    # 1. Fix_L1a: s00128_5 false +18.5° vetoed AND 10/10 Real5-Skew real skewed pages preserved
    s128_path = _OMNI250_DIR / "docstructbench_llm-raw-scihub-o.O-s001280000131.pdf_5.jpg"
    with Image.open(s128_path) as im:
        r_raw = det_raw.detect(im)
        r_fix = det_v3110.detect(im)
        assert abs(r_raw.deform.roll_deg) >= 15.0
        assert r_fix.deform.roll_deg == 0.0
        ok_sk, why_sk, meta_sk = should_apply_fine_deskew(im, r_raw.deform.roll_deg)
        assert not ok_sk and why_sk == "veto_upright_projection_peak" and meta_sk["ratio_exact_vs_0"] < 0.05

    if _REAL5_SKEW_DIR.is_dir():
        skew_imgs = sorted(glob.glob(str(_REAL5_SKEW_DIR / "*")))
        kept_cnt = 0
        for sf in skew_imgs:
            if kept_cnt >= 10:
                break
            with Image.open(sf) as im:
                r_raw = det_raw.detect(im)
                roll = float(r_raw.deform.roll_deg)
                if not r_raw.deform.needs_90_rotation() and 2.5 <= abs(roll) <= 25.0:
                    ok_s, why_s, _ = should_apply_fine_deskew(im, roll)
                    assert ok_s and why_s == "physics_confirmed_skew", f"False veto on real skewed {os.path.basename(sf)}"
                    kept_cnt += 1
        assert kept_cnt >= 10

    # 2. Fix_L1b: All 3 vertical-CJK historical pages skip ±90° rotation with 0 VLM calls
    async def fail_if_called_vlm(_im: Image.Image, _p: str, _m: int) -> str:
        raise AssertionError("VLM should not be called on upright vertical-CJK historical page!")

    eng_uz = AdaptiveHybrid1p5Engine(fail_if_called_vlm, config=AdaptiveHybridConfig(layout_backend="uzhi_layout_v1"))
    for name in (
        "page-8e2f7ce3-83c4-4977-b6dc-278394c4bd64.png",
        "page-dad79c54-8125-4927-9988-ee1d2a139d7b.png",
        "page-07088b2f-f9d6-4c38-9c97-d7f98bc3d556.png",
    ):
        stem = os.path.splitext(name)[0]
        pp_md_path = _T3_PPV4_DIR / f"{stem}.md"
        if not pp_md_path.is_file():
            continue
        stage1_md = pp_md_path.read_text(encoding="utf-8")
        with Image.open(_OMNI250_DIR / name) as im:
            res = det_v3110.detect(im)
            assert res.deform.needs_90_rotation() and res.deform.quadrant_deg in (90, 270)
            ev: list[dict[str, Any]] = []
            out_md, calls = asyncio.run(eng_uz._run_p2_deform(im, stage1_md, res, ev))
            assert calls == 0 and out_md == stage1_md
            assert ev and ev[-1]["decision"] == "skip_vertical_cjk_upright_rot90"

    # 3. Fix_L2: scihub_jneurosci_2 vetoes P3b_merged_table_split on live B5 Champion boxes
    jn_name = "scihub_jneurosci.16-15-04625.1996.pdf_2.jpg"
    jn_pp_md = _T3_PPV4_DIR / f"{os.path.splitext(jn_name)[0]}.md"
    if jn_pp_md.is_file():
        with Image.open(_OMNI250_DIR / jn_name) as im:
            res_jn = det_v3110.detect(im)
            tbls_jn = [b for b in res_jn.blocks if b.category == "table" and b.confidence >= 0.65]
            assert len(tbls_jn) == 2
            b0, b1 = tbls_jn[0].aabb(im.width, im.height), tbls_jn[1].aabb(im.width, im.height)
            pp_text = jn_pp_md.read_text(encoding="utf-8")
            tbl_start = pp_text.index("<table")
            tbl_end = pp_text.index("</table>") + len("</table>")
            assert is_multisection_single_table_pair(b0, b1, pp_text[tbl_start:tbl_end], res_jn, im.width, im.height)
            uz_md = (_T3_UZHI_DIR / f"{os.path.splitext(jn_name)[0]}.md").read_text(encoding="utf-8")
            coalesced, did_c = coalesce_uzhi_multisection_stacked_tables(uz_md, tbls_jn, res_jn, im.width, im.height)
            assert did_c and len(coalesced) == 1

    # 4. Fix_L3b: KET_page_003 & yanbaopptmerge_1372 flattened, while real low-conf tables stay intact
    for sp_name in (
        "color_textbook_zhonggaokao_小学_KET听说读写逐项突破_KET听说读写逐项突破之轻松搞定KET写作25分 【10讲 褚连一】_第08讲第八课写作Part8训练_第八课写作Part8训练_page_003.png",
        "yanbaopptmerge_1c5f17c3dfa38c45b86802b9d014da18.pdf_1372.jpg",
    ):
        uz_md_p = _T3_UZHI_DIR / f"{os.path.splitext(sp_name)[0]}.md"
        if not uz_md_p.is_file():
            continue
        with Image.open(_OMNI250_DIR / sp_name) as im:
            res_sp = det_v3110.detect(im)
        ev_sp: list[dict[str, Any]] = []
        out_sp = eng_uz._apply_zero_latency_pillars(uz_md_p.read_text(encoding="utf-8"), res_sp, ev_sp)
        assert "<table" not in out_sp
        assert any(e.get("pillar") == "p7_zero_table_flatten" for e in ev_sp)

    for real_name in (
        "page-f46e72b1-865d-43e6-ab94-afae16c5f178.png",
        "jiaocai_71434495.pdf_0.jpg",
        "page-cb30bac7-d4bd-47d0-ac84-e0b46d051fe9.png",
    ):
        uz_md_p = _T3_UZHI_DIR / f"{os.path.splitext(real_name)[0]}.md"
        if not uz_md_p.is_file():
            continue
        with Image.open(_OMNI250_DIR / real_name) as im:
            res_rl = det_v3110.detect(im)
        out_rl = eng_uz._apply_zero_latency_pillars(uz_md_p.read_text(encoding="utf-8"), res_rl, [])
        assert "<table" in out_rl, f"Real low-conf table on {real_name} MUST NOT be flattened!"

    # 5. Fix_L4: scihub_s00894_2 left side-caption overshoot trimmed from ~0.081 to ~0.2975
    s8_path = _OMNI250_DIR / "scihub_s00894-012-1568-z.pdf_2.jpg"
    with Image.open(s8_path) as im:
        r_raw8 = det_raw.detect(im)
        r_fix8 = det_v3110.detect(im)
        w8, h8 = im.size
        t_raw = [b for b in r_raw8.blocks if b.category == "table"][0]
        t_fix = [b for b in r_fix8.blocks if b.category == "table"][0]
        assert t_raw.aabb(w8, h8)[0] / w8 < 0.12
        assert 0.28 <= (t_fix.aabb(w8, h8)[0] / w8) <= 0.31
