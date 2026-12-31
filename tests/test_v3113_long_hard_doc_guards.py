"""Comprehensive unit, integration & adversarial tests for v3.1.13 long & hard document guards.

Covers all three strictly general, physics/structure-driven guards:
1. Seal-Occluded Table Recrop Protection (`seal_table_guard.py` + `adaptive_hybrid_1p5.py` + Stage-4B)
2. General Webpage / Portal Chrome Boilerplate Denoiser (`webpage_chrome_filter.py` + Engine/Client)
3. Unified Long-Page & Dense-Document Anti-Truncation Controller (`long_page_guard.py` + Engine)
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from uzhi_ocr_luma import (
    AdaptiveHybrid1p5Engine,
    AdaptiveHybridConfig,
    LayoutPageResult,
    PPDocLayoutV4Block,
    UzhiOCRLumaClient,
    UzhiOCRLumaConfig,
    assess_table_red_seal_risk,
    denoise_webpage_chrome,
    detect_output_truncation,
    evaluate_seal_table_numeric_integrity,
    plan_long_page_recovery,
    protect_seal_occluded_table_crop,
    run_v150_renderback_table_rescue,
)
from uzhi_ocr_luma.long_page_guard import MAX_SAFE_TOKENS


def _rect_block(
    category: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    confidence: float = 0.95,
    rank: int = 0,
) -> PPDocLayoutV4Block:
    return PPDocLayoutV4Block(
        category=category,
        confidence=confidence,
        polygon=((x1, y1), (x2, y1), (x2, y2), (x1, y2)),
        reading_order_rank=rank,
    )


def _red_ratio(img: Image.Image) -> float:
    arr = np.asarray(img.convert("RGB"), dtype=np.int16)
    return float(np.mean((arr[..., 0] - np.maximum(arr[..., 1], arr[..., 2])) > 30))


def _make_synthetic_table_with_seal(
    *,
    width: int = 900,
    height: int = 700,
    with_interior_seal: bool = True,
) -> Image.Image:
    im = Image.new("RGB", (width, height), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    for r in range(11):
        y = 40 + r * 60
        dr.line([(30, y), (width - 30, y)], fill=(25, 25, 25), width=2)
    for c in range(5):
        x = 30 + c * ((width - 60) // 4)
        dr.line([(x, 40), (x, 640)], fill=(25, 25, 25), width=2)
    for r in range(10):
        y = 58 + r * 60
        for c in range(4):
            x = 48 + c * ((width - 60) // 4)
            dr.rectangle([x, y, x + 90, y + 14], fill=(22, 22, 22))
    if not with_interior_seal:
        return im

    arr = np.asarray(im, dtype=np.float32)
    yy, xx = np.ogrid[:height, :width]
    cx, cy = int(width * 0.68), int(height * 0.48)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    ang = np.arctan2(yy - cy, xx - cx)
    ring = ((dist >= 82) & (dist <= 95)) | (dist <= 24)
    spokes = (dist >= 46) & (dist <= 76) & (np.sin(ang * 16) > 0.25)
    mask = ring | spokes
    arr[mask, 0] = np.where(arr[mask, 0] > 180, 234.0, 172.0)
    arr[mask, 1] = np.where(arr[mask, 1] > 180, 52.0, 38.0)
    arr[mask, 2] = np.where(arr[mask, 2] > 180, 52.0, 38.0)
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")


def _make_red_header_on_white_doc(*, width: int = 900, height: int = 700) -> Image.Image:
    """Synthetic official document with red letterhead + red divider strictly in top margin (<12%)."""
    im = Image.new("RGB", (width, height), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    # Red letterhead text strokes strictly in top 10% (y=18..64) + red rule at y=74
    for i in range(8):
        x0 = 150 + i * 76
        dr.rectangle([x0, 20, x0 + 46, 56], outline=(215, 28, 28), width=4)
        dr.line([(x0 + 8, 38), (x0 + 38, 38)], fill=(215, 28, 28), width=3)
    dr.line([(40, 72), (width - 40, 72)], fill=(215, 28, 28), width=4)
    # Crisp black table below top margin
    for r in range(8):
        y = 140 + r * 62
        dr.line([(40, y), (width - 40, y)], fill=(24, 24, 24), width=2)
    for c in range(4):
        x = 40 + c * ((width - 80) // 3)
        dr.line([(x, 140), (x, 574)], fill=(24, 24, 24), width=2)
    return im


def _make_solid_red_header_table(*, width: int = 900, height: int = 600) -> Image.Image:
    im = Image.new("RGB", (width, height), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    dr.rectangle([20, 20, width - 20, 78], fill=(196, 30, 30))
    for r in range(6):
        y = 110 + r * 70
        dr.line([(20, y), (width - 20, y)], fill=(30, 30, 30), width=2)
    return im


class _StaticLayoutDetector:
    def __init__(self, layout: LayoutPageResult) -> None:
        self.layout = layout

    def detect(self, _image: Image.Image, *, conf_threshold: float = 0.30) -> LayoutPageResult:
        return self.layout


# ---------------------------------------------------------------------------
# 0. Config Defaults & Env Wiring Across All Profiles
# ---------------------------------------------------------------------------


def test_v3113_config_defaults_and_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "UZHI_OCR_LUMA_ENABLE_SEAL_TABLE_GUARD",
        "UZHI_OCR_LUMA_ENABLE_CHROME_DENOISE",
        "UZHI_OCR_LUMA_ENABLE_LONG_PAGE_GUARD",
    ):
        monkeypatch.delenv(var, raising=False)

    for prof in ("standard", "production_1p5", "lean_fast", "high_precision_table"):
        cfg = UzhiOCRLumaConfig(serve_profile=prof)
        assert cfg.enable_seal_table_guard is True
        assert cfg.enable_chrome_denoise is False
        assert cfg.enable_long_page_guard is False

    hyb = AdaptiveHybridConfig()
    assert hyb.enable_seal_table_guard is True
    assert hyb.enable_chrome_denoise is False
    assert hyb.enable_long_page_guard is False

    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_SEAL_TABLE_GUARD", "false")
    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_CHROME_DENOISE", "true")
    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_LONG_PAGE_GUARD", "1")
    cfg_env = UzhiOCRLumaConfig(serve_profile="high_precision_table")
    assert cfg_env.enable_seal_table_guard is False
    assert cfg_env.enable_chrome_denoise is True
    assert cfg_env.enable_long_page_guard is True


# ---------------------------------------------------------------------------
# 1. Seal-Occluded Table Recrop Protection
# ---------------------------------------------------------------------------


def test_seal_table_guard_detects_interior_seal_and_rejects_red_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    stamped = _make_synthetic_table_with_seal(with_interior_seal=True)
    clean_tbl = _make_synthetic_table_with_seal(with_interior_seal=False)
    red_letterhead = _make_red_header_on_white_doc()
    solid_red_hdr = _make_solid_red_header_table()

    risk_seal = assess_table_red_seal_risk(stamped, seal_overlap=False)
    assert risk_seal.has_dense_interior_seal is True
    assert risk_seal.block_substrip_recrop is True
    assert risk_seal.top_margin_only is False
    assert risk_seal.reason == "dense_interior_red_seal"

    risk_clean = assess_table_red_seal_risk(clean_tbl, seal_overlap=False)
    assert risk_clean.has_dense_interior_seal is False
    assert risk_clean.block_substrip_recrop is False

    # Zero false triggers on red-header-on-white letterhead AND solid red table headers!
    risk_letterhead = assess_table_red_seal_risk(red_letterhead, seal_overlap=False)
    assert risk_letterhead.has_dense_interior_seal is False
    assert risk_letterhead.top_margin_only is True
    assert risk_letterhead.red_header_rejected is True
    assert risk_letterhead.block_substrip_recrop is False

    risk_solid = assess_table_red_seal_risk(solid_red_hdr, seal_overlap=False)
    assert risk_solid.has_dense_interior_seal is False
    assert risk_solid.red_header_rejected is True
    assert risk_solid.block_substrip_recrop is False

    # Border-preserving suppression cleans red ink while keeping black borders and blocking sub-strips
    protected = protect_seal_occluded_table_crop(stamped, pad_px=16)
    try:
        assert protected.suppressed is True
        assert protected.allow_substrip_recrop is False
        assert protected.padded_px == 16
        assert protected.image.size == (stamped.width + 32, stamped.height + 32)
        assert _red_ratio(protected.image) < 0.002
        # Dark horizontal table border line preserved inside padded crop
        arr_p = np.asarray(protected.image, dtype=np.float32)
        assert float(arr_p[16 + 40, 16 + 40 : 16 + 200].mean()) < 60.0
    finally:
        protected.image.close()

    # Pure-PIL fallback parity (np=None)
    import uzhi_ocr_luma.seal_table_guard as stg_mod

    monkeypatch.setattr(stg_mod, "np", None)
    assert stg_mod.assess_table_red_seal_risk(stamped, seal_overlap=False).has_dense_interior_seal is True
    assert stg_mod.assess_table_red_seal_risk(red_letterhead, seal_overlap=False).has_dense_interior_seal is False


def test_seal_table_numeric_integrity_veto_and_accept() -> None:
    pass1 = (
        "<table>"
        "<tr><th>科目</th><th>2025年</th><th>2024年</th></tr>"
        "<tr><td>货币资金</td><td>1,234,567.89</td><td>987,654.32</td></tr>"
        "<tr><td>应收账款</td><td>45,678.90</td><td>34,567.12</td></tr>"
        "<tr><td>营业收入</td><td>12.34</td><td>09:30</td></tr>"
        "</table>"
    )
    # 1. Malformed `:`-for-`.` corruption on thousands number -> VETO
    bad_colon_big = pass1.replace("1,234,567.89", "1,234,567:89")
    dec1 = evaluate_seal_table_numeric_integrity(pass1, bad_colon_big)
    assert dec1.accepted is False
    assert dec1.reason == "reject_seal_colon_decimal_corruption"

    # 2. Malformed `:`-for-`.` corruption on short decimal `12.34 -> 12:34` -> VETO
    bad_colon_short = pass1.replace("12.34", "12:34")
    dec2 = evaluate_seal_table_numeric_integrity(pass1, bad_colon_short)
    assert dec2.accepted is False
    assert dec2.reason == "reject_seal_colon_decimal_corruption"

    # 3. Dropped numeric tokens / empty numeric cells -> VETO
    bad_empty = pass1.replace("<td>1,234,567.89</td><td>987,654.32</td>", "<td></td><td></td>")
    dec3 = evaluate_seal_table_numeric_integrity(pass1, bad_empty)
    assert dec3.accepted is False
    assert dec3.reason in {"reject_seal_empty_numeric_cells", "reject_seal_numeric_token_loss"}

    # 4. Clean recrop preserving all numbers and legitimate timestamp `09:30` -> ACCEPT
    clean_recrop = pass1.replace("科目", "资产科目")
    dec4 = evaluate_seal_table_numeric_integrity(pass1, clean_recrop)
    assert dec4.accepted is True
    assert dec4.reason == "seal_numeric_integrity_ok"
    assert dec4.numeric_retention == 1.0


def test_seal_table_guard_stage4b_vetoes_corrupted_recrop_and_skips_substrip_chunks() -> None:
    page = _make_synthetic_table_with_seal(width=1200, height=1800, with_interior_seal=True)
    healthy_rows = "".join(
        f"<tr><td>项目{i}</td><td>{i},234,567.89</td><td>{i},111,222.33</td><td>({i})</td></tr>"
        for i in range(1, 31)
    )
    # Slightly ragged Stage-1 (last row missing 1 cell) so Bo4 Tier-1 broken-DOM rescue accepts the
    # structurally repaired candidate — exercising seal_table_guard's numeric-integrity veto directly!
    v1_html = (
        "<table><tr><th>项目</th><th>期末余额</th><th>期初余额</th><th>备注</th></tr>"
        + healthy_rows.replace("<td>(30)</td></tr>", "</tr>")
        + "</table>"
    )
    corrupted_recrop = (
        "<table><tr><th>项目</th><th>期末余额</th><th>期初余额</th><th>备注</th></tr>"
        + healthy_rows.replace("1,234,567.89", "1,234,567:89")
        + "</table>"
    )
    layout = LayoutPageResult(
        blocks=[
            _rect_block("table", 30, 40, 1170, 1740, confidence=0.96, rank=0),
            _rect_block("seal", 650, 700, 950, 1000, confidence=0.92, rank=1),
        ],
        image_width=1200,
        image_height=1800,
    )
    seen_red_ratios: list[float] = []

    async def _fake_vlm(im: Image.Image, _p: str, _mt: int, **_kw: Any) -> str:
        seen_red_ratios.append(_red_ratio(im))
        return corrupted_recrop

    def _fake_scorer(_crop: Image.Image, _v1: str, cands: list[str]) -> list[dict[str, Any]]:
        return [
            {
                "rb_available": True,
                "topo_available": True,
                "v1_rb": 0.42,
                "cand_rb": 0.85,
                "rb_delta": 0.43,
                "v1_topo": 0.40,
                "delta_topo": 0.35,
                "v1_hyb": 0.41,
                "v1_col_collapse": True,
                "cand_col_collapse": False,
                "cand_span_balance_ok": True,
                "v1_struct_factor": 1.0,
                "cand_struct_factor": 1.0,
            }
            for _ in cands
        ]

    events: list[dict[str, Any]] = []
    out_md, calls = asyncio.run(
        run_v150_renderback_table_rescue(
            page,
            v1_html,
            layout,
            _fake_vlm,
            events,
            table_visual_scorer=_fake_scorer,
            enable_compact_grid_recovery=False,
            enable_seal_table_guard=True,
        )
    )
    assert calls == 4  # Only Bo4 views ran; giant row-chunk sub-strips were suppressed!
    assert all(r < 0.002 for r in seen_red_ratios)  # ALL 4 views received red-seal suppression!
    assert "1,234,567.89" in out_md
    assert "1,234,567:89" not in out_md
    assert any(e.get("pillar") == "seal_table_guard" and e.get("reason") == "reject_seal_colon_decimal_corruption" for e in events)
    assert any(e.get("pillar") == "seal_table_guard" and e.get("action") == "skip_substrip_recrop" for e in events)
    assert not any(e.get("pillar") == "v149_giant_row_chunk" for e in events)


# ---------------------------------------------------------------------------
# 2. General Webpage / Portal Chrome Boilerplate Denoiser
# ---------------------------------------------------------------------------


def test_webpage_chrome_denoise_strips_portal_chrome_and_locks_financial_body() -> None:
    financial_table = (
        "<table><tr><th>指标</th><th>2025H1</th><th>2024H1</th></tr>"
        "<tr><td>营业收入（万元）</td><td>8,540.20</td><td>6,799.52</td></tr></table>"
    )
    formula = r"$$\text{同比增幅} = \frac{8540.20 - 6799.52}{6799.52} \times 100\%$$"
    webpage_md = "\n\n".join(
        [
            "登录 | 注册 | 简体中文 | 繁体 | English",
            "首页 | 资讯中心 | 信息披露 | 监管动态 | 投资者服务 | 关于我们",
            "当前位置：首页 > 信息披露 > 上市公司公告 > 临时公告",
            "- 最新公告\n- 定期报告\n- 临时公告\n- 发行上市\n- 投资者互动",
            "# 关于2025年半年度业绩预告的自愿性披露公告",
            "本公司及董事会全体成员保证公告内容真实、准确和完整。预计2025年半年度归母净利润为1,250.50万元至1,480.00万元，同比增长25.60%。",
            financial_table,
            formula,
            "字号：[大 中 小]  打印本页  分享到  收藏  关闭窗口  返回顶部",
            "网站地图 | 隐私政策 | 免责声明 | 联系我们 | 帮助中心",
            "Copyright © 2025 All Rights Reserved. 版权所有 京ICP备12345678号-1",
        ]
    )
    cleaned, diag = denoise_webpage_chrome(webpage_md)
    assert diag["changed"] is True
    assert diag["locks_verified"] is True
    assert diag["removed_count"] == 7
    assert len(diag["input_sha256"]) == 64 and len(diag["output_sha256"]) == 64
    assert diag["input_sha256"] != diag["output_sha256"]
    assert diag["preserved_tables"] == 1
    assert diag["preserved_formulas"] == 1

    # 100% financial prose, heading, table & formula preserved verbatim
    assert "# 关于2025年半年度业绩预告的自愿性披露公告" in cleaned
    assert "1,250.50万元" in cleaned
    assert financial_table in cleaned
    assert formula in cleaned

    # 100% peripheral chrome removed
    for noise in ("登录 | 注册", "资讯中心", "当前位置", "最新公告", "打印本页", "隐私政策", "京ICP备12345678号-1"):
        assert noise not in cleaned


def test_webpage_chrome_denoise_with_layout_blocks_removes_sidebar_and_keeps_body() -> None:
    blocks = [
        {"text": "Home | News | Disclosures | Investors | About", "bbox": [20, 10, 1180, 70], "page_width": 1200, "page_height": 1600},
        {"text": "# Quarterly Earnings Release", "bbox": [300, 140, 1140, 210], "page_width": 1200, "page_height": 1600},
        {"text": "Revenue rose 18.4% year-over-year to $42.50 million in Q2. Operating cash flow reached $12.10 million.", "bbox": [300, 230, 1140, 420], "page_width": 1200, "page_height": 1600},
        {"text": "Filings\nAnnual Reports\nPress Releases\nGovernance\nFAQ", "bbox": [20, 260, 240, 640], "page_width": 1200, "page_height": 1600},
        {"text": "Copyright © 2025 All Rights Reserved", "bbox": [40, 1510, 1160, 1580], "page_width": 1200, "page_height": 1600},
    ]
    md = "\n\n".join(b["text"] for b in blocks)
    cleaned, diag = denoise_webpage_chrome(md, blocks=blocks)
    assert diag["removed_count"] == 3
    reasons = {r["reason"] for r in diag["removed_blocks"]}
    assert reasons == {"peripheral_nav_bar", "peripheral_sidebar_links", "peripheral_ui_footer_chrome"}
    assert "Quarterly Earnings Release" in cleaned
    assert "$42.50 million" in cleaned
    assert "Annual Reports" not in cleaned


def test_webpage_chrome_denoise_zero_false_deletion_on_clean_docs() -> None:
    academic_md = "\n\n".join(
        [
            "# Unified Analysis of Sparse Linear Operators",
            "Alice Smith · Bob Jones · Carol Lee · Dave Wu",
            "Keywords: Optimization · Convergence · Regularization · Stability",
            "We consider bounded operators satisfying $x > y > z$ and prove global convergence.",
            "$$\\|Ax - b\\|_2^2 + \\lambda \\|x\\|_1 \\le \\varepsilon$$",
            "<table><tr><th>Method</th><th>Error</th></tr><tr><td>Ours</td><td>0.012</td></tr></table>",
            "References:\n[1] Author A. Convergence rates. JMLR 2024.",
        ]
    )
    financial_md = "\n\n".join(
        [
            "# 2025年半年度财务报表附注",
            "证券代码：688001  证券简称：示例科技  公告编号：2025-042",
            "<table><tr><th>科目</th><th>余额</th></tr><tr><td>现金</td><td>5,694,613.14</td></tr></table>",
            "注：本报告期营业利润率为18.25%，较上年同期提升2.10个百分点。",
        ]
    )
    newspaper_md = "\n\n".join(
        [
            "2025年6月18日 星期三 第01版",
            "# 全国制造业智能化改造提速",
            "记者从相关部门获悉，上半年重点工业企业数字化改造覆盖率稳步提升。多家企业表示生产效率明显改善。",
            "本报记者 张明 报道",
        ]
    )
    for clean_doc in (academic_md, financial_md, newspaper_md):
        out, diag = denoise_webpage_chrome(clean_doc)
        assert out == clean_doc
        assert diag["changed"] is False
        assert diag["removed_count"] == 0


def test_webpage_chrome_denoise_redos_adversarial_200kb_under_100ms() -> None:
    malformed_html = "<table><tr><td>" * 10000 + "unclosed body"
    pipe_bomb = " | ".join(["item"] * 30000)
    chevron_bomb = " > ".join(["seg"] * 30000)
    payload = "\n\n".join([pipe_bomb, chevron_bomb, malformed_html, "Normal body text with 123.45 yuan."])
    assert len(payload) > 200_000

    t0 = time.perf_counter()
    cleaned, diag = denoise_webpage_chrome(payload)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.10, f"Chrome denoiser took {elapsed:.3f}s on 200KB adversarial payload!"
    assert "Normal body text with 123.45 yuan." in cleaned
    assert diag["locks_verified"] is True


def test_webpage_chrome_denoise_engine_and_client_optin_isolation(tmp_path: Any) -> None:
    raw_md = (
        "首页 | 资讯 | 公告 | 服务 | 关于我们\n\n"
        "# 关于2025年半年度主要经营数据的自愿性披露公告\n\n"
        "本公司及董事会全体成员保证信息披露内容真实、准确、完整，没有虚假记载、误导性陈述或重大遗漏。"
        "本期营业收入为3,200.00万元，同比增长15.00%，归属于上市公司股东的净利润为680.50万元。\n\n"
        "Copyright © 2025 All Rights Reserved 京ICP备11002200号"
    )
    im = Image.new("RGB", (600, 800), (255, 255, 255))
    img_path = tmp_path / "web.png"
    im.save(img_path)

    # Over-removal safety guard: tiny card where chrome > 60% of chars aborts cleanly
    tiny_card = "首页 | 资讯 | 公告 | 服务 | 关于我们\n\n简短标题\n\nCopyright © 2025 All Rights Reserved 京ICP备11002200号"
    tiny_out, tiny_diag = denoise_webpage_chrome(tiny_card)
    assert tiny_out == tiny_card and tiny_diag["aborted_reason"] == "aborted_over_removal_guard"

    # Default OFF -> untouched
    c_off = UzhiOCRLumaClient(
        UzhiOCRLumaConfig(pipeline_mode="pure_1pass", enable_layout_sidecar=False),
        call_vlm_override=lambda _im, _p: raw_md,
    )
    assert "京ICP备11002200号" in c_off.parse_file(img_path)["md_content"]

    # Opt-in ON -> chrome stripped in pure_1pass AND adaptive_1p5
    c_on = UzhiOCRLumaClient(
        UzhiOCRLumaConfig(pipeline_mode="pure_1pass", enable_layout_sidecar=False, enable_chrome_denoise=True),
        call_vlm_override=lambda _im, _p: raw_md,
    )
    out_1p = c_on.parse_file(img_path)["md_content"]
    assert "关于2025年半年度主要经营数据" in out_1p and "3,200.00万元" in out_1p
    assert "京ICP备11002200号" not in out_1p

    eng = AdaptiveHybrid1p5Engine(
        lambda _im, _p, _mt: raw_md,
        config=AdaptiveHybridConfig(enable_layout_sidecar=False, enable_chrome_denoise=True),
    )
    res = eng.process_page_sync(im)
    assert "3,200.00万元" in res.markdown
    assert "京ICP备11002200号" not in res.markdown
    assert any(e.get("pillar") == "webpage_chrome_denoise" and e.get("accepted") for e in res.events)


# ---------------------------------------------------------------------------
# 3. Unified Long-Page & Dense-Document Anti-Truncation Controller
# ---------------------------------------------------------------------------


def test_long_page_truncation_detector_signals_and_zero_fp_and_redos() -> None:
    # 1. finish_reason == "length"
    a_len = detect_output_truncation("Normal paragraph ending cleanly.", finish_reason="length")
    assert a_len.is_truncated is True and "finish_reason_length" in a_len.reasons

    # 2. Unclosed <table> and <tr>
    a_tbl = detect_output_truncation("<table><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2")
    assert a_tbl.is_truncated is True
    assert a_tbl.has_unclosed_table is True and a_tbl.has_unclosed_tr is True

    # 3. Unclosed $$ display formula
    a_fm = detect_output_truncation("Theorem 1.\n\n$$\\sum_{i=1}^n x_i = S\n")
    assert a_fm.is_truncated is True and a_fm.has_unclosed_formula is True

    # 4. GDN tail repetition loop (>= 6 repeats of n-gram / phrase)
    loop_txt = "Intro paragraph.\n\n" + ("财务指标持续改善并保持稳健增长趋势；" * 10)
    a_loop = detect_output_truncation(loop_txt)
    assert a_loop.is_truncated is True and a_loop.has_tail_repetition_loop is True

    # 5. Token budget saturation (>= 96% of max_tokens_used)
    dense_cjk = "测试长文档内容。" * 450  # 3600 CJK chars -> ~4140 est tokens >= 0.96 * 4096
    a_sat = detect_output_truncation(dense_cjk, finish_reason="stop", max_tokens_used=4096)
    assert a_sat.is_truncated is True and a_sat.budget_saturated is True

    # 6. Density under-coverage hint
    a_under = detect_output_truncation("Short snippet.", finish_reason="stop", expected_density_hint=2000)
    assert a_under.is_truncated is True and a_under.under_covered_density is True

    # 7. Clean complete dense document with tables, formulas & code fence -> 0 false triggers!
    clean_dense = (
        "# Comprehensive Financial Review\n\n"
        "<table>"
        + "".join(f"<tr><td>Item {i}</td><td>{i * 10}.00</td><td></td></tr>" for i in range(15))
        + "</table>\n\n"
        "$$E = mc^2$$\n\n"
        "```html\n<table><tr><td>example unclosed inside code fence\n```\n\n"
        "All sections concluded cleanly."
    )
    a_ok = detect_output_truncation(clean_dense, finish_reason="stop", max_tokens_used=8192)
    assert a_ok.is_truncated is False and a_ok.severity == "none" and a_ok.reasons == ()

    # 8. O(N) adversarial stress (200KB malformed HTML finishes < 0.1s)
    adv = "<table><tr><td>" * 12000 + "tail"
    t0 = time.perf_counter()
    a_adv = detect_output_truncation(adv)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.10, f"detect_output_truncation took {elapsed:.3f}s on 200KB payload!"
    assert a_adv.has_unclosed_table is True


def test_long_page_escalation_ladder_4096_8192_10240_p2_strips() -> None:
    trunc = detect_output_truncation("<table><tr><td>Cut off", finish_reason="length", max_tokens_used=4096)

    # Standard A4 page (1200x1600) with strips eligible -> 4096 -> 8192 -> 10240 -> P2-Strips v3
    p1 = plan_long_page_recovery(trunc, 4096, 1200, 1600, dense_strip_eligible=True, attempt=0)
    assert p1.action == "escalate_max_tokens" and p1.next_max_tokens == 8192

    p2 = plan_long_page_recovery(trunc, 8192, 1200, 1600, dense_strip_eligible=True, attempt=1)
    assert p2.action == "escalate_max_tokens" and p2.next_max_tokens == 10240

    p3 = plan_long_page_recovery(trunc, 10240, 1200, 1600, dense_strip_eligible=True, attempt=2)
    assert p3.action == "p2_strips_v3" and p3.use_p2_strips is True

    # Without strip eligibility: monotonic up to hard ceiling 12288, NEVER exceeding 12288!
    p3_no_strip = plan_long_page_recovery(trunc, 10240, 1200, 1600, dense_strip_eligible=False, attempt=2)
    assert p3_no_strip.action == "escalate_max_tokens" and p3_no_strip.next_max_tokens == MAX_SAFE_TOKENS
    p4_ceil = plan_long_page_recovery(trunc, MAX_SAFE_TOKENS, 1200, 1600, dense_strip_eligible=False, attempt=3)
    assert p4_ceil.action == "exhausted" and p4_ceil.next_max_tokens <= MAX_SAFE_TOKENS

    # Broadsheet geometry -> direct P2-Strips v3
    p_bs = plan_long_page_recovery(trunc, 8192, 2400, 3200, dense_strip_eligible=True, attempt=0)
    assert p_bs.action == "p2_strips_v3" and p_bs.use_p2_strips is True

    # GDN repetition loop -> direct P2-Strips v3 to break state drift
    loop_assess = detect_output_truncation("Head.\n" + "重复退化片段测试内容；" * 10)
    p_loop = plan_long_page_recovery(loop_assess, 4096, 1200, 1600, dense_strip_eligible=True, attempt=0)
    assert p_loop.action == "p2_strips_v3" and p_loop.use_p2_strips is True

    # Complete output -> no-op
    ok_assess = detect_output_truncation("Clean complete page.", finish_reason="stop", max_tokens_used=4096)
    assert plan_long_page_recovery(ok_assess, 4096, 1200, 1600, dense_strip_eligible=True).action == "none"


class _VlmText(str):
    def __new__(cls, text: str, finish_reason: str = "stop") -> _VlmText:
        obj = super().__new__(cls, text)
        obj.finish_reason = finish_reason
        return obj


def test_long_page_guard_engine_end_to_end_escalation_and_p2_strips() -> None:
    im = Image.new("RGB", (1200, 1600), (255, 255, 255))
    budgets_seen: list[int] = []

    def _mock_vlm_escalate(_img: Image.Image, _prompt: str, max_tokens: int) -> str:
        budgets_seen.append(int(max_tokens))
        if max_tokens <= 4096:
            return _VlmText("<table><tr><td>Row1</td><td>100</td></tr><tr><td>Row2</td><td>20", "length")
        if max_tokens <= 8192:
            return _VlmText("<table><tr><td>Row1</td><td>100</td></tr><tr><td>Row2</td><td>200</td></tr><tr><td>Row3</td><td>30", "length")
        return _VlmText(
            "<table><tr><td>Row1</td><td>100</td></tr>"
            "<tr><td>Row2</td><td>200</td></tr>"
            "<tr><td>Row3</td><td>300</td></tr></table>\n\nSummary complete.",
            "stop",
        )

    eng = AdaptiveHybrid1p5Engine(
        _mock_vlm_escalate,
        config=AdaptiveHybridConfig(
            enable_layout_sidecar=False,
            max_tokens=4096,
            enable_long_page_guard=True,
            enable_p1_loop_recovery=False,
        ),
    )
    res = eng.process_page_sync(im)
    assert budgets_seen == [4096, 8192, 10240]
    assert "</table>" in res.markdown and "Summary complete." in res.markdown
    assert any(e.get("pillar") == "long_page_guard" and e.get("to_max_tokens") == 10240 and e.get("accepted") for e in res.events)

    # GDN repetition loop on multi-column layout -> recovers cleanly via P2-Strips v3
    layout = LayoutPageResult(
        blocks=[
            _rect_block("text", 40, 80, 560, 400, rank=0),
            _rect_block("text", 40, 440, 560, 800, rank=1),
            _rect_block("text", 640, 80, 1160, 400, rank=2),
            _rect_block("text", 640, 440, 1160, 800, rank=3),
        ],
        image_width=1200,
        image_height=1600,
    )
    call_idx = 0

    def _mock_vlm_loop(_img: Image.Image, _prompt: str, _max_tokens: int) -> str:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return _VlmText("Column 1 intro.\n\n" + ("这是重复循环退化语句段落；" * 12), "stop")
        return _VlmText(f"Clean strip paragraph {call_idx - 1} with verified non-looping document content.", "stop")

    eng_strip = AdaptiveHybrid1p5Engine(
        _mock_vlm_loop,
        layout_detector=_StaticLayoutDetector(layout),
        config=AdaptiveHybridConfig(
            enable_layout_sidecar=True,
            max_tokens=4096,
            enable_long_page_guard=True,
            enable_p1_loop_recovery=False,
            enable_zero_lora_v150_weapons=False,
            enable_text_precision_rescue=False,
        ),
    )
    res_strip = eng_strip.process_page_sync(im)
    assert "Clean strip paragraph 1" in res_strip.markdown
    assert "Clean strip paragraph 2" in res_strip.markdown
    assert "重复循环退化语句段落" not in res_strip.markdown
    assert any(e.get("pillar") == "long_page_guard" and e.get("action") == "p2_strips_v3" and e.get("accepted") for e in res_strip.events)


def test_seal_table_guard_p3c_vertical_bands_and_crop_upgrade_integration() -> None:
    # 1. Tall page with 2 tables where one has a dense interior red seal -> vertical bands skipped
    tall_img = _make_synthetic_table_with_seal(width=1600, height=3000, with_interior_seal=True)
    layout_vb = LayoutPageResult(
        blocks=[
            _rect_block("table", 30, 40, 1570, 1450, confidence=0.95, rank=0),
            _rect_block("table", 30, 1550, 1570, 2900, confidence=0.95, rank=1),
            _rect_block("seal", 850, 1200, 1250, 1600, confidence=0.92, rank=2),
        ],
        image_width=1600,
        image_height=3000,
    )
    tbl_md = (
        "<table><tr><th>项目</th><th>金额</th><th>备注</th></tr>"
        "<tr><td>现金</td><td>1,234.56</td><td>A</td></tr>"
        "<tr><td>存款</td><td>2,345.67</td><td>B</td></tr></table>\n\n"
        "<table><tr><th>科目</th><th>余额</th><th>说明</th></tr>"
        "<tr><td>存货</td><td>3,456.78</td><td>C</td></tr>"
        "<tr><td>应收</td><td>4,567.89</td><td>D</td></tr></table>"
    )
    eng_vb = AdaptiveHybrid1p5Engine(
        lambda _im, _p, _mt: tbl_md,
        layout_detector=_StaticLayoutDetector(layout_vb),
        config=AdaptiveHybridConfig(
            enable_layout_sidecar=True,
            enable_p3c_vertical_bands=True,
            enable_p3c_crop_upgrade=False,
            enable_p3d_ragged_fullpage=False,
            enable_zero_lora_v150_weapons=False,
            enable_text_precision_rescue=False,
            enable_seal_table_guard=True,
        ),
    )
    res_vb = eng_vb.process_page_sync(tall_img)
    assert res_vb.vlm_calls == 1  # No blind vertical band sub-strip calls!
    assert any(e.get("pillar") == "seal_table_guard" and e.get("action") == "skip_vertical_bands_substrip" for e in res_vb.events)

    # 2. P3c crop upgrade on ragged seal-occluded table -> vetoes numeric-corrupted recrop
    crop_img = _make_synthetic_table_with_seal(width=900, height=700, with_interior_seal=True)
    ragged_p1 = (
        "<table><tr><th>科目</th><th>2025年</th><th>2024年</th></tr>"
        "<tr><td>货币资金</td><td>1,234,567.89</td><td>987,654.32</td></tr>"
        "<tr><td>应收账款</td><td>45,678.90</td></tr></table>"
    )
    corrupted_crop = (
        "<table><tr><th>科目</th><th>2025年</th><th>2024年</th></tr>"
        "<tr><td>货币资金</td><td>1,234,567:89</td><td>987,654.32</td></tr>"
        "<tr><td>应收账款</td><td>45,678.90</td><td>34,567.12</td></tr></table>"
    )
    layout_c = LayoutPageResult(
        blocks=[
            _rect_block("table", 30, 40, 870, 640, confidence=0.95, rank=0),
            _rect_block("seal", 520, 240, 720, 440, confidence=0.92, rank=1),
        ],
        image_width=900,
        image_height=700,
    )
    call_n = 0

    def _vlm_p3c(_im: Image.Image, _p: str, _mt: int) -> str:
        nonlocal call_n
        call_n += 1
        return ragged_p1 if call_n == 1 else corrupted_crop

    eng_c = AdaptiveHybrid1p5Engine(
        _vlm_p3c,
        layout_detector=_StaticLayoutDetector(layout_c),
        config=AdaptiveHybridConfig(
            enable_layout_sidecar=True,
            enable_p3c_vertical_bands=False,
            enable_p3d_ragged_fullpage=False,
            enable_p3c_crop_upgrade=True,
            enable_zero_lora_v150_weapons=False,
            enable_text_precision_rescue=False,
            enable_p9_table_html_hygiene=False,
            enable_seal_table_guard=True,
        ),
    )
    res_c = eng_c.process_page_sync(crop_img)
    assert "1,234,567.89" in res_c.markdown
    assert "1,234,567:89" not in res_c.markdown
    assert any(
        e.get("pillar") == "seal_table_guard" and e.get("decision") == "reject_seal_colon_decimal_corruption"
        for e in res_c.events
    )


def test_long_page_guard_off_and_clean_page_zero_extra_calls() -> None:
    im = Image.new("RGB", (1000, 1400), (255, 255, 255))

    # Default OFF -> zero long_page_guard events
    eng_off = AdaptiveHybrid1p5Engine(
        lambda _im, _p, _mt: _VlmText("<table><tr><td>Cut off", "length"),
        config=AdaptiveHybridConfig(
            enable_layout_sidecar=False,
            enable_p1_loop_recovery=False,
            enable_long_page_guard=False,
        ),
    )
    res_off = eng_off.process_page_sync(im)
    assert res_off.vlm_calls == 1
    assert not any(e.get("pillar") == "long_page_guard" for e in res_off.events)

    # Enabled ON on a clean complete page -> zero extra VLM calls!
    eng_clean = AdaptiveHybrid1p5Engine(
        lambda _im, _p, _mt: _VlmText("Complete clean financial page ending properly.", "stop"),
        config=AdaptiveHybridConfig(
            enable_layout_sidecar=False,
            enable_p1_loop_recovery=False,
            enable_long_page_guard=True,
        ),
    )
    res_clean = eng_clean.process_page_sync(im)
    assert res_clean.vlm_calls == 1
    assert not any(e.get("pillar") == "long_page_guard" for e in res_clean.events)


# ---------------------------------------------------------------------------
# 4. Independent CR R1 Regression Probes (BLOCKER-1..3, MAJOR-4..7, MINOR-8)
# ---------------------------------------------------------------------------


def test_cr_r1_blocker1_and_minor8_seal_table_guard_redos_and_tag_order() -> None:
    # BLOCKER-1: `,234` * 50000 must finish in strictly O(N) (< 20ms)
    comma_bomb = f"<table><tr><td>{',234' * 50000}</td><td>12.34</td></tr></table>"
    t0 = time.perf_counter()
    dec_bomb = evaluate_seal_table_numeric_integrity(comma_bomb, comma_bomb)
    elapsed_comma = time.perf_counter() - t0
    assert elapsed_comma < 0.02, f"comma bomb took {elapsed_comma * 1000:.1f}ms (expected <20ms)"
    assert dec_bomb.accepted is True

    # MINOR-8a: `<` * 200000 HTMLParser fast-path (< 5ms)
    lt_bomb = "<" * 200_000
    t1 = time.perf_counter()
    dec_lt = evaluate_seal_table_numeric_integrity("<table><tr><td>100</td></tr></table>", lt_bomb)
    elapsed_lt = time.perf_counter() - t1
    assert elapsed_lt < 0.005, f"'<' * 200000 took {elapsed_lt * 1000:.1f}ms"
    assert dec_lt.accepted is False and dec_lt.reason == "reject_seal_invalid_recrop"

    # MINOR-8b: inverted `</table>...<table>` rejected even though counts equal (1 == 1)
    inverted = "</table><table><tr><td>100.00</td><td>200.00</td></tr>"
    dec_inv = evaluate_seal_table_numeric_integrity(
        "<table><tr><td>100.00</td><td>200.00</td></tr></table>", inverted
    )
    assert dec_inv.accepted is False and dec_inv.reason == "reject_seal_invalid_recrop"


def test_cr_r1_blocker2_strict_on_table_span_and_line_scanners() -> None:
    p_nested1 = "<table >" * 28_000 + "</table>"
    p_nested2 = "<table >" * 27_000 + "</table>" * 1_000
    p_prefix = "a" * 100_000 + "<table " * 14_000

    for label, payload in (
        ("nested_28k", p_nested1),
        ("nested_27k_1k", p_nested2),
        ("prefix_100k_14k", p_prefix),
    ):
        t0 = time.perf_counter()
        _, diag = denoise_webpage_chrome(payload)
        e_chrome = time.perf_counter() - t0
        assert e_chrome < 0.05, f"denoise_webpage_chrome({label}) took {e_chrome * 1000:.1f}ms"
        assert diag["locks_verified"] is True

        t1 = time.perf_counter()
        assess = detect_output_truncation(payload)
        e_lp = time.perf_counter() - t1
        assert e_lp < 0.05, f"detect_output_truncation({label}) took {e_lp * 1000:.1f}ms"
        assert assess.has_unclosed_table is True


def test_cr_r1_blocker3_chinese_document_zero_false_positives() -> None:
    # All 9 legitimate Chinese legal/financial/business doc patterns must survive untouched when blocks=None
    cases = [
        "2025 / 06 / 18 / 北京\n\n# 会议纪要\n\n本次会议审议通过年度预算方案，营业收入预计为5,200.00万元。",
        "甲方 / 乙方 / 丙方 / 丁方\n\n# 四方合作框架协议\n\n各方本着平等互利原则达成如下条款，合同总额为1,000.00万元。",
        "合同编号：HT / 2025 / 03 / 018\n\n# 采购合同\n\n本合同自双方签字盖章之日起生效，金额为850.00万元。",
        "项目 | 金额 | 备注\n现金 | 100 | 正常\n存款 | 200 | 正常\n\n以上数据已经财务部门复核确认。",
        "董事会 → 审计委员会 → 内部审计部\n\n# 公司内部控制汇报路径\n\n上述治理架构确保独立监督与风险防控有效运转。",
        "价格 > 成本 > 费用\n\n# 盈利能力分析\n\n报告期内毛利率保持稳定，核心指标优于行业平均水平。",
        (
            "首页 | 资讯中心 | 信息披露 | 投资者服务 | 关于我们\n\n"
            "合同名称：设备采购合同\n甲方：示例科技公司\n乙方：设备供应公司\n签订地点：上海市\n\n"
            "# 合同正文\n\n双方同意按期交付设备，合同价款为2,400.00万元。"
        ),
        (
            "# 年度报告签署确认\n\n本公司保证本报告所载资料不存在任何虚假记载，本期利润为9,800.00万元。\n\n"
            "董事长：张某\n总经理：李某\n财务总监：王某\n董事会秘书：赵某\n\n"
            "Copyright © 2025 All Rights Reserved 京ICP备12345678号"
        ),
        (
            "首页 | 资讯中心 | 信息披露 | 投资者服务 | 关于我们\n\n"
            "- 一、协议标的\n- 二、履行期限\n- 三、违约责任\n- 四、争议解决\n\n"
            "# 协议总则\n\n本协议适用中华人民共和国法律，涉及款项合计3,600.00万元。"
        ),
    ]
    protected_phrases = [
        "2025 / 06 / 18 / 北京",
        "甲方 / 乙方 / 丙方 / 丁方",
        "合同编号：HT / 2025 / 03 / 018",
        "项目 | 金额 | 备注",
        "董事会 → 审计委员会 → 内部审计部",
        "价格 > 成本 > 费用",
        "合同名称：设备采购合同",
        "董事长：张某",
        "- 一、协议标的",
    ]
    for doc, must_keep in zip(cases, protected_phrases, strict=True):
        cleaned, _ = denoise_webpage_chrome(doc)
        assert must_keep in cleaned, f"False positive deletion of {must_keep!r}!"


def test_cr_r1_major4_clean_financial_tables_never_trigger_repetition_loop() -> None:
    # 1. Large (>5KB) balanced HTML financial table with repeated placeholders & rates
    html_tbl = (
        "# 2025年半年度财务附注\n\n<table><tr><th>科目</th><th>变动</th><th>比例</th><th>金额</th><th>备注</th></tr>"
        + "".join(
            f"<tr><td>会计科目明细第{i:02d}项</td><td>—</td><td>0.00%</td><td>1,000.00</td><td>不适用</td></tr>"
            for i in range(1, 75)
        )
        + "</table>\n\n报表附注结束。"
    )
    assert len(html_tbl) > 5000
    a_html = detect_output_truncation(html_tbl, finish_reason="stop", max_tokens_used=16384)
    assert a_html.has_tail_repetition_loop is False and a_html.is_truncated is False

    # 2. Large Markdown pipe financial table with repeated `0.00% | — | N/A | 不适用` columns
    md_tbl = (
        "| 科目 | 比例 | 差异 | 英文标记 | 中文标记 |\n| --- | --- | --- | --- | --- |\n"
        + "\n".join(f"| Row {i:02d} | 0.00% | — | N/A | 不适用 |" for i in range(1, 45))
        + "\n\n分析结论完整。"
    )
    a_md = detect_output_truncation(md_tbl, finish_reason="stop", max_tokens_used=16384)
    assert a_md.has_tail_repetition_loop is False and a_md.is_truncated is False

    # 3. Genuine degenerate HTML table-row loop (>=12 verbatim non-placeholder rows) STILL triggers!
    bad_tbl_loop = "<table>" + ("<tr><td>重复退化资产科目行</td><td>123,456.78</td></tr>" * 14) + "</table>"
    a_bad = detect_output_truncation(bad_tbl_loop, finish_reason="stop")
    assert a_bad.has_tail_repetition_loop is True


def test_cr_r1_major5_symmetric_colon_and_repair_and_serial_retention() -> None:
    # 1. Mixed table legitimately containing BOTH `10.30` and `10:30` -> identical recrop ACCEPTED
    mixed = (
        "<table><tr><th>Item</th><th>Amount</th><th>Time</th></tr>"
        "<tr><td>Order A</td><td>10.30</td><td>10:30</td></tr>"
        "<tr><td>Order B</td><td>25.40</td><td>14:15</td></tr></table>"
    )
    assert evaluate_seal_table_numeric_integrity(mixed, mixed).accepted is True

    # Corrupting `10.30` -> `10:30` (increasing `10:30` count from 1 to 2) -> VETOED
    corrupted = mixed.replace("<td>10.30</td>", "<td>10:30</td>")
    dec_corr = evaluate_seal_table_numeric_integrity(mixed, corrupted)
    assert dec_corr.accepted is False and dec_corr.reason == "reject_seal_colon_decimal_corruption"

    # 2. Genuine colon->decimal repair `1,234:56 -> 1,234.56` -> ACCEPTED with 100% retention
    p1_broken = "<table><tr><td>现金</td><td>1,234:56</td><td>987:65</td></tr></table>"
    rc_fixed = "<table><tr><td>现金</td><td>1,234.56</td><td>987.65</td></tr></table>"
    dec_fix = evaluate_seal_table_numeric_integrity(p1_broken, rc_fixed)
    assert dec_fix.accepted is True and dec_fix.numeric_retention == 1.0

    # 3. Removed >12-digit spurious red-seal serial number when core financial numbers stay intact -> ACCEPTED
    p1_serial = (
        "<table><tr><td>营业收入</td><td>1,234,567.89</td><td>3101150987654321</td></tr>"
        "<tr><td>净利润</td><td>456,789.12</td><td></td></tr></table>"
    )
    rc_clean = (
        "<table><tr><td>营业收入</td><td>1,234,567.89</td><td></td></tr>"
        "<tr><td>净利润</td><td>456,789.12</td><td></td></tr></table>"
    )
    dec_ser = evaluate_seal_table_numeric_integrity(p1_serial, rc_clean)
    assert dec_ser.accepted is True and dec_ser.numeric_retention == 1.0


def test_cr_r1_major6_compact_red_header_and_bw_seal_overlap() -> None:
    # 1. Grayscale / B&W crop with `seal_overlap=True` -> zero false trigger (`seal_overlap_no_red_ink`)
    bw_tbl = _make_synthetic_table_with_seal(width=600, height=400, with_interior_seal=False)
    risk_bw = assess_table_red_seal_risk(bw_tbl, seal_overlap=True)
    assert risk_bw.has_dense_interior_seal is False
    assert risk_bw.block_substrip_recrop is False
    assert risk_bw.reason == "seal_overlap_no_red_ink"

    # 2. Compact 4-row table (240px tall) with red-text-on-white header spanning top 23% (y=8..54)
    compact = Image.new("RGB", (800, 240), (255, 255, 255))
    dr = ImageDraw.Draw(compact)
    for i in range(6):
        x0 = 40 + i * 120
        dr.rectangle([x0, 12, x0 + 78, 52], outline=(218, 30, 30), width=4)
        dr.line([(x0 + 10, 32), (x0 + 68, 32)], fill=(218, 30, 30), width=4)
    for r in range(4):
        y = 64 + r * 54
        dr.line([(20, y), (780, y)], fill=(25, 25, 25), width=2)
    risk_compact = assess_table_red_seal_risk(compact, seal_overlap=False)
    assert risk_compact.has_dense_interior_seal is False
    assert risk_compact.top_margin_only is True
    assert risk_compact.red_header_rejected is True


def test_cr_r1_major7_truncate_tail_fallback_telemetry_and_client_budget(tmp_path: Any) -> None:
    im = Image.new("RGB", (1000, 1400), (255, 255, 255))
    loop_md = "Valid header paragraph with complete financial figures 1,234.56.\n\n" + (
        "重复循环退化语句测试行内容。\n" * 16
    )
    # 1. No layout sidecar & already at max ceiling (12288) -> executes `truncate_tail_fallback`!
    eng_trunc = AdaptiveHybrid1p5Engine(
        lambda _im, _p, _mt: _VlmText(loop_md, "stop"),
        config=AdaptiveHybridConfig(
            enable_layout_sidecar=False,
            max_tokens=MAX_SAFE_TOKENS,
            enable_long_page_guard=True,
            enable_p1_loop_recovery=False,
        ),
    )
    res_trunc = eng_trunc.process_page_sync(im)
    assert res_trunc.vlm_calls == 1
    assert res_trunc.markdown.count("重复循环退化语句测试行内容。") <= 4
    assert any(
        e.get("pillar") == "long_page_guard"
        and e.get("action") == "truncate_tail_fallback"
        and e.get("accepted") is True
        for e in res_trunc.events
    )

    # 2. `p2_strips_v3` telemetry emits `accepted=False` when stitched output fails `is_recovery_candidate_better`
    layout = LayoutPageResult(
        blocks=[
            _rect_block("text", 40, 80, 560, 400, rank=0),
            _rect_block("text", 640, 80, 1160, 400, rank=1),
        ],
        image_width=1200,
        image_height=1600,
    )
    call_k = 0

    def _vlm_bad_strips(_im: Image.Image, _p: str, _mt: int) -> str:
        nonlocal call_k
        call_k += 1
        if call_k == 1:
            return _VlmText(loop_md, "stop")
        return _VlmText("Short.", "stop")  # Too tiny (<25% / <40 chars) -> rejected by is_recovery_candidate_better

    eng_rej = AdaptiveHybrid1p5Engine(
        _vlm_bad_strips,
        layout_detector=_StaticLayoutDetector(layout),
        config=AdaptiveHybridConfig(
            enable_layout_sidecar=True,
            max_tokens=4096,
            enable_long_page_guard=True,
            enable_p1_loop_recovery=False,
            enable_zero_lora_v150_weapons=False,
            enable_text_precision_rescue=False,
        ),
    )
    res_rej = eng_rej.process_page_sync(Image.new("RGB", (1200, 1600), (255, 255, 255)))
    strip_evs = [e for e in res_rej.events if e.get("pillar") == "long_page_guard" and e.get("action") == "p2_strips_v3"]
    assert len(strip_evs) == 1
    assert strip_evs[0]["accepted"] is False

    # 3. `UzhiOCRLumaClient` forwards explicit `max_tokens=4096` when `enable_long_page_guard=True`
    seen_client_budgets: list[int] = []

    async def _fake_call_page_async(self_c: Any, _http: Any, _sem: Any, _img: Any, _prompt: str, **kw: Any) -> str:
        mt = int(kw.get("max_tokens", 0))
        seen_client_budgets.append(mt)
        if mt <= 4096:
            return _VlmText("<table><tr><td>Cut", "length")
        return _VlmText("<table><tr><td>Cut</td><td>Done</td></tr></table>", "stop")

    cli = UzhiOCRLumaClient(
        UzhiOCRLumaConfig(
            pipeline_mode="adaptive_1p5",
            enable_layout_sidecar=False,
            strict_runtime_deps=False,
            max_tokens=4096,
            enable_long_page_guard=True,
        )
    )
    cli._call_page_async = _fake_call_page_async.__get__(cli, UzhiOCRLumaClient)  # type: ignore[method-assign]
    img_path = tmp_path / "long_doc.png"
    im.save(img_path)
    out_cli = cli.parse_file(img_path)
    assert seen_client_budgets == [4096, 8192]
    assert "</table>" in out_cli["md_content"]


# ---------------------------------------------------------------------------
# 5. Independent CR R2 Regression Probes (`truncate_tail_fallback` & lone `<`)
# ---------------------------------------------------------------------------


def test_cr_r2_truncate_tail_fallback_heavy_loops_and_short_period() -> None:
    from uzhi_ocr_luma.adaptive_hybrid_1p5 import truncate_tail_repetition_loop

    im = Image.new("RGB", (1000, 1400), (255, 255, 255))

    def _run_fallback(md: str) -> Any:
        eng = AdaptiveHybrid1p5Engine(
            lambda _im, _p, _mt: _VlmText(md, "stop"),
            config=AdaptiveHybridConfig(
                enable_layout_sidecar=False,
                max_tokens=MAX_SAFE_TOKENS,
                enable_long_page_guard=True,
                enable_p1_loop_recovery=False,
            ),
        )
        return eng.process_page_sync(im)

    # 1. inline_loop_50x (>75% inline loop)
    inline_50 = "Valid header.\n\n" + ("财务指标持续改善并保持稳健；" * 50)
    r1 = _run_fallback(inline_50)
    assert r1.markdown.count("财务指标持续改善并保持稳健；") == 1
    assert detect_output_truncation(r1.markdown, finish_reason="stop").is_truncated is False
    assert any(e.get("action") == "truncate_tail_fallback" and e.get("accepted") is True for e in r1.events)

    # 2. line_loop_60x (>75% line loop)
    line_60 = "Valid header paragraph.\n\n" + ("重复退化行内容测试。\n" * 60)
    r2 = _run_fallback(line_60)
    assert r2.markdown.count("重复退化行内容测试。") <= 1
    assert detect_output_truncation(r2.markdown, finish_reason="stop").is_truncated is False
    assert any(e.get("action") == "truncate_tail_fallback" and e.get("accepted") is True for e in r2.events)

    # 3. real_loop (260 chars valid prose + 1540 chars tail loop = 1800 total, >85% loop)
    valid_prose = (
        "本公司2025年半年度营业收入实现稳步增长，核心产品出货量创历史新高，"
        "研发投入持续加大，经营活动产生的现金流量净额保持健康水平。"
    ) * 4  # ~260 chars
    assert len(valid_prose) >= 240
    real_loop = valid_prose + "\n\n" + ("业绩预告财务数据持续向好并维持稳定增长。" * 77)
    r3 = _run_fallback(real_loop)
    assert valid_prose in r3.markdown
    assert len(r3.markdown) < len(real_loop) * 0.30
    assert detect_output_truncation(r3.markdown, finish_reason="stop").is_truncated is False
    assert any(e.get("action") == "truncate_tail_fallback" and e.get("accepted") is True for e in r3.events)

    # 4. short_period_7chars_x10 ("Valid header.\n\n" + "abcdefg" * 10)
    short_p = "Valid header.\n\n" + ("abcdefg" * 10)
    r4 = _run_fallback(short_p)
    assert r4.markdown.count("abcdefg") == 1
    assert "Valid header." in r4.markdown
    assert detect_output_truncation(r4.markdown, finish_reason="stop").is_truncated is False
    assert any(e.get("action") == "truncate_tail_fallback" and e.get("accepted") is True for e in r4.events)

    # 5. Adversarial 200KB speed probes on truncate_tail_repetition_loop (all < 50ms)
    for label, payload in (
        ("a_200k", "a" * 200_000),
        ("ab_100k", "ab" * 100_000),
        ("abcdefg_30k", "abcdefg" * 30_000),
        ("comma234_50k", ",234" * 50_000),
    ):
        t0 = time.perf_counter()
        out = truncate_tail_repetition_loop(payload)
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.05, f"truncate_tail_repetition_loop({label}) took {elapsed * 1000:.1f}ms"
        assert len(out) < 32


def test_cr_r2_minor2_seal_guard_td_lone_lt_200k_under_30ms() -> None:
    td_lt_bomb = "<table><tr><td>" + ("<" * 200_000) + "</td><td>12.34</td></tr></table>"
    t0 = time.perf_counter()
    dec = evaluate_seal_table_numeric_integrity("<table><tr><td>A</td><td>12.34</td></tr></table>", td_lt_bomb)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.03, f"<td> + '<'*200k took {elapsed * 1000:.1f}ms (expected <30ms)"
    assert dec.accepted is True



