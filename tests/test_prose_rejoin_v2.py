"""Unit tests for v1.5.0 Zero-GPU ProseRejoin v2 (`uzhi_ocr_luma.prose_rejoin_v2`)."""

from __future__ import annotations

import ast
import inspect

import uzhi_ocr_luma
from uzhi_ocr_luma.prose_rejoin_v2 import (
    ALL_PROSE_REJOIN_RULES,
    ProseRejoinResult,
    extract_display_formulas_verbatim,
    extract_tables_verbatim,
    rejoin_prose_markdown,
    rejoin_prose_v2,
)


def test_r1_en_hyphen_and_idempotence() -> None:
    md = "It has accelerated infrastructure pro-\n\njects across northern valleys and coastal corridors."
    res = rejoin_prose_v2(md)
    assert isinstance(res, ProseRejoinResult)
    assert res.changed and res.rules == ("R1_EN_HYPHEN",)
    assert res.dehyph == 1
    assert "infrastructure projects across" in res.markdown
    res2 = rejoin_prose_v2(res.markdown)
    assert not res2.changed and res2.markdown == res.markdown


def test_r2_en_lower_including_short_sentence_final_tail() -> None:
    md = (
        "For everyday users of the platform, this policy shift may, with luck, usher in\n\n"
        "more competition and more choice."
    )
    out, info = rejoin_prose_markdown(md)
    assert info["changed"] and info["rules"] == ["R2_EN_LOWER"]
    assert "usher in more competition and more choice." in out


def test_v2_vetoes_footnote_header_quote_parity_glossary_caption_formula() -> None:
    # 1. Footnote/source/photo-credit veto
    md_foot = (
        "$^{*}$Fiscal year ending March; Sources: National Statistics Office; central bank data\n\n"
        "erated substantial industrial expansion across southern manufacturing hubs."
    )
    assert not rejoin_prose_v2(md_foot).changed

    # 2. Running page-header veto
    md_rh = (
        "Official Bulletin / Vol. 69, No. 157 / Monday, August 16, 2004 / Rules and Regulations\n\n"
        "size production, large carry-in inventories, and stagnant seasonal demand."
    )
    assert not rejoin_prose_v2(md_rh).changed

    # 3. Quote-parity mismatch veto
    md_qp = (
        'Attempts at spreading such regulations internationally, however, faced resistance: "If hunting becomes unprofitable it will stop by\n\n'
        "cows for every 100 bulls. They were profiting today at the expense of the future."
    )
    assert not rejoin_prose_v2(md_qp).changed

    # 4. Glossary page veto
    md_gloss = "\n\n".join(
        [
            "power function (704) a function in the form y = x^b where b is a real number",
            "prediction equation (38) an equation suggested by the points of a scatter plot",
            "pre-image (88) the graph of an object before a geometric transformation",
            "principal values (406) the unique solutions of a trigonometric equation",
            "probability model (120) a mathematical description of random experiments",
            "quadratic formula (210) the explicit solution to a second degree polynomial",
        ]
    )
    assert not rejoin_prose_v2(md_gloss).changed

    # 5. Post-caption veto
    md_cap = (
        "Fig. 5 Effect of treatment on cellular expression across age groups.\n\n"
        "Insets: representative gel blots depicting expression and phosphorylation of these proteins\n\n"
        "an index for enzymatic activity was determined in young and aged samples across cohorts."
    )
    assert not rejoin_prose_v2(md_cap).changed

    # 6. Strict display-formula inline-$ lock
    md_fm = (
        "$$ x^2 + y^2 = r^2 $$\n\n"
        "Suppose the polynomial $p(x)$ has degree $n$ and satisfies the recurrence relation for\n\n"
        "every integer $k \\ge 1$ in the bounded interval specified above."
    )
    assert not rejoin_prose_v2(md_fm).changed


def test_r3_zh_comma_table_lock_and_proof_veto() -> None:
    md_r3 = (
        "<table><tr><td>A</td><td>1</td></tr></table>\n\n"
        "随着金融科技的快速发展和应用，业务模式正朝着数字化、智能化方向演进，人工智能、\n\n"
        "区块链等新技术。"
    )
    res = rejoin_prose_v2(md_r3)
    assert res.changed and res.rules == ("R3_ZH_COMMA",)
    assert "人工智能、区块链等新技术。" in res.markdown
    assert extract_tables_verbatim(res.markdown) == extract_tables_verbatim(md_r3)

    md_proof = "又∵ AO ∩ CO = O，OA, OC ⊂ 平面 AOC，\n\n∴ BD ⊥ 平面 AOC，由此可证两平面互相垂直。"
    assert not rejoin_prose_v2(md_proof).changed


def test_r4_zh_raw_cjk_short_tail_and_chart_veto() -> None:
    md_r4 = "沿途经过多个村镇时，不时见\n\n到路边农舍。"
    res_ok = rejoin_prose_v2(md_r4, pp_blocks=[{"label": "text"}])
    assert res_ok.changed and res_ok.rules == ("R4_ZH_RAW_CJK",)
    assert res_ok.markdown == "沿途经过多个村镇时，不时见到路边农舍。"

    res_chart = rejoin_prose_v2(md_r4, pp_blocks=[{"label": "chart"}])
    assert not res_chart.changed and res_chart.markdown == md_r4


def test_r5_float_bridge_sidebar_and_inline_table_with_locks() -> None:
    md_sb = (
        "In recent months, many regional analysts doubted that local institutions could avoid severe retribu-\n\n"
        "→ Also in this section\n\n"
        "39 Regional fiscal policy\n\n"
        "41 Trade corridor expansion\n\n"
        "tion from neighboring states, whose shipping fleets now patrol nearby coastal waters."
    )
    res_sb = rejoin_prose_v2(md_sb)
    assert res_sb.changed and res_sb.rules == ("R5_FLOAT_BRIDGE",)
    assert "severe retribution from neighboring states" in res_sb.markdown
    assert "→ Also in this section" in res_sb.markdown
    assert not rejoin_prose_v2(res_sb.markdown).changed

    md_tbl = (
        "$$ E = mc^2 $$\n\n"
        "To understand all these regional trade shifts, researchers analyzed customs records across\n\n"
        "<table><tr><td>Region</td><td>Growth</td></tr><tr><td>North</td><td>12%</td></tr></table>\n\n"
        "coastal provinces during the third quarter of the fiscal year."
    )
    res_tbl = rejoin_prose_v2(md_tbl)
    assert res_tbl.changed and res_tbl.rules == ("R5_FLOAT_BRIDGE",)
    assert "records across coastal provinces" in res_tbl.markdown
    assert extract_tables_verbatim(res_tbl.markdown) == extract_tables_verbatim(md_tbl)
    assert extract_display_formulas_verbatim(res_tbl.markdown) == extract_display_formulas_verbatim(md_tbl)


def test_public_exports_and_zero_overfit_ast() -> None:
    assert "R5_FLOAT_BRIDGE" in ALL_PROSE_REJOIN_RULES
    assert hasattr(uzhi_ocr_luma, "rejoin_prose_v2")
    assert hasattr(uzhi_ocr_luma, "rejoin_prose_markdown")

    src = inspect.getsource(uzhi_ocr_luma.prose_rejoin_v2)
    tree = ast.parse(src)
    forbidden = ("omnidocbench", "theeconomist", "scihub", "yanbao", "/data0", "/data2", "ground_truth")
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            low = node.value.lower()
            for bad in forbidden:
                assert bad not in low, f"Forbidden token {bad!r} found in prose_rejoin_v2.py"
