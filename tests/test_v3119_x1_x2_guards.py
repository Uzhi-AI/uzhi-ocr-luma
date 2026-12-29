# SPDX-License-Identifier: Apache-2.0
"""Unit tests for luma-v3119 universal Stage-3 guard parity (X1) and Stage-4C LHS identity (X2)."""

from __future__ import annotations

from uzhi_ocr_luma.zero_lora_v150_pipeline import (
    check_stage4b_bbox_bleed_and_col0_clip,
    check_stage4c_sibling_formula_guard,
)


def test_x1_stage3_style_empty_outside_prose_blocks_sibling_bleed_and_splits() -> None:
    t3 = (
        "<table><tr><td>项目</td><td>2020</td><td>2021</td><td>2022E</td><td>2023E</td></tr>"
        "<tr><td>净利润</td><td>443.5</td><td>736.8</td><td>722.4</td><td>890.4</td></tr>"
        "<tr><td>折旧与摊销</td><td>48.1</td><td>60.2</td><td>71.3</td><td>82.4</td></tr></table>"
    )
    t4_sib = (
        "<table><tr><td>估值指标</td><td>2020</td><td>2021</td><td>2022E</td><td>2023E</td></tr>"
        "<tr><td>EPS</td><td>0.52</td><td>0.92</td><td>0.93</td><td>1.15</td></tr>"
        "<tr><td>BVPS</td><td>2.41</td><td>2.76</td><td>3.21</td><td>3.80</td></tr>"
        "<tr><td>PE</td><td>31.2</td><td>19.8</td><td>18.4</td><td>15.1</td></tr></table>"
    )
    merged_bleed = (
        "<table><tr><td>项目</td><td>2020</td><td>2021</td><td>2022E</td><td>2023E</td>"
        "<td>估值指标</td><td>2020</td><td>2021</td><td>2022E</td><td>2023E</td></tr>"
        "<tr><td>净利润</td><td>443.5</td><td>736.8</td><td>722.4</td><td>890.4</td>"
        "<td>EPS</td><td>0.52</td><td>0.92</td><td>0.93</td><td>1.15</td></tr>"
        "<tr><td>折旧与摊销</td><td>48.1</td><td>60.2</td><td>71.3</td><td>82.4</td>"
        "<td>BVPS</td><td>2.41</td><td>2.76</td><td>3.21</td><td>3.80</td></tr>"
        "<tr><td>经营现金流</td><td>500.0</td><td>710.0</td><td>790.0</td><td>940.0</td>"
        "<td>PE</td><td>31.2</td><td>19.8</td><td>18.4</td><td>15.1</td></tr></table>"
    )
    ok, why = check_stage4b_bbox_bleed_and_col0_clip(t3, merged_bleed, "", sibling_tables_md=[t4_sib])
    assert not ok and why == "reject_G4_sibling_table_bleed"


def test_x2_lhs_identity_allows_bordered_matrix_rhs_repair_but_still_blocks_true_sibling_copy() -> None:
    v1_broken = (
        r"m_{r^{2}}=\frac{\left|\begin{array}{c c c c}{e r^{2}}&{r^{2}e}&{s s r^{2}}&{s r^{2}s}\\"
        r" {1}&{1}&{1}&{-1}\\ {s s r^{2}}&{1}&{1}&{1}\\ {s r^{2}s}&{-1}&{-1}&{-1}\end{array}\right|}{r^{2}}"
    )
    cand_repaired = (
        r"m _ { r ^ { 2 } } = \begin{array}{c|cccc} & {e r^2} & {r^2 e} & {s s r^2} & {s r^2 s} \\ \hline"
        r" r^2 & {1} & {1} & {1} & {-1} \\ s s r^2 & {1} & {1} & {1} & {1} \\ s r^2 s & {-1} & {-1} & {-1} & {1} \end{array}"
    )
    sib_me = (
        r"m _ { e } = \begin{array}{c|cccc} & {e e} & {s s} & {r^2 r^2} & {s r^2 s r^2} \\ \hline"
        r" e e & {1} & {1} & {1} & {-1} \\ s s & {1} & {1} & {1} & {1} \\ r^2 r^2 & {-1} & {-1} & {-1} & {1} \end{array}"
    )
    # Repaired candidate preserves defining LHS m_{r^2} while sibling defines m_e -> MUST PASS
    ok_rep, why_rep = check_stage4c_sibling_formula_guard(v1_broken, cand_repaired, [sib_me], is_1to1=False)
    assert ok_rep and why_rep == "ok"

    # Accidental overwrite with the sibling formula itself (LHS m_e != m_{r^2}) -> MUST STILL REJECT
    ok_copy, why_copy = check_stage4c_sibling_formula_guard(v1_broken, sib_me, [sib_me], is_1to1=False)
    assert not ok_copy and why_copy.startswith("reject_G4_sibling_formula_collision")
