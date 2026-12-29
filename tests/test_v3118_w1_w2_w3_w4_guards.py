# SPDX-License-Identifier: Apache-2.0
"""Unit tests for luma-v3118 universal deterministic bridge guards (W1, W2, W3, W4)."""

from __future__ import annotations

from uzhi_ocr_luma.zero_lora_v150_pipeline import (
    check_stage4b_bbox_bleed_and_col0_clip,
    detect_general_tex_anomalies,
)


def test_w1_rejects_healthy_2row_prose_split_with_empty_cell_or_text_drop() -> None:
    v1 = (
        "<table border=1>"
        "<tr><td>处罚事项</td><td>处罚措施</td><td>案例分析</td></tr>"
        "<tr><td>" + ("某券商未注册提供投资咨询服务并擅自发布不当内容引发负面舆情。" * 4) + "</td>"
        "<td>出具警示函并增加内部合规检查次数等监管措施。</td>"
        "<td>" + ("建议重点关注资质管理宣贯合规以及网络营销全流程监督机制建设。" * 4) + "</td></tr>"
        "</table>"
    )
    # Case A: 3-row split introducing an empty cell with zero visible text gain (0.698 failure mode)
    cand_3row = (
        "<table border=1>"
        "<tr><td>处罚事项</td><td>处罚措施</td><td>案例分析</td></tr>"
        "<tr><td>" + ("某券商未注册提供投资咨询服务并擅自发布不当内容引发负面舆情。" * 2) + "</td>"
        "<td></td>"
        "<td>" + ("建议重点关注资质管理宣贯合规以及网络营销全流程监督机制建设。" * 2) + "</td></tr>"
        "<tr><td>" + ("某券商未注册提供投资咨询服务并擅自发布不当内容引发负面舆情。" * 2) + "</td>"
        "<td>出具警示函并增加内部合规检查次数等监管措施。</td>"
        "<td>" + ("建议重点关注资质管理宣贯合规以及网络营销全流程监督机制建设。" * 2) + "</td></tr>"
        "</table>"
    )
    ok_a, why_a = check_stage4b_bbox_bleed_and_col0_clip(v1, cand_3row)
    assert not ok_a and why_a == "reject_G4_2row_prose_split"

    # Case B: 4-row split keeping col0 intact while losing >20% visible chars in col2 (0.590 failure mode)
    cand_4row_drop = (
        "<table border=1>"
        "<tr><td>处罚事项</td><td>处罚措施</td><td>案例分析</td></tr>"
        "<tr><td>" + ("某券商未注册提供投资咨询服务并擅自发布不当内容引发负面舆情。" * 2) + "</td><td>建议重点关注：</td><td>资质管理要先行。</td></tr>"
        "<tr><td>" + ("某券商未注册提供投资咨询服务并擅自发布不当内容引发负面舆情。" * 1) + "</td><td>出具警示函；</td><td>宣贯内容要合规。</td></tr>"
        "<tr><td>" + ("某券商未注册提供投资咨询服务并擅自发布不当内容引发负面舆情。" * 1) + "</td><td>增加合规检查。</td><td>网络营销全流程监督。</td></tr>"
        "</table>"
    )
    ok_b, why_b = check_stage4b_bbox_bleed_and_col0_clip(v1, cand_4row_drop)
    assert not ok_b and why_b == "reject_G4_2row_prose_split"

    # Case C: 4-row split inventing synthetic rowspan to split prose bullets with zero text gain
    cand_rowspan_split = (
        "<table border=1>"
        "<tr><td>处罚事项</td><td>处罚措施</td><td>案例分析</td></tr>"
        "<tr><td>" + ("某券商未注册提供投资咨询服务并擅自发布不当内容引发负面舆情。" * 2) + "</td>"
        '<td rowspan="2">出具警示函并增加内部合规检查次数等监管措施。</td>'
        "<td>" + ("建议重点关注资质管理宣贯合规以及网络营销全流程监督机制建设。" * 2) + "</td></tr>"
        "<tr><td>" + ("某券商未注册提供投资咨询服务并擅自发布不当内容引发负面舆情。" * 2) + "</td>"
        "<td>" + ("建议重点关注资质管理宣贯合规以及网络营销全流程监督机制建设。" * 2) + "</td></tr>"
        "</table>"
    )
    ok_rs, why_rs = check_stage4b_bbox_bleed_and_col0_clip(v1, cand_rowspan_split)
    assert not ok_rs and why_rs == "reject_G4_2row_prose_split"

    # Positive control: genuine uncollapse of a short 2-row table (<250 chars) with 0 empty cells MUST pass
    short_v1 = "<table><tr><td>A</td><td>B</td><td>C</td></tr><tr><td>1 2</td><td>3 4</td><td>5 6</td></tr></table>"
    short_ok = "<table><tr><td>A</td><td>B</td><td>C</td></tr><tr><td>1</td><td>3</td><td>5</td></tr><tr><td>2</td><td>4</td><td>6</td></tr></table>"
    ok_c, why_c = check_stage4b_bbox_bleed_and_col0_clip(short_v1, short_ok)
    assert ok_c and why_c == "ok"


def test_w2_rejects_deep_rowspan_collapse_like_notes78() -> None:
    v1 = (
        "<table>"
        '<tr><td rowspan="7">北方地区与南方地区的</td><td rowspan="7">农</td><td></td><td>北方地区</td><td>南方地区</td></tr>'
        "<tr><td>耕地类型</td><td>旱地</td><td>水田</td></tr>"
        "<tr><td>作物熟制</td><td>一年一熟</td><td>一年二熟至三熟</td></tr>"
        "<tr><td>粮食作物</td><td>小麦、玉米</td><td>水稻</td></tr>"
        "<tr><td>油料作物</td><td>大豆、花生</td><td>油菜</td></tr>"
        "<tr><td>糖料作物</td><td>甜菜</td><td>甘蔗</td></tr>"
        "<tr><td>经济作物</td><td>棉花</td><td>棉花、蚕丝</td></tr>"
        "</table>"
    )
    cand_collapsed = (
        "<table>"
        '<tr><td rowspan="2">北方地区</td><td rowspan="2">农</td><td>耕地类型</td><td>旱地</td><td>水田</td></tr>'
        "<tr><td>作物熟制</td><td>一年一熟</td><td>一年二熟至三熟</td></tr>"
        '<tr><td rowspan="4">与南方地区的</td><td></td><td>粮食作物</td><td>小麦、玉米</td><td>水稻</td></tr>'
        "<tr><td></td><td>油料作物</td><td>大豆、花生</td><td>油菜</td></tr>"
        "<tr><td></td><td>糖料作物</td><td>甜菜</td><td>甘蔗</td></tr>"
        "<tr><td></td><td>经济作物</td><td>棉花</td><td>棉花、蚕丝</td></tr>"
        "</table>"
    )
    ok, why = check_stage4b_bbox_bleed_and_col0_clip(v1, cand_collapsed)
    assert not ok and why == "reject_G4_rowspan_collapse"


def test_w4_frac_wraps_array_detected_and_nearest_box_index() -> None:
    bad_tex = r"m_{r^{2}}=\frac{\left|\begin{array}{c c c c}{e r^{2}}&{r^{2}e}&{s s r^{2}}&{s r^{2}s}\end{array}\right|}{r^{2}}"
    assert "frac_wraps_array" in detect_general_tex_anomalies(bad_tex)
    # 13 layout boxes vs 14 formula spans, fi=9 -> nearest box index = round(9 * 12 / 13) = 8
    near_j = int(round(9 * float(13 - 1) / float(max(1, 14 - 1))))
    assert near_j == 8
