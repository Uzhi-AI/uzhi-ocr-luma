"""Unit tests for v3.1.13 generalizable Uzhi-Layout bridge fixes:

1. Layoutless strict-proof alternating 2-column alphabetical glossary de-interleaving
   (pure CPU, 0 VLM calls, byte-exact char multiset conservation).
2. Inline-glued 2-column alphabetical bilingual glossary deterministic splitting
   (pure CPU, 0 VLM calls, byte-exact char multiset conservation).
3. Pure-CPU ink-projection broadsheet gutter partitioning fallback inside P1 loop
   recovery when layout under-segments an ultra-high-res broadsheet (< loop_dense_min_blocks).
"""

from __future__ import annotations

import asyncio

import numpy as np
from PIL import Image, ImageDraw

from uzhi_ocr_luma.adaptive_hybrid_1p5 import (
    AdaptiveHybridConfig,
    AdaptiveHybrid1p5Engine,
    build_visual_broadsheet_gutter_strips,
)
from uzhi_ocr_luma.pp_doclayout_v4 import LayoutPageResult, PPDocLayoutV4Block
from uzhi_ocr_luma.text_precision_rescue import (
    deinterleave_alpha_two_column_glossary,
    deinterleave_inline_glued_alpha_glossary,
    run_deterministic_two_column_deinterleave,
)


def test_layoutless_alternating_alpha_glossary_deinterleaves_strict_proof() -> None:
    left = [
        "complain v. 抱怨，投诉",
        "complaint n. 抱怨，控告",
        "complete v. 完成",
        "connect vt. 连接，联系",
        "continue v. 继续",
        "control vt. 控制",
        "counter n. 柜台",
        "courage n. 勇气",
        "course n. 课程",
    ]
    right = [
        "discover vt. 发现",
        "discuss vt. 讨论",
        "disorder n. 混乱",
        "distance n. 距离",
        "distract v. 分散注意力",
        "documentary n. 纪录片",
        "domestic a. 国内的",
        "donate v. 捐赠",
        "doubt n. 怀疑",
    ]
    interleaved = ["NO.\nDate"]
    for a, b in zip(left, right, strict=True):
        interleaved.extend([a, b])
    md = "\n\n".join(interleaved)

    out, info = deinterleave_alpha_two_column_glossary(md, n_cols=0)
    assert info is not None
    assert info["rule"] == "alpha_2col_deinterleave_layoutless"
    assert info["n_entries"] == 18
    # All left words must precede all right words
    assert out.index("course n. 课程") < out.index("discover vt. 发现")
    # Byte-exact non-whitespace conservation
    assert sorted(c for c in md if not c.isspace()) == sorted(c for c in out if not c.isspace())


def test_layoutless_alternating_alpha_glossary_rejects_short_or_sorted() -> None:
    # Already sorted single-column vocabulary -> must NOT touch
    sorted_words = [f"word{chr(97 + i)} n. 词义{i}" for i in range(18)]
    md = "\n\n".join(sorted_words)
    out, info = deinterleave_alpha_two_column_glossary(md, n_cols=0)
    assert info is None
    assert out == md

    # Too short (<16) under layoutless mode -> must NOT touch
    short_interleaved = []
    for i in range(6):
        short_interleaved.append(f"a{chr(97 + i)} n. 甲{i}")
        short_interleaved.append(f"m{chr(97 + i)} n. 乙{i}")
    md_short = "\n\n".join(short_interleaved)
    out_s, info_s = deinterleave_alpha_two_column_glossary(md_short, n_cols=0)
    assert info_s is None
    assert out_s == md_short


def test_inline_glued_alpha_glossary_splits_with_exact_conservation() -> None:
    pairs = [
        ("achievement", "n. 完成，成绩，成就", "bomb", "v. 轰炸 n. 炸弹"),
        ("act", "v. 行动，表演", "bother", "v. 打扰"),
        ("affect", "vt. 影响，感动", "breathe", "v. 呼吸"),
        ("agreement", "n. 协定，协议", "bully", "n./v. 欺负"),
        ("aim", "n. 目标，目的", "cage", "n. 笼"),
        ("allow", "vt. 允许，准许", "calculation", "n. 计算"),
        ("amazing", "a. 令人吃惊的", "campaign", "n. 运动"),
        ("ambulance", "n. 救护车", "cancel", "v. 取消"),
        ("amount", "n. 总数，数量", "cancer", "n. 癌症"),
        ("application", "n. 请求，申请", "captive/caged", "adj. 俘虏的"),
        ("aquarium", "n. 水族馆", "capable", "14有能力的"),
    ]
    lines = ["# 备考笔记"] + [f"{w1} {d1} {w2} {d2}" for w1, d1, w2, d2 in pairs]
    md = "\n\n".join(lines)

    out, info = deinterleave_inline_glued_alpha_glossary(md)
    assert info is not None
    assert info["rule"] == "inline_glued_alpha_2col_deinterleave"
    assert info["n_pairs"] == 11
    assert out.index("aquarium n. 水族馆") < out.index("bomb v. 轰炸")
    assert "captive/caged adj. 俘虏的" in out
    assert sorted(c for c in md if not c.isspace()) == sorted(c for c in out if not c.isspace())

    # Also verify dispatcher triggers it cleanly under n_cols=0
    out2, det_info = run_deterministic_two_column_deinterleave(md, n_cols=0)
    assert det_info["ro_fixed"] is True
    assert det_info["changed"] is True
    assert out2 == out


def test_inline_glued_alpha_glossary_ignores_normal_bilingual_prose() -> None:
    # Normal bilingual sentences must NOT trigger
    lines = [
        "Python 语言在人工智能领域应用非常广泛，同时 JavaScript 也在前端占主导地位。",
        "Transformer 架构改变了自然语言处理，而 Diffusion 模型革新了图像生成。",
    ] * 8
    md = "\n\n".join(lines)
    out, info = deinterleave_inline_glued_alpha_glossary(md)
    assert info is None
    assert out == md


def test_visual_broadsheet_gutter_strips_detects_clean_columns_and_rejects_dense_photo() -> None:
    # Synthetic 4-column landscape broadsheet (4800x3200 = 15.36 MP) with masthead + white gutters
    w, h = 4800, 3200
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Masthead in top 200px
    draw.rectangle((100, 40, 4700, 180), fill=(20, 20, 20))
    # 4 vertical text columns separated by clean white gutters at x=1200, 2400, 3600
    for c in range(4):
        x0 = c * 1200 + 80
        x1 = (c + 1) * 1200 - 80
        for y in range(300, 3050, 40):
            draw.rectangle((x0, y, x1, y + 18), fill=(30, 30, 30))

    strips = build_visual_broadsheet_gutter_strips(img)
    assert len(strips) >= 4  # header + 3..4 body columns
    # First strip is masthead header
    assert strips[0][1] == 0 and strips[0][3] < 700
    # Body strips cover full width monotonically
    body = strips[1:]
    assert body[0][0] == 0
    assert body[-1][2] == w
    for a, b in zip(body, body[1:], strict=False):
        assert a[0] < b[0]

    # Solid dark image with NO whitespace gutters -> must return []
    dark = Image.fromarray(np.full((2400, 3600, 3), 40, dtype=np.uint8), mode="RGB")
    assert build_visual_broadsheet_gutter_strips(dark) == []


def test_p1_loop_recovery_triggers_visual_broadsheet_strips_for_uzhi_only() -> None:
    w, h = 4000, 2800  # 11.2 MP landscape
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((100, 40, 3900, 160), fill=(20, 20, 20))
    for c in range(3):
        x0 = c * 1333 + 80
        x1 = (c + 1) * 1333 - 80
        for y in range(280, 2650, 40):
            draw.rectangle((x0, y, x1, y + 18), fill=(30, 30, 30))

    # Sparse uzhi layout (< loop_dense_min_blocks): 1 giant table + 1 title
    layout = LayoutPageResult(
        image_width=w,
        image_height=h,
        blocks=[
            PPDocLayoutV4Block(
                category="paragraph_title",
                confidence=0.85,
                polygon=((100.0, 40.0), (3900.0, 40.0), (3900.0, 160.0), (100.0, 160.0)),
                reading_order_rank=0,
            ),
            PPDocLayoutV4Block(
                category="table",
                confidence=0.65,
                polygon=((0.0, 240.0), (float(w), 240.0), (float(w), float(h)), (0.0, float(h))),
                reading_order_rank=1,
            ),
        ],
    )

    looping_md = ("正常文本段落内容。" * 200) + ("\n张明 长春市东丰县" * 30)
    call_idx = 0

    def fake_vlm(_im: Image.Image, _prompt: str, _max_tokens: int) -> str:
        nonlocal call_idx
        call_idx += 1
        topics = [
            "春季农业播种进度持续加快，各地合作社有序调配种子与化肥。",
            "高新技术产业园区新增智能制造产线，季度产值实现稳步增长。",
            "铁路部门加密城际动车班次，缩短沿线城市通勤与物流周转时间。",
            "生态环境监测数据显示流域水质达标率提升，湿地保护成效显著。",
            "职业教育实训基地面向青年开放，培养数控与新能源运维人才。",
            "社区卫生服务中心完善家庭医生签约制度，提升基层慢病管理水平。",
            "文化馆推出非遗剪纸与地方戏曲展演，丰富城乡居民假日精神生活。",
            "外贸港口推行智慧通关查验流程，跨境冷链货物放行效率显著提高。",
            "电网企业加快农村配网改造升级，保障迎峰度夏期间可靠供电。",
            "科技馆举办青少年人工智能创新竞赛，激发校园科学探索热情。",
        ]
        lines = [f"## 栏目{call_idx}"]
        for j, t in enumerate(topics, start=1):
            lines.append(f"【第{call_idx}版·报道{j}】{t}（通讯员{call_idx}{j}）")
        return "\n".join(lines)

    cfg = AdaptiveHybridConfig(layout_backend="uzhi_layout_v1")
    engine = AdaptiveHybrid1p5Engine(vlm_fn=fake_vlm, config=cfg)
    events: list[dict] = []
    out_md, calls = asyncio.run(engine._run_p1_loop(img, looping_md, layout, events, finish_reason="stop"))
    assert calls >= 4
    assert any(ev.get("pillar") == "p1_loop_visual_broadsheet_strips" and ev.get("accepted") for ev in events)
    assert "张明 长春市东丰县\n张明 长春市东丰县" not in out_md
    assert "栏目1" in out_md and "栏目4" in out_md

    # Must NOT fire under pp_doclayout_v4 backend
    cfg_pp = AdaptiveHybridConfig(layout_backend="pp_doclayout_v4", enable_p1_universal_retry=False)
    engine_pp = AdaptiveHybrid1p5Engine(vlm_fn=fake_vlm, config=cfg_pp)
    events_pp: list[dict] = []
    _, calls_pp = asyncio.run(engine_pp._run_p1_loop(img, looping_md, layout, events_pp, finish_reason="stop"))
    assert calls_pp < 4
    assert not any(ev.get("pillar") == "p1_loop_visual_broadsheet_strips" for ev in events_pp)
