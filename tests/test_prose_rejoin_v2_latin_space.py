"""Regression tests for English spacing preservation across ProseRejoin v2 tight joins."""

from __future__ import annotations

from uzhi_ocr_luma.prose_rejoin_v2 import rejoin_prose_v2


def test_r4_zh_raw_cjk_inserts_space_between_ascii_alnum_tokens() -> None:
    p1 = "本段用于验证中文与英文混排在跨栏续接时的空格保留逻辑，其中涉及关键参数名为 Model"
    p2 = "v2并且要求在合并之后不会把两个英文词直接粘连在一起，从而保证检索准确性。"
    res = rejoin_prose_v2(f"{p1}\n\n{p2}")
    assert res.changed is True
    assert "Model v2" in res.markdown
    assert "Modelv2" not in res.markdown


def test_r4_zh_raw_cjk_keeps_pure_cjk_tight() -> None:
    p1 = "本段用于验证纯中文段落跨栏续接时保持紧密拼接，不插入多余的空白字符，继续描述当前业务"
    p2 = "流程的整体规范与最终验收要求。"
    res = rejoin_prose_v2(f"{p1}\n\n{p2}")
    assert res.changed is True
    assert "业务流程" in res.markdown
    assert "业务 流程" not in res.markdown
