"""Unit & regression tests for v3.2.2 structural/entropic runaway guards, portrait strip recovery, and budget ceilings."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from uzhi_ocr_luma.adaptive_hybrid_1p5 import (
    AdaptiveHybrid1p5Engine,
    AdaptiveHybridConfig,
    detect_severe_repetition_loop,
    is_bad_stage1_output,
    truncate_tail_repetition_loop,
)
from uzhi_ocr_luma.client import UzhiOCRLumaClient, _StreamLoopGuard, _VLMText
from uzhi_ocr_luma.config import UzhiOCRLumaConfig
from uzhi_ocr_luma.long_page_guard import detect_output_truncation
from uzhi_ocr_luma.runaway_guard import (
    build_portrait_recovery_strips,
    detect_semantic_or_structural_runaway,
    trim_runaway_tail,
)
from uzhi_ocr_luma.text_precision_rescue import (
    _invoke_vlm,
    has_repetition_loop,
    verify_q1_blurry_acceptance,
)

_EN_RUNAWAY_WORDS = [
    "Hoist", "Raise", "Hang", "Weigh", "Pick", "Select", "Choose", "Take", "Put", "Send",
    "Deliver", "Receive", "Obtain", "Learn", "Teach", "Train", "Ride", "Travel", "Walk", "Run",
    "Swim", "Float", "Leap", "Climb", "Dive", "Sink", "Crash", "Hit", "Knock", "Kick",
    "Punch", "Beat", "Strike", "Smash", "Crush", "Shatter", "Cleave", "Sever", "Wound", "Heal",
    "Cure", "Treat", "Remedy", "Assist", "Perform", "Serve", "Protect", "Defend", "Shield", "Guard",
    "Wall", "Fence", "Post", "Tower", "Castle", "Fortress", "Temple", "Palace", "Court", "Pavilion",
    "Mosque", "Cathedral", "Church", "Basilica", "Monastery", "Convent", "Abbey", "Shrine", "Chapel", "Altar",
    "Bridge", "Tunnel", "Canal", "Harbor", "Anchor", "Vessel", "Schooner", "Frigate", "Galleon", "Cruiser",
    "Destroyer", "Carrier", "Submarine", "Torpedo", "Cannon", "Musket", "Sabre", "Dagger", "Halberd", "Lance",
]

_CJK_RUNAWAY_POOL = (
    "修道院寺塔佛堂寺庙教堂寺院法院监狱牢房监室囚禁关押受控场所监管监督检查审查调查取证鉴定诉讼审判"
    "仲裁调解和解辩护申诉抗诉执行惩戒处罚拘留逮捕起诉公诉自诉立案结案归档卷宗笔录证词证人供述陈述"
    "山川河流湖泊海洋溪谷瀑布泉眼冰川峡湾沼泽湿地草原戈壁沙漠高原盆地丘陵平原森林丛林灌木苔原冻土"
    "春风夏雨秋霜冬雪雷电雾霾冰雹彩虹朝霞晚霞星辰日月银河彗星陨石行星恒星宇宙苍穹碧落云海波涛浪花"
    "琴棋书画诗词歌赋文章典籍经史子集碑帖印章玉器青铜陶瓷漆器刺绣锦缎绸缪丝竹管弦钟鼓磬铎笙箫笛瑟"
    "金银铜铁锡铅锌镍钴锰铬钛钨钼钒铌钽铂钯铑铱锇钌锂钠钾铷铯镁钙锶钡铝镓铟铊硅锗砷锑铋硒碲碘砹"
)


def test_runaway_guard_preserves_multiline_table_and_math_offsets_and_catches_evasions() -> None:
    # 1. Multi-line balanced HTML table + multi-line $$ math + clean legal prose + English synonym walk
    multiline_tbl = (
        "<table>\n"
        + "\n".join(f"<tr><td>资产项目明细{i}</td><td>{10000 + i:,.2f}</td></tr>" for i in range(25))
        + "\n</table>\n\n"
    )
    multiline_math = "$$\nx = \\frac{a + b}{c + d}\n$$\n\n"
    legal_prose = "本集团二零二五年度合并财务报表已在所有重大方面公允反映财务状况。\n\n"
    prefix = multiline_tbl + multiline_math + legal_prose

    en_runaway = prefix + " ".join(_EN_RUNAWAY_WORDS)
    hit_en, reason_en, cut_en = detect_semantic_or_structural_runaway(en_runaway)
    assert hit_en is True and reason_en == "english_word_salad_runaway" and cut_en is not None
    assert cut_en >= len(prefix)
    trimmed_en = trim_runaway_tail(en_runaway, cut_offset=cut_en)
    assert "</table>" in trimmed_en and "公允反映财务状况" in trimmed_en
    assert "Cathedral" not in trimmed_en and "Monastery" not in trimmed_en
    assert detect_severe_repetition_loop(en_runaway, min_chars=200)[0] is True
    assert has_repetition_loop(en_runaway) is True
    assert detect_output_truncation(en_runaway).has_tail_repetition_loop is True

    # 2. Spaced & newlined CJK synonym walk evasion (newline every 130 chars) MUST still be caught
    spaced_cjk = _CJK_RUNAWAY_POOL[:130] + "\n" + _CJK_RUNAWAY_POOL[130:260] + " " + _CJK_RUNAWAY_POOL[260:]
    cjk_runaway = prefix + spaced_cjk
    hit_cjk, reason_cjk, cut_cjk = detect_semantic_or_structural_runaway(cjk_runaway)
    assert hit_cjk is True and reason_cjk == "cjk_synonym_runaway" and cut_cjk is not None and cut_cjk >= len(prefix)
    trimmed_cjk = trim_runaway_tail(cjk_runaway, cut_offset=cut_cjk)
    assert "</table>" in trimmed_cjk and "公允反映财务状况" in trimmed_cjk and "监室囚禁" not in trimmed_cjk
    assert "监室囚禁" not in truncate_tail_repetition_loop(cjk_runaway)

    # 3. Unclosed `$$` opener MUST NOT blind English word salad AND trim must not keep dangling `$$`
    unclosed_math_runaway = "前文段落。\n\n$$\n" + " ".join(_EN_RUNAWAY_WORDS)
    hit_um, _, cut_um = detect_semantic_or_structural_runaway(unclosed_math_runaway)
    assert hit_um is True and cut_um is not None
    trimmed_um = trim_runaway_tail(unclosed_math_runaway, cut_offset=cut_um)
    assert trimmed_um.count("$$") % 2 == 0 and "前文段落" in trimmed_um

    # 4. Numbered English synonym walk evasion ("1. Hoist 2. Raise ...") MUST be caught
    numbered_en = prefix + " ".join(f"{i + 1}. {w}" for i, w in enumerate(_EN_RUNAWAY_WORDS))
    hit_num, reason_num, _ = detect_semantic_or_structural_runaway(numbered_en)
    assert hit_num is True and reason_num == "english_word_salad_runaway"


def test_runaway_guard_zero_false_positives_and_strict_on_latency() -> None:
    # 1. Large valid 150-row x 8-col financial HTML table (~32KB) streaming through _StreamLoopGuard -> MUST NOT abort
    big_tbl = (
        "<table>\n<tr><th>科目</th><th>期初</th><th>增加</th><th>减少</th><th>期末</th><th>占比</th><th>同比</th><th>备注</th></tr>\n"
        + "\n".join(
            f"<tr><td>合并资产负债表科目明细项目第{i:03d}项</td><td>{10000+i:,.2f}</td><td>{500+i:,.2f}</td>"
            f"<td>{200+i:,.2f}</td><td>{10300+i:,.2f}</td><td>1.25%</td><td>+3.4%</td><td>正常变动{i}</td></tr>"
            for i in range(240)
        )
        + "\n</table>\n"
    )
    assert len(big_tbl) > 32_000
    guard_big = _StreamLoopGuard()
    for pos in range(0, len(big_tbl), 512):
        assert guard_big.feed(big_tbl[pos : pos + 512]) is False
    assert guard_big.aborted is False

    # 2. Stream >36KB (triggering 28KB tail eviction after valid table + math) ending in English word salad MUST abort & keep table
    stream_with_tail_salad = big_tbl + "$$\ny = ax + b\n$$\n\n正常正文。\n\n" + " ".join(_EN_RUNAWAY_WORDS)
    guard_evict = _StreamLoopGuard()
    aborted_evict = False
    for pos in range(0, len(stream_with_tail_salad), 256):
        if guard_evict.feed(stream_with_tail_salad[pos : pos + 256]):
            aborted_evict = True
            break
    assert aborted_evict is True and guard_evict.runaway_reason == "english_word_salad_runaway"
    trimmed_evict = guard_evict.trim(stream_with_tail_salad)
    assert "</table>" in trimmed_evict and "正常正文" in trimmed_evict and "Cathedral" not in trimmed_evict

    # 3. Legitimate comma-separated English name list, base64 data URI, inline LaTeX, fenced code, placeholder rows, vertical CJK list -> ZERO FPs
    name_list = ", ".join(f"Alice{chr(65 + i % 26)} Smith{chr(65 + (i * 3) % 26)}{chr(97 + i % 26)}" for i in range(50))
    assert detect_semantic_or_structural_runaway(name_list) == (False, "", None)

    b64_uri = "![chart](data:image/png;base64," + ("QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo=" * 100) + ")"
    assert detect_semantic_or_structural_runaway(b64_uri) == (False, "", None)

    inline_math = "计算公式为 $" + " + ".join(f"x_{{{i}}}" for i in range(180)) + "$ 所示。"
    assert detect_semantic_or_structural_runaway(inline_math) == (False, "", None)

    fenced_html = "```html\n<table>" + ("<tr><td>示例行</td><td>1</td></tr>" * 900) + "\n```\n"
    assert detect_semantic_or_structural_runaway(fenced_html) == (False, "", None)

    placeholder_tbl = "<table>" + ("<tr><td>不适用</td><td>不适用</td></tr>" * 25)
    assert detect_semantic_or_structural_runaway(placeholder_tbl) == (False, "", None)

    vertical_cjk_cities = "\n".join(_CJK_RUNAWAY_POOL[i : i + 10] for i in range(0, 300, 10))
    assert detect_semantic_or_structural_runaway(vertical_cjk_cities) == (False, "", None)

    # 4. Real repeating substantive unclosed table rows (>=18) MUST abort and preserve preceding unique rows!
    unclosed_rep = (
        "<table><tr><td>唯一首行项目</td><td>888.00</td></tr>"
        + "".join("<tr><td>重复行明细项目</td><td>100.00</td></tr>" for _ in range(20))
    )
    hit_ut, reason_ut, cut_ut = detect_semantic_or_structural_runaway(unclosed_rep)
    assert hit_ut is True and reason_ut == "unclosed_table_row_repeat" and cut_ut is not None
    trimmed_ut = trim_runaway_tail(unclosed_rep, cut_offset=cut_ut)
    assert "唯一首行项目" in trimmed_ut

    # 5. Strict O(N) latency check on adversarial `<` flood & 200KB normal English prose (< 120ms each)
    adv_lt = "<table><tr>" + ("<" * 23_000) + "</tr>"
    t0 = time.perf_counter()
    detect_semantic_or_structural_runaway(adv_lt)
    assert (time.perf_counter() - t0) < 0.12

    big_en = (
        "In our opinion, the consolidated financial statements present fairly in all material respects the financial "
        "position of the Group as at December 31, 2025, and its cash flows for the year then ended.\n"
    ) * 1000
    t1 = time.perf_counter()
    assert detect_semantic_or_structural_runaway(big_en) == (False, "", None)
    assert (time.perf_counter() - t1) < 0.15


def test_portrait_strips_gap_clamping_landscape_rejection_and_finish_reason_propagation() -> None:
    cfg = UzhiOCRLumaConfig(max_page_wall_sec=0.1, max_recovery_calls_per_page=0)
    assert cfg.max_page_wall_sec == 0.2
    assert cfg.max_recovery_calls_per_page == 1

    # 1. Narrow 10px block gaps: strips MUST NOT overlap adjacent layout blocks!
    class _Blk:
        def __init__(self, y1: int, y2: int) -> None:
            self._y1, self._y2 = y1, y2

        def aabb(self, w: int, h: int) -> tuple[float, float, float, float]:
            _ = h
            return (20.0, float(self._y1), float(w - 20), float(self._y2))

    narrow_blocks = [_Blk(50, 790), _Blk(800, 1590), _Blk(1600, 2350)]
    strips = build_portrait_recovery_strips(1600, 2400, narrow_blocks, target_strips=3, pad_px=16)
    assert len(strips) == 3
    assert strips[0][3] <= 800 and strips[1][1] >= 790 and strips[1][3] <= 1600 and strips[2][1] >= 1590

    # 2. Landscape page MUST return [] (never horizontally bisect multi-column spreads)
    assert build_portrait_recovery_strips(2400, 1600, narrow_blocks, target_strips=3) == []

    # 3. `finish_reason="loop_abort"` propagated consistently across is_bad_stage1_output, detect_output_truncation, and Q1
    assert is_bad_stage1_output("正常前缀段落。", finish_reason="loop_abort") == (True, "loop_aborted")
    tr_assess = detect_output_truncation("正常前缀段落。", finish_reason="loop_abort")
    assert tr_assess.is_truncated is True and "finish_reason_loop_abort" in tr_assess.reasons
    ok_abort, dec_abort, _ = verify_q1_blurry_acceptance("原始正文段落。", "原始正文段落，补充清晰内容。", finish_reason="loop_abort")
    assert ok_abort is False and dec_abort == "truncated_loop_abort"


@pytest.mark.asyncio
async def test_invoke_vlm_preserves_finish_reason_and_portrait_strips_reject_degraded_replacement() -> None:
    # 1. `_invoke_vlm` in text_precision_rescue MUST preserve `_VLMText.finish_reason`
    async def _vlm_abort(_im: Image.Image, _p: str, _mt: int) -> _VLMText:
        return _VLMText("截断文本内容", finish_reason="loop_abort")

    raw = await _invoke_vlm(_vlm_abort, Image.new("RGB", (32, 32)), "parse", 1024)
    assert getattr(raw, "finish_reason", "") == "loop_abort"

    # 2. Clean 2,700-char `finish_reason="length"` page with `layout=None` MUST NOT be overwritten by short strips
    #    and MUST NOT lose legitimate repeated clauses to `truncate_tail_repetition_loop`!
    img = Image.new("RGB", (1200, 2000), (255, 255, 255))
    valid_long_md = "\n\n".join(
        f"第{i:02d}项 标的资产代码A{1000 + i * 17}于{2020 + (i % 6)}年{1 + (i % 12)}月确认余额{98765 + i * 321}万元。"
        for i in range(70)
    )
    assert len(valid_long_md) > 2500

    async def _short_vlm(_crop: Image.Image, _p: str, _mt: int, **_kw) -> str:
        return "短"

    eng = AdaptiveHybrid1p5Engine(
        _short_vlm, config=AdaptiveHybridConfig(max_tokens=8192, enable_layout_sidecar=False)
    )
    events: list[dict] = []
    out_md, _ = await eng._run_p1_loop(img, valid_long_md, None, events, finish_reason="length")
    assert len(out_md) >= len(valid_long_md) - 20
    assert not any(ev.get("pillar") == "p1_loop_portrait_strips" and ev.get("accepted") for ev in events)
    assert not any(ev.get("pillar") == "p1_loop_truncate" for ev in events)


@pytest.mark.asyncio
async def test_page_budget_strictly_caps_recovery_calls_wall_clock_and_propagates_cancellation() -> None:
    img = Image.new("RGB", (1200, 2000), (255, 255, 255))
    total_calls = 0

    async def _always_bad_vlm(_crop: Image.Image, _p: str, _mt: int, **_kw) -> _VLMText:
        nonlocal total_calls
        total_calls += 1
        return _VLMText("正常首段。\n\n" + " ".join(_EN_RUNAWAY_WORDS), finish_reason="loop_abort")

    # Strict max_recovery_calls_per_page=1 -> MUST execute Stage-1 (1) + at most 1 recovery call = <= 2 total VLM calls!
    class _DummyLayout:
        def detect(self, _im: Image.Image, conf_threshold: float = 0.3) -> SimpleNamespace:
            _ = conf_threshold
            return SimpleNamespace(blocks=[], blocks_by_category=lambda _c, min_conf=0.0: [])

    eng_cap = AdaptiveHybrid1p5Engine(
        _always_bad_vlm,
        layout_detector=_DummyLayout(),
        config=AdaptiveHybridConfig(
            max_tokens=8192,
            enable_layout_sidecar=True,
            enable_long_page_guard=True,
            max_page_wall_sec=30.0,
            max_recovery_calls_per_page=1,
        ),
    )
    res_cap = await eng_cap.process_page(img)
    assert total_calls <= 2
    assert "正常首段" in res_cap.markdown and "Cathedral" not in res_cap.markdown

    # Wall-clock timeout on pure_1stage cancels hung recovery cleanly & trims runaway tail
    call_idx = 0

    async def _slow_vlm(_crop: Image.Image, _p: str, _mt: int, **_kw) -> str:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return "正常第一阶段段落。\n\n" + " ".join(_EN_RUNAWAY_WORDS)
        await asyncio.sleep(5.0)
        return "永远不应返回"

    eng_slow = AdaptiveHybrid1p5Engine(
        _slow_vlm,
        config=AdaptiveHybridConfig(
            max_tokens=8192,
            enable_layout_sidecar=False,
            enable_long_page_guard=False,
            max_page_wall_sec=0.35,
            max_recovery_calls_per_page=2,
        ),
    )
    res_slow = await eng_slow.process_page(img)
    assert "正常第一阶段段落" in res_slow.markdown and "Cathedral" not in res_slow.markdown
    assert res_slow.elapsed_ms < 2500.0

    # asyncio.CancelledError MUST propagate untouched (never swallowed by _safe_stage)
    async def _cancel_vlm(_crop: Image.Image, _p: str, _mt: int, **_kw) -> str:
        raise asyncio.CancelledError()

    eng_cancel = AdaptiveHybrid1p5Engine(
        _cancel_vlm, config=AdaptiveHybridConfig(max_tokens=8192, enable_layout_sidecar=False)
    )
    with pytest.raises(asyncio.CancelledError):
        await eng_cancel.process_page(img)


@pytest.mark.asyncio
async def test_stream_loop_abort_default_disables_repetition_penalty_retry_and_returns_loop_abort() -> None:
    seen_payloads: list[dict] = []

    async def _handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        lines = [
            f"data: {json.dumps({'choices': [{'delta': {'content': tok}, 'finish_reason': None}]})}"
            for tok in (["正文首段。\n\n"] + ["陈\n\n"] * 20)
        ]
        lines.append("data: [DONE]")
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=("\n\n".join(lines) + "\n\n").encode("utf-8")
        )

    client = UzhiOCRLumaClient(config=UzhiOCRLumaConfig(vllm_url="http://mock-vllm/v1", enable_stream_loop_abort=True))
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http:
        out = await client._call_page_async(
            http, asyncio.Semaphore(1), img, "parse", allow_stream_loop_abort=True
        )
    assert len(seen_payloads) == 1
    assert "repetition_penalty" not in seen_payloads[0]
    assert getattr(out, "finish_reason", "") == "loop_abort"
    assert "正文首段" in str(out)


@pytest.mark.asyncio
async def test_r2_cr_fixes_eviction_split_multilingual_on_latency_and_v150_stage1_budget() -> None:
    # 1. Safe stream eviction across split `</table>` and fenced `<table>` -> MUST NOT false-abort healthy prose!
    prefix_table = (
        "<table>\n<tr><td>项</td><td>1</td></tr>\n"
        + "".join(f"<tr><td>行{i}</td><td>{100 + i}</td></tr>\n" for i in range(90))
        + "</table>\n"
    )
    pad_lines = "".join(f"Note {i:03d}: Consolidated balance sheet item {i * 7} verified accurately.\n" for i in range(95))
    pad_to_split = pad_lines[: max(0, 36_092 - 28_000 - len(prefix_table) + 4)]
    healthy_prose = "".join(
        f"Clause {i:04d}: In our opinion, the consolidated financial statements for unit {i} present fairly in all material respects.\n"
        for i in range(360)
    )
    stream_split = pad_to_split + prefix_table + healthy_prose
    g_split = _StreamLoopGuard()
    for pos in range(0, len(stream_split), 256):
        assert g_split.feed(stream_split[pos : pos + 256]) is False
    assert g_split.aborted is False

    fenced_stream = "```html\n<table><tr><td>demo</td></tr>\n```\n" + healthy_prose
    g_fence = _StreamLoopGuard()
    for pos in range(0, len(fenced_stream), 256):
        assert g_fence.feed(fenced_stream[pos : pos + 256]) is False
    assert g_fence.aborted is False

    # 2. Normal French/Spanish prose MUST NOT trigger `english_word_salad_runaway`; `是/否` placeholder rows MUST NOT abort
    fr_prose = (
        "Les dispositions du présent règlement s'appliquent à toutes les opérations financières réalisées "
        "par la société au cours de l'exercice clos le trente et un décembre conformément aux normes comptables "
        "internationales en vigueur et aux décisions prises par le conseil d'administration pour assurer "
        "la transparence des états consolidés et la continuité de l'exploitation industrielle dans chaque filiale "
        "européenne soumise au contrôle réglementaire annuel des commissaires aux comptes indépendants"
    )
    assert detect_semantic_or_structural_runaway(fr_prose) == (False, "", None)
    assert detect_semantic_or_structural_runaway("<table>" + ("<tr><td>是</td><td>否</td></tr>" * 25)) == (False, "", None)

    # 3. Strict O(N) latency on `>`-less `<` flood (160K) & CJK+100K whitespace (< 100ms each)
    t0 = time.perf_counter()
    detect_semantic_or_structural_runaway("<" * 160_000)
    assert (time.perf_counter() - t0) < 0.10

    t1 = time.perf_counter()
    detect_semantic_or_structural_runaway(("中" * 200) + (" " * 100_000) + "a")
    assert (time.perf_counter() - t1) < 0.08

    # 4. `trim_runaway_tail` MUST NOT leave an odd unmatched `$$` even when `\n\n` follows it
    trimmed_dd = trim_runaway_tail("$$x$$ 1 $$y\n\n" + " ".join(_EN_RUNAWAY_WORDS), cut_offset=13)
    assert trimmed_dd.count("$$") % 2 == 0

    # 5. `truncate_tail_repetition_loop` preserves repeated clean prefix lines after trimming a runaway tail
    clean_rep_prefix = "\n".join(["注：详见附注五相关说明。"] * 6) + "\n\n"
    trimmed_pref = truncate_tail_repetition_loop(clean_rep_prefix + " ".join(_EN_RUNAWAY_WORDS))
    assert trimmed_pref.count("注：详见附注五相关说明。") == 6 and "Cathedral" not in trimmed_pref

    # 6. `_PageBudget` strictly caps `v150_visual_pipeline` VLM calls AND `adaptive_1p5` Stage-1 wall-clock timeout!
    img = Image.new("RGB", (1600, 1200), (255, 255, 255))
    v150_calls = 0

    async def _v150_vlm(_crop: Image.Image, _p: str, _mt: int, **_kw) -> str:
        nonlocal v150_calls
        v150_calls += 1
        return "<table><tr><td>A</td><td>1</td></tr></table>\n\n<table><tr><td>B</td><td>2</td></tr></table>"

    class _TwoTableLayout:
        def detect(self, _im: Image.Image, conf_threshold: float = 0.3) -> SimpleNamespace:
            _ = conf_threshold
            from uzhi_ocr_luma.pp_doclayout_v4 import DeformPrediction, LayoutPageResult, PPDocLayoutV4Block

            blks = [
                PPDocLayoutV4Block(label="table", category="table", confidence=0.9, polygon=((20, 20), (780, 20), (780, 560), (20, 560)), reading_order_rank=0),
                PPDocLayoutV4Block(label="table", category="table", confidence=0.9, polygon=((820, 20), (1580, 20), (1580, 560), (820, 560)), reading_order_rank=1),
            ]
            return LayoutPageResult(blocks=blks, deform=DeformPrediction(), image_width=1600, image_height=1200)

    eng_v150 = AdaptiveHybrid1p5Engine(
        _v150_vlm,
        layout_detector=_TwoTableLayout(),
        config=AdaptiveHybridConfig(
            max_tokens=8192,
            enable_layout_sidecar=True,
            enable_zero_lora_v150_weapons=True,
            max_recovery_calls_per_page=1,
        ),
    )
    res_v150 = await eng_v150.process_page(img)
    assert v150_calls <= 2 and res_v150.vlm_calls <= 2

    # Stage-1 wall-clock timeout on adaptive_1p5 raises TimeoutError within budget (does NOT hang 2s)
    async def _hang_s1(_crop: Image.Image, _p: str, _mt: int, **_kw) -> str:
        await asyncio.sleep(2.0)
        return "late"

    eng_s1 = AdaptiveHybrid1p5Engine(
        _hang_s1,
        layout_detector=_TwoTableLayout(),
        config=AdaptiveHybridConfig(enable_layout_sidecar=True, max_page_wall_sec=0.25),
    )
    t_s1 = time.perf_counter()
    with pytest.raises(asyncio.TimeoutError):
        await eng_s1.process_page(img)
    assert (time.perf_counter() - t_s1) < 1.0

    # 7. Fenced `<table>` straddling 36KB eviction boundary & `~~~` fence MUST NOT false-abort,
    #    and strict 3-arg VLMCallable inside v150_visual_pipeline MUST NOT raise TypeError!
    straddle_fence = (
        "```html\n<table>\n"
        + ("<tr><td>示例行</td><td>1</td></tr>\n" * 400)
        + "</table>\n```\n"
        + healthy_prose
    )
    g_sf = _StreamLoopGuard()
    for pos in range(0, len(straddle_fence), 256):
        assert g_sf.feed(straddle_fence[pos : pos + 256]) is False
    assert g_sf.aborted is False
    assert detect_semantic_or_structural_runaway(
        "~~~html\n<table>" + ("<tr><td>示例行</td><td>1</td></tr>" * 40) + "</table>\n~~~\n"
    ) == (False, "", None)

    async def _strict_3arg_vlm(_crop: Image.Image, _p: str, _mt: int) -> str:
        return "<table><tr><td>A</td><td>1</td></tr></table>\n\n<table><tr><td>B</td><td>2</td></tr></table>"

    eng_3arg = AdaptiveHybrid1p5Engine(
        _strict_3arg_vlm,
        layout_detector=_TwoTableLayout(),
        config=AdaptiveHybridConfig(enable_layout_sidecar=True, enable_zero_lora_v150_weapons=True),
    )
    res_3arg = await eng_3arg.process_page(img)
    assert not any(ev.get("error") == "TypeError" for ev in res_3arg.events)

    # 8. R4/R5 adversarial fence & budget closures:
    #    (a) Literal unmatched ``` inside ~~~ fence AND 4-backtick fence wrapping ``` MUST NOT mask runaway text,
    #        unmatched ~~~ before valid ```html table MUST NOT blind masking, AND 264KB adversarial input stays O(N) (<50ms)!
    nested_fence = f"~~~\nliteral ``` marker inside tilde\n~~~\n{' '.join(_EN_RUNAWAY_WORDS)}\n```\n"
    hit_nf, reason_nf, _ = detect_semantic_or_structural_runaway(nested_fence)
    assert hit_nf is True and reason_nf == "english_word_salad_runaway"

    four_bt = f"````markdown\n```python\nx = 1\n```\n````\n{' '.join(_EN_RUNAWAY_WORDS)}\n```\n"
    hit_4b, reason_4b, _ = detect_semantic_or_structural_runaway(four_bt)
    assert hit_4b is True and reason_4b == "english_word_salad_runaway"

    unmatched_before_valid = "~~~\nunclosed tilde opener\n```html\n<table>\n" + ("a b c d e f\n" * 3000) + "```\n"
    assert detect_semantic_or_structural_runaway(unmatched_before_valid) == (False, "", None)

    t_adv = time.perf_counter()
    adv_fence = ("~~~\n~~~\n" * 8000) + ("x" * 200_000) + "```"
    detect_semantic_or_structural_runaway(adv_fence)
    assert (time.perf_counter() - t_adv) < 0.08

    #    (b) CommonMark <=3 spaces, inline ```code```, 4-backtick nested ```python```, and outer <table> + >24KB fence with stray </table>!
    g_cm = _StreamLoopGuard()
    assert g_cm._extract_fence_marker("    ```python") is None
    assert g_cm._extract_fence_marker("```inline code```") is None
    assert g_cm._extract_fence_marker("   ```python") == "```"
    assert g_cm._extract_fence_marker("~~~html") == "~~~"
    outer_tbl_stray_close = (
        "<table>\n<tr><td>header</td></tr>\n````markdown\n```python\nx = 1\n```\n"
        + "".join(f"line_{i:04d}: sample code commentary block {i}.\n" for i in range(650))
        + "</table>\n<table><tr><td>x</td></tr>\n````\n"
    )
    for pos in range(0, len(outer_tbl_stray_close), 512):
        g_cm.feed(outer_tbl_stray_close[pos : pos + 512])
    assert g_cm._in_fence is None and g_cm._in_table == 1

    #    (c) _PageBudget.external_calls deducts from remaining_calls() and enforces unified try_consume() cap!
    from uzhi_ocr_luma.adaptive_hybrid_1p5 import _PageBudget, _PageBudgetExhaustedError

    b = _PageBudget(deadline=time.perf_counter() + 60.0, max_calls=4, used_calls=2, external_calls=2)
    assert b.remaining_calls() == 0
    with pytest.raises(_PageBudgetExhaustedError):
        b.try_consume()
