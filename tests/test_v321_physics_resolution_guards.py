"""Unit & integration tests for v3.6.0-Unified pure-physics resolution guards & formula-swallow guard."""

from __future__ import annotations

import asyncio
import importlib.util
import time
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from uzhi_ocr_luma import __version__
from uzhi_ocr_luma.adaptive_hybrid_1p5 import AdaptiveHybrid1p5Engine, AdaptiveHybridConfig
from uzhi_ocr_luma.client import UzhiOCRLumaClient
from uzhi_ocr_luma.config import UzhiOCRLumaConfig
from uzhi_ocr_luma.physics_resolution_guards import (
    check_formula_swallow_violation,
    compute_2mp_formula_upscale_size,
    count_display_formulas_outside_tables,
    should_accept_2mp_formula_upscale,
    should_accept_nyquist_38mp_table,
)
from uzhi_ocr_luma.pp_doclayout_v4 import LayoutPageResult, PPDocLayoutV4Block

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(name: str, rel_path: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_layout(width: int, height: int, blocks: list[PPDocLayoutV4Block]) -> LayoutPageResult:
    return LayoutPageResult(blocks=blocks, deform=None, image_width=width, image_height=height, elapsed_ms=1.0)


def _block(category: str, x1: float, y1: float, x2: float, y2: float, conf: float = 0.9, rank: int = 0) -> PPDocLayoutV4Block:
    return PPDocLayoutV4Block(
        category=category,
        confidence=conf,
        polygon=((x1, y1), (x2, y1), (x2, y2), (x1, y2)),
        reading_order_rank=rank,
        label=category,
    )


def test_formula_swallow_edge_cases_and_linear_redos() -> None:
    tbl = "<table><tr><td>$$inside_tbl=1$$</td></tr></table >"
    code = "```latex\n$$inside_code=2$$\n\\[inside_code_bracket=3\\]\n```"
    escaped = r"Price is \$$100\$$ and literal \\[not_math\\]"
    adjacent_inline = "Inline $a$$b$ and $c$$d$ must stay inline."
    real_fms = "Display 1:\n$$a \\\\ b$$\nDisplay 2:\n\\[E = mc^2\\]"
    md = "\n\n".join([tbl, code, escaped, adjacent_inline, real_fms])

    assert count_display_formulas_outside_tables(md) == 2

    violated, prev_n, next_n = check_formula_swallow_violation(md, "\n\n".join([tbl, code, escaped, adjacent_inline]))
    assert (violated, prev_n, next_n) == (True, 2, 0)

    # Normalizing `$$` inside `<td>` to inline `$` must NOT trigger formula_swallow_guard
    tbl_norm = "<table><tr><td>$inside_tbl=1$</td></tr></table>"
    assert check_formula_swallow_violation(
        "\n\n".join([tbl, real_fms]), "\n\n".join([tbl_norm, real_fms])
    ) == (False, 2, 2)

    # Same-line bare currency `$` and inline escaped `\$` must NEVER swallow trailing `$$...$$`
    assert count_display_formulas_outside_tables("Price is $5. Then $$x=1$$") == 1
    assert count_display_formulas_outside_tables(r"$a \$ b$ and $$c=1$$") == 1

    # Linear ReDoS guard: 10,000 unclosed `<table a=1>` tags and 10,000 unclosed `\[` must complete < 500ms
    table_bomb = "<table a=1>" * 10_000 + "$$x=1$$"
    t0 = time.perf_counter()
    assert count_display_formulas_outside_tables(table_bomb) == 1
    assert (time.perf_counter() - t0) < 0.5

    bracket_bomb = r"\[ " * 10_000 + "$$y=2$$"
    t1 = time.perf_counter()
    assert count_display_formulas_outside_tables(bracket_bomb) == 1
    assert (time.perf_counter() - t1) < 0.5


def test_2mp_upscale_sizing_and_acceptance_gates() -> None:
    # 1.75MP scan -> 1.5x upscale; 4K 8.3MP photo -> None; extreme strip -> capped by max_edge
    assert compute_2mp_formula_upscale_size(1240, 1754) == (1860, 2631, 1.5)
    assert compute_2mp_formula_upscale_size(2160, 3840) is None
    assert compute_2mp_formula_upscale_size(800, 600) is None
    assert compute_2mp_formula_upscale_size(100, 15_000) is None  # 15000 already > max_edge=8192

    tbl = "<table><tr><td>A</td><td>100</td></tr><tr><td>B</td><td>200</td></tr></table>"
    cur_md = f"Theorem 1.\n\n$$x^2 + y^2 = z^2$$\n\n{tbl}"

    # Accept clean enhancement
    assert should_accept_2mp_formula_upscale(
        cur_md, f"Theorem 1.\n\n$$x^2 + y^2 = z^2$$\n\n$$z > 0$$\n\n{tbl}",
        cand_loop=False, cand_unclosed=False, cand_tables_valid=True,
    ) == (True, "accepted")

    # Reject outside-table drop even if candidate adds `$$` inside `<td>`
    smuggled_tbl = "<table><tr><td>$$x^2$$</td><td>100</td></tr><tr><td>B</td><td>200</td></tr></table>"
    assert should_accept_2mp_formula_upscale(
        cur_md, f"Theorem 1. Long replacement text to pass length gate.\n\n{smuggled_tbl}",
        cand_loop=False, cand_unclosed=False, cand_tables_valid=True,
    ) == (False, "dropped_display_formulas")

    # Do NOT reject normalizing `<td>$$x$$</td>` -> `<td>$x$</td>`
    cur_with_td_fm = "Theorem 1.\n\n$$a=1$$\n\n<table><tr><td>$$x$$</td><td>100</td></tr></table>"
    cand_td_norm = "Theorem 1.\n\n$$a=1$$\n\n<table><tr><td>$x$</td><td>100</td></tr></table>"
    assert should_accept_2mp_formula_upscale(
        cur_with_td_fm, cand_td_norm, cand_loop=False, cand_unclosed=False, cand_tables_valid=True
    ) == (True, "accepted")

    # Reject severely truncated single table even if whole page passes 85% length
    long_prose = "Introductory mathematical exposition paragraph. " * 20
    big_tbl = "<table>" + "".join(f"<tr><td>Row{i}</td><td>{i * 10}</td></tr>" for i in range(6)) + "</table>"
    short_tbl = "<table><tr><td>Row0</td><td>0</td></tr></table>"
    assert should_accept_2mp_formula_upscale(
        f"{long_prose}\n\n$$a=b$$\n\n{big_tbl}",
        f"{long_prose}\n\n$$a=b$$\n\n{short_tbl}",
        cand_loop=False, cand_unclosed=False, cand_tables_valid=True,
    ) == (False, "table_truncated_vs_s1")


def test_nyquist_38mp_gate_semantics() -> None:
    s1 = "<table><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr></table>"
    lp = "<table><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr><tr><td>C</td><td>3</td></tr></table>"

    assert should_accept_nyquist_38mp_table(
        s1, lp, lp_valid=True, lp_ragged=False, lp_loop=False, lp_rows=3, lp_cols=2, lp_nonempty=6,
        token_f1=0.78, rb_avail=True, rb_delta=0.052, hyb_delta=0.021, cand_col_collapse=False,
    ) == (True, "accepted")

    assert should_accept_nyquist_38mp_table(
        s1, lp, lp_valid=True, lp_ragged=False, lp_loop=False, lp_rows=3, lp_cols=2, lp_nonempty=6,
        token_f1=0.78, rb_avail=True, rb_delta=0.030, hyb_delta=0.010, cand_col_collapse=False,
    ) == (False, "rb_visual_not_better")

    assert should_accept_nyquist_38mp_table(
        s1, lp, lp_valid=True, lp_ragged=False, lp_loop=False, lp_rows=3, lp_cols=2, lp_nonempty=6,
        token_f1=0.78, rb_avail=False, rb_delta=0.0, hyb_delta=0.0, cand_col_collapse=False, s1_loop=True,
    ) == (True, "s1_loop_rescue")


def test_config_profiles_env_vars_and_client_forwarding(monkeypatch: pytest.MonkeyPatch) -> None:
    assert __version__ == "3.2.2"
    # Default-OFF across ALL 4 production serve_profiles
    for prof in ("standard", "production_1p5", "lean_fast", "high_precision_table"):
        cfg = UzhiOCRLumaConfig(serve_profile=prof)
        assert cfg.enable_p5_2mp_formula_upscale is False
        assert cfg.enable_p3_nyquist_38mp_table is False

    # Env vars opt-in works cleanly
    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_P5_2MP_FORMULA_UPSCALE", "1")
    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_P3_NYQUIST_38MP_TABLE", "true")
    cfg_env = UzhiOCRLumaConfig()
    assert cfg_env.enable_p5_2mp_formula_upscale is True
    assert cfg_env.enable_p3_nyquist_38mp_table is True

    # Verify UzhiOCRLumaClient forwards both flags + table_visual_scorer_override into AdaptiveHybrid1p5Engine
    captured: dict[str, Any] = {}

    class _SpyEngine:
        def __init__(self, vlm_fn: Any, **kwargs: Any) -> None:
            captured.update(kwargs)

        async def process_page(self, img: Image.Image) -> Any:
            return type(
                "_FakePage",
                (),
                {
                    "markdown": "ok",
                    "mode": "adaptive_1p5",
                    "refined": False,
                    "vlm_calls": 1,
                    "parallel_overlapped": False,
                    "layout_ms": 0.0,
                    "stage1_vlm_ms": 1.0,
                    "refine_vlm_ms": 0.0,
                    "elapsed_ms": 1.0,
                    "events": [],
                    "layout_result": None,
                },
            )()

    monkeypatch.setattr("uzhi_ocr_luma.adaptive_hybrid_1p5.AdaptiveHybrid1p5Engine", _SpyEngine)
    custom_scorer = lambda *_a, **_kw: []  # noqa: E731
    client = UzhiOCRLumaClient(
        UzhiOCRLumaConfig(
            pipeline_mode="adaptive_1p5",
            enable_p5_2mp_formula_upscale=True,
            enable_p3_nyquist_38mp_table=True,
        ),
        table_visual_scorer_override=custom_scorer,
    )
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    try:
        asyncio.run(client._parse_page_adaptive_1p5_async(None, asyncio.Semaphore(1), img, "prompt"))
    finally:
        img.close()
    assert captured["config"].enable_p5_2mp_formula_upscale is True
    assert captured["config"].enable_p3_nyquist_38mp_table is True
    assert captured["table_visual_scorer"] is custom_scorer


def test_engine_p5_2mp_upscale_optin_and_size_gating() -> None:
    vlm_sizes: list[tuple[int, int]] = []

    async def fake_vlm(img: Image.Image, prompt: str, max_tokens: int) -> str:
        vlm_sizes.append(img.size)
        return "Header\n\n$$a^2 + b^2 = c^2$$\n\n$$c = \\sqrt{a^2 + b^2}$$"

    im_2mp = Image.new("RGB", (1240, 1754), (255, 255, 255))
    im_4k = Image.new("RGB", (2160, 3840), (255, 255, 255))
    try:
        lay_2mp = _make_layout(1240, 1754, [_block("display_formula", 100, 100, 900, 260)])
        lay_4k = _make_layout(2160, 3840, [_block("display_formula", 100, 100, 900, 260)])

        # OFF -> 0 calls
        eng_off = AdaptiveHybrid1p5Engine(fake_vlm, config=AdaptiveHybridConfig(enable_p5_2mp_formula_upscale=False))
        md_off, calls_off = asyncio.run(eng_off._run_p5_2mp_formula_upscale(im_2mp, "Header\n\n$$a=b$$", lay_2mp, []))
        assert calls_off == 0 and md_off == "Header\n\n$$a=b$$"

        # ON + 4K -> 0 calls
        eng_on = AdaptiveHybrid1p5Engine(fake_vlm, config=AdaptiveHybridConfig(enable_p5_2mp_formula_upscale=True))
        _, calls_4k = asyncio.run(eng_on._run_p5_2mp_formula_upscale(im_4k, "Header\n\n$$a=b$$", lay_4k, []))
        assert calls_4k == 0

        # ON + 2MP -> upscales 1.5x and accepts
        evs: list[dict[str, Any]] = []
        md_up, calls_up = asyncio.run(eng_on._run_p5_2mp_formula_upscale(im_2mp, "Header\n\n$$a^2 + b^2 = c^2$$", lay_2mp, evs))
        assert calls_up == 1 and vlm_sizes == [(1860, 2631)]
        assert "sqrt" in md_up and evs[-1]["accepted"] is True
    finally:
        im_2mp.close()
        im_4k.close()


def test_real_run_p3_tables_nyquist_di_negative_controls_and_crash_isolation() -> None:
    s1_tbl = "<table><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr></table>"
    lp_tbl = "<table><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr><tr><td>C</td><td>3</td></tr></table>"
    cur_md = f"Heading\n\n$$E = mc^2$$\n\n{s1_tbl}"

    vlm_calls: list[tuple[int, int]] = []
    scorer_calls = 0

    async def fake_vlm(img: Image.Image, prompt: str, max_tokens: int) -> str:
        vlm_calls.append(img.size)
        return f"Heading\n\n$$E = mc^2$$\n\n{lp_tbl}"

    def good_scorer(_crop: Image.Image, _v1: str, _cands: list[str]) -> list[dict[str, Any]]:
        nonlocal scorer_calls
        scorer_calls += 1
        return [{"rb_available": True, "rb_delta": 0.055, "cand_hyb": 0.88, "v1_hyb": 0.84, "cand_col_collapse": False}]

    base_cfg = dict(
        enable_p3a_split_unify=False,
        enable_p3b_missed_table_only=False,
        enable_p3b_merged_table_split=False,
        enable_p3c_broadsheet_clusters=False,
        enable_p3c_vertical_bands=False,
        enable_p3c_crop_upgrade=False,
        enable_p3d_ragged_fullpage=False,
        enable_p3e_rotated_table_upright=False,
        enable_v150_renderback_table_rescue=False,
        enable_zero_lora_v150_weapons=False,
        enable_prose_byte_lock=True,
    )
    im_4k = Image.new("RGB", (2160, 3840), (255, 255, 255))
    im_2mp = Image.new("RGB", (1240, 1754), (255, 255, 255))
    try:
        lay_4k = _make_layout(2160, 3840, [_block("table", 100, 400, 2000, 1200)])
        lay_2mp = _make_layout(1240, 1754, [_block("table", 100, 400, 1100, 1200)])

        # 1. 4K + OFF -> NO-OP
        eng_off = AdaptiveHybrid1p5Engine(fake_vlm, config=AdaptiveHybridConfig(enable_p3_nyquist_38mp_table=False, **base_cfg), table_visual_scorer=good_scorer)
        md_off, c_off = asyncio.run(eng_off._run_p3_tables(im_4k, cur_md, lay_4k, []))
        assert c_off == 0 and md_off == cur_md and scorer_calls == 0

        # 2. 2MP + ON -> NO-OP
        eng_on = AdaptiveHybrid1p5Engine(fake_vlm, config=AdaptiveHybridConfig(enable_p3_nyquist_38mp_table=True, **base_cfg), table_visual_scorer=good_scorer)
        md_2mp, c_2mp = asyncio.run(eng_on._run_p3_tables(im_2mp, cur_md, lay_2mp, []))
        assert c_2mp == 0 and md_2mp == cur_md and scorer_calls == 0

        # 3. 4K + ON -> uses injected `table_visual_scorer` DI (zero global monkeypatch!) and upgrades table
        evs_ok: list[dict[str, Any]] = []
        md_ok, c_ok = asyncio.run(eng_on._run_p3_tables(im_4k, cur_md, lay_4k, evs_ok))
        assert c_ok == 1 and scorer_calls == 1 and lp_tbl in md_ok and "$$E = mc^2$$" in md_ok
        assert vlm_calls[0][0] * vlm_calls[0][1] <= 3_850_000

        # 4. Scorer empty `[]` and scorer exception do NOT crash `_run_p3_tables`
        eng_empty = AdaptiveHybrid1p5Engine(fake_vlm, config=AdaptiveHybridConfig(enable_p3_nyquist_38mp_table=True, **base_cfg), table_visual_scorer=lambda *_: [])
        md_empty, c_empty = asyncio.run(eng_empty._run_p3_tables(im_4k, cur_md, lay_4k, []))
        assert c_empty == 1 and md_empty == cur_md

        def boom_scorer(*_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            raise RuntimeError("simulated render-back failure")

        evs_err: list[dict[str, Any]] = []
        eng_err = AdaptiveHybrid1p5Engine(fake_vlm, config=AdaptiveHybridConfig(enable_p3_nyquist_38mp_table=True, **base_cfg), table_visual_scorer=boom_scorer)
        md_err, c_err = asyncio.run(eng_err._run_p3_tables(im_4k, cur_md, lay_4k, evs_err))
        assert c_err == 1 and md_err == cur_md
        assert any(e.get("reason") == "scorer_error:RuntimeError" for e in evs_err)
    finally:
        im_4k.close()
        im_2mp.close()


def test_p3a_split_unify_blocks_inter_table_formula_swallow() -> None:
    t1 = "<table><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr></table>"
    t2 = "<table><tr><td>C</td><td>3</td></tr><tr><td>D</td><td>4</td></tr></table>"
    merged = (
        "<table><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr>"
        "<tr><td>C</td><td>3</td></tr><tr><td>D</td><td>4</td></tr></table>"
    )
    cur_md = f"{t1}\n\n$$x + y = 1$$\n\n{t2}"

    async def fake_vlm(_img: Image.Image, _prompt: str, _max_tokens: int) -> str:
        return merged

    cfg = AdaptiveHybridConfig(
        enable_p3a_split_unify=True,
        enable_p3b_missed_table_only=False,
        enable_p3b_merged_table_split=False,
        enable_p3c_broadsheet_clusters=False,
        enable_p3c_vertical_bands=False,
        enable_p3c_crop_upgrade=False,
        enable_p3d_ragged_fullpage=False,
        enable_p3e_rotated_table_upright=False,
        enable_v150_renderback_table_rescue=False,
        enable_zero_lora_v150_weapons=False,
    )
    eng = AdaptiveHybrid1p5Engine(fake_vlm, config=cfg)
    im = Image.new("RGB", (1200, 1600), (255, 255, 255))
    try:
        lay = _make_layout(1200, 1600, [_block("table", 80, 100, 1100, 1400, conf=0.92)])
        evs: list[dict[str, Any]] = []
        out_md, calls = asyncio.run(eng._run_p3_tables(im, cur_md, lay, evs))
        assert calls >= 1
        assert "$$x + y = 1$$" in out_md
        assert out_md == cur_md
        assert any(e.get("pillar") == "formula_swallow_guard" and e.get("reverted") == "p3a_split_unify" for e in evs)
    finally:
        im.close()


def test_eval_scripts_optin_flags_and_worker_propagation(tmp_path: Path) -> None:
    odb = _load_script_module("eval_omnidocbench_test", "scripts/eval_omnidocbench.py")
    real5 = _load_script_module("eval_real5_test", "scripts/eval_real5.py")

    p_odb = odb.build_parser()
    args_off = p_odb.parse_args(["--images", str(tmp_path), "--output", str(tmp_path / "out")])
    assert args_off.enable_p5_2mp_formula_upscale is False
    assert args_off.enable_p3_nyquist_38mp_table is False
    cfg_off = odb.resolve_eval_config(args_off)
    assert cfg_off.enable_p5_2mp_formula_upscale is False
    assert cfg_off.enable_p3_nyquist_38mp_table is False

    args_on = p_odb.parse_args(
        ["--images", str(tmp_path), "--output", str(tmp_path / "out"), "--enable-p5-2mp-formula-upscale", "--enable-p3-nyquist-38mp-table"]
    )
    cfg_on = odb.resolve_eval_config(args_on)
    assert cfg_on.enable_p5_2mp_formula_upscale is True
    assert cfg_on.enable_p3_nyquist_38mp_table is True
    cmd = odb._build_worker_cmd(args_on, names_txt=tmp_path / "n.txt", summary_out=tmp_path / "s.json", vllm_url="http://127.0.0.1:8096/v1")
    assert "--enable-p5-2mp-formula-upscale" in cmd and "--enable-p3-nyquist-38mp-table" in cmd

    p_r5 = real5.build_parser()
    r5_off = p_r5.parse_args(["--dataset-root", str(tmp_path), "--output", str(tmp_path / "r5")])
    assert r5_off.enable_p5_2mp_formula_upscale is False and r5_off.enable_p3_nyquist_38mp_table is False
    r5_on = p_r5.parse_args(
        ["--dataset-root", str(tmp_path), "--output", str(tmp_path / "r5"), "--enable-p5-2mp-formula-upscale", "--enable-p3-nyquist-38mp-table"]
    )
    assert r5_on.enable_p5_2mp_formula_upscale is True and r5_on.enable_p3_nyquist_38mp_table is True
