"""Unit & regression tests for v3.2.3:
1. ``high_precision_table`` profile defaults: ``enable_financial_table_fastpath=False`` and
   ``v150_max_table_rescue_calls_per_page=0`` (uncapped), while preserving ``standard`` /
   ``production_1p5`` / ``lean_fast`` defaults and explicit constructor/env overrides.
2. Non-vacuous paired behavioral A/B: on a genuine 15-row empty-padded Chinese financial
   section table where ``is_benign_financial_section_table(...)`` is ``True``, the old
   ``fastpath=True`` path exempts the table in 1 call (``v321_financial_section_fastpath``),
   whereas the ``v3.2.3`` ``high_precision_table`` config executes Stage-3 + Stage-4B without
   exemption or deferral, and visits all 5 tables on a 5-table page without a 4-call cap.
3. Offline evaluation ``max_page_wall_sec`` alignment & finite-float validation across
   ``UzhiOCRLumaConfig``, ``scripts/eval_omnidocbench.py``, ``scripts/eval_dp_bench.py``,
   and ``scripts/eval_real5.py``.
"""

from __future__ import annotations

import importlib.util
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from uzhi_ocr_luma import UzhiOCRLumaClient, UzhiOCRLumaConfig, __version__
from uzhi_ocr_luma.adaptive_hybrid_1p5 import (
    AdaptiveHybrid1p5Engine,
    AdaptiveHybridConfig,
    AdaptiveHybridPageResult,
)
from uzhi_ocr_luma.financial_table_fastpath import is_benign_financial_section_table
from uzhi_ocr_luma.pp_doclayout_v4 import LayoutPageResult, PPDocLayoutV4Block
from uzhi_ocr_luma.zero_lora_v150_pipeline import run_v150_renderback_table_rescue


def _load_script(name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rect_block(category: str, x1: int, y1: int, x2: int, y2: int, rank: int = 0) -> PPDocLayoutV4Block:
    return PPDocLayoutV4Block(
        category=category,
        confidence=0.96,
        polygon=((float(x1), float(y1)), (float(x2), float(y1)), (float(x2), float(y2)), (float(x1), float(y2))),
        reading_order_rank=rank,
    )


def _build_15row_financial_section_table() -> str:
    rows = [
        "<tr><td>财务指标</td><td>2023A</td><td>2024E</td><td>2025E</td></tr>",
        "<tr><td>成长性</td><td></td><td></td><td></td></tr>",
        "<tr><td>营业收入增速</td><td>15.2%</td><td>18.4%</td><td>20.1%</td></tr>",
        "<tr><td>营业利润增速</td><td>14.1%</td><td>17.5%</td><td>19.8%</td></tr>",
        "<tr><td>归母净利润增速</td><td>12.0%</td><td>16.8%</td><td>19.5%</td></tr>",
        "<tr><td>扣非净利润增速</td><td>11.5%</td><td>16.2%</td><td>18.9%</td></tr>",
        "<tr><td>总资产增速</td><td>9.8%</td><td>11.2%</td><td>12.6%</td></tr>",
        "<tr><td>净资产增速</td><td>10.4%</td><td>12.1%</td><td>13.4%</td></tr>",
        "<tr><td>盈利能力</td><td></td><td></td><td></td></tr>",
        "<tr><td>销售毛利率</td><td>42.1%</td><td>43.0%</td><td>43.8%</td></tr>",
        "<tr><td>销售净利率</td><td>18.4%</td><td>19.1%</td><td>19.9%</td></tr>",
        "<tr><td>加权ROE</td><td>15.6%</td><td>16.3%</td><td>17.2%</td></tr>",
        "<tr><td>投入资本回报率ROIC</td><td>13.2%</td><td>14.0%</td><td>14.8%</td></tr>",
        "<tr><td>期间费用率</td><td>21.3%</td><td>20.8%</td><td>20.1%</td></tr>",
        "<tr><td>研发费用率</td><td>8.5%</td><td>8.7%</td><td>8.9%</td></tr>",
    ]
    return "<table>" + "".join(rows) + "</table>"


def test_v323_version_ssot_matches_pyproject() -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"), flags=re.M)
    assert m is not None
    assert m.group(1) == __version__ == "3.4.0"


def test_high_precision_table_defaults_env_profiles_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "UZHI_OCR_LUMA_PROFILE",
        "UZHI_OCR_LUMA_SERVE_PROFILE",
        "UZHI_OCR_LUMA_ENABLE_FINANCIAL_TABLE_FASTPATH",
        "UZHI_OCR_LUMA_V150_MAX_TABLE_RESCUE_CALLS_PER_PAGE",
        "UZHI_OCR_LUMA_MAX_PAGE_WALL_SEC",
        "UZHI_OCR_LUMA_TIMEOUT_SEC",
    ):
        monkeypatch.delenv(key, raising=False)

    # 1. high_precision_table defaults: fastpath OFF, rescue call cap uncapped (0), online wall default 90.0s
    hp = UzhiOCRLumaConfig(serve_profile="high_precision_table")
    assert hp.enable_financial_table_fastpath is False
    assert hp.v150_max_table_rescue_calls_per_page == 0
    assert hp.max_page_wall_sec == 90.0

    # 2. Env-driven profile selection (UZHI_OCR_LUMA_PROFILE and legacy UZHI_OCR_LUMA_SERVE_PROFILE)
    monkeypatch.setenv("UZHI_OCR_LUMA_PROFILE", "high_precision_table")
    hp_from_env = UzhiOCRLumaConfig()
    assert hp_from_env.serve_profile == "high_precision_table"
    assert hp_from_env.enable_financial_table_fastpath is False
    assert hp_from_env.v150_max_table_rescue_calls_per_page == 0
    monkeypatch.delenv("UZHI_OCR_LUMA_PROFILE", raising=False)

    monkeypatch.setenv("UZHI_OCR_LUMA_SERVE_PROFILE", "high_precision_table")
    hp_from_legacy_env = UzhiOCRLumaConfig()
    assert hp_from_legacy_env.serve_profile == "high_precision_table"
    assert hp_from_legacy_env.enable_financial_table_fastpath is False
    assert hp_from_legacy_env.v150_max_table_rescue_calls_per_page == 0
    monkeypatch.delenv("UZHI_OCR_LUMA_SERVE_PROFILE", raising=False)

    # 3. Other profiles keep fastpath ON by default and rescue cap uncapped (0)
    for prof in ("standard", "production_1p5", "lean_fast"):
        cfg = UzhiOCRLumaConfig(serve_profile=prof)
        assert cfg.enable_financial_table_fastpath is True
        assert cfg.v150_max_table_rescue_calls_per_page == 0
        assert cfg.max_page_wall_sec == 90.0

    # 4. Explicit constructor opt-in/opt-out works cleanly in both directions
    hp_optin = UzhiOCRLumaConfig(
        serve_profile="high_precision_table",
        enable_financial_table_fastpath=True,
        v150_max_table_rescue_calls_per_page=4,
    )
    assert hp_optin.enable_financial_table_fastpath is True
    assert hp_optin.v150_max_table_rescue_calls_per_page == 4

    std_optout = UzhiOCRLumaConfig(serve_profile="standard", enable_financial_table_fastpath=False)
    assert std_optout.enable_financial_table_fastpath is False

    # 5. Explicit env vars override high_precision_table defaults; whitespace-only env falls back to profile default
    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_FINANCIAL_TABLE_FASTPATH", "1")
    monkeypatch.setenv("UZHI_OCR_LUMA_V150_MAX_TABLE_RESCUE_CALLS_PER_PAGE", "6")
    hp_env = UzhiOCRLumaConfig(serve_profile="high_precision_table")
    assert hp_env.enable_financial_table_fastpath is True
    assert hp_env.v150_max_table_rescue_calls_per_page == 6

    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_FINANCIAL_TABLE_FASTPATH", "   ")
    monkeypatch.delenv("UZHI_OCR_LUMA_V150_MAX_TABLE_RESCUE_CALLS_PER_PAGE", raising=False)
    assert UzhiOCRLumaConfig(serve_profile="high_precision_table").enable_financial_table_fastpath is False
    assert UzhiOCRLumaConfig(serve_profile="standard").enable_financial_table_fastpath is True

    # 6. Non-finite / non-positive timeout_sec and non-finite max_page_wall_sec fail fast
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="max_page_wall_sec"):
            UzhiOCRLumaConfig(max_page_wall_sec=bad)
        with pytest.raises(ValueError, match="timeout_sec"):
            UzhiOCRLumaConfig(timeout_sec=bad)
    with pytest.raises(ValueError, match="timeout_sec"):
        UzhiOCRLumaConfig(timeout_sec=0.0)
    monkeypatch.setenv("UZHI_OCR_LUMA_MAX_PAGE_WALL_SEC", "nan")
    with pytest.raises(ValueError, match="max_page_wall_sec"):
        UzhiOCRLumaConfig()
    monkeypatch.delenv("UZHI_OCR_LUMA_MAX_PAGE_WALL_SEC", raising=False)


@pytest.mark.asyncio
async def test_hp_config_paired_ab_non_vacuous_exemption_and_uncapped_5_table_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hp = UzhiOCRLumaConfig(serve_profile="high_precision_table", enable_layout_sidecar=False, strict_runtime_deps=False)
    assert hp.enable_financial_table_fastpath is False
    assert hp.v150_max_table_rescue_calls_per_page == 0

    # Verify UzhiOCRLumaClient forwards hp's fastpath=False and cap=0 into AdaptiveHybridConfig
    captured_cfgs: list[AdaptiveHybridConfig] = []

    class _SpyEngine:
        def __init__(self, _vlm_fn: Any, *, config: AdaptiveHybridConfig, **_kw: Any) -> None:
            captured_cfgs.append(config)

        async def process_page(self, _im: Image.Image) -> AdaptiveHybridPageResult:
            return AdaptiveHybridPageResult(markdown="ok", mode="adaptive_1p5", refined=False, vlm_calls=1)

    with monkeypatch.context() as mp:
        mp.setattr("uzhi_ocr_luma.adaptive_hybrid_1p5.AdaptiveHybrid1p5Engine", _SpyEngine)
        probe_im = Image.new("RGB", (64, 64), (255, 255, 255))
        try:
            with UzhiOCRLumaClient(hp, call_vlm_override=lambda _im, _p: "ok") as client:
                await client.parse_images_async([probe_im], pipeline_mode="adaptive_1p5")
        finally:
            probe_im.close()
    assert len(captured_cfgs) == 1
    assert captured_cfgs[0].enable_financial_table_fastpath is False
    assert captured_cfgs[0].v150_max_table_rescue_calls_per_page == 0

    # 1. Paired A/B on a 15-row financial section table where is_benign_financial_section_table() is genuinely True
    sec_tbl = _build_15row_financial_section_table()
    assert is_benign_financial_section_table(sec_tbl, v1_rb=0.88, v1_topo=0.86) is True

    im = Image.new("RGB", (1200, 1600), (255, 255, 255))
    layout = LayoutPageResult(blocks=[_rect_block("table", 40, 80, 1160, 1480)], image_width=1200, image_height=1600)

    class _StaticDetector:
        def detect(self, _image: Image.Image, *, conf_threshold: float = 0.30) -> LayoutPageResult:
            return layout

    def _healthy_vis(_c: Image.Image, _v: str, cands: Sequence[str]) -> list[dict[str, Any]]:
        return [
            {
                "rb_available": True,
                "v1_rb": 0.88,
                "v1_topo": 0.86,
                "v1_hyb": 0.87,
                "v1_col_collapse": False,
                "cand_span_balance_ok": True,
                "cand_rb": 0.88,
                "cand_topo": 0.86,
                "cand_hyb": 0.87,
                "cand_struct_factor": 1.0,
            }
            for _ in cands
        ]

    async def _run_with_fastpath(fastpath: bool) -> tuple[int, list[dict[str, Any]]]:
        calls = 0

        async def _fake_vlm(_img: Image.Image, _prompt: str, _mt: int, **_kw: Any) -> str:
            nonlocal calls
            calls += 1
            return sec_tbl

        eng_cfg = AdaptiveHybridConfig(
            enable_layout_sidecar=True,
            enable_zero_lora_v150_weapons=True,
            enable_v150_multiview_consensus=False,
            enable_v150_table_consensus=True,
            enable_v150_formula_consensus=False,
            enable_v150_renderback_table_rescue=True,
            v150_renderback_broadsheet_trigger=False,
            v150_renderback_require_low_rb_or_dom=True,
            v150_renderback_max_views=3,
            enable_v150_p4_rot90_rescue=False,
            enable_v150_formula_visual_rescue=False,
            enable_table_compact_grid_recovery=False,
            enable_text_precision_rescue=False,
            enable_p7_zero_table_flatten=False,
            enable_financial_table_fastpath=fastpath,
            v150_max_table_rescue_calls_per_page=int(hp.v150_max_table_rescue_calls_per_page),
        )
        eng = AdaptiveHybrid1p5Engine(
            _fake_vlm,
            layout_detector=_StaticDetector(),
            config=eng_cfg,
            table_visual_scorer=_healthy_vis,
        )
        res = await eng.process_page(im)
        return calls, res.events

    # Control (old v3.2.2 behavior: fastpath=True) exempts the table and stops after 1 Stage-1 call
    calls_fastpath, events_fastpath = await _run_with_fastpath(True)
    assert calls_fastpath == 1
    assert any(e.get("pillar") == "v321_financial_section_fastpath" and e.get("exempted") for e in events_fastpath)

    # Fixed v3.2.3 high_precision_table default (fastpath=False) runs Stage-3 consensus + Stage-4B rescue
    calls_hp, events_hp = await _run_with_fastpath(bool(hp.enable_financial_table_fastpath))
    assert not any(e.get("pillar") == "v321_financial_section_fastpath" for e in events_hp)
    assert not any(e.get("pillar") == "v321_stage3_defer_to_stage4b" for e in events_hp)
    assert calls_hp >= 5

    # 2. Uncapped Stage-4B rescue (cap=0) visits all 5 tables on a dense 5-table page (> 4 calls)
    small_tbl = (
        "<table>"
        "<tr><td>A</td><td>B</td><td>C</td></tr>"
        "<tr><td>1</td><td>2</td><td>3</td></tr>"
        "<tr><td>4</td><td>5</td><td>6</td></tr>"
        "</table>"
    )
    five_md = "\n\n".join([small_tbl] * 5)
    five_layout = LayoutPageResult(
        blocks=[_rect_block("table", 40, 40 + i * 300, 1160, 280 + i * 300, rank=i) for i in range(5)],
        image_width=1200,
        image_height=1600,
    )

    def _weak_vis(_c: Image.Image, _v: str, cands: Sequence[str]) -> list[dict[str, Any]]:
        return [
            {
                "rb_available": True,
                "v1_rb": 0.45,
                "v1_topo": 0.42,
                "v1_hyb": 0.44,
                "v1_col_collapse": False,
                "cand_span_balance_ok": True,
                "cand_rb": 0.45,
                "cand_topo": 0.42,
                "cand_hyb": 0.44,
                "cand_struct_factor": 1.0,
            }
            for _ in cands
        ]

    stage4b_calls = 0

    async def _counting_vlm(_img: Image.Image, _prompt: str, _mt: int, **_kw: Any) -> str:
        nonlocal stage4b_calls
        stage4b_calls += 1
        return small_tbl

    events_5: list[dict[str, Any]] = []
    _, total_c = await run_v150_renderback_table_rescue(
        im,
        five_md,
        five_layout,
        _counting_vlm,
        events_5,
        table_visual_scorer=_weak_vis,
        enable_compact_grid_recovery=False,
        max_views=1,
        enable_financial_table_fastpath=bool(hp.enable_financial_table_fastpath),
        max_table_rescue_calls_per_page=int(hp.v150_max_table_rescue_calls_per_page),
    )
    im.close()
    assert total_c >= 5 and stage4b_calls >= 5


def test_eval_scripts_max_page_wall_sec_alignment_and_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("UZHI_OCR_LUMA_MAX_PAGE_WALL_SEC", raising=False)
    monkeypatch.delenv("UZHI_OCR_LUMA_TIMEOUT_SEC", raising=False)
    eval_odb = _load_script("eval_omnidocbench")
    eval_dp = _load_script("eval_dp_bench")

    # 1. Default eval_omnidocbench & eval_dp_bench timeout_sec=600 -> max_page_wall_sec auto-aligned to 600.0
    args_def = eval_odb.build_parser().parse_args(["--images", ".", "--output", "."])
    cfg_def = eval_odb.resolve_eval_config(args_def)
    assert cfg_def.timeout_sec == 600.0
    assert cfg_def.max_page_wall_sec == 600.0
    wcmd_def = eval_odb._build_worker_cmd(
        args_def, names_txt=Path("n.txt"), summary_out=Path("s.json"), vllm_url="http://x/v1"
    )
    assert "--max-page-wall-sec" not in wcmd_def

    dp_def = eval_dp.build_parser().parse_args(["--pdfs", ".", "--output", "."])
    dp_cfg_def = eval_dp.resolve_dpbench_config(dp_def)
    assert dp_cfg_def.timeout_sec == 600.0
    assert dp_cfg_def.max_page_wall_sec == 600.0

    # 2. UZHI_OCR_LUMA_TIMEOUT_SEC env var auto-raises max_page_wall_sec in both eval scripts
    monkeypatch.setenv("UZHI_OCR_LUMA_TIMEOUT_SEC", "900")
    assert eval_odb.resolve_eval_config(args_def).max_page_wall_sec == 900.0
    assert eval_dp.resolve_dpbench_config(dp_def).max_page_wall_sec == 900.0
    monkeypatch.delenv("UZHI_OCR_LUMA_TIMEOUT_SEC", raising=False)

    # 3. Explicit --timeout-sec 450 raises max_page_wall_sec to 450.0; small --timeout-sec 30 keeps 90.0 floor
    args_450 = eval_odb.build_parser().parse_args(["--images", ".", "--output", ".", "--timeout-sec", "450"])
    assert eval_odb.resolve_eval_config(args_450).max_page_wall_sec == 450.0
    args_30 = eval_odb.build_parser().parse_args(["--images", ".", "--output", ".", "--timeout-sec", "30"])
    assert eval_odb.resolve_eval_config(args_30).max_page_wall_sec == 90.0

    # 4. Explicit UZHI_OCR_LUMA_MAX_PAGE_WALL_SEC env var is respected; whitespace env falls back to timeout_sec
    monkeypatch.setenv("UZHI_OCR_LUMA_MAX_PAGE_WALL_SEC", "180")
    assert eval_odb.resolve_eval_config(args_def).max_page_wall_sec == 180.0
    assert eval_dp.resolve_dpbench_config(dp_def).max_page_wall_sec == 180.0
    monkeypatch.setenv("UZHI_OCR_LUMA_MAX_PAGE_WALL_SEC", "  ")
    assert eval_odb.resolve_eval_config(args_def).max_page_wall_sec == 600.0
    assert eval_dp.resolve_dpbench_config(dp_def).max_page_wall_sec == 600.0

    # 5. Explicit --max-page-wall-sec CLI flag overrides env & timeout_sec, clamps floor 0.2, and forwards to workers
    monkeypatch.setenv("UZHI_OCR_LUMA_MAX_PAGE_WALL_SEC", "180")
    args_wall = eval_odb.build_parser().parse_args(
        ["--images", ".", "--output", ".", "--timeout-sec", "600", "--max-page-wall-sec", "240"]
    )
    assert eval_odb.resolve_eval_config(args_wall).max_page_wall_sec == 240.0
    wcmd_wall = eval_odb._build_worker_cmd(
        args_wall, names_txt=Path("n.txt"), summary_out=Path("s.json"), vllm_url="http://x/v1"
    )
    idx = wcmd_wall.index("--max-page-wall-sec")
    assert wcmd_wall[idx + 1] == "240.0"

    dp_wall = eval_dp.build_parser().parse_args(
        ["--pdfs", ".", "--output", ".", "--timeout-sec", "600", "--max-page-wall-sec", "240"]
    )
    assert eval_dp.resolve_dpbench_config(dp_wall).max_page_wall_sec == 240.0

    args_tiny = eval_odb.build_parser().parse_args(["--images", ".", "--output", ".", "--max-page-wall-sec", "0.05"])
    assert eval_odb.resolve_eval_config(args_tiny).max_page_wall_sec == 0.2
    monkeypatch.delenv("UZHI_OCR_LUMA_MAX_PAGE_WALL_SEC", raising=False)

    # 6. Non-finite --max-page-wall-sec / --timeout-sec raise ValueError instead of silent 0.2s or JSON Infinity
    for bad_s in ("nan", "inf", "-inf"):
        with pytest.raises(ValueError, match="max_page_wall_sec"):
            eval_odb.resolve_eval_config(
                eval_odb.build_parser().parse_args(["--images", ".", "--output", ".", f"--max-page-wall-sec={bad_s}"])
            )
        with pytest.raises(ValueError, match="timeout_sec"):
            eval_odb.resolve_eval_config(
                eval_odb.build_parser().parse_args(["--images", ".", "--output", ".", f"--timeout-sec={bad_s}"])
            )
        with pytest.raises(ValueError, match="max_page_wall_sec"):
            eval_dp.resolve_dpbench_config(
                eval_dp.build_parser().parse_args(["--pdfs", ".", "--output", ".", f"--max-page-wall-sec={bad_s}"])
            )
    for bad_t in ("0", "-1"):
        with pytest.raises(ValueError, match="timeout_sec"):
            eval_odb.resolve_eval_config(
                eval_odb.build_parser().parse_args(["--images", ".", "--output", ".", f"--timeout-sec={bad_t}"])
            )

    # 7. eval_real5 forwards --max-page-wall-sec when set and omits it when unset
    eval_r5 = _load_script("eval_real5")
    ds_root = tmp_path / "real5"
    sc_imgs = ds_root / "Scanning" / "images"
    sc_imgs.mkdir(parents=True)
    (sc_imgs / "p1.png").write_bytes(b"fake")
    out_dir = tmp_path / "out"

    seen_cmds: list[list[str]] = []

    class _FakeProc:
        returncode = 0

    def _fake_run(cmd: list[str], check: bool = False) -> _FakeProc:
        _ = check
        seen_cmds.append(list(cmd))
        return _FakeProc()

    monkeypatch.setattr(eval_r5.subprocess, "run", _fake_run)
    rc_unset = eval_r5.main(["--dataset-root", str(ds_root), "--output", str(out_dir), "--scenarios", "Scanning"])
    assert rc_unset == 0 and len(seen_cmds) == 1
    assert "--max-page-wall-sec" not in seen_cmds[0]

    rc_set = eval_r5.main(
        [
            "--dataset-root",
            str(ds_root),
            "--output",
            str(out_dir),
            "--scenarios",
            "Scanning",
            "--timeout-sec",
            "600",
            "--max-page-wall-sec",
            "360",
        ]
    )
    assert rc_set == 0 and len(seen_cmds) == 2
    assert "--max-page-wall-sec" in seen_cmds[1]
    w_idx = seen_cmds[1].index("--max-page-wall-sec")
    assert seen_cmds[1][w_idx + 1] == "360.0"
