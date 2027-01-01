"""Unit tests for lean_fast & high_precision_table profiles, Stage-3 decoupling, tightened Stage-4B, and guarded Path B."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

from PIL import Image

from uzhi_ocr_luma import (
    UzhiOCRLumaClient,
    UzhiOCRLumaConfig,
    apply_pathb_hygiene,
    demote_overpromoted_numbered_display_math,
    normalize_inline_math_pathb,
    normalize_table_pathb,
    repair_spilling_rowspan_html,
)
from uzhi_ocr_luma.adaptive_hybrid_1p5 import AdaptiveHybrid1p5Engine, AdaptiveHybridConfig
from uzhi_ocr_luma.cli import build_config_from_args, build_parser
from uzhi_ocr_luma.pp_doclayout_v4 import LayoutPageResult, PPDocLayoutV4Block
from uzhi_ocr_luma.zero_lora_v150_pipeline import _probe_table_pair_visual_triggers


def test_pathb_spilling_rowspan_repair_and_idempotence() -> None:
    ragged = (
        "<table>"
        '<tr><td rowspan="7">Group</td><td>A</td><td>1</td></tr>'
        "<tr><td>B</td><td>2</td></tr>"
        "<tr><td>C</td><td>3</td></tr>"
        "<tr><td>D</td><td>4</td></tr>"
        "<tr><td>E</td><td>5</td></tr>"
        "<tr><td>F</td><td>6</td></tr>"
        "<tr><td>Total</td><td>All</td><td>21</td></tr>"
        "</table>"
    )
    fixed, changed = repair_spilling_rowspan_html(ragged)
    assert changed is True
    assert 'rowspan="6"' in fixed
    # Strictly idempotent
    fixed2, changed2 = repair_spilling_rowspan_html(fixed)
    assert changed2 is False
    assert fixed2 == fixed


def test_pathb_table_typography_preserves_empty_parens_and_tags() -> None:
    tbl = '<table><tr><td class="x">( 10 % )</td><td>( )</td><td>比例 %</td></tr></table>'
    out, rules = normalize_table_pathb(tbl)
    assert "(10%)" in out
    assert "( )" in out
    assert "比例%" in out
    assert 'class="x"' in out
    assert "table_strip_space_inside_nonempty_parens" in rules
    assert "table_strip_space_before_percent" in rules
    # Idempotence
    out2, rules2 = normalize_table_pathb(out)
    assert out2 == out
    assert not rules2


def test_pathb_demote_numbered_display_math_guard_prevents_full_wipeout() -> None:
    # 5 numbered short items + 1 kept display block -> demotes 5, leaves 1
    mixed = (
        "$$\n\\sum_{i=1}^n x_i = S\n$$\n\n"
        + "\n\n".join(f"{i}.\n\n$$ x = {i} $$" for i in range(1, 6))
    )
    out, n = demote_overpromoted_numbered_display_math(mixed)
    assert n == 5
    assert "1. $x = 1$" in out
    assert "\\sum_{i=1}^n x_i = S" in out

    # All 6 blocks are short numbered items (0 would remain) -> MUST NOT wipe 100%!
    all_numbered = "\n\n".join(f"{i}.\n\n$$ y = {i} $$" for i in range(1, 7))
    out_guarded, n_guarded = demote_overpromoted_numbered_display_math(all_numbered)
    assert n_guarded == 0
    assert out_guarded == all_numbered


def test_pathb_inline_math_skips_tables_and_normalizes_prose() -> None:
    md = (
        "Prose: $∴ \\overrightarrow{a} + ∵ \\overrightarrow{AB} = 0$\n\n"
        "<table><tr><td>$∴ \\overrightarrow{a}$</td></tr></table>"
    )
    out, rules = normalize_inline_math_pathb(md)
    assert r"\therefore " in out
    assert r"\because " in out
    assert r"\vec{a}" in out
    # Multi-letter vector preserved
    assert r"\overrightarrow{AB}" in out
    # Table cell untouched by inline-math pass
    assert "<td>$∴ \\overrightarrow{a}$</td>" in out
    assert "inline_math_unicode_therefore_because" in rules
    assert "inline_math_single_atom_vec" in rules

    # End-to-end apply_pathb_hygiene idempotence
    full1, _ = apply_pathb_hygiene(md)
    full2, rules2 = apply_pathb_hygiene(full1)
    assert full2 == full1
    assert not rules2


def test_sweetspot_profiles_config_and_zero_tex_readiness() -> None:
    lean = UzhiOCRLumaConfig(serve_profile="lean_fast")
    assert lean.serve_profile == "lean_fast"
    assert lean.enable_v150_formula_visual_rescue is False
    assert lean.enable_v150_formula_consensus is False
    assert lean.enable_v150_table_consensus is False
    assert lean.enable_v150_renderback_table_rescue is False
    assert lean.enable_table_compact_grid_recovery is True
    assert lean.enable_pathb_hygiene is True
    assert lean.split_max_pp_tables == 4
    assert lean.enable_p3c_broadsheet_clusters is False

    hp = UzhiOCRLumaConfig(serve_profile="high_precision_table")
    assert hp.serve_profile == "high_precision_table"
    assert hp.enable_v150_formula_visual_rescue is False
    assert hp.enable_v150_formula_consensus is True
    assert hp.v150_formula_consensus_syntactic_only is True
    assert hp.enable_p5b_formula_refinement is True
    assert hp.enable_v150_table_consensus is True
    assert hp.enable_v150_renderback_table_rescue is True
    assert hp.v150_renderback_broadsheet_trigger is False
    assert hp.v150_renderback_require_low_rb_or_dom is True
    assert hp.v150_renderback_max_views == 3
    assert hp.enable_pathb_hygiene is True
    assert hp.split_max_pp_tables == 4

    # Zero-TeX preflight: pdflatex missing must NOT fail lean_fast or high_precision_table
    with patch("uzhi_ocr_luma.client.shutil.which", return_value=None):
        c_lean = UzhiOCRLumaClient(UzhiOCRLumaConfig(serve_profile="lean_fast", enable_layout_sidecar=False))
        r_lean = c_lean.runtime_readiness()
        assert "pdflatex" not in r_lean["missing_required"]

        c_hp = UzhiOCRLumaClient(UzhiOCRLumaConfig(serve_profile="high_precision_table", enable_layout_sidecar=False))
        r_hp = c_hp.runtime_readiness()
        assert "pdflatex" not in r_hp["missing_required"]

        # Backward compatibility: standard profile still flags missing pdflatex
        c_std = UzhiOCRLumaClient(UzhiOCRLumaConfig(serve_profile="standard", enable_layout_sidecar=False))
        r_std = c_std.runtime_readiness()
        assert "pdflatex" in r_std["missing_required"]


def test_cli_profile_parsing() -> None:
    parser = build_parser()
    args = parser.parse_args(["parse", "dummy.pdf", "--profile", "high_precision_table"])
    cfg = build_config_from_args(args)
    assert cfg.serve_profile == "high_precision_table"
    assert cfg.enable_v150_table_consensus is True
    assert cfg.enable_v150_formula_consensus is True
    assert cfg.v150_formula_consensus_syntactic_only is True
    assert cfg.enable_v150_formula_visual_rescue is False

    serve_args = parser.parse_args(["serve", "--profile", "high_precision_table"])
    assert serve_args.profile == "high_precision_table"


def test_stage3_syntactic_only_skips_healthy_short_formula() -> None:
    from uzhi_ocr_luma.zero_lora_v150_pipeline import run_v14plus_multiview_consensus

    im = Image.new("RGB", (600, 800), (255, 255, 255))
    # Healthy balanced display formula with short bbox height (30px <= 40px)
    layout = LayoutPageResult(
        image_width=600,
        image_height=800,
        blocks=[
            PPDocLayoutV4Block(
                category="display_formula",
                confidence=0.95,
                polygon=((100, 100), (300, 100), (300, 130), (100, 130)),
            )
        ],
    )
    called = 0

    async def _vlm(_img, _prompt, _toks, **_kw):
        nonlocal called
        called += 1
        return "$$E = mc^2$$"

    md = "Text.\n\n$$E = mc^2$$"
    events: list[dict] = []
    out, c = asyncio.run(
        run_v14plus_multiview_consensus(
            im,
            md,
            layout,
            _vlm,
            events,
            default_prompt="p",
            enable_table_consensus=False,
            enable_formula_mbr=True,
            formula_mbr_syntactic_only=True,
        )
    )
    assert c == 0
    assert called == 0
    assert out == md


def test_probe_table_triggers_respects_tightened_flags() -> None:
    im = Image.new("RGB", (3200, 3200), (255, 255, 255))
    html = "<table><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr><tr><td>C</td><td>3</td></tr></table>"
    from uzhi_ocr_luma.zero_lora_v14plus_refiner import analyze_table_html_dom

    dom = analyze_table_html_dom(html)

    def _mock_scorer(_crop, _v1, _cands):
        # Healthy v1_rb=0.75, only slightly low v1_topo=0.45 (standalone TOPO_MISMATCH + giant broadsheet)
        return [{"rb_available": True, "v1_rb": 0.75, "v1_topo": 0.45, "v1_hyb": 0.65, "v1_col_collapse": False, "cand_span_balance_ok": True}]

    # Standard flags trigger both BROADSHEET_HIGHRES and TOPO_MISMATCH
    p_std = asyncio.run(
        _probe_table_pair_visual_triggers(
            im,
            html,
            dom,
            False,
            (10, 10, 400, 200),
            seal_boxes=[],
            n_layout_tbls=5,
            n_span_tbls=5,
            table_visual_scorer=_mock_scorer,
            enable_broadsheet_highres_trigger=True,
            require_low_rb_or_dom_trigger=False,
        )
    )
    assert p_std is not None
    assert "V148_BROADSHEET_HIGHRES" in p_std["reasons"]
    assert "V148_TOPO_MISMATCH" in p_std["reasons"]

    # Tightened flags (Arm 2) skip both 0%-accept triggers -> None (0 wasted VLM calls!)
    p_tight = asyncio.run(
        _probe_table_pair_visual_triggers(
            im,
            html,
            dom,
            False,
            (10, 10, 400, 200),
            seal_boxes=[],
            n_layout_tbls=5,
            n_span_tbls=5,
            table_visual_scorer=_mock_scorer,
            enable_broadsheet_highres_trigger=False,
            require_low_rb_or_dom_trigger=True,
        )
    )
    assert p_tight is None


def test_engine_stage3_decoupled_and_stage5_pathb() -> None:
    im = Image.new("RGB", (600, 800), (255, 255, 255))
    layout = LayoutPageResult(
        image_width=600,
        image_height=800,
        blocks=[PPDocLayoutV4Block(category="text", confidence=0.95, polygon=((10, 10), (500, 10), (500, 100), (10, 100)))],
    )

    class _DummyDetector:
        def detect(self, _image, *, conf_threshold=0.30):
            return layout

    async def _fake_vlm(_img, _prompt, _max_tokens, **_kw):
        return "Proof: $∴ \\overrightarrow{v} = 0$\n\n<table><tr><td>( 12 % )</td><td>( )</td></tr></table>"

    cfg = AdaptiveHybridConfig(
        enable_layout_sidecar=True,
        enable_zero_lora_v150_weapons=True,
        enable_v150_multiview_consensus=False,
        enable_v150_table_consensus=False,
        enable_v150_formula_consensus=False,
        enable_v150_renderback_table_rescue=False,
        enable_v150_formula_visual_rescue=False,
        enable_table_compact_grid_recovery=False,
        enable_text_precision_rescue=False,
        enable_p7_zero_table_flatten=False,
        enable_pathb_hygiene=True,
    )
    eng = AdaptiveHybrid1p5Engine(_fake_vlm, layout_detector=_DummyDetector(), config=cfg)
    res = eng.process_page_sync(im)
    assert res.vlm_calls == 1
    assert r"\therefore" in res.markdown
    assert r"\vec{v} = 0" in res.markdown
    assert "(12%)" in res.markdown
    assert "( )" in res.markdown
    assert any(ev.get("pillar") == "pathb_hygiene" and ev.get("accepted") for ev in res.events)


def test_v319_package_version() -> None:
    from uzhi_ocr_luma import __version__

    assert __version__ == "3.4.0"
