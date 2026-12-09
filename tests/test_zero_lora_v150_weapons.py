"""Unit tests for v1.4.9c / v1.5.0 Zero-LoRA Pure-Physics Weapons (`uzhi_ocr_luma.zero_lora_v150_weapons`)."""

from __future__ import annotations

import ast
import inspect

import pytest
from PIL import Image, ImageDraw

import uzhi_ocr_luma
from uzhi_ocr_luma.zero_lora_v150_weapons import (
    check_suspicious_quad_ops_resolved,
    compute_adaptive_formula_pad,
    compute_rowspan_aware_row_widths,
    detect_rotated_90_table_crop,
    evaluate_v149_visual_uncollapse,
    evaluate_v149c_header_row_recovery,
    evaluate_v150_p4_upright_breakthrough,
    has_severe_latex_strip,
    heal_vlm_latex_syntax_minimal,
    replace_detabulated_compact_grid_in_markdown,
    verify_v150_markdown_locks,
)


def _draw_synthetic_text_grid(rotated_90: bool) -> Image.Image:
    """Create a synthetic upright or 90°-rotated table crop with text strokes."""
    img = Image.new("RGB", (600, 260), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Draw several rows of short character strokes spaced horizontally
    for y in range(25, 240, 32):
        for x in range(20, 570, 14):
            if (x // 14) % 9 != 0:
                draw.rectangle([x, y, x + 7, y + 12], fill=(20, 20, 20))
    if rotated_90:
        return img.rotate(90, expand=True)
    return img


def test_detect_rotated_90_table_crop_physical() -> None:
    if uzhi_ocr_luma.zero_lora_v150_weapons.cv2 is None:
        pytest.skip("opencv-python-headless not installed")
    upright = detect_rotated_90_table_crop(_draw_synthetic_text_grid(rotated_90=False))
    rotated = detect_rotated_90_table_crop(_draw_synthetic_text_grid(rotated_90=True))
    assert not upright.is_rot90_candidate
    assert upright.cc_merge_ratio < 1.0
    assert rotated.is_rot90_candidate
    assert rotated.cc_merge_ratio >= 1.60
    assert rotated.aspect_h_over_w >= 1.25


def test_p4_upright_breakthrough_gate_positive_and_negative() -> None:
    dec_ok = evaluate_v150_p4_upright_breakthrough(
        v1_rb=0.416,
        cand_rb=0.536,
        v1_topo=0.412,
        delta_topo=0.096,
        orig_cols=16,
        cand_cols=12,
        delta_empty_cells=-22,
        num_pres=0.92,
        tok_f1=0.78,
    )
    assert dec_ok.accepted and dec_ok.reason == "ACCEPT_V150b_P4_UPRIGHT_MASSIVE_BREAKTHROUGH"

    # Negative: same col count or negative raw_rb_delta must reject
    dec_neg = evaluate_v150_p4_upright_breakthrough(
        v1_rb=0.45,
        cand_rb=0.43,
        v1_topo=0.45,
        delta_topo=-0.016,
        orig_cols=12,
        cand_cols=10,
        delta_empty_cells=-6,
        num_pres=0.95,
        tok_f1=0.80,
    )
    assert not dec_neg.accepted


def test_v149_visual_uncollapse_forbids_row_shift() -> None:
    ok = evaluate_v149_visual_uncollapse(
        orig_tr=3,
        cand_tr=3,
        v1_col_collapse=True,
        cand_col_collapse=False,
        raw_rb_delta=0.08,
        delta_topo=0.12,
        char_pres=0.98,
        num_pres=1.0,
        cand_rb=0.75,
    )
    assert ok.accepted and ok.reason == "ACCEPT_V149_G2_A2_VISUAL_UNCOLLAPSE"

    # Row-shifted candidate (tr 13 -> 14) MUST be rejected
    shifted = evaluate_v149_visual_uncollapse(
        orig_tr=13,
        cand_tr=14,
        v1_col_collapse=True,
        cand_col_collapse=False,
        raw_rb_delta=0.10,
        delta_topo=0.48,
        char_pres=1.0,
        num_pres=1.0,
        cand_rb=0.80,
    )
    assert not shifted.accepted and shifted.reason == "reject_v149_uncollapse_row_shift"


def test_v149c_header_row_recovery_positive_and_banner_veto() -> None:
    ok = evaluate_v149c_header_row_recovery(
        n_agree=3,
        orig_tr=6,
        cand_tr=7,
        orig_cols=5,
        cand_cols=5,
        orig_blank_rows=0,
        cand_blank_rows=0,
        orig_spans=3,
        cand_spans=3,
        char_pres=0.9815,
        num_pres=1.0,
        vis_char_delta=8,
        raw_rb_delta=0.0238,
        delta_topo=0.0423,
        cand_rb=0.61,
        added_row_nonempty_counts=[2],
    )
    assert ok.accepted and ok.reason == "ACCEPT_V149c_HEADER_ROW_RECOVERY"

    # Single-cell caption banner must be vetoed
    banner = evaluate_v149c_header_row_recovery(
        n_agree=3,
        orig_tr=6,
        cand_tr=7,
        orig_cols=5,
        cand_cols=5,
        orig_blank_rows=0,
        cand_blank_rows=0,
        orig_spans=3,
        cand_spans=3,
        char_pres=0.99,
        num_pres=1.0,
        vis_char_delta=10,
        raw_rb_delta=0.05,
        delta_topo=0.05,
        cand_rb=0.65,
        added_row_nonempty_counts=[1],
    )
    assert not banner.accepted


def test_detabulated_compact_grid_replace_and_formula_lock() -> None:
    md = (
        "$$ x^2 + 1 = 0 $$\n\n"
        "Opening commentary paragraph.\n\n"
        "South West North East\n"
        "1S Pass 2S Pass\n"
        "4S Pass Pass Pass\n\n"
        "Closing commentary paragraph."
    )
    cand_tbl = (
        "<table>"
        "<tr><td>South</td><td>West</td><td>North</td><td>East</td></tr>"
        "<tr><td>1S</td><td>Pass</td><td>2S</td><td>Pass</td></tr>"
        "<tr><td>4S</td><td>Pass</td><td>Pass</td><td>Pass</td></tr>"
        "</table>"
    )
    out_md, dec = replace_detabulated_compact_grid_in_markdown(md, cand_tbl)
    assert dec.accepted and dec.reason == "ACCEPT_V149c_DETABULATED_COMPACT_GRID_REPLACE"
    assert "<table><tr><td>South</td>" in out_md
    assert "Opening commentary paragraph." in out_md
    assert "Closing commentary paragraph." in out_md
    locked_ok, why = verify_v150_markdown_locks(md, out_md, lock_tables=False, lock_formulas=True)
    assert locked_ok and why == "ok"


def test_rowspan_aware_widths_and_latex_strip() -> None:
    html = (
        "<table>"
        '<tr><td rowspan="2">Metric</td><td colspan="2">Group A</td></tr>'
        "<tr><td>Mean</td><td>SD</td></tr>"
        "<tr><td>Alpha</td><td>1.2</td><td>0.3</td></tr>"
        "</table>"
    )
    assert compute_rowspan_aware_row_widths(html) == [3, 3, 3]
    assert has_severe_latex_strip("$a$ $b$ $c$", "a b c")
    assert not has_severe_latex_strip("$a$ $b$", "$a$ $b$")


def test_formula_adaptive_pad_syntax_heal_and_quad_lock() -> None:
    assert compute_adaptive_formula_pad(30) == 4
    assert compute_adaptive_formula_pad(10) == 2
    assert compute_adaptive_formula_pad(200) == 10
    assert heal_vlm_latex_syntax_minimal(r"\frac{a}{b") == r"\frac{a}{b}"
    assert r"\le " in heal_vlm_latex_syntax_minimal("x ≤ y")
    # Whitespace-only `\quad` shift must NOT count as resolved!
    assert not check_suspicious_quad_ops_resolved(r"x\quad ct", r"x \quad ct")
    assert check_suspicious_quad_ops_resolved(r"x\quad ct", r"x - ct")


def test_zero_overfit_ast_v150_weapons() -> None:
    src = inspect.getsource(uzhi_ocr_luma.zero_lora_v150_weapons)
    tree = ast.parse(src)
    forbidden = ("omnidocbench", "theeconomist", "scihub", "yanbao", "bostonglobe", "/data0", "/data2", "ground_truth")
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            low = node.value.lower()
            for bad in forbidden:
                assert bad not in low, f"Forbidden token {bad!r} found in zero_lora_v150_weapons.py"
