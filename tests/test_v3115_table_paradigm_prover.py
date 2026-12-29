"""Tests for opt-in Neuro-Symbolic Table Paradigm Prover (`uzhi_ocr_luma.table_paradigm_prover`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from uzhi_ocr_luma import (
    AdaptiveHybrid1p5Engine,
    AdaptiveHybridConfig,
    OnnxZeroGridFieldRunner,
    OTSLGridFSM,
    UzhiOCRLumaClient,
    UzhiOCRLumaConfig,
    apply_table_paradigm_prover,
    audit_single_table_neuro_symbolic,
    html_to_otsl_canonical,
    otsl_to_html_strict,
    project_otsl_to_valid_grid,
    solve_rectangular_tiling_otsl,
    validate_otsl_strict,
)
from uzhi_ocr_luma.table_paradigm_prover import canonicalize_table_cell_text, parse_financial_decimal


def test_opt_in_default_off_across_all_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("UZHI_OCR_LUMA_ENABLE_TABLE_PARADIGM_PROVER", raising=False)
    for prof in ("standard", "production_1p5", "lean_fast", "high_precision_table"):
        cfg = UzhiOCRLumaConfig(serve_profile=prof)
        assert cfg.enable_table_paradigm_prover is False
    assert AdaptiveHybridConfig().enable_table_paradigm_prover is False

    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_TABLE_PARADIGM_PROVER", "true")
    assert UzhiOCRLumaConfig().enable_table_paradigm_prover is True


def test_otsl_grid_fsm_bijection_and_l_shape_blocking() -> None:
    html = (
        "<table>"
        '<tr><td rowspan="2" colspan="2">指标</td><td>2025</td><td rowspan="4">可持续发展</td></tr>'
        "<tr><td>100</td></tr>"
        "<tr><td>A</td><td>B</td><td>200</td></tr>"
        "<tr><td>C</td><td>D</td><td>300</td></tr>"
        "</table>"
    )
    otsl = html_to_otsl_canonical(html)
    assert validate_otsl_strict(otsl) == (True, "ok")
    rebuilt = otsl_to_html_strict(otsl, contract="odb_no_th")
    assert html_to_otsl_canonical(rebuilt) == otsl

    # Forced <xcel> closure prevents 2x2 L-shapes
    fsm = OTSLGridFSM()
    for tok in ("<fcel>", "<lcel>", "<fcel>", "<nl>", "<ucel>"):
        fsm.step(tok)
    assert fsm.allowed_struct_tokens() == frozenset({"<xcel>"})

    bad = "<fcel>A<lcel><nl><ucel><fcel>B<nl>"
    assert validate_otsl_strict(bad)[0] is False
    fixed, edits = project_otsl_to_valid_grid(bad)
    assert edits >= 1 and validate_otsl_strict(fixed)[0] is True


def test_zero_l_shape_rectangular_tiling_otsl() -> None:
    wr = np.array([[2.0, -2.0], [2.0, -2.0], [-2.0, -2.0]], dtype=np.float64)
    wd = np.array([[2.0, -0.2, -2.0], [-2.0, -2.0, -2.0]], dtype=np.float64)
    otsl = solve_rectangular_tiling_otsl(wr, wd, 3, 3)
    assert validate_otsl_strict(otsl)[0] is True
    assert "<xcel>" in otsl


def test_accounting_conservation_pinpoints_error_and_respects_hierarchy() -> None:
    good = (
        "<table>"
        "<tr><td>科目</td><td>2025</td><td>2026</td></tr>"
        "<tr><td>收入A</td><td>1,000.00</td><td>2,000.00</td></tr>"
        "<tr><td>收入B</td><td>500.50</td><td>(100.00)</td></tr>"
        "<tr><td>合计</td><td>1,500.50</td><td>1,900.00</td></tr>"
        "</table>"
    )
    r_good = audit_single_table_neuro_symbolic(good)
    assert r_good["accounting_checked"] == 2
    assert r_good["accounting_failed"] == 0
    assert r_good["needs_reread"] is False

    bad = good.replace("1,000.00", "1,100.00")
    r_bad = audit_single_table_neuro_symbolic(bad)
    assert r_bad["accounting_failed"] == 1
    assert r_bad["needs_reread"] is True
    assert all(c == 1 for _, c in r_bad["suspect_cells"])

    # Hierarchical parent+child double count (~2x total) must not trigger false positive
    hier = (
        "<table>"
        "<tr><td>项目</td><td>金额</td></tr>"
        "<tr><td>大类一</td><td>100</td></tr>"
        "<tr><td>子类1a</td><td>60</td></tr>"
        "<tr><td>子类1b</td><td>40</td></tr>"
        "<tr><td>合计</td><td>100</td></tr>"
        "</table>"
    )
    r_hier = audit_single_table_neuro_symbolic(hier)
    assert r_hier["accounting_failed"] == 0


def test_apply_table_paradigm_prover_safe_canonicalization() -> None:
    md = (
        "前文\n\n"
        "<table>"
        r"<tr><td>$\left\lbrack n<M \right\rbrack$</td><td>$\square$是 $\surd$否</td></tr>"
        "<tr><td>合计</td><td>100</td></tr>"
        "</table>\n\n后文"
    )
    out_md, stats = apply_table_paradigm_prover(md)
    assert stats["tables_audited"] == 1
    assert stats["changed"] is True
    assert "$[n<M]$" in out_md
    assert r"$\square$是 $\surd$否" in out_md
    assert "前文" in out_md and "后文" in out_md


def test_table_paradigm_prover_client_and_engine_wiring(tmp_path: Path) -> None:
    raw_md = (
        "<table>"
        r"<tr><td>$\left\lbrack x \right\rbrack$</td><td>2025</td></tr>"
        "<tr><td>收入A</td><td>1,100.00</td></tr>"
        "<tr><td>收入B</td><td>500.00</td></tr>"
        "<tr><td>合计</td><td>1,500.00</td></tr>"
        "</table>"
    )
    img = Image.new("RGB", (600, 800), (255, 255, 255))
    img_path = tmp_path / "tbl.png"
    img.save(img_path)

    # 1. Default OFF: byte-identical pass-through in 1-pass and AdaptiveHybrid1p5Engine
    cfg_off = UzhiOCRLumaConfig(pipeline_mode="1pass", strict_runtime_deps=False)
    client_off = UzhiOCRLumaClient(cfg_off, call_vlm_override=lambda _im, _p: raw_md)
    assert client_off.parse_file(img_path)["md_content"] == raw_md

    eng_off = AdaptiveHybrid1p5Engine(
        lambda _im, _p, _mt: raw_md,
        config=AdaptiveHybridConfig(enable_layout_sidecar=False, enable_table_paradigm_prover=False),
    )
    res_off = eng_off.process_page_sync(img)
    assert res_off.markdown == raw_md
    assert not any(ev.get("pillar") == "table_paradigm_prover" for ev in res_off.events)

    # 2. Opt-in ON: canonicalizes cell math and records accounting audit telemetry
    cfg_on = UzhiOCRLumaConfig(
        pipeline_mode="1pass",
        strict_runtime_deps=False,
        enable_table_paradigm_prover=True,
    )
    client_on = UzhiOCRLumaClient(cfg_on, call_vlm_override=lambda _im, _p: raw_md)
    assert "$[x]$" in client_on.parse_file(img_path)["md_content"]

    eng_on = AdaptiveHybrid1p5Engine(
        lambda _im, _p, _mt: raw_md,
        config=AdaptiveHybridConfig(enable_layout_sidecar=False, enable_table_paradigm_prover=True),
    )
    res_on = eng_on.process_page_sync(img)
    assert "$[x]$" in res_on.markdown
    tp_events = [ev for ev in res_on.events if ev.get("pillar") == "table_paradigm_prover"]
    assert len(tp_events) == 1
    assert tp_events[0]["accounting_failed"] == 1
    img.close()


def test_p1_4_long_260_row_table_otsl_projection_and_validation() -> None:
    """Tables with >256 rows must project, validate, and convert back to HTML cleanly."""
    rows_html = "".join(f"<tr><td>Row {i}</td><td>{i * 10}</td></tr>" for i in range(265))
    html = f"<table>{rows_html}</table>"
    otsl = html_to_otsl_canonical(html)
    assert validate_otsl_strict(otsl) == (True, "ok")

    # Introduce raggedness on row 260 and verify projection succeeds without (256,0) crash
    bad_otsl = otsl + "<fcel>Extra<nl>"
    projected, edits = project_otsl_to_valid_grid(bad_otsl)
    assert edits >= 1
    assert validate_otsl_strict(projected) == (True, "ok")
    rebuilt = otsl_to_html_strict(projected, contract="odb_no_th")
    assert rebuilt.count("<tr>") == 266


def test_p1_4_tiling_6x6_adversarial_weak_interior_converges() -> None:
    """6x6 adversarial weak-interior grid (>36 total edges) must converge to 0-L-shape valid OTSL."""
    n_rows, n_cols = 6, 6
    # All interior edges weakly positive except one corner cut, forcing staircase/hollow components
    wr = np.full((n_rows, n_cols - 1), 0.5, dtype=np.float64)
    wd = np.full((n_rows - 1, n_cols), 0.5, dtype=np.float64)
    # Create multiple staggered cuts so components are non-rectangular and require >36 cuts if weakened
    for r in range(n_rows):
        for c in range(n_cols - 1):
            wr[r, c] = 0.05 + 0.01 * ((r * 7 + c * 3) % 11)
    for r in range(n_rows - 1):
        for c in range(n_cols):
            wd[r, c] = 0.05 + 0.01 * ((r * 5 + c * 11) % 13)
    # Break exact border cells to force non-rectangular union across all 36 cells
    wr[0, 0] = -5.0
    wd[0, 0] = -5.0
    wr[2, 2] = -5.0
    wd[2, 2] = -5.0
    wr[4, 4] = -5.0
    wd[4, 4] = -5.0

    otsl = solve_rectangular_tiling_otsl(wr, wd, n_rows, n_cols)
    assert validate_otsl_strict(otsl) == (True, "ok")
    rebuilt = otsl_to_html_strict(otsl)
    assert rebuilt.startswith("<table>") and rebuilt.endswith("</table>")


def test_p1_4_canonicalize_preserves_currency_display_math_and_unpaired_left_right() -> None:
    """Currency pairs, display $$...$$ math, and unpaired \\left(...\\right. must never be corrupted."""
    assert canonicalize_table_cell_text("$100 to $200") == "$100 to $200"
    assert canonicalize_table_cell_text("$100 ($50 net)") == "$100 ($50 net)"
    assert canonicalize_table_cell_text("$$a$$ and $$b$$") == "$$a$$ and $$b$$"
    assert canonicalize_table_cell_text(r"$\left( a \right.$") == r"$\left( a \right.$"
    assert canonicalize_table_cell_text(r"$\left. a \right)$") == r"$\left. a \right)$"
    # Balanced pairs still simplify cleanly
    assert canonicalize_table_cell_text(r"$\left( a + b \right)$") == "$(a + b)$"
    assert canonicalize_table_cell_text(r"$\left\lbrack n<M \right\rbrack$") == "$[n<M]$"


def test_p2_1_parse_financial_decimal_rejects_alnum_codes() -> None:
    """Alphanumeric codes like M50/R100/D5 must not be misparsed as currencies."""
    for code in ("M50", "R100", "D5", "S12.3", "B99", "US50", "RM50"):
        val, _ = parse_financial_decimal(code)
        assert val is None, f"Code {code!r} should not parse as Decimal, got {val!r}"
    assert parse_financial_decimal("RMB 1,000.00")[0] == 1000
    assert parse_financial_decimal("RMB1000")[0] == 1000
    assert parse_financial_decimal("USD 50.5")[0] == pytest.approx(50.5)
    assert parse_financial_decimal("$1,250.00")[0] == 1250
    assert parse_financial_decimal("¥500")[0] == 500


def test_p2_2_onnx_zero_grid_field_runner_guards_and_rgba(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OnnxZeroGridFieldRunner checks file existence, handles missing ORT, and composites RGBA."""
    import builtins

    # 1. Missing model file raises FileNotFoundError
    runner_missing = OnnxZeroGridFieldRunner(tmp_path / "does_not_exist.onnx")
    with pytest.raises(FileNotFoundError, match="ZeroGridField ONNX model not found"):
        runner_missing._ensure_session()

    # 2. Missing onnxruntime raises ImportError cleanly
    dummy_onnx = tmp_path / "zero_grid_field_v2.onnx"
    dummy_onnx.write_bytes(b"fake")
    runner_no_ort = OnnxZeroGridFieldRunner(dummy_onnx)
    real_import = builtins.__import__

    def _block_ort(name: str, *args: object, **kwargs: object) -> object:
        if name == "onnxruntime":
            raise ImportError("simulated missing onnxruntime")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_ort)
    with pytest.raises(ImportError, match="simulated missing onnxruntime"):
        runner_no_ort._ensure_session()
    monkeypatch.undo()

    # 3. RGBA input composites over white to (1, 3, H, W) tensor under lock
    captured: list[np.ndarray] = []

    class _FakeSess:
        def run(self, _outputs: object, feeds: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            x = feeds["image_tensor"]
            captured.append(x)
            h, w = x.shape[2], x.shape[3]
            return np.full((1, h), -5.0, dtype=np.float32), np.full((1, w), -5.0, dtype=np.float32), np.zeros((1, 1))

    runner_ok = OnnxZeroGridFieldRunner(dummy_onnx)
    runner_ok._sess = _FakeSess()
    rgba = np.zeros((48, 64, 4), dtype=np.uint8)
    rgba[..., 0] = 0
    rgba[..., 3] = 0  # Fully transparent -> white background (255 -> normalized +1.0)
    r_splits, c_splits = runner_ok.predict_splits(rgba)
    assert captured and captured[0].shape == (1, 3, 48, 64)
    assert np.allclose(captured[0], 1.0, atol=1e-5)
    assert r_splits == [0, 48] and c_splits == [0, 64]


def test_p2_3_nested_table_depth_aware_and_literal_otsl_tokens() -> None:
    """Nested tables stay whole under apply_table_paradigm_prover, and literal <fcel>/<nl> round-trips."""
    nested_md = (
        "Before\n\n"
        "<table><tr><td>Outer <table><tr><td>Inner</td></tr></table></td>"
        r"<td>$\left\lbrack x \right\rbrack$</td></tr></table>"
        "\n\nAfter"
    )
    out_md, stats = apply_table_paradigm_prover(nested_md, repair_topology=True)
    assert stats["tables_audited"] == 1
    assert out_md.count("<table") == 2 and out_md.count("</table>") == 2
    assert "$[x]$" in out_md
    assert "<table><tr><td>Inner</td></tr></table>" in out_md
    assert "Before" in out_md and "After" in out_md

    # Literal OTSL structural tokens inside cell content must not break OTSL round-trip
    literal_html = "<table><tr><td>literal &lt;fcel&gt; and &lt;nl&gt; tag</td><td>&lt;end_table&gt;</td></tr></table>"
    otsl = html_to_otsl_canonical(literal_html)
    assert validate_otsl_strict(otsl) == (True, "ok")
    rebuilt = otsl_to_html_strict(otsl)
    assert html_to_otsl_canonical(rebuilt) == otsl
    assert "&lt;fcel&gt;" in rebuilt and "&lt;nl&gt;" in rebuilt and "&lt;end_table&gt;" in rebuilt
