"""Unit tests for v3.1.14 opt-in General Document Post-Processing v4.6 & Safe H/F Selector v5.2."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from uzhi_ocr_luma import (
    UzhiOCRLumaClient,
    UzhiOCRLumaConfig,
    apply_document_postproc_v46,
    select_safe_hf_boxes_v52,
)


def test_w3c_thead_promotion_ragged_grid_and_cell_latex() -> None:
    md = (
        "<table>"
        "<tr><td rowspan=\"2\">Metric</td><td colspan=\"2\">Score</td></tr>"
        "<tr><td>Mean</td><td>Std</td></tr>"
        "<tr><td>Accuracy</td><td>$98.4 \\pm 0.2$</td><td>$15^{\\circ}$</td></tr>"
        "<tr><td>Loss</td><td>$\\frac{1}{2}$</td></tr>"
        "</table>"
    )
    out, stats = apply_document_postproc_v46(md)
    assert stats["tables_promoted_thead"] == 1
    assert stats["tables_grid_repaired"] == 1
    assert stats["cells_latex_simplified"] == 2
    assert "<thead>" in out
    assert '<th rowspan="2">Metric</th>' in out
    assert "98.4 ± 0.2" in out
    assert "15°" in out
    assert "$\\frac{1}{2}$" in out
    # Ragged last row padded with empty <td></td>
    assert "<tr><td>Loss</td><td>$\\frac{1}{2}$</td><td></td></tr>" in out


def test_numeric_only_first_row_is_not_promoted_to_thead() -> None:
    md = "<table><tr><td>12.3</td><td>45.6</td></tr><tr><td>78.9</td><td>10.1</td></tr></table>"
    out, stats = apply_document_postproc_v46(md)
    assert stats["tables_promoted_thead"] == 0
    assert "<thead>" not in out


def test_katex_safe_math_wrapping_and_tag_sanitization() -> None:
    md = (
        "Equation:\n"
        "\\begin{align}\n"
        "x_1_2 + y^a^b = \\operatorname*{arg\\,max} f(x) \\label{eq:1} \\tag{1}\n"
        "\\end{align}\n"
        "Inline $\\mathrm{f o r~} x > 0$."
    )
    out, stats = apply_document_postproc_v46(md)
    assert stats["math_envs_wrapped"] == 1
    assert stats["math_sanitized"] >= 2
    assert "$$" in out
    assert "\\label{eq:1}" not in out
    assert "\\tag{1}" not in out
    assert "\\operatorname{" in out
    assert "x_{1_2}" in out
    assert "y^{a^b}" in out
    assert "\\mathrm{for~}" in out


def test_hygiene_fence_loop_stray_cjk_and_bare_pagenum() -> None:
    prose = (
        "This archival document discusses financial accounting standards in detail across multiple "
        "paragraphs with clear English prose and structured observations throughout the report."
    )
    md = (
        "```markdown\n"
        "- 12 -\n"
        f"{prose} 的\n"
        "Normal line A\n"
        + ("Repeated hallucination line here\n" * 7)
        + "```"
    )
    out, stats = apply_document_postproc_v46(md)
    assert stats["fences_unwrapped"] == 1
    assert stats["loops_trimmed"] == 1
    assert stats["stray_cjk_removed"] == 1
    assert stats["bare_pagenums_removed"] == 1
    assert "```" not in out
    assert "的" not in out
    assert not out.startswith("- 12 -")
    assert out.count("Repeated hallucination line here") == 1


def test_structured_catalog_not_truncated_by_loop_guard() -> None:
    lines = [f"Course {i}: Algorithms\nCredit Hours: 3" for i in range(1, 10)]
    md = "\n".join(lines)
    out, stats = apply_document_postproc_v46(md)
    assert stats["loops_trimmed"] == 0
    assert "Course 9: Algorithms" in out


def test_select_safe_hf_boxes_v52_high_conf_override_and_body_guard() -> None:
    # High-conf header in top 12% overrides weaker overlapping text duplicate,
    # while mid-page header overlapping strong body text stays protected.
    blocks = [
        {"label": "header", "confidence": 0.96, "polygon": [[50, 20], [750, 20], [750, 70], [50, 70]]},
        {"label": "text", "confidence": 0.80, "polygon": [[55, 22], [740, 22], [740, 68], [55, 68]]},
        {"label": "header", "confidence": 0.90, "polygon": [[50, 400], [750, 400], [750, 460], [50, 460]]},
        {"label": "text", "confidence": 0.95, "polygon": [[50, 395], [750, 395], [750, 500], [50, 500]]},
    ]
    sel, prot = select_safe_hf_boxes_v52(blocks, page_width=1000, page_height=1000)
    assert len(sel) == 1
    assert sel[0]["polygon"][0][1] == 20
    assert len(prot) == 1


def test_optin_default_off_across_all_profiles_and_client_1pass_wiring(tmp_path: Path) -> None:
    for profile in ("standard", "production_1p5", "lean_fast", "high_precision_table"):
        cfg = UzhiOCRLumaConfig(serve_profile=profile)
        assert cfg.enable_document_postproc_v46 is False

    img = Image.new("RGB", (600, 800), (255, 255, 255))
    img_path = tmp_path / "p.png"
    img.save(img_path)

    raw_md = "```markdown\n<table><tr><td>Item</td><td>Val</td></tr><tr><td>A</td><td>$1 \\pm 2$</td></tr></table>\n```"
    cfg_on = UzhiOCRLumaConfig(pipeline_mode="1pass", enable_document_postproc_v46=True)
    client = UzhiOCRLumaClient(cfg_on, call_vlm_override=lambda _im, _p: raw_md)
    res = client.parse_file(img_path)
    assert "<thead>" in res["md_content"]
    assert "1 ± 2" in res["md_content"]
    assert "```" not in res["md_content"]
