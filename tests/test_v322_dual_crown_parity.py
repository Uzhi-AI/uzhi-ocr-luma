"""Unit tests for v3.2.2 Dual-Crown upgrades:
  1. Native pure-CPU Zero-UVDoc ``physrect`` (``luma_rigid`` default, config/CLI/client wiring, tiny-image safety)
  2. ``v3.61`` loop detectors, short-stub under-emission gate, and 4-band ultra-dense table helpers
  3. ``v3.6.2`` universal LaTeX/HTML AST canonicalization (invalid-LaTeX repairs, array derivations,
     unbalanced-paren rejoin, unit exponents, table typography, consecutive table dedup, loop trim)
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from uzhi_ocr_luma import (
    PhysRectifier,
    RectificationConfig,
    UzhiOCRLumaClient,
    UzhiOCRLumaConfig,
    __version__,
    apply_export_canonicalization,
    rectify_document,
    rectify_for_luma,
)
from uzhi_ocr_luma.adaptive_hybrid_1p5 import (
    _detect_linear_contiguous_loop_v331,
    _detect_short_consec_prose_loop_v36,
    _detect_short_stub_loop_v36,
    detect_severe_repetition_loop,
)


def _load_script(name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_physrect_zero_neural_static_audit_and_luma_rigid_profile() -> None:
    assert __version__ == "3.4.0"
    src_path = Path(__file__).resolve().parents[1] / "src" / "uzhi_ocr_luma" / "physrect.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    banned = {"torch", "torchvision", "onnx", "onnxruntime", "paddle", "paddleocr", "tensorflow", "uvdoc", "cupy"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0].lower() not in banned
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0].lower() not in banned

    pr = PhysRectifier(profile="luma_rigid")
    assert pr.config.enable_quad_homography is True
    assert pr.config.enable_deskew is True
    assert pr.config.enable_moire is True
    assert pr.config.enable_unwarp is False
    assert pr.config.enable_illumination is False


def test_physrect_tiny_and_clean_digital_zero_harm() -> None:
    tiny = np.full((16, 16, 3), 255, dtype=np.uint8)
    out_tiny, rc_tiny = rectify_document(tiny, config=RectificationConfig())
    assert out_tiny is tiny
    assert rc_tiny.any_triggered is False
    assert rc_tiny.is_clean_digital is True

    # Crisp synthetic clean digital page -> bit-exact passthrough
    img = np.full((1200, 900, 3), 255, dtype=np.uint8)
    for i in range(18):
        cv2.putText(
            img,
            "Uzhi-OCR Luma 3.2.2 Zero-UVDoc Clean Digital Invariant",
            (70, 90 + i * 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
    out_clean, rc_clean = rectify_for_luma(img)
    assert rc_clean.is_clean_digital is True
    assert rc_clean.any_triggered is False
    assert np.array_equal(out_clean, img)

    pr = PhysRectifier(profile="luma_rigid")
    pil_in = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    pil_out, rc_pil = pr.rectify_pil(pil_in)
    assert pil_out is pil_in
    assert rc_pil.any_triggered is False


def test_physrect_config_client_and_eval_cli_wiring(monkeypatch) -> None:
    monkeypatch.delenv("UZHI_OCR_LUMA_ENABLE_UZHI_PHYSRECT", raising=False)
    monkeypatch.delenv("UZHI_OCR_LUMA_UZHI_PHYSRECT_PROFILE", raising=False)
    cfg = UzhiOCRLumaConfig()
    assert cfg.enable_uzhi_physrect is True
    assert cfg.uzhi_physrect_profile == "luma_rigid"
    assert cfg.enable_uvdoc_dewarp is False

    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_UZHI_PHYSRECT", "0")
    assert UzhiOCRLumaConfig().enable_uzhi_physrect is False
    monkeypatch.delenv("UZHI_OCR_LUMA_ENABLE_UZHI_PHYSRECT", raising=False)

    client = UzhiOCRLumaClient(UzhiOCRLumaConfig(enable_layout_sidecar=False))
    rd = client.runtime_readiness()
    assert rd["uzhi_physrect_active"] is True
    assert rd["uzhi_physrect_profile"] == "luma_rigid"
    assert "physrect=ON(luma_rigid)" in rd["status_line"]

    client_off = UzhiOCRLumaClient(UzhiOCRLumaConfig(enable_layout_sidecar=False, enable_uzhi_physrect=False))
    rd_off = client_off.runtime_readiness()
    assert rd_off["uzhi_physrect_active"] is False
    assert "physrect=OFF" in rd_off["status_line"]

    eval_odb = _load_script("eval_omnidocbench")
    args_def = eval_odb.build_parser().parse_args(["--images", ".", "--output", "."])
    assert eval_odb.resolve_eval_config(args_def).enable_uzhi_physrect is True
    assert eval_odb.resolve_eval_config(args_def).uzhi_physrect_profile == "luma_rigid"
    args_off = eval_odb.build_parser().parse_args(
        ["--images", ".", "--output", ".", "--disable-uzhi-physrect", "--uzhi-physrect-profile", "luma_safe"]
    )
    cfg_off = eval_odb.resolve_eval_config(args_off)
    assert cfg_off.enable_uzhi_physrect is False
    assert cfg_off.uzhi_physrect_profile == "luma_safe"
    wcmd = eval_odb._build_worker_cmd(args_off, names_txt=Path("n.txt"), summary_out=Path("s.json"), vllm_url="http://x/v1")
    assert "--disable-uzhi-physrect" in wcmd
    assert "--uzhi-physrect-profile" in wcmd

    eval_r5 = _load_script("eval_real5")
    r5_args = eval_r5.build_parser().parse_args(
        ["--dataset-root", ".", "--output", ".", "--disable-uzhi-physrect", "--uzhi-physrect-profile", "luma_geom"]
    )
    assert r5_args.disable_uzhi_physrect is True
    assert r5_args.uzhi_physrect_profile == "luma_geom"


def test_v361_loop_and_stub_detectors() -> None:
    # 1) Linear contiguous prose repeat loop
    rep_prose = "This is a degenerate repeated sentence in prose. " * 6
    assert _detect_linear_contiguous_loop_v331(rep_prose) != ""
    is_loop, diag = detect_severe_repetition_loop("x" * 1300 + "\n" + rep_prose)
    assert is_loop is True
    assert diag["linear_loop"]

    # 2) Short consecutive prose line loop (>= 6 lines)
    consec_md = "Heading\n" + "\n".join(["重复短行"] * 7)
    assert _detect_short_consec_prose_loop_v36(consec_md) != ""

    # 3) Short stub loop (< 450 chars, >= 4 consecutive lines)
    stub = "\n".join(["错误输出"] * 4)
    assert _detect_short_stub_loop_v36(stub) is True
    assert _detect_short_stub_loop_v36("<table><tr><td>OK</td></tr></table>\n" * 5) is False


def test_v362_export_canon_universal_ast_rules_and_idempotence() -> None:
    # 1) Unmatched \end{array} + nested array unwrap + embedded single-col array + bare & matrix + top-level \\
    cases = [
        (r"$$ a & b \\ c & d \end{array} $$", r"\begin{array}{cc}"),
        (
            r"$$ \begin{array}{l} \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} \end{array} $$",
            r"\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}",
        ),
        (r"$$ 1 & 2 \\ 3 & 4 $$", r"\begin{array}{cc}"),
        (
            r"$$ A = \begin{array}{l} x+1 \\ y+2 \end{array} $$",
            r"\begin{aligned}",
        ),
        (r"$$ x = 1 \\ y = 2 $$", "$$ x = 1 $$\n\n$$ y = 2 $$"),
    ]
    for src, expected_sub in cases:
        out, counts = apply_export_canonicalization(src)
        assert expected_sub in out, f"src={src!r} -> out={out!r}"
        assert counts
        assert apply_export_canonicalization(out) == (out, {})

    # 2) Split continuation array derivation
    arr_deriv = "$$\n\\begin{array}{rl}\nf(x) &= x^2 + 1 \\\\\n&= (x-1)^2 + 2x\n\\end{array}\n$$"
    out_ad, c_ad = apply_export_canonicalization(arr_deriv)
    assert out_ad == "$$ f(x) = x^2 + 1 $$\n\n$$ = (x-1)^2 + 2x $$"
    assert c_ad == {"array_derivations": 1}
    assert apply_export_canonicalization(out_ad) == (out_ad, {})

    # 3) Unbalanced paren display math rejoin (opt-in flag)
    paren_md = "$$\n(a + b\n$$\n\n$$\n+ c) = d\n$$"
    out_p, c_p = apply_export_canonicalization(paren_md, paren_rejoin=True)
    assert out_p == "$$\n(a + b + c) = d\n$$"
    assert c_p == {"paren_rejoin": 1}
    assert apply_export_canonicalization(out_p, paren_rejoin=True) == (out_p, {})

    # 4) Fragmented unit exponents
    unit_md = "面积为 5.076 m $^{2}$，体积 12 cm $^{3}$。"
    out_u, c_u = apply_export_canonicalization(unit_md)
    assert r"$5.076\,\text{m}^{2}$" in out_u and r"$12\,\text{cm}^{3}$" in out_u
    assert c_u == {"unit_exponents": 2}
    assert apply_export_canonicalization(out_u) == (out_u, {})

    # 5) Table typography ($\checkmark$, $\pm$, spaced single-Han header) + duplicate table dedup
    tbl = (
        "<table><tr><th>名 称</th><th>状 态</th><th>误差</th></tr>"
        "<tr><td>指标A</td><td>$\\checkmark$</td><td>$\\pm$</td></tr>"
        "<tr><td>指标B</td><td>$\\surd$</td><td>$\\leq$</td></tr>"
        "<tr><td>指标C</td><td>说明文字足够长以超过一百五十个字符阈值用于测试连续重复表去重逻辑</td><td>100</td></tr></table>"
    )
    dup_tbl = tbl + "\n\n" + tbl
    out_t, c_t = apply_export_canonicalization(dup_tbl)
    assert out_t.count("<table") == 1
    assert "<th>名称</th>" in out_t and "<td>√</td>" in out_t and "<td>±</td>" in out_t and "<td>≤</td>" in out_t
    assert c_t["table_dedup"] == 1 and c_t["table_typography"] == 1
    assert apply_export_canonicalization(out_t) == (out_t, {})

    # 6) Repetition loop trimmer skips tables & code fences
    loop_doc = "Header\n" + "\n".join(["这是一个长度超过八个字符的重复退化行。"] * 14) + "\n"
    out_l, c_l = apply_export_canonicalization(loop_doc)
    assert out_l.count("这是一个长度超过八个字符的重复退化行。") == 3
    assert c_l["loop_trim"] == 11
    assert apply_export_canonicalization(out_l) == (out_l, {})

    fenced = "```\n" + arr_deriv + "\n```\n"
    assert apply_export_canonicalization(fenced) == (fenced, {})

    # 7) Wrapped-paren inside aligned & stray \end{array} must reach 1-pass fixed-point idempotence
    wrapped_aligned = "$$\n\\begin{align*}\nS &= (a + b \\\\\n&+ c + d) \\\\\n&= e\n\\end{align*}\n$$"
    out_wa, _ = apply_export_canonicalization(wrapped_aligned)
    assert "$$ S = (a + b $$\n\n$$ + c + d) $$\n\n$$ = e $$" == out_wa
    assert apply_export_canonicalization(out_wa) == (out_wa, {})

    stray_end = r"$$ A = \begin{array}{l} x \\ y \end{array} + z \end{array} $$"
    out_se, _ = apply_export_canonicalization(stray_end)
    assert apply_export_canonicalization(out_se) == (out_se, {})


def test_v322_export_canon_preserves_valid_multi_col_sibling_and_ruled_arrays() -> None:
    # 1) Multi-column outer array containing matrices must NOT be unwrapped
    multi_col = r"$$ \begin{array}{cc} \begin{bmatrix} 1 \end{bmatrix} & \begin{bmatrix} 2 \end{bmatrix} \end{array} $$"
    out_mc, c_mc = apply_export_canonicalization(multi_col)
    assert r"\begin{array}{cc}" in out_mc and r"\end{array}" in out_mc
    assert c_mc == {}

    # 2) Sibling wrapped arrays must unwrap each sibling cleanly without dropping the '+' separator
    siblings = (
        r"$$ \begin{array}{l}\begin{bmatrix}1\end{bmatrix}\end{array}"
        r" + \begin{array}{l}\begin{bmatrix}2\end{bmatrix}\end{array} $$"
    )
    out_sib, c_sib = apply_export_canonicalization(siblings)
    assert r"\begin{bmatrix}1\end{bmatrix} + \begin{bmatrix}2\end{bmatrix}" in out_sib
    assert r"\begin{array}" not in out_sib
    assert c_sib.get("latex_validity") == 1
    assert apply_export_canonicalization(out_sib) == (out_sib, {})

    # 3) Outer array with \hline must NOT be unwrapped
    with_hline = r"$$ \begin{array}{l} \hline \begin{bmatrix} 1 \end{bmatrix} \\ \hline \end{array} $$"
    out_hl, c_hl = apply_export_canonicalization(with_hline)
    assert r"\begin{array}{l}" in out_hl and r"\hline" in out_hl
    assert c_hl == {}

    # 4) Embedded single-col array with vertical bar or \hline must NOT convert to aligned
    emb_bar = r"$$ A = \begin{array}{|c|} x \\ y \end{array} $$"
    assert apply_export_canonicalization(emb_bar) == (emb_bar, {})
    emb_hl = r"$$ A = \begin{array}{c} \hline x \\ \hline y \end{array} $$"
    assert apply_export_canonicalization(emb_hl) == (emb_hl, {})


def test_v322_export_canon_single_pass_idempotence_dedup_and_math_loop_guard() -> None:
    # 1) Single-pass fixed-point idempotence when aligned/array splits into pure arithmetic blocks
    aligned_arith = "$$\n\\begin{aligned}\n1 + 2 &= 3 \\\\\n3 + 4 &= 7\n\\end{aligned}\n$$"
    out_aa, c_aa = apply_export_canonicalization(aligned_arith)
    assert out_aa == "1 + 2 = 3\n\n3 + 4 = 7"
    assert c_aa["aligned_only"] == 1 and c_aa["pure_arith"] == 1
    assert apply_export_canonicalization(out_aa) == (out_aa, {})

    array_arith = "$$\n\\begin{array}{rl}\n10 + 5 &= 15 \\\\\n&= 20 - 5\n\\end{array}\n$$"
    out_ar, c_ar = apply_export_canonicalization(array_arith)
    assert out_ar.startswith("10 + 5 = 15\n\n")
    assert apply_export_canonicalization(out_ar) == (out_ar, {})

    # 2) O(N) consecutive table dedup: triple dup -> 1 copy, A/B/A untouched, short dup untouched, captioned untouched
    t_long_a = "<table><tr><td>" + ("A" * 160) + "</td></tr></table>"
    t_long_b = "<table><tr><td>" + ("B" * 160) + "</td></tr></table>"
    t_short = "<table><tr><td>short</td></tr></table>"
    out_3, c_3 = apply_export_canonicalization(f"{t_long_a}\n\n{t_long_a}\n\n{t_long_a}")
    assert out_3 == t_long_a and c_3["table_dedup"] == 2
    aba = f"{t_long_a}\n\n{t_long_b}\n\n{t_long_a}"
    assert apply_export_canonicalization(aba) == (aba, {})
    short_dup = f"{t_short}\n\n{t_short}"
    assert apply_export_canonicalization(short_dup) == (short_dup, {})
    captioned = f"{t_long_a}\n\nTable 2\n\n{t_long_a}"
    assert apply_export_canonicalization(captioned) == (captioned, {})

    # 3) trim_repetition_loops preserves display math matrix rows and Markdown pipe tables
    mat_doc = "$$\n\\begin{bmatrix}\n" + "\n".join(["1 & 0 & 0 & 0 \\\\"] * 12) + "\n\\end{bmatrix}\n$$\n"
    out_mat, c_mat = apply_export_canonicalization(mat_doc)
    assert out_mat.count("1 & 0 & 0 & 0 \\\\") == 12
    assert "loop_trim" not in c_mat

    pipe_doc = "| c1 | c2 | c3 | c4 |\n| --- | --- | --- | --- |\n" + "\n".join(["| 000 | 000 | 000 | 000 |"] * 12) + "\n"
    out_pipe, c_pipe = apply_export_canonicalization(pipe_doc)
    assert out_pipe.count("| 000 | 000 | 000 | 000 |") == 12
    assert "loop_trim" not in c_pipe


def test_v322_loop_detector_markdown_headings_table_barriers_and_linear_loop_type() -> None:
    # 1) Markdown '##' headings with 1 incrementing number MUST be detected (hashes must not count as numerals)
    md_headings = "\n\n".join(f"## 第{i}章 这是一个重复递增的超长章节标题模板" for i in range(1, 9)) + "\n" + ("背景说明" * 320)
    is_loop, diag = detect_severe_repetition_loop(md_headings)
    assert is_loop is True
    assert diag["norm_consec_max"] == 8

    # 2) Identical numbered captions separated by closed HTML tables must reset consecutive counter
    tbl_sep = "\n\n".join(
        f"图 {i} 这是跨表格分隔的正常统一编号说明文字\n<table><tr><td>数据 {i}</td></tr></table>"
        for i in range(1, 9)
    ) + "\n" + ("正常正文段落内容" * 200)
    _, diag_sep = detect_severe_repetition_loop(tbl_sep)
    assert diag_sep["norm_consec_max"] <= 1

    # 3) Structured records with >=3 numeric fields (>1200 chars) must not trigger numeral-template loop
    fin_recs = "\n".join(
        f"2025-01-{i:02d} 科目代码100{i} 本期借方发生额1234.{i:02d} 期末余额9876.{i:02d} 业务凭证流水号9900{i:02d}"
        for i in range(1, 35)
    )
    assert len(fin_recs) >= 1200
    is_fin_loop, diag_fin = detect_severe_repetition_loop(fin_recs)
    assert is_fin_loop is False
    assert diag_fin["norm_consec_max"] == 0 and diag_fin["norm_tot_max"] == 0

    # 4) Runaway early-return keeps linear_loop as str and populates runaway_reason
    runaway_text = ("重复故障片段" * 250) + "\n" + ("这是完全重复的退化内容片段。" * 80)
    is_ra, diag_ra = detect_severe_repetition_loop(runaway_text)
    assert is_ra is True
    assert isinstance(diag_ra["linear_loop"], str)


def test_v322_physrect_defaults_profile_parity_and_layout_bbox_frame() -> None:
    import types

    from uzhi_ocr_luma.client import _iter_normalized_layout_blocks
    from uzhi_ocr_luma.physrect import _config_for_profile

    assert RectificationConfig().num_threads is None
    cfg_rigid = _config_for_profile("luma_rigid")
    pr_rigid = PhysRectifier(profile="luma_rigid")
    assert cfg_rigid == pr_rigid.config
    assert cfg_rigid.enable_unwarp is False and cfg_rigid.enable_illumination is False

    # Layout bboxes in layout's own image_width x image_height frame (e.g. post-physrect canvas)
    layout = types.SimpleNamespace(
        image_width=500,
        image_height=1000,
        blocks=[{"category": "table", "confidence": 0.95, "bbox": [250, 500, 500, 1000]}],
    )
    norm = _iter_normalized_layout_blocks(layout, page_w=1000, page_h=2000)
    assert len(norm) == 1
    assert norm[0][4] == [500, 500, 1000, 1000]
