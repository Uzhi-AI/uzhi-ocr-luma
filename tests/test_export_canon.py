"""Unit tests for conservative, idempotent export canonicalization (`export_canon.py`)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from uzhi_ocr_luma import UzhiOCRLumaConfig, apply_export_canonicalization


def _load_script(name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ruled_grid_converted_and_idempotent() -> None:
    md = r"$$ \begin{array}{|l|l|} \hline A_1 & B \\ \hline C & D \\ \hline \end{array} $$"
    out, counts = apply_export_canonicalization(md)
    assert out == '<table border="1"><tr><td>A<sub>1</sub></td><td>B</td></tr><tr><td>C</td><td>D</td></tr></table>'
    assert counts == {"grid": 1}
    assert apply_export_canonicalization(out) == (out, {})


def test_ruled_grid_preserves_numeric_and_unsafe_arrays() -> None:
    for keep in (
        r"$$ \begin{array}{|c|c|} \hline 1 & 2 \\ \hline 3 & 4 \\ \hline \end{array} $$",
        r"$$ \begin{array}{|l|l|} \hline A_b_c & D \\ \hline E & F \\ \hline \end{array} $$",
        r"$$ \begin{array}{|l|l|} \hline A & B \\ \hline C \\ \hline \end{array} $$",
    ):
        assert apply_export_canonicalization(keep) == (keep, {})


def test_localized_marks_cjk_only_and_guards() -> None:
    cjk = "<table><tr><td>项目</td><td>✓</td><td>✗</td></tr></table>"
    out, counts = apply_export_canonicalization(cjk)
    assert out == "<table><tr><td>项目</td><td>√</td><td>×</td></tr></table>"
    assert counts == {"marks": 1}
    assert apply_export_canonicalization(out) == (out, {})

    for keep in (
        "<table><tr><td>Item</td><td>✓</td><td>✗</td></tr></table>",
        "<table><tr><td>项目</td><td>✓</td></tr></table>",
        "<table><tr><td>项目</td><td>✓</td><td><code>✗</code></td></tr></table>",
        "<table><tr><td>项目</td><td>✓</td><td><table><tr><td>✗</td></tr></table></td></tr></table>",
    ):
        assert apply_export_canonicalization(keep) == (keep, {})


def test_aligned_only_unpacks_and_keeps_unsafe_blocks() -> None:
    s1 = r"$$ \begin{aligned} f(x) &= x+1 \\ &= 2 \end{aligned} $$"
    out1, c1 = apply_export_canonicalization(s1)
    assert out1 == "$$ f(x) = x+1 $$\n\n$$ = 2 $$" and c1 == {"aligned_only": 1}
    assert apply_export_canonicalization(out1) == (out1, {})

    # Multi-line display $$ \n \begin{aligned} ... \end{aligned} \n $$ also unpacks cleanly
    s1_ml = "$$\n\\begin{aligned}\nf(x) &= x+1 \\\\\n&= 2\n\\end{aligned}\n$$"
    out1_ml, c1_ml = apply_export_canonicalization(s1_ml)
    assert out1_ml == "$$ f(x) = x+1 $$\n\n$$ = 2 $$" and c1_ml == {"aligned_only": 1}
    assert apply_export_canonicalization(out1_ml) == (out1_ml, {})

    # Illegal nested align*/align inside $$...$$ is repaired to aligned & unpacked
    for nested in (
        r"$$ \begin{align*} f(x) &= x+1 \\ &= 2 \end{align*} $$",
        r"$$ \begin{align} f(x) &= x+1 \\ &= 2 \end{align} $$",
    ):
        out_n, c_n = apply_export_canonicalization(nested)
        assert out_n == "$$ f(x) = x+1 $$\n\n$$ = 2 $$"
        assert c_n == {"latex_validity": 1, "aligned_only": 1}
        assert apply_export_canonicalization(out_n) == (out_n, {})

    s2 = r"$$ \begin{aligned} &= \sum_{\substack{a=1 \\ b=2}} c \\ &= d \end{aligned} $$"
    out2, c2 = apply_export_canonicalization(s2)
    assert out2 == r"$$ = \sum_{\substack{a=1 \\ b=2}} c $$" + "\n\n" + r"$$ = d $$" and c2 == {"aligned_only": 1}

    for keep in (
        r"\begin{align*} f(x) &= x+1 \\ &= 2 \end{align*}",
        r"$$ \begin{aligned} x &= \begin{cases} 1 \\ 2 \end{cases} \\ y &= 3 \end{aligned} $$",
        r"$$ \begin{aligned} x &= 1 \tag{1} \\ y &= 2 \end{aligned} $$",
        r"$$ \begin{aligned} a &= b & c &= d \\ e &= f & g &= h \end{aligned} $$",
        r"$$ \begin{aligned} x \\ y \end{aligned} $$",
        "```\n" + s1 + "\n```",
    ):
        assert apply_export_canonicalization(keep) == (keep, {})


def test_pure_arith_unwraps_only_operator_bearing_ascii() -> None:
    s = "$$ 47.95+22.95-37.35=33.55 $$"
    assert apply_export_canonicalization(s) == ("47.95+22.95-37.35=33.55", {"pure_arith": 1})
    assert apply_export_canonicalization("47.95+22.95-37.35=33.55") == ("47.95+22.95-37.35=33.55", {})
    for keep in ("$$ 0 = 0 $$", "$$ x + 1 = 2 $$", "$$ 2^3 + 1 = 9 $$", "$$ \\frac{1}{2} + \\frac{1}{2} = 1 $$"):
        assert apply_export_canonicalization(keep) == (keep, {})


def test_config_and_cli_wiring(monkeypatch) -> None:
    monkeypatch.delenv("UZHI_OCR_LUMA_ENABLE_EXPORT_CANONICALIZATION", raising=False)
    assert UzhiOCRLumaConfig().enable_export_canonicalization is True

    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_EXPORT_CANONICALIZATION", "0")
    assert UzhiOCRLumaConfig().enable_export_canonicalization is False

    monkeypatch.delenv("UZHI_OCR_LUMA_ENABLE_EXPORT_CANONICALIZATION", raising=False)
    eval_odb = _load_script("eval_omnidocbench")
    args_on = eval_odb.build_parser().parse_args(["--images", ".", "--output", "."])
    assert eval_odb.resolve_eval_config(args_on).enable_export_canonicalization is True
    args_off = eval_odb.build_parser().parse_args(["--images", ".", "--output", ".", "--disable-export-canon"])
    assert eval_odb.resolve_eval_config(args_off).enable_export_canonicalization is False
    worker_cmd = eval_odb._build_worker_cmd(args_off, names_txt=Path("n.txt"), summary_out=Path("s.json"), vllm_url="http://x/v1")
    assert "--disable-export-canon" in worker_cmd

    eval_r5 = _load_script("eval_real5")
    r5_args = eval_r5.build_parser().parse_args(["--dataset-root", ".", "--output", ".", "--workers", "2", "--disable-export-canon"])
    assert r5_args.workers == 2
    assert r5_args.disable_export_canon is True
