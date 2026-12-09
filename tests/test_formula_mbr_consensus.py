"""Unit tests for v1.3.5 zero-GT 4-view cross-modal display formula MBR consensus."""

from __future__ import annotations

from uzhi_ocr_luma import (
    FormulaMbrConfig,
    apply_multiview_formula_mbr_to_markdown,
    canonicalize_display_formula_latex,
    evaluate_formula_mbr,
    extract_display_formulas,
    formula_canonical_similarity,
    is_valid_balanced_latex,
)


def test_canonicalize_display_formula_latex_cosmetic_invariance() -> None:
    a = r"$$ \dfrac{\mathrm{Re}\left(\widehat{x}^{\prime}\right)}{2} \leqslant \left[\begin{array}{cc} a & b \\ c & d \end{array}\right]^{\top} + \ldots $$"
    b = r"\frac{Re(\hat{x}')}{2} \leq \begin{bmatrix}a & b \\ c & d\end{bmatrix}^\top + \cdots"
    assert canonicalize_display_formula_latex(a) == canonicalize_display_formula_latex(b)
    assert formula_canonical_similarity(a, b) == 1.0

    p_arr = r"\left(\begin{matrix}1 & 2\end{matrix}\right)"
    p_mat = r"\begin{pmatrix}1 & 2\end{pmatrix}"
    assert canonicalize_display_formula_latex(p_arr) == canonicalize_display_formula_latex(p_mat)

    v_arr = r"\left|\begin{array}{c}\mathfrak{A}\end{array}\right|"
    v_mat = r"\begin{vmatrix}A\end{vmatrix}"
    assert canonicalize_display_formula_latex(v_arr) == canonicalize_display_formula_latex(v_mat)

    assert formula_canonical_similarity("", r"x + y = z") == 0.0


def test_is_valid_balanced_latex() -> None:
    assert is_valid_balanced_latex(r"\frac{a+b}{c} + \{x\} = \left(y\right)") is True
    assert is_valid_balanced_latex(r"\begin{aligned}a &= b \\ c &= d\end{aligned}") is True
    assert is_valid_balanced_latex("") is False
    assert is_valid_balanced_latex("   ") is False
    assert is_valid_balanced_latex(r"\frac{a+b}{c") is False
    assert is_valid_balanced_latex(r"a + b} = c") is False
    assert is_valid_balanced_latex(r"\begin{aligned}a = b\end{array}") is False
    assert is_valid_balanced_latex(r"\left(a + b)") is False
    assert is_valid_balanced_latex(r"\left[a + b\right] + \leftarrow") is True


def test_evaluate_formula_mbr_tier1_and_tier2_consensus() -> None:
    v1 = r"f''''(x) = (x + 3) e^{x} \qquad f^{(4)}(x) = (x + 4) e^{x}"
    fixed = r"f'''(x) = (x + 3) e^{x} \qquad f^{(4)}(x) = (x + 4) e^{x}"

    dec_t1h = evaluate_formula_mbr(v1, v1, fixed, fixed)
    assert dec_t1h.accepted is True
    assert dec_t1h.tier == "T1_v2h+v3"
    assert dec_t1h.selected_latex == fixed
    assert dec_t1h.pair_sim == 1.0

    dec_t1f = evaluate_formula_mbr(v1, fixed, v1, fixed)
    assert dec_t1f.accepted is True
    assert dec_t1f.tier == "T1_v2f+v3"
    assert dec_t1f.selected_latex == fixed

    dec_t2 = evaluate_formula_mbr(v1, fixed, fixed, None)
    assert dec_t2.accepted is True
    assert dec_t2.tier == "T2_v2h+v2f"
    assert dec_t2.selected_latex == fixed

    dec_veto = evaluate_formula_mbr(v1, fixed, fixed, v1)
    assert dec_veto.accepted is False
    assert dec_veto.reason == "v3_veto"
    assert dec_veto.selected_latex == v1


def test_evaluate_formula_mbr_safety_guards() -> None:
    cfg = FormulaMbrConfig()
    assert cfg.t1_min_agree == 0.96
    assert cfg.t2_min_agree == 0.985
    assert cfg.min_len_ratio == 0.85
    assert cfg.max_len_ratio == 1.25
    assert cfg.sibling_margin == 0.03
    assert cfg.v3_veto_tol == 0.005

    assert evaluate_formula_mbr("a=b", "a=c", "a=c", "a=c").reason == "too_short"

    v1_cos = r"\dfrac{a + b + c}{d + e + f} = 1"
    v2_cos = r"\frac{a + b + c}{d + e + f} = 1"
    dec_cos = evaluate_formula_mbr(v1_cos, v2_cos, v2_cos, v2_cos)
    assert dec_cos.accepted is False
    assert dec_cos.selected_latex == v1_cos

    v1_ok = r"\sum_{i=1}^{n} x_{i}^{2} + y_{i}^{2} = R^{2}"
    bad_cand = r"\sum_{i=1}^{n} x_{i}^{2} + z_{i}^{2} = R^{2"
    dec_bad = evaluate_formula_mbr(v1_ok, bad_cand, bad_cand, bad_cand)
    assert dec_bad.accepted is False
    assert dec_bad.reason == "invalid_latex"

    short_v1 = r"E(x) = a_1 x + b_1"
    long_cand = r"E(x) = a_1 x + b_1 + c_1 x^2 + d_1 x^3"
    dec_len = evaluate_formula_mbr(short_v1, long_cand, long_cand, long_cand)
    assert dec_len.accepted is False
    assert dec_len.reason == "length_ratio_guard"

    v1_eq = r"\alpha_{1} x + \beta_{1} y + \gamma_{1} z = 0"
    cand_eq = r"\alpha_{2} x + \beta_{2} y + \gamma_{2} z = 0"
    dec_sib = evaluate_formula_mbr(v1_eq, cand_eq, cand_eq, cand_eq, sibling_formulas=[cand_eq])
    assert dec_sib.accepted is False
    assert dec_sib.reason == "sibling_collision"


def test_apply_multiview_formula_mbr_to_markdown_preserves_formatting() -> None:
    md = (
        "Intro paragraph.\n\n"
        "$$\n"
        r"u(\delta P_{D}) == \frac{2\%}{23.0} = 0.087 \text{ dB}"
        "\n$$\n\n"
        "Middle text.\n\n"
        r"$$ d_{f} = \frac{f x w_{k} b^{4}}{D} \eta $$"
        "\n"
    )
    assert len(extract_display_formulas(md)) == 2
    fix1 = r"u(\delta P_{D}) = \frac{2\%}{23.0} = 0.087 \text{ dB}"
    fix2 = r"d_{f} = \frac{\mu w_{k} b^{4}}{D} \eta"

    updated, events = apply_multiview_formula_mbr_to_markdown(
        md,
        v2f_formulas=[fix1, fix2],
        v2h_formulas=[fix1, fix2],
        v3_formulas=[fix1],
    )
    assert len(events) == 2
    assert "Intro paragraph." in updated
    assert "Middle text." in updated
    assert fix1 in updated
    assert fix2 in updated
    assert "==" not in updated
    assert updated.startswith("Intro paragraph.\n\n$$\n")
