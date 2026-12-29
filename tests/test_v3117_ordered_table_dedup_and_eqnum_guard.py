"""Tests for v3.1.17 ordered row-subsequence table dedup/shadow guard (Z1) & Stage-4C adjacent equation-number pull guard (Z2)."""

from __future__ import annotations

from uzhi_ocr_luma.adaptive_hybrid_1p5 import (
    _ordered_row_subseq_ratio,
    dedup_near_exact_duplicate_tables,
    detect_shadow_table_hallucination_loop,
)
from uzhi_ocr_luma.zero_lora_v150_pipeline import _has_external_prose_pull


def _grid_html(rows: list[list[str]]) -> str:
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table border=1>{body}</table>"


def test_z1_preserves_distinct_numeric_puzzle_grids() -> None:
    """Two distinct 9x9 grids with identical multiset {1..9}x9 must NOT be deduped or flagged as shadows."""
    g1 = [
        ["9", "6", "4", "8", "3", "5", "7", "2", "1"],
        ["8", "1", "5", "9", "7", "2", "3", "6", "4"],
        ["7", "2", "3", "6", "1", "4", "9", "8", "5"],
        ["6", "5", "1", "4", "2", "9", "8", "7", "3"],
        ["4", "8", "9", "3", "5", "7", "2", "1", "6"],
        ["3", "7", "2", "1", "6", "8", "4", "5", "9"],
        ["5", "9", "8", "2", "4", "3", "1", "6", "7"],
        ["2", "4", "7", "5", "8", "6", "9", "3", "1"],
        ["1", "3", "6", "7", "9", "1", "5", "4", "8"],
    ]
    g2 = [
        ["7", "3", "6", "1", "8", "2", "9", "5", "4"],
        ["9", "1", "2", "4", "5", "7", "3", "6", "8"],
        ["5", "4", "8", "6", "9", "3", "7", "1", "2"],
        ["8", "2", "1", "3", "7", "9", "6", "4", "5"],
        ["6", "9", "3", "5", "4", "1", "8", "2", "7"],
        ["4", "7", "5", "8", "2", "6", "1", "9", "3"],
        ["1", "6", "9", "7", "3", "4", "2", "8", "5"],
        ["2", "8", "4", "9", "6", "5", "4", "7", "1"],
        ["3", "5", "7", "2", "1", "8", "5", "3", "9"],
    ]
    t1, t2 = _grid_html(g1), _grid_html(g2)
    assert _ordered_row_subseq_ratio(t1, t2) < 0.25
    md = f"Puzzle A\n\n{t1}\n\nPuzzle B\n\n{t2}\n\nPuzzle C\n\n{t1[:120]}</table>"
    out_md, dropped = dedup_near_exact_duplicate_tables(f"A\n\n{t1}\n\nB\n\n{t2}", min_pp_tables=1)
    assert dropped == 0
    assert out_md.count("<table") == 2
    n_sh, _ = detect_shadow_table_hallucination_loop(md)
    assert n_sh == 0


def test_z1_still_catches_row_aligned_duplicates_and_vertical_slice_shadows() -> None:
    """True exact duplicates and ordered right-half vertical-slice shadow tables must still be caught."""
    full_rows = [
        [f"Item{r}", f"Code{r}", f"{100 + r}.25", f"{200 + r}.50", f"{300 + r}.75", f"{400 + r}.10"]
        for r in range(14)
    ]
    slice_rows = [[f"{200 + r}.50", f"{300 + r}.75", f"{400 + r}.10"] for r in range(14)]
    other_rows = [[f"Other{r}", f"Val{r}", f"{900 + r}"] for r in range(6)]
    t_full = _grid_html(full_rows)
    t_slice = _grid_html(slice_rows)
    t_other = _grid_html(other_rows)

    assert _ordered_row_subseq_ratio(t_slice, t_full) == 1.0
    md_shadow = f"{t_full}\n\n{t_slice}\n\n{t_other}"
    n_sh, shadows = detect_shadow_table_hallucination_loop(md_shadow)
    assert n_sh == 1 and shadows[0][0] == 1 and shadows[0][1] == 0

    out_shadow, dropped_shadow = dedup_near_exact_duplicate_tables(md_shadow, min_pp_tables=2)
    assert dropped_shadow == 1
    assert out_shadow.count("<table") == 2

    md_exact = f"{t_full}\n\n{t_full}"
    out_exact, dropped_exact = dedup_near_exact_duplicate_tables(md_exact, min_pp_tables=0)
    assert dropped_exact == 1
    assert out_exact.count("<table") == 1


def test_z2_rejects_adjacent_equation_number_pull_and_preserves_legit_repairs() -> None:
    """Stage-4C must reject crop candidates that pull an adjacent prose equation number into $$...$$."""
    v1 = r"\mathbf{A}\mathbf{S}=\mathbf{S}\mathbf{A}=c\mathbf{A}."
    ctx_b = "multiplication by a scalar, that is,\n\n(12)\n\n"
    ctx_a = "\n\nIn particular, a scalar matrix..."

    assert _has_external_prose_pull(v1, r"( 1 2 ) \qquad \qquad \mathbf { A } \mathbf { S } = \mathbf { S } \mathbf { A } = c \mathbf { A } .", ctx_b, ctx_a) is True
    assert _has_external_prose_pull(v1, r"\mathbf{A}\mathbf{S}=\mathbf{S}\mathbf{A}=c\mathbf{A}. \qquad (12)", "", "\n\n(12)\n\n") is True
    assert _has_external_prose_pull(v1, r"\mathbf{A}\mathbf{S}=\mathbf{S}\mathbf{A}=c\mathbf{A}. \tag{12}", ctx_b, ctx_a) is True

    # Must NOT false-trigger when equation tag is already in v1, absent from adjacent prose, or non-numeric.
    assert _has_external_prose_pull(r"(12)\quad \mathbf{A}\mathbf{S}=c\mathbf{A}", r"( 1 2 ) \qquad \mathbf{A}\mathbf{S}=c\mathbf{A}", ctx_b, ctx_a) is False
    assert _has_external_prose_pull(v1, r"( 1 2 ) \qquad \mathbf{A}\mathbf{S}=c\mathbf{A}", "no tag here", "none here") is False
    assert _has_external_prose_pull(v1, r"(a, b) \qquad \mathbf{A}\mathbf{S}=c\mathbf{A}", "(a, b)\n\n", "") is False
