"""Tests for v3.1.18 vertical-slice shadow check (Z1b) and lossless bullet-split 3-row prose table merge (Z4)."""

from __future__ import annotations

from uzhi_ocr_luma.adaptive_hybrid_1p5 import (
    _ordered_row_subseq_ratio,
    detect_shadow_table_hallucination_loop,
)
from uzhi_ocr_luma.zero_lora_v150_pipeline import collapse_bullet_split_prose_3row_tables


def test_z1b_catches_tall_vertical_slice_shadow_with_extra_right_columns() -> None:
    """Right-half vertical-slice shadow with extra columns (row_ov >= 0.50, < 0.70) must be detected."""
    full_rows = [
        ["MetricA", "MetricB", "MetricC", "MetricD", "MetricE", "Rate", "Bps", "Date", "Fx"]
    ] + [
        [f"Country{r}", f"{1.1+r:.1f}", f"Q{r%4+1}", f"{2.2+r:.1f}", f"{3.3+r:.1f}", f"{4.0+r:.1f}", f"{10*r}.5", f"Jan{r+1}", f"C{r}"]
        for r in range(15)
    ]
    slice_rows = [["Rate", "Bps", "Date", "Fx", "Spot"]] + [
        [f"{4.0+r:.1f}", f"{10*r}.5", f"Jan{r+1}", f"C{r}", f"S{r}"]
        for r in range(15)
    ]
    other_rows = [[f"Row{r}", f"Val{r}", f"{50+r}"] for r in range(6)]

    def _html(rs: list[list[str]]) -> str:
        return "<table border=1>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rs) + "</table>"

    t_full, t_slice, t_other = _html(full_rows), _html(slice_rows), _html(other_rows)
    assert _ordered_row_subseq_ratio(t_slice, t_full, min_row_ov=0.50) >= 0.90
    n_sh, pairs = detect_shadow_table_hallucination_loop(f"{t_full}\n\n{t_slice}\n\n{t_other}")
    assert n_sh == 1 and pairs[0][0] == 1 and pairs[0][1] == 0 and pairs[0][2] < 0.85


def test_z4_merges_bullet_split_3row_prose_table_losslessly() -> None:
    """Bullet-split 3-row prose table with empty non-leading cell in row 1 collapses losslessly to 2 rows."""
    p_long_a = "First detailed compliance paragraph explaining internal controls and qualification checks across branches. " * 2
    p_long_b = "Second detailed compliance paragraph covering live-stream governance, audit trails, and employee review rules. " * 2
    tbl = (
        "<table border=1>"
        "<tr><td>Issue</td><td>Measure</td><td>Analysis</td></tr>"
        f"<tr><td>· Item one description</td><td></td><td>{p_long_a}</td></tr>"
        f"<tr><td>· Item two description</td><td>Warning letter and extra audits.</td><td>{p_long_b}</td></tr>"
        "</table>"
    )
    md = f"Intro prose.\n\n{tbl}\n\nOutro prose."
    events: list[dict[str, object]] = []
    out = collapse_bullet_split_prose_3row_tables(md, events)
    assert len(events) == 1
    assert events[0]["pillar"] == "v150_collapse_bullet_split_prose_3row"
    assert out.count("<tr") == 2
    assert "Warning letter and extra audits." in out
    assert "Intro prose." in out and "Outro prose." in out


def test_z4_skips_tables_without_bullets_or_empty_cell_or_with_spans() -> None:
    """Tables without leading bullets, without empty row-1 cells, or with spans must stay untouched."""
    p_long = "Long narrative analysis text that exceeds the minimum character threshold cleanly. " * 5
    no_bullet = (
        "<table border=1>"
        "<tr><td>Issue</td><td>Measure</td><td>Analysis</td></tr>"
        f"<tr><td>Item one</td><td></td><td>{p_long}</td></tr>"
        f"<tr><td>Item two</td><td>Fine</td><td>{p_long}</td></tr>"
        "</table>"
    )
    no_empty = (
        "<table border=1>"
        "<tr><td>Issue</td><td>Measure</td><td>Analysis</td></tr>"
        f"<tr><td>· Item one</td><td>Notice</td><td>{p_long}</td></tr>"
        f"<tr><td>· Item two</td><td>Fine</td><td>{p_long}</td></tr>"
        "</table>"
    )
    with_span = no_bullet.replace("<td>Item one</td>", '<td rowspan="2">Item one</td>')
    for sample in (no_bullet, no_empty, with_span):
        evs: list[dict[str, object]] = []
        assert collapse_bullet_split_prose_3row_tables(sample, evs) == sample
        assert evs == []


def test_z7_merges_4row_ul_li_bullet_split_prose_table_losslessly() -> None:
    """4-row single-record prose table split with <ul><li> items and an empty cell merges to 2 rows."""
    p_a = "First detailed compliance guidance paragraph covering branch qualification and internal review controls. " * 2
    p_b = "Second detailed compliance guidance paragraph covering disclosure accuracy and live-stream audit logs. " * 2
    tbl = (
        "<table border=1>"
        "<tr><td>Issue</td><td>Measure</td><td>Analysis</td></tr>"
        "<tr><td><ul><li>First issue detail.</li></ul></td><td>Introductory note:</td><td></td></tr>"
        f"<tr><td><ul><li>Second issue detail.</li></ul></td><td>Warning letter;</td><td><ul><li>{p_a}</li></ul></td></tr>"
        f"<tr><td><ul><li>Third issue detail.</li></ul></td><td>Extra audits.</td><td>{p_b}</td></tr>"
        "</table>"
    )
    md = f"Header prose.\n\n{tbl}\n\nFooter prose."
    events: list[dict[str, object]] = []
    out = collapse_bullet_split_prose_3row_tables(md, events)
    assert len(events) == 1
    assert events[0]["orig_rows"] == 4
    assert out.count("<tr") == 2
    assert "<ul" not in out and "<li" not in out
    assert "Third issue detail." in out and "Extra audits." in out
    assert "Header prose." in out and "Footer prose." in out


def test_z7_skips_numeric_data_tables_with_bullets() -> None:
    """Tables containing numeric-only data cells must never be collapsed even with bullets and blanks."""
    p_long = "Detailed explanatory note about reporting methodology and regulatory adjustments across periods. " * 4
    tbl = (
        "<table border=1>"
        "<tr><td>Item</td><td>Amount</td><td>Notes</td></tr>"
        f"<tr><td>· Alpha</td><td></td><td>{p_long}</td></tr>"
        f"<tr><td>· Beta</td><td>1,234.56</td><td>{p_long}</td></tr>"
        "</table>"
    )
    evs: list[dict[str, object]] = []
    assert collapse_bullet_split_prose_3row_tables(tbl, evs) == tbl
    assert evs == []
