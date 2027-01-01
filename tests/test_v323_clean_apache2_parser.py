"""Unit tests for the 100% Apache-2.0 clean ParseBench-2 parser & grounding engine."""

from __future__ import annotations

from pathlib import Path

from uzhi_ocr_luma.pb2_apache2.apache2_grounding import (
    align_vector_text_decorations,
    ground_acroform_and_checkboxes,
    ground_vector_charts,
    ground_vector_tables,
    snap_layout_bboxes_to_pdf_ink,
)
from uzhi_ocr_luma.pb2_apache2.compliance_gate import audit_directory
from uzhi_ocr_luma.pb2_apache2.pdf_page_ir import (
    PdfFormWidget,
    PdfLine,
    PdfPageIR,
    PdfRect,
    PdfSegment,
    PdfWord,
)
from uzhi_ocr_luma.pb2_apache2.single_weight_client import (
    CleanPageParseResult,
    _parse_chart_json,
    _parse_regions_json,
    build_parsebench2_record,
    chart_json_to_html_markdown,
)


def test_compliance_gate_zero_violations() -> None:
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "uzhi_ocr_luma" / "pb2_apache2"
    assert audit_directory(pkg_dir) == []


def test_regions_and_chart_json_parsing() -> None:
    raw = '```json\n[{"bbox": [50, 60, 900, 120], "category": "doc_title", "content": "# Report"}]\n```'
    regs = _parse_regions_json(raw)
    assert regs is not None and len(regs) == 1
    assert regs[0]["bbox"] == [50.0, 60.0, 900.0, 120.0]

    chart = _parse_chart_json('{"title":"Sales","source":"None","x_title":"Year","y_title":"USD","values":{"A":{"2023":"10","2024":"20"}}}')
    assert chart is not None
    md = chart_json_to_html_markdown(chart)
    assert "<caption>Sales</caption>" in md and "<table>" in md and "<td>2024</td><td>20</td>" in md

    rec = build_parsebench2_record(
        example_id="sample_01",
        pipeline_name="uzhi_clean",
        result=CleanPageParseResult(regions=regs, markdown="# Report", page_width_px=1700, page_height_px=2200, latency_ms=120.0),
    )
    assert rec["output"]["layout_pages"][0]["width"] == 1700.0
    assert rec["output"]["layout_pages"][0]["items"][0]["bbox"]["label"] == "Title"


def test_vector_strikeout_underline_and_bbox_snap() -> None:
    w1 = PdfWord(text="Old", bbox=(100.0, 200.0, 140.0, 220.0), font_size=12.0)
    w2 = PdfWord(text="price", bbox=(145.0, 200.0, 195.0, 220.0), font_size=12.0)
    w3 = PdfWord(text="important", bbox=(220.0, 200.0, 310.0, 220.0), font_size=12.0)
    line = PdfLine(text="Old price important", bbox=(100.0, 200.0, 310.0, 220.0), words=(w1, w2, w3), font_size=12.0)
    strike_seg = PdfSegment(x0=98.0, y0=210.0, x1=197.0, y1=210.0, thickness=1.0)
    under_seg = PdfSegment(x0=218.0, y0=222.0, x1=312.0, y1=222.0, thickness=1.0)
    ir = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        words=[w1, w2, w3],
        lines=[line],
        h_lines=[strike_seg, under_seg],
        median_font_size=12.0,
    )
    regions = [{"bbox": [95.0, 197.0, 315.0, 223.0], "category": "text", "content": "Old price important"}]
    snapped = snap_layout_bboxes_to_pdf_ink(regions, ir)
    assert snapped == 1
    assert regions[0]["bbox"] == [100.0, 200.0, 310.0, 220.0]

    ns, nu, _ni, _nh = align_vector_text_decorations(regions, ir)
    assert ns == 1 and nu == 1
    assert "~~Old price~~" in regions[0]["content"]
    assert "<u>important</u>" in regions[0]["content"]


def test_acroform_checkbox_and_table_and_chart_grounding() -> None:
    # 1. AcroForm checkbox reconciliation
    ir_form = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        words=[PdfWord(text="Approved", bbox=(130.0, 100.0, 200.0, 115.0))],
        widgets=[PdfFormWidget(field_type="checkbox", name="chk1", value="Yes", is_checked=True, bbox=(105.0, 100.0, 120.0, 115.0))],
    )
    regs_form = [{"bbox": [95.0, 90.0, 300.0, 130.0], "category": "text", "content": "☐ Approved"}]
    ncb, _ = ground_acroform_and_checkboxes(regs_form, ir_form)
    assert ncb == 1 and regs_form[0]["content"] == "☑ Approved"

    # 2. Vector table single-digit OCR typo snap
    ir_tab = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        words=[
            PdfWord(text="Metric", bbox=(110.0, 110.0, 160.0, 125.0)),
            PdfWord(text="Value", bbox=(260.0, 110.0, 300.0, 125.0)),
            PdfWord(text="Revenue", bbox=(110.0, 150.0, 170.0, 165.0)),
            PdfWord(text="185.4", bbox=(260.0, 150.0, 300.0, 165.0)),
        ],
        h_lines=[
            PdfSegment(100.0, 100.0, 400.0, 100.0, 1.0),
            PdfSegment(100.0, 140.0, 400.0, 140.0, 1.0),
            PdfSegment(100.0, 180.0, 400.0, 180.0, 1.0),
        ],
        v_lines=[
            PdfSegment(100.0, 100.0, 100.0, 180.0, 1.0),
            PdfSegment(240.0, 100.0, 240.0, 180.0, 1.0),
            PdfSegment(400.0, 100.0, 400.0, 180.0, 1.0),
        ],
    )
    regs_tab = [
        {
            "bbox": [100.0, 100.0, 400.0, 180.0],
            "category": "table",
            "content": "<table><tr><th>Metric</th><th>Value</th></tr><tr><td>Revenue</td><td>135.4</td></tr></table>",
        }
    ]
    assert ground_vector_tables(regs_tab, ir_tab) == 1
    assert "<td>185.4</td>" in regs_tab[0]["content"]

    # 3. Vector chart axis-linear-regression bar calibration (value = 100 at y=100, 0 at y=300)
    ir_chart = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        words=[
            PdfWord(text="100", bbox=(110.0, 95.0, 135.0, 105.0)),
            PdfWord(text="50", bbox=(110.0, 195.0, 135.0, 205.0)),
            PdfWord(text="0", bbox=(110.0, 295.0, 135.0, 305.0)),
        ],
        rects=[
            PdfRect(200.0, 250.0, 230.0, 300.0, filled=True, fill_color=(30, 90, 200)),  # true 25.0
            PdfRect(260.0, 150.0, 290.0, 300.0, filled=True, fill_color=(30, 90, 200)),  # true 75.0
            PdfRect(320.0, 200.0, 350.0, 300.0, filled=True, fill_color=(30, 90, 200)),  # true 50.0
        ],
    )
    regs_chart = [
        {
            "bbox": [100.0, 80.0, 420.0, 330.0],
            "category": "chart",
            "content": "<img src='images/bbox_100_80_420_330.jpg' />",
            "chart_json": {
                "title": "Test",
                "source": "None",
                "x_title": "X",
                "y_title": "Y",
                "values": {"S": {"A": "23", "B": "77", "C": "48"}},
            },
        }
    ]
    assert ground_vector_charts(regs_chart, ir_chart) == 3
    assert regs_chart[0]["chart_json"]["values"]["S"] == {"A": "25", "B": "75", "C": "50"}


def test_polyline_chart_borderless_table_and_prose_digit_repair() -> None:
    from uzhi_ocr_luma.pb2_apache2.pdf_page_ir import PdfPolyline
    from uzhi_ocr_luma.pb2_apache2.vector_text_layout_engine import verify_digital_prose_tokens

    # 1. Polyline chart calibration
    ir_line = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        words=[
            PdfWord(text="100", bbox=(110.0, 95.0, 135.0, 105.0)),
            PdfWord(text="50", bbox=(110.0, 195.0, 135.0, 205.0)),
            PdfWord(text="0", bbox=(110.0, 295.0, 135.0, 305.0)),
        ],
        polylines=[
            PdfPolyline(
                points=((200.0, 260.0), (260.0, 180.0), (320.0, 120.0)),  # true 20, 60, 90
                stroke_color=(20, 100, 220),
                stroked=True,
            )
        ],
    )
    regs_line = [
        {
            "bbox": [100.0, 80.0, 420.0, 330.0],
            "category": "chart",
            "content": "",
            "chart_json": {
                "title": "Trend",
                "source": "None",
                "x_title": "Q",
                "y_title": "Pct",
                "values": {"Rate": {"Q1": "22", "Q2": "58", "Q3": "88"}},
            },
        }
    ]
    assert ground_vector_charts(regs_line, ir_line) == 3
    assert regs_line[0]["chart_json"]["values"]["Rate"] == {"Q1": "20", "Q2": "60", "Q3": "90"}

    # 2. Borderless financial table negative parenthesis recovery
    ir_fin = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        words=[
            PdfWord(text="Operating", bbox=(110.0, 150.0, 165.0, 165.0)),
            PdfWord(text="Loss", bbox=(170.0, 150.0, 200.0, 165.0)),
            PdfWord(text="(42.5)", bbox=(300.0, 150.0, 345.0, 165.0)),
        ],
    )
    regs_fin = [
        {
            "bbox": [100.0, 130.0, 400.0, 180.0],
            "category": "table",
            "content": "<table><tr><td>Operating Loss</td><td>42.5</td></tr></table>",
        }
    ]
    assert ground_vector_tables(regs_fin, ir_fin) == 1
    assert "<td>(42.5)</td>" in regs_fin[0]["content"]

    # 3. Digital prose isolated numeric OCR repair
    ir_prose = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        lines=[
            PdfLine(
                text="Total revenue reached 2025 benchmark of 489.2 million dollars.",
                bbox=(100.0, 100.0, 500.0, 120.0),
            )
        ],
    )
    regs_prose = [
        {
            "bbox": [95.0, 95.0, 505.0, 125.0],
            "category": "text",
            "content": "Total revenue reached 2025 benchmark of 439.2 million dollars.",
        }
    ]
    assert verify_digital_prose_tokens(regs_prose, ir_prose) == 1
    assert "489.2" in regs_prose[0]["content"]


def test_dualmode_apache2_chart_and_table_grounding_prompts() -> None:
    from uzhi_ocr_luma.pb2_apache2.dualmode_prompts import (
        audit_table_html,
        build_pdf_grounded_chart_prompt,
        build_pdf_grounded_table_prompt,
        extract_pdf_chart_grounding_ir,
        extract_pdf_table_grounding_ir,
        strip_spurious_chart_pct_ir,
        table_pdf_num_recall_ir,
    )
    from uzhi_ocr_luma.pb2_apache2.single_weight_client import PROMPT_CHART_JSON

    ir_chart = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        words=[
            PdfWord(text="100", bbox=(110.0, 95.0, 135.0, 105.0)),
            PdfWord(text="50", bbox=(110.0, 195.0, 135.0, 205.0)),
            PdfWord(text="0", bbox=(110.0, 295.0, 135.0, 305.0)),
            PdfWord(text="Revenue", bbox=(200.0, 60.0, 260.0, 75.0)),
            PdfWord(text="2023", bbox=(205.0, 310.0, 230.0, 322.0)),
            PdfWord(text="2024", bbox=(265.0, 310.0, 290.0, 322.0)),
        ],
        rects=[
            PdfRect(200.0, 250.0, 230.0, 300.0, filled=True, fill_color=(30, 90, 200)),
            PdfRect(260.0, 150.0, 290.0, 300.0, filled=True, fill_color=(30, 90, 200)),
        ],
    )
    cinfo = extract_pdf_chart_grounding_ir(ir_chart, bbox_norm=[90.0, 50.0, 400.0, 340.0])
    assert cinfo["has_axes"] and cinfo["has_vectors"] and cinfo["n_vec_series"] >= 1
    assert "Y_LEFT=[100,50,0]" in cinfo["context"]
    assert "VBARS[" in cinfo["context"]
    prompt_c = build_pdf_grounded_chart_prompt(PROMPT_CHART_JSON, cinfo["context"])
    assert "[ISO-32000 PDF CHART GROUNDING]" in prompt_c

    chart_obj = {"title": "Revenue", "y_title": "USD", "values": {"A": {"2023": "25%", "2024": "75%"}}}
    assert strip_spurious_chart_pct_ir(chart_obj, ir_chart, [90.0, 50.0, 400.0, 340.0]) is True
    assert chart_obj["values"]["A"] == {"2023": "25", "2024": "75"}

    ir_tbl = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        words=[
            PdfWord(text="Item", bbox=(110.0, 110.0, 150.0, 125.0)),
            PdfWord(text="2023", bbox=(260.0, 110.0, 295.0, 125.0)),
            PdfWord(text="2024", bbox=(360.0, 110.0, 395.0, 125.0)),
            PdfWord(text="Sales", bbox=(110.0, 150.0, 150.0, 165.0)),
            PdfWord(text="120.5", bbox=(260.0, 150.0, 300.0, 165.0)),
            PdfWord(text="145.0", bbox=(360.0, 150.0, 400.0, 165.0)),
        ],
        h_lines=[PdfSegment(100.0, 100.0, 420.0, 100.0, 1.0), PdfSegment(100.0, 140.0, 420.0, 140.0, 1.0)],
        v_lines=[PdfSegment(100.0, 100.0, 100.0, 180.0, 1.0), PdfSegment(240.0, 100.0, 240.0, 180.0, 1.0)],
    )
    tinfo = extract_pdf_table_grounding_ir(ir_tbl, bbox_norm=[95.0, 95.0, 425.0, 185.0])
    assert tinfo["has_pdf_signal"] and tinfo["n_rows"] == 2
    assert "PDF_TABLE_ROWS (total=2):" in tinfo["context"]
    assert "120.5" in build_pdf_grounded_table_prompt(tinfo["context"])

    aud = audit_table_html("<table><tr><th>Item</th><th>2023</th><th>2024</th></tr><tr><td>Sales</td><td>120.5</td></tr></table>")
    assert aud["valid"] and aud["col_mismatch_rows"] == 1
    rec, n_nums = table_pdf_num_recall_ir(ir_tbl, [95.0, 95.0, 425.0, 185.0], "<table><tr><td>Sales</td><td>120.5</td></tr></table>")
    assert n_nums == 4 and rec == 0.25


def test_multiview_chart_median_fusion() -> None:
    from uzhi_ocr_luma.pb2_apache2.single_weight_client import _fuse_multiview_charts

    v0 = {"title": "T", "values": {"S": {"A": "10", "B": "25"}}}
    v1 = {"title": "T", "values": {"S": {"A": "12", "B": "24"}}}
    v2 = {"title": "T", "values": {"S": {"A": "12", "B": "24"}}}
    fused = _fuse_multiview_charts([v0, v1, v2])
    assert fused is not None
    assert fused["values"]["S"] == {"A": "12", "B": "24"}


def test_multipanel_and_truncated_chart_json_recovery() -> None:
    mp_raw = '{"title":"Overview","panels":{"Panel A":{"values":{"S1":{"2023":"10","2024":"20"}}},"Panel B":{"values":{"S2":{"2023":"5","2024":"8"}}}}}'
    parsed_mp = _parse_chart_json(mp_raw)
    assert parsed_mp is not None and "panels" in parsed_mp
    md_mp = chart_json_to_html_markdown(parsed_mp)
    assert "Panel A" in md_mp and "Panel B" in md_mp and "20" in md_mp

    trunc_raw = '{"title":"Cut","values":{"S":{"2021":"10","2022":"20","2023":"3'
    parsed_tr = _parse_chart_json(trunc_raw)
    assert parsed_tr is not None
    assert parsed_tr["values"]["S"]["2022"] == "20"


def test_short_html_cell_repetition_loop_detection() -> None:
    from uzhi_ocr_luma.pb2_apache2.single_weight_client import _has_repetition_loop

    loop_tbl = "<table><tr>" + ("<td>1</td>" * 60) + "</tr></table>"
    assert _has_repetition_loop(loop_tbl) is True
    clean_tbl = "<table>" + "".join(f"<tr><td>Row {i}</td><td>{i * 17.5}</td></tr>" for i in range(40)) + "</table>"
    assert _has_repetition_loop(clean_tbl) is False


def test_loose_box_underline_and_bullet_strikeout_alignment() -> None:
    # Underline at rel_y=0.78 (LooseCharBox baseline) + bullet-prefixed strikeout with Unicode hyphen
    w_bul = PdfWord(text="•", bbox=(100.0, 200.0, 108.0, 220.0), font_size=12.0)
    w_itm = PdfWord(text="Day\u2010care", bbox=(112.0, 200.0, 190.0, 220.0), font_size=12.0)
    w_und = PdfWord(text="KeyResults", bbox=(100.0, 250.0, 220.0, 270.0), font_size=12.0)
    ir = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        words=[w_bul, w_itm, w_und],
        lines=[
            PdfLine(text="• Day\u2010care", bbox=(100.0, 200.0, 190.0, 220.0), words=(w_bul, w_itm), font_size=12.0),
            PdfLine(text="KeyResults", bbox=(100.0, 250.0, 220.0, 270.0), words=(w_und,), font_size=12.0),
        ],
        h_lines=[
            PdfSegment(x0=99.0, y0=210.0, x1=192.0, y1=210.0, thickness=0.8),
            PdfSegment(x0=99.0, y0=265.6, x1=221.0, y1=265.6, thickness=0.5),  # rel_y = 0.78!
        ],
        median_font_size=12.0,
    )
    regs = [
        {"bbox": [95.0, 195.0, 230.0, 275.0], "category": "text", "content": "- Day-care\n\nKeyResults"},
    ]
    ns, nu, _, _ = align_vector_text_decorations(regs, ir)
    assert ns == 1 and nu == 1
    assert "~~Day-care~~" in regs[0]["content"]
    assert "<u>KeyResults</u>" in regs[0]["content"]


def test_five_apache2_breakthroughs_end_to_end() -> None:
    from uzhi_ocr_luma.pb2_apache2.apache2_grounding import _wrap_phrase_in_markdown
    from uzhi_ocr_luma.pb2_apache2.single_weight_client import (
        _has_repetition_loop,
        _merge_split_table_html,
    )
    from uzhi_ocr_luma.pb2_apache2.vector_chart_engine import sanitize_chart_json_loops
    from uzhi_ocr_luma.pb2_apache2.vector_form_engine import canonicalize_forms_universal
    from uzhi_ocr_luma.pb2_apache2.vector_table_engine import repair_table_colspans_pdf_geom
    from uzhi_ocr_luma.pb2_apache2.vector_text_layout_engine import rescue_collapsed_digital_page

    # 1. Irregular entropy loop & empty-cell spam detection + split-table deduplication
    assert _has_repetition_loop("A I A I A I A A A A " * 60) is True
    assert _has_repetition_loop("<table><tr>" + "<th></th>" * 35 + "</tr></table>" + "x" * 300) is True
    varied = " ".join(f"Section {i} reports audited revenue of {120 + i * 9}M across division {i % 7}." for i in range(25))
    assert _has_repetition_loop(varied) is False
    merged_t = _merge_split_table_html(
        "<table><tr><th>Item</th><th>Val</th></tr><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr></table>",
        "<table><tr><th>Item</th><th>Val</th></tr><tr><td>B</td><td>2</td></tr><tr><td>C</td><td>3</td></tr></table>",
    )
    assert merged_t.count("<tr><td>B</td><td>2</td></tr>") == 1 and "<tr><td>C</td><td>3</td></tr>" in merged_t

    # 2. Digital page catastrophic collapse rescue (column-aware reading order, zero chart overwrite)
    c_regs = [{"bbox": [0.0, 0.0, 1000.0, 1000.0], "category": "text", "content": "The quick brown fox"}]
    ir_dig = PdfPageIR(
        width_pt=600.0,
        height_pt=800.0,
        is_digital_pdf=True,
        median_font_size=10.0,
        words=[
            PdfWord(f"word{i}", (50.0 + (i % 5) * 80.0, 50.0 + (i // 5) * 20.0, 120.0 + (i % 5) * 80.0, 65.0 + (i // 5) * 20.0))
            for i in range(40)
        ],
        lines=[
            PdfLine(" ".join(f"word{i}" for i in range(r * 5, r * 5 + 5)), (50.0, 50.0 + r * 20.0, 450.0, 65.0 + r * 20.0))
            for r in range(8)
        ],
    )
    assert rescue_collapsed_digital_page(c_regs, ir_dig) is True
    assert "word39" in c_regs[0]["content"]

    # 3. Chart JSON autoregressive loop pruning
    cj = {"title": "Trend", "values": {"S1": {"2020": "10", "2021": "20", "2105": "99", "": "0"}}}
    assert sanitize_chart_json_loops(cj) is True
    assert "2105" not in cj["values"]["S1"] and "2021" in cj["values"]["S1"]

    # 4. Pure HTML + PDFium 1D Geometric Interval-Partition DP table colspan repair
    t_regs = [
        {
            "bbox": [0.0, 0.0, 1000.0, 1000.0],
            "category": "table",
            "content": (
                "<table>"
                "<tr><td>Banner Title</td></tr>"
                "<tr><td>GroupA</td><td>GroupB</td></tr>"
                "<tr><td>Item</td><td>Q1</td><td>Q2</td><td>Q3</td><td>Q4</td></tr>"
                "<tr><td>Rev</td><td>10</td><td>20</td><td>30</td><td>40</td></tr>"
                "<tr><td>Cost</td><td>5</td><td>6</td><td>7</td><td>8</td></tr>"
                "</table>"
            ),
        }
    ]
    ir_tbl = PdfPageIR(
        width_pt=600.0,
        height_pt=800.0,
        is_digital_pdf=True,
        words=[
            PdfWord("GroupA", (210.0, 40.0, 480.0, 55.0)),
            PdfWord("GroupB", (610.0, 40.0, 880.0, 55.0)),
            PdfWord("Item", (20.0, 70.0, 120.0, 85.0)),
            PdfWord("Q1", (210.0, 70.0, 280.0, 85.0)),
            PdfWord("Q2", (410.0, 70.0, 480.0, 85.0)),
            PdfWord("Q3", (610.0, 70.0, 680.0, 85.0)),
            PdfWord("Q4", (810.0, 70.0, 880.0, 85.0)),
            PdfWord("Rev", (20.0, 100.0, 120.0, 115.0)),
            PdfWord("10", (210.0, 100.0, 280.0, 115.0)),
            PdfWord("20", (410.0, 100.0, 480.0, 115.0)),
            PdfWord("30", (610.0, 100.0, 680.0, 115.0)),
            PdfWord("40", (810.0, 100.0, 880.0, 115.0)),
        ],
    )
    assert repair_table_colspans_pdf_geom(t_regs, ir_tbl) == 2
    assert 'colspan="5"' in t_regs[0]["content"] and 'colspan="2"' in t_regs[0]["content"]

    # 5. Table cell-aware underline/strikeout wrapping + comb-box & checkbox-matrix canonicalization
    wrapped, chg = _wrap_phrase_in_markdown("<table><tr><td>10-2.905</td><td>Public Notice.</td></tr></table>", "10-2.905 Public Notice.", "<u>", "</u>")
    assert chg and "<u>10-2.905</u>" in wrapped and "<u>Public Notice.</u>" in wrapped

    f_regs = [
        {"bbox": [0.0, 0.0, 500.0, 100.0], "category": "text", "content": "Acct: 2 7 7 9 8 • 0 0 Name: R E Z R E Y N O S O Date: D D M M Y Y Y Y"},
        {
            "bbox": [0.0, 100.0, 500.0, 400.0],
            "category": "table",
            "content": "<table><tr><td>Question</td><td>Yes</td><td>No</td></tr><tr><td>Q1</td><td>☑</td><td>☐</td></tr><tr><td>Q2</td><td>☐</td><td>☑</td></tr><tr><td>Q3</td><td>☑</td><td>☐</td></tr></table>",
        },
    ]
    assert canonicalize_forms_universal(f_regs) >= 7
    assert "27798.00" in f_regs[0]["content"] and "REZREYNOSO" in f_regs[0]["content"] and "D D M M Y Y Y Y" in f_regs[0]["content"]
    assert "☑ Yes" in f_regs[1]["content"] and "☐ No" in f_regs[1]["content"]


def test_wave5_decoration_physics_and_multiblock_layout_split() -> None:
    from uzhi_ocr_luma.pb2_apache2.apache2_grounding import _wrap_phrase_in_markdown
    from uzhi_ocr_luma.pb2_apache2.pdf_page_ir import PdfChar

    # 1. Math `< ... >` must NEVER swallow prose as a fake HTML tag, and `**word**` must nest cleanly as `**<u>word</u>**`
    md_math = "Wait < 24 hours. If a patient is **unable** to void and > 600ml, scan."
    wrapped, chg = _wrap_phrase_in_markdown(
        md_math, "unable", "<u>", "</u>", prev_ctx="a patient is", next_ctx="to void and"
    )
    assert chg and "**<u>unable</u>**" in wrapped and "**<u>unable**</u>" not in wrapped

    # 2. Short context-anchored marginal strikeout must NEVER strike ambiguous repeated body words,
    #    while unique single-word occurrences still recover cleanly when OCR alters adjacent context
    body_ambig = "This class is a mandatory certification class."
    wrapped_m, chg_m = _wrap_phrase_in_markdown(body_ambig, "class", "~~", "~~", prev_ctx="Deleted:", next_ctx="")
    assert chg_m is False and "~~" not in wrapped_m
    body_uniq = "All dehydrated samples rejected."
    wrapped_u, chg_u = _wrap_phrase_in_markdown(body_uniq, "dehydrated", "~~", "~~", prev_ctx="noisy-ctx", next_ctx="")
    assert chg_u is True and "~~dehydrated~~" in wrapped_u

    # 3. Filled white underline bar (same seqno top/bottom edges) on light text + hyphen-wrap strikeout join
    def _mk_chars(s: str, x0: float, y0: float, by: float, fsn: float = 20.0, light: bool = False) -> tuple[PdfChar, ...]:
        out = []
        cx = x0
        for ch in s:
            w = 10.0 if ch != " " else 6.0
            out.append(PdfChar(ch=ch, bbox=(cx, y0, cx + w, y0 + fsn), baseline_y=by, font_size_norm=fsn, font_size=14.0, is_light=light))
            cx += w
        return tuple(out)

    c_ul = _mk_chars("Basic forces", 100.0, 100.0, 116.0, fsn=20.0, light=True)
    c_s1 = _mk_chars("or per", 300.0, 200.0, 216.0, fsn=16.0)
    c_s2 = _mk_chars("sonal property", 100.0, 222.0, 238.0, fsn=16.0)
    ir = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        median_font_size=12.0,
        lines=[
            PdfLine(text="Basic forces", bbox=(100.0, 100.0, 220.0, 120.0), font_size=14.0, chars=c_ul),
            PdfLine(text="or per", bbox=(300.0, 200.0, 360.0, 216.0), font_size=12.0, chars=c_s1),
            PdfLine(text="sonal property", bbox=(100.0, 222.0, 240.0, 238.0), font_size=12.0, chars=c_s2),
        ],
        h_lines=[
            # Same-seqno filled white underline rectangle (top & bottom edges 2.0 apart)
            PdfSegment(100.0, 118.0, 220.0, 118.0, 1.0, color=(255, 255, 255), seqno=7, is_white=True),
            PdfSegment(100.0, 120.0, 220.0, 120.0, 1.0, color=(255, 255, 255), seqno=7, is_white=True),
            # Cross-line strikeout across "or per" + "sonal"
            PdfSegment(300.0, 210.0, 360.0, 210.0, 0.8, seqno=9),
            PdfSegment(100.0, 232.0, 150.0, 232.0, 0.8, seqno=10),
        ],
    )
    regs = [
        {"bbox": [90.0, 90.0, 400.0, 260.0], "category": "text", "content": "Basic forces\n\nIncludes or personal property tax."}
    ]
    ns, nu, _, _ = align_vector_text_decorations(regs, ir)
    assert nu >= 1 and "<u>Basic forces</u>" in regs[0]["content"]
    assert ns >= 1 and "~~or personal~~" in regs[0]["content"]

    # 4. Over-merged multi-column card layout split
    words_card = [
        PdfWord("Alpha", (60.0, 240.0, 140.0, 260.0)),
        PdfWord("metric", (60.0, 265.0, 140.0, 285.0)),
        PdfWord("Beta", (200.0, 240.0, 280.0, 260.0)),
        PdfWord("score", (200.0, 265.0, 280.0, 285.0)),
        PdfWord("Gamma", (60.0, 440.0, 140.0, 460.0)),
        PdfWord("value", (60.0, 465.0, 140.0, 485.0)),
        PdfWord("Delta", (200.0, 440.0, 280.0, 460.0)),
        PdfWord("index", (200.0, 465.0, 280.0, 485.0)),
    ]
    ir_card = PdfPageIR(width_pt=612.0, height_pt=792.0, is_digital_pdf=True, words=words_card)
    card_regs = [
        {
            "bbox": [50.0, 230.0, 310.0, 620.0],
            "category": "text",
            "content": "Alpha metric\nBeta score\nGamma value\nDelta index",
        }
    ]
    snap_layout_bboxes_to_pdf_ink(card_regs, ir_card)
    assert len(card_regs) == 4
    assert card_regs[0]["bbox"] == [60.0, 240.0, 140.0, 285.0]
    assert card_regs[1]["bbox"] == [200.0, 240.0, 280.0, 285.0]


def test_wave5_chart_area_and_dual_axis_bipartite_rescue() -> None:
    from uzhi_ocr_luma.pb2_apache2.pdf_page_ir import PdfPolyline

    # Dual-axis chart: Y_LEFT 0..10 (y=300..100), Y_RIGHT 0..100 (y=300..100), sparse printed X-ticks (2000, 2002, 2004)
    ir = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        words=[
            PdfWord("10", (80.0, 95.0, 100.0, 105.0)),
            PdfWord("5", (85.0, 195.0, 100.0, 205.0)),
            PdfWord("0", (85.0, 295.0, 100.0, 305.0)),
            PdfWord("100", (420.0, 95.0, 445.0, 105.0)),
            PdfWord("50", (420.0, 195.0, 445.0, 205.0)),
            PdfWord("0", (420.0, 295.0, 445.0, 305.0)),
            PdfWord("2000", (140.0, 312.0, 160.0, 324.0)),
            PdfWord("2002", (240.0, 312.0, 260.0, 324.0)),
            PdfWord("2004", (340.0, 312.0, 360.0, 324.0)),
        ],
        rects=[
            PdfRect(142.0, 260.0, 158.0, 300.0, filled=True, fill_color=(40, 80, 180)),  # 2000: 2.0
            PdfRect(192.0, 220.0, 208.0, 300.0, filled=True, fill_color=(40, 80, 180)),  # 2001: 4.0
            PdfRect(242.0, 180.0, 258.0, 300.0, filled=True, fill_color=(40, 80, 180)),  # 2002: 6.0
            PdfRect(292.0, 140.0, 308.0, 300.0, filled=True, fill_color=(40, 80, 180)),  # 2003: 8.0
            PdfRect(342.0, 200.0, 358.0, 300.0, filled=True, fill_color=(40, 80, 180)),  # 2004: 5.0
        ],
        polylines=[
            PdfPolyline(
                points=((150.0, 260.0), (200.0, 220.0), (250.0, 180.0), (300.0, 140.0), (350.0, 120.0)),  # right: 20,40,60,80,90
                stroke_color=(200, 40, 40),
                stroked=True,
            )
        ],
    )
    regs = [
        {
            "bbox": [70.0, 80.0, 460.0, 335.0],
            "category": "chart",
            "content": "",
            "chart_json": {
                "title": "Dual Axis",
                "values": {
                    "Bars (left)": {"2000": "2.1", "2001": "3.9", "2002": "6.1", "2003": "7.9", "2004": "5.1"},
                    "Line (right)": {"2000": "50", "2001": "50", "2002": "50", "2003": "50", "2004": "50"},
                },
            },
        }
    ]
    cal = ground_vector_charts(regs, ir)
    assert cal >= 5
    assert regs[0]["chart_json"]["values"]["Line (right)"] == {"2000": "20", "2001": "40", "2002": "60", "2003": "80", "2004": "90"}

    # Wave 5c: Mode-stuck >=80% series (e.g. 9/10 identical "100", 1 outlier "120") STILL rescues cleanly!
    regs_mode = [
        {
            "bbox": [70.0, 80.0, 460.0, 335.0],
            "category": "chart",
            "content": "",
            "chart_json": {
                "title": "Dual Axis Mode Stuck",
                "values": {
                    "Bars (left)": {
                        "2000": "2.1", "2001": "3.9", "2002": "6.1", "2003": "7.9", "2004": "5.1"
                    },
                    "Line (right)": {
                        "2000": "100", "2001": "100", "2002": "100", "2003": "100", "2004": "100"
                    },
                },
            },
        }
    ]
    assert ground_vector_charts(regs_mode, ir) >= 5
    assert regs_mode[0]["chart_json"]["values"]["Line (right)"]["2004"] == "90"

    # Wave 5c: Stacked filled area polygon extraction + companion pairing
    ir_area = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        words=[
            PdfWord("100", (80.0, 95.0, 100.0, 105.0)),
            PdfWord("50", (85.0, 195.0, 100.0, 205.0)),
            PdfWord("0", (85.0, 295.0, 100.0, 305.0)),
        ],
        polylines=[
            # Lower area: 20, 30, 40, 50 -> y = 260, 240, 220, 200 (baseline y=300)
            PdfPolyline(
                points=((150.0, 300.0), (150.0, 260.0), (220.0, 240.0), (290.0, 220.0), (360.0, 200.0), (360.0, 300.0)),
                fill_color=(0, 97, 99),
                filled=True,
            ),
            # Cumulative top area: 50, 70, 90, 80 -> y = 200, 160, 120, 140 (stacked diff = 30, 40, 50, 30)
            PdfPolyline(
                points=((150.0, 300.0), (150.0, 200.0), (220.0, 160.0), (290.0, 120.0), (360.0, 140.0), (360.0, 300.0)),
                fill_color=(114, 197, 147),
                filled=True,
            ),
        ],
    )
    regs_area = [
        {
            "bbox": [70.0, 80.0, 420.0, 330.0],
            "category": "chart",
            "content": "",
            "chart_json": {
                "title": "Stacked Area",
                "values": {
                    "Base": {"2020": "19", "2021": "31", "2022": "39", "2023": "51"},
                    "Top": {"2020": "32", "2021": "42", "2022": "38", "2023": "28"},
                },
            },
        }
    ]
    assert ground_vector_charts(regs_area, ir_area) >= 4
    assert regs_area[0]["chart_json"]["values"]["Base"] == {"2020": "20", "2021": "30", "2022": "40", "2023": "50"}
    assert regs_area[0]["chart_json"]["values"]["Top"] == {"2020": "30", "2021": "40", "2022": "50", "2023": "30"}


def test_wave6_transposed_hbar_and_contiguous_bordered_table_merge() -> None:
    from uzhi_ocr_luma.pb2_apache2.vector_table_engine import merge_contiguous_bordered_tables

    # 1. Transposed stacked horizontal bar matrix calibration (X-axis 0..100 over x=100..500)
    ir_hb = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        words=[
            PdfWord("0", (98.0, 410.0, 102.0, 422.0)),
            PdfWord("50", (295.0, 410.0, 305.0, 422.0)),
            PdfWord("100", (492.0, 410.0, 508.0, 422.0)),
        ],
        rects=[
            # Period 1 (y=120..140): A=20 (100..180), B=10 (180..220), C=15 (220..280)
            PdfRect(100.0, 120.0, 180.0, 140.0, filled=True, fill_color=(0, 90, 90)),
            PdfRect(180.0, 120.0, 220.0, 140.0, filled=True, fill_color=(0, 160, 120)),
            PdfRect(220.0, 120.0, 280.0, 140.0, filled=True, fill_color=(0, 90, 180)),
            # Period 2 (y=180..200): A=40 (100..260), B=20 (260..340), C=10 (340..380)
            PdfRect(100.0, 180.0, 260.0, 200.0, filled=True, fill_color=(0, 90, 90)),
            PdfRect(260.0, 180.0, 340.0, 200.0, filled=True, fill_color=(0, 160, 120)),
            PdfRect(340.0, 180.0, 380.0, 200.0, filled=True, fill_color=(0, 90, 180)),
            # Period 3 (y=240..260): A=30 (100..220), B=30 (220..340), C=25 (340..440)
            PdfRect(100.0, 240.0, 220.0, 260.0, filled=True, fill_color=(0, 90, 90)),
            PdfRect(220.0, 240.0, 340.0, 260.0, filled=True, fill_color=(0, 160, 120)),
            PdfRect(340.0, 240.0, 440.0, 260.0, filled=True, fill_color=(0, 90, 180)),
        ],
    )
    regs_hb = [
        {
            "bbox": [80.0, 100.0, 520.0, 430.0],
            "category": "chart",
            "content": "",
            "chart_json": {
                "title": "Transposed Stacked HBar",
                "values": {
                    "P1": {"A": "19", "B": "11", "C": "14"},
                    "P2": {"A": "41", "B": "19", "C": "11"},
                    "P3": {"A": "29", "B": "31", "C": "24"},
                },
            },
        }
    ]
    assert ground_vector_charts(regs_hb, ir_hb) >= 6
    assert regs_hb[0]["chart_json"]["values"]["P1"] == {"A": "20", "B": "10", "C": "15"}
    assert regs_hb[0]["chart_json"]["values"]["P3"] == {"A": "30", "B": "30", "C": "25"}

    # 2. Contiguous bordered fragmented-table merger (verified by continuous vertical grid lines)
    def _mk_tbl(rows: list[str]) -> str:
        return "<table>" + "".join("<tr>" + "".join(f"<td>{r}_{c}</td>" for c in range(7)) + "</tr>" for r in rows) + "</table>"

    ir_mt = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        v_lines=[PdfSegment(100.0 + i * 90.0, 100.0, 100.0 + i * 90.0, 800.0, 1.0) for i in range(8)],
    )
    regs_mt = [
        {"bbox": [100.0, 100.0, 730.0, 500.0], "category": "table", "content": _mk_tbl(["Hdr", "R1", "R2", "R3", "R4"])},
        {"bbox": [100.0, 450.0, 730.0, 780.0], "category": "table", "content": _mk_tbl(["R3", "R4", "R5", "R6"])},
    ]
    assert merge_contiguous_bordered_tables(regs_mt, ir_mt) == 1
    assert len(regs_mt) == 1 and "R6_0" in regs_mt[0]["content"] and regs_mt[0]["content"].count("R3_0") == 1


def test_wave7_full4317_zero_regression_guards() -> None:
    from uzhi_ocr_luma.pb2_apache2.vector_chart_engine import sanitize_chart_json_loops
    from uzhi_ocr_luma.pb2_apache2.vector_text_layout_engine import rescue_collapsed_digital_page

    # 1. Valid 40-year time-series with 20+ consecutive zeros MUST NOT be pruned as a loop!
    yrs = {str(y): ("0" if y < 1995 else str((y - 1994) * 5)) for y in range(1970, 2010)}
    cj = {"title": "Catastrophe Losses", "values": {"Quake": yrs}}
    assert sanitize_chart_json_loops(cj) is False
    assert len(cj["values"]["Quake"]) == 40 and cj["values"]["Quake"]["2009"] == "75"

    # 2. Multi-region cover/title page (>= 4 regions) MUST NOT be overwritten by collapse rescue
    cover_regs = [
        {"bbox": [100.0, 50.0, 900.0, 100.0], "category": "doc_title", "content": "# Official Statement"},
        {"bbox": [100.0, 120.0, 900.0, 160.0], "category": "text", "content": "Series 2025 Bonds"},
        {"bbox": [100.0, 200.0, 900.0, 600.0], "category": "image", "content": "<img src='a.jpg' />"},
        {"bbox": [100.0, 650.0, 900.0, 700.0], "category": "footer", "content": "Dated January 2025"},
    ]
    ir_big = PdfPageIR(
        width_pt=600.0,
        height_pt=800.0,
        is_digital_pdf=True,
        median_font_size=10.0,
        words=[PdfWord(f"longtoken{i}", (50.0, 50.0 + i * 5.0, 150.0, 60.0 + i * 5.0)) for i in range(60)],
        lines=[PdfLine(f"longtoken{i} extra text", (50.0, 50.0 + i * 5.0, 450.0, 60.0 + i * 5.0)) for i in range(60)],
    )
    assert rescue_collapsed_digital_page(cover_regs, ir_big) is False
    assert len(cover_regs) == 4


def test_wave8_visual_ruler_multipanel_and_vision_refiners() -> None:
    from PIL import Image, ImageDraw

    from uzhi_ocr_luma.pb2_apache2.apache2_visual_ruler import (
        detect_chart_linear_axes_ir,
        needs_legend_expanded_crop,
        overlay_calibrated_ruler_on_crop,
    )
    from uzhi_ocr_luma.pb2_apache2.vision_refiners import (
        detect_chart_subpanels,
        merge_subpanel_chart_objs,
        sanitize_chart_json_to_obj,
        sanitize_markdown_repetition_loops,
        table_grid_ttc_score,
    )

    # 1. Apache-2.0 calibrated visual ruler on PdfPageIR Y-axis ticks (zero fitz!)
    ir_y = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        words=[
            PdfWord("100%", (110.0, 120.0, 145.0, 134.0)),
            PdfWord("75%", (115.0, 220.0, 145.0, 234.0)),
            PdfWord("50%", (115.0, 320.0, 145.0, 334.0)),
            PdfWord("25%", (115.0, 420.0, 145.0, 434.0)),
            PdfWord("0%", (120.0, 520.0, 145.0, 534.0)),
        ],
    )
    axes = detect_chart_linear_axes_ir(ir_y, (100.0, 100.0, 800.0, 560.0))
    assert len(axes) == 1 and axes[0].orientation == "y" and axes[0].is_percent is True
    assert axes[0].tick_values == (100.0, 75.0, 50.0, 25.0, 0.0)
    blank_crop = Image.new("RGB", (600, 400), (255, 255, 255))
    ruler_img, _ = overlay_calibrated_ruler_on_crop(blank_crop, ir_y, (100.0, 100.0, 800.0, 560.0))
    assert ruler_img is not None and ruler_img.size == (656, 400)

    # 2. Clipped-legend detection (color placeholders)
    assert needs_legend_expanded_crop({"values": {"blue": {"2020": "10"}, "red": {"2020": "20"}}}) is True
    assert needs_legend_expanded_crop({"values": {"Revenue": {"2020": "10"}, "Cost": {"2020": "20"}}}) is False

    # 3. Pure-vision multipanel whitespace gutter split & monotonic merge
    mp_img = Image.new("RGB", (800, 320), (255, 255, 255))
    dr = ImageDraw.Draw(mp_img)
    dr.rectangle((30, 30, 340, 290), fill=(40, 80, 160))
    dr.rectangle((460, 30, 770, 290), fill=(160, 80, 40))
    boxes = detect_chart_subpanels(mp_img)
    assert len(boxes) == 2
    full_obj = {"title": "Dual", "values": {"S": {"2020": "10"}}}
    p1 = {"title": "Left", "values": {"S1": {"2020": "10", "2021": "15"}}}
    p2 = {"title": "Right", "values": {"S2": {"2020": "30", "2021": "35"}}}
    merged, used_mp = merge_subpanel_chart_objs(full_obj, [p1, p2])
    assert used_mp is True and merged is not None and "Left" in merged["panels"] and "Right" in merged["panels"]

    # 4. Duplicate container preservation + depth-4 canonicalization + MD loop guard + Table TTC score
    dup_raw = '{"title":"Dual","values":{"":{"2020":"10"},"":{"2020":"20"}}}'
    dup_obj = sanitize_chart_json_to_obj(dup_raw)
    assert dup_obj is not None and len(dup_obj["values"]) == 2
    md_loop = "Header\n" + ("Repeated line of text here.\n" * 8) + "Footer"
    cleaned_md = sanitize_markdown_repetition_loops(md_loop)
    assert cleaned_md.count("Repeated line of text here.") == 1 and "Footer" in cleaned_md
    sc_good, d_good = table_grid_ttc_score("<table><tr><td>A</td><td>B</td></tr><tr><td>1</td><td>2</td></tr></table>")
    sc_bad, d_bad = table_grid_ttc_score("<table><tr><td>A</td><td>B</td></tr><tr><td>1</td></tr></table>")
    assert sc_good > sc_bad and d_good["defect"] is False and d_bad["defect"] is True


def test_wave9_typography_hierarchy_no_double_wrap_and_table_leak_guard() -> None:
    from uzhi_ocr_luma.pb2_apache2.apache2_grounding import _wrap_phrase_in_markdown
    from uzhi_ocr_luma.pb2_apache2.apache2_typography import calibrate_heading_hierarchy_ir

    # 1. Zero double-wrapped `<u><u>...</u></u>` even on Pass-2 HTML-aware matching!
    already_u = "Amend the Ordinance for <u>and design</u> standards today."
    out_u, changed_u = _wrap_phrase_in_markdown(already_u, "and design", "<u>", "</u>")
    assert changed_u is False and "<u><u>" not in out_u

    # 2. Raw Markdown `**` stays protected outside `<u>...</u>` so GFM parsers never corrupt HTML underlines
    out_bu, changed_bu = _wrap_phrase_in_markdown(already_u, "and design", "**", "**")
    assert changed_bu is False and "<u>**and design**</u>" not in out_bu

    # 3. Multi-level ISO-32000 heading hierarchy clustering (# vs ## vs ###)
    ir_h = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        median_font_size=10.0,
        lines=[
            PdfLine("Annual Report", (100.0, 50.0, 400.0, 75.0), font_size=16.0, is_bold=True),
            PdfLine("NOTE I. SUMMARY", (100.0, 120.0, 400.0, 138.0), font_size=12.0, is_bold=True),
            PdfLine("Accounting Policy", (100.0, 180.0, 400.0, 195.0), font_size=10.0, is_bold=False, is_italic=True),
            PdfLine("Body paragraph with normal font size repeated to establish body median cleanly.", (100.0, 220.0, 800.0, 235.0), font_size=10.0),
            PdfLine("Second body paragraph line establishing standard body size cleanly.", (100.0, 240.0, 800.0, 255.0), font_size=10.0),
        ],
    )
    regs_h = [
        {"bbox": [95.0, 45.0, 410.0, 80.0], "category": "doc_title", "content": "# Annual Report"},
        {"bbox": [95.0, 115.0, 410.0, 142.0], "category": "paragraph_title", "content": "## NOTE I. SUMMARY"},
        {"bbox": [95.0, 175.0, 410.0, 200.0], "category": "paragraph_title", "content": "## Accounting Policy"},
    ]
    st = calibrate_heading_hierarchy_ir(regs_h, ir_h)
    assert st["hierarchy_updated"] >= 1
    assert regs_h[0]["content"].startswith("# ")
    assert regs_h[1]["content"].startswith("## ")
    assert regs_h[2]["content"].startswith("### ")


def test_v12_apex_caption_html_inline_checkbox_and_vce_v2_guards() -> None:
    from uzhi_ocr_luma.pb2_apache2.pdf_page_ir import PdfPolyline
    from uzhi_ocr_luma.pb2_apache2.vector_form_engine import replace_inline_img_checkboxes_a2

    # 1. Self-contained pure-Python chart_json_to_html_markdown handles panels & nested values
    nested = {
        "title": "Global Trends",
        "values": {"Panel A": {"S1": {"2020": "1.5", "2021": "2.0"}}},
    }
    html_out = chart_json_to_html_markdown(nested)
    assert "<caption>Global Trends / Panel A</caption>" in html_out
    assert "<thead><tr><th></th><th>S1</th></tr></thead>" in html_out

    # 2. Pure Apache-2.0 inline <img> checkbox vector replacement (pypdfium2 IR only)
    cb_rect = PdfRect(x0=100.0, y0=200.0, x1=114.0, y1=214.0, stroked=True, filled=False)
    cb_check = PdfPolyline(points=((102.0, 207.0), (106.0, 211.0), (112.0, 203.0)), stroked=True, stroke_color=(0, 0, 0))
    ir_cb = PdfPageIR(width_pt=612.0, height_pt=792.0, is_digital_pdf=True, rects=[cb_rect], polylines=[cb_check])
    regs_cb = [{"bbox": [90.0, 190.0, 400.0, 240.0], "category": "text", "content": '<img src="images/bbox_100_200_114_214.jpg" /> Agree'}]
    n_cb = replace_inline_img_checkboxes_a2(regs_cb, ir_cb)
    assert n_cb == 1 and "☑ Agree" in regs_cb[0]["content"]

    # 3. VCE_V2 scale-safe rel_floor near zero + sparse-year OLS X-axis fit
    ir_sparse = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        words=[
            PdfWord(text="800", bbox=(80.0, 95.0, 110.0, 105.0)),
            PdfWord(text="400", bbox=(80.0, 195.0, 110.0, 205.0)),
            PdfWord(text="0", bbox=(80.0, 295.0, 110.0, 305.0)),
            PdfWord(text="2000", bbox=(140.0, 310.0, 165.0, 322.0)),
            PdfWord(text="2005", bbox=(240.0, 310.0, 265.0, 322.0)),
            PdfWord(text="2010", bbox=(340.0, 310.0, 365.0, 322.0)),
        ],
        polylines=[
            PdfPolyline(
                points=(
                    (152.5, 295.0),  # 2000 -> 20
                    (192.5, 275.0),  # 2002 -> 100
                    (252.5, 250.0),  # 2005 -> 200
                    (292.5, 200.0),  # 2007 -> 400
                    (352.5, 150.0),  # 2010 -> 600
                    (392.5, 125.0),  # 2012 -> 700 (extends past last key!)
                ),
                stroke_color=(20, 90, 200),
                stroked=True,
            )
        ],
    )
    regs_sp = [
        {
            "bbox": [75.0, 85.0, 420.0, 330.0],
            "category": "chart",
            "content": "",
            "chart_json": {
                "title": "Loss",
                "source": "None",
                "x_title": "Year",
                "y_title": "USD",
                "values": {
                    "Series": {"2000": "0", "2002": "85", "2005": "190", "2007": "390", "2010": "580"}
                },
            },
        }
    ]
    n_cal = ground_vector_charts(regs_sp, ir_sparse)
    assert n_cal >= 3
    assert regs_sp[0]["chart_json"]["values"]["Series"]["2010"] == "600"

    # 4. Hybrid scanned+header PDF must NOT be wiped by rescue_collapsed_digital_page `is_explosion`
    from uzhi_ocr_luma.pb2_apache2.vector_text_layout_engine import rescue_collapsed_digital_page

    ir_hyb = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        tounicode_clean=True,
        words=[PdfWord(text=w, bbox=(50.0 + i * 20.0, 20.0, 68.0 + i * 20.0, 32.0)) for i, w in enumerate(["Header", "notice", "report", "2025", "document", "archive", "page", "one", "copy", "ref", "id"])],
        lines=[PdfLine(text="Header notice report 2025 document archive page one copy ref id", bbox=(50.0, 20.0, 300.0, 32.0))],
    )
    clean_prose = " ".join(f"paragraph_{i}_content_sentence_{i * 7}_details" for i in range(180))
    assert len(clean_prose) > 4500
    regs_hyb = [{"bbox": [50.0, 60.0, 950.0, 920.0], "category": "text", "content": clean_prose}]
    assert rescue_collapsed_digital_page(regs_hyb, ir_hyb) is False
    assert regs_hyb[0]["content"] == clean_prose


def test_v13_pure_math_fkw_dec_sym25_title_and_vecview_selector() -> None:
    from uzhi_ocr_luma.pb2_apache2.single_weight_client import select_best_chart_view_a2
    from uzhi_ocr_luma.pb2_apache2.vector_chart_engine import (
        _format_calibrated_value,
        _score_alignment,
        ground_chart_titles_from_adjacent_figure_title,
    )

    # 1. First-Key-Wins duplicate JSON key handling (keeps clean initial read over corrupted loop tail)
    dup_raw = '{"title":"Rev","values":{"S":{"2022":"10.5","2023":"20.5","2022":"999.0"}}}'
    p_dup = _parse_chart_json(dup_raw)
    assert p_dup is not None and p_dup["values"]["S"]["2022"] == "10.5"

    # 2. Precision-preserving scalar formatting (keeps 4+ template decimals instead of dropping to 3)
    assert _format_calibrated_value(0.01234, "0.0120", axis_span=0.1) == "0.0123"
    assert _format_calibrated_value(-42.5, "-$40.0", axis_span=100.0) == "-$42.5"

    # 3. sym25 upper 2.5x blow-up rejection + nonconst rejection
    ok_blow, _ = _score_alignment([100.0, 200.0, 246.0], [100.0, 200.0, 1060.0], axis_span=500.0)
    assert ok_blow is False
    ok_const, _ = _score_alignment([10.0, 20.0, 30.0], [15.0, 15.0, 15.0], axis_span=100.0)
    assert ok_const is False

    # 4. Adjacent figure_title -> chart title grounding when chart title is "None"
    regs_t = [
        {"bbox": [100.0, 60.0, 500.0, 85.0], "category": "figure_title", "content": "**Figure 1: Annual Growth**"},
        {
            "bbox": [100.0, 95.0, 500.0, 350.0],
            "category": "chart",
            "content": "",
            "chart_json": {"title": "None", "values": {"S": {"2023": "10", "2024": "20"}}},
        },
    ]
    assert ground_chart_titles_from_adjacent_figure_title(regs_t) == 1
    assert regs_t[1]["chart_json"]["title"] == "Figure 1: Annual Growth"

    # 5. Pure-math Apache-2.0 VecView selector upgrades via born-digital Vector-Lock
    ir_sel = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        words=[
            PdfWord(text="100", bbox=(80.0, 95.0, 105.0, 105.0)),
            PdfWord(text="50", bbox=(80.0, 195.0, 105.0, 205.0)),
            PdfWord(text="0", bbox=(80.0, 295.0, 105.0, 305.0)),
            PdfWord(text="Revenue", bbox=(200.0, 70.0, 260.0, 82.0)),
        ],
        rects=[
            PdfRect(160.0, 260.0, 185.0, 300.0, filled=True, fill_color=(30, 90, 200)),  # 20
            PdfRect(220.0, 220.0, 245.0, 300.0, filled=True, fill_color=(30, 90, 200)),  # 40
            PdfRect(280.0, 180.0, 305.0, 300.0, filled=True, fill_color=(30, 90, 200)),  # 60
            PdfRect(340.0, 140.0, 365.0, 300.0, filled=True, fill_color=(30, 90, 200)),  # 80
        ],
    )
    bad_base = {"title": "Revenue", "values": {"S": {"A": "5", "B": "95"}}}  # wrong count -> 0 vector lock
    good_alt = {"title": "Revenue", "values": {"S": {"A": "21", "B": "39", "C": "61", "D": "79"}}}  # 4 vector lock!
    chosen = select_best_chart_view_a2([bad_base, good_alt], (75.0, 65.0, 400.0, 320.0), ir_sel)
    # OW_V13.3_APEX returns RAW winner so full guarded calibrate_charts_universal runs cleanly downstream
    assert chosen is not None and chosen["values"]["S"] == {"A": "21", "B": "39", "C": "61", "D": "79"}
    regs_sel = [{"bbox": [75.0, 65.0, 400.0, 320.0], "category": "chart", "content": "", "chart_json": dict(chosen)}]
    ground_vector_charts(regs_sel, ir_sel)
    assert regs_sel[0]["chart_json"]["values"]["S"] == {"A": "20", "B": "40", "C": "60", "D": "80"}
    # Placeholder-named alt view ("blue line") must NEVER beat clean base view
    clean_base = {"title": "Revenue", "values": {"S": {"A": "21", "B": "39", "C": "61", "D": "79"}}}
    ph_alt = {
        "title": "Revenue",
        "values": {
            "blue line": {"A": "21", "B": "39", "C": "61", "D": "79"},
            "light blue line": {"A": "21", "B": "39", "C": "61", "D": "79"},
        },
    }
    assert select_best_chart_view_a2([clean_base, ph_alt], (75.0, 65.0, 400.0, 320.0), ir_sel) is clean_base

    # 6. Regression guard: 3-level nested multi-panel values must never crash Pass 3d transposed matrix check
    regs_nested3 = [
        {
            "bbox": [75.0, 65.0, 400.0, 320.0],
            "category": "chart",
            "content": "",
            "chart_json": {
                "title": "EV Sales",
                "values": {
                    "Panel1": {"2022": {"BEV": "10", "PHEV": "5", "ICE": "85"}, "2023": {"BEV": "15", "PHEV": "8", "ICE": "77"}},
                    "Panel2": {"2022": {"BEV": "12", "PHEV": "6", "ICE": "82"}, "2023": {"BEV": "18", "PHEV": "9", "ICE": "73"}},
                },
            },
        }
    ]
    ground_vector_charts(regs_nested3, ir_sel)

    # 7. Regression guards for the 4 full-4317 audit bugs:
    #    (a) _set_colspan never emits broken double quotes `colspan="18""`
    from uzhi_ocr_luma.pb2_apache2.vector_form_engine import _canonicalize_form_table
    from uzhi_ocr_luma.pb2_apache2.vector_table_engine import _set_colspan
    from uzhi_ocr_luma.pb2_apache2.vector_text_layout_engine import unbox_borderless_prose_tables

    assert _set_colspan(' colspan="16"', 18) == ' colspan="18"'
    #    (b) _canonicalize_form_table never collapses zoning/data matrices with rowspan
    zoning = '<table><tr><td rowspan="2">Use</td><td>P</td><td>P</td><td>C</td><td>C</td><td></td><td></td></tr></table>'
    z_out, z_chg = _canonicalize_form_table(zoning)
    assert z_chg == 0 and z_out == zoning
    #    (c) ground_chart_titles strips HTML tags (never leaks <u> into caption)
    regs_u = [
        {"bbox": [100.0, 60.0, 500.0, 85.0], "category": "figure_title", "content": "<u>Exhibit 1.7: Growth</u>"},
        {"bbox": [100.0, 95.0, 500.0, 350.0], "category": "chart", "content": "", "chart_json": {"title": "None", "values": {"S": {"A": "1"}}}},
    ]
    assert ground_chart_titles_from_adjacent_figure_title(regs_u) == 1
    assert regs_u[1]["chart_json"]["title"] == "Exhibit 1.7: Growth"
    #    (d) integer-template chart stays integer on large axis_span (never turns "69" into "69.1"!)
    assert _format_calibrated_value(69.08, "69", axis_span=100.0) == "69"
    #    (e) unbox_borderless_prose_tables unboxes borderless 2-col TOC wrapped as <table>
    toc_rows = "".join(f"<tr><td>Section Topic {i}</td><td>{100 + i}</td></tr>" for i in range(10))
    regs_toc = [{"bbox": [80.0, 100.0, 880.0, 860.0], "category": "table", "content": f"<table>{toc_rows}</table>"}]
    ir_toc = PdfPageIR(width_pt=612.0, height_pt=792.0, is_digital_pdf=True, tounicode_clean=True, lines=[PdfLine(text="Section Topic 0 100", bbox=(100.0, 120.0, 700.0, 135.0))])
    assert unbox_borderless_prose_tables(regs_toc, ir_toc) == 1
    assert regs_toc[0]["category"] == "text" and "<table" not in regs_toc[0]["content"]
    #    (f) unbox_borderless_prose_tables must NEVER unbox a 2-col UK tax form with stroked input boxes
    form_rows = "".join(f"<tr><td>Income Field {i}</td><td>{15 + i}</td></tr>" for i in range(10))
    regs_uk = [{"bbox": [80.0, 100.0, 880.0, 860.0], "category": "table", "content": f"<table>{form_rows}</table>"}]
    ir_uk = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        tounicode_clean=True,
        lines=[PdfLine(text="Income Field 0 15", bbox=(100.0, 120.0, 700.0, 135.0))],
        rects=[PdfRect(x0=650.0, y0=120.0 + i * 20.0, x1=760.0, y1=136.0 + i * 20.0, stroked=True) for i in range(6)],
    )
    assert unbox_borderless_prose_tables(regs_uk, ir_uk) == 0
    assert regs_uk[0]["category"] == "table" and "<table" in regs_uk[0]["content"]

    # 8. OW_V13.3_APEX regression guards:
    #    (a) Explicit banner colspan matching adjacent subheader row must NEVER be inflated to wider modal body width
    from uzhi_ocr_luma.pb2_apache2.vector_table_engine import repair_table_colspans_pdf_geom

    banner_tbl = (
        '<table><tr><td colspan="4">2 Year Plan</td></tr>'
        '<tr><td rowspan="2">Age</td><td colspan="3">Rates</td></tr>'
        '<tr><td>A</td><td>B</td><td>C</td><td>D</td><td>E</td></tr>'
        '<tr><td>50</td><td>1</td><td>2</td><td>3</td><td>4</td><td>5</td></tr>'
        '<tr><td>51</td><td>1</td><td>2</td><td>3</td><td>4</td><td>5</td></tr></table>'
    )
    regs_ban = [{"bbox": [50.0, 50.0, 900.0, 500.0], "category": "table", "content": banner_tbl}]
    assert repair_table_colspans_pdf_geom(regs_ban, PdfPageIR(width_pt=612.0, height_pt=792.0, is_digital_pdf=False)) == 0
    assert 'colspan="4"' in regs_ban[0]["content"]

    #    (b) Split single-char rotated/kerned PDF data labels (e.g. '2','.','9') protect exact VLM values from noisy bar overwrite
    ir_split_lbl = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        words=[
            PdfWord(text="100", bbox=(80.0, 95.0, 105.0, 105.0)),
            PdfWord(text="50", bbox=(80.0, 195.0, 105.0, 205.0)),
            PdfWord(text="0", bbox=(80.0, 295.0, 105.0, 305.0)),
            # Split single-char digits for "21.4", "39.2", "61.5", "79.8"
            PdfWord(text="2", bbox=(162.0, 240.0, 166.0, 248.0), font_size=8.0),
            PdfWord(text="1", bbox=(167.0, 240.0, 171.0, 248.0), font_size=8.0),
            PdfWord(text=".", bbox=(172.0, 240.0, 174.0, 248.0), font_size=8.0),
            PdfWord(text="4", bbox=(175.0, 240.0, 179.0, 248.0), font_size=8.0),
            PdfWord(text="3", bbox=(222.0, 200.0, 226.0, 208.0), font_size=8.0),
            PdfWord(text="9", bbox=(227.0, 200.0, 231.0, 208.0), font_size=8.0),
            PdfWord(text=".", bbox=(232.0, 200.0, 234.0, 208.0), font_size=8.0),
            PdfWord(text="2", bbox=(235.0, 200.0, 239.0, 208.0), font_size=8.0),
            PdfWord(text="6", bbox=(282.0, 160.0, 286.0, 168.0), font_size=8.0),
            PdfWord(text="1", bbox=(287.0, 160.0, 291.0, 168.0), font_size=8.0),
            PdfWord(text=".", bbox=(292.0, 160.0, 294.0, 168.0), font_size=8.0),
            PdfWord(text="5", bbox=(295.0, 160.0, 299.0, 168.0), font_size=8.0),
        ],
        rects=[
            PdfRect(160.0, 260.0, 185.0, 300.0, filled=True, fill_color=(30, 90, 200)),  # 20 (offset!)
            PdfRect(220.0, 220.0, 245.0, 300.0, filled=True, fill_color=(30, 90, 200)),  # 40 (offset!)
            PdfRect(280.0, 180.0, 305.0, 300.0, filled=True, fill_color=(30, 90, 200)),  # 60 (offset!)
            PdfRect(340.0, 140.0, 365.0, 300.0, filled=True, fill_color=(30, 90, 200)),  # 80 (offset!)
        ],
    )
    regs_prot = [
        {
            "bbox": [75.0, 65.0, 400.0, 320.0],
            "category": "chart",
            "content": "",
            "chart_json": {"title": "Printed", "values": {"S": {"A": "21.4", "B": "39.2", "C": "61.5", "D": "79.8"}}},
        }
    ]
    assert ground_vector_charts(regs_prot, ir_split_lbl) == 0
    assert regs_prot[0]["chart_json"]["values"]["S"]["A"] == "21.4"

    # 9. OW_V13.4_APEX regression guards:
    #    (a) Unrenderable list-valued alt view & compound multi-number cells never beat clean scalar base view
    list_alt = {"title": "Valuation", "values": {"PE": {"SP500": ["21.3", "18.4"], "R2K": ["63.5", "27.5"]}}}
    compound_alt = {"title": "Growth", "values": {"2015": "11,270", "2016": "+6.2% 12,190", "2017": "+5.9% 12,944"}}
    scalar_base = {"title": "Growth", "values": {"2015": "11,270", "2016": "12,190", "2017": "12,944"}}
    assert select_best_chart_view_a2([scalar_base, list_alt, compound_alt], (75.0, 65.0, 400.0, 320.0), ir_sel) is scalar_base

    #    (b) unbox_borderless_prose_tables must NEVER unbox a 2-col glossary/definition table into rotated gibberish
    gloss_rows = "".join(f"<tr><td>TERM{i}</td><td>Full Accounting Standard Definition {i}</td></tr>" for i in range(10))
    regs_gl = [{"bbox": [80.0, 100.0, 880.0, 860.0], "category": "table", "content": f"<table>{gloss_rows}</table>"}]
    ir_rot = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        tounicode_clean=True,
        lines=[
            PdfLine(text="l a n e s r i t", bbox=(100.0, 120.0, 400.0, 135.0)),
            PdfLine(text="s t g i e i e o", bbox=(500.0, 120.0, 800.0, 135.0)),
        ],
    )
    assert unbox_borderless_prose_tables(regs_gl, ir_rot) == 0
    assert "<table" in regs_gl[0]["content"]


def test_provider_parity_and_pure_vision_isolation(tmp_path: Path) -> None:
    import json
    from unittest.mock import patch

    from PIL import Image

    from uzhi_ocr_luma.pb2_apache2 import parsebench_provider as pp_mod
    from uzhi_ocr_luma.pb2_apache2 import single_weight_client as swc_mod

    # 1. Provider defaults MUST strictly equal SingleWeightVllmParser canonical defaults
    p_pv = pp_mod.UzhiCleanApache2Provider(grounding_mode="pure_vision")
    p_ow = pp_mod.UzhiCleanApache2Provider(grounding_mode="open_weight_grounding")
    p_dp = pp_mod.UzhiCleanApache2Provider(grounding_mode="document_parser_full")
    for prov in (p_pv, p_ow, p_dp):
        assert prov.client.full_page_dpi == swc_mod.DEFAULT_FULL_PAGE_DPI == 260.0
        assert prov.client.full_page_max_side == swc_mod.DEFAULT_FULL_PAGE_MAX_SIDE == 3200
        assert prov.client.crop_dpi == swc_mod.DEFAULT_CROP_DPI == 450.0
        assert prov.client.chart_crop_dpi == swc_mod.DEFAULT_CHART_CROP_DPI == 450.0
        assert prov.client.enable_stage3_physics_cascades is False
        assert prov.client.enable_pure_vision_deco_zoom is True

    # Strict mode isolation flags
    assert p_pv.client.enable_pdf_ir_inspection is False
    assert p_pv.client.enable_selective_vecview_charts is False
    assert p_pv.client.enable_dualmode_pdf_grounding is False
    assert p_ow.client.enable_pdf_ir_inspection is True
    assert p_ow.client.enable_selective_vecview_charts is False
    assert p_dp.client.enable_pdf_ir_inspection is True
    assert p_dp.client.enable_selective_vecview_charts is True

    # 2. Pure-vision cold-start proof: ZERO extract_pdf_page_ir calls & enable_thinking=False payload
    fake_pdf = tmp_path / "dummy.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    captured_payloads: list[dict[str, object]] = []

    class _FakeResp:
        def __init__(self, body: str) -> None:
            self._body = body.encode("utf-8")

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_urlopen(req: object, timeout: float = 180.0) -> _FakeResp:
        raw_data = getattr(req, "data", b"{}")
        captured_payloads.append(json.loads(raw_data.decode("utf-8")))
        resp_obj = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            [{"bbox": [50, 50, 900, 120], "category": "doc_title", "content": "# Pure Vision OK"}]
                        )
                    },
                    "finish_reason": "stop",
                }
            ]
        }
        return _FakeResp(json.dumps(resp_obj))

    def _forbid_pdf_ir(*args: object, **kwargs: object) -> object:
        raise AssertionError("pure_vision mode must NEVER call extract_pdf_page_ir!")

    with (
        patch.object(swc_mod, "render_pdf_page_rgb", return_value=Image.new("RGB", (800, 1000), (255, 255, 255))),
        patch.object(swc_mod, "extract_pdf_page_ir", side_effect=_forbid_pdf_ir),
        patch.object(swc_mod.urllib.request, "urlopen", side_effect=_fake_urlopen),
        patch.object(p_pv.client._http_opener, "open", side_effect=_fake_urlopen),
    ):
        rec = p_pv.parse_file(fake_pdf, example_id="pv_test_01")

    assert rec["output"]["example_id"] == "pv_test_01"
    assert "# Pure Vision OK" in rec["output"]["markdown"]
    assert len(captured_payloads) == 1
    assert captured_payloads[0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_v20_dual_y_geom_dedup_thin_bars_and_mbr_median_selector() -> None:
    from uzhi_ocr_luma.pb2_apache2.pdf_page_ir import PdfPolyline
    from uzhi_ocr_luma.pb2_apache2.single_weight_client import select_best_chart_view_a2
    from uzhi_ocr_luma.pb2_apache2.vector_chart_engine import (
        _longest_uniform_tick_run,
        score_chart_vector_lock_detailed,
    )

    # 1. Gap-tolerant linear tick regression (rescues axis with 1-2 missing interior ticks, R^2 >= 0.999)
    gap_ticks = [
        (80.0, 100.0, 310.0, False, ""),
        (80.0, 140.0, 290.0, False, ""),
        # 270 and 250 missing
        (80.0, 260.0, 230.0, False, ""),
        (80.0, 300.0, 210.0, False, ""),
    ]
    run = _longest_uniform_tick_run(gap_ticks, descending_vals=True, min_step_coord=6.0)
    assert len(run) == 4 and [r[2] for r in run] == [310.0, 290.0, 230.0, 210.0]

    # 2. Dual-Y geom_key dedup + explicit (left)/(right) axis hint + score_chart_vector_lock_detailed
    ir_dy = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        words=[
            PdfWord("10", (75.0, 95.0, 95.0, 105.0)),
            PdfWord("5", (80.0, 195.0, 95.0, 205.0)),
            PdfWord("0", (80.0, 295.0, 95.0, 305.0)),
            PdfWord("100", (420.0, 95.0, 445.0, 105.0)),
            PdfWord("50", (420.0, 195.0, 440.0, 205.0)),
            PdfWord("0", (420.0, 295.0, 435.0, 305.0)),
        ],
        rects=[
            PdfRect(142.0, 260.0, 158.0, 300.0, filled=True, fill_color=(40, 80, 180)),  # 2.0 on left
            PdfRect(192.0, 200.0, 208.0, 300.0, filled=True, fill_color=(40, 80, 180)),  # 5.0 on left
            PdfRect(242.0, 140.0, 258.0, 300.0, filled=True, fill_color=(40, 80, 180)),  # 8.0 on left
            PdfRect(292.0, 180.0, 308.0, 300.0, filled=True, fill_color=(40, 80, 180)),  # 6.0 on left
        ],
        polylines=[
            PdfPolyline(
                points=((150.0, 240.0), (200.0, 200.0), (250.0, 160.0), (300.0, 120.0)),  # 30, 50, 70, 90 on right
                stroke_color=(200, 40, 40),
                stroked=True,
            )
        ],
    )
    cj_dy = {
        "title": "Dual Axis",
        "values": {
            "Volume (left)": {"Q1": "2.1", "Q2": "4.9", "Q3": "8.1", "Q4": "5.9"},
            "Rate (right)": {"Q1": "29", "Q2": "51", "Q3": "69", "Q4": "91"},
        },
    }
    cal_dy, mpts, mser, has_vec, daxes, is_dual_y = score_chart_vector_lock_detailed(cj_dy, (70.0, 80.0, 455.0, 320.0), ir_dy)
    assert is_dual_y is True and has_vec is True and daxes == 2 and mser == 2 and mpts == 8
    assert cal_dy["values"]["Volume (left)"] == {"Q1": "2.0", "Q2": "5.0", "Q3": "8.0", "Q4": "6.0"}
    assert cal_dy["values"]["Rate (right)"] == {"Q1": "30", "Q2": "50", "Q3": "70", "Q4": "90"}

    # 3. Additive near-zero thin filled bar (`is_filled_rect=True`) rescue on >=6-bar charts without polluting regular bars
    ir_thin = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        words=[
            PdfWord("100", (75.0, 95.0, 95.0, 105.0)),
            PdfWord("50", (80.0, 195.0, 95.0, 205.0)),
            PdfWord("0", (80.0, 295.0, 95.0, 305.0)),
        ],
        rects=[
            PdfRect(120.0, 200.0, 136.0, 300.0, filled=True, fill_color=(30, 150, 90)),  # 50
            PdfRect(150.0, 140.0, 166.0, 300.0, filled=True, fill_color=(30, 150, 90)),  # 80
            PdfRect(180.0, 240.0, 196.0, 300.0, filled=True, fill_color=(30, 150, 90)),  # 30
            PdfRect(210.0, 180.0, 226.0, 300.0, filled=True, fill_color=(30, 150, 90)),  # 60
            PdfRect(240.0, 160.0, 256.0, 300.0, filled=True, fill_color=(30, 150, 90)),  # 70
            PdfRect(270.0, 220.0, 286.0, 300.0, filled=True, fill_color=(30, 150, 90)),  # 40
        ],
        h_lines=[
            # Near-zero 7th bar (height 2.0 -> value 1.0) routed into h_lines as is_filled_rect=True
            PdfSegment(300.0, 299.0, 316.0, 299.0, thickness=2.0, color=(30, 150, 90), is_filled_rect=True),
            # Stroked colored line (is_filled_rect=False) MUST be ignored!
            PdfSegment(330.0, 299.0, 346.0, 299.0, thickness=2.0, color=(30, 150, 90), is_filled_rect=False),
        ],
    )
    regs_thin = [
        {
            "bbox": [70.0, 80.0, 380.0, 320.0],
            "category": "chart",
            "content": "",
            "chart_json": {
                "title": "Near-Zero Thin Bar",
                "values": {"S": {"A": "49", "B": "81", "C": "31", "D": "59", "E": "71", "F": "39", "G": "2"}},
            },
        }
    ]
    assert ground_vector_charts(regs_thin, ir_thin) == 7
    assert regs_thin[0]["chart_json"]["values"]["S"] == {"A": "50", "B": "80", "C": "30", "D": "60", "E": "70", "F": "40", "G": "1"}

    # 4. Pure-math Grounded-MBR + Low-Spread Peer-Consensus Pointwise Median Fusion (with view dedup!)
    v_bad = {"title": "Sales", "values": {"Rev": {"2020": "10", "2021": "90", "2022": "12", "2023": "15"}}}
    v_ok1 = {"title": "Sales", "values": {"Rev": {"2020": "20", "2021": "40", "2022": "60", "2023": "80"}}}
    v_ok2 = {"title": "Sales", "values": {"Rev": {"2020": "21", "2021": "40", "2022": "61", "2023": "80"}}}
    v_ok3 = {"title": "Sales", "values": {"Rev": {"2020": "20", "2021": "41", "2022": "60", "2023": "79"}}}
    # Duplicate v_bad twice (simulating v[0]==v[1]) -> dedup prevents double-voting, MBR picks consensus & median denoises!
    picked = select_best_chart_view_a2([v_bad, dict(v_bad), v_ok1, v_ok2, v_ok3], (0.0, 0.0, 500.0, 400.0), None)
    assert picked is not None
    assert picked["values"]["Rev"]["2021"] == "40"
    assert picked["values"]["Rev"]["2022"] == "60"


def test_v21_coldstart_derotate_table_refine_and_loop_guard() -> None:
    from uzhi_ocr_luma.pb2_apache2.single_weight_client import (
        _has_repetition_loop,
        _inv_bbox_derot_cw,
    )
    from uzhi_ocr_luma.pb2_apache2.vision_refiners import (
        needs_table_refinement,
        select_better_table_html,
    )

    # 1. Legitimate actuarial table with 12 repeated <td>0</td> cells MUST NOT false-positive as a loop!
    actuarial = (
        "<table><tr><td>Year</td>"
        + "".join(f"<td>M{i}</td>" for i in range(12))
        + "</tr><tr><td>2024</td>"
        + ("<td>0</td>" * 12)
        + "</tr></table>"
        + " ".join(f"Note item {i} records development factor {1.0 + i * 0.03:.2f}." for i in range(8))
    )
    assert _has_repetition_loop(actuarial) is False
    # True runaway 45-cell loop STILL caught cleanly
    assert _has_repetition_loop("<table><tr>" + ("<td>1</td>" * 45) + "</tr></table>") is True

    # 2. Exact inverse bbox rotation for 90 / 180 / 270 CW derotation
    bb = [100.0, 200.0, 400.0, 500.0]
    assert _inv_bbox_derot_cw(bb, 90) == [200.0, 600.0, 500.0, 900.0]
    assert _inv_bbox_derot_cw(bb, 180) == [600.0, 500.0, 900.0, 800.0]
    assert _inv_bbox_derot_cw(bb, 270) == [500.0, 100.0, 800.0, 400.0]

    # 3. Monotonic Phase A-2 table refinement trigger & acceptance gate
    bad_tbl = (
        "<table><tr><td>Item</td><td>2023</td><td>2024</td></tr>"
        "<tr><td>Rev</td><td>$</td><td>100</td><td>200</td></tr>"
        "<tr><td>Net</td><td>10</td><td>20</td></tr></table>"
    )
    good_tbl = (
        "<table><tr><td>Item</td><td>2023</td><td>2024</td></tr>"
        "<tr><td>Rev</td><td>$100</td><td>$200</td></tr>"
        "<tr><td>Net</td><td>10</td><td>20</td></tr></table>"
    )
    reg_bad = {"category": "table", "bbox": [40.0, 200.0, 960.0, 500.0], "content": bad_tbl}
    should, reason = needs_table_refinement(reg_bad)
    assert should is True and reason.startswith("col_mismatch")
    chosen, accepted, _ = select_better_table_html(bad_tbl, good_tbl, reason)
    assert accepted is True and "$100" in chosen

    # Checkbox form table must NEVER be overwritten by table refinement
    reg_form = {"category": "table", "bbox": [40.0, 200.0, 960.0, 500.0], "content": "<table><tr><td>☐ Yes</td></tr></table>"}
    should_f, reason_f = needs_table_refinement(reg_form)
    assert should_f is False and reason_f == "form_table_skip"


def test_v22_split_currency_acroform_line_id_and_sup_icon_apache2() -> None:
    from uzhi_ocr_luma.pb2_apache2.pdf_page_ir import PdfFormWidget
    from uzhi_ocr_luma.pb2_apache2.vector_form_engine import canonicalize_acroform_line_ids_a2
    from uzhi_ocr_luma.pb2_apache2.vector_text_layout_engine import (
        ground_superscript_icon_hallucinations_a2,
    )
    from uzhi_ocr_luma.pb2_apache2.vision_refiners import merge_split_currency_columns_html

    # 1. Pure-structural split-currency table column merger (`<td>$</td><td>1,234</td>` -> `<td>$1,234</td>`)
    split_tbl = (
        "<table><tr><td>Item</td><td colspan=\"2\">2024</td></tr>"
        "<tr><td>Revenue</td><td>$</td><td>1,234</td></tr>"
        "<tr><td>Income</td><td>$</td><td>567</td></tr></table>"
    )
    merged_tbl, n_m = merge_split_currency_columns_html(split_tbl)
    assert n_m == 1 and "<td>$1,234</td>" in merged_tbl and "<td>$567</td>" in merged_tbl and 'colspan="2"' not in merged_tbl

    # 2. Apache-2.0 AcroForm line-ID alignment (`pypdfium2` ir.widgets, zero fitz)
    ir_af = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        widgets=[PdfFormWidget(field_type="text", name="f1", value="", is_checked=False, bbox=(500.0, 100.0, 600.0, 120.0))],
    )
    regs_af = [
        {
            "category": "table",
            "bbox": [40.0, 80.0, 950.0, 500.0],
            "content": (
                "<table>"
                "<tr><td>1a</td><td>Wages and tips</td><td>1a</td><td></td></tr>"
                "<tr><td>2b</td><td>Taxable interest</td><td>2b</td><td></td></tr>"
                "<tr><td>3a</td><td>Qualified dividends</td><td>3a</td><td></td></tr>"
                "</table>"
            ),
        }
    ]
    assert canonicalize_acroform_line_ids_a2(regs_af, ir_af) == 3
    assert "<td>1a Wages and tips</td>" in regs_af[0]["content"]
    assert "<td>3a Qualified dividends</td>" in regs_af[0]["content"]

    # 3. Apache-2.0 Superscript icon-hallucination grounder (`pypdfium2` ir.words, zero fitz)
    ir_sup = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        median_font_size=11.0,
        words=[
            PdfWord("Alice", (50.0, 100.0, 90.0, 112.0), font_size=11.0),
            PdfWord("1", (92.0, 96.0, 97.0, 104.0), font_size=7.0),
            PdfWord("Bob", (120.0, 100.0, 150.0, 112.0), font_size=11.0),
            PdfWord("2", (152.0, 96.0, 157.0, 104.0), font_size=7.0),
        ],
    )
    regs_sup = [{"category": "text", "bbox": [40.0, 90.0, 300.0, 130.0], "content": "Alice¹ᵇ, Bob²ᵇ"}]
    assert ground_superscript_icon_hallucinations_a2(regs_sup, ir_sup) == 2
    assert regs_sup[0]["content"] == "Alice<sup>1</sup>, Bob<sup>2</sup>"


def test_v23_vector_checkbox_neuro_symbolic_br_unpack_and_chart_ransac() -> None:
    from uzhi_ocr_luma.pb2_apache2.single_weight_client import select_best_chart_view_a2
    from uzhi_ocr_luma.pb2_apache2.vector_form_engine import recover_vector_and_glyph_checkboxes_a2
    from uzhi_ocr_luma.pb2_apache2.vector_text_layout_engine import (
        ground_digital_prose_neuro_symbolic_a2,
    )
    from uzhi_ocr_luma.pb2_apache2.vision_refiners import (
        normalize_inline_chem_text,
        unpack_br_packed_table_rows_html,
    )

    # 1. Pure Apache-2.0 flat-vector checkbox recovery (right-of-box label + comb-box exclusion)
    # 3 vertical stroked 10x10pt squares at x=50pt (norm x0=81.7, x1=98.0 on 612x792 page)
    def _sq_norm(x_pt: float, y_pt: float, sz: float = 10.0) -> PdfRect:
        return PdfRect(
            x0=x_pt * 1000.0 / 612.0,
            y0=y_pt * 1000.0 / 792.0,
            x1=(x_pt + sz) * 1000.0 / 612.0,
            y1=(y_pt + sz) * 1000.0 / 792.0,
            stroked=True,
            filled=False,
            stroke_color=(0, 0, 0),
        )

    def _w_norm(txt: str, x0: float, y0: float, x1: float, y1: float) -> PdfWord:
        return PdfWord(txt, (x0 * 1000.0 / 612.0, y0 * 1000.0 / 792.0, x1 * 1000.0 / 612.0, y1 * 1000.0 / 792.0))

    cb_words = [
        _w_norm("Primary", 68.0, 100.0, 110.0, 110.0),
        _w_norm("Residence", 114.0, 100.0, 165.0, 110.0),
        _w_norm("Secondary", 68.0, 130.0, 118.0, 140.0),
        _w_norm("Dwelling", 122.0, 130.0, 170.0, 140.0),
        _w_norm("Investment", 68.0, 160.0, 120.0, 170.0),
        _w_norm("Property", 124.0, 160.0, 170.0, 170.0),
    ] + [_w_norm(f"filler{i}", 50.0 + i * 25.0, 300.0, 70.0 + i * 25.0, 310.0) for i in range(12)]
    ir_vcb = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        rects=[_sq_norm(50.0, 100.0), _sq_norm(50.0, 130.0), _sq_norm(50.0, 160.0)],
        words=cb_words,
    )
    regs_vcb = [
        {
            "category": "text",
            "bbox": [60.0, 100.0, 450.0, 250.0],
            "content": "Occupancy: Primary Residence, Secondary Dwelling, Investment Property.",
        }
    ]
    assert recover_vector_and_glyph_checkboxes_a2(regs_vcb, ir_vcb) == 3
    assert "☐ Primary Residence" in regs_vcb[0]["content"]
    assert "☐ Investment Property" in regs_vcb[0]["content"]

    # 2. Neuro-symbolic prose grounder (I/l + diacritic + anchored typo, while protecting $ currency, ^ math & superscripts!)
    ns_words = [
        PdfWord(tok, (50.0 + i * 40.0, 100.0, 85.0 + i * 40.0, 115.0))
        for i, tok in enumerate(
            [
                "Modern", "AIs", "reliably", "process", "café", "invoices", "totaling", "500", "with", "x2",
                "for", "global", "clients", "Draghi2", "across", "many", "teams", "every", "single", "business", "day",
            ]
        )
    ]
    ir_ns = PdfPageIR(width_pt=612.0, height_pt=792.0, is_digital_pdf=True, words=ns_words)
    regs_ns = [
        {
            "category": "text",
            "bbox": [40.0, 90.0, 950.0, 130.0],
            "content": "Modern Als reliably process cafe invoices totaling $500 with x^2 for global cllents Draghi² across many teams every single business day",
        }
    ]
    assert ground_digital_prose_neuro_symbolic_a2(regs_ns, ir_ns) >= 3
    out_ns = regs_ns[0]["content"]
    assert "AIs" in out_ns and "café" in out_ns and "clients" in out_ns
    assert "$500" in out_ns and "x^2" in out_ns and "Draghi²" in out_ns  # currency, math caret & superscript guarded!

    # 3. Multi-header rowspan checkbox-matrix option binding (`<td>☐</td>` -> `<td>☐ Excellent</td>`)
    from uzhi_ocr_luma.pb2_apache2.vector_form_engine import canonicalize_forms_universal

    regs_mat = [
        {
            "category": "table",
            "bbox": [40.0, 80.0, 960.0, 600.0],
            "content": (
                "<table>"
                '<tr><td colspan="4">Section C</td></tr>'
                '<tr><td rowspan="2">Skill</td><td colspan="3">Rating</td></tr>'
                "<tr><td>Excellent</td><td>Good</td><td>Poor</td></tr>"
                "<tr><td>Reading</td><td>☐</td><td>☑</td><td>☐</td></tr>"
                "<tr><td>Writing</td><td>☑</td><td>☐</td><td>☐</td></tr>"
                "<tr><td>Speaking</td><td>☐</td><td>☐</td><td>☑</td></tr>"
                "</table>"
            ),
        }
    ]
    assert canonicalize_forms_universal(regs_mat) == 9
    assert "<td>☑ Good</td>" in regs_mat[0]["content"] and "<td>☑ Excellent</td>" in regs_mat[0]["content"]

    # 4. Pure-HTML <br> numeric row unpacker & inline chem normalizer (still unit-tested standalone)
    br_html = (
        "<table><tr><td>Metric</td><td>10<br>20<br>30</td><td>11<br>21<br>31</td>"
        "<td>12<br>22<br>32</td><td>13<br>23<br>33</td></tr></table>"
    )
    unpacked, n_br = unpack_br_packed_table_rows_html(br_html)
    assert n_br == 1 and unpacked.count("<tr>") == 3 and 'rowspan="3"' in unpacked
    chem_out, n_ch = normalize_inline_chem_text("Water is $H_2O$ and carbon is $^{13}$C.")
    assert n_ch == 1 and "H2O" in chem_out and "13C" in chem_out

    # 5. Pure-physics chart constant-collapse rescue inside select_best_chart_view_a2
    stuck = {"title": "Trend", "values": {"S": {str(y): "50" for y in range(2015, 2023)}}}
    good1 = {"title": "Trend", "values": {"S": {str(y): str(10 + (y - 2015) * 7) for y in range(2015, 2023)}}}
    good2 = {"title": "Trend", "values": {"S": {str(y): str(10 + (y - 2015) * 7 + 0.5) for y in range(2015, 2023)}}}
    chosen = select_best_chart_view_a2([stuck, good1, good2], (100.0, 100.0, 800.0, 500.0), ir=None)
    assert chosen is not None and chosen["values"]["S"]["2015"] != "50"

    # 6. Form underscore blanks & TOC dot leaders MUST NOT false-trigger _is_garbled_text!
    from uzhi_ocr_luma.pb2_apache2.pdf_page_ir import _is_garbled_text

    assert _is_garbled_text("ANNUAL PHYSICAL EXAMINATION FORM Date: " + ("_" * 200) + " Signature: " + ("_" * 200)) is False
    assert _is_garbled_text("11 Grievance Procedures " + ("." * 300) + " 103\n12 Appeals " + ("." * 300) + " 105") is False
    assert _is_garbled_text("".join(chr(0xE000 + i) for i in range(60))) is True


def test_omitted_margin_checkbox_rescuer_a2() -> None:
    import numpy as np

    from uzhi_ocr_luma.pb2_apache2.vector_form_engine import rescue_omitted_margin_checkboxes_a2

    # 600x800 pt synthetic form with 2 Yes/No right-margin rows (4 labeled vector squares, 10x10 pt each)
    pw, ph = 600.0, 800.0
    sx, sy = 4.0, 4.0  # 288 DPI synthetic grayscale page
    gray = np.full((int(ph * sy), int(pw * sx)), 255, dtype=np.uint8)

    def _draw_box(x0_pt: float, y0_pt: float, checked: bool) -> PdfRect:
        x1_pt, y1_pt = x0_pt + 10.0, y0_pt + 10.0
        px0, py0, px1, py1 = int(x0_pt * sx), int(y0_pt * sy), int(x1_pt * sx), int(y1_pt * sy)
        gray[py0 : py0 + 3, px0:px1] = 20
        gray[py1 - 3 : py1, px0:px1] = 20
        gray[py0:py1, px0 : px0 + 3] = 20
        gray[py0:py1, px1 - 3 : px1] = 20
        if checked:
            for d in range(10, 30):
                gray[py0 + d, px0 + d] = 20
                gray[py0 + d, px1 - 1 - d] = 20
                gray[py0 + d, px0 + d + 1] = 20
                gray[py0 + d, px1 - 2 - d] = 20
        return PdfRect(
            x0=x0_pt * 1000.0 / pw,
            y0=y0_pt * 1000.0 / ph,
            x1=x1_pt * 1000.0 / pw,
            y1=y1_pt * 1000.0 / ph,
            stroked=True,
        )

    rects = [
        _draw_box(420.0, 100.0, checked=True),
        _draw_box(480.0, 100.0, checked=False),
        _draw_box(420.0, 160.0, checked=False),
        _draw_box(480.0, 160.0, checked=True),
    ]
    words = [
        PdfWord(text="Yes", bbox=(434.0 * 1000 / pw, 100.0 * 1000 / ph, 455.0 * 1000 / pw, 110.0 * 1000 / ph)),
        PdfWord(text="No", bbox=(494.0 * 1000 / pw, 100.0 * 1000 / ph, 512.0 * 1000 / pw, 110.0 * 1000 / ph)),
        PdfWord(text="Yes", bbox=(434.0 * 1000 / pw, 160.0 * 1000 / ph, 455.0 * 1000 / pw, 170.0 * 1000 / ph)),
        PdfWord(text="No", bbox=(494.0 * 1000 / pw, 160.0 * 1000 / ph, 512.0 * 1000 / pw, 170.0 * 1000 / ph)),
    ]
    ir = PdfPageIR(width_pt=pw, height_pt=ph, is_digital_pdf=True, rects=rects, words=words)
    regions = [
        {"bbox": [40.0, 120.0, 620.0, 145.0], "category": "text", "content": "1. Do you have prior coverage?"},
        {"bbox": [40.0, 195.0, 620.0, 220.0], "category": "text", "content": "2. Are you a current resident? Yes No"},
    ]
    added = rescue_omitted_margin_checkboxes_a2(regions, ir, gray_page=gray)
    assert added == 4
    assert regions[0]["content"] == "1. Do you have prior coverage? [x] Yes [ ] No"
    assert regions[1]["content"] == "2. Are you a current resident? [ ] Yes [x] No"


def test_select_better_table_html_blocks_column_clip_and_rescues_low_recall() -> None:
    from uzhi_ocr_luma.pb2_apache2.vision_refiners import select_better_table_html

    # 1. Original 5-col table with 1 minor header colspan mismatch vs clipped 4-col crop: MUST REJECT!
    orig_5col = (
        '<table><tr><td colspan="4">Summary</td></tr>'
        "<tr><td>Year</td><td>A</td><td>B</td><td>C</td><td>Pct%</td></tr>"
        "<tr><td>2022</td><td>10</td><td>20</td><td>30</td><td>50%</td></tr>"
        "<tr><td>2023</td><td>11</td><td>21</td><td>31</td><td>55%</td></tr></table>"
    )
    clipped_4col = (
        '<table><tr><td colspan="4">Summary</td></tr>'
        "<tr><td>Year</td><td>A</td><td>B</td><td>C</td></tr>"
        "<tr><td>2022</td><td>10</td><td>20</td><td>30</td></tr>"
        "<tr><td>2023</td><td>11</td><td>21</td><td>31</td></tr></table>"
    )
    _, acc1, reason1 = select_better_table_html(orig_5col, clipped_4col, "col_mismatch(1/4)")
    assert acc1 is False and "reject_col_drop" in reason1

    # 2. PDF lexical recall drop guard: MUST REJECT even with same column count
    _, acc2, reason2 = select_better_table_html(
        orig_5col, orig_5col, "col_mismatch(1/4)", orig_pdf_recall=0.95, ref_pdf_recall=0.80
    )
    assert acc2 is False and "reject_pdf_recall_drop" in reason2

    # 3. Low PDF recall rescue (half-dropped dense table): MUST ACCEPT full table
    half_tbl = "<table><tr><td>A</td><td>10</td></tr><tr><td>B</td><td>20</td></tr></table>"
    full_tbl = (
        "<table><tr><td>A</td><td>10</td><td>C</td><td>30</td></tr>"
        "<tr><td>B</td><td>20</td><td>D</td><td>40</td></tr></table>"
    )
    _, acc3, reason3 = select_better_table_html(
        half_tbl, full_tbl, "low_pdf_recall", orig_pdf_recall=0.51, ref_pdf_recall=0.96
    )
    assert acc3 is True and "accept_pdf_recall_gain" in reason3


def test_v28_apex_fusion_and_v29_chart_collapse_rescues() -> None:
    """Verify V28.3_APEX pure-physics upgrades & regression guards (zero fitz, zero subset routing)."""
    from uzhi_ocr_luma.pb2_apache2.pdf_page_ir import PdfLine, PdfPageIR, PdfWord
    from uzhi_ocr_luma.pb2_apache2.single_weight_client import (
        CleanPageParseResult,
        build_parsebench2_multipage_record,
        chart_json_to_html_markdown,
        select_best_chart_view_a2,
    )
    from uzhi_ocr_luma.pb2_apache2.vector_chart_engine import _prune_value_dict
    from uzhi_ocr_luma.pb2_apache2.vector_table_engine import unpack_br_packed_numeric_rows
    from uzhi_ocr_luma.pb2_apache2.vector_text_layout_engine import (
        ground_digital_prose_neuro_symbolic_a2,
        normalize_inline_chem_prose,
    )

    # 1. unpack_br_packed_numeric_rows: unpack when col 0 is ALSO `<br>`-packed k times, NEVER unpack dual-metric rows!
    dual_metric_tbl = [
        {
            "category": "table",
            "content": (
                "<table><tr><td>1</td><td>2.6000<br>832.00</td><td>3.3000<br>1,056.00</td>"
                "<td>0.8000<br>256.00</td><td>0.6000<br>192.00</td></tr></table>"
            ),
        }
    ]
    assert unpack_br_packed_numeric_rows(dual_metric_tbl) == 0

    packed_rows_tbl = [
        {
            "category": "table",
            "content": (
                "<table><tr><td>2021<br>2022</td><td>10.1<br>11.2</td><td>20.3<br>21.4</td>"
                "<td>30.5<br>31.6</td><td>40.7<br>41.8</td></tr></table>"
            ),
        }
    ]
    assert unpack_br_packed_numeric_rows(packed_rows_tbl) == 1
    assert packed_rows_tbl[0]["content"].count("<tr>") == 2

    # 2. normalize_inline_chem_prose cleans inline `$CO_2$` while preserving `$$...$$` display math
    chem_regs = [{"category": "text", "content": "Emit $CO_2$ and $^3He$ while keeping $$E = mc^2$$ intact."}]
    assert normalize_inline_chem_prose(chem_regs) == 1
    assert "CO2" in chem_regs[0]["content"] and "3He" in chem_regs[0]["content"] and "$$E = mc^2$$" in chem_regs[0]["content"]

    # 3. Neuro-symbolic prose grounder NEVER corrupts inline `~~up~~on` strikeout tokens or broken-ToUnicode pages
    ir_ok = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        words=[
            PdfWord(text=t, bbox=(50 + i * 35, 100, 80 + i * 35, 114), font_size=10.0)
            for i, t in enumerate(
                ["take", "deposition", "upon", "oral", "examination", "of", "any", "party", "here", "today",
                 "under", "applicable", "civil", "procedure", "rules", "now"]
            )
        ],
        lines=[PdfLine(text="take deposition upon oral examination of any party here today under applicable civil procedure rules now", bbox=(50, 100, 580, 114), font_size=10.0)],
    )
    regs_st = [{"category": "text", "bbox": [40, 90, 590, 125], "content": "take deposition ~~up~~on oral examination of any party here today under applicable civil procedure rules now"}]
    ground_digital_prose_neuro_symbolic_a2(regs_st, ir_ok)
    assert "~~up~~on" in regs_st[0]["content"]

    # 4. Mixed nested+flat chart panels rendered cleanly AND literal "None" formatted as empty cell
    mixed_chart = {
        "title": "Figure 24",
        "values": {
            "left": {"'18": "117", "'19": "None"},
            "right": {"Ireland": {"'18": "125.3"}, "Belgium": {"'18": "126.4"}},
        },
    }
    html_mixed = chart_json_to_html_markdown(mixed_chart)
    assert "Ireland" in html_mixed and "117" in html_mixed and ">None<" not in html_mixed

    # 5. Degenerate `[unnamed data series #0]` loop pruned completely
    bad_loop = {f"[unnamed data series #{i}]": "0.0" for i in range(15)}
    cleaned_d, n_chg = _prune_value_dict(bad_loop)
    assert cleaned_d == {} and n_chg == 15

    # 6. Rule 3c rescues all-`None` base view, cloned-curve loop, and preserves real title over literal `"None"`
    empty_base = {"title": "Real Chart Title", "values": {f"S{i}": {f"C{j}": "None" for j in range(5)} for i in range(4)}}
    good_peer = {"title": "None", "values": {"S0": {"C0": "12.3", "C1": "45.6", "C2": "78.9", "C3": "23.4"}}}
    best_ne = select_best_chart_view_a2([empty_base, good_peer], (50.0, 50.0, 500.0, 400.0), None)
    assert best_ne is not None and best_ne["title"] == "Real Chart Title" and best_ne["values"]["S0"]["C0"] == "12.3"

    cloned_seq = {"1": "2.55", "2": "2.65", "3": "2.75", "4": "2.85"}
    cloned_base = {"title": "Inflation", "values": {"US": {str(y): dict(cloned_seq) for y in range(2019, 2025)}}}
    real_p1 = {"title": "None", "values": {"US": {"2019": "2.6", "2020": "2.2", "2021": "3.2", "2022": "4.7"}}}
    real_p2 = {"title": "None", "values": {"US": {"2019": "2.65", "2020": "2.15", "2021": "3.25", "2022": "4.75"}}}
    best_cl = select_best_chart_view_a2([cloned_base, real_p1, real_p2], (50.0, 50.0, 500.0, 400.0), None)
    assert best_cl is not None and best_cl["title"] == "Inflation" and "2019" in best_cl["values"]["US"] and isinstance(best_cl["values"]["US"]["2019"], str)

    # 7. Multi-page record builder preserves all pages
    mp = build_parsebench2_multipage_record(
        example_id="multi_doc",
        pipeline_name="uzhi_ocr_luma_3_2_3",
        page_results=[
            CleanPageParseResult(regions=[], markdown="Page 1 text", page_width_px=1000, page_height_px=1400, latency_ms=10.0),
            CleanPageParseResult(regions=[], markdown="Page 2 text", page_width_px=1000, page_height_px=1400, latency_ms=12.0),
        ],
    )
    assert len(mp["output"]["pages"]) == 2 and "Page 2 text" in mp["output"]["markdown"]


def test_v284_apex_superscript_chars_ext_latin_ligature_and_margin_rule() -> None:
    from uzhi_ocr_luma.pb2_apache2.apache2_grounding import align_vector_text_decorations
    from uzhi_ocr_luma.pb2_apache2.pdf_page_ir import PdfChar, PdfSegment
    from uzhi_ocr_luma.pb2_apache2.vector_text_layout_engine import (
        ground_digital_prose_neuro_symbolic_a2,
        ground_superscript_icon_hallucinations_a2,
        verify_digital_prose_tokens,
    )

    # 1. Char-level small-font superscript extraction handles surname-glued numeric superscripts AND leading `¹*Text` spacing
    ch_line = PdfLine(
        text="Aalizadeh2, Antignac4",
        bbox=(50.0, 100.0, 400.0, 114.0),
        font_size=11.0,
        chars=[
            PdfChar("A", (50, 100, 58, 112), font_size=11.0),
            PdfChar("2", (58, 98, 63, 106), font_size=6.5),
            PdfChar(",", (63, 100, 66, 112), font_size=11.0),
            PdfChar(" ", (66, 100, 70, 112), font_size=11.0),
            PdfChar("A", (70, 100, 78, 112), font_size=11.0),
            PdfChar("4", (78, 98, 83, 106), font_size=6.5),
        ],
    )
    ir_sup = PdfPageIR(width_pt=612.0, height_pt=792.0, is_digital_pdf=True, median_font_size=11.0, lines=[ch_line])
    regs_sup = [
        {"category": "text", "bbox": [40, 90, 420, 120], "content": "Reza Aalizadeh²ᵇ, Jean Antignac⁴ᵇ"},
        {"category": "text", "bbox": [40, 130, 420, 160], "content": "¹*Stanford University*\n²*NTT Research*"},
    ]
    n_sup = ground_superscript_icon_hallucinations_a2(regs_sup, ir_sup)
    assert n_sup >= 4
    assert "Aalizadeh<sup>2</sup>" in regs_sup[0]["content"] and "Antignac<sup>4</sup>" in regs_sup[0]["content"]
    assert "¹ *Stanford University*" in regs_sup[1]["content"] and "² *NTT Research*" in regs_sup[1]["content"]

    # 2. Extended Latin folding restores Turkish dotless `ı` (`Hirsizlik` -> `Hırsızlık`)
    ir_tr = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        median_font_size=10.0,
        lines=[PdfLine("Aşağıda sayılanlar Hırsızlık Sigortası teminat kapsamı dışındadır.", (50, 100, 600, 114), font_size=10.0)],
    )
    regs_tr = [{"category": "text", "bbox": [40, 90, 610, 125], "content": "Aşağıda sayılanlar Hirsizlik Sigortası teminat kapsamı dışındadır."}]
    assert verify_digital_prose_tokens(regs_tr, ir_tr) >= 1
    assert "Hırsızlık" in regs_tr[0]["content"]

    # 3. Neuro-symbolic prose grounder NEVER substitutes broken-ligature `!` (`o!ers`) or truncated `f` (`cooling-o`)
    ir_lig = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        words=[
            PdfWord(text=t, bbox=(50 + i * 32, 100, 78 + i * 32, 114), font_size=10.0)
            for i, t in enumerate(
                ["You", "must", "tell", "us", "if", "anyone", "o!ers", "to", "settle", "during", "the", "cooling-o", "period", "with", "full", "refund"]
            )
        ],
        lines=[PdfLine("You must tell us if anyone o!ers to settle during the cooling-o period with full refund", (50, 100, 580, 114), font_size=10.0)],
    )
    regs_lig = [{"category": "text", "bbox": [40, 90, 590, 125], "content": "You must tell us if anyone ofers to settle during the cooling-of period with full refund"}]
    ground_digital_prose_neuro_symbolic_a2(regs_lig, ir_lig)
    assert "o!ers" not in regs_lig[0]["content"] and "cooling-of" in regs_lig[0]["content"]

    # 4. Full-width running header divider rule (`y < 120`, span >= 700) NEVER becomes a false `<u>` underline
    hdr_chars = [
        PdfChar(ch, (550.0 + i * 8.0, 57.0, 557.0 + i * 8.0, 68.0), font_size=9.0, font_size_norm=11.0, baseline_y=66.0)
        for i, ch in enumerate("1997D0107 - SV - 2012")
    ]
    ir_hdr = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        median_font_size=10.0,
        lines=[PdfLine("1997D0107 - SV - 2012", (550.0, 57.0, 720.0, 68.0), font_size=9.0, chars=hdr_chars)],
        h_lines=[PdfSegment(x0=80.0, y0=70.5, x1=920.0, y1=70.5, thickness=1.0)],
    )
    regs_hdr = [{"category": "header", "bbox": [540.0, 52.0, 730.0, 72.0], "content": "1997D0107 - SV - 2012"}]
    align_vector_text_decorations(regs_hdr, ir_hdr)
    assert "<u>" not in regs_hdr[0]["content"]

    # 5. Pure-physics 5-invariant chart calibration guard rejects constant collapse, offset shift, and printed-label overwrite
    from uzhi_ocr_luma.pb2_apache2.vector_chart_engine import _vce_guard_accept_series

    old_s = {"1997": "12", "1998": "24", "1999": "36", "2000": "48", "2001": "60"}
    assert _vce_guard_accept_series(old_s, {k: "10" for k in old_s}, set()) is False  # constant collapse
    assert _vce_guard_accept_series(old_s, {k: str(int(v) + 15) for k, v in old_s.items()}, set()) is False  # constant offset
    assert _vce_guard_accept_series(old_s, {"1997": "12.1", "1998": "24.2", "1999": "36.2", "2000": "48.1", "2001": "60.2"}, set()) is False  # micro-jitter
    assert _vce_guard_accept_series(old_s, {"1997": "15", "1998": "29", "1999": "42", "2000": "55", "2001": "71"}, {"12", "24", "36"}) is False  # printed labels
    assert _vce_guard_accept_series(old_s, {"1997": "18", "1998": "21", "1999": "44", "2000": "51", "2001": "73"}, set()) is True


def test_v286_apex_closed_vector_grid_table_rescue_and_empty_row_trim() -> None:
    from uzhi_ocr_luma.pb2_apache2.pdf_page_ir import PdfSegment
    from uzhi_ocr_luma.pb2_apache2.vector_table_engine import rescue_collapsed_vector_grid_tables_a2

    # Build a synthetic 12x5 closed ISO-32000 grid with an empty leading spacer row and 180 words
    xs = [50.0, 200.0, 350.0, 500.0, 650.0, 800.0]
    ys = [100.0 + i * 30.0 for i in range(13)]
    h_lines = [PdfSegment(x0=xs[0], y0=y, x1=xs[-1], y1=y, thickness=1.0) for y in ys]
    v_lines = [PdfSegment(x0=x, y0=ys[0], x1=x, y1=ys[-1], thickness=1.0) for x in xs]
    words: list[PdfWord] = []
    # Leave row 0 empty to verify leading empty-row trimming; populate rows 1..11 with 4 words per cell (= 220 words)
    for r in range(1, 12):
        for c in range(5):
            for k in range(4):
                wx0 = xs[c] + 5.0 + k * 25.0
                wy0 = ys[r] + 8.0
                words.append(PdfWord(f"r{r}c{c}k{k}", (wx0, wy0, wx0 + 20.0, wy0 + 10.0), font_size=9.0))
    ir_grid = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        median_font_size=9.0,
        words=words,
        h_lines=h_lines,
        v_lines=v_lines,
    )
    regs_no_tbl = [
        {"bbox": [50.0, 20.0, 400.0, 45.0], "category": "doc_title", "content": "# Rate Schedule"},
        {"bbox": [60.0, 150.0, 790.0, 440.0], "category": "text", "content": "flat dumped text inside grid"},
    ]
    assert rescue_collapsed_vector_grid_tables_a2(regs_no_tbl, ir_grid) == 1
    assert len(regs_no_tbl) == 2
    assert regs_no_tbl[0]["category"] == "doc_title"
    assert regs_no_tbl[1]["category"] == "table"
    assert regs_no_tbl[1]["content"].count("<tr>") == 11  # empty row 0 trimmed!
    assert "r1c0k0" in regs_no_tbl[1]["content"] and "r11c4k3" in regs_no_tbl[1]["content"]

    # Must NOT fire when a valid non-empty <table> already matches the grid words
    regs_good = [
        {"bbox": [50.0, 100.0, 800.0, 460.0], "category": "table", "content": "<table><tr><td>r1c0k0</td><td>r1c1k0</td></tr></table>"},
    ]
    assert rescue_collapsed_vector_grid_tables_a2(regs_good, ir_grid) == 0


def test_v287_apex_reject_synthetic_split_panel_anchor() -> None:
    from uzhi_ocr_luma.pb2_apache2.single_weight_client import select_best_chart_view_a2

    corrupt_panel_v0 = {
        "title": "Growth Rate",
        "source": "OECD",
        "panels": {
            "Panel 1": {"values": {"": {"2000": "3.5%", "2001": "3.5%"}}},
            "Panel 2": {"values": {"": {"2002": "4.5%", "2003": "4.5%"}}},
        },
    }
    clean_v1 = {
        "title": "None",
        "source": "None",
        "values": {"GDP in PPP": {"2015/2016": "4.2%", "2016/2017": "4.4%", "2017/2018": "4.5%"}},
    }
    clean_v2 = {
        "title": "None",
        "source": "None",
        "values": {"GDP in PPP": {"2015/2016": "4.1%", "2016/2017": "4.4%", "2017/2018": "4.6%"}},
    }
    best = select_best_chart_view_a2([corrupt_panel_v0, clean_v1, clean_v2], (50.0, 50.0, 500.0, 400.0), None)
    assert best is not None
    assert "panels" not in best
    assert "GDP in PPP" in best["values"]
    assert best["title"] == "Growth Rate" and best["source"] == "OECD"


def test_v290_apex_multilens_expanded_bbox_and_multipage_count(monkeypatch: object, tmp_path: Path) -> None:
    from PIL import Image

    from uzhi_ocr_luma.pb2_apache2.pdf_page_ir import get_pdf_page_count
    from uzhi_ocr_luma.pb2_apache2.single_weight_client import (
        SingleWeightVllmParser,
        _compute_region_aware_expanded_bbox,
    )

    # 1. Non-PDF image always reports page count 1
    dummy_png = tmp_path / "img.png"
    Image.new("RGB", (64, 64), (255, 255, 255)).save(dummy_png)
    assert get_pdf_page_count(dummy_png) == 1

    # 2. Region-aware expanded bbox absorbs directly-above `figure_title` and ignores distant ones
    regs_layout = [
        {"bbox": [120.0, 150.0, 780.0, 185.0], "category": "figure_title", "content": "Figure 1. Growth"},
        {"bbox": [100.0, 210.0, 800.0, 620.0], "category": "chart", "content": ""},
        {"bbox": [120.0, 20.0, 780.0, 50.0], "category": "figure_title", "content": "Far Header"},
    ]
    exp = _compute_region_aware_expanded_bbox((100.0, 210.0, 800.0, 620.0), regs_layout)
    assert exp[1] <= 142.0 and exp[1] >= 100.0  # absorbed Figure 1 (y0=150-8=142), NOT Far Header (y0=20)
    assert exp[3] > 620.0

    # 3. 5-lens + 2-vecprompt-lens collection keeps pure-vision `chart_json` intact while collecting `chart_views`
    fake_pdf = tmp_path / "sample.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4\n")
    ir_c = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        words=[
            PdfWord("100", (110.0, 220.0, 140.0, 234.0)),
            PdfWord("50", (115.0, 410.0, 140.0, 424.0)),
            PdfWord("0", (120.0, 600.0, 140.0, 614.0)),
            PdfWord("2023", (220.0, 612.0, 250.0, 624.0)),
            PdfWord("2024", (340.0, 612.0, 370.0, 624.0)),
        ],
        rects=[
            PdfRect(210.0, 410.0, 250.0, 600.0, filled=True, fill_color=(30, 90, 200)),
            PdfRect(330.0, 300.0, 370.0, 600.0, filled=True, fill_color=(30, 90, 200)),
        ],
    )
    parser = SingleWeightVllmParser(
        "http://127.0.0.1:9999/v1",
        "uzhi-test",
        enable_dualmode_pdf_grounding=True,
        enable_selective_vecview_charts=True,
    )
    call_prompts: list[str] = []

    def _fake_crop(*_a: object, **_kw: object) -> Image.Image:
        return Image.new("RGB", (320, 240), (255, 255, 255))

    def _fake_chat(_img: Image.Image, prompt: str, **_kw: object) -> tuple[str, str]:
        call_prompts.append(prompt)
        idx = len(call_prompts)
        val = 50 + idx
        return f'{{"title":"T","source":"None","x_title":"Y","y_title":"V","values":{{"S":{{"2023":"{val}","2024":"75"}}}}}}', "stop"

    import uzhi_ocr_luma.pb2_apache2.single_weight_client as swc

    monkeypatch.setattr(parser, "_render_crop_oriented", _fake_crop)  # type: ignore[attr-defined]
    monkeypatch.setattr(parser, "_chat_image", _fake_chat)  # type: ignore[attr-defined]
    monkeypatch.setattr(swc, "detect_chart_linear_axes_ir", lambda *_a, **_kw: [])  # type: ignore[attr-defined]
    monkeypatch.setattr(swc, "overlay_calibrated_ruler_on_crop", lambda *_a, **_kw: (Image.new("RGB", (360, 240), (255, 255, 255)), []))  # type: ignore[attr-defined]

    regs = [
        {"bbox": [120.0, 160.0, 780.0, 190.0], "category": "figure_title", "content": "Chart A"},
        {"bbox": [100.0, 200.0, 800.0, 640.0], "category": "chart", "content": "<img src='a.jpg' />"},
    ]
    n_ref = parser._refine_charts(fake_pdf, 0, regs, page_ir=ir_c, derot_cw=0)
    assert n_ref == 1
    assert regs[1]["chart_json"]["values"]["S"]["2023"] == "51"  # pure-vision view 0 intact!
    assert regs[1]["chart_view_tags"] == [
        "lens0_base450",
        "lens1_ruler350",
        "lens2_expanded400",
        "lens3_div350_t030",
        "lens4_retry_t045",
        "lens5_nyquist450_p16",
        "lens5_vecprompt450",
        "lens6_vecprompt_ruler350",
    ]
    assert len(regs[1]["chart_views"]) == 8
    assert any("[ISO-32000 PDF CHART GROUNDING]" in p for p in call_prompts[-2:])


def test_v340_digital_pdf_idempotency_guard_preserves_heading_underline() -> None:
    """Body VLM `<u>`/`~~` unwrap before exact vector alignment while `#` heading underlines remain intact."""
    from uzhi_ocr_luma.pb2_apache2.apache2_grounding import align_vector_text_decorations
    from uzhi_ocr_luma.pb2_apache2.pdf_page_ir import PdfChar

    w_hdr = PdfWord("Report", (100.0, 50.0, 180.0, 70.0), font_size=16.0)
    w_u = PdfWord("clause", (100.0, 150.0, 160.0, 166.0), font_size=12.0)
    w_other = PdfWord("plain", (200.0, 150.0, 260.0, 166.0), font_size=12.0)
    u_chars = tuple(
        PdfChar(ch, (100.0 + i * 10.0, 150.0, 110.0 + i * 10.0, 166.0), font_size=12.0)
        for i, ch in enumerate("clause")
    )
    ir = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        tounicode_clean=True,
        median_font_size=12.0,
        words=[w_hdr, w_u, w_other],
        lines=[
            PdfLine("Report", (100.0, 50.0, 180.0, 70.0), words=(w_hdr,), font_size=16.0),
            PdfLine("clause plain", (100.0, 150.0, 260.0, 166.0), words=(w_u, w_other), chars=u_chars, font_size=12.0),
        ],
        h_lines=[PdfSegment(99.0, 166.0, 161.0, 166.0, 0.8)],
    )
    regs = [
        {"bbox": [100.0, 50.0, 180.0, 70.0], "category": "title", "content": "# <u>Report</u>"},
        {"bbox": [100.0, 150.0, 260.0, 166.0], "category": "text", "content": "<u>clause</u> <u>plain</u>"},
    ]
    align_vector_text_decorations(regs, ir)
    assert regs[0]["content"] == "# <u>Report</u>"
    assert "<u>clause</u>" in regs[1]["content"]
    assert "<u>plain</u>" not in regs[1]["content"]


def test_v290_apex_deco_laws_acd_and_table_dup_loop_defect() -> None:
    from uzhi_ocr_luma.pb2_apache2.single_weight_client import _table_deterministic_score

    # 1. Mixed-page Law A cross-tag conflict + Law C trailing-char completion + Law D nested <u> flatten
    w_s = PdfWord("removed", (100.0, 100.0, 170.0, 118.0), font_size=12.0)
    w_u1 = PdfWord("effective", (100.0, 150.0, 165.0, 168.0), font_size=12.0)
    w_u2 = PdfWord("amendmen", (170.0, 150.0, 245.0, 168.0), font_size=12.0)
    ir = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        median_font_size=12.0,
        words=[w_s, w_u1, w_u2],
        lines=[
            PdfLine("removed", (100.0, 100.0, 170.0, 118.0), words=(w_s,), font_size=12.0),
            PdfLine("effective amendmen", (100.0, 150.0, 245.0, 168.0), words=(w_u1, w_u2), font_size=12.0),
        ],
        h_lines=[
            PdfSegment(99.0, 109.0, 171.0, 109.0, 0.8),
            PdfSegment(99.0, 170.0, 246.0, 170.0, 0.8),
        ],
    )
    regs = [
        {
            "bbox": [90.0, 90.0, 400.0, 200.0],
            "category": "text",
            "content": "Clause <u>removed</u> with <u>nested <u>tag</u></u> and effective amendments.",
        }
    ]
    align_vector_text_decorations(regs, ir)
    out_c = regs[0]["content"]
    assert "~~removed~~" in out_c
    assert "<u>nested tag</u>" in out_c
    assert "<u>effective amendments</u>" in out_c

    # 2. Repeated-row loop table triggers defect flag
    loop_rows = "".join("<tr><td>Alpha Beta</td><td>1435</td></tr>" for _ in range(14))
    sc_loop, diag_loop = _table_deterministic_score(f"<table>{loop_rows}</table>")
    assert diag_loop["defect"] is True and diag_loop["dup_row_rate"] > 0.30 and sc_loop < 0.60


def test_v292_apex_massive_vector_lock_upgrade_preserves_metadata() -> None:
    from uzhi_ocr_luma.pb2_apache2.single_weight_client import select_best_chart_view_a2

    # 10-bar vertical chart (y=300..100 -> val=0..100); base view is stuck at wrong values (mpts=0),
    # while alternate lens omits title ("None") yet matches all 10 physical vector bars!
    ir_v = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        words=[
            PdfWord("Annual", (120.0, 55.0, 175.0, 70.0)),
            PdfWord("Output", (180.0, 55.0, 235.0, 70.0)),
            PdfWord("Growth", (240.0, 55.0, 295.0, 70.0)),
            PdfWord("100", (80.0, 95.0, 105.0, 105.0)),
            PdfWord("50", (85.0, 195.0, 105.0, 205.0)),
            PdfWord("0", (90.0, 295.0, 105.0, 305.0)),
        ],
        rects=[
            PdfRect(120.0 + i * 32.0, 300.0 - 2.0 * (10 + i * 8), 140.0 + i * 32.0, 300.0, filled=True, fill_color=(30, 90, 200))
            for i in range(10)
        ],
    )
    base_bad = {
        "title": "Annual Output Growth",
        "source": "OECD",
        "values": {"Output": {str(2015 + i): "50" for i in range(10)}},
    }
    vec_good = {
        "title": "None",
        "source": "None",
        "values": {"Output": {str(2015 + i): str(10 + i * 8 + (1 if i % 2 else -1)) for i in range(10)}},
    }
    best = select_best_chart_view_a2([base_bad, vec_good], (70.0, 50.0, 480.0, 330.0), ir_v)
    assert best is not None
    assert best["title"] == "Annual Output Growth" and best["source"] == "OECD"
    assert best["values"]["Output"]["2024"] == "83"


def test_open_weight_layout_only_preserves_markdown_verbatim(monkeypatch, tmp_path) -> None:
    from uzhi_ocr_luma.pb2_apache2 import apache2_grounding as ag

    ir_lo = PdfPageIR(
        width_pt=612.0,
        height_pt=792.0,
        is_digital_pdf=True,
        median_font_size=12.0,
        words=[
            PdfWord("Hello", (120.0, 200.0, 180.0, 218.0), font_size=12.0),
            PdfWord("Clean", (185.0, 200.0, 240.0, 218.0), font_size=12.0),
            PdfWord("World", (245.0, 200.0, 300.0, 218.0), font_size=12.0),
        ],
    )
    monkeypatch.setattr(ag, "extract_pdf_page_ir", lambda *a, **kw: ir_lo)
    regs_in = [{"bbox": [100.0, 190.0, 330.0, 230.0], "category": "text", "content": "Hello Clean World"}]
    dummy_pdf = tmp_path / "dummy.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4\n")
    regs_out, md_out, st = ag.apply_apache2_grounding(regs_in, dummy_pdf, mode="open_weight_layout_only")
    assert md_out.strip() == "Hello Clean World"
    assert st.bboxes_snapped == 1
    assert regs_out[0]["bbox"][0] >= 115.0 and regs_out[0]["bbox"][2] <= 310.0
    assert st.strikeouts_applied == 0 and st.underlines_applied == 0 and st.prose_tokens_repaired == 0


















