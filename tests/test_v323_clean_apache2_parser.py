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
    pkg_dir = Path(__file__).resolve().parents[1] / "scripts" / "luma32_pb2" / "clean_apache2_parser"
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





