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
    assert "**Sales**" in md and "<table>" in md and "<td>2024</td><td>20</td>" in md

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
