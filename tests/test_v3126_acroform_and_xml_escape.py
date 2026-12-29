"""Regression tests for v3.1.26: AcroForm PDF rasterization (init_forms) & prose XML escaping."""

from __future__ import annotations

import io

import numpy as np
import pypdf
from pypdf.generic import ArrayObject, DictionaryObject, FloatObject, NameObject, NumberObject, TextStringObject

from uzhi_ocr_luma.client import load_document_images
from uzhi_ocr_luma.export_canon import apply_export_canonicalization


def _make_acroform_pdf_bytes(field_value: str) -> bytes:
    """Build a synthetic 1-page PDF containing a filled AcroForm text widget."""
    writer = pypdf.PdfWriter()
    page = writer.add_blank_page(width=300, height=200)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)
    widget = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Annot"),
            NameObject("/Subtype"): NameObject("/Widget"),
            NameObject("/FT"): NameObject("/Tx"),
            NameObject("/T"): TextStringObject("amount"),
            NameObject("/V"): TextStringObject(field_value),
            NameObject("/DA"): TextStringObject("/Helv 16 Tf 0 g"),
            NameObject("/Rect"): ArrayObject([FloatObject(40), FloatObject(90), FloatObject(260), FloatObject(130)]),
            NameObject("/F"): NumberObject(4),
        }
    )
    w_ref = writer._add_object(widget)
    page[NameObject("/Annots")] = ArrayObject([w_ref])
    acro = DictionaryObject(
        {
            NameObject("/Fields"): ArrayObject([w_ref]),
            NameObject("/NeedAppearances"): pypdf.generic.BooleanObject(True),
            NameObject("/DR"): DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/Helv"): font_ref})}),
            NameObject("/DA"): TextStringObject("/Helv 16 Tf 0 g"),
        }
    )
    writer._root_object[NameObject("/AcroForm")] = writer._add_object(acro)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_load_document_images_renders_acroform_text_widgets() -> None:
    pdf_bytes = _make_acroform_pdf_bytes("3000000.00")
    imgs = load_document_images(pdf_bytes, is_pdf=True, dpi=150)
    assert len(imgs) == 1
    arr = np.asarray(imgs[0])
    # Filled AcroForm text must paint dark pixels onto the white page (without init_forms it stays blank white!)
    dark_px = int((arr.min(axis=-1) < 180).sum())
    assert dark_px > 50, f"Expected AcroForm field text pixels, got dark_px={dark_px}"


def test_export_canon_escapes_prose_xml_tags_while_preserving_html_and_code() -> None:
    src = (
        "发布机构元素使用 <issue_agencies> 和 </issue_agencies> 标记。\n\n"
        "相邻闭合 <name>ABC</name> 与 see <tag>hi</tag> ok。\n\n"
        "已有代码 `<draft_entities>` 不应二次包裹。\n\n"
        "<table><tr><td>正常表格<sup>1</sup></td></tr></table>\n\n"
        "<details><summary>折叠详情</summary></details>\n\n"
        "满足不等式 $a < b$、$x<y>z$、$<v>$ 以及 <urn:isbn:123>。\n\n"
        "多行属性保持幂等 <tag\na=\"b\">。"
    )
    out, stats = apply_export_canonicalization(src)
    assert "`<issue_agencies>`" in out and "`</issue_agencies>`" in out
    assert "`<name>`ABC`</name>`" in out
    assert "see `<tag>`hi`</tag>` ok" in out
    assert "``<draft_entities>``" not in out and "`<draft_entities>`" in out
    assert "<table><tr><td>正常表格<sup>1</sup></td></tr></table>" in out
    assert "<details><summary>折叠详情</summary></details>" in out
    assert "$a < b$" in out and "$x<y>z$" in out and "$<v>$" in out and "<urn:isbn:123>" in out
    assert stats.get("prose_xml", 0) == 6
    # Strictly idempotent on second pass
    out2, stats2 = apply_export_canonicalization(out)
    assert out2 == out
    assert stats2.get("prose_xml", 0) == 0
