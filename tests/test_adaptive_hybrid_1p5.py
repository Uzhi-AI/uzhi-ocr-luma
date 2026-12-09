"""Unit & integration tests for opt-in 1.5-Stage Adaptive Hybrid v1.3.3 in uzhi-ocr-luma."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from uzhi_ocr_luma import (
    AdaptiveHybrid1p5Engine,
    AdaptiveHybridConfig,
    LayoutPageResult,
    PPDocLayoutV4Block,
    PPDocLayoutV4Detector,
    UzhiOCRLumaClient,
    UzhiOCRLumaConfig,
    apply_table_html_hygiene,
    clean_html_table_hygiene,
    enhance_yellowed_paper_cielab,
    is_digital_clean,
    markdown_to_layout_blocks,
    mask_running_chrome_image,
    optical_deskew_image,
)
from uzhi_ocr_luma.adaptive_hybrid_1p5 import (
    apply_xelatex_formula_hygiene,
    merge_lowres_upscaled_output,
)
from uzhi_ocr_luma.cli import build_parser
from uzhi_ocr_luma.pp_doclayout_v4 import (
    PPDOCV4_LABELS,
    decode_d2ro_order,
    postprocess_ppdoclayout_v4_outputs,
)
from uzhi_ocr_luma.serve import create_app


def _rect(x1: float, y1: float, x2: float, y2: float) -> tuple[tuple[float, float], ...]:
    return ((x1, y1), (x2, y1), (x2, y2), (x1, y2))


class _FakeDetector:
    def __init__(self, result: LayoutPageResult) -> None:
        self.result = result
        self.calls = 0

    def detect(self, image: Image.Image, *, conf_threshold: float = 0.30) -> LayoutPageResult:
        self.calls += 1
        return self.result


def test_ppdoclayout_v4_d2ro_and_chrome_masking() -> None:
    g = np.array([[0.0, 3.0, -3.0], [-3.0, 0.0, -3.0], [3.0, 3.0, 0.0]], dtype=np.float64)
    s = np.array([[-5.0, 4.0, -5.0], [-5.0, -5.0, 1.0], [5.0, -5.0, -5.0]], dtype=np.float64)
    assert decode_d2ro_order(g, s, [(0.5, 0.1, 0), (0.8, 0.1, 1), (0.1, 0.1, 2)]) == [2, 0, 1]

    idx_text = PPDOCV4_LABELS.index("text")
    idx_table = PPDOCV4_LABELS.index("table")
    f0 = np.array(
        [
            [idx_text, 0.90, 40, 400, 460, 400, 460, 500, 40, 500],
            [idx_table, 0.95, 40, 80, 460, 80, 460, 300, 40, 300],
        ],
        dtype=np.float32,
    )
    f2 = np.array([[0, 1]], dtype=np.int64)
    f3 = np.array([[[0.0, -4.0], [4.0, 0.0]]], dtype=np.float32)
    f4 = np.array([[[-5.0, -5.0], [3.5, -5.0]]], dtype=np.float32)
    f5 = np.array([[90.1, 0.96, 0.1, 0.0, 0.0]], dtype=np.float32)

    res = postprocess_ppdoclayout_v4_outputs(f0, f2, f3, f4, f5, 500, 600)
    assert [b.category for b in res.blocks] == ["table", "text"]
    assert res.deform.needs_90_rotation() is True

    det = PPDocLayoutV4Detector("/nonexistent/pp_doclayout_v4.onnx")
    assert det._sess is None

    im = Image.new("RGB", (400, 600), (242, 236, 224))
    draw = ImageDraw.Draw(im)
    draw.rectangle((40, 15, 220, 40), fill=(15, 15, 15))
    draw.rectangle((40, 120, 360, 420), fill=(20, 20, 20))
    layout = LayoutPageResult(
        blocks=[
            PPDocLayoutV4Block("header", 0.92, _rect(40, 15, 220, 40), 0),
            PPDocLayoutV4Block("text", 0.96, _rect(40, 120, 360, 420), 1),
        ],
        image_width=400,
        image_height=600,
    )
    masked, rep = mask_running_chrome_image(im, layout)
    assert rep.masked_count == 1
    assert masked.getpixel((130, 27))[0] >= 220

    clean = Image.new("RGB", (128, 128), (255, 255, 255))
    _, applied = enhance_yellowed_paper_cielab(clean)
    assert applied is False
    assert is_digital_clean(np.asarray(clean, dtype=np.uint8)) is True
    _, deskew_ok, angle = optical_deskew_image(clean)
    assert deskew_ok is False
    assert angle == 0.0


def test_adaptive_1p5_fast_path_v132_p6_p8b_p9b_and_blocks() -> None:
    healthy_tbl = (
        "<table><tr><th>Item</th><th>Q1</th><th>Q2</th></tr>"
        "<tr><td>Rev</td><td>10</td><td>20</td></tr></table>"
    )
    layout = LayoutPageResult(
        blocks=[PPDocLayoutV4Block("table", 0.96, _rect(50, 100, 950, 450), 0)],
        image_width=1000,
        image_height=1400,
    )
    det = _FakeDetector(layout)

    def fake_vlm(img: Image.Image, prompt: str, max_tokens: int) -> str:
        return f"Intro.\n\n{healthy_tbl}\n"

    eng = AdaptiveHybrid1p5Engine(fake_vlm, layout_detector=det)
    res = eng.process_page_sync(Image.new("RGB", (1000, 1400), (255, 255, 255)))
    assert res.mode == "adaptive_1p5_fast_path"
    assert res.vlm_calls == 1
    assert healthy_tbl in res.markdown

    eng_pure = AdaptiveHybrid1p5Engine(
        fake_vlm, layout_detector=det, config=AdaptiveHybridConfig(enable_layout_sidecar=False)
    )
    res_pure = eng_pure.process_page_sync(Image.new("RGB", (1000, 1400), (255, 255, 255)))
    assert res_pure.mode == "pure_1stage"
    assert res_pure.vlm_calls == 1

    blocks = markdown_to_layout_blocks(res.markdown)
    assert [b.category for b in blocks] == ["text", "table"]

    # v1.3.2 P9b unicode-minus normalization & colspan underflow hygiene
    raw_tbl = "<table><tr><td colspan='1'>Title</td><td>2024–2025</td></tr><tr><td>A</td><td>1</td><td>2</td></tr></table>"
    cleaned, _ = clean_html_table_hygiene(raw_tbl)
    assert "2024-2025" in cleaned
    assert apply_table_html_hygiene(f"Prose $t > 0$.\n\n{raw_tbl}")[0].startswith("Prose $t > 0$.")

    # v1.3.2 P8b escape-aware rowbreak disambiguation & brace hygiene
    fixed_tex, n_fixes = apply_xelatex_formula_hygiene(r"$$\begin{aligned}a &= b \\(c)\end{aligned}$$")
    assert n_fixes >= 1
    assert r"\\ (c)" in fixed_tex

    # v1.3.2 P6 healthy-table guard prevents upscaled ragged table from overwriting healthy original table
    base_md = (
        "Intro text.\n\n"
        "<table><tr><td>A</td><td>1</td></tr><tr><td>B</td><td>2</td></tr><tr><td>C</td><td>3</td></tr></table>"
    )
    worse_up = (
        "Intro text.\n\n"
        "<table><tr><td>A</td><td>1</td><td>extra</td></tr><tr><td>B</td></tr><tr><td>C</td><td>3</td></tr></table>"
    )
    merged, mode, _ = merge_lowres_upscaled_output(base_md, worse_up)
    assert mode != "full_replace"
    assert "extra" not in merged


def test_luma_client_cli_and_serve_optin_adaptive_1p5(tmp_path: Path) -> None:
    img = Image.new("RGB", (800, 1000), (255, 255, 255))
    img_path = tmp_path / "doc.png"
    img.save(img_path)

    args = build_parser().parse_args(
        [
            "parse",
            str(img_path),
            "--pipeline-mode",
            "adaptive_1p5",
            "--enable-multiview-table-mbr",
            "--table-crop-lora-name",
            "f10_real_table_crop",
            "--table-crop-fallback-lora-name",
            "f11_soup35",
            "--vjudge-lora-name",
            "vjudge_real7k",
            "--mbr-dense-min-tables",
            "5",
            "--enable-multiview-formula-mbr",
        ]
    )
    assert args.pipeline_mode == "adaptive_1p5"
    assert args.enable_multiview_table_mbr is True
    assert args.table_crop_lora_name == "f10_real_table_crop"
    assert args.table_crop_fallback_lora_name == "f11_soup35"
    assert args.vjudge_lora_name == "vjudge_real7k"
    assert args.mbr_dense_min_tables == 5
    assert args.enable_multiview_formula_mbr is True

    cfg = UzhiOCRLumaConfig(pipeline_mode="adaptive_1p5", enable_layout_sidecar=False)
    client = UzhiOCRLumaClient(
        cfg,
        call_vlm_override=lambda _img, _prompt: "# Heading\n\n<table><tr><td>2024–2025</td><td>10</td></tr></table>",
    )
    res = client.parse_file(img_path)
    assert res["pipeline_mode"] == "adaptive_1p5"
    assert res["num_pages"] == 1
    assert "adaptive_1p5" in res["pages"][0]
    assert "# Heading" in res["md_content"]

    app = create_app(client)
    with TestClient(app) as tc:
        health = tc.get("/health").json()
        assert health["adaptive_1p5_supported"] is True
        assert health["pipeline_mode"] == "adaptive_1p5"

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        resp = tc.post(
            "/parse",
            files={"file": ("doc.png", buf.getvalue(), "image/png")},
            data={"pipeline_mode": "adaptive_1p5"},
        )
        assert resp.status_code == 200
        assert resp.json()["pipeline_mode"] == "adaptive_1p5"

        bad_resp = tc.post(
            "/parse",
            files={"file": ("doc.png", buf.getvalue(), "image/png")},
            data={"pipeline_mode": "invalid_mode"},
        )
        assert bad_resp.status_code == 400
