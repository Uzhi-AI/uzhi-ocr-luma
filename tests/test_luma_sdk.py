"""Unit tests for Uzhi-OCR Luma 3.1 SDK, CLI, and FastAPI server."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from uzhi_ocr_luma import UzhiOCRLumaClient, UzhiOCRLumaConfig, __version__
from uzhi_ocr_luma.cli import build_parser
from uzhi_ocr_luma.serve import create_app


def test_version_and_defaults() -> None:
    assert __version__ == "3.1.3.1"
    cfg = UzhiOCRLumaConfig()
    assert cfg.pipeline_mode == "adaptive_1p5"
    assert cfg.model_name == "uzhi-ocr-luma-3.1"
    assert cfg.vllm_url == "http://127.0.0.1:8096/v1"
    args = build_parser().parse_args(["parse", "sample.pdf"])
    assert args.command == "parse"


def test_single_pass_parse_and_serve(tmp_path: Path) -> None:
    img = Image.new("RGB", (128, 128), (255, 255, 255))
    img_path = tmp_path / "page.png"
    img.save(img_path)

    # Default strict_runtime_deps=True refuses to silently run adaptive_1p5 without sidecar/pdflatex
    strict_client = UzhiOCRLumaClient(
        UzhiOCRLumaConfig(),
        call_vlm_override=lambda _img, _prompt: "# Report\n\n<table><tr><td>100</td></tr></table>",
    )
    with pytest.raises(RuntimeError, match="preflight FAILED"):
        strict_client.parse_file(img_path)

    client = UzhiOCRLumaClient(
        UzhiOCRLumaConfig(strict_runtime_deps=False),
        call_vlm_override=lambda _img, _prompt: "# Report\n\n<table><tr><td>100</td></tr></table>",
    )
    res = client.parse_file(img_path)
    assert res["num_pages"] == 1
    assert res["pipeline_mode"] == "adaptive_1p5"
    assert "# Report" in res["md_content"]

    # Explicit internal fallback mode remains supported cleanly
    res_1p = client.parse_file(img_path, pipeline_mode="pure_1pass")
    assert res_1p["pipeline_mode"] == "pure_1pass"
    assert "# Report" in res_1p["md_content"]

    app = create_app(client)
    with TestClient(app) as tc:
        health = tc.get("/health").json()
        assert health["status"] == "ok"
        assert health["model"] == "uzhi-ocr-luma-3.1"
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        resp = tc.post("/parse", files={"file": ("page.png", buf.getvalue(), "image/png")})
        assert resp.status_code == 200
        assert "# Report" in resp.json()["md_content"]


def test_concurrent_pdfium_rendering_thread_safe(tmp_path: Path) -> None:
    """Verify multi-threaded PDF rasterization is serialized cleanly via PDFIUM_RENDER_LOCK."""
    import importlib.util
    from concurrent.futures import ThreadPoolExecutor

    from uzhi_ocr_luma.client import load_document_images

    pdf_path = tmp_path / "sample.pdf"
    Image.new("RGB", (200, 150), (240, 245, 255)).save(pdf_path, format="PDF", resolution=72.0)
    raw_pdf = pdf_path.read_bytes()

    dp_script = Path(__file__).resolve().parents[1] / "scripts" / "eval_dp_bench.py"
    spec = importlib.util.spec_from_file_location("eval_dp_bench_testmod", dp_script)
    assert spec is not None and spec.loader is not None
    dp_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dp_mod)

    def _worker(idx: int) -> tuple[int, int]:
        if idx % 2 == 0:
            imgs = load_document_images(raw_pdf, is_pdf=True, dpi=150)
            assert len(imgs) == 1
            return imgs[0].size
        im, size_200 = dp_mod._render_first_page_with_200dpi_size(pdf_path, dpi=150)
        assert size_200[0] > 0 and size_200[1] > 0
        return im.size

    with ThreadPoolExecutor(max_workers=8) as pool:
        sizes = list(pool.map(_worker, range(32)))

    assert len(sizes) == 32
    assert all(w > 0 and h > 0 for w, h in sizes)

