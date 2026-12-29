"""Unit tests for Tier-2a BF16 async PDFium/resize offload, lossless PNG / opt-in JPEG IPC, and persistent httpx pooling."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import threading
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from uzhi_ocr_luma import UzhiOCRLumaClient, UzhiOCRLumaConfig
from uzhi_ocr_luma.client import _image_to_data_url, _prepare_image_data_url, _to_rgb
from uzhi_ocr_luma.serve import create_app


def test_ipc_image_format_config_env_and_direct_post_init_clamping(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("UZHI_OCR_LUMA_IPC_IMAGE_FORMAT", raising=False)
    monkeypatch.delenv("UZHI_OCR_LUMA_IPC_JPEG_QUALITY", raising=False)
    cfg = UzhiOCRLumaConfig()
    assert cfg.ipc_image_format == "png"
    assert cfg.ipc_jpeg_quality == 92

    # Direct constructor kwargs MUST normalize format and clamp quality in __post_init__
    direct_jpeg = UzhiOCRLumaConfig(ipc_image_format=" JPEG ", ipc_jpeg_quality=105)
    assert direct_jpeg.ipc_image_format == "jpeg"
    assert direct_jpeg.ipc_jpeg_quality == 98

    direct_jpg = UzhiOCRLumaConfig(ipc_image_format="jpg", ipc_jpeg_quality=88)
    assert direct_jpg.ipc_image_format == "jpeg"
    assert direct_jpg.ipc_jpeg_quality == 88

    # Invalid format MUST fail-safe to lossless "png" (not lossy JPEG)
    direct_bad = UzhiOCRLumaConfig(ipc_image_format="webp", ipc_jpeg_quality=10)
    assert direct_bad.ipc_image_format == "png"
    assert direct_bad.ipc_jpeg_quality == 70

    # Env vars also pass through __post_init__ normalization & clamping
    monkeypatch.setenv("UZHI_OCR_LUMA_IPC_IMAGE_FORMAT", "JPEG")
    monkeypatch.setenv("UZHI_OCR_LUMA_IPC_JPEG_QUALITY", "105")
    cfg_env = UzhiOCRLumaConfig()
    assert cfg_env.ipc_image_format == "jpeg"
    assert cfg_env.ipc_jpeg_quality == 98

    monkeypatch.setenv("UZHI_OCR_LUMA_IPC_IMAGE_FORMAT", "PNG")
    monkeypatch.setenv("UZHI_OCR_LUMA_IPC_JPEG_QUALITY", "40")
    cfg_png = UzhiOCRLumaConfig()
    assert cfg_png.ipc_image_format == "png"
    assert cfg_png.ipc_jpeg_quality == 70


def test_image_to_data_url_lossless_png_default_optin_jpeg_and_white_compositing() -> None:
    rgba = Image.new("RGBA", (64, 48), (12, 34, 56, 128))
    # Default IPC encoding is lossless white-composited RGB PNG
    png_url = _image_to_data_url(rgba)
    assert png_url.startswith("data:image/png;base64,")
    decoded_png = Image.open(io.BytesIO(base64.b64decode(png_url.split(",", 1)[1])))
    assert decoded_png.format == "PNG"
    assert decoded_png.mode == "RGB"
    assert decoded_png.size == (64, 48)
    assert decoded_png.getpixel((0, 0)) == (133, 144, 155)

    # Empty/whitespace/unknown image_format values fail-safe to lossless PNG; LA/CMYK convert cleanly
    for bad_fmt in ("", "   ", "webp"):
        assert _image_to_data_url(rgba, image_format=bad_fmt).startswith("data:image/png;base64,")
    for mode_img in (Image.new("LA", (16, 16), (0, 0)), Image.new("CMYK", (16, 16), (0, 0, 0, 0))):
        mode_url = _image_to_data_url(mode_img)
        assert mode_url.startswith("data:image/png;base64,")
        mode_dec = Image.open(io.BytesIO(base64.b64decode(mode_url.split(",", 1)[1])))
        assert mode_dec.mode == "RGB"
        assert mode_dec.getpixel((0, 0)) == (255, 255, 255)

    # Recurrence sentinel: crisp high-contrast B&W text/table strokes MUST survive default IPC pixel-exact
    crisp = Image.new("RGB", (64, 32), (255, 255, 255))
    for x in range(4, 60, 4):
        for y in range(4, 28):
            crisp.putpixel((x, y), (0, 0, 0))
    crisp_url = _prepare_image_data_url(crisp, False, 2048)
    assert crisp_url.startswith("data:image/png;base64,")
    crisp_decoded = Image.open(io.BytesIO(base64.b64decode(crisp_url.split(",", 1)[1])))
    assert crisp_decoded.format == "PNG"
    assert crisp_decoded.mode == "RGB"
    assert crisp_decoded.size == crisp.size
    assert crisp_decoded.tobytes() == crisp.tobytes()

    # Opt-in JPEG encoding remains supported (both "jpeg" and "jpg")
    jpeg_url = _image_to_data_url(rgba, image_format="jpeg")
    assert jpeg_url.startswith("data:image/jpeg;base64,")
    decoded = Image.open(io.BytesIO(base64.b64decode(jpeg_url.split(",", 1)[1])))
    assert decoded.format == "JPEG"
    assert decoded.size == (64, 48)
    assert _image_to_data_url(rgba, image_format="jpg").startswith("data:image/jpeg;base64,")

    resized_url = _prepare_image_data_url(Image.new("RGB", (3000, 1500), (255, 255, 255)), True, 2048)
    assert resized_url.startswith("data:image/png;base64,")
    resized_im = Image.open(io.BytesIO(base64.b64decode(resized_url.split(",", 1)[1])))
    assert resized_im.size == (2048, 1024)

    # Transparent palette "P" image (with transparency index) MUST composite onto white, NOT black!
    pal = Image.new("P", (16, 16), 0)
    pal.putpalette([0, 0, 0, 20, 40, 60] + [0] * (254 * 3))
    pal.info["transparency"] = 0
    pal_rgb = _to_rgb(pal)
    assert pal_rgb.mode == "RGB"
    assert pal_rgb.getpixel((0, 0)) == (255, 255, 255)

    # Transparent "PA" image MUST also composite onto white, NOT black!
    pa = Image.new("PA", (16, 16), (0, 0))
    pa_rgb = _to_rgb(pa)
    assert pa_rgb.mode == "RGB"
    assert pa_rgb.getpixel((0, 0)) == (255, 255, 255)


@pytest.mark.asyncio
async def test_parse_bytes_and_encode_run_off_event_loop_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    main_tid = threading.get_ident()
    observed_load_tids: list[int] = []
    observed_encode_tids: list[int] = []
    seen_urls: list[str] = []

    import uzhi_ocr_luma.client as client_mod

    orig_load = client_mod.load_document_images
    orig_prep = client_mod._prepare_image_data_url

    def _spy_load(raw_bytes: bytes, *, is_pdf: bool, dpi: int = 200) -> list[Image.Image]:
        observed_load_tids.append(threading.get_ident())
        return orig_load(raw_bytes, is_pdf=is_pdf, dpi=dpi)

    def _spy_prep(image: Image.Image, resize_long_edge: bool, max_image_edge: int, **kw: Any) -> str:
        observed_encode_tids.append(threading.get_ident())
        return orig_prep(image, resize_long_edge, max_image_edge, **kw)

    monkeypatch.setattr(client_mod, "load_document_images", _spy_load)
    monkeypatch.setattr(client_mod, "_prepare_image_data_url", _spy_prep)

    def _vllm_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode())
        seen_urls.append(body["messages"][0]["content"][0]["image_url"]["url"])
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            content=json.dumps({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}).encode(),
        )

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (240, 240, 240)).save(buf, format="PNG")
    cfg = UzhiOCRLumaConfig(vllm_url="http://mock-vllm/v1", pipeline_mode="pure_1pass", strict_runtime_deps=False)
    async with UzhiOCRLumaClient(cfg) as client:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_vllm_handler)) as mock_http:
            res = await client.parse_bytes_async("sample.png", buf.getvalue(), http_client=mock_http)
    assert res["md_content"] == "ok"
    assert observed_load_tids and all(tid != main_tid for tid in observed_load_tids)
    assert observed_encode_tids and all(tid != main_tid for tid in observed_encode_tids)
    assert seen_urls and seen_urls[0].startswith("data:image/png;base64,")

    # Explicit opt-in JPEG IPC still sends data:image/jpeg;base64, over the wire
    seen_jpeg_urls: list[str] = []

    def _vllm_jpeg_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode())
        seen_jpeg_urls.append(body["messages"][0]["content"][0]["image_url"]["url"])
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            content=json.dumps({"choices": [{"message": {"content": "ok_jpeg"}, "finish_reason": "stop"}]}).encode(),
        )

    cfg_jpeg = UzhiOCRLumaConfig(
        vllm_url="http://mock-vllm/v1",
        pipeline_mode="pure_1pass",
        ipc_image_format="jpeg",
        strict_runtime_deps=False,
    )
    async with UzhiOCRLumaClient(cfg_jpeg) as jpeg_client:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_vllm_jpeg_handler)) as mock_http:
            res_jpeg = await jpeg_client.parse_bytes_async("sample.png", buf.getvalue(), http_client=mock_http)
    assert res_jpeg["md_content"] == "ok_jpeg"
    assert seen_jpeg_urls and seen_jpeg_urls[0].startswith("data:image/jpeg;base64,")


@pytest.mark.asyncio
async def test_managed_shared_http_reused_and_cross_loop_aclose_never_orphans(monkeypatch: pytest.MonkeyPatch) -> None:
    created_clients: list[httpx.AsyncClient] = []

    def _vllm_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            content=json.dumps({"choices": [{"message": {"content": "pooled"}, "finish_reason": "stop"}]}).encode(),
        )

    cfg = UzhiOCRLumaConfig(vllm_url="http://mock-vllm/v1", pipeline_mode="pure_1pass", strict_runtime_deps=False)
    img = Image.new("RGB", (32, 32), (255, 255, 255))

    async with UzhiOCRLumaClient(cfg) as client:
        def _build_mock_client() -> httpx.AsyncClient:
            c = httpx.AsyncClient(transport=httpx.MockTransport(_vllm_handler))
            created_clients.append(c)
            return c

        monkeypatch.setattr(client, "_build_http_client", _build_mock_client)
        r1 = await client.parse_images_async([img])
        assert r1["md_content"] == "pooled"
        assert len(created_clients) == 1
        shared_ref = client._shared_http
        assert shared_ref is created_clients[0] and shared_ref.is_closed is False

        # Cross-thread / different live event loop calling aclose() MUST NOT clear or orphan Loop A's live client!
        other_err: list[BaseException] = []

        def _call_aclose_on_loop_b() -> None:
            try:
                asyncio.run(client.aclose())
            except BaseException as exc:  # noqa: BLE001
                other_err.append(exc)

        t = threading.Thread(target=_call_aclose_on_loop_b)
        t.start()
        t.join(timeout=5.0)
        assert other_err == []
        assert client._shared_http is shared_ref
        assert shared_ref.is_closed is False

        # Subsequent call on Loop A STILL reuses the exact same pooled client!
        r2 = await client.parse_images_async([img])
        assert r2["md_content"] == "pooled"
        assert len(created_clients) == 1

    # Exiting Loop A's managed context cleanly closes and releases Loop A's client!
    assert created_clients[0].is_closed is True
    assert client._shared_http is None


def test_unmanaged_one_shot_closes_ephemeral_and_override_allocates_zero_clients(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    created: list[httpx.AsyncClient] = []

    def _vllm_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            content=json.dumps({"choices": [{"message": {"content": "ephemeral"}, "finish_reason": "stop"}]}).encode(),
        )

    cfg = UzhiOCRLumaConfig(vllm_url="http://mock-vllm/v1", pipeline_mode="pure_1pass", strict_runtime_deps=False)
    client = UzhiOCRLumaClient(cfg)

    def _build_mock_client() -> httpx.AsyncClient:
        c = httpx.AsyncClient(transport=httpx.MockTransport(_vllm_handler))
        created.append(c)
        return c

    monkeypatch.setattr(client, "_build_http_client", _build_mock_client)
    img = Image.new("RGB", (32, 32), (255, 255, 255))

    # 1. One-shot unmanaged asyncio.run(client.parse_images_async(...)) MUST close its ephemeral client cleanly!
    res = asyncio.run(client.parse_images_async([img]))
    assert res["md_content"] == "ephemeral"
    assert len(created) == 1 and created[0].is_closed is True
    assert client._shared_http is None

    # 2. Sync parse_file also uses ephemeral closed clients without leaking _shared_http
    img_path = tmp_path / "tiny.png"
    img.save(img_path)
    r_file = client.parse_file(img_path)
    assert r_file["md_content"] == "ephemeral"
    assert len(created) == 2 and all(c.is_closed for c in created)
    assert client._shared_http is None

    # 3. call_vlm_override allocates ZERO httpx.AsyncClient (both unmanaged and managed)!
    override_created: list[httpx.AsyncClient] = []
    ov_client = UzhiOCRLumaClient(cfg, call_vlm_override=lambda _im, _p: "override_ok")
    monkeypatch.setattr(
        ov_client,
        "_build_http_client",
        lambda: override_created.append(httpx.AsyncClient()) or override_created[-1],  # type: ignore[func-returns-value]
    )

    async def _run_override_cases() -> None:
        r_unm = await ov_client.parse_images_async([img])
        assert r_unm["md_content"] == "override_ok"
        async with ov_client:
            r_man = await ov_client.parse_images_async([img])
            assert r_man["md_content"] == "override_ok"

    asyncio.run(_run_override_cases())
    assert override_created == []
    assert ov_client._shared_http is None


def test_serve_lifespan_manages_shared_http_pool_and_closes_on_shutdown() -> None:
    closed_flag = {"called": False}
    cfg = UzhiOCRLumaConfig(pipeline_mode="pure_1pass", strict_runtime_deps=False, enable_startup_warmup=False)
    client = UzhiOCRLumaClient(cfg, call_vlm_override=lambda _im, _p: "ok")
    orig_aclose = client.aclose

    async def _spy_aclose() -> None:
        closed_flag["called"] = True
        await orig_aclose()

    client.aclose = _spy_aclose  # type: ignore[method-assign]
    app = create_app(client)
    with TestClient(app) as tc:
        assert tc.get("/health").status_code == 200
        assert client._shared_http_managed is True
        assert closed_flag["called"] is False
    assert client._shared_http_managed is False
    assert closed_flag["called"] is True
