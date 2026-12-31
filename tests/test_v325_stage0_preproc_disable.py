"""Unit and zero-pixel-mutation guarantee tests for v3.2.5 Stage-0 pre-processing controls."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
from PIL import Image

from uzhi_ocr_luma import UzhiOCRLumaClient, UzhiOCRLumaConfig, __version__
from uzhi_ocr_luma.adaptive_hybrid_1p5 import AdaptiveHybrid1p5Engine, AdaptiveHybridConfig
from uzhi_ocr_luma.pp_doclayout_v4 import LayoutPageResult, PPDocLayoutV4Block
from uzhi_ocr_luma.uvdoc_dewarp import (
    gated_flat_field_illumination,
    is_digital_clean,
    optical_deskew_image,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script(name: str) -> Any:
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_test_v325_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_tilted_shadowed_doc() -> Image.Image:
    """Create a realistic camera-captured tilted + unevenly lit non-digital-clean document page."""
    h, w = 900, 700
    rng = np.random.default_rng(42)
    # Uneven dark illumination gradient + realistic camera sensor grain (non-digital-clean)
    x = np.linspace(95.0, 215.0, w, dtype=np.float32)[None, :]
    y = np.linspace(110.0, 195.0, h, dtype=np.float32)[:, None]
    bg = 0.6 * x + 0.4 * y
    base = np.stack([bg, bg - 6.0, bg - 14.0], axis=-1)
    grain = rng.normal(0.0, 4.5, size=(h, w, 3)).astype(np.float32)
    canvas = np.clip(base + grain, 0, 255).astype(np.uint8)

    # Draw dense horizontal dark text-like bars, then rotate by +6 degrees so optical_deskew triggers
    lines_layer = np.full((h, w), 255, dtype=np.uint8)
    for row_y in range(120, 780, 32):
        cv2.rectangle(lines_layer, (90, row_y), (610, row_y + 10), 20, -1)
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 6.0, 1.0)
    rot_mask = cv2.warpAffine(lines_layer, M, (w, h), borderValue=255)
    dark_ink = rot_mask < 128
    canvas[dark_ink] = np.clip(25 + rng.normal(0.0, 3.0, size=(int(dark_ink.sum()), 3)), 0, 255).astype(np.uint8)
    return Image.fromarray(canvas, mode="RGB")


def test_version_and_stage0_config_env_and_readiness(monkeypatch: Any) -> None:
    assert __version__ == "3.2.5"

    monkeypatch.delenv("UZHI_OCR_LUMA_ENABLE_OPTICAL_DESKEW", raising=False)
    monkeypatch.delenv("UZHI_OCR_LUMA_ENABLE_FLAT_FIELD_SHADOW_RESTORE", raising=False)
    cfg = UzhiOCRLumaConfig()
    assert cfg.enable_optical_deskew is None
    assert cfg.enable_flat_field_shadow_restore is None
    assert cfg.effective_optical_deskew() is True
    assert cfg.effective_flat_field_shadow_restore() is True

    # Pure 1-pass disables both
    assert cfg.effective_optical_deskew(pipeline_mode="pure_1pass") is False
    assert cfg.effective_flat_field_shadow_restore(pipeline_mode="pure_1pass") is False

    # Layout sidecar OFF disables optical_deskew (not executed in 1-stage branch)
    cfg_nosidecar = UzhiOCRLumaConfig(enable_layout_sidecar=False)
    assert cfg_nosidecar.effective_optical_deskew() is False
    assert cfg_nosidecar.effective_flat_field_shadow_restore() is False

    # Env vars explicitly disable both
    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_OPTICAL_DESKEW", "0")
    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_FLAT_FIELD_SHADOW_RESTORE", "0")
    cfg_env = UzhiOCRLumaConfig()
    assert cfg_env.enable_optical_deskew is False
    assert cfg_env.enable_flat_field_shadow_restore is False
    assert cfg_env.effective_optical_deskew() is False
    assert cfg_env.effective_flat_field_shadow_restore() is False

    # Client runtime_readiness explicitly reports ALL Stage-0 components OFF
    # Non-vacuous check with enable_layout_sidecar=True (where deskew/flat_field default to ON)
    monkeypatch.delenv("UZHI_OCR_LUMA_ENABLE_OPTICAL_DESKEW", raising=False)
    monkeypatch.delenv("UZHI_OCR_LUMA_ENABLE_FLAT_FIELD_SHADOW_RESTORE", raising=False)
    rd_default = UzhiOCRLumaClient(UzhiOCRLumaConfig(enable_layout_sidecar=True)).runtime_readiness()
    assert rd_default["optical_deskew_active"] is True
    assert rd_default["flat_field_active"] is True
    assert rd_default["stage0_preproc_active"] is True
    assert "deskew=ON" in rd_default["status_line"]
    assert "flat_field=ON" in rd_default["status_line"]

    client_5off = UzhiOCRLumaClient(
        UzhiOCRLumaConfig(
            enable_layout_sidecar=True,
            enable_uvdoc_dewarp=False,
            enable_uzhi_physrect=False,
            enable_optical_deskew=False,
            enable_flat_field_shadow_restore=False,
            enable_export_canonicalization=False,
        )
    )
    rd = client_5off.runtime_readiness()
    assert rd["uzhi_physrect_active"] is False
    assert rd["uvdoc_active"] is False
    assert rd["optical_deskew_active"] is False
    assert rd["flat_field_active"] is False
    assert rd["stage0_preproc_active"] is False
    assert rd["export_canonicalization"] is False
    for token in ("physrect=OFF", "uvdoc=OFF", "deskew=OFF", "flat_field=OFF", "export_canon=OFF"):
        assert token in rd["status_line"], f"missing {token!r} in {rd['status_line']!r}"

    # P1-1 parity: pure_1pass MUST report uzhi_physrect_active=False & stage0_preproc_active=False
    rd_1p = UzhiOCRLumaClient(UzhiOCRLumaConfig(pipeline_mode="pure_1pass")).runtime_readiness()
    assert rd_1p["uzhi_physrect_active"] is False
    assert rd_1p["uvdoc_active"] is False
    assert rd_1p["optical_deskew_active"] is False
    assert rd_1p["flat_field_active"] is False
    assert rd_1p["stage0_preproc_active"] is False
    assert "physrect=OFF" in rd_1p["status_line"]

    # Parity across LoRA and production_1p5 + sidecar=False
    cfg_lora = UzhiOCRLumaConfig(table_crop_lora_name="specialist_tbl")
    assert cfg_lora.effective_optical_deskew() is False
    assert cfg_lora.effective_flat_field_shadow_restore() is False
    # production_1p5 explicitly sets enable_zero_lora_v150_weapons=True, so Stage-0B flat-field
    # runs in the enable_layout_sidecar=False branch (adaptive_hybrid_1p5.py:6566) while deskew does not
    cfg_prod_nosidecar = UzhiOCRLumaConfig(serve_profile="production_1p5", enable_layout_sidecar=False)
    assert cfg_prod_nosidecar.effective_optical_deskew() is False
    assert cfg_prod_nosidecar.effective_flat_field_shadow_restore() is True
    cfg_prod_nosidecar_off = UzhiOCRLumaConfig(
        serve_profile="production_1p5",
        enable_layout_sidecar=False,
        enable_flat_field_shadow_restore=False,
    )
    assert cfg_prod_nosidecar_off.effective_flat_field_shadow_restore() is False
    cfg_uvdoc_nosidecar = UzhiOCRLumaConfig(enable_layout_sidecar=False, enable_uvdoc_dewarp=True)
    assert cfg_uvdoc_nosidecar.effective_optical_deskew() is False
    assert cfg_uvdoc_nosidecar.effective_flat_field_shadow_restore() is True


def test_true_5off_guarantees_bit_exact_raw_pixels_for_layout_and_vlm() -> None:
    raw_img = _make_tilted_shadowed_doc()
    raw_arr = np.asarray(raw_img, dtype=np.uint8)

    # Confirm the synthetic image genuinely triggers BOTH Stage-0A and Stage-0B when enabled
    assert is_digital_clean(raw_arr) is False
    _, deskew_would_fire, _ = optical_deskew_image(raw_img)
    _, ff_would_fire, _ = gated_flat_field_illumination(raw_img, is_formula_dense=False)
    assert deskew_would_fire is True and ff_would_fire is True, (
        f"synthetic test page must trigger both Stage-0A & Stage-0B (got deskew={deskew_would_fire}, ff={ff_would_fire})"
    )

    class _RecordingDetector:
        def __init__(self) -> None:
            self.seen_arrays: list[np.ndarray] = []

        def detect(self, image: Image.Image, conf_threshold: float = 0.25) -> LayoutPageResult:
            self.seen_arrays.append(np.asarray(image, dtype=np.uint8).copy())
            return LayoutPageResult(
                blocks=[
                    PPDocLayoutV4Block(
                        category="text",
                        bbox=(50.0, 50.0, 600.0, 750.0),
                        confidence=0.95,
                        label="text",
                    )
                ],
                image_width=image.width,
                image_height=image.height,
            )

    for parallel_flag in (True, False):
        detector = _RecordingDetector()
        seen_vlm_arrays: list[np.ndarray] = []

        async def _fake_vlm(
            img: Image.Image,
            prompt: str,
            max_tokens: int,
            *,
            _sink: list[np.ndarray] = seen_vlm_arrays,
        ) -> str:
            _sink.append(np.asarray(img, dtype=np.uint8).copy())
            return "Hello world clean text paragraph with enough characters to skip retries."

        eng = AdaptiveHybrid1p5Engine(
            _fake_vlm,
            layout_detector=detector,
            config=AdaptiveHybridConfig(
                enable_layout_sidecar=True,
                enable_uvdoc_dewarp=False,
                enable_optical_deskew=False,
                enable_flat_field_shadow_restore=False,
                enable_yellowed_paper_enhance=False,
                enable_export_canonicalization=False,
                enable_p6_lowres_upscale=False,
                parallel_stage1_layout=parallel_flag,
                max_input_pixels=2_000_000,
            ),
        )
        res = asyncio.run(eng.process_page(raw_img))
        assert len(detector.seen_arrays) == 1
        assert len(seen_vlm_arrays) >= 1
        assert np.array_equal(detector.seen_arrays[0], raw_arr), (
            f"layout received modified pixels (parallel={parallel_flag})"
        )
        assert np.array_equal(seen_vlm_arrays[0], raw_arr), (
            f"Stage-1 VLM received modified pixels (parallel={parallel_flag})"
        )
        stage0_pillars = [
            ev.get("pillar") for ev in res.events if str(ev.get("pillar", "")).startswith(("stage0", "cielab_"))
        ]
        assert stage0_pillars == [], f"unexpected Stage-0 events: {stage0_pillars}"

    # Also verify enable_layout_sidecar=False path skips Stage-0B flat-field
    seen_1stage: list[np.ndarray] = []

    async def _fake_vlm_1s(img: Image.Image, prompt: str, max_tokens: int) -> str:
        seen_1stage.append(np.asarray(img, dtype=np.uint8).copy())
        return "Hello world clean text paragraph."

    eng_1s = AdaptiveHybrid1p5Engine(
        _fake_vlm_1s,
        layout_detector=None,
        config=AdaptiveHybridConfig(
            enable_layout_sidecar=False,
            enable_uvdoc_dewarp=False,
            enable_optical_deskew=False,
            enable_flat_field_shadow_restore=False,
            enable_export_canonicalization=False,
            max_input_pixels=2_000_000,
        ),
    )
    res_1s = asyncio.run(eng_1s.process_page(raw_img))
    assert len(seen_1stage) == 1
    assert np.array_equal(seen_1stage[0], raw_arr)
    assert not any(str(ev.get("pillar", "")).startswith("stage0") for ev in res_1s.events)


def test_eval_omnidocbench_and_eval_real5_disable_stage0_preproc(tmp_path: Path, monkeypatch: Any, capsys: Any) -> None:
    eval_odb = _load_script("eval_omnidocbench")
    # Master switch --disable-stage0-preproc must override --enable-uvdoc-dewarp and --enable-uzhi-physrect
    args = eval_odb.build_parser().parse_args(
        [
            "--images",
            str(tmp_path),
            "--output",
            str(tmp_path / "out"),
            "--enable-uvdoc-dewarp",
            "--uvdoc-onnx",
            "/fake/uvdoc.onnx",
            "--enable-uzhi-physrect",
            "--disable-stage0-preproc",
            "--disable-export-canon",
        ]
    )
    cfg = eval_odb.resolve_eval_config(args)
    assert cfg.enable_uvdoc_dewarp is False
    assert cfg.uvdoc_onnx_path == ""
    assert cfg.enable_uzhi_physrect is False
    assert cfg.enable_optical_deskew is False
    assert cfg.enable_flat_field_shadow_restore is False
    assert cfg.enable_export_canonicalization is False
    assert cfg.effective_optical_deskew() is False
    assert cfg.effective_flat_field_shadow_restore() is False

    wcmd = eval_odb._build_worker_cmd(
        args,
        names_txt=tmp_path / "names.txt",
        summary_out=tmp_path / "s.json",
        vllm_url="http://127.0.0.1:8000/v1",
    )
    assert "--disable-stage0-preproc" in wcmd
    assert "--disable-export-canon" in wcmd
    assert "--enable-uvdoc-dewarp" not in wcmd
    assert "--enable-uzhi-physrect" not in wcmd

    # Granular flags without master switch
    args_gran = eval_odb.build_parser().parse_args(
        [
            "--images",
            str(tmp_path),
            "--output",
            str(tmp_path / "out2"),
            "--disable-optical-deskew",
            "--disable-flat-field",
        ]
    )
    cfg_gran = eval_odb.resolve_eval_config(args_gran)
    assert cfg_gran.enable_optical_deskew is False
    assert cfg_gran.enable_flat_field_shadow_restore is False
    wcmd_gran = eval_odb._build_worker_cmd(
        args_gran,
        names_txt=tmp_path / "names.txt",
        summary_out=tmp_path / "s2.json",
        vllm_url="http://127.0.0.1:8000/v1",
    )
    assert "--disable-optical-deskew" in wcmd_gran
    assert "--disable-flat-field" in wcmd_gran

    # eval_real5: forwards --disable-stage0-preproc cleanly and emits ZERO misleading WARNING on stderr
    eval_r5 = _load_script("eval_real5")
    ds_root = tmp_path / "real5"
    (ds_root / "Scanning").mkdir(parents=True)
    (ds_root / "Scanning" / "p1.png").write_bytes(b"fake")
    out_dir = tmp_path / "r5_out"
    seen_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], check: bool = False) -> SimpleNamespace:
        seen_cmds.append(list(cmd))
        sc_out = Path(cmd[cmd.index("--output") + 1])
        sc_out.mkdir(parents=True, exist_ok=True)
        (sc_out / "eval_summary.json").write_text(json.dumps({"written": 1, "errors": {}}), encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(eval_r5.subprocess, "run", _fake_run)
    rc = eval_r5.main(
        [
            "--dataset-root",
            str(ds_root),
            "--output",
            str(out_dir),
            "--scenarios",
            "Scanning",
            "--disable-stage0-preproc",
            "--disable-export-canon",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "Real5 Eval WARNING" not in captured.err
    assert "deskew=OFF flat_field=OFF export_canon=OFF" in captured.out
    assert len(seen_cmds) == 1
    assert "--disable-stage0-preproc" in seen_cmds[0]
    assert "--disable-export-canon" in seen_cmds[0]
    assert "--uzhi-physrect-profile" not in seen_cmds[0]
    summary = json.loads((out_dir / "real5_eval_summary.json").read_text(encoding="utf-8"))
    assert summary["uvdoc_enabled"] is False
    assert summary["uzhi_physrect"] is False
    assert summary["optical_deskew"] is False
    assert summary["flat_field_shadow_restore"] is False
    assert summary["stage0_preproc"] is False
    assert summary["export_canonicalization"] is False

    # P1-2: eval_real5 in pure_1pass MUST report all Stage-0 flags False
    out_1p = tmp_path / "r5_out_1p"
    rc_1p = eval_r5.main(
        [
            "--dataset-root",
            str(ds_root),
            "--output",
            str(out_1p),
            "--scenarios",
            "Scanning",
            "--pipeline-mode",
            "pure_1pass",
        ]
    )
    assert rc_1p == 0
    s_1p = json.loads((out_1p / "real5_eval_summary.json").read_text(encoding="utf-8"))
    assert s_1p["uzhi_physrect"] is False
    assert s_1p["uvdoc_enabled"] is False
    assert s_1p["optical_deskew"] is False
    assert s_1p["flat_field_shadow_restore"] is False
    assert s_1p["stage0_preproc"] is False

    # P1-2: eval_real5 respects UZHI_OCR_LUMA_* env vars in banner & summary
    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_OPTICAL_DESKEW", "0")
    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_FLAT_FIELD_SHADOW_RESTORE", "0")
    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_UZHI_PHYSRECT", "0")
    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_LAYOUT_SIDECAR", "0")
    out_env = tmp_path / "r5_out_env"
    rc_env = eval_r5.main(
        [
            "--dataset-root",
            str(ds_root),
            "--output",
            str(out_env),
            "--scenarios",
            "Scanning",
        ]
    )
    assert rc_env == 0
    s_env = json.loads((out_env / "real5_eval_summary.json").read_text(encoding="utf-8"))
    assert s_env["uzhi_physrect"] is False
    assert s_env["optical_deskew"] is False
    assert s_env["flat_field_shadow_restore"] is False
    assert s_env["stage0_preproc"] is False

    # P2-2: _stage0_summary_flags falls back accurately when readiness is empty
    cfg_on = UzhiOCRLumaConfig(pipeline_mode="adaptive_1p5", enable_uzhi_physrect=True, enable_optical_deskew=True)
    fb_on = eval_odb._stage0_summary_flags(cfg_on, {})
    assert fb_on["uzhi_physrect"] is True
    assert fb_on["stage0_preproc"] is True
    cfg_1p = UzhiOCRLumaConfig(pipeline_mode="pure_1pass", enable_uzhi_physrect=True)
    fb_1p = eval_odb._stage0_summary_flags(cfg_1p, {})
    assert fb_1p["uzhi_physrect"] is False
    assert fb_1p["stage0_preproc"] is False


def test_eval_real5_standalone_uninstalled_import() -> None:
    """Round-2 P1: standalone execution with empty PYTHONPATH works from an uninstalled checkout."""
    import os
    import subprocess
    import sys

    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc_help = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "eval_real5.py"), "--help"],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_help.returncode == 0, proc_help.stderr
    assert "--disable-stage0-preproc" in proc_help.stdout


def test_cli_and_client_level_stage0_disable_wiring(tmp_path: Path, monkeypatch: Any) -> None:
    from uzhi_ocr_luma.cli import build_config_from_args, build_parser

    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_OPTICAL_DESKEW", "1")
    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_FLAT_FIELD_SHADOW_RESTORE", "1")
    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_UZHI_PHYSRECT", "1")
    monkeypatch.setenv("UZHI_OCR_LUMA_ENABLE_PURE_1PASS_RED_SEAL_PREPROCESS", "1")

    img_path = tmp_path / "dummy.png"
    img_path.write_bytes(b"fake")
    args = build_parser().parse_args(
        [
            "parse",
            str(img_path),
            "--enable-uvdoc-dewarp",
            "--uvdoc-onnx",
            "/fake/uvdoc.onnx",
            "--disable-stage0-preproc",
        ]
    )
    cfg = build_config_from_args(args)
    assert cfg.enable_uvdoc_dewarp is False
    assert cfg.uvdoc_onnx_path == ""
    assert cfg.enable_uzhi_physrect is False
    assert cfg.enable_optical_deskew is False
    assert cfg.enable_flat_field_shadow_restore is False
    assert cfg.enable_pure_1pass_red_seal_preprocess is False

    # Client-level E2E: UzhiOCRLumaClient._parse_page_adaptive_1p5_async skips physrect & Stage-0A/0B
    raw_img = _make_tilted_shadowed_doc()
    raw_arr = np.asarray(raw_img, dtype=np.uint8)
    seen_layout: list[np.ndarray] = []
    seen_vlm: list[np.ndarray] = []

    class _ClientRecordingDetector:
        def detect(self, image: Image.Image, conf_threshold: float = 0.25) -> LayoutPageResult:
            seen_layout.append(np.asarray(image, dtype=np.uint8).copy())
            return LayoutPageResult(
                blocks=[
                    PPDocLayoutV4Block(
                        category="text",
                        bbox=(50.0, 50.0, 600.0, 750.0),
                        confidence=0.95,
                        label="text",
                    )
                ],
                image_width=image.width,
                image_height=image.height,
            )

    client_cfg = UzhiOCRLumaConfig(
        pipeline_mode="adaptive_1p5",
        enable_layout_sidecar=True,
        enable_uvdoc_dewarp=False,
        enable_uzhi_physrect=False,
        enable_optical_deskew=False,
        enable_flat_field_shadow_restore=False,
        enable_export_canonicalization=False,
        strict_runtime_deps=False,
    )
    client = UzhiOCRLumaClient(
        client_cfg,
        layout_detector_override=_ClientRecordingDetector(),
        call_vlm_override=lambda img, _prompt: (
            seen_vlm.append(np.asarray(img, dtype=np.uint8).copy())
            or "Client-level clean text output with sufficient length."
        ),
    )
    md, meta, _lay, _ms = asyncio.run(
        client._parse_page_adaptive_1p5_async(None, asyncio.Semaphore(1), raw_img, "Parse.")
    )
    assert "Client-level clean text output" in md
    assert len(seen_layout) == 1 and np.array_equal(seen_layout[0], raw_arr)
    assert len(seen_vlm) >= 1 and np.array_equal(seen_vlm[0], raw_arr)
    assert not any(
        str(ev.get("pillar", "")).startswith(("stage0", "cielab_"))
        for ev in (meta.get("events") or [])
    )
