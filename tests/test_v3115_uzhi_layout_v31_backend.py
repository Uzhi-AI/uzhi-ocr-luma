"""Unit tests for v3.1.15 first-class Uzhi-Layout v3.1 backend support and package version SSOT."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from uzhi_ocr_luma import (
    AdaptiveHybridConfig,
    UzhiLayoutV1Detector,
    UzhiLayoutV31Detector,
    UzhiOCRLumaClient,
    UzhiOCRLumaConfig,
    __version__,
    create_layout_detector,
    is_uzhi_layout_backend,
    normalize_layout_backend,
    resolve_default_uzhi_layout_onnx,
)
from uzhi_ocr_luma.cli import build_config_from_args, build_parser
from uzhi_ocr_luma.pp_doclayout_v4 import PPDocLayoutV4Detector
from uzhi_ocr_luma.uzhi_layout_v1 import (
    DEFAULT_UZHI_LAYOUT_V1_ONNX,
    HTTPUzhiLayoutV1Client,
)


def test_v3115_version_ssot_matches_pyproject() -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"), flags=re.M)
    assert m is not None
    assert m.group(1) == __version__ == "3.4.0"


def test_uzhi_layout_v31_aliases_and_normalization() -> None:
    for alias in (
        "uzhi_layout_v31",
        "uzhi-layout-v3.1",
        "uzhi_layout_v3.1",
        "uzhi_v31",
        "uzhi-v3.1",
        "uzhi_layout_v31_perclass_int8",
        "uzhi_layout_v31_pcsafe_v2_int8",
    ):
        assert normalize_layout_backend(alias) == "uzhi_layout_v31"
        assert is_uzhi_layout_backend(alias) is True

    for v1_alias in ("uzhi_layout_v1", "uzhi_layout", "uzhi-layout", "uzhi", "uzhi_v04", "self"):
        assert normalize_layout_backend(v1_alias) == "uzhi_layout_v1"
        assert is_uzhi_layout_backend(v1_alias) is True

    for pp_alias in ("pp_doclayout_v4", "pp-doclayout-v4", "ppdocv4", "pp_v4"):
        assert normalize_layout_backend(pp_alias) == "pp_doclayout_v4"
        assert is_uzhi_layout_backend(pp_alias) is False

    cfg = UzhiOCRLumaConfig(layout_backend="uzhi-layout-v3.1")
    assert cfg.layout_backend == "uzhi_layout_v31"

    cfg_pcsafe = UzhiOCRLumaConfig(layout_backend="uzhi_layout_v31_pcsafe_v2_int8")
    assert cfg_pcsafe.layout_backend == "uzhi_layout_v31"
    assert cfg_pcsafe.uzhi_layout_v31_variant == "pcsafe_v2_int8"


def test_default_model_lookup_prefers_v31_before_v1_and_respects_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("UZHI_LAYOUT_V31_ONNX", raising=False)
    monkeypatch.delenv("UZHI_LAYOUT_V1_ONNX", raising=False)
    monkeypatch.delenv("UZHI_LAYOUT_V31_VARIANT", raising=False)

    # 1. Empty dir -> returns None (zero false lookup when no weights are installed)
    assert resolve_default_uzhi_layout_onnx(search_dirs=[tmp_path]) is None

    # 2. Only v1 present -> resolves v1 cleanly (100% backward-compatible)
    v1_file = tmp_path / "uzhi_layout_v04.onnx"
    v1_file.write_bytes(b"v1")
    assert resolve_default_uzhi_layout_onnx(search_dirs=[tmp_path]) == v1_file

    # 3. Both v1 and v3.1 perclass_int8 present -> prefers v3.1 before v1
    v31_pc = tmp_path / "uzhi_layout_v31_perclass_int8.onnx"
    v31_pc.write_bytes(b"v31-perclass")
    assert resolve_default_uzhi_layout_onnx(search_dirs=[tmp_path]) == v31_pc

    # 4. Both perclass_int8 and pcsafe_v2_int8 present -> variant selects exact winner
    v31_pcsafe = tmp_path / "uzhi_layout_v31_pcsafe_v2_int8.onnx"
    v31_pcsafe.write_bytes(b"v31-pcsafe")
    assert resolve_default_uzhi_layout_onnx(variant="perclass_int8", search_dirs=[tmp_path]) == v31_pc
    assert resolve_default_uzhi_layout_onnx(variant="pcsafe_v2_int8", search_dirs=[tmp_path]) == v31_pcsafe
    assert (
        resolve_default_uzhi_layout_onnx(backend="uzhi_layout_v31_pcsafe_v2_int8", search_dirs=[tmp_path])
        == v31_pcsafe
    )


def test_create_layout_detector_v31_and_backward_compat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("UZHI_LAYOUT_V31_ONNX", raising=False)
    monkeypatch.delenv("UZHI_LAYOUT_V1_ONNX", raising=False)

    # Explicit v3.1 alias with explicit ONNX path returns UzhiLayoutV31Detector (subclass of UzhiLayoutV1Detector)
    v31_onnx = tmp_path / "uzhi_layout_v31_comp_wiseft_p4_refv3_960_calv6_knee_perclass_int8.onnx"
    det_v31 = create_layout_detector(backend="uzhi-layout-v3.1", onnx_path=v31_onnx)
    assert isinstance(det_v31, UzhiLayoutV31Detector)
    assert isinstance(det_v31, UzhiLayoutV1Detector)
    assert det_v31.onnx_path == v31_onnx
    assert det_v31.img_size == 960

    # Auto-lookup picks v3.1 before v1 when present in search_dirs
    v1_onnx = tmp_path / "uzhi_layout_v04.onnx"
    v1_onnx.write_bytes(b"v1")
    v31_onnx.write_bytes(b"v31")
    det_auto = create_layout_detector(backend="uzhi_layout_v1", search_dirs=[tmp_path])
    assert isinstance(det_auto, UzhiLayoutV31Detector)
    assert det_auto.onnx_path == v31_onnx

    # When v3.1 is absent, default backend preserves exact v1 fallback
    v31_onnx.unlink()
    det_fb = create_layout_detector(backend="uzhi_layout_v1", search_dirs=[tmp_path])
    assert type(det_fb) is UzhiLayoutV1Detector
    assert det_fb.onnx_path == v1_onnx

    # When neither file exists on disk, default uzhi_layout_v1 keeps DEFAULT_UZHI_LAYOUT_V1_ONNX
    v1_onnx.unlink()
    det_none = create_layout_detector(backend="uzhi_layout_v1", search_dirs=[tmp_path])
    assert type(det_none) is UzhiLayoutV1Detector
    assert det_none.onnx_path == DEFAULT_UZHI_LAYOUT_V1_ONNX

    # HTTP endpoint works with v3.1 alias
    http_det = create_layout_detector(backend="uzhi-layout-v3.1", endpoint_url="http://127.0.0.1:42198/detect")
    assert isinstance(http_det, HTTPUzhiLayoutV1Client)


def test_client_and_cli_v31_resolution_and_backward_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("UZHI_LAYOUT_V31_ONNX", raising=False)
    monkeypatch.delenv("UZHI_LAYOUT_V1_ONNX", raising=False)

    v31_file = tmp_path / "uzhi_layout_v31_pcsafe_v2_int8.onnx"
    v1_file = tmp_path / "uzhi_layout_v04.onnx"
    v31_file.write_bytes(b"v31")
    v1_file.write_bytes(b"v1")

    # 1. Explicit CLI flags populate config cleanly
    args = build_parser().parse_args(
        [
            "parse",
            str(tmp_path),
            "--layout-backend",
            "uzhi-layout-v3.1",
            "--uzhi-layout-v31-onnx",
            str(v31_file),
            "--uzhi-layout-v31-variant",
            "pcsafe_v2_int8",
        ]
    )
    cfg = build_config_from_args(args)
    assert cfg.layout_backend == "uzhi_layout_v31"
    assert cfg.uzhi_layout_v31_onnx_path == str(v31_file)
    assert cfg.uzhi_layout_v31_variant == "pcsafe_v2_int8"

    # 2. Client resolves explicit v3.1 ONNX to UzhiLayoutV31Detector & reports uzhi_layout_v31
    with UzhiOCRLumaClient(cfg) as client:
        det, _, resolved = client._resolve_hybrid_components()
        assert isinstance(det, UzhiLayoutV31Detector)
        assert resolved == "uzhi_layout_v31"
        assert det.onnx_path == v31_file

    # 3. Client with explicit v1 ONNX and no v3.1 ONNX stays 100% backward-compatible on uzhi_layout_v1
    cfg_v1 = UzhiOCRLumaConfig(layout_backend="uzhi_layout_v1", uzhi_layout_v1_onnx_path=str(v1_file))
    with UzhiOCRLumaClient(cfg_v1) as client_v1:
        det_v1, _, resolved_v1 = client_v1._resolve_hybrid_components()
        assert type(det_v1) is UzhiLayoutV1Detector
        assert resolved_v1 == "uzhi_layout_v1"
        assert det_v1.onnx_path == v1_file

    # 4. Client with explicit v3.1 backend and NO v3.1 ONNX gracefully falls back to explicit v1 ONNX
    cfg_fb = UzhiOCRLumaConfig(layout_backend="uzhi-layout-v3.1", uzhi_layout_v1_onnx_path=str(v1_file))
    with UzhiOCRLumaClient(cfg_fb) as client_fb:
        det_fb, _, resolved_fb = client_fb._resolve_hybrid_components()
        assert type(det_fb) is UzhiLayoutV1Detector
        assert resolved_fb == "uzhi_layout_v1"

    # 5. AdaptiveHybridConfig with uzhi_layout_v31 is recognized as Uzhi backend
    assert is_uzhi_layout_backend(AdaptiveHybridConfig(layout_backend="uzhi_layout_v31").layout_backend) is True


def test_p1_3_refiner_v4_certified_filenames_priority_and_v1_fallback_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Certified Refiner v4 filenames take top priority; v31->v1 fallback returns UzhiLayoutV1Detector."""
    monkeypatch.delenv("UZHI_LAYOUT_V31_ONNX", raising=False)
    monkeypatch.delenv("UZHI_LAYOUT_V1_ONNX", raising=False)
    monkeypatch.delenv("UZHI_LAYOUT_V31_VARIANT", raising=False)

    # 1. Create generic + supersoup + comp_wiseft + wiseft55_refv4 -> wiseft55_refv4 wins!
    f_generic = tmp_path / "uzhi_layout_v31_perclass_int8.onnx"
    f_super = tmp_path / "uzhi_layout_v31_supersoup_refv4_s1245_960_calv6_knee_perclass_int8.onnx"
    f_comp = tmp_path / "uzhi_layout_v31_comp_wiseft_p4_refv3_960_calv6_knee_perclass_int8.onnx"
    f_refv4 = tmp_path / "uzhi_layout_v31_wiseft55_refv4_s1234_960_calv6_knee_perclass_int8.onnx"
    for f in (f_generic, f_super, f_comp, f_refv4):
        f.write_bytes(b"onnx")
    assert resolve_default_uzhi_layout_onnx(search_dirs=[tmp_path]) == f_refv4
    f_refv4.unlink()
    assert resolve_default_uzhi_layout_onnx(search_dirs=[tmp_path]) == f_comp
    f_comp.unlink()
    assert resolve_default_uzhi_layout_onnx(search_dirs=[tmp_path]) == f_super
    f_super.unlink()
    assert resolve_default_uzhi_layout_onnx(search_dirs=[tmp_path]) == f_generic
    f_generic.unlink()

    # 2. Same priority order for pcsafe_v2_int8 variant
    p_generic = tmp_path / "uzhi_layout_v31_pcsafe_v2_int8.onnx"
    p_refv4 = tmp_path / "uzhi_layout_v31_wiseft55_refv4_s1234_960_calv6_knee_pcsafe_v2_int8.onnx"
    p_generic.write_bytes(b"onnx")
    p_refv4.write_bytes(b"onnx")
    assert resolve_default_uzhi_layout_onnx(variant="pcsafe_v2_int8", search_dirs=[tmp_path]) == p_refv4
    p_generic.unlink()
    p_refv4.unlink()

    # 3. create_layout_detector(backend="uzhi_layout_v31") falling back to v1 returns UzhiLayoutV1Detector (800px)
    v1_onnx = tmp_path / "uzhi_layout_v04.onnx"
    v1_onnx.write_bytes(b"v1")
    det_fb = create_layout_detector(backend="uzhi_layout_v31", search_dirs=[tmp_path])
    assert type(det_fb) is UzhiLayoutV1Detector
    assert det_fb.img_size == 800
    assert det_fb.onnx_path == v1_onnx


def test_p1_3_explicit_ppdoc_and_v1_never_hijacked_by_ambient_uzhi_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit ppdoclayout_v4_onnx_path or uzhi_layout_v1_onnx_path must never be hijacked by ambient ONNX."""
    ambient_v31 = tmp_path / "uzhi_layout_v31_wiseft55_refv4_s1234_960_calv6_knee_perclass_int8.onnx"
    ambient_v31.write_bytes(b"ambient-v31")
    monkeypatch.setenv("UZHI_LAYOUT_V31_ONNX", str(ambient_v31))

    pp_onnx = tmp_path / "ppv4.onnx"
    pp_onnx.write_bytes(b"ppv4")
    v1_onnx = tmp_path / "v04.onnx"
    v1_onnx.write_bytes(b"v1")

    # 1. Explicit ppdoclayout_v4_onnx_path with default layout_backend wins over ambient v3.1!
    cfg_pp = UzhiOCRLumaConfig(ppdoclayout_v4_onnx_path=str(pp_onnx))
    with UzhiOCRLumaClient(cfg_pp) as client_pp:
        det_pp, _, resolved_pp = client_pp._resolve_hybrid_components()
        assert isinstance(det_pp, PPDocLayoutV4Detector)
        assert resolved_pp == "pp_doclayout_v4"

    # 2. Explicit uzhi_layout_v1_onnx_path wins over explicit uzhi_layout_v31_onnx_path when backend is uzhi_layout_v1
    cfg_both = UzhiOCRLumaConfig(
        layout_backend="uzhi_layout_v1",
        uzhi_layout_v1_onnx_path=str(v1_onnx),
        uzhi_layout_v31_onnx_path=str(ambient_v31),
    )
    with UzhiOCRLumaClient(cfg_both) as client_both:
        det_b, _, resolved_b = client_both._resolve_hybrid_components()
        assert type(det_b) is UzhiLayoutV1Detector
        assert resolved_b == "uzhi_layout_v1"
        assert det_b.onnx_path == v1_onnx


def test_p2_4_model_version_error_runtime_readiness_and_cli_variant_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FileNotFoundError reports model_version, runtime_readiness normalizes backend, CLI overrides env variant."""
    with pytest.raises(FileNotFoundError, match="Uzhi-Layout-v3.1 ONNX model not found"):
        UzhiLayoutV31Detector(tmp_path / "missing_v31.onnx")._ensure_session()
    with pytest.raises(FileNotFoundError, match="Uzhi-Layout-v1 ONNX model not found"):
        UzhiLayoutV1Detector(tmp_path / "missing_v1.onnx")._ensure_session()

    # runtime_readiness normalizes alias even if _resolve_hybrid_components raises
    cfg = UzhiOCRLumaConfig(layout_backend="uzhi-layout-v3.1")
    cfg.layout_backend = "uzhi-layout-v3.1"  # simulate post-init mutation
    with UzhiOCRLumaClient(cfg) as client:
        monkeypatch.setattr(
            client,
            "_resolve_hybrid_components",
            lambda: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        info = client.runtime_readiness()
    assert info["layout_backend"] == "uzhi_layout_v31"
    assert info["sidecar_error"] == "RuntimeError: boom"

    # Explicit CLI --layout-backend uzhi_layout_v31_pcsafe_v2_int8 overrides env variant
    monkeypatch.setenv("UZHI_OCR_LUMA_UZHI_LAYOUT_V31_VARIANT", "perclass_int8")
    args = build_parser().parse_args(
        ["parse", str(tmp_path), "--layout-backend", "uzhi_layout_v31_pcsafe_v2_int8"]
    )
    cfg_cli = build_config_from_args(args)
    assert cfg_cli.layout_backend == "uzhi_layout_v31"
    assert cfg_cli.uzhi_layout_v31_variant == "pcsafe_v2_int8"
