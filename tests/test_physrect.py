"""
Comprehensive Unit & Mathematical Guarantee Test Suite for uzhi_physrect.

Covers:
  - Zero-UVDoc / Zero-neural / Zero-GPU static import audit
  - Clean digital & dark-background slide zero-harm bit-exact guarantee
  - Stage 1: Bezel/quad homography, projective rectification, layout_boxes containment, text-clipping guard
  - Stage 2: Fine optical deskew (+/- angles, sign accuracy < 0.35 deg, micro-tilt gate)
  - Stage 3: Differential-geometry curved page unwarping (parabolic arch RMS reduction, det(J) > 0.5 proof)
  - Stage 4A: Rolling-ball Retinex shadow normalization (luma_safe vs zero_cpu profiles, highlight protection)
  - Stage 4B: Periodic screen moire detection & zero-blur suppression (axis-exclusion text safety)
  - API contracts: rectify_for_luma, rectify_for_zero, PhysRectifier, rectify_pil, grayscale, thread safety
  - Optional env-gated Real5 + ODB-Clean live spot checks (`UZHI_ODB_IMAGES_DIR`, `UZHI_REAL5_SAMPLE_DIR`)
"""

from __future__ import annotations

import ast
import concurrent.futures
import os

import cv2
import numpy as np
import pytest
from PIL import Image

from uzhi_ocr_luma.physrect import (
    PhysRectifier,
    RectificationConfig,
    _eval_displacement_grid,
    measure_skew_angle,
    rectify_document,
    rectify_for_luma,
    rectify_for_zero,
)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Synthetic Physical Document Generators (Deterministic)
# ---------------------------------------------------------------------------

def make_synthetic_doc(
    w: int = 900,
    h: int = 1200,
    bg_val: int = 255,
    fg_val: int = 20,
    n_lines: int = 26,
    add_table: bool = True,
) -> np.ndarray:
    """Create a crisp synthetic document page with horizontal text lines & optional table grid."""
    img = np.full((h, w, 3), bg_val, dtype=np.uint8)
    col = (fg_val, fg_val, fg_val)
    y_start = int(h * 0.09)
    y_step = int((h * 0.80) / max(1, n_lines))
    sample_lines = [
        "Differential Geometry of Developable Ruled Document Surfaces",
        "Gaussian curvature K = k1 * k2 = 0 preserves intrinsic arc length.",
        "Projective homography H in PGL(3) rectifies planar perspective tilt.",
        "Zero external neural weights; pure CPU classical CV & signal processing.",
    ]
    for i in range(n_lines):
        y = y_start + i * y_step
        txt = sample_lines[i % len(sample_lines)]
        cv2.putText(img, txt, (int(w * 0.09), y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2, cv2.LINE_AA)
    if add_table:
        ty0, ty1 = int(h * 0.58), int(h * 0.86)
        tx0, tx1 = int(w * 0.10), int(w * 0.90)
        cv2.rectangle(img, (tx0, ty0), (tx1, ty1), col, 2)
        for r in range(1, 5):
            yy = ty0 + r * (ty1 - ty0) // 5
            cv2.line(img, (tx0, yy), (tx1, yy), col, 1)
        for c in range(1, 4):
            xx = tx0 + c * (tx1 - tx0) // 4
            cv2.line(img, (xx, ty0), (xx, ty1), col, 1)
    return img


def add_camera_sensor_noise(img: np.ndarray, sigma: float = 3.2, seed: int = 42) -> np.ndarray:
    """Simulate realistic physical smartphone sensor noise & slight exposure paper grayness."""
    rng = np.random.default_rng(seed)
    f = img.astype(np.float32) * 0.84 + 8.0
    noise = rng.normal(0.0, sigma, size=f.shape).astype(np.float32)
    return np.clip(f + noise, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. Static Hard-Constraint Audit (Zero UVDoc / Zero Neural / Zero GPU)
# ---------------------------------------------------------------------------

def test_zero_uvdoc_zero_neural_static_audit() -> None:
    src_path = os.path.join(os.path.dirname(THIS_DIR), "src", "uzhi_ocr_luma", "physrect.py")
    with open(src_path, "r", encoding="utf-8") as f:
        code = f.read()
    tree = ast.parse(code)
    banned_modules = {"torch", "torchvision", "onnx", "onnxruntime", "paddle", "paddleocr", "tensorflow", "uvdoc", "cupy", "triton"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0].lower()
                assert root not in banned_modules, f"Forbidden import detected: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0].lower()
            assert root not in banned_modules, f"Forbidden import-from detected: {node.module}"


# ---------------------------------------------------------------------------
# 2. Clean Digital & Dark-Slide Zero-Harm Guarantees
# ---------------------------------------------------------------------------

def test_clean_digital_page_bit_exact_zero_harm() -> None:
    doc = make_synthetic_doc(w=1000, h=1400, bg_val=255, fg_val=15)
    out, rc = rectify_for_luma(doc)
    assert rc.is_clean_digital is True
    assert rc.any_triggered is False
    assert np.array_equal(out, doc), "Clean digital page must be returned bit-identically untouched!"
    for name, st in rc.stages.items():
        assert st.triggered is False, f"Stage {name} falsely triggered on clean digital page!"


def test_dark_background_ppt_slide_zero_harm() -> None:
    # Dark navy/black slide with bright white/yellow text (like ODB PPT traps!)
    slide = make_synthetic_doc(w=1200, h=900, bg_val=12, fg_val=245, n_lines=14, add_table=False)
    slide[:, :, 0] = np.clip(slide[:, :, 0].astype(np.int32) + 25, 0, 255).astype(np.uint8)
    out, rc = rectify_for_luma(slide)
    assert rc.any_triggered is False
    assert np.array_equal(out, slide)


# ---------------------------------------------------------------------------
# 3. Stage 1: Screen-Bezel Quad Homography + Layout Boxes + Clipping Guard
# ---------------------------------------------------------------------------

def test_bezel_quad_homography_and_layout_boxes_containment() -> None:
    doc = make_synthetic_doc(w=820, h=1100, bg_val=238, fg_val=20)
    # Place inside a dark monitor bezel (1400 x 1800) with perspective trapezoid warp
    W, H = 1400, 1800
    src_pts = np.array([[0, 0], [819, 0], [819, 1099], [0, 1099]], dtype=np.float32)
    dst_pts = np.array([[290, 260], [1120, 290], [1170, 1500], [240, 1480]], dtype=np.float32)
    H_warp = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(doc, H_warp, (W, H), borderMode=cv2.BORDER_CONSTANT, borderValue=(18, 18, 18))
    rng = np.random.default_rng(7)
    noisy = np.clip(warped.astype(np.float32) + rng.normal(0.0, 2.8, warped.shape), 0, 255).astype(np.uint8)

    # Standalone (no layout boxes)
    out, rc = rectify_for_luma(noisy)
    assert rc.stages["quad_homography"].triggered is True
    assert rc.content_area_gain > 1.5, f"Expected substantial bezel trim, got {rc.content_area_gain}"
    assert out.shape[0] < H and out.shape[1] < W

    # With caller-provided layout_boxes extending slightly outside page -> must never clip layout boxes
    layout_boxes = [[230, 250, 1180, 1510]]
    out_lb, rc_lb = rectify_for_luma(noisy, layout_boxes=layout_boxes)
    assert rc_lb.stages["quad_homography"].triggered is True
    assert out_lb.shape[0] >= 900 and out_lb.shape[1] >= 700


def test_quad_clipping_guard_rejects_exterior_text() -> None:
    # Bright central box surrounded by dark region that STILL CONTAINS sharp white text!
    W, H = 1200, 1600
    img = np.full((H, W, 3), 24, dtype=np.uint8)
    cv2.rectangle(img, (260, 320), (940, 1260), (220, 220, 220), -1)
    for k in range(10):
        cv2.putText(img, "Interior content text line", (310, 420 + k * 75), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (25, 25, 25), 2)
    # Dense bright slide text strictly in the halo around the box (MUST NOT BE CLIPPED!)
    for y in (130, 185, 240, 1370, 1425, 1480):
        cv2.putText(img, "IMPORTANT HEADER & FOOTER OUTSIDE BOX", (150, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (240, 240, 240), 3)
    rng = np.random.default_rng(13)
    noisy = np.clip(img.astype(np.float32) + rng.normal(0.0, 2.5, img.shape), 0, 255).astype(np.uint8)

    _, rc = rectify_for_luma(noisy)
    assert rc.stages["quad_homography"].triggered is False, "Quad must be rejected when crisp text lies outside!"


# ---------------------------------------------------------------------------
# 4. Stage 2: Fine Optical Deskew (+/- Angles, Exact Sign, Micro-Tilt Gate)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("true_skew_deg", [7.5, -11.3, 2.4])
def test_fine_optical_deskew_accuracy_and_sign(true_skew_deg: float) -> None:
    doc = make_synthetic_doc(w=1000, h=1400, bg_val=250, fg_val=15, n_lines=28, add_table=False)
    h, w = doc.shape[:2]
    # Rotate document by -true_skew_deg in OpenCV so lines slope down-right when true_skew_deg > 0
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), -true_skew_deg, 1.0)
    skewed = cv2.warpAffine(doc, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(250, 250, 250))

    cfg = RectificationConfig(enable_quad_homography=False, enable_unwarp=False, enable_illumination=False, enable_moire=False)
    out, rc = rectify_document(skewed, config=cfg)
    assert rc.stages["deskew"].triggered is True
    assert abs(rc.skew_angle_deg - true_skew_deg) <= 0.45, f"Expected ~{true_skew_deg}, got {rc.skew_angle_deg}"
    # Verify residual skew on rectified output is < 0.35 deg
    g_out = cv2.cvtColor(cv2.resize(out, (384, int(384 * out.shape[0] / out.shape[1]))), cv2.COLOR_BGR2GRAY)
    res = abs(measure_skew_angle(g_out, compute_cc_if_ge=999.0)["angle_deg"])
    assert res <= 0.35, f"Residual skew too high: {res:.2f} deg"


def test_deskew_ignores_micro_tilt() -> None:
    doc = make_synthetic_doc(w=1000, h=1400, bg_val=250, fg_val=15, n_lines=24, add_table=False)
    h, w = doc.shape[:2]
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), -0.25, 1.0)
    tiny = cv2.warpAffine(doc, M, (w, h), borderValue=(250, 250, 250))
    _, rc = rectify_for_luma(tiny)
    assert rc.stages["deskew"].triggered is False


# ---------------------------------------------------------------------------
# 5. Stage 3: Zero-UVDoc Differential-Geometry Curved Page Unwarping
# ---------------------------------------------------------------------------

def test_differential_geometry_curved_page_unwarp() -> None:
    doc = make_synthetic_doc(w=1000, h=1350, bg_val=240, fg_val=20, n_lines=26, add_table=True)
    h, w = doc.shape[:2]
    # Apply physical cylindrical arch warp: y_src = y - A * (2*x/W - 1)^2 so lines bow downward in center!
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    xi = 2.0 * (xx / float(w - 1)) - 1.0
    arch_amp = 42.0
    # Backward map from flat doc -> curved photo:
    map_x = xx
    map_y = np.clip(yy - arch_amp * (1.0 - xi * xi), 0, h - 1)
    curved = cv2.remap(doc, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(240, 240, 240))
    curved = add_camera_sensor_noise(curved, sigma=3.0, seed=19)

    cfg = RectificationConfig(enable_quad_homography=False, enable_deskew=False, enable_illumination=False, enable_moire=False)
    out, rc = rectify_document(curved, config=cfg)
    st = rc.stages["unwarp"]
    assert st.triggered is True, f"Unwarp failed to trigger on strong cylindrical arch! reason={st.reason}, before={st.metrics_before}"
    assert rc.warp_jacobian_min >= 0.52, f"Jacobian violated lower bound: {rc.warp_jacobian_min}"
    assert rc.warp_jacobian_max <= 2.15, f"Jacobian violated upper bound: {rc.warp_jacobian_max}"
    assert st.metrics_before["fit_r2"] >= 0.65
    assert st.metrics_after["raw_rms_px"] < st.metrics_before["raw_rms_px"] * 0.55
    assert out.shape == curved.shape


def test_jacobian_diffeomorphism_detects_folding() -> None:
    # Extreme cubic displacement producing fold (det J < 0)
    bad_coef = np.zeros(12, dtype=np.float64)
    bad_coef[1] = 2.5  # strong T_1(xi)*T_1(eta) -> large dV/dy causing inversion
    _, _, j_min, _ = _eval_displacement_grid(bad_coef, None, grid_n=33, w=640, h=800)
    assert j_min < 0.5, f"Expected folding Jacobian < 0.5, got {j_min}"


# ---------------------------------------------------------------------------
# 6. Stage 4A: Rolling-Ball Retinex Illumination Normalization
# ---------------------------------------------------------------------------

def test_retinex_shadow_normalization_and_profiles() -> None:
    doc = make_synthetic_doc(w=900, h=1200, bg_val=235, fg_val=20, n_lines=22, add_table=False)
    h, w = doc.shape[:2]
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h), np.linspace(0.0, 1.0, w), indexing="ij")
    # Heavy diagonal physical cast shadow (shading varies 0.35 -> 0.98)
    shadow = (0.35 + 0.63 * np.clip(0.6 * xx + 0.5 * yy, 0.0, 1.0)).astype(np.float32)
    rng = np.random.default_rng(101)
    shadowed = np.clip(doc.astype(np.float32) * shadow[:, :, None] + rng.normal(0.0, 2.5, doc.shape), 0, 255).astype(np.uint8)

    out_luma, rc_luma = rectify_for_luma(shadowed, enable_quad_homography=False, enable_deskew=False, enable_unwarp=False, enable_moire=False)
    out_zero, rc_zero = rectify_for_zero(shadowed, enable_quad_homography=False, enable_deskew=False, enable_unwarp=False, enable_moire=False)

    assert rc_luma.stages["illumination"].triggered is True
    assert rc_zero.stages["illumination"].triggered is True
    assert rc_luma.stages["illumination"].metrics_after["bg_L_std"] < rc_luma.stages["illumination"].metrics_before["bg_L_std"] * 0.55
    # zero_cpu profile should yield flatter, higher-contrast background than luma_safe
    assert rc_zero.stages["illumination"].metrics_after["bg_L_std"] <= rc_luma.stages["illumination"].metrics_after["bg_L_std"] + 1.0
    assert rc_zero.stages["illumination"].metrics_after["bg_L_median"] >= rc_luma.stages["illumination"].metrics_after["bg_L_median"]
    # Highlight protection: no clipped 255 saturation spikes from rolloff LUT
    assert out_luma.max() <= 253 and out_zero.max() <= 253


# ---------------------------------------------------------------------------
# 7. Stage 4B: Periodic Screen Moire Attenuation
# ---------------------------------------------------------------------------

def test_periodic_moire_detection_and_attenuation() -> None:
    doc = make_synthetic_doc(w=1024, h=1024, bg_val=230, fg_val=25, n_lines=20, add_table=True)
    noisy = add_camera_sensor_noise(doc, sigma=4.5, seed=23)
    h, w = noisy.shape[:2]
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    # Inject strong diagonal RGB subpixel rainbow moire waves (off-axis frequencies!)
    wave1 = np.sin(2.0 * np.pi * (xx / 16.0 + yy / 14.0))
    wave2 = np.cos(2.0 * np.pi * (xx / 15.0 - yy / 17.0))
    corrupted = noisy.astype(np.float32)
    corrupted[:, :, 0] += 22.0 * wave1          # B channel rainbow wave
    corrupted[:, :, 1] -= 14.0 * wave2          # G channel wave
    corrupted[:, :, 2] -= 22.0 * wave1          # R channel opposite phase -> strong chroma moire!
    corrupted = np.clip(corrupted, 0, 255).astype(np.uint8)

    cfg = RectificationConfig(enable_quad_homography=False, enable_deskew=False, enable_unwarp=False, enable_illumination=False)
    out, rc = rectify_document(corrupted, config=cfg)
    st = rc.stages["moire"]
    assert st.triggered is True, f"Moire failed to trigger! reason={st.reason}, before={st.metrics_before}"
    assert st.metrics_after["peak_energy_chroma"] < st.metrics_before["peak_energy_chroma"] * 0.50
    assert out.shape == corrupted.shape


def test_moire_does_not_false_trigger_on_regular_table_grid() -> None:
    # Dense horizontal + vertical rulings WITHOUT diagonal screen moire
    doc = make_synthetic_doc(w=1024, h=1024, bg_val=235, fg_val=25, n_lines=24, add_table=True)
    noisy = add_camera_sensor_noise(doc, sigma=2.0, seed=5)
    cfg = RectificationConfig(enable_quad_homography=False, enable_deskew=False, enable_unwarp=False, enable_illumination=False)
    _, rc = rectify_document(noisy, config=cfg)
    assert rc.stages["moire"].triggered is False


# ---------------------------------------------------------------------------
# 8. API Contracts, Grayscale, PIL Facade & Thread Safety
# ---------------------------------------------------------------------------

def test_api_contracts_grayscale_pil_and_thread_safety() -> None:
    # Invalid inputs
    with pytest.raises(ValueError):
        rectify_document(np.array([], dtype=np.uint8))

    # Grayscale input returns grayscale output
    gray_doc = cv2.cvtColor(make_synthetic_doc(w=800, h=1000), cv2.COLOR_BGR2GRAY)
    out_g, rc_g = rectify_for_luma(gray_doc)
    assert out_g.ndim == 2 and out_g.shape == gray_doc.shape and rc_g.any_triggered is False

    # PIL facade
    rectifier = PhysRectifier(profile="luma_safe")
    pil_in = Image.fromarray(cv2.cvtColor(make_synthetic_doc(w=700, h=900), cv2.COLOR_BGR2RGB))
    pil_out, rc_pil = rectifier.rectify_pil(pil_in)
    assert isinstance(pil_out, Image.Image) and rc_pil.any_triggered is False

    # Thread safety across concurrent workers (exercises threading.local() _WS)
    doc = make_synthetic_doc(w=900, h=1200)
    h, w = doc.shape[:2]
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), -6.5, 1.0)
    skewed = add_camera_sensor_noise(cv2.warpAffine(doc, M, (w, h), borderValue=(240, 240, 240)))

    def worker(_: int):
        out_t, rc_t = rectifier(skewed)
        return out_t.shape, rc_t.stages["deskew"].triggered, round(rc_t.skew_angle_deg, 1)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(worker, range(8)))
    assert all(r[1] is True for r in results)
    assert len(set(results)) == 1, f"Non-deterministic threaded outputs: {results}"


# ---------------------------------------------------------------------------
# 9. Optional Env-Gated Real5 & ODB-Clean Spot Checks
# ---------------------------------------------------------------------------

def test_live_odb_clean_zero_false_triggers_sample() -> None:
    odb_dir = os.environ.get("UZHI_ODB_IMAGES_DIR", "").strip()
    if not odb_dir or not os.path.isdir(odb_dir):
        pytest.skip("UZHI_ODB_IMAGES_DIR not set or not mounted")
    files = sorted(os.path.join(odb_dir, f) for f in os.listdir(odb_dir) if f.lower().endswith((".png", ".jpg", ".jpeg")))[:20]
    false_trigs = []
    for p in files:
        im = cv2.imread(p)
        _, rc = rectify_for_luma(im)
        if rc.any_triggered:
            false_trigs.append((os.path.basename(p), [k for k, v in rc.stages.items() if v.triggered]))
    assert len(false_trigs) == 0, f"Unexpected false triggers on clean ODB sample: {false_trigs}"


def test_live_real5_smoke_all_five_scenarios() -> None:
    base = os.environ.get("UZHI_REAL5_SAMPLE_DIR", "").strip()
    if not base or not os.path.isdir(base):
        pytest.skip("UZHI_REAL5_SAMPLE_DIR not set or not mounted")
    scenarios = [
        "Real5-OmniDocBench-Scanning",
        "Real5-OmniDocBench-Skew",
        "Real5-OmniDocBench-Illumination",
        "Real5-OmniDocBench-Warping",
        "Real5-OmniDocBench-Screen-Photography",
    ]
    for sc in scenarios:
        d = os.path.join(base, sc)
        p = sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith((".png", ".jpg", ".jpeg")))[0]
        im = cv2.imread(p)
        out, rc = rectify_for_luma(im)
        assert out is not None and out.ndim == 3 and out.dtype == np.uint8
        assert rc.warp_jacobian_min >= 0.50
