"""Focused unit tests for Uzhi-OCR-Luma v3.1.8 latency & stability polish.

Covers both v3.1.8 findings:
1. Stage-4B ``giant_dense_fin`` skip when Bo4 confirms Stage-1's exact ``(num_rows, mode_cols)``
   grid (``reject_G1_identical_structure_churn``, multi-view same-grid consensus, or ``>=2`` views
   matching Stage-1 verbatim) or when Stage-1 lacks genuine structural collapse / severe visual
   failure (``v1_rb >= 0.48`` and ``v1_topo >= 0.45`` and ``not v1_broken`` and ``not v1_cc``),
   while preserving ``giant_dense_fin`` rescue on genuinely collapsed/broken tables
   (``v1_cc=True`` or ``v1_rb < 0.48`` without same-grid Bo4 confirmation) and keeping
   ``giant_standard`` + ``ACCEPT_V150_REDSEAL_BLUR_CELL_RECOVERY`` 100% intact.
2. ``scripts/eval_omnidocbench.py`` transient HTTP/network retry resilience (``--max-retries``
   default 3 with exponential backoff, ``retry_tracebacks.json`` audit logging, and
   ``retry_traceback_count`` / ``retry_traceback_pages`` reporting across single-process and
   multiprocess ``--workers`` runs).
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import pathlib
from typing import Any

import httpx
import pytest
from PIL import Image, ImageDraw

from uzhi_ocr_luma import (
    UzhiOCRLumaClient,
    __version__,
    run_v150_renderback_table_rescue,
)
from uzhi_ocr_luma.pp_doclayout_v4 import LayoutPageResult, PPDocLayoutV4Block


def _rect_block(
    category: str,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    confidence: float = 0.95,
    rank: int = 0,
) -> PPDocLayoutV4Block:
    return PPDocLayoutV4Block(
        category=category,
        confidence=confidence,
        polygon=[(x1, y1), (x2, y1), (x2, y2), (x1, y2)],
        reading_order_rank=rank,
    )


def _make_tall_financial_page(width: int = 1200, height: int = 1800, *, with_red_seal: bool = False) -> Image.Image:
    im = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    draw.rectangle((40, 120, width - 40, height - 180), outline=(40, 40, 40), width=2)
    for y in range(155, height - 180, 34):
        draw.line((40, y, width - 40, y), fill=(90, 90, 90), width=1)
        for x in range(60, width - 80, 180):
            draw.rectangle((x, y - 22, x + 70, y - 8), fill=(25, 25, 25))
    if with_red_seal:
        draw.ellipse((440, 520, 740, 820), outline=(215, 25, 25), width=14)
        draw.ellipse((465, 545, 715, 795), outline=(215, 25, 25), width=6)
    return im


def _build_tall_sec_div_financial_table(n_body_rows: int = 40) -> str:
    """Build a realistic 4-column financial statement table with empty-padded section divider rows."""
    rows = ["<tr><th>项目</th><th>附注</th><th>2025年3月31日</th><th>2024年12月31日</th></tr>"]
    for i in range(1, n_body_rows + 1):
        if i in (1, 14, 27):
            rows.append(f"<tr><td>资产大类{i}：</td><td></td><td></td><td></td></tr>")
        elif i <= 7:
            rows.append(f"<tr><td>空行项目{i}</td><td></td><td></td><td></td></tr>")
        else:
            rows.append(
                f"<tr><td>资产科目{i}</td><td>({i})</td><td>{i},123,456.78</td><td>{i},000,000.00</td></tr>"
            )
    return "<table>" + "".join(rows) + "</table>"


def _vm_score(
    *,
    v1_rb: float,
    cand_rb: float,
    v1_topo: float,
    delta_topo: float = 0.0,
    v1_hyb: float | None = None,
    v1_cc: bool = False,
    cand_cc: bool = False,
    span_ok: bool = True,
) -> dict[str, Any]:
    hyb = v1_hyb if v1_hyb is not None else round(0.6 * v1_rb + 0.4 * v1_topo, 4)
    return {
        "rb_available": True,
        "topo_available": True,
        "v1_rb": v1_rb,
        "cand_rb": cand_rb,
        "rb_delta": round(cand_rb - v1_rb, 4),
        "v1_topo": v1_topo,
        "delta_topo": delta_topo,
        "v1_hyb": hyb,
        "v1_col_collapse": v1_cc,
        "cand_col_collapse": cand_cc,
        "cand_span_balance_ok": span_ok,
        "v1_struct_factor": 1.0,
        "cand_struct_factor": 1.0,
    }


def _load_eval_omnidocbench_module(mod_name: str) -> Any:
    script_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "eval_omnidocbench.py"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Finding 1: Skip wasted giant_dense_fin chunks when Bo4 confirms grid health
# ---------------------------------------------------------------------------


def test_v318_version_constant() -> None:
    assert __version__ == "3.2.5"


def test_giant_dense_fin_skipped_when_bo4_confirms_identical_grid_g1_churn() -> None:
    """When Bo4 returns reject_G1_identical_structure_churn, giant_dense_fin MUST be skipped (0 chunks)."""
    page = _make_tall_financial_page(with_red_seal=False)
    v1_html = _build_tall_sec_div_financial_table(40)
    # Same (41 x 4) grid with a minor non-recovery text tweak -> Bo4 returns reject_G1_identical_structure_churn
    bo4_same_grid = v1_html.replace("资产大类1：", "资产大类1")
    layout = LayoutPageResult(
        blocks=[_rect_block("table", 40, 120, 1160, 1620, confidence=0.96, rank=0)],
        image_width=1200,
        image_height=1800,
    )

    seen_calls = 0

    async def _vlm(_im: Image.Image, _p: str, _mt: int, **_kw: Any) -> str:
        nonlocal seen_calls
        seen_calls += 1
        return bo4_same_grid

    # Even with severe v1_rb < 0.48, Bo4 confirming exact same (rows, mode_cols) skips giant_dense_fin!
    def _scorer(_crop: Image.Image, _v1: str, cands: list[str]) -> list[dict[str, Any]]:
        return [_vm_score(v1_rb=0.45, cand_rb=0.45, v1_topo=0.46) for _ in cands]

    events: list[dict[str, Any]] = []
    out_md, calls = asyncio.run(
        run_v150_renderback_table_rescue(
            page,
            v1_html,
            layout,
            _vlm,
            events,
            table_visual_scorer=_scorer,
            enable_compact_grid_recovery=False,
        )
    )
    assert calls == 4 and seen_calls == 4
    bo4_evs = [e for e in events if e.get("pillar") == "v150_renderback_bestof4_table"]
    assert len(bo4_evs) == 1
    assert bo4_evs[0]["accepted"] is False
    assert bo4_evs[0]["reason"] == "reject_G1_identical_structure_churn"
    assert not any(e.get("pillar") == "v149_giant_row_chunk" for e in events)
    assert out_md == v1_html


def test_giant_dense_fin_skipped_when_all_bo4_views_match_v1_verbatim() -> None:
    """Muxi P6 scenario: all 4 Bo4 views return identical_to_v1 (empty clusters) -> 0 giant chunk calls."""
    page = _make_tall_financial_page(with_red_seal=True)
    v1_html = _build_tall_sec_div_financial_table(41)
    layout = LayoutPageResult(
        blocks=[
            _rect_block("table", 40, 120, 1160, 1620, confidence=0.96, rank=0),
            _rect_block("seal", 440, 520, 740, 820, confidence=0.91, rank=1),
        ],
        image_width=1200,
        image_height=1800,
    )

    async def _vlm_identical(_im: Image.Image, _p: str, _mt: int, **_kw: Any) -> str:
        return v1_html

    def _scorer(_crop: Image.Image, _v1: str, cands: list[str]) -> list[dict[str, Any]]:
        return [_vm_score(v1_rb=0.46, cand_rb=0.46, v1_topo=0.47) for _ in cands]

    events: list[dict[str, Any]] = []
    out_md, calls = asyncio.run(
        run_v150_renderback_table_rescue(
            page,
            v1_html,
            layout,
            _vlm_identical,
            events,
            table_visual_scorer=_scorer,
            enable_compact_grid_recovery=False,
        )
    )
    assert calls == 4
    assert not any(e.get("pillar") == "v149_giant_row_chunk" for e in events)
    assert out_md == v1_html


def test_giant_dense_fin_skipped_when_visual_metrics_not_severely_failed() -> None:
    """When v1_rb >= 0.48 & v1_topo >= 0.45 & not broken & not collapsed, giant_dense_fin MUST NOT fire."""
    page = _make_tall_financial_page(with_red_seal=False)
    v1_html = _build_tall_sec_div_financial_table(40)
    # Different row count (rejected by Bo4), yet Stage-1 is NOT severely failed (v1_rb=0.52, v1_topo=0.46)
    bo4_diff_rows = v1_html.replace(
        "<tr><td>资产科目40</td><td>(40)</td><td>40,123,456.78</td><td>40,000,000.00</td></tr>",
        "",
    )
    layout = LayoutPageResult(
        blocks=[_rect_block("table", 40, 120, 1160, 1620, confidence=0.96, rank=0)],
        image_width=1200,
        image_height=1800,
    )

    async def _vlm(_im: Image.Image, _p: str, _mt: int, **_kw: Any) -> str:
        return bo4_diff_rows

    def _scorer(_crop: Image.Image, _v1: str, cands: list[str]) -> list[dict[str, Any]]:
        return [_vm_score(v1_rb=0.52, cand_rb=0.50, v1_topo=0.46) for _ in cands]

    events: list[dict[str, Any]] = []
    out_md, calls = asyncio.run(
        run_v150_renderback_table_rescue(
            page,
            v1_html,
            layout,
            _vlm,
            events,
            table_visual_scorer=_scorer,
            enable_compact_grid_recovery=False,
        )
    )
    assert calls == 4
    assert not any(e.get("pillar") == "v149_giant_row_chunk" for e in events)
    assert out_md == v1_html


def test_giant_dense_fin_still_rescues_collapsed_and_severe_visual_failure() -> None:
    """Genuinely collapsed (v1_cc=True) or severe visual failure (v1_rb < 0.48 without same-grid Bo4) STILL runs giant_dense_fin."""
    page = _make_tall_financial_page(with_red_seal=True)
    # Truncated 30-row Stage-1 missing row 30 (header + 29 body rows)
    header = "<tr><th>项目</th><th>附注</th><th>2025年3月31日</th><th>2024年12月31日</th></tr>"
    body_rows = [
        f"<tr><td>空行项目{i}</td><td></td><td></td><td></td></tr>"
        if i <= 5
        else f"<tr><td>资产科目{i}</td><td>({i})</td><td>{i},123,456.78</td><td>{i},000,000.00</td></tr>"
        for i in range(1, 30)
    ]
    v1_html = "<table>" + header + "".join(body_rows) + "</table>"
    bo4_dropped = "<table>" + header + "".join(body_rows[:-1]) + "</table>"
    chunk1 = "<table>" + header + "".join(body_rows[:16]) + "</table>"
    row30 = "<tr><td>资产科目30</td><td>(30)</td><td>30,123,456.78</td><td>30,000,000.00</td></tr>"
    chunk2 = "<table>" + header + "".join(body_rows[15:]) + row30 + "</table>"
    layout = LayoutPageResult(
        blocks=[
            _rect_block("table", 40, 120, 1160, 1620, confidence=0.96, rank=0),
            _rect_block("seal", 440, 520, 740, 820, confidence=0.90, rank=1),
        ],
        image_width=1200,
        image_height=1800,
    )

    # Case A: v1_cc=True (column collapse) -> EVEN if Bo4 echoes v1_html, giant_dense_fin MUST STILL run & rescue!
    calls_a = 0

    async def _vlm_case_a(_im: Image.Image, _p: str, _mt: int, **_kw: Any) -> str:
        nonlocal calls_a
        calls_a += 1
        if calls_a <= 4:
            return v1_html
        return chunk1 if calls_a == 5 else chunk2

    def _scorer_cc(_crop: Image.Image, _v1: str, cands: list[str]) -> list[dict[str, Any]]:
        return [
            _vm_score(
                v1_rb=0.50,
                cand_rb=0.88 if "资产科目30" in c else 0.49,
                v1_topo=0.46,
                delta_topo=0.30 if "资产科目30" in c else 0.0,
                v1_cc=True,
                cand_cc=("资产科目30" not in c),
            )
            for c in cands
        ]

    events_a: list[dict[str, Any]] = []
    out_a, n_a = asyncio.run(
        run_v150_renderback_table_rescue(
            page,
            v1_html,
            layout,
            _vlm_case_a,
            events_a,
            table_visual_scorer=_scorer_cc,
            enable_compact_grid_recovery=False,
        )
    )
    assert n_a >= 6
    chunk_evs_a = [e for e in events_a if e.get("pillar") == "v149_giant_row_chunk"]
    assert len(chunk_evs_a) == 1 and chunk_evs_a[0]["accepted"] is True
    assert "资产科目30" in out_a

    # Case B: v1_rb < 0.48 (severe visual failure) & Bo4 disagrees on grid -> giant_dense_fin MUST STILL run & rescue!
    calls_b = 0

    async def _vlm_case_b(_im: Image.Image, _p: str, _mt: int, **_kw: Any) -> str:
        nonlocal calls_b
        calls_b += 1
        if calls_b <= 4:
            return bo4_dropped
        return chunk1 if calls_b == 5 else chunk2

    def _scorer_low_rb(_crop: Image.Image, _v1: str, cands: list[str]) -> list[dict[str, Any]]:
        return [
            _vm_score(
                v1_rb=0.44,
                cand_rb=0.87 if "资产科目30" in c else 0.43,
                v1_topo=0.48,
                delta_topo=0.28 if "资产科目30" in c else 0.0,
                v1_cc=False,
                cand_cc=False,
            )
            for c in cands
        ]

    events_b: list[dict[str, Any]] = []
    out_b, n_b = asyncio.run(
        run_v150_renderback_table_rescue(
            page,
            v1_html,
            layout,
            _vlm_case_b,
            events_b,
            table_visual_scorer=_scorer_low_rb,
            enable_compact_grid_recovery=False,
        )
    )
    assert n_b >= 6
    chunk_evs_b = [e for e in events_b if e.get("pillar") == "v149_giant_row_chunk"]
    assert len(chunk_evs_b) == 1 and chunk_evs_b[0]["accepted"] is True
    assert "资产科目30" in out_b


# ---------------------------------------------------------------------------
# Finding 2: eval_omnidocbench.py transient retry resilience & audit logging
# ---------------------------------------------------------------------------


def test_eval_omnidocbench_transient_retry_recovers_and_audits(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient httpx.ReadTimeout errors recover cleanly within --max-retries and audit retry_traceback_count."""
    mod = _load_eval_omnidocbench_module("eval_omni_retry_recover")

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for fname in ("page_clean.png", "page_flaky.png"):
        im = Image.new("RGB", (128, 96), (255, 255, 255))
        im.save(img_dir / fname)
        im.close()

    attempts: dict[str, int] = {"page_clean.png": 0, "page_flaky.png": 0}
    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(float(delay))

    monkeypatch.setattr(mod.asyncio, "sleep", fake_sleep)

    # Identify pages by image width so the fake client can fail only page_flaky.png twice
    im_flaky = Image.new("RGB", (140, 96), (255, 255, 255))
    im_flaky.save(img_dir / "page_flaky.png")
    im_flaky.close()

    async def fake_parse_images_async(
        self: UzhiOCRLumaClient,
        images: list[Image.Image],
        **kwargs: Any,
    ) -> dict[str, Any]:
        key = "page_flaky.png" if images[0].width == 140 else "page_clean.png"
        attempts[key] += 1
        if key == "page_flaky.png" and attempts[key] <= 2:
            raise httpx.ReadTimeout(f"transient timeout on attempt {attempts[key]}")
        return {"md_content": f"# OK {key} attempt={attempts[key]}"}

    monkeypatch.setattr(UzhiOCRLumaClient, "parse_images_async", fake_parse_images_async)

    out_dir = tmp_path / "eval_out"
    rc = mod.main(
        [
            "--images",
            str(img_dir),
            "--output",
            str(out_dir),
            "--concurrency",
            "1",
            "--allow-degraded-env",
        ]
    )
    assert rc == 0
    assert attempts == {"page_clean.png": 1, "page_flaky.png": 3}
    assert sleep_delays == [1.0, 2.0]
    assert (out_dir / "predictions" / "page_clean.md").read_text(encoding="utf-8") == "# OK page_clean.png attempt=1"
    assert (out_dir / "predictions" / "page_flaky.md").read_text(encoding="utf-8") == "# OK page_flaky.png attempt=3"

    summary = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert summary["written"] == 2
    assert summary["errors"] == {}
    assert summary["max_retries"] == 3
    assert summary["retry_traceback_count"] == 3
    assert summary["retry_traceback_pages"] == ["page_flaky.png"]

    tb_log = json.loads((out_dir / "retry_tracebacks.json").read_text(encoding="utf-8"))
    assert list(tb_log.keys()) == ["page_flaky.png"]
    assert [entry["status"] for entry in tb_log["page_flaky.png"]] == ["exception", "exception", "success"]
    assert "ReadTimeout" in tb_log["page_flaky.png"][0]["exception_repr"]
    assert "Traceback" in tb_log["page_flaky.png"][0]["traceback"]


def test_eval_omnidocbench_exhausted_retries_and_multiprocess_merge(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exhausted retries report exit code 1 + whitespace fallback, and --workers merges retry audits."""
    mod = _load_eval_omnidocbench_module("eval_omni_retry_exhaust")

    img_dir = tmp_path / "imgs_fail"
    img_dir.mkdir()
    im = Image.new("RGB", (96, 96), (255, 255, 255))
    im.save(img_dir / "page_bad.png")
    im.close()

    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(float(delay))

    monkeypatch.setattr(mod.asyncio, "sleep", fake_sleep)

    async def always_fail(
        self: UzhiOCRLumaClient,
        images: list[Image.Image],
        **kwargs: Any,
    ) -> dict[str, Any]:
        raise httpx.ConnectError("upstream down")

    monkeypatch.setattr(UzhiOCRLumaClient, "parse_images_async", always_fail)

    out_dir = tmp_path / "eval_fail_out"
    rc = mod.main(
        [
            "--images",
            str(img_dir),
            "--output",
            str(out_dir),
            "--max-retries",
            "2",
            "--concurrency",
            "1",
            "--allow-degraded-env",
        ]
    )
    assert rc == 1
    assert sleep_delays == [1.0]
    assert (out_dir / "predictions" / "page_bad.md").read_text(encoding="utf-8") == "\n"
    summary = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert summary["written"] == 0
    assert summary["max_retries"] == 2
    assert summary["retry_traceback_count"] == 2
    assert summary["retry_traceback_pages"] == ["page_bad.png"]
    assert "(after 2 attempts)" in summary["errors"]["page_bad.png"]

    # Multiprocess worker forwarding & retry audit merging
    mp_imgs = tmp_path / "imgs_mp"
    mp_imgs.mkdir()
    for idx in range(2):
        im_m = Image.new("RGB", (64, 64), (255, 255, 255))
        im_m.save(mp_imgs / f"p{idx}.png")
        im_m.close()

    seen_cmds: list[list[str]] = []

    class _FakeWorker:
        def __init__(self, cmd: list[str]) -> None:
            seen_cmds.append(cmd)
            summary_path = pathlib.Path(cmd[cmd.index("--summary-out") + 1])
            tb_path = pathlib.Path(cmd[cmd.index("--retry-tracebacks-out") + 1])
            names_path = pathlib.Path(cmd[cmd.index("--names-txt") + 1])
            shard_names = [ln.strip() for ln in names_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            tb_payload = (
                {shard_names[0]: [{"attempt": 1, "status": "exception"}, {"attempt": 2, "status": "success"}]}
                if shard_names == ["p0.png"]
                else {}
            )
            tb_path.write_text(json.dumps(tb_payload), encoding="utf-8")
            summary_path.write_text(
                json.dumps(
                    {
                        "written": len(shard_names),
                        "errors": {},
                        "retry_traceback_count": sum(len(v) for v in tb_payload.values()),
                        "retry_traceback_pages": sorted(tb_payload),
                        "runtime_readiness": {"status_line": "sidecar=ACTIVE"},
                    }
                ),
                encoding="utf-8",
            )

        def wait(self) -> int:
            return 0

    monkeypatch.setattr(mod.subprocess, "Popen", lambda cmd: _FakeWorker(cmd))
    mp_out = tmp_path / "eval_mp_out"
    rc_mp = mod.main(
        [
            "--images",
            str(mp_imgs),
            "--output",
            str(mp_out),
            "--workers",
            "2",
            "--max-retries",
            "4",
            "--allow-degraded-env",
        ]
    )
    assert rc_mp == 0
    assert len(seen_cmds) == 2
    for cmd in seen_cmds:
        assert cmd[cmd.index("--max-retries") + 1] == "4"
        assert "--retry-tracebacks-out" in cmd
    mp_summary = json.loads((mp_out / "eval_summary.json").read_text(encoding="utf-8"))
    assert mp_summary["max_retries"] == 4
    assert mp_summary["retry_traceback_count"] == 2
    assert mp_summary["retry_traceback_pages"] == ["p0.png"]
    mp_tb = json.loads((mp_out / "retry_tracebacks.json").read_text(encoding="utf-8"))
    assert list(mp_tb.keys()) == ["p0.png"]


def test_giant_dense_fin_skipped_on_consensus_same_grid_non_g1_and_happy_eval_zero_retries(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Consensus same-grid cluster (n_agree >= 2, non-G1 reject) skips giant_dense_fin; clean eval logs 0 retries."""
    page = _make_tall_financial_page(with_red_seal=False)
    v1_html = _build_tall_sec_div_financial_table(40)
    # Same (41 x 4) grid, drops text in 2 cells so delta_empty_cells > 0 -> rejected with reject_G2_empty_cell_inflation
    bo4_same_grid_g2 = (
        v1_html.replace("<td>(10)</td>", "<td></td>")
        .replace("<td>(11)</td>", "<td></td>")
        .replace("<td>10,123,456.78</td>", "<td></td>")
    )
    layout = LayoutPageResult(
        blocks=[_rect_block("table", 40, 120, 1160, 1620, confidence=0.96, rank=0)],
        image_width=1200,
        image_height=1800,
    )

    async def _vlm_g2(_im: Image.Image, _p: str, _mt: int, **_kw: Any) -> str:
        return bo4_same_grid_g2

    def _scorer(_crop: Image.Image, _v1: str, cands: list[str]) -> list[dict[str, Any]]:
        return [_vm_score(v1_rb=0.45, cand_rb=0.45, v1_topo=0.44) for _ in cands]

    events: list[dict[str, Any]] = []
    out_md, calls = asyncio.run(
        run_v150_renderback_table_rescue(
            page,
            v1_html,
            layout,
            _vlm_g2,
            events,
            table_visual_scorer=_scorer,
            enable_compact_grid_recovery=False,
        )
    )
    assert calls == 4
    bo4_evs = [e for e in events if e.get("pillar") == "v150_renderback_bestof4_table"]
    assert len(bo4_evs) == 1 and bo4_evs[0]["accepted"] is False
    assert not any(e.get("pillar") == "v149_giant_row_chunk" for e in events)
    assert out_md == v1_html

    # Happy-path eval_omnidocbench.py: zero errors -> retry_traceback_count == 0 and empty retry_tracebacks.json
    mod = _load_eval_omnidocbench_module("eval_omni_happy_zero_retry")
    img_dir = tmp_path / "imgs_ok"
    img_dir.mkdir()
    im = Image.new("RGB", (96, 96), (255, 255, 255))
    im.save(img_dir / "clean.png")
    im.close()

    async def ok_parse(
        self: UzhiOCRLumaClient,
        images: list[Image.Image],
        **kwargs: Any,
    ) -> dict[str, Any]:
        return {"md_content": "# Clean"}

    monkeypatch.setattr(UzhiOCRLumaClient, "parse_images_async", ok_parse)
    out_dir = tmp_path / "eval_ok_out"
    rc = mod.main(["--images", str(img_dir), "--output", str(out_dir), "--allow-degraded-env"])
    assert rc == 0
    summary = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert summary["written"] == 1
    assert summary["errors"] == {}
    assert summary["retry_traceback_count"] == 0
    assert summary["retry_traceback_pages"] == []
    assert json.loads((out_dir / "retry_tracebacks.json").read_text(encoding="utf-8")) == {}

