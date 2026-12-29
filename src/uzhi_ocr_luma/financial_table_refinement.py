"""Async proof-guided row-band refinement, parallel dense-table stripes, and Stage-4B pre-rescue."""

from __future__ import annotations

import asyncio
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from PIL import Image, ImageFilter

from uzhi_ocr_luma.financial_table_fastpath import (
    crop_table_row_band_highres,
    detect_decimal_separator_anomalies,
    is_dom_clean,
    plan_suspect_row_bands,
    splice_refined_band_rows,
    strip_financial_wrappers,
)
from uzhi_ocr_luma.table_paradigm_prover import (
    audit_single_table_neuro_symbolic,
    parse_financial_decimal,
    parse_html_table_cells,
)
from uzhi_ocr_luma.zero_lora_v14plus_refiner import analyze_table_html_dom, normalize_table_html_p9c

_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.I | re.S)
_UNSAFE_INNER_TAG_RE = re.compile(r"<(?!/?(?:table|thead|tbody|tfoot|tr|td|th|br|sub|sup)\b)", re.I)
_TAIL_DEC2_RE = re.compile(r"[.:;](\d{2})$")
_ROW_BAND_FIN_PROMPT = (
    "Transcribe ONLY the visible table header and data rows from this high-resolution financial "
    "table strip as a single clean HTML <table>...</table>. Preserve every digit, decimal point (.), "
    "thousands comma (,), negative sign, and parentheses verbatim. Do NOT omit or invent rows."
)


@dataclass(frozen=True, slots=True)
class RowBandRefineOptions:
    vlm_fn: Callable[..., Any]
    invoke_view_fn: Callable[..., Any]
    crop_max_tokens: int
    has_red_seal: bool = False
    is_blurry: bool = False
    suppress_red_seal_fn: Callable[[Image.Image], tuple[Image.Image, Any]] | None = None
    max_bands: int = 3


@dataclass(frozen=True, slots=True)
class ParallelStripeOptions:
    vlm_fn: Callable[..., Any]
    invoke_view_fn: Callable[..., Any]
    plan_chunks_fn: Callable[..., tuple[list[Image.Image], dict[str, Any]]]
    stitch_chunks_fn: Callable[..., tuple[str | None, str]]
    eval_gate_fn: Callable[..., tuple[bool, str]]
    bleed_check_fn: Callable[..., tuple[bool, str]]
    table_visual_scorer: Callable[..., list[dict[str, Any]]]
    table_crop_prompt: str
    eff_crop_max_tokens: int
    cur_md: str = ""
    sp_text: str = ""
    min_rows: int = 48
    max_stripes: int | None = None


@dataclass(frozen=True, slots=True)
class PreRescueContext:
    image: Image.Image
    bbox: tuple[int, int, int, int]
    v1_p9c: str
    dom: Any
    tidx: int
    probe: dict[str, Any]
    v1_broken: bool
    seal_guard_active: bool
    budget_left: int | None


def _is_subsequence(small: str, big: str) -> bool:
    it = iter(big)
    return all(ch in it for ch in small)


def _is_negative_wrapper(text: str) -> bool:
    s = (text or "").strip()
    return (s.startswith("(") and s.endswith(")")) or s.startswith(("-", "−"))


def _scale_tail_compatible(old_text: str, new_text: str) -> bool:
    s_old, s_new = strip_financial_wrappers(old_text), strip_financial_wrappers(new_text)
    m_old = _TAIL_DEC2_RE.search(s_old)
    if m_old is None:
        return True
    m_new = _TAIL_DEC2_RE.search(s_new)
    if m_new is None or m_new.group(1) != m_old.group(1):
        return False
    int_old = re.sub(r"\D", "", s_old[: m_old.start()])
    int_new = re.sub(r"\D", "", s_new[: m_new.start()])
    return abs(len(int_new) - len(int_old)) <= 1


def _cell_digits_plausible(old_text: str, new_text: str) -> bool:
    """Strictly verify sign, pct, decimal scale, and exact/1-inserted-digit preservation for decimal-only fixes."""
    val_new, pct_new = parse_financial_decimal(new_text)
    if val_new is None or ("%" in old_text or "％" in old_text) != pct_new:
        return False
    if _is_negative_wrapper(old_text) != (val_new < 0):
        return False
    d_old, d_new = re.sub(r"\D", "", old_text or ""), re.sub(r"\D", "", new_text or "")
    if not d_old or not d_new or not _scale_tail_compatible(old_text, new_text):
        return False
    return d_new == d_old or (len(d_new) == len(d_old) + 1 and _is_subsequence(d_old, d_new))


def _cell_edit_allowed(old_t: str, new_t: str, *, require_digit_plausibility: bool) -> bool:
    if ("<" in new_t or ">" in new_t) or (old_t and not new_t):
        return False
    if any(ch.isdigit() for ch in old_t) and parse_financial_decimal(new_t)[0] is None:
        return False
    if require_digit_plausibility and not _cell_digits_plausible(old_t, new_t):
        return False
    return True


def _verify_cell_invariance_and_plausibility(
    v1_html: str, cand_html: str, suspect_coords: set[tuple[int, int]], *, require_digit_plausibility: bool
) -> bool:
    if _UNSAFE_INNER_TAG_RE.search(cand_html) and not _UNSAFE_INNER_TAG_RE.search(v1_html):
        return False
    try:
        r1, c1, cells1 = parse_html_table_cells(v1_html)
        r2, c2, cells2 = parse_html_table_cells(cand_html)
    except ValueError:
        return False
    if (r1, c1) != (r2, c2):
        return False
    map1 = {(c.row, c.col): c.text.strip() for c in cells1}
    map2 = {(c.row, c.col): c.text.strip() for c in cells2}
    if set(map1.keys()) != set(map2.keys()):
        return False
    for rc, old_t in map1.items():
        new_t = map2[rc]
        if old_t == new_t:
            continue
        if rc[1] == 0 or rc not in suspect_coords:
            return False
        if not _cell_edit_allowed(old_t, new_t, require_digit_plausibility=require_digit_plausibility):
            return False
    return True


def _is_band_topology_ok(dom: Any, cand_dom: Any, v1_audit: dict[str, Any], cand_audit: dict[str, Any]) -> bool:
    return bool(
        is_dom_clean(cand_dom) and cand_dom.num_rows == dom.num_rows and cand_dom.mode_cols == dom.mode_cols
        and cand_dom.nonempty_cells >= dom.nonempty_cells and bool(cand_audit.get("area_conserved"))
        and int(cand_audit.get("collapsed_multi_num_count", 0)) <= int(v1_audit.get("collapsed_multi_num_count", 0))
        and int(cand_audit.get("accounting_checked", 0)) >= int(v1_audit.get("accounting_checked", 0))
    )


def _evaluate_monotonic_row_band_gate(
    v1_p9c: str, cand_html: str, dom: Any, v1_audit: dict[str, Any], v1_anom_count: int, suspect_coords: set[tuple[int, int]]
) -> tuple[bool, bool, dict[str, Any]]:
    cand_norm = normalize_table_html_p9c(cand_html)[0]
    cand_dom, cand_audit = analyze_table_html_dom(cand_norm), audit_single_table_neuro_symbolic(cand_norm)
    cand_anoms = detect_decimal_separator_anomalies(cand_norm)
    v1_failed, cand_failed = int(v1_audit.get("accounting_failed", 0)), int(cand_audit.get("accounting_failed", 0))
    topo_ok = _is_band_topology_ok(dom, cand_dom, v1_audit, cand_audit)
    improved = (cand_failed + len(cand_anoms)) < (v1_failed + v1_anom_count) and cand_failed <= v1_failed and len(cand_anoms) <= v1_anom_count
    cells_ok = _verify_cell_invariance_and_plausibility(v1_p9c, cand_norm, suspect_coords, require_digit_plausibility=(cand_failed == v1_failed))
    accepted = bool(topo_ok and improved and cells_ok)
    reason = "ACCEPT_PROOF_GUIDED_ROW_BAND" if accepted else ("reject_topology_or_checked_drop" if not topo_ok else ("reject_cell_invariance_or_hallucination" if not cells_ok else "reject_no_proof_gain"))
    meta = {"cand_html": cand_norm, "v1_failed": v1_failed, "cand_failed": cand_failed, "v1_anomalies": v1_anom_count, "cand_anomalies": len(cand_anoms), "reason": reason}
    return accepted, bool(accepted and cand_failed == 0 and len(cand_anoms) == 0), meta


def _build_band_crop_images(
    rb_crop: Image.Image, n_rows: int, bands: list[tuple[int, int]], opts: RowBandRefineOptions
) -> tuple[list[Image.Image], Image.Image | None]:
    eval_crop, close_eval = rb_crop, None
    if opts.has_red_seal and opts.suppress_red_seal_fn is not None:
        eval_crop, _ = opts.suppress_red_seal_fn(rb_crop)
        close_eval = eval_crop if eval_crop is not rb_crop else None
    band_imgs: list[Image.Image] = []
    try:
        for b in bands:
            bim = crop_table_row_band_highres(eval_crop, n_rows, b)
            if opts.is_blurry:
                sharp = bim.filter(ImageFilter.UnsharpMask(radius=1.2, percent=135, threshold=2))
                bim.close()
                bim = sharp
            band_imgs.append(bim)
    except BaseException:
        for bim in band_imgs:
            bim.close()
        if close_eval is not None:
            close_eval.close()
        raise
    return band_imgs, close_eval


def _splice_all_band_outputs(
    v1_p9c: str, bands: list[tuple[int, int]], raw_outs: list[str], mode_cols: int, suspect_by_row: dict[int, set[int]]
) -> tuple[str, int]:
    cand_html, total_replaced = v1_p9c, 0
    for band, raw_txt in zip(bands, raw_outs, strict=True):
        if not (tbls := _TABLE_RE.findall(raw_txt or "")):
            continue
        band_tbl = normalize_table_html_p9c(max(tbls, key=len))[0]
        cand_html, rep = splice_refined_band_rows(cand_html, band_tbl, band, mode_cols, suspect_cells_by_row=suspect_by_row)
        total_replaced += rep
    return cand_html, total_replaced


async def _decode_band_crops_parallel(
    rb_crop: Image.Image, n_rows: int, bands: list[tuple[int, int]], opts: RowBandRefineOptions
) -> list[str]:
    band_imgs, close_eval = _build_band_crop_images(rb_crop, n_rows, bands, opts)
    try:
        tok = min(2048, max(768, int(opts.crop_max_tokens)))
        return list(await asyncio.gather(*(opts.invoke_view_fn(opts.vlm_fn, bim, _ROW_BAND_FIN_PROMPT, tok, temperature=0.0, top_p=1.0) for bim in band_imgs)))
    finally:
        for bim in band_imgs:
            bim.close()
        if close_eval is not None:
            close_eval.close()


def _collect_suspect_maps(
    v1_audit: dict[str, Any], v1_anoms: list[dict[str, Any]]
) -> tuple[set[tuple[int, int]], dict[int, set[int]]]:
    suspect_coords: set[tuple[int, int]] = {(int(rc[0]), int(rc[1])) for rc in v1_audit.get("suspect_cells") or []}
    suspect_coords.update((int(a["row"]), int(a["col"])) for a in v1_anoms)
    suspect_by_row: dict[int, set[int]] = {}
    for r_i, c_i in suspect_coords:
        suspect_by_row.setdefault(r_i, set()).add(c_i)
    return suspect_coords, suspect_by_row


def _can_run_row_band_dom(dom: Any, max_bands: int) -> bool:
    return bool(is_dom_clean(dom) and dom.num_rows >= 4 and dom.mode_cols >= 3 and dom.rowspan_count == 0 and max_bands > 0)


async def run_proof_guided_row_band_refinement(
    rb_crop: Image.Image, v1_p9c: str, dom: Any, tidx: int, events: list[dict[str, Any]], opts: RowBandRefineOptions
) -> tuple[str | None, int, bool]:
    """Refine accounting-failing or decimal-corrupted rows via parallel 300-DPI crops + Decimal gate."""
    if not _can_run_row_band_dom(dom, int(opts.max_bands)):
        return None, 0, False
    v1_audit, v1_anoms = audit_single_table_neuro_symbolic(v1_p9c), detect_decimal_separator_anomalies(v1_p9c)
    if int(v1_audit.get("accounting_failed", 0)) == 0 and not v1_anoms:
        return None, 0, False
    suspect_coords, suspect_by_row = _collect_suspect_maps(v1_audit, v1_anoms)
    bands = plan_suspect_row_bands(dom.num_rows, list(suspect_by_row), context_rows=1, max_bands=int(opts.max_bands))
    if not bands:
        return None, 0, False

    raw_outs = await _decode_band_crops_parallel(rb_crop, dom.num_rows, bands, opts)
    calls = len(raw_outs)
    cand_html, total_replaced = _splice_all_band_outputs(v1_p9c, bands, raw_outs, dom.mode_cols, suspect_by_row)
    if total_replaced == 0 or cand_html == v1_p9c:
        events.append({"pillar": "v321_proof_guided_row_band_refinement", "table_idx": tidx, "bands": len(bands), "replaced_rows": 0, "accepted": False, "reason": "no_matching_row_updates"})
        return None, calls, False

    accepted, fully_resolved, meta = _evaluate_monotonic_row_band_gate(v1_p9c, cand_html, dom, v1_audit, len(v1_anoms), suspect_coords)
    events.append({"pillar": "v321_proof_guided_row_band_refinement", "table_idx": tidx, "bands": len(bands), "replaced_rows": total_replaced, "v1_failed": meta["v1_failed"], "cand_failed": meta["cand_failed"], "v1_anomalies": meta["v1_anomalies"], "cand_anomalies": meta["cand_anomalies"], "accepted": accepted, "reason": meta["reason"]})
    return (meta["cand_html"] if accepted else None), calls, fully_resolved


def _check_stripe_non_regression(v1_p9c: str, stitched: str, opts: ParallelStripeOptions) -> tuple[bool, str]:
    v1_err = int(audit_single_table_neuro_symbolic(v1_p9c).get("accounting_failed", 0)) + len(detect_decimal_separator_anomalies(v1_p9c))
    st_err = int(audit_single_table_neuro_symbolic(stitched).get("accounting_failed", 0)) + len(detect_decimal_separator_anomalies(stitched))
    if st_err > v1_err:
        return False, "reject_decimal_proof_regression"
    if opts.cur_md:
        outside_prose = _TABLE_RE.sub("\n\n", opts.cur_md)
        sib_tbls = [t for t in _TABLE_RE.findall(opts.cur_md) if t != opts.sp_text] if opts.sp_text else []
        return opts.bleed_check_fn(v1_p9c, stitched, outside_prose, sibling_tables_md=sib_tbls)
    return True, "ok"


def _probe_needs_stripe_rescue(probe: dict[str, Any], v1_broken: bool) -> bool:
    return bool(v1_broken or probe.get("v1_cc") or (not probe.get("span_ok", True)) or float(probe.get("v1_rb", 1.0)) < 0.56 or float(probe.get("v1_topo", 1.0)) < 0.48)


async def _decode_stripes_parallel(chunks: list[Image.Image], opts: ParallelStripeOptions) -> tuple[list[str], int]:
    stripe_tokens = min(int(opts.eff_crop_max_tokens), 4096)
    try:
        raw_chunks = await asyncio.gather(*(opts.invoke_view_fn(opts.vlm_fn, ch_im, opts.table_crop_prompt, stripe_tokens) for ch_im in chunks))
        return [max(ts, key=len) if (ts := _TABLE_RE.findall(raw_c or "")) else "" for raw_c in raw_chunks], len(raw_chunks)
    finally:
        for ch_im in chunks:
            ch_im.close()


async def run_parallel_dense_table_stripes(
    rb_crop: Image.Image, v1_p9c: str, dom: Any, tidx: int, probe: dict[str, Any],
    events: list[dict[str, Any]], opts: ParallelStripeOptions, *, v1_broken: bool = False,
) -> tuple[str | None, int]:
    """Decode giant dense tables (>=``opts.min_rows``) in parallel horizontal stripes within budget."""
    if dom.num_rows < int(opts.min_rows) or not _probe_needs_stripe_rescue(probe, v1_broken):
        return None, 0
    if opts.max_stripes is not None and int(opts.max_stripes) < 2:
        return None, 0
    cw, ch = rb_crop.size
    ov_px, target_px = max(24, min(64, int(round(ch * 0.025)))), 1_800_000
    if opts.max_stripes is not None:
        target_px = max(target_px, int(math.ceil(float(cw * ch) / float(int(opts.max_stripes)))) + 1)
    chunks, ch_meta = await asyncio.to_thread(
        opts.plan_chunks_fn, rb_crop, target_chunk_px=target_px, overlap_px=ov_px, force_header=True,
        clean_red_seal=bool(probe.get("has_red_seal", False)), sharpen_blurry=bool(probe.get("is_blurry", False)),
    )
    if len(chunks) < 2 or (opts.max_stripes is not None and len(chunks) > int(opts.max_stripes)):
        for ch_im in chunks:
            ch_im.close()
        return None, 0
    ch_htmls, calls = await _decode_stripes_parallel(chunks, opts)
    stitched, st_why = opts.stitch_chunks_fn(ch_htmls, expect_repeated_header=bool(ch_meta.get("use_header")))
    if stitched is None:
        events.append({"pillar": "v321_parallel_dense_table_stripes", "table_idx": tidx, "stripes": len(ch_htmls), "accepted": False, "reason": st_why})
        return None, calls
    vm_g = (await asyncio.to_thread(opts.table_visual_scorer, rb_crop, v1_p9c, [stitched]))[0]
    ok_g, why_g = opts.eval_gate_fn(v1_p9c, stitched, vm_g)
    if ok_g:
        ok_g, why_g = _check_stripe_non_regression(v1_p9c, stitched, opts)
    events.append({"pillar": "v321_parallel_dense_table_stripes", "table_idx": tidx, "stripes": len(ch_htmls), "accepted": ok_g, "reason": why_g})
    return (normalize_table_html_p9c(stitched)[0] if ok_g else None), calls


def _should_exit_after_row_band(
    probe: dict[str, Any], refined: str | None, resolved: bool, matched_any: bool
) -> tuple[bool, bool]:
    vis_ok = (not probe["v1_cc"]) and probe["v1_rb"] >= 0.56 and probe["v1_topo"] >= 0.48
    if refined is not None and resolved and (probe.get("proof_anomaly_only") or vis_ok):
        return True, True
    if probe.get("proof_anomaly_only") and matched_any and probe["v1_rb"] >= 0.65 and probe["v1_topo"] >= 0.58:
        return True, False
    return False, False


async def _run_row_band_phase(
    ctx: PreRescueContext, crop_box: tuple[int, int, int, int], events: list[dict[str, Any]], row_opts: RowBandRefineOptions
) -> tuple[str | None, str, Any, int, int | None, bool]:
    has_proof = int(ctx.probe.get("fin_proof_failed", 0)) > 0 or int(ctx.probe.get("fin_decimal_anomalies", 0)) > 0
    if ctx.v1_broken or (not has_proof) or (ctx.budget_left is not None and ctx.budget_left <= 0):
        return None, ctx.v1_p9c, ctx.dom, 0, ctx.budget_left, False
    band_src, ev_before = ctx.image.crop(crop_box), len(events)
    try:
        max_b = min(row_opts.max_bands, ctx.budget_left) if ctx.budget_left is not None else row_opts.max_bands
        refined, calls, resolved = await run_proof_guided_row_band_refinement(
            band_src, ctx.v1_p9c, ctx.dom, ctx.tidx, events, replace(row_opts, max_bands=max_b)
        )
    finally:
        band_src.close()
    rem = max(0, ctx.budget_left - calls) if ctx.budget_left is not None else None
    cur_v1, cur_dom = (refined, analyze_table_html_dom(refined)) if refined is not None else (ctx.v1_p9c, ctx.dom)
    matched_any = any(int(e.get("replaced_rows", 0)) > 0 for e in events[ev_before:])
    stop_early, return_refined = _should_exit_after_row_band(ctx.probe, refined, resolved, matched_any)
    if stop_early:
        return (cur_v1 if return_refined else None), cur_v1, cur_dom, calls, rem, True
    return None, cur_v1, cur_dom, calls, rem, bool(rem is not None and rem <= 0)


async def try_financial_table_prerescue(
    ctx: PreRescueContext, events: list[dict[str, Any]], row_opts: RowBandRefineOptions, stripe_opts: ParallelStripeOptions
) -> tuple[str | None, str, int, int | None, bool, bool]:
    """Run row-band proof refinement and/or parallel stripes before Bo4 (strictly budget-bounded)."""
    x1, y1, x2, y2 = int(ctx.bbox[0]), int(ctx.bbox[1]), int(ctx.bbox[2]), int(ctx.bbox[3])
    crop_box = (max(0, x1 - 4), max(0, y1 - 4), min(ctx.image.width, x2 + 4), min(ctx.image.height, y2 + 4))
    early, cur_v1, cur_dom, pre_calls, rem, stop = await _run_row_band_phase(ctx, crop_box, events, row_opts)
    if stop:
        return early, cur_v1, pre_calls, rem, False, True
    can_stripe = (
        (not ctx.seal_guard_active) and cur_dom.num_rows >= stripe_opts.min_rows
        and (not ctx.probe.get("ondemand_single_view_only")) and (rem is None or rem >= 2)
    )
    if not can_stripe:
        return None, cur_v1, pre_calls, rem, False, False
    raw_st = ctx.image.crop(crop_box)
    try:
        stripe_html, s_calls = await run_parallel_dense_table_stripes(
            raw_st, cur_v1, cur_dom, ctx.tidx, ctx.probe, events, replace(stripe_opts, max_stripes=rem), v1_broken=ctx.v1_broken
        )
    finally:
        raw_st.close()
    pre_calls += s_calls
    rem = max(0, rem - s_calls) if rem is not None else None
    if stripe_html is not None:
        return stripe_html, cur_v1, pre_calls, rem, True, True
    return None, cur_v1, pre_calls, rem, True, bool(rem is not None and rem <= 0)


__all__ = [
    "ParallelStripeOptions", "PreRescueContext", "RowBandRefineOptions",
    "run_parallel_dense_table_stripes", "run_proof_guided_row_band_refinement", "try_financial_table_prerescue",
]
