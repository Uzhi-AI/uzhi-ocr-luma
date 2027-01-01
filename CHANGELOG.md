# Changelog

All notable changes to **Uzhi-OCR-Luma** (by **KingdomAI / 优智科技**) are documented in this file.

## [3.4.0] - 2027-01-01

### Added & Upgraded (ParseBench-2 Full-4,317 Cold-Start Dual-Track SOTA, 100% Pure Apache-2.0)
- **Single-weight 0.85B `Uzhi-OCR-Luma-3.4` (`Uzhi-AI/Uzhi-OCR-Luma-3.4`, SHA-256 `225de6620428e4534e07f2744c1b7025d3e64b36464974d56f3820d842683d24`, 852,985,920 params, 0 LoRA) paired with upgraded `uzhi_ocr_luma.pb2_apache2` runtime** (`20/20` files audited by `compliance_gate.py`: `0` PyMuPDF/`fitz`, `0` AGPL, `0` subset routing):
  - **260 DPI full-page rendering with clean 200-DPI single-pass length-truncation rescue (`single_weight_client.py`)**: prevents premature multi-band fragmentation when dense pages hit context limits at 260 DPI, while keeping Phase A-2 450-DPI + deterministic TTC dense-table refinement active (`stage1_only=False`) and Stage 3 cascades opt-in (`enable_stage3_physics_cascades=False` by default).
  - **8-lens pure-vision & vector-grounded chart consensus (`single_weight_client.py`, `apache2_visual_ruler.py`, `vector_chart_context_a2.py`, `vector_chart_engine.py`)**: adds 450-DPI 16px Nyquist phase-shift view (`lens5_nyquist450_p16`), self-calibrated visual ruler support, and enhanced ISO-32000 vector chart grounding.
  - **Digital PDF body decoration idempotency guard (`apache2_grounding.py`)**: unwraps partial VLM `~~...~~` / `<u>...</u>` spans in body regions on clean digital PDFs when exact PDFium vector strikeout/underline segments exist (eliminating `~~~~` collisions and false-positive rollback while preserving `#` heading underlines and scanned/image pages).
  - **Out-of-the-box reproduction parity (`parsebench_provider.py`, `single_weight_client.py`)**: aligned canonical defaults (`DEFAULT_FULL_PAGE_DPI=260.0`, `DEFAULT_FULL_PAGE_MAX_SIDE=3200`, `DEFAULT_CROP_DPI=450.0`, `DEFAULT_CHART_CROP_DPI=450.0`, `enable_pure_vision_deco_zoom=True`, `enable_stage3_physics_cascades=False`).
- **Verified Cold-Start Benchmark Results (Official `parse_bench==2.4.0`, `4,317/4,317`, 0 failed / 0 skipped, 5/5 Pre-Submission Gates PASS with `0.000000 pp` explode+replay diff)**:
  - **ParseBench-2 `Open Weight` (`uzhi_ocr_luma_3_4`, strict `open_weight_layout_only`)**: **`82.11%`** (`#2/27` Open Weight, `+0.74 pp` vs `3.2.3`; Text `83.89%`, Formatting `84.84%`, Tables `82.49%`, Charts `67.37%`, Layout `88.10%`, Forms `85.94%`).
  - **ParseBench-2 `Document Parsers` (`uzhi_ocr_luma_3_4_parser`, `document_parser_full`)**: **`84.95%`** (`#7/22` Document Parsers, `#10/71` overall, `+1.04 pp` vs `3.2.3 Parser`; Text `85.85%`, Formatting `91.28%`, Tables `84.06%`, Charts `73.81%`, Layout `89.06%`, Forms `85.65%`).
  - **OmniDocBench v1.6.0 (`1,651/1,651`, 0 errors)**: **`96.71%`** (`overall_nb_page`, Text `97.35%`, Formula CDM `98.17%`, Table TEDS `94.61%`, Struct `96.95%`).

## [3.2.5] - 2026-12-31

### Added (Complete Stage-0 Pre-Processing Control & True Raw-Image Evaluation Parity)
- **Explicit Stage-0A/0B pre-processing controls (`src/uzhi_ocr_luma/config.py`, `src/uzhi_ocr_luma/client.py`, `src/uzhi_ocr_luma/cli.py`)**:
  - Exposed `enable_optical_deskew: bool | None` (`UZHI_OCR_LUMA_ENABLE_OPTICAL_DESKEW`) and `enable_flat_field_shadow_restore: bool | None` (`UZHI_OCR_LUMA_ENABLE_FLAT_FIELD_SHADOW_RESTORE`) on `UzhiOCRLumaConfig` (default `None`, preserving 100% backward compatibility with `v3.2.4` serving defaults), wired through `UzhiOCRLumaClient._parse_page_adaptive_1p5_async()` into `AdaptiveHybridConfig`, with matching `effective_optical_deskew()` / `effective_flat_field_shadow_restore()` helpers.
  - Surfaced `deskew={ON,OFF}` and `flat_field={ON,OFF}` in `UzhiOCRLumaClient.runtime_readiness()` `status_line`, alongside explicit `optical_deskew_active`, `flat_field_active`, and `stage0_preproc_active` readiness fields for unambiguous evaluation auditing.
- **Strict raw-image evaluation flag `--disable-stage0-preproc` (`scripts/eval_omnidocbench.py`, `scripts/eval_real5.py`, `src/uzhi_ocr_luma/cli.py`)**:
  - Added `--disable-stage0-preproc` (plus granular `--disable-optical-deskew` and `--disable-flat-field`) across evaluation scripts with full multiprocess worker propagation and `eval_summary.json` / `real5_eval_summary.json` recording. Passing `--disable-stage0-preproc` strictly disables **all four** Stage-0 pixel transforms (`uvdoc`, `uzhi_physrect`, `optical_deskew`, `flat_field_shadow_restore`), guaranteeing unmodified raw input images are passed directly to layout analysis and Stage-1 VLM (zero pixel modification).
  - Removed the legacy `[Real5 Eval WARNING]` message in `scripts/eval_real5.py` that previously advised leaving `uzhi_physrect` enabled for Real5 reproduction, aligning with the official `PaddlePaddle/Real5-OmniDocBench` raw-image fairness protocol.

## [3.2.4] - 2026-12-30

### Fixed (Broadsheet D2RO Cluster / Strip Silent Truncation Regression from `fc2fc05`)
- **Fixed ultra-dense broadsheet silent half-page truncation in `p1_loop_d2ro_clusters` & `p1_loop_visual_broadsheet_strips` (`src/uzhi_ocr_luma/adaptive_hybrid_1p5.py`)**:
  - **Root cause**: `fc2fc05` introduced `if raw_c is None or raw_c_fr in TRUNCATED_FINISH_REASONS: cluster_failed = True; break`, while keeping `cluster_max_tokens = 4096`. On ultra-dense multi-table broadsheets (e.g., `Chicago Tribune` 27-table stock pages, `TheEconomist` indicators), a single genuinely dense, non-looping cluster exceeding `4,096` tokens returned `finish_reason="length"`, causing the entire 5-cluster recovery to abort silently (`errors=0`) and fall back to Stage-1's truncated 8K output (`33,800 → 15,480` chars, regressing Real5-243 strict 3-OFF by `-0.6439 pp` / `-1.42 pp Text` / `-8.17 pp` Scanning sample table TEDS vs `v3.1.3`).
  - **Fix**:
    - Raised default `AdaptiveHybridConfig.cluster_max_tokens` from `4096` to `6144` (clamped to `cfg.max_tokens` for smaller deployment ceilings such as `4096`, while keeping `p1_loop_portrait_strips` capped at `3072`).
    - Added `_invoke_broadsheet_segment_with_trunc_guard()`: continues to hard-fail on `None`, `finish_reason="loop_abort"`, empty/whitespace `length` output, or `length` caused by semantic/structural runaway or repetition loops; for **clean, non-looping dense segments** hitting `finish_reason="length"`, escalates that single segment once to `cfg.max_tokens` (`8192`) when both call and wall-clock budgets preserve remaining sibling segments, and if still `length` without looping or unclosed `$$` formulas, repairs unclosed HTML and accepts the assembled page only when strictly more complete (`asm_nonws >= max(1.15 * base_nonws, base_nonws + 200)` against the loop-trimmed baseline with zero severe loop/runaway flags).
- **Documentation accuracy (`README.md`, `README_zh-CN.md`, `docs/deployment.md`)**:
  - Explicitly separated official public leaderboard scores (`OmniDocBench v1.6 97.52%` Sub-1B `#1`, `Real5-OmniDocBench strict 3-OFF 94.15% #2`) from production serving mode self-evaluations (`Real5 95.25%` with `uzhi_physrect=ON(luma_rigid) + export_canon=ON`).

## [3.2.3-hpt-parity] - 2026-12-29

### Fixed (`high_precision_table` Table-Parity Recovery & Evaluation `max_page_wall_sec` Alignment)
- **Restored `high_precision_table` Stage-3/Stage-4B table parity (`src/uzhi_ocr_luma/config.py`)**:
  - Changed `enable_financial_table_fastpath` to default to `False` in `serve_profile="high_precision_table"` (while keeping `True` by default in `standard` / `production_1p5` / `lean_fast`, and preserving explicit constructor or `UZHI_OCR_LUMA_ENABLE_FINANCIAL_TABLE_FASTPATH={0,1}` overrides). Prevents empty-padded Chinese financial section rows (`<td>成长性</td><td></td>...`) from being exempted without `<td colspan="N">` consolidation and restores Stage-3 multi-view consensus on intact paired tables (`defer_intact_tables_to_stage4b=False`).
  - Removed the `4`-call per-page rescue cap (`v150_max_table_rescue_calls_per_page=0` uncapped by default in `high_precision_table`) so dense multi-table pages (`>4` tables) are not prematurely truncated mid-page; explicit constructor or `UZHI_OCR_LUMA_V150_MAX_TABLE_RESCUE_CALLS_PER_PAGE` caps remain supported.
  - **Verified Controlled Official `OmniDocBench v1.6.0` Full-1,651 Solo CDM A/B** (`b101` `0.85B` `ce63c710…`, frozen `vllm/vllm-openai:v0.17.1`, `VLLM_BATCH_INVARIANT=1`, `0` errors / `0` timeouts): **`97.3909% → 97.5260% NB`** (**`+0.1351 pp NB`**, restoring the `>=97.50%` gate), `Text 97.71%`, `Formula CDM 98.61%`, **`Table TEDS 95.92% → 96.26% (+0.34 pp NB)`** (`Struct 98.29%`, **`table.all.TEDS 94.98% → 95.68% [+0.7010 pp, 26W/5L]`**), `v1.5 97.94%`, `ALL-1651 97.32% (+0.25 pp)`.
- **Aligned offline evaluation `max_page_wall_sec` with `--timeout-sec` (`src/uzhi_ocr_luma/config.py`, `scripts/eval_omnidocbench.py`, `scripts/eval_dp_bench.py`, `scripts/eval_real5.py`)**:
  - Previously `eval_omnidocbench.py` and `eval_dp_bench.py` defaulted `timeout_sec` to `600.0` while leaving `cfg.max_page_wall_sec` at the `90.0 s` online-serving default, causing dense broadsheet/financial pages under concurrent evaluation to fail with `TimeoutError` after 3 attempts and write empty `"\n"` files.
  - Added shared `resolve_eval_timeout_and_wall_sec()` (with finite-float validation on `timeout_sec` and `max_page_wall_sec`) so evaluation entrypoints raise `cfg.max_page_wall_sec = max(cfg.max_page_wall_sec, cfg.timeout_sec)` unless `--max-page-wall-sec` or `UZHI_OCR_LUMA_MAX_PAGE_WALL_SEC` is explicitly set, while keeping the `90.0 s` default intact for online `UzhiOCRLumaConfig` serving.
  - Exposed `--max-page-wall-sec` across `scripts/eval_omnidocbench.py` (with `_build_worker_cmd` propagation and `eval_summary.json` recording), `scripts/eval_dp_bench.py`, and `scripts/eval_real5.py`.

## [3.2.3] - 2026-12-30

### Added (100% Apache-2.0 Cold-Start ParseBench-2 Engine & Standalone `Uzhi-OCR-Luma-3.2.3` 0.85B Weight)
- **New `uzhi_ocr_luma.pb2_apache2` package (`14` modules, `100%` Apache-2.0 / BSD / MIT)**:
  - Pure `pypdfium2` + `Pillow` + `numpy` runtime (**zero PyMuPDF/fitz**, **zero GPL/AGPL**, **zero LoRA**, **zero subset routing / filename heuristics**, enforced by `uzhi_ocr_luma.pb2_apache2.compliance_gate`).
  - `SingleWeightVllmParser`: single-weight OpenAI-compatible vLLM client (`document_structured` reading-order JSON parse, content-triggered crop refinement for detected charts & dense tables, multi-panel chart JSON recovery, consecutive repetition-loop guard, UTF-16 lone-surrogate sanitizer, and HTTP 400 adaptive resize).
  - `apache2_grounding` (`ow_v4`, `mode="open_weight_grounding"`): pure-CPU `pypdfium2` typography alignment (inline bold/italic font flags and `LooseCharBox` underline/strikeout vector segments, zero regression on forms/tables/charts).
  - Drop-in `run-llama/ParseBench` provider facade (`parsebench_provider.py`) and cold-start batch runner (`run_pb2_clean_eval.py`).
  - Preserves all existing `v3.2.2` `1.5-Stage` / `Real5-OmniDocBench (95.25%)` / `OmniDocBench v1.6 (97.55%)` modules and defaults untouched (`Uzhi-AI/Uzhi-OCR-Luma-3.2` remains intact for `v3.2.2`).
- **Verified Standalone `Uzhi-OCR-Luma-3.2.3` (`0.85B` BF16 single weight, `852,985,920` params, `0` LoRA, `model.safetensors` SHA-256 `5aef8eca4f4563293f4c8579942498d58141671975234daa9b2691dab923db3e`) on Official ParseBench-2 Full-4,317 (`0` errors / `0` skipped)**:
  - **Official `run-llama/ParseBench` `main` (`1a16818`) re-score from packed `tools/pack.py` outputs on `data_revision=03aebcbb` (`v2.17`)**: **`81.15%`** (`81.1486%`: Text `82.00%`, Formatting `87.60%`, Tables `82.62%`, Charts `66.44%`, Layout `84.94%`, Forms `83.29%`) — **`#2 Open Weight`** globally (`+0.64 pp` over `KDL-Frontier-Parser-nano-v2 80.51%`, `+2.00 pp` over `Chandra 2 79.15%`) and **`#1 Sub-1B Open Weight`** (`+3.63 pp` over `LightOnOCR-3 0.8B 77.52%`).
  - **Transparent `raw` vs `ow_v4` ablation (`4,317 / 4,317`)**:
    - Raw dual-mode VLM (before `ow_v4` typography grounding): **`79.78%`** (`03aebcbb` v2.17) / **`79.96%`** (`cf973ecc` v2.19; Text `82.02`, Formatting `80.32`, Tables `82.62`, Charts `66.44`, Layout `85.06`, Forms `82.20` / `83.27`).
    - With `ow_v4` Apache-2.0 `pypdfium2` typography grounding: **`80.97%`** (legacy pre-`#403`/`#406` `v2.17`) / **`81.15%`** (`run-llama/ParseBench@1a16818` on `03aebcbb` & `cf973ecc` v2.19; Formatting `80.32% → 87.60%`, zero regression on other dimensions).

## [3.2.2] - 2026-12-29

### Fixed (Lossless PNG IPC Default & Bounded Loop Recovery)
- **Restored lossless PNG (`compress_level=1`) as the default internal client→vLLM IPC image encoding (`config.py`, `client.py`, `24cf053`)**: eliminates the `-0.1487 pp` `ODB-1651` regression introduced by lossy `JPEG-92` IPC (`97.3621% → 97.5108% NB` controlled 1,651-page Solo CDM A/B on identical weight/vLLM, `Table TEDS NB +0.2603 pp`, `4.22 s` faster end-to-end) so `v3.2.2` cold-start reproduction matches lossless PNG parity out of the box. Explicit `UZHI_OCR_LUMA_IPC_IMAGE_FORMAT=jpeg` (`jpg`) opt-in remains supported for WAN bandwidth-constrained links; RGBA/PA/P inputs are white-composited onto RGB with explicit buffer cleanup.
- **Included `fc2fc05` bounded synonym-walk loop elimination & strip/budget recovery** seamlessly merged with `v3.61` loop guards.

### Added (Dual-Crown World `#1` Native Zero-UVDoc Physical Rectification, `v3.61` Loop/4-Band Guards & `v3.6.2` Universal AST Canonicalization)
- **Native Pure-CPU Zero-UVDoc Physical Rectification (`uzhi_ocr_luma.physrect`, default `ON` with profile `luma_rigid`)**:
  - Added pure-`cv2`/`numpy` zero-neural Stage-0 physical document rectification (`PhysRectifier`, `RectificationConfig`, `RectificationReceipt`, `rectify_document`, `rectify_for_luma`, `rectify_for_zero`), with `luma_rigid` (`quad_homography + deskew + moire`, `unwarp=False`, `illumination=False`) enabled by default in `UzhiOCRLumaConfig` (`enable_uzhi_physrect=True`, `uzhi_physrect_profile="luma_rigid"`, env `UZHI_OCR_LUMA_ENABLE_UZHI_PHYSRECT` / `UZHI_OCR_LUMA_UZHI_PHYSRECT_PROFILE`).
  - Bit-exact zero-harm passthrough on clean digital pages (`0.0%` FP on ODB-Clean-200) and tiny synthetic images (`<32px`), mutually exclusive with legacy UVDoc (`uvdoc=OFF` by default; skips `physrect` if legacy UVDoc is explicitly enabled).
  - Exposed `--disable-uzhi-physrect` / `--enable-uzhi-physrect` / `--uzhi-physrect-profile` across `scripts/eval_omnidocbench.py` (with multiprocess worker propagation) and `scripts/eval_real5.py`, and surfaced `physrect=ON(luma_rigid)` in `UzhiOCRLumaClient.runtime_readiness()`.
- **`v3.61` Loop, Layout Under-Emission & Ultra-Dense 4-Band Table Guards (`adaptive_hybrid_1p5.py`)**:
  - Upgraded `detect_severe_repetition_loop` with O(N) contiguous repeat detection (`_detect_linear_contiguous_loop_v331`), short consecutive prose line loop detection (`_detect_short_consec_prose_loop_v36`), numeral-normalized heading/prose template loop detection, and phase-aliasing-free stride-2 non-table/non-math tail n-gram scanning.
  - Added layout-density under-emission & short-stub loop gating (`_detect_short_stub_loop_v36`, `nonws_chars < 300` for `n_rb >= 12` or `nonws_chars < 4500` tableless for `n_rb >= 40`) in `_p1_loop_recovery`, plus P3c-v2 ultra-dense broadsheet 4-band deduplicated table assembly (`p3c_ultradense_4band_assembly`).
- **`v3.6.2` Universal LaTeX/HTML AST Export Canonicalization (`export_canon.py`, default `ON`, `0 / 6,775 + 1,651` strict single-pass idempotence)**:
  - Added fixed-point strict invalid-LaTeX AST repairs (`repair_display_latex_validity`: unmatched depth-0 `\end{array}`, spurious outer `\begin{array}` around inner matrix/cases/`\substack`, bare top-level `&`+`\\` outside env, embedded single-column `array`→`aligned`, top-level `\\` outside env, and strictly invalid nested `\begin{align*}`/`\begin{align}` inside `$$...$$`→`\begin{aligned}`).
  - Upgraded `unpack_aligned_only` for multi-line `$$\n\begin{aligned}...\end{aligned}\n$$` with balanced `\left`/`\right` checks, added `split_continuation_array_derivations`, `rejoin_fragmented_unit_exponents`, `normalize_table_typography` (`$\checkmark$/$\surd$`→`√`, standalone `$\pm$/$\times$/$\div$/$\leq$/$\geq$`, justified single-Han spaced headers), `dedup_consecutive_identical_tables`, and `trim_repetition_loops` (all skipping code fences, `<pre>`, and `<code>`).
- **Verified Official Dual-Crown Receipts (Single `0.85B` BF16 weight `b101_grand0sft_o1_050_o2_050_bf16`, `852,985,920` unique params, `model.safetensors` SHA-256 `ce63c71047aa1de5ec9c604d2863dec3389ac07f21cc915e890b9273f9b2aa59`, strictly `uvdoc=OFF`, `physrect=ON(luma_rigid)`, `export_canon=ON`, ZERO external scripts, `0` errors / `0` retries)**:
  - **Official `Real5-OmniDocBench` Full-6,775 (`OmniDocBench v1.5 59b103c4`, GT `90a4cf462832…`)**: **`95.2517%`** Macro-5 page overall (`94.9881%` sample, Text `97.27%`, Formula CDM `94.32%`, Table TEDS `94.17%` / Struct `96.68%`, RO `0.0307`) — **`+0.58 pp` over live HF `#1` `PaddleOCR-VL-1.8 (94.67%)`**, winning **5/5 scenarios** (`Scanning 95.53%`, `Warping 95.13%`, `Screen-Photography 95.18%`, `Illumination 95.11%`, `Skew 95.31%`).
  - **Official `OmniDocBench v1.6.0` Full-1,651 (Solo Visual CDM)**: **`97.5475% NB`** (`97.3624% ALL`, Text `97.6945%`, Formula CDM NB `98.6831%`, Table TEDS NB `96.2648%`, RO `0.108484`) — **World `#1`**.

## [3.2.1] - 2026-12-28

### Added (Pure-Physics Resolution Guards & Formula-Swallow Protection — Ported from `v3.6.0-Unified`)
- **New pure-stdlib `uzhi_ocr_luma.physics_resolution_guards` (`147` lines, zero GPU/ML dependencies; ports the 3 resolution/conservation guards only — does NOT bundle external `uzhi_physrect luma_rigid`)**:
  - **Always-on linear-time `formula_swallow_guard`** (`check_formula_swallow_violation` / `count_display_formulas_outside_tables`): protects both `_guard_inplace_table_rewrite` and `p3a_split_unify` against accidentally dropping outside-table `$$...$$` or `\[...\]` display formulas during table rewrites. Linear non-backtracking table/code-fence/Pandoc-GFM inline-math lexer (`~9 ms` median on 10k-tag ReDoS bombs, test ceiling `<0.5 s`), immune to fenced code blocks, escaped delimiters (`\$$`, `\$`), same-line currency `$`, `$$a \\ b$$` row breaks, and `$$` inside `<td>`.
  - **Opt-in `enable_p5_2mp_formula_upscale` (`default=False` across all 4 `serve_profile` presets; `UZHI_OCR_LUMA_ENABLE_P5_2MP_FORMULA_UPSCALE=1` / `--enable-p5-2mp-formula-upscale`)**: pure-physics `1.5×` LANCZOS upscale (capped at `5.0 MP` / `max_edge=8192`, offloaded via `asyncio.to_thread`) on `1.0–2.5 MP` scans containing `display_formula` blocks and `<= 1` table (`0.00 ms` no-op on `>= 5.0 MP` 4K captures), gated by strict monotonic non-truncation, outside-table formula conservation, valid/non-looping HTML table structure, and single-table length retention (`>= 0.70×`).
  - **Opt-in `enable_p3_nyquist_38mp_table` (`default=False` across all 4 `serve_profile` presets; `UZHI_OCR_LUMA_ENABLE_P3_NYQUIST_38MP_TABLE=1` / `--enable-p3-nyquist-38mp-table`)**: hardened Render-Back visually verified `3.8 MP` anti-aliased LANCZOS table upgrade on `>= 5.0 MP` 4K captures with `1–3` 1:1 layout-paired tables (`0.00 ms` no-op on 2MP scans), honoring injected `self._table_visual_scorer` DI with crash/empty-batch isolation (`rb_delta >= 0.042`, `hyb_delta >= 0.015`, `len >= 0.72×`, `token_f1 >= 0.35`, `s1_loop` rescue).
- **CLI, Evaluation & Telemetry (`config.py`, `client.py`, `scripts/eval_omnidocbench.py`, `scripts/eval_real5.py`)**:
  - Exposed `--enable-p5-2mp-formula-upscale` and `--enable-p3-nyquist-38mp-table` in both `eval_omnidocbench.py` (with multiprocess worker propagation) and `eval_real5.py`, and recorded both flags in `eval_summary.json` / `real5_eval_summary.json`.
- **Upstream `v3.6.0-Unified` Research Receipts (`v3.1.12 + external uzhi_physrect luma_rigid` + both opt-in guards enabled + candidate `p64`/`p67` weights; Official `OmniDocBench v1.5 59b103c4` & `v1.6.0` Solo CDM, strictly `uvdoc=OFF, export_canon=OFF, ZERO AST`; not default `v3.2.1` config)**:
  - `Real5-OmniDocBench Full-6,775` (`p64_trinity_titan_v2`, 0.85B): **`94.7694%`** (`+0.0994 pp` vs `#1 PaddleOCR-VL-1.8 94.67%`, winning 4/5 scenarios, `0` errors).
  - Cross-bench `OmniDocBench v1.6.0 Full-1,651` (`p67_trinity_O_v1`, 0.85B Real5-oriented soup): **`97.0085% NB`** (`96.6108% ALL`, Formula CDM `98.46% NB`, Table TEDS `95.04% NB`, `0` timeouts / `0` errors; trails the ODB-1651 specialist `t15b_v152_grand0sft` receipt `97.5619% NB` by `-0.5534 pp NB`).

## [3.1.23] - 2026-12-23

### Added (Pure-CPU Idempotent Export Canonicalization + Reproducible Real5 Eval Docs)
- **New `uzhi_ocr_luma.export_canon` (`apply_export_canonicalization`, default `ON` in `adaptive_1p5`, opt-out via `UZHI_OCR_LUMA_ENABLE_EXPORT_CANONICALIZATION=0` or `--disable-export-canon`)**:
  - Zero-dependency, idempotent final-export canonicalization covering four conservative, domain-agnostic rules: ruled LaTeX label grids → `<table border="1">`, repeated standalone checkmarks in single CJK HTML tables → `√/×`, standalone top-level `\begin{aligned}` derivations → separate `$$ ... $$` equations (preserving `\substack`; leaving `align*`/`align`, nested environments, `\tag`/`\label`, multi-column `&`, and non-relation rows untouched), and operator-bearing pure-ASCII arithmetic unwrap to plain text. Net-negative `any_marks` and `align*` rules are intentionally excluded.
  - Verified on single-model `v3.1.3` (`7331a900…`, `uvdoc=ON`, `6,775` pages): Official OmniDocBench `v1.5` (`59b103c4`) `94.2280 → 95.0067` (`+0.7787`), `v1.6.0` control (same `v1.5` GT) `96.7259 → 96.8268` (`+0.1008`), net-positive across all `5/5` scenes on both scorers.
- **CLI & Docs (`scripts/eval_omnidocbench.py`, `scripts/eval_real5.py`, `docs/evaluation.md`)**:
  - Added `--disable-export-canon` across both evaluation scripts, forwarded `--workers` in `eval_real5.py`, printed `export_canon=ON|OFF` in `runtime_readiness()` / summaries, warned explicitly when Real5 is invoked with `uvdoc=OFF`, and documented the complete `v1.5` (`59b103c4`) + `uvdoc=ON` reproduction command and dual-scorer receipt.

## [3.1.12] - 2026-12-17

### Added & Improved (`Uzhi-Layout v2.0` Pillar-3 Zero-Regression E2E Fixes + Pillar-2 Zero-Dependency `d2ro_v3` Reading-Order Decoder)
- **Zero-Dependency `d2ro_v3` Universal Reading-Order Decoder (`uzhi_ocr_luma.d2ro_v3`, `uzhi_layout_v1.py`, opt-in via `UZHI_LAYOUT_RO_DECODER=d2ro_v3` or `ro_profile="d2ro_v3"`)**:
  - Integrated Pillar-2 pure-Python/NumPy `decode_d2ro_v3` (`<1.9 ms/page` median CPU latency, zero external dependencies), featuring margin-calibrated & geometry/gutter-legalized 1-hop successor chains (`_extract_legalized_clean_chains`), corroborated horizontal-band-first XY-Cut (`_decode_xycut_band_first`), 90%-quantile outlier-tolerant global priors `(Gy, Gx)`, scale-aware anti-Goodhart joint MAP selection, post-MAP winner-only strict local polish, and certified `roll_deg`/`deform_norm` upright vs 180°-inverted guard with vertical-CJK RTL protection.
  - Wired `resolve_uzhi_ro_profile()` (`UZHI_LAYOUT_RO_DECODER` env var & explicit `ro_profile="d2ro_v3"`) across `decode_uzhi_d2ro_v56_map`, `decode_uzhi_d2ro_order`, `postprocess_uzhi_layout_v1_outputs`, `UzhiLayoutV1Detector`, `create_layout_detector`, and `serve_uzhi_layout_v1_sidecar`, while keeping `"graph_v3"` as the zero-regression default and preserving 100% zero changes to the `pp_doclayout_v4` path.
- **Self-Owned `Uzhi-Layout v2.0` End-to-End Parity & Zero-Regression Pillar-3 Hardening (`uzhi_layout_v1.py`, `adaptive_hybrid_1p5.py`, `uvdoc_dewarp.py`, `zero_lora_v150_pipeline.py`)**:
  - Unified Track-1j/Track-3 layout-sidecar parity, 4-quadrant orientation passthrough, Cleanroom-verified Fix E1/T1/T2, and Wave-2 Graph-D2RO v3 (`graph_v3`) reading-order decoder onto `v3.1.11`.
  - **`Fix_L1a` (`should_apply_fine_deskew`)**: Projection-profile fine-deskew gate in `UzhiLayoutV1Detector.detect()` vetoes false fine skew on upright grids (`ratio_exact=0.0082` on `s00128_5`) while preserving `40/40 (100%)` genuinely skewed scans in `Real5-Skew`.
  - **`Fix_L1b` (`is_fluent_upright_cjk_stage1` + `is_vertical_column_text_layout`)**: Pre-VLM `±90°` vertical-CJK upright guard skips false sideways rotation with `0` wasted VLM calls when unrotated Stage-1 already yields fluent CJK (`n_cjk >= 80, cjk_ratio >= 0.60`) and text blocks form vertical columns (`median h/w >= 2.0`), with `1.15x` post-VLM fallback.
  - **`Fix_L2` (`is_multisection_single_table_pair` + `coalesce_uzhi_multisection_stacked_tables`)**: Vetoes false `P3b_merged_table_split` on tightly stacked equal-width (`x_iou >= 0.92`, `gap_y <= 0.025H`) multi-section academic tables with full-width `colspan` sub-headers, ignoring low-confidence overlapping internal sub-header echoes while respecting confident intervening captions.
  - **`Fix_L3a`**: Retired legacy `Uzhi-v0.4` `P5` formula over-promotion overrides (`0.90 -> 0.65` and `allow_mixed_standalone_fallback=True`), restoring exact `PP-DocLayoutV4` parity.
  - **`Fix_L3b` (`_is_spurious_callout_or_prose_box_table`)**: Enabled guarded `P7` spurious-table flattening under `uzhi_layout_v1` (`p7_allow_under_uzhi_layout=True`, `p7_uzhi_min_table_conf=0.65`, `p7_uzhi_callout_only_mode=True`) to flatten 1-column callout boxes and single-cell-dominant email/prose boxes while strictly protecting all genuine multi-column borderless tables (`0/87` Omni-250 GT tables hurt).
  - **`Fix_L4` (`trim_table_box_side_overshoot`)**: Physics-gated ruled-table side-overshoot crop trim removes unruled top-aligned side-caption/margin bleed across full-height ink-free vertical gutters (`0/249` Cleanroom-420p FP, `0/665` Official OmniDocBench-1651 GT FP).

## [3.1.11] - 2026-12-17

### Synchronized Model Weight & Engine Release (`Grand0SFT 0.85B` + Opt-In Broadsheet Strips & Pure-CPU Pillow Visual-Diff Table Refiner)
- **Synchronized `v3.1.11` Model Weight Upgrade (`v3.1.3 / v1.0.2 -> v3.1.11 / v1.0.3`)**:
  - Upgrades the official `Uzhi-OCR-Luma-3.1` `0.85B` BF16 single-model weight release from `v3.1.3` (`SHA-256 7331a900...`) to **`Grand0SFT` (`v3.1.11 / v1.0.3`, `852,985,920` params, `SHA-256 4410f06319a29098baecd563ea1746815ababcfe210b376940946c8c9596f19d`)** — zero-SFT-bloat `v1.0.2 + W27 (a045) + W32 (a040)` verified at **`97.5619% NB / 97.3486% ALL`** on official OmniDocBench v1.6 Full-1,651 Solo CDM under `--profile high_precision_table` (zero `pdflatex/magick`, `1.23×–1.27×` speedup) and **`97.4187% NB / 97.1645% ALL`** under `--profile lean_fast` (`2.21×` speedup).
- **Opt-In `P2-Strips v3` Broadsheet Divide-and-Conquer (`uzhi_ocr_luma.broadsheet_strips_p2`, default `False`)**:
  - Added strictly opt-in `UZHI_OCR_LUMA_ENABLE_BROADSHEET_STRIPS_P2` (`--enable-broadsheet-strips-p2`), guarded by `len >= 9500 & n_body >= 35 & n_strips >= 3` (`0/40` clean-page trigger rate) with deterministic D2RO column-aware strip partitioning, pixel-exact keep/erase masking, P7 zero-table flattening, and anti-regression Pass-1 fallback (`+2.06 pp Text / -26.6% RO` on `≥10k` ultra-dense broadsheets).
- **Opt-In `Exp-2B v2` Visual Render-and-Diff Table Refiner (`uzhi_ocr_luma.visual_diff_table_refiner`, default `False`)**:
  - Added strictly opt-in `UZHI_OCR_LUMA_ENABLE_VISUAL_DIFF_TABLE_REFINER` (`--enable-visual-diff-table-refiner`, `--visual-diff-url`, `--visual-diff-model`, `--visual-diff-trigger-mode {strict_structural,all}`), using 100% pure-CPU Pillow full-width vertical `[orig | rendered]` composition offloaded via `asyncio.to_thread` (zero `pdflatex`/`playwright`/`magick`), zero-GT structural defect triggering (`is_ragged | col_collapse | span_defect`), strict `NO_CHANGE` pass-through, and clean-DOM non-collapse guards.
- **Zero-Regression Default Guarantee**:
  - Both new switches default to `False` across all profiles (`standard`, `production_1p5`, `lean_fast`, `high_precision_table`), preserving exact `v3.1.10` behavior and passing all `212/212` unit tests with zero lint/type errors in changed files.

## [3.1.10] - 2026-12-16

### Added & Improved (High-Res On-Demand Table Recovery, Layout-Safe Crop Padding & Multi-Table Guard Hardening)
- **Layout-Aware Safe Horizontal Padding & Native High-Res On-Demand Table Recovery (`uzhi_ocr_luma.zero_lora_v150_pipeline`, `config.py`, `client.py`, `adaptive_hybrid_1p5.py`)**:
  - Added `enable_v150_highres_ondemand_recovery` (`UZHI_OCR_LUMA_ENABLE_V150_HIGHRES_ONDEMAND_RECOVERY`, enabled by default in `--profile high_precision_table`, `False` in `standard` and `lean_fast`).
  - Added `_compute_safe_horizontal_pads()` to expand horizontal crop margins on clear page margins while clamping safely before neighboring layout blocks so adjacent columns never bleed into multi-column table crops.
  - Added single-call deterministic `T=0` original-resolution crop recovery (`_build_v150_highres_ondemand_view` + `ACCEPT_V150_DOWNSCALED_HIGHRES_CELL_RECOVERY`) for tables on downscaled pages (`> max_input_pixels`) while deferring intact-grid Stage-3 redundant full-page passes on already-downscaled pages, keeping full-dataset latency under `50 min` (`49.9 min`, `0` errors, `0` timeouts).
  - Hardened Stage-4B crop recovery with `repair_spilling_rowspan_html()` normalization, `ACCEPT_V150_T1_NEAR_CLEAN_COL_RESCUE` for severely collapsed tables, lossless dropped-column recovery gates, and an empty-padded section-divider prompt guard (`_has_empty_padded_section_rows`) preserving 2-view `colspan` consolidation consensus on multi-section financial tables.
- **Multi-Table Residual Pairing & Bordered-Array Formula Hygiene (`table_multitable_pairing.py`, `zero_lora_v14plus_refiner.py`)**:
  - Guarded `pair_residual_truncated_spans()` against blindly pairing duplicate/shifted zero-overlap residual spans so omitted tables on crowded multi-table pages remain eligible for recovery.
  - Added deterministic `fm_unwrap_bordered_array_pair` in `normalize_display_formula_p9c()` to unwrap 2-row bordered arrays misread as fractions of two 1-row determinant arrays.
- **Verified Cold-Start Full-1,651 Impact (`0.85B` Single Model, `--profile high_precision_table`, ZERO `pdflatex/magick`, `49.9 min`, `0` errors, `0` timeouts)**:
  - Lifted academic literature table TEDS by **`+0.34 pp`** (`94.10% -> 94.44%`, with `+0.091` to `+0.177` single-table TEDS gains on dense multi-column papers and financial reports), `Text 97.7548%`, `RO 0.107529`, and Element-Micro **`ALL 97.3325%`** (with section-divider `colspan` guard added on top for `v3.1.10`).

## [3.1.9] - 2026-12-16

### Added & Improved (Zero-`pdflatex` Production Sweet-Spot Profiles, Guarded Path B Hygiene & CLI/Server Profile Wiring)
- **Two Zero-`pdflatex/magick` Production Serving Profiles (`uzhi_ocr_luma.config`, `cli.py`, `scripts/eval_omnidocbench.py`)**:
  - **`high_precision_table` (Recommended Production Profile)**: Retains high-ROI `1.5-Stage` spatial/table pillars (`p3c_vertical_bands`, `p3a_split_unify`, Stage-3 table consensus, tightened deterministic 3-view Stage-4B Render-Back table rescue with zero `T=0.20` sampling and zero `V148_BROADSHEET_HIGHRES` / standalone `V148_TOPO_MISMATCH` false-alarm triggers, zero-TeX syntactic-only Stage-3 formula consensus, Stage-2 `p5b` formula refinement, and guarded Stage-5 post-processing hygiene) while removing the heavy `pdflatex/magick` Stage-4A formula visual MBR dependency (`strict_ok=True` with `pdflatex=false`).
  - **`lean_fast` (Ultra-Low-Latency `2.21×` Speedup Profile)**: Disables Stage-3/4A/4B heavy multi-view MBR loops entirely while preserving Stage-1 full-page decoding, `p3c_vertical_bands`, `p3a_split_unify`, `P9c`, `ProseRejoin v2`, and guarded Stage-5 hygiene (`1.184` avg VLM calls/page, `max=37`, `p95=67.6s`, **`2.21×` faster** than full `1.5-Stage` with formula visual MBR).
  - Exposed `--profile {standard,production_1p5,lean_fast,high_precision_table}` across `uzhi-ocr-luma parse`, `uzhi-ocr-luma serve`, `scripts/eval_omnidocbench.py`, and `UZHI_OCR_LUMA_PROFILE`.
- **Pure-Stdlib Guarded Post-Processing Hygiene (`uzhi_ocr_luma.pathb_hygiene`)**:
  - Added 6 deterministic, zero-VLM post-processing rules wired as Stage-5 (`enable_pathb_hygiene`) under strict `TableLock` + `FormulaLock`: Unicode math symbol canonicalization (`∴` -> `\therefore`, `∵` -> `\because`), `\overrightarrow{x}` -> `\vec{x}` normalization, CJK/prose display-formula demotion, balanced-delimiter guarded numbered display-math demotion (with dense-page zero-wipeout guard), inline cell parenthesized spacing hygiene (`( 12 % )` -> `(12%)` while preserving blank placeholders `( )`), and stray trailing-newline cleanup.
- **Zero-TeX Preflight & Decoupled Stage-3 Consensus (`client.py`, `adaptive_hybrid_1p5.py`, `zero_lora_v150_pipeline.py`)**:
  - Fixed `verify_runtime_readiness()` so `pdflatex` is required ONLY when `enable_v150_formula_visual_rescue=True`, allowing clean zero-TeX containers to pass strict preflight.
  - Decoupled Stage-3 table consensus (`enable_v150_table_consensus`) from Stage-3 formula consensus (`enable_v150_formula_consensus`) and added `v150_formula_consensus_syntactic_only` (fires strictly on syntactically unbalanced/anomalous display formulas without requiring `pdflatex`, lifting `Formula ALL` to **`98.8855%`** and `Text` to **`97.7673%`**).
- **Verified 100% Cold-Start Official Visual CDM Performance (`0.85B` Single Model, `SHA-256: 4410f063...`, ZERO `pdflatex/magick`, `vllm/vllm-openai:v0.17.1`, `VLLM_BATCH_INVARIANT=1`, `FLASH_ATTN`)**:
  - **OmniDocBench v1.6 Full-1,651 (`high_precision_table`, `08a2430`, `48.8 min` = `1.27×` faster, `0` errors)**: **Page-Macro `NB 97.5619%`** / **Element-Micro `ALL 97.3486%`** (`Text 97.7327%`, `Formula NB 98.7394% / ALL 98.8527%`, **`Table NB 96.2136% / Struct 98.2880% / ALL 95.4603%`**, `RO 0.107729`; [`docs/receipts/v3.1.9/omnidocbench_full1651_summary.json`](./docs/receipts/v3.1.9/omnidocbench_full1651_summary.json)).
  - **OmniDocBench v1.6 Full-1,651 (`high_precision_table`, `559f90d` + syntactic Stage-3 & `p5b`, `52.0 min` = `1.20×` faster, `0` errors, `0` timeouts)**: **Page-Macro `NB 97.5231%`** / **`ALL 97.2921%`** (**`Text 97.7673%`**, **`Formula NB 98.7553% / ALL 98.8855%`**, `Table NB 96.0467%`, `RO 0.107731`); 2-run average **`97.5425% NB / 97.3204% ALL`** (`+0.047 pp NB / +0.112 pp ALL` over full `1.5-Stage` 4-run mean `97.4956% NB / 97.2080% ALL`, while **`1.23×` faster** and zero `pdflatex/magick`).
  - **OmniDocBench v1.6 Full-1,651 (`lean_fast`, `28.1 min` = `2.21×` faster, `1.184` calls/page, ZERO MBR, ZERO TeX)**: **`NB 97.4187%`** / **`ALL 97.1645%`** (`Text 97.7709%`, `Formula NB 98.6285%`, `Table NB 95.8561%`).
  - **5-Bench Non-Regression (`high_precision_table`, ZERO TeX, all 5 PASS)**: **Real5-OmniDocBench (243p)**: **`93.5950% NB / 91.8048% ALL`** ([`docs/receipts/v3.1.9/real5_243_summary.json`](./docs/receipts/v3.1.9/real5_243_summary.json)), **DP-Bench (200p)**: **`97.48%`** (`NID 96.54%`, `TEDS 97.61%`, `TEDS-S 98.28%`), **CAD-49**: `Token F1 54.46%` / `Numeric Recall 47.95%` (`0% <th>`), **FinBlur-40**: `Num F1 98.31%` / `CharSim 95.72%` (`40/40`), **CC-OCR Doc (800)**: `avg9(excl.mol) 72.55%` / `doc_raw 67.30%`.

## [3.1.8] - 2026-12-15

### Added & Improved (Latency Polish, Determinism & Evaluation Resilience)
- **Skip Redundant `v149_giant_row_chunk` Calls When Bo4 Confirms Grid Health (`uzhi_ocr_luma.zero_lora_v150_pipeline`)**:
  - Track `bo4_confirmed_same_grid` in `run_v150_renderback_table_rescue` when Stage-1 is non-broken and non-collapsed (`not v1_broken`, `not v1_cc`, `span_ok`) and multi-view Bo4 confirms Stage-1's exact `(num_rows, mode_cols)` grid (via `reject_G1_identical_structure_churn`, consensus same-grid clusters, or `>= 2` views reproducing Stage-1's grid/HTML verbatim).
  - Tighten `giant_dense_fin` to execute strictly on genuine structural collapse or severe visual failure (`v1_broken or v1_cc or (not span_ok) or v1_rb < 0.48 or v1_topo < 0.45`) AND `not bo4_confirmed_same_grid`, eliminating wasted overlapping row-band chunk calls on already-intact tall financial tables while keeping `giant_standard` (`ch >= 1600 and cw*ch >= 3_500_000`) and `ACCEPT_V150_REDSEAL_BLUR_CELL_RECOVERY` 100% intact.
- **Transient HTTP Retry Resilience in `scripts/eval_omnidocbench.py`**:
  - Added `--max-retries` (default `3`) with exponential backoff (`1s, 2s, ...`) on per-page transient exceptions (e.g., `httpx.ReadTimeout` / network blips) across both single-process and `--workers N` sharded runs.
  - Emits structured `retry_tracebacks.json` audit logs plus `max_retries`, `retry_traceback_count`, and `retry_traceback_pages` in `eval_summary.json` with zero overhead when 0 errors occur.
- **Deterministic Multi-View & Stability Guards (since `v3.1.7`, `fbcb5d4`)**:
  - Defaulted `UZHI_OCR_LUMA_BATCH_INVARIANT=1` (+ `FLASH_ATTN`) in `scripts/launch_vllm.sh` and deterministic `temperature=0.0, top_p=1.0` scale/prompt-diverse crop views across Stage-4A/4B/4C.
  - Added pure-CPU `deinterleave_parallel_kv_prose_blocks` under `TableLock` + `FormulaLock`, cross-cluster `grid_n_agree` consensus in Tier 2d silent dropped-column recovery, relaxed `_has_empty_padded_section_rows` for header-only `rowspan`, and `{\bf x} -> \mathbf{x}` canonicalization in `normalize_display_formula_p9c`.

## [3.1.7] - 2026-12-15

### Added & Improved (Anti-Colored-Header Red-Seal Guards & Ink-Localized Blur Metric)
- **Physics-Based Anti-Colored-Header Red-Seal Detection (`detect_red_seal_in_crop`)**:
  - Rejects solid colored red table headers, rows, columns, poster/slide backgrounds, and white-on-red carved header text (`excessive_red_fill`, `solid_red_header_band`, `solid_red_header_col`, `white_on_red_header_text`) while preserving genuine stamped red seals and explicit layout `seal` overlaps.
- **Ink-Localized Laplacian Blur Metric (`compute_ink_laplacian_blur_var`, `INK_BLUR_VAR_THRESH = 800.0`)**:
  - Measures sharpness strictly over the dilated ink+edge ROI (`gray < 225`), making blur detection invariant to sparse white margins in financial statements and wide tables.

## [3.1.6] - 2026-12-15

### Added & Improved (Red-Seal Stroke Recovery v2, Gate G1 Cell-Recovery Unlock & Tall-Table Latency)
- **Red-Seal Optical Suppression v2 (`suppress_red_seal_rgb`)**: Adaptive red-background percentile stretching with gamma `1.8` black-under-red stroke contrast recovery (+ pure-PIL parity).
- **Stage-4B Gate G1 Cell-Recovery Unlock (`ACCEPT_V150_REDSEAL_BLUR_CELL_RECOVERY`)**: Accepts lossless cell-content / financial punctuation recoveries on identical grids under red-seal or blur presence while keeping strict `reject_G1_identical_structure_churn` on clean tables.
- **Healthy Tall-Table Latency Fix**: Runs 1 focused clean view on healthy red-seal/blur tall tables (`0` calls on sharp unoccluded healthy tall tables) and gates `v149_giant_row_chunk` to structurally damaged tables.
- **Vertical-Band BBox Pairing & Top Red-Seal Echo Title Dedup**: Hardened `build_structured_content_list()` and added `dedup_top_red_seal_echo_title()`.

## [3.1.5] - 2026-12-15

### Added & Improved (Unified v152lite SOTA Upgrades + v3.1.4 Financial/Red-Seal Stack)
- **Adaptive Dense Table Token Budget (`_adaptive_table_crop_max_tokens`)**: Scales Stage-4B Best-of-4 and giant row-band chunk crop token budgets up to `10,240` tokens for dense/tall tables (`>= 14` rows, `>= 60` non-empty cells, or `>= 2,400` HTML chars) to eliminate HTML truncation on large tables.
- **Borderline Table Topology Rescue Trigger**: Extends Stage-4B trigger to include `(v1_topo < 0.53 and v1_rb < 0.65)` for moderate topology misalignments.
- **Tiny Display Formula Upscale Floor (`build_adaptive_formula_three_views`)**: Adds `tiny_scale_floor = min(4.8, 160.0 / max(bh, 16.0))` for short formula crops (`bh <= 52px`) to sharpen subscripts/superscripts.
- **Table Inline-Math HTML Hygiene (`P9c-5i` / `P9c-5j`)**: Unescapes `&lt;` / `&gt;` entities and unwraps redundant `{{...}}` braces strictly inside `$ ... $` inline math spans in table cells.
- **Zero-Empty-Page Guard (`strip_bbox_img_tags`)**: Preserves original page content when stripping `<img src="images/bbox_..."/>` placeholders would otherwise empty a figure-only page.

## [3.1.4] - 2026-12-14

### Added & Improved (Red-Seal Suppression, Blur-Aware Financial Table Guard, P9c-5h Thousands Hygiene & Prism Shape-A Contract)
- **Physics-Based Selective Red-Seal Optical Suppression & Blur-Aware Sharpening (`uzhi_ocr_luma.zero_lora_v150_pipeline`)**:
  - Added `suppress_red_seal_rgb(img)` (`redness = R - max(G, B)`, smooth blend toward neutral `(R, R, R)` with pure-PIL fallback) to lift overlapping crimson company stamps to paper background while preserving dark text and table borders underneath.
  - Added `compute_laplacian_blur_var(img)` and `sharpen_blurry_crop(img, blur_var_thresh=280.0)` applying gentle Unsharp Mask (`sigma=1.0, amount=1.45`) on blurry table crops to sharpen commas and decimal points without halo artifacts.
  - Wired red-seal detection (overlapping layout `"seal"` box OR crop `red_ratio > 0.008`) and blur detection into Stage-4B Table Best-of-4 (`build_v148_four_views`), Stage-3 consensus crops, and Stage-2 table crop re-parse: replaces blind CLAHE (`v2_clahe2x_t0`) with `v2_redseal_clean_2p2x` when red seals are present, sharpens upscaled views on blurry non-red-seal crops, and leaves clean sharp pages byte-for-byte unchanged.
- **Dense/Tall Financial Table High-Res Guard & Overlapping Row-Band Splitting**:
  - Added `should_force_dense_table_refinement` to force Stage-4B high-res crop refinement (`V148_DENSE_TALL_FINANCIAL_GUARD`) whenever a table is tall/dense (`>= 20` `<tr>` rows or `crop_h / page_h >= 0.52`) and exhibits red-seal overlap, blur (`blur_var < 280`), or `>= 4` empty/value-empty rows.
  - Upgraded `plan_giant_row_chunks` and `stitch_row_chunked_tables` with overlapping horizontal row-band chunking (`overlap_px`), preserved header rows (`force_header`), optional pre-slicing red-seal/blur cleanup, and multi-row boundary overlap deduplication so tall financial balance sheets never drop empty rows or shift columns.
- **Universal Financial Thousands-Separator & Decimal Hygiene (`P9c-5h`, `p9c_financial_thousands_dot_fix`)**:
  - Extended `normalize_table_html_p9c` (and Stage-4B / post-refinement table passes) to normalize OCR-confused thousands dots and/or spaces in standalone 2-decimal accounting cells (e.g., `5 694 613 345.14` -> `5,694,613,345.14`, `5,694,613.345.14` -> `5,694,613,345.14`, `37.099.364.73` -> `37,099,364.73`) while verifying strict character/digit conservation and preserving dates, version numbers, section IDs, IP addresses, formulas, HTML tags, and prose verbatim.
- **Production Serving Profile & Prism-Compatible Shape-A Output Contract (`config.py`, `client.py`, `serve.py`)**:
  - Added `serve_profile` (`standard` default vs `production_1p5` via `UZHI_OCR_LUMA_PROFILE=production_1p5`, setting `pipeline_mode="adaptive_1p5"`, `enable_p9c_table_html_normalizer=True`, `enable_zero_lora_v14plus_hardening=True`, `default_dpi=240`, `max_image_edge=2800`) and `enable_zero_lora_v150` alias while keeping default `standard` settings 100% backward compatible.
  - Added `build_structured_content_list(pages_md, page_layouts, page_sizes)` and `build_structured_tables(content_list)` producing Prism-compatible `content_list` (`type`, `table_body`, `norm_1000` `bbox`, `page_idx`), `page_metrics` (`page_idx`, `width`, `height`, `elapsed_ms`), and Shape-A `results` while retaining top-level `pages` and `md_content`.
  - Extended FastAPI HTTP server with both `/parse` and `/file_parse` routes accepting both `file` and `files` uploads plus `return_md`, `return_content_list`, `return_tables_structured`, `dpi`, and `pipeline_mode`.

## [3.1.3] - 2026-12-09

### Added & Improved (Updated 0.85B Weights, Scoped LaTeX & Table Determinism, High-Throughput Tooling)
- **Updated Single-Model `0.85B` BF16 Weights (`SHA-256: 7331a900...`)**:
  - Improved formula, exam/arXiv math, and real-world document fidelity with zero LoRA adapters and identical `1,706,030,496`-byte BF16 footprint (`vllm/vllm-openai:v0.17.1` drop-in compatible).
- **Table & Formula Pipeline Reliability & Determinism**:
  - **Parallel-KV 2-Row Un-Collapse & Lossless Table Cluster Tie-Breaking**: Added zero-VLM parallel key-value 2-row table un-collapse, Tier 2d lossless dropped-column recovery, list-split breakthrough guard, and lossless empty-cell consolidation tie-breaking in `_select_best_table_cluster`.
  - **Numeric Significance-Star Hygiene (`p9c_unwrap_numeric_significance_stars`)**: Cleanly unwraps inline `$...$` superscript significance stars on plain numeric regression cells (`$1.110^{***}$` -> `1.110***`) while keeping genuine math expressions untouched.
  - **TeX-Scope-Aware `\left`/`\right` Balancing & Formula Fallbacks**: Upgraded both Stage-2 refiner (`_scan_lr_tokens_tex`, `is_strictly_balanced_latex_pure`, `_normalize_and_balance_lr_tex`) and Stage-4A pipeline (`balance_scoped_left_right_delimiters`, `downgrade_mismatched_left_right_delimiters`) to track full TeX brace, `\begin{...}...\end{...}`, alignment cell (`&` / `\\`), and `\begingroup...\endgroup` scopes, alongside bordered-array Render-Back unwrap, Stage-4C 1.5x strict fallback, and non-1:1 compile-fail guard.
  - **Deterministic Serving & Thread Safety**: Attached `seed=0` for `temperature > 0` fallback views in `UzhiOCRLumaClient` and serialized `pypdfium2` rendering with a shared `PDFIUM_RENDER_LOCK` + explicit bitmap closing.
- **High-Throughput Evaluation & Batch-Invariant Serving Tooling**:
  - Added multiprocess `--workers N` deterministic sharding and multi-endpoint URL pinning to `scripts/eval_omnidocbench.py`.
  - Added `UZHI_OCR_LUMA_BATCH_INVARIANT=1` (auto-exporting `VLLM_BATCH_INVARIANT=1` and `--attention-backend FLASH_ATTN`), `UZHI_OCR_LUMA_ATTENTION_BACKEND`, and `UZHI_OCR_LUMA_PREFIX_CACHING` to `scripts/launch_vllm.sh`.
- **Verified 100% Cold-Start Official Visual CDM Performance (`0.85B` Single Model, `vllm/vllm-openai:v0.17.1`, `VLLM_BATCH_INVARIANT=1`, `FLASH_ATTN`)**:
  - **OmniDocBench v1.6 Full-1,651 (`de8cb97`)**: **`97.56%`** (`97.5645%`; `Text 97.68%`, `Formula CDM 98.77%`, `Table TEDS 96.24%`, `Table Struct 98.29%`, `RO 0.1078`, `0` page/formula/table timeouts; [`docs/receipts/v3.1.3/omnidocbench_full1651_summary.json`](./docs/receipts/v3.1.3/omnidocbench_full1651_summary.json)).
  - **Real5-OmniDocBench (`00b6513`, 243p)**: **`93.86%`** (`93.8560%`; `Text 97.74%`, `Formula CDM 98.30%`, `Table TEDS 85.53%`, `Table Struct 89.77%`, `RO 0.2595`, `0` timeouts across all 5 scenarios; [`docs/receipts/v3.1.3/real5_243_summary.json`](./docs/receipts/v3.1.3/real5_243_summary.json)).

## [3.1.2] - 2026-12-09

### Added & Hardened (General Physical Table Recovery, Formula Hygiene & Guarded Text Precision Rescue)
- **Three General Physical Table Mechanisms Wired into Live Render-Back Pipeline (`uzhi_ocr_luma.zero_lora_v150_pipeline`)**:
  - **Row-Locked Horizontal Column Un-Collapse** (`evaluate_v149_visual_uncollapse`): Unlocks pure horizontal column un-collapse strictly locked to `cand_tr == orig_tr` with double-positive Render-Back + topology verification and high character/numeric preservation (`UZHI_OCR_LUMA_ENABLE_TABLE_VISUAL_UNCOLLAPSE`, default `true`).
  - **3-View Consensus Missing Header-Row Recovery** (`evaluate_v149c_header_row_recovery`): Recovers a single missing header row when `>= 3` independent views agree on `orig_tr + 1` rows with preserved column count/spans, `>= 2` non-empty cells in the added row, double-positive Render-Back + topology gain, and surrounding prose / single-cell banner vetoes (`UZHI_OCR_LUMA_ENABLE_TABLE_HEADER_ROW_RECOVERY`, default `true`).
  - **De-Tabulated Compact-Grid Missing-Table In-Place Recovery** (`run_v150_detabulated_compact_grid_recovery` / `replace_detabulated_compact_grid_in_markdown`): When the layout sidecar detects more high-confidence table boxes than Stage-1 `<table>` spans, decodes unmatched boxes (`P9c`-normalized) and replaces exact contiguous compact prose grids in-place under `row_recall >= 0.90`, `overall_recall >= 0.95`, 100% `FormulaLock`, and 100% existing-`TableLock` (`UZHI_OCR_LUMA_ENABLE_TABLE_COMPACT_GRID_RECOVERY`, default `true`).
  - **General Table & Formula Structural Hardening**: Added stacked-table splitting along empty separator rows, pure-math matrix table to LaTeX `array` conversion, exact inline `$...$` cell-math restoration (`restore_v1_cell_math_formatting`), lossless vertical rowspan and deterministic multi-divider colspan consolidation, unclosed display-formula P1 retry + non-greedy loop fallback, mixed pipe/bracket formula anomaly repair, and wide single-box fragmented formula unification.
  - Audited uncapped `W1` direct unlock across all suspicious tables on a page with zero arbitrary table caps.
- **Deterministic Two-Column De-Interleaving, Guarded Blurry-Scan Optical Rescue & Multi-Column XY-Cut Rescue (`uzhi_ocr_luma.text_precision_rescue`)**:
  - **Pure-CPU 0-VLM Deterministic Two-Column De-Interleaving & Hygiene**: Added deterministic reordering for stride-permuted numbered sections (`stride_numbered_para_group`, `stride_numbered_multiline`), alternating 2-column alphabetical glossaries (`alpha_2col_deinterleave`), and unambiguous escaped closing inline-dollar repair (`fix_escaped_closing_inline_dollar`), strictly enforcing 100% ordered `TableLock` and 100% display-formula multiset conservation.
  - **Queue Q1 (Single-Column Blurry / Aged-Paper Scan Optical Rescue, `Q1a` prose-only + `Q1b` table-locked prose splice)**: Text-ROI Crété-Roffet PSF blur / Laplacian / contrast trigger with saturation cap (`<= 95.0`) and 0% crisp-PDF false-positive veto, strict non-shrinking fidelity, single-column `<= 1.25x` block-growth guard, and 100% byte-exact `TableLock` + `FormulaLock`.
  - **Queue Q2 (Clean Non-Overlapping 2–3 Column XY-Cut Reading-Order Rescue)**: Pure layout-sidecar XY-Cut column rescue hardened with column-aware anti-fragmentation guard (`<= 1.25 * n_cols`, permitting `2.50x` for 2-column un-gluing and `3.75x` for 3-column while blocking severe fragmentation), zero CJK-inside-`$$` overwrap veto, and 100% byte-exact `TableLock` + `FormulaLock`.
  - Wired cleanly into `AdaptiveHybrid1p5Engine` after table/formula rescue and before `ProseRejoin v2`, controlled by `UZHI_OCR_LUMA_ENABLE_TEXT_PRECISION_RESCUE` (`--disable-text-precision-rescue`), with graceful zero-VLM-call fallback when OpenCV or layout boxes are unavailable.
- **Production Latency, Stage-0A Geometry & Numeric Formatting Hardening**:
  - Fixed Stage-0A `UVDocDewarper` pre-layout execution order so physics gates (`rigid_skew_veto`, 3D-geometry check) receive real CPU layout geometry (reusing `pre_layout` at zero extra cost when UVDoc skips).
  - Tightened Stage-3 / Stage-4B Render-Back visual trigger (`v1_rb < 0.52 / v1_topo < 0.45`) and added zero-loss deterministic `view_0` early exit on healthy tables (cutting wasted multi-view calls by up to 75% with `0.0000 pp` drift).
  - Added strict standalone numeric-cell spacing normalization (`p9c_numeric_cell_spacing_fix`) and unnecessary HTML apostrophe entity unescaping in `normalize_table_html_p9c` (zero text deletion, zero prose/list impact).
- **Verified 100% Cold-Start Single-Script Official Visual CDM Performance (`0.85B` Single Model, `vllm/vllm-openai:v0.17.1`)**:
  - **OmniDocBench v1.6 Full-1,651 (`4e9ff7e`)**: **`97.48%`** (`97.4824%`; `Text 97.70%`, `Formula CDM 98.66%`, `Table TEDS 96.09%`, `Table Struct 98.17%`, `RO 0.1076`, `0` page/formula/table/quick_match timeouts; [`docs/receipts/v3.1.2/omnidocbench_full1651_summary.json`](./docs/receipts/v3.1.2/omnidocbench_full1651_summary.json)).
  - **Real5-OmniDocBench (`35a5220`, 243p)**: **`94.17%`** (`94.1690%`; `Text 97.82%`, `Formula CDM 98.32%`, `Table TEDS 86.37%`, `Table Struct 90.63%`, `RO 0.2504`, `0` timeouts across all 5 scenarios; [`docs/receipts/v3.1.2/real5_243_summary.json`](./docs/receipts/v3.1.2/real5_243_summary.json)).

## [3.1.1] - 2026-12-08

### Added & Unified (Uzhi-OCR-Luma-3.1 — Single-Weight 0.85B 1.5-Stage Zero-LoRA Release)
- **Unified Default 1.5-Stage Zero-LoRA Pipeline (`pipeline_mode="adaptive_1p5"` default)**:
  - Made the unified 1.5-Stage Zero-LoRA pipeline the single default parsing path across `UzhiOCRLumaConfig`, `UzhiOCRLumaClient`, `uzhi-ocr-luma parse`, `uzhi-ocr-luma serve`, and `scripts/eval_omnidocbench.py` (gracefully runs without a layout sidecar when no ONNX/HTTP sidecar path is configured).
  - Promoted `numpy>=1.24.0` to core dependencies in `pyproject.toml` so Pure-CPU Render-Back visual table verification and core 1.5-stage processing work out of the box.
- **Online Render-Back Visual Self-Verification & Rotated Table Recovery (`uzhi_ocr_luma.render_back_table_verifier`, `uzhi_ocr_luma.zero_lora_v150_pipeline`)**:
  - Self-contained Pure-CPU (NumPy + Pillow only; zero headless browser) visual table Render-Back alignment and topology verification with multi-view rescue and giant high-resolution table row-chunked stitching.
  - Pure-CPU morphological 90°/270° rotated table detection, zero-VLM orientation confirmation, and upright multi-view recovery.
  - Zero-VLM `pdflatex` compile repair + adaptive-pad visual ink Render-Back display-formula verification with graceful no-op fallback when `pdflatex` is unavailable.
  - Deterministic HTML5 table DOM & LaTeX compile normalization, multi-scale table consensus, and 4-view cross-modal display formula voting under strict byte-exact prose locks.
- **Zero-GPU Cross-Column & Float Prose Restoration (`uzhi_ocr_luma.prose_rejoin_v2`)**:
  - Pure-stdlib cross-column and float-interrupted paragraph restoration enforcing 100% byte-exact table and formula preservation (`--no-prose-rejoin-v2` to preserve raw paragraph line breaks).
- **Batch Directory CLI & Public Evaluation / Verification Tooling**:
  - Upgraded `uzhi-ocr-luma parse <file_or_dir>` and `UzhiOCRLumaClient.parse_directory()` with `--recursive`, `--skip-existing`, `--md-only`, and `run_summary.json`.
  - Added reproducible public benchmark runner `scripts/eval_omnidocbench.py` and stdlib-only HTTP deployment smoke verifier `scripts/verify_deployment.py`.
- **Certified Multi-Benchmark Performance (`0.85B`, Zero-LoRA)**:
  - **OmniDocBench v1.6 Full-1,651**: **`97.55%`** (`97.5469%`; `Text 97.70%`, `Formula CDM 98.79%`, `Table TEDS 96.15%`, `Table Struct 98.21%`, `RO 0.1114`, `0` page/formula/table timeouts; [`docs/receipts/v3.1.1/omnidocbench_full1651_summary.json`](./docs/receipts/v3.1.1/omnidocbench_full1651_summary.json)).
  - **Real5-OmniDocBench (243p)**: **`94.65%`**, **DP-Bench (200p)**: **`98.04%`**, **FinBlur-40**: **`92.98%` / `98.78%`**, **olmOCR-Bench (1,403)**: **`83.30%`**, **CC-OCR Doc (800, Zero-LoRA)**: **`80.90%`** (9-sub) / **`73.68%`** (10-sub).

## [3.1.0] - 2026-12-05

### Added
- Initial Apache-2.0 release of **Uzhi-OCR-Luma-3.1** (`0.85B`, `1.7 GB` BF16) document parsing SDK, CLI (`uzhi-ocr-luma`), FastAPI HTTP API server, CPU `PP-DocLayoutV4` / `Uzhi-Layout-v1` layout sidecar support, physics-gated camera restoration, and NVIDIA CUDA / Huawei Ascend 910B launch scripts.
