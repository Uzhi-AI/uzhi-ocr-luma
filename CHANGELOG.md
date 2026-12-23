# Changelog

All notable changes to **Uzhi-OCR-Luma** (by **KingdomAI / 优智科技**) are documented in this file.

## [3.1.3.1] - 2026-12-23

### Added (Patch Release on `v3.1.3` — Same Weights `7331a900…`, Pure-CPU Idempotent Export Canonicalization)
- **Zero weight changes**: pairs directly with existing `Uzhi-OCR-Luma-3.1 v3.1.3` weights (`model.safetensors` SHA-256 `7331a900872c7b0a0a2f7c6f709b29c48f96abd12433f37b3572596d29492efb`).
- **New `uzhi_ocr_luma.export_canon` (`apply_export_canonicalization`, default `ON` in `adaptive_1p5`, opt-out via `UZHI_OCR_LUMA_ENABLE_EXPORT_CANONICALIZATION=0` or `--disable-export-canon`)**:
  - Four conservative, zero-dependency, 100% idempotent export rules: ruled LaTeX label grids → `<table border="1">`, repeated standalone checkmarks in single CJK HTML tables → `√/×`, standalone top-level `\begin{aligned}` derivations → separate `$$ ... $$` equations (preserving `\substack`; leaving `align*`/`align`, nested envs, `\tag`/`\label`, multi-column `&`, and non-relation rows untouched), and operator-bearing pure-ASCII arithmetic unwrap to plain text. Net-negative `any_marks` and `align*` are excluded.
  - Verified on full `6,775`-page Real5-OmniDocBench (`uvdoc=ON`): Official `v1.5` (`59b103c4`) **`94.2280 → 95.0067` (`+0.7787`)**, `v1.6.0` control (same `v1.5` GT) **`96.7259 → 96.8268` (`+0.1008`)**, net-positive on `5/5` scenes on both scorers.
- **Evaluation scripts & docs (`scripts/eval_omnidocbench.py`, `scripts/eval_real5.py`, `docs/evaluation.md`)**:
  - Added `--disable-export-canon`, forwarded `--workers` in `eval_real5.py`, emitted `export_canon=ON|OFF` in `runtime_readiness()` / summaries, warned explicitly when Real5 runs with `uvdoc=OFF`, and documented the complete `v1.5` (`59b103c4`) + `uvdoc=ON` reproduction command and dual-scorer receipt.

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
