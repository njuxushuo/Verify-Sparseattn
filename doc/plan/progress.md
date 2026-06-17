# Progress Log

## Session: 2026-06-15

### Phase 1: Requirements & Discovery
- **Status:** complete
- **Started:** 2026-06-15
- Actions taken:
  - Read the `planning-with-files` skill instructions and templates.
  - Checked workspace state; it was empty.
  - Created `task_plan.md`, `findings.md`, and `progress.md`.
  - Researched FlashAttention/FlashAttention-2, sparse attention patterns, Triton/MLIR lowering, GPU verification, tensor compiler verification, and floating-point verification.
  - Updated `findings.md` with key sources and emerging architecture.
  - Created `/data0/xs/verify/sparse_attention_verify_research.md` with a full proposed verification framework.
  - Completed final review and prepared concise delivery summary.
  - Translated the user-facing research memo into Chinese per user preference; kept planning files in English.
  - Reviewed the user's draft `attn_spec` and created `/data0/xs/verify/attn_spec_template_v0.1.yaml` as a formal Chinese-commented template.
  - Created `/data0/xs/verify/attn_spec_template_v0.1_explained.md` explaining the YAML template by line ranges in Chinese.
  - Reorganized documentation: moved planning files to `/data0/xs/verify/doc/plan/` and explanatory documents to `/data0/xs/verify/doc/`.
  - Simplified `/data0/xs/verify/attn_spec_template_v0.1.yaml` into a clean user-facing template and moved verifier-internal boundaries into `/data0/xs/verify/doc/attn_spec_template_v0.1_explained.md`.
  - Added first concrete spec `/data0/xs/verify/specs/diagonal_sparse_attention_v0.1.yaml` for pipeline bring-up.
  - Confirmed the `verify` conda environment has Triton 3.7.0, PyTorch 2.12.0+cu126, and CUDA on NVIDIA H800.
  - Added the first Triton kernel input for diagonal sparse attention under `/data0/xs/verify/src/sparse_verify/kernels/`.
  - Added scripts to run the kernel and inspect Triton JIT internals.
  - Confirmed `diagonal_attention_kernel.warmup(...).asm` exposes `source`, `ttir`, `ttgir`, `llir`, `ptx`, and `cubin`.
  - Added `/data0/xs/verify/scripts/dump_diagonal_ir.py` to compile and dump IR artifacts.
  - Dumped diagonal kernel IR artifacts under `/data0/xs/verify/artifacts/ir/diagonal_sparse_attention/`.
  - Added `/data0/xs/verify/doc/diagonal_kernel_input.md` documenting the kernel input, TTIR choice, and expected Kernel Effect IR.
  - Added `/data0/xs/verify/kernel_bindings/diagonal_sparse_attention_triton_v0.1.yaml` to separate the reusable kernel family from the concrete verification instance.
  - Updated run/dump/inspect scripts to read shape and meta-parameters from the binding file.
  - Clarified that launcher rank checks are binding-level layout checks, not inherent kernel-family limitations.
  - Added `/data0/xs/verify/src/sparse_verify/config.py` so scripts can load the binding even when PyYAML is unavailable in the conda environment.
  - Removed the extra kernel binding after user clarified that the spec itself is the verification instance; run/dump/inspect scripts now read shapes directly from `/data0/xs/verify/specs/diagonal_sparse_attention_v0.1.yaml`.
  - Added a temporary `load_diagonal_spec_instance` helper because PyYAML is unavailable in the `verify` conda environment and the full schema parser has not been implemented yet.
  - Added the first end-to-end verifier skeleton: AttnIR dataclasses, TTIR pattern extraction, diagonal refinement proof, and `scripts/verify_diagonal.py`.
  - Ran `scripts/verify_diagonal.py`; verification passed.
  - Added `/data0/xs/verify/doc/first_verify_pipeline.md` documenting the current end-to-end pipeline and next gaps.
  - Removed hard-coded `B == 1` parser restriction and generalized diagonal proof wording/index mapping over arbitrary B; retained compatibility obligations for `Hq == Hkv` and `Q_CAP == KV_CAP` where required by the flat-copy kernel effect.
  - Fixed misleading hard-coded `pass` proof steps: proof steps now distinguish checked obligations from derived conclusions, and derived refinement depends on checked obligations.
  - Recorded user critique that the current toy verifier diverges from the intended verifier model: it still checks spec-internal relationships and uses kernel-specific TTIR pattern matching rather than general IR semantic extraction.
  - Recorded user critique that comparing `src=V,dst=O` is a diagonal-only degeneration; target verifier must reason about score, visible keys, softmax/online-softmax, V contribution, and final O semantics.
  - Updated `/data0/xs/verify/doc/ir_extraction_design.md` and `/data0/xs/verify/doc/first_verify_pipeline.md` to mark the current diagonal verifier as a smoke test and avoid treating it as the target architecture.
  - Created `/data0/xs/verify/doc/current_understanding_and_refactor_plan.md` summarizing the agreed direction, current repo status, mistakes to avoid, TTIR symbolic interpreter design, loc metadata usage, and refactor plan.
  - Marked Phase 3b complete and added Phase 5 for the symbolic interpreter refactor.
  - Started Phase 5: fixed stale binding wording in diagonal kernel comments and added symbolic expression/effect IR skeleton under `/data0/xs/verify/src/sparse_verify/symbolic/`.
  - Added a second concrete non-degenerate spec `/data0/xs/verify/specs/sliding_window3_attention_v0.1.yaml` with explicit no-padding scope.
  - Added a Triton reference kernel `/data0/xs/verify/src/sparse_verify/kernels/sliding_window3_attention.py` that explicitly computes score, softmax, V contribution, and O for causal window size 3.
  - Added scripts to run and dump IR for the sliding-window3 kernel.
  - Implemented `/data0/xs/verify/src/sparse_verify/symbolic/ttir_interpreter.py`, a lightweight TTIR symbolic interpreter that tracks SSA expressions, pointer offsets, loads, stores, simple reductions, and loc provenance.
  - Added `/data0/xs/verify/src/sparse_verify/symbolic/analysis.py` to collect loads/constants from symbolic expressions.
  - Added `/data0/xs/verify/scripts/interpret_ttir_effects.py` to print interpreted `StoreEffect` summaries for diagonal and sliding-window3 TTIR.
  - Added `/data0/xs/verify/src/sparse_verify/attention/` scaffolding for spec IR, obligation reports, and low-level effect checking.
  - Added `/data0/xs/verify/scripts/check_ttir_effects.py` to compare current spec instances against interpreted TTIR effects.
  - Added intentional negative kernel `/data0/xs/verify/src/sparse_verify/kernels/negative_shifted_diagonal_attention.py` plus `/data0/xs/verify/scripts/dump_negative_shifted_diagonal_ir.py`; it reads `V[idx+1]` and should fail diagonal semantics.
  - Marked Phase 5 complete and opened Phase 6 for structured attention-level lifting.
  - Added `/data0/xs/verify/src/sparse_verify/attention/kernel_effect_ir.py` and `/data0/xs/verify/src/sparse_verify/attention/lifter.py`.
  - Implemented a first sliding-window3 lifter that extracts structured `KeyContribution` records from interpreted TTIR effects.
  - Updated the effect checker to validate visible row deltas, Q/K/V loads, score scale/reduce, causal guards, exp numerator, denominator arity, max-subtract, and weighted V sum through the lifted attention IR.
  - Removed the obsolete diagonal-only verifier path: `/data0/xs/verify/scripts/verify_diagonal.py`, `/data0/xs/verify/src/sparse_verify/verifier.py`, `/data0/xs/verify/src/sparse_verify/ttir.py`, `/data0/xs/verify/src/sparse_verify/spec_parser.py`, and `/data0/xs/verify/src/sparse_verify/ir.py`.
  - Rewrote `/data0/xs/verify/doc/first_verify_pipeline.md` so diagonal now points to the unified symbolic-interpreter checker.
  - Fixed the fallback YAML parser in `/data0/xs/verify/src/sparse_verify/config.py` so system `python3` can parse block lists such as `outputs.materialized` and `assumptions` without requiring PyYAML.
- Files created/modified:
  - `/data0/xs/verify/doc/plan/task_plan.md`
  - `/data0/xs/verify/doc/plan/findings.md`
  - `/data0/xs/verify/doc/plan/progress.md`
  - `/data0/xs/verify/doc/sparse_attention_verify_research.md`
  - `/data0/xs/verify/attn_spec_template_v0.1.yaml`
  - `/data0/xs/verify/doc/attn_spec_template_v0.1_explained.md`
  - `/data0/xs/verify/specs/diagonal_sparse_attention_v0.1.yaml`
  - `/data0/xs/verify/src/sparse_verify/__init__.py`
  - `/data0/xs/verify/src/sparse_verify/kernels/__init__.py`
  - `/data0/xs/verify/src/sparse_verify/kernels/diagonal_attention.py`
  - `/data0/xs/verify/scripts/run_diagonal_kernel.py`
  - `/data0/xs/verify/scripts/inspect_triton_jit.py`
  - `/data0/xs/verify/scripts/dump_diagonal_ir.py`
  - `/data0/xs/verify/artifacts/ir/diagonal_sparse_attention/`
  - `/data0/xs/verify/doc/diagonal_kernel_input.md`
  - `/data0/xs/verify/src/sparse_verify/config.py`
  - `/data0/xs/verify/doc/first_verify_pipeline.md`
  - `/data0/xs/verify/doc/ir_extraction_design.md`
  - `/data0/xs/verify/doc/current_understanding_and_refactor_plan.md`
  - `/data0/xs/verify/src/sparse_verify/symbolic/__init__.py`
  - `/data0/xs/verify/src/sparse_verify/symbolic/expr.py`
  - `/data0/xs/verify/src/sparse_verify/symbolic/effects.py`
  - `/data0/xs/verify/specs/sliding_window3_attention_v0.1.yaml`
  - `/data0/xs/verify/src/sparse_verify/kernels/sliding_window3_attention.py`
  - `/data0/xs/verify/scripts/run_sliding_window3_kernel.py`
  - `/data0/xs/verify/scripts/dump_sliding_window3_ir.py`
  - `/data0/xs/verify/src/sparse_verify/symbolic/analysis.py`
  - `/data0/xs/verify/src/sparse_verify/symbolic/ttir_interpreter.py`
  - `/data0/xs/verify/src/sparse_verify/attention/__init__.py`
  - `/data0/xs/verify/src/sparse_verify/attention/spec_ir.py`
  - `/data0/xs/verify/src/sparse_verify/attention/obligations.py`
  - `/data0/xs/verify/src/sparse_verify/attention/effect_checker.py`
  - `/data0/xs/verify/src/sparse_verify/attention/kernel_effect_ir.py`
  - `/data0/xs/verify/src/sparse_verify/attention/lifter.py`
  - `/data0/xs/verify/scripts/interpret_ttir_effects.py`
  - `/data0/xs/verify/scripts/check_ttir_effects.py`
  - `/data0/xs/verify/src/sparse_verify/kernels/negative_shifted_diagonal_attention.py`
  - `/data0/xs/verify/scripts/dump_negative_shifted_diagonal_ir.py`
  - `/data0/xs/verify/artifacts/ir/negative_shifted_diagonal_attention/`

## Test Results
| Test | Input | Expected | Actual | Status |
|------|-------|----------|--------|--------|
| Run diagonal kernel | `conda activate verify && python scripts/run_diagonal_kernel.py` | O equals V | max_abs_error=0.0 | pass |
| Dump diagonal IR | `conda activate verify && python scripts/dump_diagonal_ir.py` | TTIR/TTGIR/PTX artifacts generated | artifacts generated | pass |
| Run diagonal kernel after `load_spec_dims` rename | `conda activate verify && python scripts/run_diagonal_kernel.py` | O equals V | max_abs_error=0.0 | pass |
| Run sliding-window3 kernel | `conda activate verify && python scripts/run_sliding_window3_kernel.py` | Match PyTorch reference | max_abs_error=1.7881393432617188e-07 | pass |
| Dump diagonal IR after rename | `conda activate verify && python scripts/dump_diagonal_ir.py` | TTIR/TTGIR/PTX artifacts generated | artifacts generated | pass |
| Dump sliding-window3 IR | `conda activate verify && python scripts/dump_sliding_window3_ir.py` | TTIR/TTGIR/PTX artifacts generated | artifacts generated | pass |
| Interpret diagonal TTIR | `PYTHONPATH=src python3 scripts/interpret_ttir_effects.py diagonal` | One O store, one V load | store_count=1, loads_by_base={'v_ptr': 1} | pass |
| Interpret sliding-window3 TTIR | `PYTHONPATH=src python3 scripts/interpret_ttir_effects.py sliding_window3` | One O store, Q/K/V loads recovered | store_count=1, loads_by_base includes q/k/v | pass |
| Check diagonal interpreted effects | `PYTHONPATH=src python3 scripts/check_ttir_effects.py diagonal` | pass | pass | pass |
| Check sliding-window3 interpreted effects | `PYTHONPATH=src python3 scripts/check_ttir_effects.py sliding_window3` | pass | pass | pass |
| Check sliding-window3 with system python | `python3 scripts/check_ttir_effects.py sliding_window3` | pass without requiring PyYAML | pass | pass |
| Fallback YAML parser without PyYAML | forced `import yaml` to raise `ModuleNotFoundError`, then loaded both spec files | parse block lists | parsed `outputs.materialized` and `assumptions` | pass |
| Dump negative shifted diagonal IR | `conda activate verify && python scripts/dump_negative_shifted_diagonal_ir.py` | TTIR/TTGIR/PTX artifacts generated | artifacts generated | pass |
| Negative shifted diagonal check | `PYTHONPATH=src python3 scripts/check_ttir_effects.py specs/diagonal_sparse_attention_v0.1.yaml artifacts/ir/negative_shifted_diagonal_attention/negative_shifted_diagonal_attention_kernel.ttir` | fail | fail at `diagonal_singleton_value` because V offset is `idx + 1` | pass |
| Python compile check | `python3 -m compileall -q src scripts` | no syntax errors | no output | pass |

## Design Corrections
- The obsolete `verify_diagonal.py` path has been removed. Diagonal now runs through `scripts/check_ttir_effects.py diagonal`.
- Future implementation must avoid hard-coding relationships like `B=1` or `Hq=Hkv` as parser/verifier assumptions unless they are explicit cross-side obligations.
- Kernel analysis should move toward symbolic interpretation of TTIR/TTGIR: track SSA values, masks, pointer offsets, loads/stores, reductions, and output effects.
- Verification should compare spec-derived semantic facts with kernel-derived semantic facts: shape/layout, coverage, mask, score/value contribution, and output mapping.
- `loc` metadata in TTIR should be used for provenance/debugging/report generation, not as a trusted proof mechanism.
- Future LLM assistance may be useful as a hinting layer, but the trusted core should be symbolic IR interpretation and formal/computable obligations.
- Phase 6 now has a first structured sliding-window3 lifter. The remaining scaffold is affine offset/guard canonicalization and generalizing beyond this hand-written schedule.

## Error Log
| Timestamp | Error | Attempt | Resolution |
|-----------|-------|---------|------------|
| 2026-06-16 | Default shell lacks `python` command | Ran planning catch-up with `python` | Re-ran with `python3`; conda `verify` still provides `python` after activation. |

## 5-Question Reboot Check
| Question | Answer |
|----------|--------|
| Where am I? | Phase 1: Requirements & Discovery |
| Where am I? | Phase 4: Delivery |
| Where am I going? | Final concise Chinese summary with citations |
| What's the goal? | 调研 sparse attention 数学语义与 kernel 实现一致性验证的可行性和系统设计。 |
| What have I learned? | The approach is feasible for restricted sparse-attention classes; see findings.md and sparse_attention_verify_research.md. |
| What have I done? | Created planning files and a full research memo. |
