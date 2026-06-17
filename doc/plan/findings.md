# Findings & Decisions

## Requirements
- User wants a research investigation, not just a test strategy.
- Target: verify whether a sparse attention kernel implementation matches its declared mathematical semantics.
- Inputs imagined by user: `attn_spec` at math/semantic level and kernel implementation code, perhaps lowered to IR.
- Need assess whether an intermediate layer between spec and kernel is useful.
- Prefer focusing on a small class of sparse attention first.
- The verifier must compare semantics extracted from spec with semantics extracted from kernel IR. It should not check arbitrary relationships within the spec unless those are spec well-formedness conditions.
- Instance values such as `B=1` are allowed in a concrete spec, but code must not turn them into verifier capability assumptions.
- Hard-coded TTIR pattern matching against a known kernel is insufficient and contrary to the intended direction; it may be acceptable only as a temporary scaffold clearly labeled as such.

## Research Findings
- FlashAttention is a useful baseline because it is "exact attention" over the same mathematical attention, but changes schedule and memory traffic by tiling and online softmax; the paper also extends the method to block-sparse attention.
- Triton lowers through inspectable stages: Python AST -> TTIR -> TTGIR -> LLVM IR -> PTX/CUBIN. TTIR and TTGIR are MLIR dialects. This makes both a mid-level Triton route and a low-level PTX route realistic.
- Triton has an interpreter for CPU/numpy-style debugging, but it has limitations such as no bf16 and no indirect memory access. It is useful for counterexample reproduction, not sufficient for formal verification.
- MLIR is a strong candidate for the intermediate infrastructure because it is explicitly intended to host multiple abstraction levels, dialects, lowering, tiling, vectorization, memory layout transformations, and IR verifiers.
- GPUVerify proves race- and divergence-freedom for CUDA/OpenCL kernels, but not functional equivalence to attention semantics.
- Volta, a 2025/2026-era equivalence checker for ML GPU kernels, is directly relevant: it analyzes PTX, works as a black-box equivalence checker, supports structured-CTA kernels, and reports successful checks for attention/FlashAttention variants including tensor-core variants. It verifies against a reference implementation, not directly against an `attn_spec`.
- Alive2 shows the translation-validation model: bounded, automatic, SMT-backed, practical for fast-moving compiler IRs; this is a good philosophical fit.
- Alive-FP and VCFloat2 show why floating-point semantics must be treated as a first-class design axis. Bitwise equality is usually the wrong spec for online softmax and reordered reductions; use real-valued equivalence first, then FP refinement/error bounds.
- PyTorch FlexAttention's BlockMask is an existing practical abstraction for block-sparse attention masks: it stores block-row counts and column indices, supports `mask_mod` predicates over `(b,h,q_idx,kv_idx)`, and distinguishes full blocks from masked blocks for performance. This is close to the kind of mask IR a verifier needs.
- Sparse attention classes from Sparse Transformer, Longformer, and BigBird are good target patterns because many are static or position-dependent: fixed/strided, local/window, global tokens, and fixed random block lists.

## Technical Decisions
| Decision | Rationale |
|----------|-----------|
| Start from block/local/causal sparse attention classes | They have structured masks that can be represented as integer predicates or block index sets. |
| Separate math equivalence from FP refinement | Online softmax/reduction reordering is mathematically equivalent over reals but not generally bitwise equivalent in IEEE floating point. |
| Propose two intermediate layers | A domain-level AttnIR captures sparse attention semantics; a kernel-effect IR captures tile/thread/memory behavior extracted from TTIR/TTGIR/PTX. |
| First implementation should be forward-only | Backward sparse attention adds more reductions, transposed mask traversal, and gradient scatter obligations; it is a second phase. |
| Reframe kernel-side analysis as symbolic interpretation | Instead of matching a pre-known kernel text, interpret TTIR/TTGIR instructions into symbolic memory effects, masks, index expressions, and reductions. |
| Treat shape/head compatibility as cross-side obligations | Values should be extracted from spec and kernel/main/IR context and compared; do not impose them as spec parser restrictions. |

## Issues Encountered
| Issue | Resolution |
|-------|------------|

## Resources
- FlashAttention paper: https://arxiv.org/abs/2205.14135
- FlashAttention NeurIPS 2022 page: https://proceedings.neurips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html
- FlashAttention-2 paper: https://arxiv.org/abs/2307.08691
- Triton compilation stages: https://pytorch.org/blog/triton-kernel-compilation-stages/
- Triton debugging/interpreter docs: https://triton-lang.org/main/programming-guide/chapter-3/debugging.html
- MLIR overview: https://mlir.llvm.org/
- GPUVerify paper: https://nchong.github.io/papers/oopsla12.pdf
- GPUVerify repo: https://github.com/mc-imperial/gpuverify
- Volta / Equivalence Checking of ML GPU Kernels: https://arxiv.org/html/2511.12638v1
- Alive2 paper: https://users.cs.utah.edu/~regehr/alive2-pldi21.pdf
- Alive-FP paper: https://people.cs.rutgers.edu/~sn349/papers/alive-fp-sas16.pdf
- VCFloat2 paper: https://www.cs.princeton.edu/~appel/papers/vcfloat2.pdf
- SMT-based Translation Validation for MLIR: https://easychair.org/publications/preprint/LjP7/open
- Tenspiler paper: https://drops.dagstuhl.de/storage/00lipics/lipics-vol313-ecoop2024/LIPIcs.ECOOP.2024.32/LIPIcs.ECOOP.2024.32.pdf
- Verified Tensor-Program Optimization: https://people.csail.mit.edu/lamanda/assets/documents/LiuPOPL2022.pdf
- PyTorch FlexAttention docs: https://docs.pytorch.org/docs/2.12/nn.attention.flex_attention.html
- PyTorch FlexAttention blog: https://pytorch.org/blog/flexattention/
- Sparse Transformer: https://arxiv.org/abs/1904.10509
- Longformer: https://arxiv.org/abs/2004.05150
- BigBird: https://arxiv.org/abs/2007.14062

## Visual/Browser Findings
- PyTorch FlexAttention docs expose a `BlockMask` object that is effectively BCSR-like for block-sparse masks: row block counts plus column block indices; this is a concrete design precedent for verifier mask IR.
- The Triton compilation-stage blog shows that Triton kernels can expose TTIR, TTGIR, LLVM IR, PTX, and CUBIN via `triton_kernel.asm[...]`, which supports a pipeline that verifies lower-level IR rather than trusting source code alone.

## Emerging System Sketch
- `attn_spec` -> AttnIR: shape/dtype/layout/head mapping, score expression, mask predicate/block list, softmax semantics, output/lse semantics, assumptions.
- Kernel code -> Kernel Effect IR: tile program with symbolic loads/stores, thread/block IDs, masks/predicates, reductions, barriers, mma/dot operations, memory spaces.
- Verifier creates obligations: mask coverage/exclusion, score equivalence, online softmax invariant, output store mapping, memory safety/race freedom, FP contract.
- Initial scope: forward block-sparse/causal/local attention with static sequence lengths and static or position-dependent block masks, no dropout, no content-dependent sparsity, no async TMA.

## User Critique to Preserve
- The current toy verifier still checks items such as `attn_ir.q_heads == attn_ir.kv_heads`, which feels wrong because these are relationships inside the spec, not directly kernel-vs-spec equivalence. If such relationships matter, they should arise as compatibility obligations between the spec and a kernel effect, not as parser assumptions.
- The intended verifier should extract facts from `attn_spec` and extract facts/effects from TTIR or a deeper IR, then compare them.
- The hard part is extracting semantics from IR. A useful direction is a symbolic interpreter/abstract executor over TTIR/TTGIR that tracks program variables, masks, pointer offsets, loaded/stored elements, reductions, and computed values.
- Desired obligations include: every output element correctly computed, no key/value contribution omitted, no extra key/value contribution included, input/output shapes align with spec, and mask semantics match.
- The diagonal toy currently compares `V -> O`, which is only valid because singleton softmax degenerates to probability 1. This should not become the general verification style.
- Target kernel-side semantics should recover attention-level effects: score computation, visible key set, softmax/online-softmax weight semantics, multiplication by V, reduction, and output store.
- Optimized kernels do not have to literally materialize score/P, but the verifier should prove their dataflow/invariants are equivalent to the spec semantics.
- TTIR `loc` metadata is useful for provenance: mapping IR ops back to source lines, explaining reports, and debugging semantic extraction. It should not be the trusted basis of proof.
- A possible future LLM-assisted mapping from source/IR to semantic roles may help with hints, but should not be part of the trusted verification core.

## Current Alignment Summary
- No blocking questions remain at this point.
- Current diagonal pipeline should be retained only as a smoke test.
- The next serious implementation is a TTIR symbolic interpreter that turns SSA ops into symbolic expressions and low-level memory effects.
- After low-level effects work, the project must move toward attention-level effects: score, mask, softmax/online-softmax, V contribution, output.

## Implementation Findings: TTIR Symbolic Interpreter MVP
- Added a lightweight TTIR symbolic interpreter that walks supported SSA ops and produces `StoreEffect` values. This is not a full MLIR parser, but it is semantics-driven per op and records unsupported operations explicitly.
- Supported TTIR ops now include constants, `tt.get_program_id`, `tt.make_range`, `tt.splat`, integer/float add/sub/mul/div, `arith.cmpi`, `arith.andi`, `arith.maxnumf`, `arith.select`, `math.exp`, simple sum `tt.reduce`, `tt.addptr`, `tt.load`, and `tt.store`.
- Diagonal TTIR now interprets to one low-level effect: `O[idx] = load(V[idx])` under guard `idx < 2048`.
- Sliding-window3 TTIR now interprets to one output store whose value expression contains Q loads, K loads for `{i, i-1, i-2}`, score reductions, scale, boundary masks, exp/div softmax normalization, V loads for `{i, i-1, i-2}`, and weighted sum.
- A low-level effect checker now compares the current concrete specs against interpreted TTIR effects. It passes for diagonal and sliding-window3, and it fails the intentionally wrong shifted-diagonal kernel that reads `V[idx+1]`.
- Phase 6 added a first structured `AttentionKernelEffectIR` lifter for sliding-window3. It extracts three `KeyContribution` records with row deltas 0/1/2, Q/K/V loads, score expressions, softmax numerator/denominator, max score, causal guards, and scale.
- Softmax/dataflow checks for sliding-window3 now use lifted AST structure for exp, denominator arity, max-subtract, score reduce, scale, visible key set, and weighted V contribution instead of only scanning the full store-value string.
- Remaining scaffold: some offset/guard equality checks still compare stringified normalized expressions. The next step is canonical symbolic algebra for affine offsets and predicates.
- Current unsupported scope is explicit: padding predicates, B/H lifting beyond the current kernels, GQA/MQA/custom head mapping, and D != Dv are not yet implemented. These are not assumed false; they are reported as unsupported until lifted from IR.
