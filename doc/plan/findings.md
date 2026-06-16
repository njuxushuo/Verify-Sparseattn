# Findings & Decisions

## Requirements
- User wants a research investigation, not just a test strategy.
- Target: verify whether a sparse attention kernel implementation matches its declared mathematical semantics.
- Inputs imagined by user: `attn_spec` at math/semantic level and kernel implementation code, perhaps lowered to IR.
- Need assess whether an intermediate layer between spec and kernel is useful.
- Prefer focusing on a small class of sparse attention first.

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
