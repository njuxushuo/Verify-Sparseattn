# Task Plan: Sparse Attention Kernel Verification Research

## Goal
调研“sparse attention 数学语义规约与 kernel 实现一致性验证”的可行性，并给出一个可落地的 verify 系统设计。

## Current Phase
Phase 6

## Phases

### Phase 1: Requirements & Discovery
- [x] Capture user intent and constraints
- [x] Gather relevant literature and tools
- [x] Document early findings in findings.md
- **Status:** complete

### Phase 2: Feasibility Analysis
- [x] Identify verifiable sparse attention subclasses
- [x] Identify hard boundaries: floating point, data-dependent sparsity, vendor IR
- [x] Compare verification strategies
- **Status:** complete

### Phase 3: Architecture Proposal
- [x] Define proposed intermediate layer
- [x] Define inputs, pipeline, proof obligations, and outputs
- [x] Sketch MVP scope and implementation roadmap
- **Status:** complete

### Phase 4: Delivery
- [x] Review notes
- [x] Produce concise Chinese research memo with citations
- **Status:** complete

### Phase 3b: Verification Design Correction
- [x] Record user critique of the toy verifier
- [x] Reframe verifier as spec-vs-kernel semantic comparison, not spec-internal checks
- [x] Design a more general IR extraction strategy
- [x] Define next implementation target
- **Status:** complete

### Phase 5: Symbolic Interpreter Refactor
- [x] Mark toy verifier as smoke test in code/doc
- [x] Define symbolic expression and low-level effect IR
- [x] Implement TTIR op parser/interpreter MVP
- [x] Extract StoreEffect from diagonal TTIR by interpretation, not kernel-specific pattern matching
- [x] Build a low-level comparator and negative kernel case
- **Status:** complete

### Phase 6: Attention-Level Lifting
- [x] Replace softmax/dataflow substring checks with structured expression analysis for sliding-window3
- [x] Lift sliding-window3 low-level effects into `AttentionKernelEffectIR`
- [x] Compare lifted visible key set with spec `S(b,hq,i)` as a row-delta set obligation
- [x] Add explicit unsupported reports for padding, B/H > 1, GQA/MQA, and D != Dv until those are implemented
- [ ] Replace remaining stringified offset/guard comparisons with canonical symbolic algebra
- [ ] Generalize the lifter beyond the hand-written sliding-window3 schedule
- **Status:** in_progress

## Key Questions
1. 数学层 attn_spec 和 kernel/IR 之间应放什么中间表示？
2. 哪些 sparse attention 类别最适合作为首个 verify 目标？
3. 形式化验证到什么程度可行：完全证明、翻译验证、符号等价、还是 bounded verification？
4. 应如何处理 softmax、online softmax、浮点误差和 masking？
5. 从 Triton/CUDA/MLIR/LLVM/PTX 哪一层抽取语义最实际？

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| Use planning files | The task is research-heavy and likely needs many searches and synthesis steps. |
| Write a standalone memo | The final answer should be concise, while the full research details should remain in the workspace. |
| Do not treat instance-specific values as verifier limits | The verifier should compare spec semantics with extracted kernel semantics; it should not hard-code values like B=1 or require Hq=Hkv unless that follows from the kernel/spec comparison obligation. |
| Avoid large kernel-specific TTIR pattern matching | Pattern matching a known kernel is not the intended verification approach; the extraction should interpret enough TTIR/IR semantics to recover read/write/effect/coverage information. |
| Treat `loc` as provenance, not proof | TTIR loc metadata can map IR ops back to Triton source lines for debugging/reporting, but semantic verification must rely on IR interpretation. |
| Diagonal verifier is smoke test only | The `O=V` proof is a singleton-softmax degeneration and should not guide the general attention verifier design. |

## Errors Encountered
| Error | Attempt | Resolution |
|-------|---------|------------|

## Notes
- Focus on verifying a useful class first, not every sparse attention implementation.
- Treat "verify" as semantic consistency proof/evidence stronger than randomized testing.
- User expects the verifier to extract concrete/symbolic facts from both attn_spec and kernel IR, then compare them.
- Important obligations include element coverage, no extra/missing K/V contributions, shape/layout consistency, output correctness, and mask semantics.
- Current implementation target is structured attention-level lifting from interpreted TTIR effects; avoid returning to hand-written diagonal proof logic.
