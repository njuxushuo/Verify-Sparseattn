# Task Plan: Sparse Attention Kernel Verification Research

## Goal
调研“sparse attention 数学语义规约与 kernel 实现一致性验证”的可行性，并给出一个可落地的 verify 系统设计。

## Current Phase
Phase 4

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

## Errors Encountered
| Error | Attempt | Resolution |
|-------|---------|------------|

## Notes
- Focus on verifying a useful class first, not every sparse attention implementation.
- Treat "verify" as semantic consistency proof/evidence stronger than randomized testing.
