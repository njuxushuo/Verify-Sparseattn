# Sparse Attention 语义验证调研备忘录

## 1. 问题定义

目标：验证一个 sparse attention kernel 是否实现了它所声明的数学语义。

这里的目标不是普通测试。测试只能说明若干样例通过；你想要的是更强的证据，例如证明、bounded proof、机器检查过的 certificate，或者至少是一组系统化的 verification obligations。

理想链路是：

```text
attn_spec -> 领域语义 IR -> kernel effect IR -> verification obligations
```

核心困难在于数学语义和 kernel 实现之间的抽象差距：

- 数学 spec 通常描述 tensor、mask、score、softmax 和 output 之间的关系。
- kernel 是 tiled parallel program，里面有向量化 load、predicate、reduction、MMA/dot、barrier、layout transform。
- 直接验证 Triton/CUDA 源码比较脆弱，因为源码不一定反映 compiler 最终执行的语义。
- 直接验证 PTX 更接近真实执行，但会丢失很多 attention 领域结构。

所以，中间层不是可有可无的工程细节，而很可能是这个工作的核心贡献。

## 2. 相关工作脉络

### FlashAttention 与 Online Softmax

[FlashAttention](https://arxiv.org/abs/2205.14135) 是一个很好的基准例子：它在数学上仍然计算 exact attention，但实现上通过 tiling 和 online softmax 大幅改变了访存与调度方式。[FlashAttention-2](https://arxiv.org/abs/2307.08691) 进一步讨论了并行划分与 online softmax 的实现结构。

这对你的 verify 系统很重要，因为 sparse attention kernel 通常也会按 KV block 流式处理。验证时可以复用类似的不变量：

```text
处理到第 t 个 KV block 后：
m_t   = 已处理 key 的 score 最大值
l_t   = sum exp(score - m_t)
acc_t = sum exp(score - m_t) * V
```

最终输出应当是 `acc_t / l_t`。如果把 dense domain 换成 sparse visited set，这就是 sparse attention 的核心语义证明结构。

### Sparse Attention 模式

第一阶段适合覆盖这些 sparse attention：

- causal block sparse；
- sliding-window / Longformer 风格局部窗口；
- global token + local window；
- Sparse Transformer 风格 fixed / strided pattern；
- BigBird 风格 local + global + 预先给定 random block list。

这些模式适合验证，因为 mask 可以表示成：

```text
M(b, h, q, k)
```

这样的整数 predicate，或者表示成 block-sparse 行结构：

```text
Blocks(b, h, q_block) -> {kv_block...}
```

第一版不建议覆盖：

- content-dependent top-k / routing sparse attention；
- learned dynamic sparsity；
- dropout；
- backward kernel；
- async TMA / warp-specialized kernel；
- correctness 强依赖未建模 compiler 行为的 kernel。

### Triton、MLIR 与 PTX 层级

Triton 编译大致会经过：

```text
Python AST -> TTIR -> TTGIR -> LLVM IR -> PTX/CUBIN
```

TTIR 和 TTGIR 是 MLIR dialect。参考：[Triton kernel compilation stages](https://pytorch.org/blog/triton-kernel-compilation-stages/)。

这意味着有两条可行路线：

- **中层路线**：从 TTIR/TTGIR 抽取 tile-level 行为。优点是保留 tensor/tile 结构，适合原型。
- **底层路线**：从 PTX 抽取行为。优点是更接近实际执行，缺点是恢复领域语义更难。

我建议第一版从 TTIR/TTGIR 入手。等 AttnIR 和 proof obligations 稳定后，再考虑 PTX 层验证。

### 形式化验证基线

[GPUVerify](https://nchong.github.io/papers/oopsla12.pdf) 可以验证 CUDA/OpenCL kernel 的 race freedom 和 barrier divergence freedom，但它不是用来证明 attention 函数语义等价的。

[Volta](https://arxiv.org/abs/2511.12638) 是最接近你问题的工作。它在 PTX 层做 ML GPU kernel equivalence checking，并覆盖了 attention / FlashAttention 类 kernel。它说明底层 kernel equivalence 是可行方向。但你的增量可以是：reference 不是另一份程序，而是显式 `attn_spec`，并且 verification obligations 专门围绕 sparse attention 的 mask、score、softmax 和 output 语义设计。

[Alive2](https://users.cs.utah.edu/~regehr/alive2-pldi21.pdf) 提供了一个重要思想：不用证明整个 compiler 永远正确，而是对单次 transformation / lowering 做 translation validation。这种思路适合你的系统。

[Kernel Contracts](https://arxiv.org/html/2604.22032v1) 也很相关。它强调 ML kernel 的 correctness contract 应明确写出 precision、shape、accumulator、tolerance、determinism、特殊值行为等。这正好对应你的 `attn_spec`。

## 3. `attn_spec` 应该是什么

`attn_spec` 不应只是一个数学公式，而应是一个 contract。它需要明确：

- shape；
- layout；
- dtype；
- score 表达式；
- mask 语义；
- softmax domain；
- output / LSE 语义；
- FP contract；
- preconditions。

一个示意版本：

```yaml
op: sparse_attention_forward
shapes:
  Q: [B, H, Q_LEN, D]
  K: [B, H, KV_LEN, D]
  V: [B, H, KV_LEN, DV]
layouts:
  Q: contiguous_bhqd
  K: contiguous_bhkd
  V: contiguous_bhkv
dtypes:
  input: bf16
  accumulator: fp32
  output: bf16
score:
  expr: dot(Q[b,h,q,:], K[b,h,k,:]) * scale + bias[b,h,q,k]
mask:
  kind: block_sparse
  block_q: 64
  block_kv: 64
  block_index: kv_blocks[b,h,q_block]
  intra_block_predicate: "q >= k"
softmax:
  domain: "k where mask(b,h,q,k)"
  stabilization: max_subtract
output:
  O[b,h,q,dv]: "sum_k softmax(score)[k] * V[b,h,k,dv]"
  LSE[b,h,q]: "log(sum_k exp(score[k]))"
fp_contract:
  math_equivalence: real
  implementation_tolerance: "relative <= eps(shape,dtype)"
preconditions:
  - D in {64,128}
  - Q_LEN % 64 == 0
  - every q row has at least one unmasked key
```

这里最关键的是 mask 语义。Sparse attention 的很多 bug 本质上不是 softmax bug，而是 mask coverage、边界 block、causal 条件、global token 或 block index 错误。

## 4. 建议的中间表示

### AttnIR：领域语义 IR

AttnIR 用来表达 attention 的数学语义，但比自然语言公式更机械化。

建议包含：

- `Tensor(name, shape, dtype, layout)`；
- `IndexVar(b, h, q, k, d)`；
- `MaskPredicate`；
- `BlockMask`；
- `ScoreExpr`；
- `SoftmaxReduce(axis=k, domain=MaskPredicate)`；
- `WeightedSum(axis=k)`；
- `OutputMap`；
- `FPContract`。

所有 sparse attention 最好归一化成如下形式：

```text
S[q,k] = score(q,k) if M(q,k), else -inf
m[q]   = max_k S[q,k]
l[q]   = sum_k exp(S[q,k] - m[q])
O[q,d] = sum_k exp(S[q,k] - m[q]) / l[q] * V[k,d]
```

对 block sparse kernel，再定义：

```text
VisitedBlocks(q_block) = block_index[q_block]
M(q,k) = block_membership(q,k) && intra_block_predicate(q,k)
```

### Kernel Effect IR：kernel 行为 IR

Kernel Effect IR 用来表达 kernel 实际做了什么。它可以从 TTIR/TTGIR/PTX 抽取。

它不一定需要建模每条指令，但必须能恢复：

- program/block/thread id；
- pointer/index map；
- Q/K/V 的 load 范围；
- load mask / predicate；
- 哪些 `(q,k)` pair 参与 score；
- score 是否被 mask 掉；
- max/sum/exp/rescale 等 softmax 更新；
- output store 写到了哪里；
- shared/global memory effect；
- barrier 和同步摘要。

这个 IR 的目的不是变成通用 GPU verifier，而是抽取 attention kernel 的语义摘要。

## 5. Verification Obligations

对 forward sparse attention kernel，建议生成这些 obligation：

### 1. Shape / layout obligation

kernel 的 pointer expression 必须映射到 `attn_spec` 声明的 tensor element。

### 2. Memory safety obligation

所有 load/store 要么 in-bounds，要么被 mask 掉。masked load 的默认值不能影响结果。

### 3. Mask coverage obligation

kernel 实际让哪些 `(q,k)` 参与计算，必须等于 spec mask：

```text
KernelVisited(q,k) <=> SpecMask(q,k)
```

### 4. Mask exclusion obligation

spec 中被 mask 掉的 key 不能通过默认值、zero fill、stale register、partial block 等路径影响结果。

### 5. Score equivalence obligation

每个被访问的 `(q,k)`，kernel 计算的 score 必须等于 spec 声明的 score：

```text
score_kernel(q,k) == score_spec(q,k)
```

### 6. Online softmax invariant

对每个 query row，处理任意 KV block prefix 后都应满足：

```text
m_t      = max score over processed keys
l_t      = sum exp(score - m_t) over processed keys
acc_t[d] = sum exp(score - m_t) * V[k,d] over processed keys
```

最终输出：

```text
O[q,d] = acc_t[d] / l_t
```

### 7. Output mapping obligation

每个 output store 必须写到正确的 `O[b,h,q,d]`。如果不是 atomic/reduction 语义，就应证明每个 output element 只被正确写一次。

### 8. Race / synchronization obligation

验证没有冲突 store，没有 barrier divergence。这里可以借鉴 GPUVerify 类工具，但需要和你的 Kernel Effect IR 接起来。

### 9. Floating-point contract obligation

建议分层处理：

- Tier A：先证明 real-valued mathematical equivalence。
- Tier B：检查 IEEE / fast-math / accumulator precision / error bound。
- Tier C：用测试做数值 tolerance 的 replay 和校准。

不要一开始追求 bitwise equality。online softmax 和 parallel reduction 通常会改变浮点计算顺序，bitwise equality 既难证明，也经常不是研究者真正想声明的语义。

## 6. 可行的 MVP 范围

我建议第一版 MVP 是：

- forward only；
- 静态 shape；
- 一个 CTA 负责固定 query block；
- block-sparse mask，block list 静态或由位置 predicate 决定；
- 支持 causal / local / global token；
- 无 dropout；
- FP16/BF16 input，FP32 accumulation；
- Triton kernel；
- 从 TTIR/TTGIR 抽取 Kernel Effect IR。

MVP pipeline：

```text
attn_spec.yaml
  -> parse / normalize to AttnIR
  -> generate canonical reference AttnIR loop

triton_kernel.py + meta-parameters
  -> compile to TTIR/TTGIR
  -> lift to Kernel Effect IR

AttnIR + Kernel Effect IR
  -> generate obligations
  -> solve integer/mask obligations with SMT
  -> prove online-softmax invariant over reals
  -> report proof certificate or counterexample
```

可用工具：

- MLIR Python/C++ API：解析 TTIR/TTGIR；
- Z3 / cvc5：整数 predicate、bounded equivalence；
- SymPy / e-graph / rewrite engine：代数归一化；
- Coq / Lean：后续可以 formalize reusable online-softmax theorem；
- Triton interpreter：用于 counterexample replay，而不是作为形式化证明基础。

## 7. 为什么这是 Verify，不是 Test

系统输出应该是：

- 已检查的 preconditions；
- 归一化后的 spec；
- 抽取出的 kernel semantic summary；
- generated proof obligations；
- 每个 obligation 的 solved / failed 状态；
- 如果失败，给出 counterexample，例如 `(b,h,q,k,d,block)`；
- FP contract 状态。

随机测试仍然有用，但角色应是：

- 复现 counterexample；
- sanity check；
- 校准数值 tolerance；
- 辅助 debug。

核心 claim 应该是 symbolic 的：对满足 preconditions 的所有输入，在指定语义层级下成立。

## 8. 研究贡献定位

可以把论文或项目贡献表述为：

> Sparse attention kernel 经常依赖非形式化的 mask 语义和复杂 tiling schedule。我们提出一个 sparse attention contract language 和 AttnIR，将优化 kernel 抽取为 tile-level effect IR，并自动验证 kernel 的 mask、score、online softmax 和 output store 行为是否 refine 所声明的数学语义。

你的新意不在于“形式化验证能做 kernel”，而在于中间桥梁：

- sparse mask 作为一等语义对象；
- 面向 sparse visited set 的 online softmax proof obligations；
- 从实际 kernel IR 抽取语义；
- 给 kernel 作者可定位的 counterexample。

## 9. 主要风险

- 任意 Triton/CUDA kernel 太宽，必须限制 kernel class。
- TTIR/TTGIR 验证会信任后续 lowering；PTX 验证更强但更难。
- 浮点 bitwise equivalence 不现实，应明确 FP contract。
- dynamic/content-dependent sparsity 需要额外证明“选择出来的 sparse set”本身符合 spec。
- backward kernel 会引入更多 reduction、scatter、transpose mask traversal，应放到第二阶段。

## 10. 推荐路线图

1. 定义 `attn_spec` 和 AttnIR，覆盖 dense、causal、local、block-sparse forward attention。
2. 实现一个最小 verifier，只验证 spec mask 与简化 tile loop 的 mask equivalence。
3. 加入 online softmax invariant 检查。
4. 从一个小 Triton block-sparse attention kernel 抽取 TTIR/TTGIR。
5. lift pointer/index expression 到 Kernel Effect IR。
6. 加入 memory safety 和 output mapping 检查。
7. 加入 real-valued score / softmax equivalence。
8. 把 FP tolerance contract 作为单独层。
9. 用真实 kernel 做 case study，输出 bug-style counterexample。

## 参考资料

- FlashAttention: https://arxiv.org/abs/2205.14135
- FlashAttention-2: https://arxiv.org/abs/2307.08691
- Sparse Transformer: https://arxiv.org/abs/1904.10509
- Longformer: https://arxiv.org/abs/2004.05150
- BigBird: https://arxiv.org/abs/2007.14062
- PyTorch FlexAttention: https://pytorch.org/blog/flexattention/
- PyTorch FlexAttention docs: https://docs.pytorch.org/docs/stable/nn.attention.flex_attention.html
- Triton compilation stages: https://pytorch.org/blog/triton-kernel-compilation-stages/
- Triton dialect docs: https://triton-lang.org/main/dialects/TritonDialect.html
- MLIR: https://mlir.llvm.org/
- GPUVerify: https://nchong.github.io/papers/oopsla12.pdf
- Volta / Equivalence Checking of ML GPU Kernels: https://arxiv.org/abs/2511.12638
- MLIR-TV: https://github.com/aqjune/mlir-tv
- SMT-Based Translation Validation for MLIR: https://easychair.org/publications/preprint/LjP7/open
- Verified Tensor-Program Optimization: https://adam.chlipala.net/papers/AtlPOPL22/
- Kernel Contracts: https://arxiv.org/html/2604.22032v1
- Daisy floating-point analysis: https://malyzajko.github.io/papers/tacas18_daisy_toolpaper.pdf
