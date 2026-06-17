# 当前共同理解与重构计划

这份文档用于防止后续上下文丢失后再次走偏。它记录当前我们对 sparse attention semantic verify 系统的共同理解、已经做过的内容、已经纠正的错误方向，以及下一步重构计划。

## 1. 总目标

我们要做的不是普通 test，而是 verify：

```text
给定 attn_spec 声明的数学语义
给定 kernel 实现及其编译 IR
验证 kernel 实现的语义是否与 attn_spec 一致
```

核心不是比较几个随机输入输出，而是抽取两边的语义事实并比较：

```text
attn_spec -> AttentionSpecIR
kernel IR -> KernelEffectIR / AttentionKernelEffectIR
compare / prove obligations
```

## 2. 当前仓库已有内容

### Spec 侧

- 用户可复制的模板：
  [attn_spec_template_v0.1.yaml](/data0/xs/verify/attn_spec_template_v0.1.yaml)

- 第一个具体实例：
  [specs/diagonal_sparse_attention_v0.1.yaml](/data0/xs/verify/specs/diagonal_sparse_attention_v0.1.yaml)

这个 spec 当前声明 diagonal sparse attention：

```text
S(b,hq,i) = {i}
```

它是一个具体 verification instance，包含 shape、head、visibility、score、outputs 等。

### Kernel 侧

- Triton kernel：
  [src/sparse_verify/kernels/diagonal_attention.py](/data0/xs/verify/src/sparse_verify/kernels/diagonal_attention.py)

- 运行脚本：
  [scripts/run_diagonal_kernel.py](/data0/xs/verify/scripts/run_diagonal_kernel.py)

- IR dump 脚本：
  [scripts/dump_diagonal_ir.py](/data0/xs/verify/scripts/dump_diagonal_ir.py)

- TTIR/TTGIR/PTX artifacts：
  [artifacts/ir/diagonal_sparse_attention/](/data0/xs/verify/artifacts/ir/diagonal_sparse_attention)

### 已移除的旧 diagonal 专用 verifier

以下旧链路已经删除：

- `scripts/verify_diagonal.py`
- `src/sparse_verify/verifier.py`
- `src/sparse_verify/ttir.py`
- `src/sparse_verify/spec_parser.py`
- `src/sparse_verify/ir.py`

原因：这条链路使用 diagonal 专用 `FlatCopyKernelEffectIR` 和 TTIR 文本 pattern matching，容易把 `O=V` 退化 case 误认为 verifier 主线。

## 3. 已经确认的错误方向

### 错误 1：把实例值写成 verifier 限制

不能写：

```python
if B != 1:
    reject
```

`B=1` 可以是某个 spec instance 的具体值，但不应该成为 parser/verifier 的能力边界。

正确做法：

- parser 只读取并归一化 spec；
- spec well-formedness 只检查数学语义自身是否合法；
- kernel-vs-spec 的限制必须作为跨侧 obligation，而不是 parser 硬拒绝。

### 错误 2：验证 spec 内部关系，而不是 kernel-vs-spec 一致性

例如直接检查：

```text
attn_ir.q_heads == attn_ir.kv_heads
attn_ir.q_seq_len == attn_ir.kv_seq_len
```

这不是我们真正要验证的东西。GQA/MQA 下 `Hq` 和 `Hkv` 本来可以不同。

真正应该问的是：

```text
kernel 实际访问的 KV head 是否等于 spec 的 map_head(hq)
kernel 实际访问的 key/value token 是否等于 spec 的 visible set
```

### 错误 3：针对已知 kernel 做大面积 TTIR 文本匹配

旧 `ttir.py` 基本是：

```text
看到某些固定字符串 -> 认为这是 O=V
```

这不是 verify，只像针对固定 kernel 的 regression check。

正确方向是 symbolic interpretation / abstract execution。

### 错误 4：把 diagonal 的 `O=V` 当成 attention verify 代表

diagonal attention 中：

```text
S(i) = {i}
softmax over singleton => P(i,i)=1
O[i,dv] = V[i,dv]
```

所以 `O=V` 只是退化结论。它适合 smoke test，但不能代表一般 sparse attention verifier。

目标 verifier 应该验证：

```text
score
mask / visible set
softmax or online-softmax
V contribution
reduction
output store
```

而不是只验证 `src=V,dst=O`。

## 4. 正确的系统架构

### 4.1 Spec Frontend

输入：

```text
attn_spec.yaml
```

输出：

```text
AttentionSpecIR
```

应包含：

- tensor declarations：Q/K/V/O/LSE；
- shape/domain：B、Hq、Hkv、Q_LEN、KV_LEN、D、Dv；
- head mapping：MHA/MQA/GQA/custom；
- visibility：dense、token mask、block mask、sliding window、sink window；
- visible set：
  ```text
  S(b,hq,i)
  ```
- score：
  ```text
  score(b,hq,i,j)
  ```
- softmax semantics：
  ```text
  m = max score over S
  l = sum exp(score - m)
  P = exp(score - m) / l
  ```
- output semantics：
  ```text
  O[b,hq,i,dv] = sum_{j in S} P[j] * V[b,map_head(hq),j,dv]
  ```

### 4.2 Kernel IR Frontend

输入：

```text
TTIR / TTGIR / possibly PTX
```

第一阶段建议使用 TTIR，因为它保留 Triton/tensor/vector 结构，比较适合恢复算子级语义。

输出分两层：

```text
LowLevelEffectIR
AttentionKernelEffectIR
```

### 4.3 LowLevelEffectIR

这是从 TTIR symbolic interpreter 直接得到的低层 effect：

```text
IndexExpr
MaskExpr
PtrExpr
LoadExpr
StoreEffect
ReduceExpr
DotExpr
```

例子：

```text
StoreEffect(
  dst = Ptr(o_ptr, offsets),
  value = Load(Ptr(v_ptr, offsets), guard),
  guard = offsets < N_ELEMENTS
)
```

### 4.4 AttentionKernelEffectIR

这是从 LowLevelEffectIR 提升出来的 attention 语义摘要：

```text
OutputEffect:
  output_index = (b,hq,i,dv)
  used_keys = K_used(b,hq,i)
  score_expr(j) = ...
  mask_expr(j) = ...
  weight_semantics = softmax / online_softmax
  value_expr(j,dv) = V[b,hkv,j,dv]
  reduction = sum_j weight(j) * value_expr(j,dv)
```

对于 FlashAttention / online softmax，不要求 kernel materialize `P`，但需要恢复或证明等价 invariant：

```text
m_t = max score over processed keys
l_t = sum exp(score - m_t)
acc_t = sum exp(score - m_t) * V
final O = acc / l
```

## 5. TTIR Symbolic Interpreter 设计

### 5.1 为什么需要 interpreter

我们不能依赖固定文本 pattern matching。更合理的是解释 TTIR 指令，把 SSA 值映射到符号表达式。

当前 diagonal TTIR 中有：

```text
%pid = tt.get_program_id x
%offsets_0 = tt.make_range {end = 256, start = 0}
%offsets_2 = pid * 256 + offsets_0
%mask_3 = offsets_2 < 2048
%values_5 = v_ptr + offsets_2
%values_6 = tt.load values_5, mask_3
%1 = o_ptr + offsets_2
tt.store %1, %values_6, %mask_3
```

interpreter 应得到：

```text
idx = ProgramId(0) * 256 + Lane(0..255)
guard = idx < 2048
load = V_flat[idx]
store = O_flat[idx] = load under guard
```

### 5.2 SSA Environment

维护：

```text
env: SSAName -> SymbolicValue
effects: list[StoreEffect]
```

例如：

```text
%pid       -> ProgramId(axis=0)
%offsets_0 -> Range(0, 256)
%offsets_2 -> Add(Mul(ProgramId(0), 256), Range(0,256))
%mask_3    -> Lt(%offsets_2, 2048)
%values_5  -> Ptr(base=v_ptr, offset=%offsets_2)
%values_6  -> Load(ptr=%values_5, guard=%mask_3)
%1         -> Ptr(base=o_ptr, offset=%offsets_2)
```

### 5.3 第一阶段需要支持的 TTIR op

先支持：

- `arith.constant`
- `tt.get_program_id`
- `tt.make_range`
- `tt.splat`
- `arith.addi`
- `arith.muli`
- `arith.subi`
- `arith.cmpi`
- `tt.addptr`
- `tt.load`
- `tt.store`

然后再扩展：

- `tt.dot`
- `arith.addf/mulf`
- `math.exp`
- reduce max / sum
- `arith.select`
- mask fill / where
- reshape/broadcast/transpose 类操作

### 5.4 关于 `loc` 信息

TTIR 中的 `loc` 非常有用，但不能作为证明基础。

它能帮助：

- 把 IR operation 映射回 Triton 源码行；
- debugging；
- 给 verifier report 提供可读解释；
- 帮助识别某段 IR 源自哪行 `tl.load`、`tl.store`、`tl.dot`；
- 在 heuristic lifting 时提供 hint。

但它不能替代 IR 语义解释：

```text
loc 可以告诉我们“这条 IR 来自哪一行”
但不能证明“这一行语义等于 spec”
```

正确用法：

```text
symbolic interpreter 负责语义；
loc 负责 provenance / report / debug hint。
```

如果未来引入大模型辅助理解 kernel，`loc` 和源代码片段可能有帮助，但那只能作为辅助映射或解释，不应成为可信证明核心。

## 6. Verify Obligations

### 6.1 Shape / Layout

从 spec 抽取：

```text
Q/K/V/O logical shape
```

从 kernel IR 抽取：

```text
pointer base
offset expression
store/load domain
```

比较：

```text
kernel 的访问是否对应 spec 中合法 tensor element
```

### 6.2 Output Coverage

需要证明：

```text
每个 spec 要求的 O[b,hq,i,dv] 都被写
没有写 spec 范围外的 O
没有不合法重复写
```

### 6.3 Mask Coverage

需要证明：

```text
K_used(b,hq,i) == S_spec(b,hq,i)
```

包括：

- no missing key；
- no extra key；
- padding key 不参与；
- causal boundary 正确；
- block boundary 正确。

### 6.4 Score Equivalence

需要证明：

```text
score_kernel(b,hq,i,j) == score_spec(b,hq,i,j)
```

在 v0.1 里通常是：

```text
dot(Q[b,hq,i,:], K[b,map_head(hq),j,:]) * scale
```

### 6.5 Value Contribution

需要证明 kernel 使用的是正确的：

```text
V[b,map_head(hq),j,dv]
```

而不是错误 head、错误 token、错误 dv。

### 6.6 Softmax / Online Softmax

普通 softmax：

```text
P[j] = exp(score[j]) / sum_t exp(score[t])
```

online softmax：

```text
m_t, l_t, acc_t invariant
final O = acc / l
```

这里要分清 real-number equivalence 和 floating-point refinement。

## 7. 当前代码应该如何定位

### 保留

保留以下内容作为 smoke test 和环境验证：

- diagonal spec；
- Triton kernel；
- run/dump scripts；
- TTIR artifacts；
- 通过 `scripts/check_ttir_effects.py diagonal` 走统一的新 checker。

### 不继续扩展

不要继续围绕 `FlatCopyKernelEffectIR` 做 attention verifier。

不要把 `src=V,dst=O` 当成核心证明方式。

### 应该重构/新增

新增：

```text
src/sparse_verify/symbolic/
  expr.py
  ttir_interpreter.py
  analysis.py
  effects.py

src/sparse_verify/attention/
  spec_ir.py
  obligations.py
  effect_checker.py
  kernel_effect_ir.py   # Phase 6 planned
  comparator.py         # Phase 6 planned
```

旧 `ttir.py` 已删除；不要恢复这类文本 pattern matcher。

## 8. 重构计划

### Step 1：清晰标注 toy pipeline

将当前 diagonal verifier 标注为：

```text
smoke test only
```

避免后续误以为它是目标架构。

### Step 2：定义符号表达式系统

实现：

```text
Const
Var
ProgramId
Range
Add/Mul/Sub
Cmp
Ptr
Load
Store
Mask
```

### Step 3：实现 TTIR parser/interpreter MVP

先不用完整 MLIR parser，可以做一个小的 operation parser，但目标是解释 op，而不是匹配整个 kernel。

输入：

```text
diagonal_attention_kernel.ttir
```

输出：

```text
StoreEffect(dst=O_flat[idx], value=Load(V_flat[idx]), guard=idx<2048)
```

### Step 4：写 low-level comparator

比较：

```text
spec flatten output domain
kernel store domain
kernel store value
```

这个 comparator 仍然只能覆盖 diagonal/flat-copy，但它的基础是 interpreter，不是 pattern matching。

### Step 5：构造负例 kernel

例如：

```text
O[idx] = V[idx + 1]
```

期望：

```text
TTIR interpreter 抽出 value index = idx + 1
comparator fail
```

### Step 6：进入非退化 attention

选择第二个目标时，不要再选会退化成 `O=V` 的 case。

可选：

```text
每个 query attend 两个 key: S(i) = {i-1, i}
```

这样 softmax 不再是 singleton，必须开始处理：

```text
score
exp/sum
P
P * V
```

这会推动 verifier 进入真正 attention 语义。

### Step 7：从 LowLevelEffectIR 提升到 AttentionKernelEffectIR

识别：

```text
Q/K loads
dot
mask
softmax
V loads
weighted sum
O store
```

这一步是整个项目的核心难点。

## 9. Phase 5 已完成内容（2026-06-16）

当前已经完成了第一版 TTIR symbolic interpreter 和低层 effect checker。

### 9.1 新增解释器

文件：

- [src/sparse_verify/symbolic/ttir_interpreter.py](/data0/xs/verify/src/sparse_verify/symbolic/ttir_interpreter.py)
- [src/sparse_verify/symbolic/analysis.py](/data0/xs/verify/src/sparse_verify/symbolic/analysis.py)
- [scripts/interpret_ttir_effects.py](/data0/xs/verify/scripts/interpret_ttir_effects.py)

它不是完整 MLIR parser，但已经按 TTIR op 语义解释以下指令：

```text
arith.constant
tt.get_program_id
tt.make_range
tt.splat
arith.addi/addf/subi/subf/muli/mulf/divf
arith.cmpi
arith.andi
arith.maxnumf
arith.select
math.exp
tt.reduce  # 当前只识别 sum reduction
tt.addptr
tt.load
tt.store
```

重要原则：

```text
不支持的 op 会进入 unsupported_ops
不会被当作 pass
```

### 9.2 diagonal 解释结果

运行：

```bash
PYTHONPATH=src python3 scripts/interpret_ttir_effects.py diagonal
```

得到一个 store effect：

```text
store_count=1
stores_by_base={'o_ptr': 1}
loads_by_base={'v_ptr': 1}

O[idx] = load(V[idx]) under idx < 2048
```

这仍然只是 diagonal singleton softmax 的低层 effect。

### 9.3 sliding-window3 解释结果

运行：

```bash
PYTHONPATH=src python3 scripts/interpret_ttir_effects.py sliding_window3
```

得到：

```text
store_count=1
stores_by_base={'o_ptr': 1}
loads_by_base includes q_ptr, k_ptr, v_ptr
```

更重要的是，store value 中能机械抽取出：

```text
Q row:   q_ptr[row * 8 + r]
K rows:  k_ptr[row * 8 + r], k_ptr[(row-1) * 8 + r], k_ptr[(row-2) * 8 + r]
V rows:  v_ptr[row * 8 + dv], v_ptr[(row-1) * 8 + dv], v_ptr[(row-2) * 8 + dv]

score dataflow:
  reduce_sum(Q * K)
  scale by approx 1/sqrt(8)
  select(valid_j, score, -inf)
  exp(score - max)
  divide by denom
  multiply by V
  sum weighted V
```

这说明解释器已经能看到非退化 attention 的核心数据流骨架。

### 9.4 低层 effect checker

文件：

- [src/sparse_verify/attention/spec_ir.py](/data0/xs/verify/src/sparse_verify/attention/spec_ir.py)
- [src/sparse_verify/attention/obligations.py](/data0/xs/verify/src/sparse_verify/attention/obligations.py)
- [src/sparse_verify/attention/effect_checker.py](/data0/xs/verify/src/sparse_verify/attention/effect_checker.py)
- [src/sparse_verify/attention/kernel_effect_ir.py](/data0/xs/verify/src/sparse_verify/attention/kernel_effect_ir.py)
- [src/sparse_verify/attention/lifter.py](/data0/xs/verify/src/sparse_verify/attention/lifter.py)
- [scripts/check_ttir_effects.py](/data0/xs/verify/scripts/check_ttir_effects.py)

通过用例：

```bash
PYTHONPATH=src python3 scripts/check_ttir_effects.py diagonal
PYTHONPATH=src python3 scripts/check_ttir_effects.py sliding_window3
```

失败用例：

```bash
PYTHONPATH=src python3 scripts/check_ttir_effects.py \
  specs/diagonal_sparse_attention_v0.1.yaml \
  artifacts/ir/negative_shifted_diagonal_attention/negative_shifted_diagonal_attention_kernel.ttir
```

负例 kernel：

- [src/sparse_verify/kernels/negative_shifted_diagonal_attention.py](/data0/xs/verify/src/sparse_verify/kernels/negative_shifted_diagonal_attention.py)

它故意实现：

```text
O[idx] = V[idx + 1]
```

checker 会在 `diagonal_singleton_value` obligation 失败，这证明当前 pipeline 不是“看到 O store 就 pass”。

### 9.5 当前边界

现在可以说：

```text
我们已经能从 TTIR 解释出低层 memory/dataflow effect，
并对 diagonal/window3 两个具体实例做一组可计算 obligation。
```

但不能说：

```text
已经完成通用 sparse attention verifier。
```

当前 checker 的明确边界：

- padding / valid_len predicate 尚未 lifting；
- B/H > 1 的 batch/head index lifting 尚未实现；
- GQA/MQA/custom head mapping 尚未实现；
- D != Dv 的不同 vector range 尚未实现；
- sliding-window3 已有第一版结构化 `AttentionKernelEffectIR` lifter，但仍是手写 schedule lifter；
- 一些 offset/guard equality 仍使用 stringified expression，需要 canonical affine/predicate algebra；
- 还没有 SMT/定理证明或 FP refinement。

这些都是 `unsupported` 或下一阶段工作，不是默认假设它们不存在。

## 10. Phase 6 进展与计划：Attention-Level Lifting

已经新增第一版结构化 lifting：

- [src/sparse_verify/attention/kernel_effect_ir.py](/data0/xs/verify/src/sparse_verify/attention/kernel_effect_ir.py)
- [src/sparse_verify/attention/lifter.py](/data0/xs/verify/src/sparse_verify/attention/lifter.py)

对 sliding-window3，当前能从 LowLevelEffectIR 提升出：

```text
OutputEffect:
  output_index = row,dv
  query = Q[row,:]
  keys = [
    KeyContribution(j=row,   guard=row>=0, score=dot(Q[row],K[row])   * scale, value=V[row,dv]),
    KeyContribution(j=row-1, guard=row-1>=0, score=dot(Q[row],K[row-1]) * scale, value=V[row-1,dv]),
    KeyContribution(j=row-2, guard=row-2>=0, score=dot(Q[row],K[row-2]) * scale, value=V[row-2,dv]),
  ]
  weight_semantics = softmax(scores over guarded keys)
  output = sum_j weight(j) * value(j,dv)
```

现在 checker 已经基于这个结构化 IR 检查：

- visible key row deltas；
- Q/K/V load offset；
- score = reduce_sum(Q*K) * scale；
- causal guard；
- softmax numerator = exp(score - max_score)；
- denominator 包含每个 visible key 的 numerator；
- max-subtract stabilization；
- weighted V sum。

接下来仍然要比较：

```text
{row, row-1, row-2 with guard j>=0} == S_spec(i)
score_kernel(j) == score_spec(j)
value_kernel(j,dv) == value_spec(j,dv)
softmax_kernel == softmax_spec
store_kernel == O_spec
```

其中第一项当前已经在 window3 中以 row-delta set 方式实现；后续要把它一般化为符号集合比较，而不是只适用于固定 3 个 delta。

最重要的下一步：

```text
把 offset/guard 的字符串比较替换为 canonical affine expression / predicate algebra。
```

## 11. 当前无阻塞问题

目前没有阻塞性疑问。

仍需探索但不阻塞的问题：

1. 第一版 TTIR parser 是用轻量文本 parser，还是接 MLIR Python/C++ API？
2. 对 online softmax invariant，先手写规则，还是引入 SMT/定理证明？
3. 从 TTIR 还是 TTGIR 开始恢复更复杂 attention kernel？
4. 多大程度利用 `loc` 做 provenance/report？
5. 是否后续用大模型辅助 IR-to-source/semantic hint？

当前判断：

- 从 TTIR 开始；
- 先做轻量 op parser + symbolic interpreter；
- `loc` 只做 debug/provenance；
- 不引入大模型作为证明核心；
- 等 low-level interpreter 稳定后，再做 attention-level lifting。
