# IR 语义抽取与 Verify 设计纠偏

## 背景

历史上仓库里的 `verify_diagonal.py` 曾经打通了一个 toy pipeline，但它和目标 verifier 有明显差距：

```text
spec -> DiagonalAttnIR
TTIR -> FlatCopyKernelEffectIR
二者比较
```

这个闭环说明文件路径、Triton 编译、TTIR 读取可以工作，但旧 verifier 的两个问题很大：

1. 它还在检查一些 spec 内部关系，例如 `Hq == Hkv`、`Q_CAP == KV_CAP`；
2. 它通过针对当前 kernel 的大面积 TTIR pattern matching 得到 kernel effect。

这不是最终目标。最终目标应该是：

```text
从 attn_spec 抽取数学语义事实
从 kernel IR 抽取实现语义事实
比较二者是否一致
```

## 应该比较什么

至少需要比较这些内容：

1. **Shape / layout**
   - spec 声明 Q/K/V/O 的逻辑 shape；
   - kernel IR 中 pointer 参数、线性 index、store domain 应能对应这些 tensor；
   - 需要确认输出元素数量、每个输出元素的写入位置与 spec 一致。

2. **Output coverage**
   - 每个 spec 要求的 `O[b,hq,i,dv]` 都被 kernel 写出；
   - 没有写出 spec 范围之外的输出；
   - 如果有重复写，需要证明是合法 reduction/atomic 或值一致。

3. **Mask / visible set**
   - spec 给出 `S(b,hq,i)`；
   - kernel IR 应抽取出实际参与贡献的 key 集合 `K_used(b,hq,i)`；
   - obligation 是：
     ```text
     K_used(b,hq,i) == S(b,hq,i)
     ```

4. **No extra / no missing contribution**
   - spec 可见的 key 不能少算；
   - spec 不可见的 key 不能多算；
   - partial block、padding、causal boundary 都要进入这个 obligation。

5. **Score/value contribution**
   - 对每个参与贡献的 `(q,k)`，kernel 计算的 score 是否等于 spec；
   - kernel 加权求和是否使用正确的 `V[b,map_head(hq),k,dv]`。

6. **Softmax / online softmax**
   - dense materialized softmax 或 online softmax 都应归约到同一个语义：
     ```text
     m = max score over S
     l = sum exp(score - m) over S
     acc = sum exp(score - m) * V over S
     O = acc / l
     ```

## 关于 diagonal toy 的重要纠偏

当前 diagonal attention 的 toy kernel 退化成了：

```text
O_flat[idx] = V_flat[idx]
```

这只在 `S(i) = {i}` 的 singleton softmax 场景下成立。它可以作为 smoke test，证明“能跑 Triton、能 dump TTIR、能读到 store effect”，但它不代表 attention verifier 的核心能力。

更接近目标的验证对象不应该只是：

```text
src tensor 是 V，dst tensor 是 O
```

而应该是：

```text
对每个输出 O[b,hq,i,dv]：
  kernel 实际使用了哪些 key j
  对每个 j 如何计算 score(b,hq,i,j)
  如何形成 softmax 权重或 online-softmax 等价状态
  如何把权重乘到 V[b,map_head(hq),j,dv]
  如何归约并写入 O[b,hq,i,dv]
```

也就是说，即使某些优化 kernel 不显式 materialize score/P，Kernel Effect IR 也应该尽量恢复到 attention 语义层：

```text
OutputEffect:
  output = O[b,hq,i,dv]
  visible_keys = K_used(b,hq,i)
  score_expr(j) = ...
  weight_semantics = softmax(score_expr over K_used)
  value_expr(j,dv) = V[...]
  reduction = sum_j weight(j) * value_expr(j,dv)
```

对于 FlashAttention/online softmax，kernel effect 可以不写成 materialized `P`，但至少要能抽象为：

```text
m_t, l_t, acc_t invariant over processed keys
final O = acc / l
```

如果 verifier 最终只能证明 `V -> O`，那它验证的不是 attention 语义，而是一个特殊退化 case。

## 不应该做什么

不应该把某个实例里的值变成 verifier 能力限制，例如：

```python
if B != 1: reject
```

除非 spec 本身声明了 `B=1`，否则 parser 不该假设它。

也不应该把“某个 proof 为了简化需要的条件”混进 parser。比如 flat-copy diagonal kernel 只有在某些 shape/layout/head mapping 下才能直接证明等价，那么这应当是 kernel-vs-spec 的 compatibility obligation，而不是 spec parser 拒绝。

更重要的是，不应该对一个已知 kernel 做大面积文本 pattern matching，然后宣布 verify。那更像 regression test，不是语义验证。

## IR 语义抽取方向

### 方案 A：TTIR 符号解释器

TTIR 的优点是保留了 Triton 的 tensor/vector 结构。当前 diagonal kernel 的 TTIR 里可以看到：

```text
pid = tt.get_program_id x
offsets = pid * BLOCK_SIZE + tt.make_range(0, BLOCK_SIZE)
mask = offsets < N_ELEMENTS
load(v_ptr + offsets, mask)
store(o_ptr + offsets, values, mask)
```

一个更合理的 extractor 应该解释这些指令，而不是匹配整段文本：

```text
SSA env:
  %pid       -> ProgramId(axis=0)
  %range     -> Range(0, BLOCK_SIZE)
  %offsets   -> pid * BLOCK_SIZE + range
  %mask      -> offsets < N_ELEMENTS
  %v_addr    -> Ptr(v_ptr, offsets)
  %values    -> Load(v_addr, mask)
  %o_addr    -> Ptr(o_ptr, offsets)
  Store(o_addr, values, mask)
```

最后输出 Kernel Effect IR：

```text
StoreEffect(
  dst = O_flat[idx],
  value = V_flat[idx],
  guard = 0 <= idx < N_ELEMENTS,
  idx = pid * BLOCK_SIZE + lane
)
```

这仍然是一个小解释器，但比 pattern matching 强得多。

注意：这个 flat `StoreEffect` 只是最低层 memory effect。对于真正的 attention kernel，解释器不能停在 store/load 层，还需要继续识别 higher-level dataflow：

```text
load Q/K -> dot -> scale/bias/mask -> exp/max/sum -> multiply V -> store O
```

第一阶段可以从 memory effect 开始，但路线必须朝 `AttentionKernelEffectIR` 走，而不是永远停留在 `StoreEffect`。

### 方案 B：TTGIR 符号解释器

TTGIR 更接近 GPU mapping，会包含 blocked layout、warps、CTA 信息。它适合后续验证并行映射、thread coverage、race/synchronization。

缺点是抽象更复杂。第一版可先用 TTIR 抽取算子级 effect，再用 TTGIR/PTX 做第二层可信度提升。

### 方案 C：LLVM/PTX 层符号执行

优点是更接近实际执行，类似 Volta 的路线。

缺点是：

- pointer/index 信息更低层；
- tensor/tile 结构丢失更多；
- 恢复 attention 语义更难。

这更适合作为后续强化，而不是第一版。

## 推荐下一步

不要恢复或扩展旧 `verify_diagonal.py` 的手写 proof。更好的路线是：

1. 旧 diagonal 专用链路已经删除；diagonal 应通过 `check_ttir_effects.py diagonal` 走统一 symbolic interpreter/checker。

2. 定义两层 kernel effect：
   ```text
   LowLevelEffect:
   StoreEffect(dst, value, guard)
   LoadExpr(ptr, index, guard)
   IndexExpr(pid/lane/arith)

   AttentionKernelEffect:
   OutputEffect(output_index, visible_keys, score_expr, weight_semantics, value_expr, reduction)
   ```

3. 写一个最小 TTIR symbolic interpreter，支持当前需要的指令：
   - `arith.constant`
   - `tt.get_program_id`
   - `tt.make_range`
   - `tt.splat`
   - `arith.muli`
   - `arith.addi`
   - `arith.cmpi`
   - `tt.addptr`
   - `tt.load`
   - `tt.store`

4. 用解释器从 diagonal TTIR 抽取 low-level effect：
   ```text
   Store(O_flat[offsets], Load(V_flat[offsets]), offsets < 2048)
   ```

5. 从 spec 抽取 semantic output effect：
   ```text
   RequiredOutput(O[b,hq,i,dv] = V[b,map_head(hq),i,dv])
   ```

6. 做一个比较器：
   - flatten spec output domain；
   - flatten kernel store domain；
   - 比较 guard、index map、source tensor。

7. 但下一类非退化 attention 必须开始抽取 score/softmax/V contribution，而不是只比较 `src=V,dst=O`。

8. 再构造一个负例 kernel：
   ```text
   O[idx] = V[idx + 1]
   ```
   验证 extractor 能抽出 `idx + 1`，comparator 能 fail。

## 旧 toy verifier 的定位

旧 `verify_diagonal.py` 曾经只能视为：

```text
toy closure / smoke test
```

它证明不了“普遍 sparse attention kernel 与 spec 一致”，也不代表目标方法就是比较 `src=V,dst=O`。现在它已经被删除。接下来真正有价值的是：

1. 继续扩展 symbolic interpretation；
2. 设计 `AttentionKernelEffectIR`，能够表达 score、mask、softmax/online-softmax、V contribution、output。
