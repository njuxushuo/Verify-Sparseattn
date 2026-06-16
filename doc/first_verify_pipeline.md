# 第一个端到端 Verify Pipeline

当前已经串起来的输入：

- spec：[specs/diagonal_sparse_attention_v0.1.yaml](/data0/xs/verify/specs/diagonal_sparse_attention_v0.1.yaml)
- kernel：[src/sparse_verify/kernels/diagonal_attention.py](/data0/xs/verify/src/sparse_verify/kernels/diagonal_attention.py)
- TTIR：[artifacts/ir/diagonal_sparse_attention/diagonal_attention_kernel.ttir](/data0/xs/verify/artifacts/ir/diagonal_sparse_attention/diagonal_attention_kernel.ttir)
- verifier：[scripts/verify_diagonal.py](/data0/xs/verify/scripts/verify_diagonal.py)

## 当前链路

```text
spec yaml
  -> parse_diagonal_attn_spec
  -> DiagonalAttnIR

TTIR
  -> extract_flat_copy_effect_from_ttir
  -> FlatCopyKernelEffectIR

DiagonalAttnIR + FlatCopyKernelEffectIR
  -> verify_diagonal_sparse_attention
  -> proof steps
```

## 当前 AttnIR

文件：[src/sparse_verify/ir.py](/data0/xs/verify/src/sparse_verify/ir.py)

当前 spec 被归一化为：

```text
DiagonalAttnIR(
  batch=1,
  q_heads=1,
  kv_heads=1,
  q_seq_len=128,
  kv_seq_len=128,
  value_dim=16
)
```

数学含义：

```text
S(i) = {i}
P(i,i) = 1
O[0,0,i,dv] = V[0,0,i,dv]
```

## 当前 Kernel Effect IR

TTIR 被抽取为：

```text
FlatCopyKernelEffectIR(
  n_elements=2048,
  block_size=256,
  source="v_ptr",
  destination="o_ptr"
)
```

语义：

```text
forall idx in [0, 2048):
  O_flat[idx] = V_flat[idx]
```

## 当前证明

运行：

```bash
conda activate verify
python scripts/verify_diagonal.py
```

输出：

```text
verification status: pass
```

证明步骤：

1. 检查 flat-copy proof 的兼容性条件，例如 `Hq = Hkv`、`Q_CAP = KV_CAP`；
2. kernel 覆盖的 flat domain `[0,2048)` 等于 output tensor element count；
3. TTIR 模式匹配得到 `O_flat[idx] = V_flat[idx]`；
4. flat index 可还原为 `idx = (((b*Hq + hq)*Q_CAP + i)*Dv + dv)`；
5. diagonal spec 中 `S(i)={i}`，softmax 概率为 1；
6. 因此 kernel effect refine spec output。

## 当前还缺什么

这仍然只是第一个“小闭环”，还不是通用 verifier。主要缺口：

1. **正式 YAML parser / schema validator**
   当前为了避开 conda 环境缺 PyYAML，只写了临时维度读取函数。

2. **通用 AttnIR**
   当前只有 `DiagonalAttnIR`，后续需要表达 dense、local、block sparse 的 `MaskPredicate` 和 `VisibleSet`。

3. **通用 TTIR parser**
   当前 `ttir.py` 是模式匹配，不是 MLIR parser。它只识别当前 flat copy kernel。

4. **真正的 proof engine**
   当前证明是手写规则。下一步应把 index/mask obligation 转成更机械的 checker，之后再接 SMT。

5. **负例测试**
   应该构造一个错误 kernel，例如 `O[idx] = V[idx+1]` 或少写最后一个 block，确认 verifier 能 fail 并给出原因。

## 下一步建议

短期最有价值的步骤：

1. 做一个坏 kernel，验证当前 pipeline 能报 fail；
2. 把 verifier 输出改成 JSON/Markdown report；
3. 把 `DiagonalAttnIR` 推广为更通用的 `AttentionSpecIR`；
4. 支持第二个简单 spec：causal local window size = 1 或 block size = 1 的 block mask；
5. 再考虑接 Z3/cvc5 证明 mask coverage。
