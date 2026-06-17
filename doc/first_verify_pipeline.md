# 第一个端到端 Verify Pipeline（已迁移）

> 本文记录 diagonal bring-up 链路的当前状态。最初那条 `verify_diagonal.py -> verifier.py -> ttir.py` 的 diagonal 专用 proof/pattern-matching 链路已经移除，避免后续继续沿着错误方向扩展。

## 当前保留的 diagonal 输入

- spec：[specs/diagonal_sparse_attention_v0.1.yaml](/data0/xs/verify/specs/diagonal_sparse_attention_v0.1.yaml)
- kernel：[src/sparse_verify/kernels/diagonal_attention.py](/data0/xs/verify/src/sparse_verify/kernels/diagonal_attention.py)
- TTIR：[artifacts/ir/diagonal_sparse_attention/diagonal_attention_kernel.ttir](/data0/xs/verify/artifacts/ir/diagonal_sparse_attention/diagonal_attention_kernel.ttir)

diagonal 仍然有价值，但只作为一个最小实例：

```text
S(i) = {i}
softmax over singleton => P(i,i)=1
O[i,dv] = V[i,dv]
```

这个退化结论不能代表一般 sparse attention verify。

## 当前验证入口

运行 kernel：

```bash
conda activate verify
python scripts/run_diagonal_kernel.py
```

dump IR：

```bash
conda activate verify
python scripts/dump_diagonal_ir.py
```

解释 TTIR 低层 effect：

```bash
PYTHONPATH=src python3 scripts/interpret_ttir_effects.py diagonal
```

当前解释结果应包含：

```text
store_count=1
stores_by_base={'o_ptr': 1}
loads_by_base={'v_ptr': 1}
O[idx] = load(V[idx]) under idx < 2048
```

通过新 checker 验证：

```bash
PYTHONPATH=src python3 scripts/check_ttir_effects.py diagonal
```

## 已删除的旧链路

以下文件已删除：

- `scripts/verify_diagonal.py`
- `src/sparse_verify/verifier.py`
- `src/sparse_verify/ttir.py`
- `src/sparse_verify/spec_parser.py`
- `src/sparse_verify/ir.py`

删除原因：

```text
旧链路使用 diagonal 专用的 FlatCopyKernelEffectIR 和 TTIR 文本 pattern matching。
它会鼓励把 diagonal 的 O=V 退化语义当成 verify 主线，
也容易混淆 spec-internal check 与 kernel-vs-spec obligation。
```

现在 diagonal 只通过统一的新链路：

```text
attn_spec
  -> SlidingWindowSpecIR / AttentionSpecIR scaffold

TTIR
  -> symbolic interpreter
  -> LowLevelEffectIR
  -> checker / future AttentionKernelEffectIR lifting
```

## 负例

负例 kernel：

- [src/sparse_verify/kernels/negative_shifted_diagonal_attention.py](/data0/xs/verify/src/sparse_verify/kernels/negative_shifted_diagonal_attention.py)

它故意实现：

```text
O[idx] = V[idx + 1]
```

验证命令：

```bash
PYTHONPATH=src python3 scripts/check_ttir_effects.py \
  specs/diagonal_sparse_attention_v0.1.yaml \
  artifacts/ir/negative_shifted_diagonal_attention/negative_shifted_diagonal_attention_kernel.ttir
```

预期结果是 fail，失败点为 `diagonal_singleton_value`。
