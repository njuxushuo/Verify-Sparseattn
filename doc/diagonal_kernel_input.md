# Diagonal Sparse Attention Kernel 输入说明

对应 spec：[specs/diagonal_sparse_attention_v0.1.yaml](/data0/xs/verify/specs/diagonal_sparse_attention_v0.1.yaml)

对应 Triton kernel：[src/sparse_verify/kernels/diagonal_attention.py](/data0/xs/verify/src/sparse_verify/kernels/diagonal_attention.py)

IR artifacts：[artifacts/ir/diagonal_sparse_attention/](/data0/xs/verify/artifacts/ir/diagonal_sparse_attention)

## 为什么第一个 kernel 用 Triton

第一版 verifier 需要同时满足两件事：

1. kernel 可以真实运行，方便 sanity check 和 counterexample replay；
2. kernel 可以导出中间 IR，方便后续构造 Kernel Effect IR。

Triton 正好满足这两个条件。当前环境中 `diagonal_attention_kernel.warmup(...).asm` 可以直接拿到：

- `source`
- `ttir`
- `ttgir`
- `llir`
- `ptx`
- `cubin`

第一版建议以 **TTIR** 作为 primary IR。原因是 TTIR 还保留 Triton/tensor 风格的结构，比较容易恢复：

- program id；
- vector offsets；
- load/store address；
- load/store mask；
- tensor elementwise 表达式。

TTGIR 更接近 GPU mapping，可以作为第二阶段；PTX 更接近真实执行，但第一版抽象恢复成本更高。

## 为什么 diagonal attention 的 kernel 可以只复制 V

spec 定义：

```text
S(b,hq,i) = { i }
```

因此 softmax 的 domain 只有一个元素：

```text
P(b,hq,i,i) = 1
```

所以输出退化为：

```text
O[b,hq,i,dv] = V[b,map_head(hq),i,dv]
```

当前 spec 中 `Hq = Hkv` 且 `head_mapping = mha`，因此：

```text
map_head(hq) = hq
O[b,hq,i,dv] = V[b,hq,i,dv]
```

所以第一个 kernel family 可以实现为一个参数化的 flat copy：

```text
forall linear_idx in [0, 2048):
  O[linear_idx] = V[linear_idx]
```

这个 kernel 没有显式读取 Q/K，也没有显式计算 score/softmax。它依然可以 refine spec，因为在 singleton visible set 下，Q/K/score 不影响 materialized output `O`。

## Kernel family 与 verification instance 的区别

这里需要区分三层：

1. spec：数学语义，例如 `S(i) = {i}`；
2. kernel family：可复用实现，例如 `diagonal_attention_kernel` 接收 `N_ELEMENTS` 和 `BLOCK_SIZE`；
3. main/run 脚本：一次具体验证中，根据 spec 创建 Q/K/V，并用具体 meta-parameters 调用 kernel。

当前 spec 固定：

```text
B = 1
Hq = Hkv = 1
Q_CAP = KV_CAP = 128
Dv = 16
```

`scripts/run_diagonal_kernel.py` 和 `scripts/dump_diagonal_ir.py` 从 spec 读取 shape，再选择 `BLOCK_SIZE = 256` 调用 kernel。因此当前 verify instance 的 shape 来源只有 spec，不再单独维护一份 binding。

因此这一次 verify 中的 Kernel Effect IR 是：

```text
forall idx in [0, 2048):
  O_flat[idx] = V_flat[idx]
```

Triton JIT kernel 本身并不依赖 `128` 或 `16` 这些数学维度，它只依赖 `N_ELEMENTS` 和 `BLOCK_SIZE`。`launch_diagonal_attention` 中的 rank/shape 检查是当前 main 脚本约定的 logical layout 检查，用来避免把不符合 `[B,H,L,D]` 的 tensor 错传进来。

## 当前 TTIR 关键语义

生成的 TTIR 文件：

[diagonal_attention_kernel.ttir](/data0/xs/verify/artifacts/ir/diagonal_sparse_attention/diagonal_attention_kernel.ttir)

核心模式：

```text
pid = tt.get_program_id x
offsets = pid * 256 + tt.make_range(0, 256)
mask = offsets < 2048
values = tt.load(v_ptr + offsets, mask, other=0)
tt.store(o_ptr + offsets, values, mask)
```

对应 Kernel Effect IR 可以先抽象为：

```text
KernelEffect:
  domain:
    idx = pid * 256 + lane
    0 <= idx < 2048
  read:
    V_flat[idx]
  write:
    O_flat[idx] = V_flat[idx]
```

再结合 tensor shape `[1, 1, 128, 16]`，线性 index 可以还原为：

```text
idx = (((b * Hq + hq) * Q_CAP + i) * Dv + dv)
O[b,hq,i,dv] = V[b,hq,i,dv]
```

这正好对应 spec 的 output 定义。

## 已完成的检查

运行脚本：

```bash
conda activate verify
python scripts/run_diagonal_kernel.py
python scripts/dump_diagonal_ir.py
```

结果：

- kernel 输出与 `V` 完全一致；
- 成功 dump TTIR、TTGIR、LLIR、PTX、CUBIN；
- TTIR 中只包含 `v_ptr` load 和 `o_ptr` store，没有 Q/K 访问。

## 下一步

下一步应该写第一个最小 verifier：

1. 解析 `specs/diagonal_sparse_attention_v0.1.yaml`；
2. 归一化得到 AttnIR：
   ```text
   S(i) = {i}
   O[i,dv] = V[i,dv]
   ```
3. 解析或模式匹配 TTIR；
4. 抽取 Kernel Effect IR：
   ```text
   O_flat[idx] = V_flat[idx], 0 <= idx < 2048
   ```
5. 证明二者在 shape `[1,1,128,16]` 下等价。
