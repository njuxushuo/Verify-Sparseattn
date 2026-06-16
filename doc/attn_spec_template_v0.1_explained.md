# `attn_spec_template_v0.1.yaml` 说明

对应文件：[attn_spec_template_v0.1.yaml](/data0/xs/verify/attn_spec_template_v0.1.yaml)

这份 YAML 是给用户复制并填写的数学语义模板。它不要求用户声明 verifier 内部支持列表、obligation 列表、表达式解析器细节；那些属于工具实现和文档说明，不应污染用户模板。

## 1. 顶部元信息

`spec_version` 用来标识 schema 版本。后续 verifier 会根据这个字段选择解析逻辑。

`name` 是当前 attention 语义的名字，建议能体现模式，例如 `block_sparse_causal_attention`。

`description` 是自然语言描述，不参与证明。

## 2. `domains`

`domains` 定义数学语义中的逻辑维度。

`batch_size` 是 batch 数。

`query.capacity` 是 Q 张量的序列容量长度，也就是 shape 中的 query 长度。

`query.valid_len` 是每个 batch 中真实有效的 query 长度。没有 padding 时可令它等于 `Q_CAP`。

`query.num_heads` 是 query head 数，即 `Hq`。

`key_value.capacity` 是 K/V 张量的序列容量长度。

`key_value.valid_len` 是 K/V 的有效长度。

`key_value.num_heads` 是 KV head 数，即 `Hkv`。

`qk_dim` 是 Q/K 每个 head 的维度。

`value_dim` 是 V/O 每个 head 的维度。

区分 `capacity` 和 `valid_len` 是为了表达 padding：tensor 里可能有 padding token，但数学语义只允许有效 token 参与 attention。

## 3. `tensors`

`tensors` 声明 Q/K/V/O/LSE 的逻辑 shape。

这里的 shape 是数学 shape，不是内存 layout。不要在这里写 stride、contiguous、program id、tile size。

`Q[b,hq,i,r]` 表示 batch `b`、query head `hq`、query token `i`、feature `r`。

`K[b,hkv,j,r]` 和 `V[b,hkv,j,dv]` 使用 KV head `hkv` 和 key/value token `j`。

`O[b,hq,i,dv]` 是输出。

`LSE[b,hq,i]` 是可选的 logsumexp 输出。很多 forward kernel 为 backward 会输出 LSE；如果 kernel 不输出，`outputs.materialized` 里不要列它。

## 4. `head_mapping`

`head_mapping` 定义 query head 使用哪个 KV head。

`mha`：要求 `Hq = Hkv`，`map_head(hq) = hq`。

`mqa`：要求 `Hkv = 1`，所有 query head 都映射到 KV head 0。

`gqa`：要求 `Hq % Hkv = 0`，多个 query head 共享一个 KV head。

`custom`：使用 `mapping_table[hq]` 显式指定。

这个字段非常重要，因为 GQA/MQA kernel 很容易出现“数学上说共享 KV head，kernel 实际映射错 head”的问题。

## 5. `visibility`

`visibility` 是 sparse attention 最核心的部分：它定义 query token `i` 能看到哪些 key token `j`。

`type` 选择基础可见性来源：

- `dense`：所有有效 key 可见；
- `token_mask`：直接提供 token 级 bool mask；
- `block_mask`：提供 block 级 sparse mask，再映射到 token；
- `sliding_window`：局部窗口；
- `sink_window`：sink tokens + 最近窗口。

`causal: true` 表示在基础 mask 之上额外叠加 `j <= i`。

`use_sequence_lengths: true` 表示 `i` 必须在 `Lq(b)` 内，`j` 必须在 `Lkv(b)` 内。

### `token_mask`

当 `visibility.type = token_mask` 时，`token_mask[b,hq,i,j] = true` 表示 query token `i` 可以 attend key token `j`。

### `block_mask`

当 `visibility.type = block_mask` 时，先把 token index 映射到 block：

```text
qb = floor_div(i, Bq)
kb = floor_div(j, Bk)
```

然后通过 block mask 判断 `qb` 是否能看到 `kb`。

`head_binding` 定义 block mask 的 head 维含义：

- `q_head`：mask 按 query head 存；
- `kv_head`：mask 按 KV head 存；
- `shared`：所有 head 共用一份 mask。

`representation` 有两种：

- `dense_block_bool`：用一个 block 级 bool 矩阵；
- `block_index_list`：每个 query block 给出可见 KV block 列表。

`block_index_list.no_duplicates` 建议保持 true，否则同一个 KV block 重复出现会导致重复贡献，语义不再是标准 attention。

### `sliding_window`

`causal_local` 表示：

```text
i - W_left <= j <= i
```

`bidirectional_local` 表示：

```text
i - W_left <= j <= i + right_window
```

### `sink_window`

`sink_window` 表示每个 query 都能看到前 `S_sink` 个 key，同时也能看到最近 `W_recent` 范围内的 key。

### `empty_set_behavior`

`forbidden` 表示每个有效 query 的 visible set 必须非空。第一版建议保持这个设置，因为空集合 softmax 没有标准定义。

## 6. `score`

`score` 定义 attention logit。

默认语义是：

```text
score(b,hq,i,j) =
  dot(Q[b,hq,i,:], K[b,map_head(hq),j,:]) * scale
```

`scale` 通常是 `1 / sqrt(D)`。

`bias` 和 `score_mod` 第一版建议保持 `none`。如果要支持 ALiBi、softcap、RoPE 或任意 score modification，应先扩展 schema。

## 7. `softmax` 与 `outputs`

`softmax.stabilization: max_subtract` 表示使用如下数学等价形式：

```text
m = max score over visible keys
l = sum exp(score - m)
P = exp(score - m) / l
```

这和普通 softmax 等价，但更适合验证 FlashAttention/online softmax kernel。

`outputs.materialized` 表示 kernel/spec 期望真正输出哪些 tensor。默认只输出 `O`。如果 kernel 输出 LSE，可以加上：

```yaml
outputs:
  materialized:
    - "O"
    - "LSE"
```

## 8. `numeric`

`semantic_equivalence: real_equivalence` 表示第一版验证数学实数语义等价。

`fp_error_policy.mode: not_checked` 表示暂不证明完整浮点误差界。后续可以扩展为 tolerance 或 formal error bound。

这样分层的原因是：online softmax 和并行 reduction 会改变浮点运算顺序，bitwise equality 通常不是合理的第一目标。

## 9. `definitions`

`definitions` 是数学定义摘要，帮助人和工具理解上面的配置会被归一化成什么语义对象。

通常用户不需要改这里。真正需要改的一般是 `domains`、`head_mapping`、`visibility`、`score`、`outputs`。

## 10. `assumptions`

`assumptions` 是用户声明的前置条件。比如：

- 维度大于 0；
- 有效长度不超过容量；
- GQA 要求 `Hq % Hkv = 0`；
- block mask 要求 block size 大于 0；
- 每个有效 query 至少有一个 visible key。

这些是 spec 自身的 well-formedness 条件。只有这些条件成立，后续才有意义验证 kernel 是否实现了该语义。

## 用户最常修改的字段

通常只需要改：

- `name`
- `description`
- `domains`
- `head_mapping.mode`
- `visibility.type`
- `visibility.causal`
- `visibility.block_mask` / `visibility.sliding_window` / `visibility.sink_window`
- `score.scale`
- `outputs.materialized`
- `assumptions`

## 当前 v0.1 的边界

这些边界不放进用户 YAML 模板，但工具实现上第一版会先按下面范围处理：

- 只处理 forward；
- 优先处理 dense、token mask、block mask、sliding window、sink window；
- 不处理 dropout/backward；
- 不处理 RoPE、ALiBi、softcap；
- 不处理 content-dependent top-k 或 learned dynamic sparsity；
- 第一层只验证 real-number semantic equivalence；
- 完整 IEEE 浮点误差界和 PTX-level equivalence 放到后续阶段。
