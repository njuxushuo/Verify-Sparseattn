"""Reference Triton kernel for causal sliding-window attention with window size 3."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def sliding_window3_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    N_TOKENS: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """One program computes one query row and BLOCK_D output dimensions.

    v0.1 scope for this kernel:
      - B = Hq = Hkv = 1 in the concrete spec instance.
      - No padding: valid_len == capacity.
      - D and DV are small static constexpr values.
      - Causal left window is exactly 2, so keys are i, i-1, i-2 when valid.
    """

    row = tl.program_id(0)
    dv_offsets = tl.arange(0, BLOCK_D)
    dv_mask = dv_offsets < DV

    q_offsets = row * D + tl.arange(0, BLOCK_D)
    q_mask = tl.arange(0, BLOCK_D) < D
    q = tl.load(q_ptr + q_offsets, mask=q_mask, other=0.0)

    j0 = row
    j1 = row - 1
    j2 = row - 2
    valid0 = j0 >= 0
    valid1 = j1 >= 0
    valid2 = j2 >= 0

    k0 = tl.load(k_ptr + j0 * D + tl.arange(0, BLOCK_D), mask=q_mask & valid0, other=0.0)
    k1 = tl.load(k_ptr + j1 * D + tl.arange(0, BLOCK_D), mask=q_mask & valid1, other=0.0)
    k2 = tl.load(k_ptr + j2 * D + tl.arange(0, BLOCK_D), mask=q_mask & valid2, other=0.0)

    s0 = tl.sum(q * k0, axis=0) * SCALE
    s1 = tl.sum(q * k1, axis=0) * SCALE
    s2 = tl.sum(q * k2, axis=0) * SCALE
    neg_inf = -3.4028234663852886e38
    s0 = tl.where(valid0, s0, neg_inf)
    s1 = tl.where(valid1, s1, neg_inf)
    s2 = tl.where(valid2, s2, neg_inf)

    m01 = tl.maximum(s0, s1)
    m = tl.maximum(m01, s2)
    p0_num = tl.exp(s0 - m)
    p1_num = tl.exp(s1 - m)
    p2_num = tl.exp(s2 - m)
    denom = p0_num + p1_num + p2_num
    p0 = p0_num / denom
    p1 = p1_num / denom
    p2 = p2_num / denom

    v0 = tl.load(v_ptr + j0 * DV + dv_offsets, mask=dv_mask & valid0, other=0.0)
    v1 = tl.load(v_ptr + j1 * DV + dv_offsets, mask=dv_mask & valid1, other=0.0)
    v2 = tl.load(v_ptr + j2 * DV + dv_offsets, mask=dv_mask & valid2, other=0.0)
    out = p0 * v0 + p1 * v1 + p2 * v2

    tl.store(o_ptr + row * DV + dv_offsets, out, mask=dv_mask)


def launch_sliding_window3_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    block_d: int = 8,
) -> torch.Tensor:
    """Launch the v0.1 sliding-window3 kernel for contiguous [1,1,L,D] tensors."""

    if not q.is_cuda or not k.is_cuda or not v.is_cuda:
        raise ValueError("q, k, and v must be CUDA tensors")
    if q.ndim != 4:
        raise ValueError("current spec instance expects tensors with logical shape [B, H, L, D]")
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError("current spec instance expects Q, K, and V to share shape")
    if q.shape[0] != 1 or q.shape[1] != 1:
        raise ValueError("v0.1 sliding-window3 kernel currently handles B=H=1 instances")
    if q.shape[-1] != block_d:
        raise ValueError("v0.1 sliding-window3 kernel expects D == block_d")
    if not q.is_contiguous() or not k.is_contiguous() or not v.is_contiguous():
        raise ValueError("current launcher expects contiguous Q, K, and V")

    o = torch.empty_like(v)
    n_tokens = q.shape[2]
    d = q.shape[3]
    grid = (n_tokens,)
    sliding_window3_attention_kernel[grid](
        q,
        k,
        v,
        o,
        N_TOKENS=n_tokens,
        D=d,
        DV=d,
        SCALE=d**-0.5,
        BLOCK_D=block_d,
    )
    return o
