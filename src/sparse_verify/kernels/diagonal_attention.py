"""Triton kernel family for the first verifier bring-up case.

The corresponding spec is ``specs/diagonal_sparse_attention_v0.1.yaml``.
For diagonal attention, each query row has exactly one visible key: j = i.
The softmax over a singleton set is 1, so the observable output is O[i, :] = V[i, :].

The JIT kernel itself is parameterized by ``N_ELEMENTS`` and ``BLOCK_SIZE``.
The current scripts read concrete shape values from the spec instance and use a
simple contiguous [B, H, L, D] layout.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def diagonal_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    N_ELEMENTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Copy V to O for singleton/diagonal sparse attention.

    ``q_ptr`` and ``k_ptr`` are part of the attention-kernel interface. They are
    intentionally unused because the diagonal spec simplifies the output to V.
    """

    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N_ELEMENTS

    values = tl.load(v_ptr + offsets, mask=mask, other=0.0)
    tl.store(o_ptr + offsets, values, mask=mask)


def launch_diagonal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    block_size: int = 256,
) -> torch.Tensor:
    """Launch the diagonal sparse-attention kernel for a concrete tensor layout.

    This launcher assumes Q/K/V are flattened-compatible logical tensors where
    V and O share the same contiguous layout. The rank check is a script/spec
    convention for the current [B, H, L, D] examples, not an inherent restriction
    of the underlying Triton kernel.
    """

    if not q.is_cuda or not k.is_cuda or not v.is_cuda:
        raise ValueError("q, k, and v must be CUDA tensors")
    if q.ndim != 4:
        raise ValueError("current spec instance expects tensors with logical shape [B, H, L, D]")
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError("current spec instance expects Q, K, and V to share shape")
    if not v.is_contiguous():
        raise ValueError("current launcher expects V to be contiguous")

    o = torch.empty_like(v)
    n_elements = v.numel()
    grid = (triton.cdiv(n_elements, block_size),)
    diagonal_attention_kernel[grid](
        q,
        k,
        v,
        o,
        N_ELEMENTS=n_elements,
        BLOCK_SIZE=block_size,
    )
    return o
