"""Intentionally wrong diagonal-attention kernel for verifier sanity checks."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def negative_shifted_diagonal_attention_kernel(
    v_ptr,
    o_ptr,
    N_ELEMENTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Wrong effect: O[idx] = V[idx + 1] where the shifted read is in bounds."""

    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    store_mask = offsets < N_ELEMENTS
    read_offsets = offsets + 1
    read_mask = read_offsets < N_ELEMENTS
    values = tl.load(v_ptr + read_offsets, mask=read_mask, other=0.0)
    tl.store(o_ptr + offsets, values, mask=store_mask)
