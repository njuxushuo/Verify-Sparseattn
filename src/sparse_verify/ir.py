"""Tiny IR objects for the first verification pipeline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DiagonalAttnIR:
    """Normalized semantic IR for the first diagonal attention spec."""

    batch: int
    q_heads: int
    kv_heads: int
    q_seq_len: int
    kv_seq_len: int
    value_dim: int

    @property
    def output_elements(self) -> int:
        return self.batch * self.q_heads * self.q_seq_len * self.value_dim

    @property
    def value_elements(self) -> int:
        return self.batch * self.kv_heads * self.kv_seq_len * self.value_dim


@dataclass(frozen=True)
class FlatCopyKernelEffectIR:
    """Kernel effect summary for O_flat[idx] = V_flat[idx]."""

    n_elements: int
    block_size: int
    source: str = "v_ptr"
    destination: str = "o_ptr"


@dataclass(frozen=True)
class ProofStep:
    name: str
    status: str
    detail: str


@dataclass(frozen=True)
class VerificationResult:
    status: str
    attn_ir: DiagonalAttnIR
    kernel_ir: FlatCopyKernelEffectIR
    steps: list[ProofStep]
