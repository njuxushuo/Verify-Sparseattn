"""Spec-to-AttnIR normalization for the first diagonal case."""

from __future__ import annotations

from pathlib import Path

from sparse_verify.config import load_diagonal_spec_instance
from sparse_verify.ir import DiagonalAttnIR


def parse_diagonal_attn_spec(path: str | Path) -> DiagonalAttnIR:
    """Normalize ``diagonal_sparse_attention_v0.1.yaml`` to AttnIR."""

    dims = load_diagonal_spec_instance(path)
    return DiagonalAttnIR(
        batch=dims["B"],
        q_heads=dims["Hq"],
        kv_heads=dims["Hkv"],
        q_seq_len=dims["Q_CAP"],
        kv_seq_len=dims["KV_CAP"],
        value_dim=dims["Dv"],
    )
