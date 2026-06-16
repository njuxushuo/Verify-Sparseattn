#!/usr/bin/env python3
"""Run the first diagonal sparse-attention Triton kernel."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sparse_verify.config import load_diagonal_spec_instance
from sparse_verify.kernels.diagonal_attention import launch_diagonal_attention

SPEC_PATH = ROOT / "specs" / "diagonal_sparse_attention_v0.1.yaml"
BLOCK_SIZE = 256


def main() -> None:
    instance = load_diagonal_spec_instance(SPEC_PATH)
    shape = (
        instance["B"],
        instance["Hq"],
        instance["Q_CAP"],
        instance["Dv"],
    )

    torch.manual_seed(0)
    q = torch.randn(shape, device="cuda", dtype=torch.float32)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    o = launch_diagonal_attention(q, k, v, block_size=BLOCK_SIZE)
    torch.testing.assert_close(o, v, rtol=0.0, atol=0.0)
    print("diagonal kernel ok")
    print(f"spec={SPEC_PATH}")
    print(f"block_size={BLOCK_SIZE}")
    print(f"shape={tuple(o.shape)} dtype={o.dtype} max_abs_error={(o - v).abs().max().item()}")


if __name__ == "__main__":
    main()
