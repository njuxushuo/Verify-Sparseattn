#!/usr/bin/env python3
"""Run the sliding-window3 sparse-attention Triton kernel."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sparse_verify.config import load_spec_dims
from sparse_verify.kernels.sliding_window3_attention import launch_sliding_window3_attention

SPEC_PATH = ROOT / "specs" / "sliding_window3_attention_v0.1.yaml"


def reference_sliding_window3(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    bsz, heads, n_tokens, d = q.shape
    out = torch.empty_like(v)
    scale = d**-0.5
    for b in range(bsz):
        for h in range(heads):
            for i in range(n_tokens):
                start = max(0, i - 2)
                keys = torch.arange(start, i + 1, device=q.device)
                scores = (q[b, h, i, :] * k[b, h, keys, :]).sum(dim=-1) * scale
                probs = torch.softmax(scores, dim=0)
                out[b, h, i, :] = (probs[:, None] * v[b, h, keys, :]).sum(dim=0)
    return out


def main() -> None:
    dims = load_spec_dims(SPEC_PATH)
    shape = (dims["B"], dims["Hq"], dims["Q_CAP"], dims["Dv"])

    torch.manual_seed(1)
    q = torch.randn(shape, device="cuda", dtype=torch.float32)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    actual = launch_sliding_window3_attention(q, k, v, block_d=dims["Dv"])
    expected = reference_sliding_window3(q, k, v)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    print("sliding-window3 kernel ok")
    print(f"spec={SPEC_PATH}")
    print(f"shape={tuple(actual.shape)} dtype={actual.dtype} max_abs_error={(actual - expected).abs().max().item()}")


if __name__ == "__main__":
    main()
