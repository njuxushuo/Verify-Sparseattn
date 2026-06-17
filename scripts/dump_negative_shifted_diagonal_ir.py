#!/usr/bin/env python3
"""Dump IR artifacts for the intentionally wrong shifted diagonal kernel."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import triton

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sparse_verify.config import load_spec_dims
from sparse_verify.kernels.negative_shifted_diagonal_attention import (
    negative_shifted_diagonal_attention_kernel,
)

SPEC_PATH = ROOT / "specs" / "diagonal_sparse_attention_v0.1.yaml"
OUT_DIR = ROOT / "artifacts" / "ir" / "negative_shifted_diagonal_attention"
BLOCK_SIZE = 256


def main() -> None:
    dims = load_spec_dims(SPEC_PATH)
    shape = (dims["B"], dims["Hq"], dims["Q_CAP"], dims["Dv"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    v = torch.empty(shape, device="cuda", dtype=torch.float32)
    o = torch.empty_like(v)
    n_elements = v.numel()
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

    compiled = negative_shifted_diagonal_attention_kernel.warmup(
        v,
        o,
        N_ELEMENTS=n_elements,
        BLOCK_SIZE=BLOCK_SIZE,
        grid=grid,
    )

    for name, content in compiled.asm.items():
        suffix = "cubin" if isinstance(content, bytes) else name
        path = OUT_DIR / f"negative_shifted_diagonal_attention_kernel.{suffix}"
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(str(content), encoding="utf-8")
        print(f"wrote {path}")

    summary = OUT_DIR / "compile_summary.txt"
    summary.write_text(
        "\n".join(
            [
                "kernel=negative_shifted_diagonal_attention_kernel",
                f"spec={SPEC_PATH.relative_to(ROOT)}",
                f"shape={shape}",
                "intentional_error=reads V[idx + 1] instead of V[idx]",
                f"n_elements={n_elements}",
                f"block_size={BLOCK_SIZE}",
                f"grid={grid}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {summary}")


if __name__ == "__main__":
    main()
