#!/usr/bin/env python3
"""Compile the diagonal Triton kernel and dump compiler IR artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import triton

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sparse_verify.config import load_diagonal_spec_instance
from sparse_verify.kernels.diagonal_attention import diagonal_attention_kernel

SPEC_PATH = ROOT / "specs" / "diagonal_sparse_attention_v0.1.yaml"
OUT_DIR = ROOT / "artifacts" / "ir" / "diagonal_sparse_attention"
BLOCK_SIZE = 256
PRIMARY_IR = "ttir"
SECONDARY_IR = "ttgir"


def main() -> None:
    instance = load_diagonal_spec_instance(SPEC_PATH)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    shape = (
        instance["B"],
        instance["Hq"],
        instance["Q_CAP"],
        instance["Dv"],
    )
    q = torch.empty(shape, device="cuda", dtype=torch.float32)
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    o = torch.empty_like(q)
    n_elements = v.numel()
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

    compiled = diagonal_attention_kernel.warmup(
        q,
        k,
        v,
        o,
        N_ELEMENTS=n_elements,
        BLOCK_SIZE=BLOCK_SIZE,
        grid=grid,
    )

    for name, content in compiled.asm.items():
        suffix = "cubin" if isinstance(content, bytes) else name
        path = OUT_DIR / f"diagonal_attention_kernel.{suffix}"
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(str(content), encoding="utf-8")
        print(f"wrote {path}")

    summary = OUT_DIR / "compile_summary.txt"
    summary.write_text(
        "\n".join(
            [
                "kernel=diagonal_attention_kernel",
                f"spec={SPEC_PATH.relative_to(ROOT)}",
                f"shape={shape}",
                "dtype=float32",
                f"n_elements={n_elements}",
                f"block_size={BLOCK_SIZE}",
                f"grid={grid}",
                f"primary_ir={PRIMARY_IR}",
                f"secondary_ir={SECONDARY_IR}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {summary}")


if __name__ == "__main__":
    main()
