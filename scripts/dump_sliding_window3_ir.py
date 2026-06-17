#!/usr/bin/env python3
"""Compile the sliding-window3 Triton kernel and dump compiler IR artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sparse_verify.config import load_spec_dims
from sparse_verify.kernels.sliding_window3_attention import sliding_window3_attention_kernel

SPEC_PATH = ROOT / "specs" / "sliding_window3_attention_v0.1.yaml"
OUT_DIR = ROOT / "artifacts" / "ir" / "sliding_window3_attention"


def main() -> None:
    dims = load_spec_dims(SPEC_PATH)
    shape = (dims["B"], dims["Hq"], dims["Q_CAP"], dims["Dv"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    q = torch.empty(shape, device="cuda", dtype=torch.float32)
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    o = torch.empty_like(q)
    grid = (dims["Q_CAP"],)

    compiled = sliding_window3_attention_kernel.warmup(
        q,
        k,
        v,
        o,
        N_TOKENS=dims["Q_CAP"],
        D=dims["D"],
        DV=dims["Dv"],
        SCALE=dims["D"] ** -0.5,
        BLOCK_D=dims["Dv"],
        grid=grid,
    )

    for name, content in compiled.asm.items():
        suffix = "cubin" if isinstance(content, bytes) else name
        path = OUT_DIR / f"sliding_window3_attention_kernel.{suffix}"
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(str(content), encoding="utf-8")
        print(f"wrote {path}")

    summary = OUT_DIR / "compile_summary.txt"
    summary.write_text(
        "\n".join(
            [
                "kernel=sliding_window3_attention_kernel",
                f"spec={SPEC_PATH.relative_to(ROOT)}",
                f"shape={shape}",
                "dtype=float32",
                f"grid={grid}",
                "primary_ir=ttir",
                "secondary_ir=ttgir",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {summary}")


if __name__ == "__main__":
    main()
