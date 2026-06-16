#!/usr/bin/env python3
"""Inspect Triton 3.7 JIT objects after compiling the diagonal kernel."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sparse_verify.config import load_diagonal_spec_instance
from sparse_verify.kernels.diagonal_attention import (
    diagonal_attention_kernel,
    launch_diagonal_attention,
)

SPEC_PATH = ROOT / "specs" / "diagonal_sparse_attention_v0.1.yaml"


def main() -> None:
    instance = load_diagonal_spec_instance(SPEC_PATH)
    shape = (
        instance["B"],
        instance["Hq"],
        instance["Q_CAP"],
        instance["Dv"],
    )

    q = torch.empty(shape, device="cuda", dtype=torch.float32)
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    launch_diagonal_attention(q, k, v)

    print("kernel object:", type(diagonal_attention_kernel))
    for name in [
        "cache",
        "src",
        "signature",
        "constexprs",
        "launch_metadata",
        "module",
        "fn",
    ]:
        value = getattr(diagonal_attention_kernel, name, None)
        print(f"{name}: {type(value)} {value!r}"[:2000])

    print("dir:")
    for name in dir(diagonal_attention_kernel):
        if not name.startswith("__"):
            print(name)


if __name__ == "__main__":
    main()
