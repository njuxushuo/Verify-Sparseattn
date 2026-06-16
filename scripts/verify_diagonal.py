#!/usr/bin/env python3
"""Run the first end-to-end sparse-attention semantic verification."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sparse_verify.verifier import verify_diagonal_sparse_attention


def main() -> None:
    spec_path = ROOT / "specs" / "diagonal_sparse_attention_v0.1.yaml"
    ttir_path = ROOT / "artifacts" / "ir" / "diagonal_sparse_attention" / "diagonal_attention_kernel.ttir"
    result = verify_diagonal_sparse_attention(spec_path, ttir_path)

    print(f"verification status: {result.status}")
    print(f"AttnIR: {result.attn_ir}")
    print(f"KernelEffectIR: {result.kernel_ir}")
    print("proof steps:")
    for step in result.steps:
        print(f"- [{step.status}] {step.name}: {step.detail}")

    if result.status != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

