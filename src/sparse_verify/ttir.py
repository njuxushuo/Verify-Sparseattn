"""TTIR-to-KernelEffectIR extraction for the first diagonal case."""

from __future__ import annotations

import re
from pathlib import Path

from sparse_verify.ir import FlatCopyKernelEffectIR


def extract_flat_copy_effect_from_ttir(path: str | Path) -> FlatCopyKernelEffectIR:
    """Extract the current diagonal kernel effect from TTIR.

    This is deliberately a small pattern matcher, not a general MLIR parser.
    It recognizes the TTIR shape emitted by ``diagonal_attention_kernel``:

    - offsets = pid * BLOCK_SIZE + make_range(0, BLOCK_SIZE)
    - mask = offsets < N_ELEMENTS
    - load from v_ptr + offsets
    - store to o_ptr + offsets with the loaded values
    """

    text = Path(path).read_text(encoding="utf-8")
    block_size = _extract_block_size(text)
    n_elements = _extract_n_elements(text)

    required_patterns = {
        "program_id": r"tt\.get_program_id x",
        "range": rf"tt\.make_range {{end = {block_size} : i32, start = 0 : i32}}",
        "mask_compare": r"arith\.cmpi slt, %offsets_2, %mask",
        "v_splat": r"tt\.splat %v_ptr",
        "v_addptr": r"tt\.addptr %values_4, %offsets_2",
        "load": r"tt\.load %values_5, %mask_3",
        "o_splat": r"tt\.splat %o_ptr",
        "o_addptr": r"tt\.addptr %0, %offsets_2",
        "store": r"tt\.store %1, %values_6, %mask_3",
    }
    missing = [name for name, pattern in required_patterns.items() if not re.search(pattern, text)]
    if missing:
        raise ValueError(f"TTIR does not match flat-copy effect pattern; missing: {missing}")

    return FlatCopyKernelEffectIR(n_elements=n_elements, block_size=block_size)


def _extract_block_size(text: str) -> int:
    match = re.search(r"%c(\d+)_i32 = arith\.constant \d+ : i32", text)
    if not match:
        raise ValueError("could not extract BLOCK_SIZE from TTIR")
    return int(match.group(1))


def _extract_n_elements(text: str) -> int:
    match = re.search(r"%mask = arith\.constant dense<(\d+)> : tensor<\d+xi32>", text)
    if not match:
        raise ValueError("could not extract N_ELEMENTS from TTIR")
    return int(match.group(1))

