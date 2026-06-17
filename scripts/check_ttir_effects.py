#!/usr/bin/env python3
"""Check current spec instances against interpreted TTIR effects."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sparse_verify.attention.effect_checker import check_spec_against_ttir_effects


DEFAULTS = {
    "diagonal": (
        ROOT / "specs" / "diagonal_sparse_attention_v0.1.yaml",
        ROOT / "artifacts" / "ir" / "diagonal_sparse_attention" / "diagonal_attention_kernel.ttir",
    ),
    "sliding_window3": (
        ROOT / "specs" / "sliding_window3_attention_v0.1.yaml",
        ROOT / "artifacts" / "ir" / "sliding_window3_attention" / "sliding_window3_attention_kernel.ttir",
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target",
        nargs="?",
        default="diagonal",
        help="Builtin target name or explicit spec path. Builtins: diagonal, sliding_window3.",
    )
    parser.add_argument("ttir", nargs="?", help="TTIR path when target is an explicit spec path.")
    args = parser.parse_args()

    if args.target in DEFAULTS:
        spec_path, ttir_path = DEFAULTS[args.target]
    else:
        if args.ttir is None:
            parser.error("explicit spec path requires an explicit TTIR path")
        spec_path = Path(args.target)
        ttir_path = Path(args.ttir)

    report = check_spec_against_ttir_effects(spec_path, ttir_path)
    print(f"target={report.target}")
    print(f"status={report.status}")
    for obligation in report.obligations:
        print(f"- [{obligation.status}] {obligation.name}: {_shorten(obligation.detail)}")

    if report.status != "pass":
        raise SystemExit(1)


def _shorten(text: str, limit: int = 260) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


if __name__ == "__main__":
    main()
