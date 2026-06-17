#!/usr/bin/env python3
"""Interpret TTIR files into low-level symbolic effects."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sparse_verify.symbolic.analysis import collect_loads, summarize_effects
from sparse_verify.symbolic.ttir_interpreter import interpret_ttir_file


DEFAULT_TTIR = {
    "diagonal": ROOT / "artifacts" / "ir" / "diagonal_sparse_attention" / "diagonal_attention_kernel.ttir",
    "sliding_window3": ROOT
    / "artifacts"
    / "ir"
    / "sliding_window3_attention"
    / "sliding_window3_attention_kernel.ttir",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target",
        nargs="?",
        default="diagonal",
        help="Builtin target name or path to a TTIR file. Builtins: diagonal, sliding_window3.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Print the full symbolic store value. The sliding-window3 expression is intentionally long.",
    )
    args = parser.parse_args()

    ttir_path = DEFAULT_TTIR.get(args.target, Path(args.target))
    result = interpret_ttir_file(ttir_path)
    summary = summarize_effects(result.effects)

    print(f"ttir={ttir_path}")
    print(f"status={'ok' if result.ok else 'unsupported'}")
    print(f"store_count={summary.store_count}")
    print(f"stores_by_base={summary.stores_by_base}")
    print(f"loads_by_base={summary.loads_by_base}")

    for index, effect in enumerate(result.effects):
        print(f"\nstore[{index}]")
        print(f"  dst={effect.dst}")
        print(f"  guard={effect.guard}")
        print(f"  loc={effect.loc}")
        if args.full:
            print(f"  value={effect.value}")

        loads = collect_loads(effect.value)
        seen: set[str] = set()
        print("  value_loads:")
        for load in loads:
            key = str(load)
            if key in seen:
                continue
            seen.add(key)
            print(f"    - {load}")

    if result.unsupported_ops:
        print("\nunsupported_ops:")
        for unsupported in result.unsupported_ops:
            print(f"  line {unsupported.line_no}: {unsupported.reason}")
            print(f"    {unsupported.text}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
