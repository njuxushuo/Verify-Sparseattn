"""Low-level effects extracted from TTIR."""

from __future__ import annotations

from dataclasses import dataclass

from sparse_verify.symbolic.expr import Expr, PtrExpr


@dataclass(frozen=True)
class StoreEffect:
    dst: PtrExpr
    value: Expr
    guard: Expr | None
    loc: str | None = None

    def __str__(self) -> str:
        guard = f", guard={self.guard}" if self.guard is not None else ""
        loc = f", loc={self.loc}" if self.loc is not None else ""
        return f"store({self.dst}, {self.value}{guard}{loc})"

