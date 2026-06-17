"""Structured attention-level effects lifted from low-level TTIR effects."""

from __future__ import annotations

from dataclasses import dataclass

from sparse_verify.symbolic.effects import StoreEffect
from sparse_verify.symbolic.expr import Expr, LoadExpr


@dataclass(frozen=True)
class KeyContribution:
    """One key/value contribution to one output row."""

    row_delta: int
    guard: Expr | None
    score: Expr
    weight: Expr
    numerator: Expr
    q_load: LoadExpr
    k_load: LoadExpr
    v_load: LoadExpr
    scale: float | None


@dataclass(frozen=True)
class OutputEffect:
    """Attention-level summary for one symbolic output store."""

    store: StoreEffect
    output_row_delta: int
    contributions: tuple[KeyContribution, ...]
    denominator: Expr | None
    max_score: Expr | None


@dataclass(frozen=True)
class AttentionKernelEffectIR:
    outputs: tuple[OutputEffect, ...]
