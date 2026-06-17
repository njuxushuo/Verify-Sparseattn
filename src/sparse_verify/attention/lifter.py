"""Lift low-level TTIR effects into structured attention effects."""

from __future__ import annotations

from dataclasses import dataclass, field

from sparse_verify.attention.kernel_effect_ir import (
    AttentionKernelEffectIR,
    KeyContribution,
    OutputEffect,
)
from sparse_verify.symbolic.effects import StoreEffect
from sparse_verify.symbolic.expr import (
    BinaryOp,
    Const,
    Expr,
    LoadExpr,
    ProgramId,
    PtrExpr,
    Range,
    ReduceOp,
    SelectOp,
    UnaryOp,
    unwrap_splat,
)


@dataclass
class LiftResult:
    effect_ir: AttentionKernelEffectIR | None
    diagnostics: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.effect_ir is not None and not self.diagnostics


def lift_sliding_window_attention_effect(
    effects: list[StoreEffect],
    *,
    dim: int,
) -> LiftResult:
    """Lift the current explicit sliding-window attention kernel shape.

    The accepted structure is the one produced after interpreting the reference
    window kernel: an output store whose value is a sum of terms shaped like
    ``softmax_weight(row-delta) * V[row-delta, dv]``.
    """

    diagnostics: list[str] = []
    outputs: list[OutputEffect] = []

    for effect in effects:
        contributions: list[KeyContribution] = []
        for term in _flatten_add(effect.value):
            contribution = _lift_weighted_value_term(term, dim=dim)
            if contribution is None:
                diagnostics.append(f"could not lift weighted value term: {term}")
                continue
            contributions.append(contribution)

        if not contributions:
            diagnostics.append(f"no key contributions found for store {effect.dst}")
            continue

        first_weight = unwrap_splat(contributions[0].weight)
        denominator = _extract_denominator(first_weight)
        max_score = _extract_max_score(first_weight)
        outputs.append(
            OutputEffect(
                store=effect,
                output_row_delta=0,
                contributions=tuple(sorted(contributions, key=lambda item: item.row_delta)),
                denominator=denominator,
                max_score=max_score,
            )
        )

    if diagnostics:
        return LiftResult(effect_ir=None, diagnostics=diagnostics)
    return LiftResult(effect_ir=AttentionKernelEffectIR(outputs=tuple(outputs)))


def _lift_weighted_value_term(term: Expr, *, dim: int) -> KeyContribution | None:
    if not isinstance(term, BinaryOp) or term.op != "*":
        return None

    lhs, rhs = term.lhs, term.rhs
    v_load = _as_load_from_base(rhs, "v_ptr")
    weight = lhs
    if v_load is None:
        v_load = _as_load_from_base(lhs, "v_ptr")
        weight = rhs
    if v_load is None:
        return None

    row_delta = _row_delta_from_offset(v_load.ptr.offset, dim)
    if row_delta is None:
        return None

    numerator = _extract_softmax_numerator(unwrap_splat(weight))
    if numerator is None:
        return None

    score = _extract_score_from_numerator(numerator)
    if score is None:
        return None

    score_core = score.true_value if isinstance(score, SelectOp) else score
    q_load, k_load, scale = _extract_scaled_dot(score_core)
    if q_load is None or k_load is None:
        return None

    return KeyContribution(
        row_delta=row_delta,
        guard=score.condition if isinstance(score, SelectOp) else None,
        score=score,
        weight=weight,
        numerator=numerator,
        q_load=q_load,
        k_load=k_load,
        v_load=v_load,
        scale=scale,
    )


def _extract_softmax_numerator(weight: Expr) -> Expr | None:
    if not isinstance(weight, BinaryOp) or weight.op != "/":
        return None
    numerator = weight.lhs
    if isinstance(numerator, UnaryOp) and numerator.op == "exp":
        return numerator
    return None


def _extract_denominator(weight: Expr) -> Expr | None:
    if isinstance(weight, BinaryOp) and weight.op == "/":
        return weight.rhs
    return None


def _extract_max_score(weight: Expr) -> Expr | None:
    numerator = _extract_softmax_numerator(weight)
    if not isinstance(numerator, UnaryOp):
        return None
    value = numerator.value
    if isinstance(value, BinaryOp) and value.op == "-":
        return value.rhs
    return None


def _extract_score_from_numerator(numerator: Expr) -> Expr | None:
    if not isinstance(numerator, UnaryOp) or numerator.op != "exp":
        return None
    exp_arg = numerator.value
    if isinstance(exp_arg, BinaryOp) and exp_arg.op == "-":
        return exp_arg.lhs
    return None


def _extract_scaled_dot(score_core: Expr) -> tuple[LoadExpr | None, LoadExpr | None, float | None]:
    if not isinstance(score_core, BinaryOp) or score_core.op != "*":
        return None, None, None

    reduce_expr: Expr | None = None
    scale: float | None = None
    if isinstance(score_core.lhs, ReduceOp):
        reduce_expr = score_core.lhs
        scale = _const_float(score_core.rhs)
    elif isinstance(score_core.rhs, ReduceOp):
        reduce_expr = score_core.rhs
        scale = _const_float(score_core.lhs)
    if not isinstance(reduce_expr, ReduceOp):
        return None, None, None

    product = reduce_expr.value
    if not isinstance(product, BinaryOp) or product.op != "*":
        return None, None, scale

    q_load = _as_load_from_base(product.lhs, "q_ptr") or _as_load_from_base(product.rhs, "q_ptr")
    k_load = _as_load_from_base(product.lhs, "k_ptr") or _as_load_from_base(product.rhs, "k_ptr")
    return q_load, k_load, scale


def _flatten_add(expr: Expr) -> list[Expr]:
    if isinstance(expr, BinaryOp) and expr.op == "+":
        return [*_flatten_add(expr.lhs), *_flatten_add(expr.rhs)]
    return [expr]


def _as_load_from_base(expr: Expr, base: str) -> LoadExpr | None:
    if isinstance(expr, LoadExpr) and expr.ptr.base == base:
        return expr
    return None


def _const_float(expr: Expr) -> float | None:
    if isinstance(expr, Const) and isinstance(expr.value, (int, float)):
        return float(expr.value)
    return None


def _row_delta_from_offset(offset: Expr, dim: int) -> int | None:
    """Return delta for offsets shaped like ``(pid.x - delta) * dim + lane``."""

    if not isinstance(offset, BinaryOp) or offset.op != "+":
        return None
    lhs = offset.lhs
    rhs = offset.rhs
    if not isinstance(rhs, Range) or rhs.start != 0 or rhs.end != dim:
        return None
    if not isinstance(lhs, BinaryOp) or lhs.op != "*":
        return None
    if not isinstance(lhs.rhs, Const) or lhs.rhs.value != dim:
        return None
    return _delta_from_row_expr(lhs.lhs)


def _delta_from_row_expr(expr: Expr) -> int | None:
    expr = unwrap_splat(expr)
    if isinstance(expr, ProgramId) and expr.axis == "x":
        return 0
    if (
        isinstance(expr, BinaryOp)
        and expr.op == "-"
        and isinstance(expr.lhs, ProgramId)
        and expr.lhs.axis == "x"
        and isinstance(expr.rhs, Const)
        and isinstance(expr.rhs.value, int)
    ):
        return expr.rhs.value
    return None
