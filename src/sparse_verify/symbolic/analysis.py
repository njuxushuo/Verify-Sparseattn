"""Analysis helpers over symbolic TTIR expressions."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from sparse_verify.symbolic.effects import StoreEffect
from sparse_verify.symbolic.expr import (
    BinaryOp,
    Const,
    Expr,
    LoadExpr,
    PtrExpr,
    ReduceOp,
    SelectOp,
    UnaryOp,
)


@dataclass
class EffectSummary:
    store_count: int
    stores_by_base: dict[str, int] = field(default_factory=dict)
    loads_by_base: dict[str, int] = field(default_factory=dict)


def summarize_effects(effects: Iterable[StoreEffect]) -> EffectSummary:
    summary = EffectSummary(store_count=0)
    for effect in effects:
        summary.store_count += 1
        summary.stores_by_base[effect.dst.base] = summary.stores_by_base.get(effect.dst.base, 0) + 1
        for load in collect_loads(effect.value):
            summary.loads_by_base[load.ptr.base] = summary.loads_by_base.get(load.ptr.base, 0) + 1
    return summary


def collect_loads(expr: Expr) -> list[LoadExpr]:
    loads: list[LoadExpr] = []
    _collect_loads(expr, loads)
    return loads


def collect_constants(expr: Expr) -> list[Const]:
    constants: list[Const] = []
    _collect_constants(expr, constants)
    return constants


def _collect_loads(expr: Expr, loads: list[LoadExpr]) -> None:
    if isinstance(expr, LoadExpr):
        loads.append(expr)
        _collect_loads(expr.ptr, loads)
        if expr.guard is not None:
            _collect_loads(expr.guard, loads)
        if expr.default is not None:
            _collect_loads(expr.default, loads)
    elif isinstance(expr, PtrExpr):
        _collect_loads(expr.offset, loads)
    elif isinstance(expr, UnaryOp):
        _collect_loads(expr.value, loads)
    elif isinstance(expr, BinaryOp):
        _collect_loads(expr.lhs, loads)
        _collect_loads(expr.rhs, loads)
    elif isinstance(expr, SelectOp):
        _collect_loads(expr.condition, loads)
        _collect_loads(expr.true_value, loads)
        _collect_loads(expr.false_value, loads)
    elif isinstance(expr, ReduceOp):
        _collect_loads(expr.value, loads)


def _collect_constants(expr: Expr, constants: list[Const]) -> None:
    if isinstance(expr, Const):
        constants.append(expr)
    elif isinstance(expr, LoadExpr):
        _collect_constants(expr.ptr, constants)
        if expr.guard is not None:
            _collect_constants(expr.guard, constants)
        if expr.default is not None:
            _collect_constants(expr.default, constants)
    elif isinstance(expr, PtrExpr):
        _collect_constants(expr.offset, constants)
    elif isinstance(expr, UnaryOp):
        _collect_constants(expr.value, constants)
    elif isinstance(expr, BinaryOp):
        _collect_constants(expr.lhs, constants)
        _collect_constants(expr.rhs, constants)
    elif isinstance(expr, SelectOp):
        _collect_constants(expr.condition, constants)
        _collect_constants(expr.true_value, constants)
        _collect_constants(expr.false_value, constants)
    elif isinstance(expr, ReduceOp):
        _collect_constants(expr.value, constants)
