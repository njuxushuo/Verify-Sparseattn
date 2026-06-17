"""Symbolic expressions for the TTIR interpreter MVP."""

from __future__ import annotations

from dataclasses import dataclass


class Expr:
    """Base class for symbolic expressions."""


@dataclass(frozen=True)
class Const(Expr):
    value: int | float | str

    def __str__(self) -> str:
        return str(self.value)


@dataclass(frozen=True)
class SsaValue(Expr):
    name: str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class ProgramId(Expr):
    axis: str

    def __str__(self) -> str:
        return f"pid.{self.axis}"


@dataclass(frozen=True)
class Range(Expr):
    start: int
    end: int

    def __str__(self) -> str:
        return f"range({self.start},{self.end})"


@dataclass(frozen=True)
class UnaryOp(Expr):
    op: str
    value: Expr

    def __str__(self) -> str:
        return f"{self.op}({self.value})"


@dataclass(frozen=True)
class BinaryOp(Expr):
    op: str
    lhs: Expr
    rhs: Expr

    def __str__(self) -> str:
        return f"({self.lhs} {self.op} {self.rhs})"


@dataclass(frozen=True)
class SelectOp(Expr):
    condition: Expr
    true_value: Expr
    false_value: Expr

    def __str__(self) -> str:
        return f"select({self.condition}, {self.true_value}, {self.false_value})"


@dataclass(frozen=True)
class ReduceOp(Expr):
    op: str
    value: Expr
    axis: int

    def __str__(self) -> str:
        return f"{self.op}[axis={self.axis}]({self.value})"


@dataclass(frozen=True)
class PtrExpr(Expr):
    base: str
    offset: Expr

    def __str__(self) -> str:
        return f"{self.base}[{self.offset}]"


@dataclass(frozen=True)
class LoadExpr(Expr):
    ptr: PtrExpr
    guard: Expr | None
    default: Expr | None = None

    def __str__(self) -> str:
        guard = f", guard={self.guard}" if self.guard is not None else ""
        return f"load({self.ptr}{guard})"


def unwrap_splat(expr: Expr) -> Expr:
    if isinstance(expr, UnaryOp) and expr.op == "splat":
        return expr.value
    return expr


def simplify_binary(op: str, lhs: Expr, rhs: Expr) -> Expr:
    if isinstance(lhs, Const) and isinstance(rhs, Const):
        if isinstance(lhs.value, (int, float)) and isinstance(rhs.value, (int, float)):
            if op == "+":
                return Const(lhs.value + rhs.value)
            if op == "-":
                return Const(lhs.value - rhs.value)
            if op == "*":
                return Const(lhs.value * rhs.value)
            if op == "/" and rhs.value != 0:
                return Const(lhs.value / rhs.value)

    if op == "+":
        if isinstance(lhs, Const) and lhs.value == 0:
            return rhs
        if isinstance(rhs, Const) and rhs.value == 0:
            return lhs
    if op == "*":
        if isinstance(lhs, Const) and lhs.value == 1:
            return rhs
        if isinstance(rhs, Const) and rhs.value == 1:
            return lhs
    return BinaryOp(op, lhs, rhs)
