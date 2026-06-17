"""Lightweight TTIR symbolic interpreter.

This is intentionally not a full MLIR parser. The first verifier milestone only
needs a small, semantics-driven interpreter for the TTIR ops emitted by the
prototype kernels. Unsupported assignments are recorded explicitly so later
proof code cannot accidentally treat unknown semantics as verified facts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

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
    SsaValue,
    UnaryOp,
    simplify_binary,
    unwrap_splat,
)


@dataclass(frozen=True)
class UnsupportedOp:
    line_no: int
    text: str
    reason: str


@dataclass
class TtirInterpretationResult:
    env: dict[str, Expr] = field(default_factory=dict)
    effects: list[StoreEffect] = field(default_factory=list)
    unsupported_ops: list[UnsupportedOp] = field(default_factory=list)
    loc_table: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.unsupported_ops


_ASSIGN_RE = re.compile(r"^(%[A-Za-z0-9_]+)\s*=\s*(.+)$")
_SSA_RE = re.compile(r"%[A-Za-z0-9_]+")
_LOC_DEF_RE = re.compile(r"^(#loc[A-Za-z0-9_]*)\s*=\s*loc\((.*)\)$")
_TRAILING_LOC_RE = re.compile(r"\s+loc\((#loc[A-Za-z0-9_]*)\)\s*$")


def interpret_ttir_file(path: str | Path) -> TtirInterpretationResult:
    return interpret_ttir(Path(path).read_text(encoding="utf-8"))


def interpret_ttir(text: str) -> TtirInterpretationResult:
    interpreter = _TtirInterpreter(text)
    return interpreter.run()


class _TtirInterpreter:
    def __init__(self, text: str) -> None:
        self.text = text
        self.lines = text.splitlines()
        self.result = TtirInterpretationResult(loc_table=_parse_loc_table(text))

    def run(self) -> TtirInterpretationResult:
        self._initialize_function_args()

        i = 0
        while i < len(self.lines):
            line_no = i + 1
            raw_line = self.lines[i]
            stripped = raw_line.strip()
            if not stripped or self._should_skip(stripped):
                i += 1
                continue

            stripped, loc_ref = _strip_trailing_loc(stripped)

            if '"tt.reduce"' in stripped:
                i = self._interpret_reduce(i, stripped, loc_ref)
                continue

            if stripped.startswith("tt.store "):
                self._interpret_store(line_no, stripped, loc_ref)
                i += 1
                continue

            match = _ASSIGN_RE.match(stripped)
            if match:
                result_name, body = match.groups()
                self._interpret_assignment(line_no, result_name, body, loc_ref)
                i += 1
                continue

            i += 1

        return self.result

    def _initialize_function_args(self) -> None:
        for line in self.lines:
            stripped = line.strip()
            if not stripped.startswith("tt.func "):
                continue
            for name in re.findall(r"(%[A-Za-z0-9_]+)\s*:", stripped):
                self.result.env[name] = SsaValue(name[1:])
            return

    def _should_skip(self, stripped: str) -> bool:
        return (
            stripped.startswith("#loc")
            or stripped.startswith("module")
            or stripped.startswith("tt.func")
            or stripped.startswith("}")
            or stripped.startswith("tt.return")
            or stripped.startswith("^bb")
            or stripped.startswith("tt.reduce.return")
            or stripped == "{"
        )

    def _interpret_assignment(
        self,
        line_no: int,
        result_name: str,
        body: str,
        loc_ref: str | None,
    ) -> None:
        expr = self._eval_assignment_body(line_no, body, loc_ref)
        if expr is not None:
            self.result.env[result_name] = expr

    def _eval_assignment_body(
        self,
        line_no: int,
        body: str,
        loc_ref: str | None,
    ) -> Expr | None:
        if body.startswith("arith.constant "):
            return _parse_constant(body)

        match = re.match(r"tt\.get_program_id\s+([xyz])\s*:", body)
        if match:
            return ProgramId(match.group(1))

        if body.startswith("tt.make_range "):
            return _parse_make_range(body)

        match = re.match(r"tt\.splat\s+(%[A-Za-z0-9_]+)\s*:", body)
        if match:
            return UnaryOp("splat", self._lookup(match.group(1)))

        binary = self._eval_binary_op(body)
        if binary is not None:
            return binary

        cmp_expr = self._eval_cmp(body)
        if cmp_expr is not None:
            return cmp_expr

        select = self._eval_select(body)
        if select is not None:
            return select

        match = re.match(r"math\.exp\s+(%[A-Za-z0-9_]+)\s*:", body)
        if match:
            return UnaryOp("exp", self._lookup(match.group(1)))

        addptr = self._eval_addptr(body)
        if addptr is not None:
            return addptr

        load = self._eval_load(body)
        if load is not None:
            return load

        self._unsupported(line_no, body, f"unsupported assignment op at {self._format_loc(loc_ref)}")
        return None

    def _eval_binary_op(self, body: str) -> Expr | None:
        op_map = {
            "arith.addi": "+",
            "arith.addf": "+",
            "arith.subi": "-",
            "arith.subf": "-",
            "arith.muli": "*",
            "arith.mulf": "*",
            "arith.divf": "/",
            "arith.andi": "and",
            "arith.maxnumf": "max",
        }
        for ttir_op, symbolic_op in op_map.items():
            match = re.match(
                rf"{re.escape(ttir_op)}\s+(%[A-Za-z0-9_]+),\s+(%[A-Za-z0-9_]+)\s*:",
                body,
            )
            if match:
                lhs, rhs = match.groups()
                return simplify_binary(symbolic_op, self._lookup(lhs), self._lookup(rhs))
        return None

    def _eval_cmp(self, body: str) -> Expr | None:
        match = re.match(
            r"arith\.cmpi\s+([a-z]+),\s+(%[A-Za-z0-9_]+),\s+(%[A-Za-z0-9_]+)\s*:",
            body,
        )
        if not match:
            return None
        predicate, lhs, rhs = match.groups()
        op_map = {
            "slt": "<",
            "sle": "<=",
            "sgt": ">",
            "sge": ">=",
            "eq": "==",
            "ne": "!=",
        }
        return BinaryOp(op_map.get(predicate, f"cmpi.{predicate}"), self._lookup(lhs), self._lookup(rhs))

    def _eval_select(self, body: str) -> Expr | None:
        match = re.match(
            r"arith\.select\s+(%[A-Za-z0-9_]+),\s+(%[A-Za-z0-9_]+),\s+(%[A-Za-z0-9_]+)\s*:",
            body,
        )
        if not match:
            return None
        condition, true_value, false_value = match.groups()
        return SelectOp(self._lookup(condition), self._lookup(true_value), self._lookup(false_value))

    def _eval_addptr(self, body: str) -> PtrExpr | None:
        match = re.match(
            r"tt\.addptr\s+(%[A-Za-z0-9_]+),\s+(%[A-Za-z0-9_]+)\s*:",
            body,
        )
        if not match:
            return None

        base_name, offset_name = match.groups()
        base_expr = unwrap_splat(self._lookup(base_name))
        offset_expr = self._lookup(offset_name)

        if isinstance(base_expr, PtrExpr):
            return PtrExpr(base_expr.base, simplify_binary("+", base_expr.offset, offset_expr))
        if isinstance(base_expr, SsaValue):
            return PtrExpr(base_expr.name, offset_expr)

        return PtrExpr(str(base_expr), offset_expr)

    def _eval_load(self, body: str) -> LoadExpr | None:
        if not body.startswith("tt.load "):
            return None
        operands = _parse_operands(body)
        if not operands:
            return None

        ptr = self._lookup(operands[0])
        guard = self._lookup(operands[1]) if len(operands) >= 2 else None
        default = self._lookup(operands[2]) if len(operands) >= 3 else None
        if not isinstance(ptr, PtrExpr):
            ptr = PtrExpr(str(ptr), Const(0))
        return LoadExpr(ptr=ptr, guard=guard, default=default)

    def _interpret_store(self, line_no: int, text: str, loc_ref: str | None) -> None:
        operands = _parse_operands(text)
        if len(operands) < 2:
            self._unsupported(line_no, text, "tt.store without dst/value operands")
            return

        dst = self._lookup(operands[0])
        value = self._lookup(operands[1])
        guard = self._lookup(operands[2]) if len(operands) >= 3 else None
        if not isinstance(dst, PtrExpr):
            self._unsupported(line_no, text, f"tt.store dst is not a pointer expression: {dst}")
            return

        self.result.effects.append(
            StoreEffect(dst=dst, value=value, guard=guard, loc=self._format_loc(loc_ref))
        )

    def _interpret_reduce(self, start_index: int, text: str, loc_ref: str | None) -> int:
        line_no = start_index + 1
        match = re.match(
            r"(%[A-Za-z0-9_]+)\s*=\s*\"tt\.reduce\"\((%[A-Za-z0-9_]+)\)\s+<\{axis\s*=\s*(\d+)\s*:",
            text,
        )
        if not match:
            self._unsupported(line_no, text, "unsupported tt.reduce form")
            return start_index + 1

        result_name, operand_name, axis_text = match.groups()
        self.result.env[result_name] = ReduceOp(
            op="reduce_sum",
            value=self._lookup(operand_name),
            axis=int(axis_text),
        )

        i = start_index + 1
        while i < len(self.lines):
            stripped, next_loc = _strip_trailing_loc(self.lines[i].strip())
            if stripped.startswith("})"):
                if next_loc is not None and loc_ref is None:
                    loc_ref = next_loc
                return i + 1
            i += 1

        self._unsupported(line_no, text, "unterminated tt.reduce region")
        return i

    def _lookup(self, name: str) -> Expr:
        if name not in self.result.env:
            self.result.env[name] = SsaValue(name[1:] if name.startswith("%") else name)
        return self.result.env[name]

    def _unsupported(self, line_no: int, text: str, reason: str) -> None:
        self.result.unsupported_ops.append(UnsupportedOp(line_no=line_no, text=text, reason=reason))

    def _format_loc(self, loc_ref: str | None) -> str | None:
        if loc_ref is None:
            return None
        return _resolve_loc(loc_ref, self.result.loc_table)


def _parse_loc_table(text: str) -> dict[str, str]:
    locs: dict[str, str] = {}
    for raw_line in text.splitlines():
        match = _LOC_DEF_RE.match(raw_line.strip())
        if match:
            locs[match.group(1)] = match.group(2)
    return locs


def _resolve_loc(loc_ref: str, loc_table: dict[str, str], seen: set[str] | None = None) -> str:
    seen = seen or set()
    if loc_ref in seen:
        return loc_ref
    seen.add(loc_ref)

    loc = loc_table.get(loc_ref)
    if loc is None:
        return loc_ref

    named = re.match(r'"([^"]+)"\((#loc[A-Za-z0-9_]*)\)$', loc)
    if named:
        label, inner = named.groups()
        return f"{label} @ {_resolve_loc(inner, loc_table, seen)}"

    callsite = re.match(r"callsite\((#loc[A-Za-z0-9_]*) at (#loc[A-Za-z0-9_]*)\)$", loc)
    if callsite:
        callee, caller = callsite.groups()
        return (
            f"callsite({_resolve_loc(callee, loc_table, seen)} "
            f"at {_resolve_loc(caller, loc_table, seen)})"
        )

    return loc


def _strip_trailing_loc(text: str) -> tuple[str, str | None]:
    match = _TRAILING_LOC_RE.search(text)
    if not match:
        return text, None
    return text[: match.start()].rstrip(), match.group(1)


def _parse_constant(body: str) -> Const:
    dense = re.match(r"arith\.constant\s+dense<([^>]+)>\s*:", body)
    if dense:
        return Const(_parse_numeric_or_string(dense.group(1)))

    scalar = re.match(r"arith\.constant\s+([^:]+?)\s*:", body)
    if scalar:
        return Const(_parse_numeric_or_string(scalar.group(1).strip()))

    return Const(body)


def _parse_numeric_or_string(value: str) -> int | float | str:
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _parse_make_range(body: str) -> Range:
    start = _parse_named_int(body, "start")
    end = _parse_named_int(body, "end")
    return Range(start=start, end=end)


def _parse_named_int(text: str, name: str) -> int:
    match = re.search(rf"{name}\s*=\s*(-?\d+)\s*:", text)
    if not match:
        raise ValueError(f"missing {name} in make_range op: {text}")
    return int(match.group(1))


def _parse_operands(text: str) -> list[str]:
    op_text = text.split(":", 1)[0]
    return _SSA_RE.findall(op_text)
