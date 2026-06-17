"""Prototype checks from spec semantics to interpreted TTIR effects.

This file is deliberately narrow. It checks only the current bring-up classes
and reports unsupported cases explicitly instead of silently imposing hidden
assumptions such as no padding or B=1.
"""

from __future__ import annotations

from pathlib import Path

from sparse_verify.attention.obligations import Obligation, ObligationReport
from sparse_verify.attention.lifter import lift_sliding_window_attention_effect
from sparse_verify.attention.spec_ir import SlidingWindowSpecIR, parse_sliding_window_spec
from sparse_verify.symbolic.analysis import collect_loads
from sparse_verify.symbolic.effects import StoreEffect
from sparse_verify.symbolic.expr import BinaryOp, UnaryOp
from sparse_verify.symbolic.ttir_interpreter import interpret_ttir_file


def check_spec_against_ttir_effects(
    spec_path: str | Path,
    ttir_path: str | Path,
) -> ObligationReport:
    spec = parse_sliding_window_spec(spec_path)
    result = interpret_ttir_file(ttir_path)
    report = ObligationReport(target=spec.name)

    if result.unsupported_ops:
        report.obligations.append(
            Obligation(
                "ttir_interpretation",
                "unsupported",
                f"TTIR interpreter did not cover {len(result.unsupported_ops)} operation(s)",
            )
        )
        return report

    _check_single_output_store(report, result.effects)
    if report.status == "fail":
        return report

    if not _check_scope(report, spec):
        return report

    effect = result.effects[0]
    if spec.is_singleton_diagonal:
        _check_diagonal_output_store_domain(report, spec, effect)
        _check_diagonal_value_effect(report, spec, effect)
    elif spec.causal and spec.right_window == 0:
        _check_row_output_store_domain(report, spec, effect)
        _check_sliding_window_value_effect(report, spec, result.effects)
    else:
        report.obligations.append(
            Obligation(
                "visibility_class",
                "unsupported",
                (
                    "v0.1 effect checker only handles diagonal or causal sliding-window "
                    "visibility after TTIR interpretation"
                ),
            )
        )

    return report


def _check_single_output_store(report: ObligationReport, effects: list[StoreEffect]) -> None:
    if len(effects) != 1:
        report.obligations.append(
            Obligation(
                "single_output_store_effect",
                "fail",
                f"expected one symbolic store effect for the current kernels, got {len(effects)}",
            )
        )
        return

    effect = effects[0]
    status = "pass" if effect.dst.base == "o_ptr" else "fail"
    report.obligations.append(
        Obligation(
            "output_store_base",
            status,
            f"kernel stores to {effect.dst.base}; expected o_ptr",
        )
    )


def _check_scope(report: ObligationReport, spec: SlidingWindowSpecIR) -> bool:
    ok = True
    if spec.head_mapping_mode != "mha":
        ok = False
        report.obligations.append(
            Obligation(
                "head_mapping_scope",
                "unsupported",
                f"v0.1 checker only lifts MHA mapping; spec has {spec.head_mapping_mode}",
            )
        )
    if spec.q_heads != spec.kv_heads:
        ok = False
        report.obligations.append(
            Obligation(
                "head_mapping_cross_side",
                "unsupported",
                (
                    "v0.1 checker has not yet lifted head index expressions from TTIR; "
                    f"spec has Hq={spec.q_heads}, Hkv={spec.kv_heads}"
                ),
            )
        )
    if spec.batch != 1 or spec.q_heads != 1:
        ok = False
        report.obligations.append(
            Obligation(
                "batch_head_lifting_scope",
                "unsupported",
                (
                    "current prototype kernels flatten/omit batch and head dimensions; "
                    f"spec has B={spec.batch}, Hq={spec.q_heads}"
                ),
            )
        )
    if not spec.no_padding:
        ok = False
        report.obligations.append(
            Obligation(
                "padding_scope",
                "unsupported",
                (
                    "current effect checker has not implemented valid_len predicates; "
                    f"got Lq={spec.q_valid_len}/{spec.q_seq_len}, "
                    f"Lkv={spec.kv_valid_len}/{spec.kv_seq_len}"
                ),
            )
        )
    if spec.qk_dim != spec.value_dim:
        ok = False
        report.obligations.append(
            Obligation(
                "qk_value_dim_scope",
                "unsupported",
                (
                    "current prototype kernels use one vector range for qk and value dims; "
                    f"spec has D={spec.qk_dim}, Dv={spec.value_dim}"
                ),
            )
        )
    if ok:
        report.obligations.append(
            Obligation(
                "explicit_v0_1_scope",
                "pass",
                (
                    "spec is within the explicitly implemented v0.1 checker scope: "
                    "MHA, B=H=1 kernel instance, no padding, and D=Dv"
                ),
            )
        )
    return ok


def _check_diagonal_output_store_domain(
    report: ObligationReport,
    spec: SlidingWindowSpecIR,
    effect: StoreEffect,
) -> None:
    dst = str(effect.dst)
    guard = str(effect.guard)
    flat_domain_ok = f"< {spec.output_elements}" in guard
    report.obligations.append(
        Obligation(
            "diagonal_flat_output_store",
            "pass" if effect.dst.base == "o_ptr" and flat_domain_ok else "fail",
            (
                f"diagonal smoke kernel stores flat O elements with guard {guard}; "
                f"expected domain [0,{spec.output_elements})"
            ),
        )
    )
    report.obligations.append(
        Obligation(
            "diagonal_flat_offset_shape",
            "pass" if "pid.x" in dst and "range(" in dst else "fail",
            f"diagonal store dst is {dst}; expected block offset plus lane range",
        )
    )


def _check_row_output_store_domain(
    report: ObligationReport,
    spec: SlidingWindowSpecIR,
    effect: StoreEffect,
) -> None:
    dst = str(effect.dst)
    guard = str(effect.guard)
    expected_offset = f"(pid.x * {spec.value_dim})"
    expected_lane = f"range(0,{spec.value_dim})"
    offset_ok = expected_offset in dst and expected_lane in dst
    guard_ok = expected_lane in guard and f"< {spec.value_dim}" in guard
    report.obligations.append(
        Obligation(
            "output_index_mapping",
            "pass" if offset_ok else "fail",
            (
                f"store dst is {dst}; expected row-major O[row,dv] with row=pid.x "
                f"and Dv={spec.value_dim}"
            ),
        )
    )
    report.obligations.append(
        Obligation(
            "output_lane_guard",
            "pass" if guard_ok else "fail",
            f"store guard is {guard}; expected dv lane guard < Dv={spec.value_dim}",
        )
    )


def _check_diagonal_value_effect(
    report: ObligationReport,
    spec: SlidingWindowSpecIR,
    effect: StoreEffect,
) -> None:
    loads = collect_loads(effect.value)
    v_loads = [load for load in loads if load.ptr.base == "v_ptr"]
    if len(v_loads) != 1:
        report.obligations.append(
            Obligation(
                "diagonal_value_load_count",
                "fail",
                f"expected exactly one V load in diagonal singleton effect, got {len(v_loads)}",
            )
        )
        return

    dst_offset = str(effect.dst.offset)
    v_offset = str(v_loads[0].ptr.offset)
    same_index = dst_offset == v_offset
    report.obligations.append(
        Obligation(
            "diagonal_singleton_value",
            "pass" if same_index else "fail",
            (
                f"diagonal spec left_window=0/right_window=0 expects O offset to read "
                f"V at the same flattened index; dst={dst_offset}, v={v_offset}"
            ),
        )
    )
    report.obligations.append(
        Obligation(
            "diagonal_attention_semantic_rule",
            "pass" if spec.is_singleton_diagonal else "fail",
            "singleton visible set makes softmax probability 1; this is a declared spec rule",
        )
    )


def _check_sliding_window_value_effect(
    report: ObligationReport,
    spec: SlidingWindowSpecIR,
    effects: list[StoreEffect],
) -> None:
    lift = lift_sliding_window_attention_effect(effects, dim=spec.qk_dim)
    if lift.effect_ir is None:
        report.obligations.append(
            Obligation(
                "attention_lift",
                "unsupported",
                f"could not lift sliding-window attention effect: {lift.diagnostics}",
            )
        )
        return

    output = lift.effect_ir.outputs[0]
    contributions = output.contributions
    expected_deltas = set(range(0, spec.left_window + 1))
    actual_deltas = {contribution.row_delta for contribution in contributions}

    report.obligations.append(
        Obligation(
            "attention_lift",
            "pass",
            f"lifted {len(contributions)} structured key contribution(s)",
        )
    )
    report.obligations.append(
        Obligation(
            "visible_key_set",
            "pass" if actual_deltas == expected_deltas else "fail",
            (
                f"spec S(i) expects row deltas {sorted(expected_deltas)}; "
                f"kernel effect has {sorted(actual_deltas)}"
            ),
        )
    )

    q_offsets = sorted({str(contribution.q_load.ptr.offset) for contribution in contributions})
    report.obligations.append(
        Obligation(
            "query_load_for_scores",
            "pass" if len(q_offsets) == 1 and f"(pid.x * {spec.qk_dim})" in q_offsets[0] else "fail",
            f"score dataflow should load Q row pid.x once; q_offsets={q_offsets}",
        )
    )

    k_ok = all(
        str(contribution.k_load.ptr.offset) == _window_offset_string(contribution.row_delta, spec.qk_dim)
        for contribution in contributions
    )
    report.obligations.append(
        Obligation(
            "visible_key_loads",
            "pass" if k_ok else "fail",
            (
                "each lifted contribution should load K[row-delta, r]; "
                f"found {[str(contribution.k_load.ptr.offset) for contribution in contributions]}"
            ),
        )
    )

    v_ok = all(
        str(contribution.v_load.ptr.offset) == _window_offset_string(contribution.row_delta, spec.value_dim)
        for contribution in contributions
    )
    report.obligations.append(
        Obligation(
            "visible_value_loads",
            "pass" if v_ok else "fail",
            (
                "each lifted contribution should load V[row-delta, dv]; "
                f"found {[str(contribution.v_load.ptr.offset) for contribution in contributions]}"
            ),
        )
    )

    scales = [contribution.scale for contribution in contributions]
    scale_ok = all(scale is not None and abs(scale - spec.scale) <= 1e-6 for scale in scales)
    report.obligations.append(
        Obligation(
            "score_scale",
            "pass" if scale_ok else "fail",
            (
                f"looked for scale approximately {spec.scale}; "
                f"lifted contribution scales are {scales}"
            ),
        )
    )

    guard_ok = all(
        _expected_guard_fragment(contribution.row_delta) in str(contribution.guard)
        for contribution in contributions
    )
    report.obligations.append(
        Obligation(
            "causal_boundary_mask",
            "pass" if guard_ok else "fail",
            f"lifted guards are {[str(contribution.guard) for contribution in contributions]}",
        )
    )

    score_ok = all("reduce_sum[axis=0]" in str(contribution.score) for contribution in contributions)
    report.obligations.append(
        Obligation(
            "score_reduce",
            "pass" if score_ok else "fail",
            "each lifted score should contain reduce_sum over Q*K",
        )
    )

    exp_ok = all(
        isinstance(contribution.numerator, UnaryOp) and contribution.numerator.op == "exp"
        for contribution in contributions
    )
    report.obligations.append(
        Obligation(
            "softmax_exp",
            "pass" if exp_ok else "fail",
            "each lifted weight numerator should be exp(score - max_score)",
        )
    )

    denom_ok = output.denominator is not None and _count_add_terms(output.denominator) == len(contributions)
    report.obligations.append(
        Obligation(
            "softmax_normalization",
            "pass" if denom_ok else "fail",
            f"denominator should sum one numerator per visible key; denominator={output.denominator}",
        )
    )

    max_ok = isinstance(output.max_score, BinaryOp) and output.max_score.op == "max"
    report.obligations.append(
        Obligation(
            "softmax_max_subtract",
            "pass" if max_ok else "fail",
            f"max-subtract stabilization should produce a max expression; max_score={output.max_score}",
        )
    )

    report.obligations.append(
        Obligation(
            "weighted_value_sum",
            "pass" if len(contributions) == spec.left_window + 1 else "fail",
            "output value is lifted as sum_j softmax_weight(j) * V[j,dv]",
        )
    )


def _window_offset_string(delta: int, dim: int) -> str:
    if delta == 0:
        return f"((pid.x * {dim}) + range(0,{dim}))"
    return f"(((pid.x - {delta}) * {dim}) + range(0,{dim}))"


def _expected_guard_fragment(delta: int) -> str:
    if delta == 0:
        return "pid.x >= 0"
    return f"pid.x - {delta}) >= 0"


def _count_add_terms(expr: object) -> int:
    if isinstance(expr, BinaryOp) and expr.op == "+":
        return _count_add_terms(expr.lhs) + _count_add_terms(expr.rhs)
    return 1
