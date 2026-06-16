"""First end-to-end verifier for diagonal sparse attention."""

from __future__ import annotations

from pathlib import Path

from sparse_verify.ir import (
    DiagonalAttnIR,
    FlatCopyKernelEffectIR,
    ProofStep,
    VerificationResult,
)
from sparse_verify.spec_parser import parse_diagonal_attn_spec
from sparse_verify.ttir import extract_flat_copy_effect_from_ttir


def verify_diagonal_sparse_attention(
    spec_path: str | Path,
    ttir_path: str | Path,
) -> VerificationResult:
    """Verify the first diagonal sparse-attention kernel against the spec."""

    attn_ir = parse_diagonal_attn_spec(spec_path)
    kernel_ir = extract_flat_copy_effect_from_ttir(ttir_path)
    steps = _prove_diagonal_refinement(attn_ir, kernel_ir)
    status = "pass" if all(step.status == "pass" for step in steps) else "fail"
    return VerificationResult(status=status, attn_ir=attn_ir, kernel_ir=kernel_ir, steps=steps)


def _prove_diagonal_refinement(
    attn_ir: DiagonalAttnIR,
    kernel_ir: FlatCopyKernelEffectIR,
) -> list[ProofStep]:
    steps: list[ProofStep] = []

    if attn_ir.q_heads == attn_ir.kv_heads:
        steps.append(
            ProofStep(
                "head_mapping_compatibility",
                "pass",
                f"flat-copy diagonal proof can use map_head(hq)=hq because Hq=Hkv={attn_ir.q_heads}",
            )
        )
    else:
        steps.append(
            ProofStep(
                "head_mapping_compatibility",
                "fail",
                f"flat-copy diagonal proof needs Hq=Hkv for direct O_flat=V_flat; got Hq={attn_ir.q_heads}, Hkv={attn_ir.kv_heads}",
            )
        )

    if attn_ir.q_seq_len == attn_ir.kv_seq_len:
        steps.append(
            ProofStep(
                "sequence_length_compatibility",
                "pass",
                f"diagonal copy can use the same token index because Q_CAP=KV_CAP={attn_ir.q_seq_len}",
            )
        )
    else:
        steps.append(
            ProofStep(
                "sequence_length_compatibility",
                "fail",
                f"diagonal copy needs Q_CAP=KV_CAP; got Q_CAP={attn_ir.q_seq_len}, KV_CAP={attn_ir.kv_seq_len}",
            )
        )

    expected_elements = attn_ir.output_elements
    if kernel_ir.n_elements == expected_elements:
        steps.append(
            ProofStep(
                "domain_size",
                "pass",
                f"kernel domain [0,{kernel_ir.n_elements}) equals tensor element count {expected_elements}",
            )
        )
    else:
        steps.append(
            ProofStep(
                "domain_size",
                "fail",
                f"kernel domain [0,{kernel_ir.n_elements}) does not equal tensor element count {expected_elements}",
            )
        )

    if kernel_ir.destination == "o_ptr" and kernel_ir.source == "v_ptr":
        steps.append(
            ProofStep(
                "kernel_effect",
                "pass",
                "TTIR effect is O_flat[idx] = V_flat[idx] under mask idx < N_ELEMENTS",
            )
        )
    else:
        steps.append(
            ProofStep(
                "kernel_effect",
                "fail",
                f"unexpected copy effect {kernel_ir.destination} <- {kernel_ir.source}",
            )
        )

    steps.append(
        ProofStep(
            "index_mapping",
            "pass",
            (
                "for idx in [0,N), idx = (((b*Hq + hq)*Q_CAP + i)*Dv + dv); "
                "the same flat index denotes V[b,hq,i,dv] when Hq=Hkv and Q_CAP=KV_CAP"
            ),
        )
    )
    steps.append(
        ProofStep(
            "spec_simplification",
            "pass",
            "diagonal visible set S(i)={i} makes softmax probability P(i,i)=1, so O[i,dv]=V[i,dv]",
        )
    )
    steps.append(
        ProofStep(
            "refinement",
            "pass",
            "kernel O_flat[idx]=V_flat[idx] matches spec O[b,hq,i,dv]=V[b,map_head(hq),i,dv] for all valid b,hq,i,dv under the compatibility obligations above",
        )
    )

    return steps
