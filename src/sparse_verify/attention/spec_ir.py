"""Small AttentionSpecIR for the current verification bring-up."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sparse_verify.config import load_yaml


@dataclass(frozen=True)
class SlidingWindowSpecIR:
    name: str
    batch: int
    q_heads: int
    kv_heads: int
    q_seq_len: int
    kv_seq_len: int
    q_valid_len: int
    kv_valid_len: int
    qk_dim: int
    value_dim: int
    head_mapping_mode: str
    causal: bool
    left_window: int
    right_window: int
    scale: float

    @property
    def no_padding(self) -> bool:
        return self.q_valid_len == self.q_seq_len and self.kv_valid_len == self.kv_seq_len

    @property
    def output_elements(self) -> int:
        return self.batch * self.q_heads * self.q_seq_len * self.value_dim

    @property
    def is_singleton_diagonal(self) -> bool:
        return self.causal and self.left_window == 0 and self.right_window == 0


def parse_sliding_window_spec(path: str | Path) -> SlidingWindowSpecIR:
    spec: dict[str, Any] = load_yaml(path)
    domains = spec["domains"]
    visibility = spec["visibility"]
    sliding_window = visibility["sliding_window"]
    score = spec["score"]

    qk_dim = int(domains["qk_dim"])
    return SlidingWindowSpecIR(
        name=str(spec["name"]),
        batch=int(domains["batch_size"]),
        q_heads=int(domains["query"]["num_heads"]),
        kv_heads=int(domains["key_value"]["num_heads"]),
        q_seq_len=int(domains["query"]["capacity"]),
        kv_seq_len=int(domains["key_value"]["capacity"]),
        q_valid_len=int(domains["query"]["valid_len"]),
        kv_valid_len=int(domains["key_value"]["valid_len"]),
        qk_dim=qk_dim,
        value_dim=int(domains["value_dim"]),
        head_mapping_mode=str(spec["head_mapping"]["mode"]),
        causal=bool(visibility["causal"]),
        left_window=int(sliding_window["left_window"]),
        right_window=int(sliding_window["right_window"]),
        scale=_parse_scale(score["scale"], qk_dim),
    )


def _parse_scale(scale: Any, qk_dim: int) -> float:
    if isinstance(scale, (int, float)):
        return float(scale)
    if str(scale).strip() == "1 / sqrt(D)":
        return qk_dim**-0.5
    raise ValueError(f"unsupported score.scale expression in v0.1 parser: {scale!r}")
