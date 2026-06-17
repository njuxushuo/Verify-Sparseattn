"""Shared verification result objects for attention checks."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Obligation:
    name: str
    status: str
    detail: str


@dataclass
class ObligationReport:
    target: str
    obligations: list[Obligation] = field(default_factory=list)

    @property
    def status(self) -> str:
        statuses = {obligation.status for obligation in self.obligations}
        if "fail" in statuses:
            return "fail"
        if "unsupported" in statuses:
            return "unsupported"
        return "pass"
