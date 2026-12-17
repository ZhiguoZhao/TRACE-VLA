"""Paper-aligned seven-field Grounded Chain-of-Risk records.

Training targets use the deterministic rules in the supplementary material.
Inference never calls those rules: it parses the candidate's generated scalar
and validates the entity against the TIG support at the generated time step.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
import math
from numbers import Integral
import re
from typing import Optional


RISK_START = "<risk_start>"
RISK_END = "<risk_end>"
SEVERITY_LEVELS = ("low", "medium", "high")
STRATEGY_BY_SEVERITY = {
    "low": "normal",
    "medium": "cautious",
    "high": "emergency",
}
_SCORE_TEXT = re.compile(r"(?:0\.\d{2}|1\.00)")
_TIME_TEXT = re.compile(r"at (\d+\.\d) s")


def canonical_risk_score(score: float) -> float:
    """Round a finite score in ``[0,1]`` to the serialized two decimals."""

    value = float(score)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("risk score must be finite and lie in [0, 1]")
    return float(f"{value:.2f}")


def severity_and_strategy_from_score(score: float) -> tuple[str, str]:
    """Apply the supplementary score bins used for generated targets."""

    score = canonical_risk_score(score)
    if score < 0.2:
        severity = "low"
    elif score < 0.6:
        severity = "medium"
    else:
        severity = "high"
    return severity, STRATEGY_BY_SEVERITY[severity]


def interaction_time_for_step(step_index: int, *, timestep_seconds: float = 0.5) -> str:
    """Serialize waypoint index ``i`` as ``0.5(i+1)`` seconds by default."""

    if not isinstance(step_index, Integral) or isinstance(step_index, bool) or step_index < 0:
        raise ValueError("step_index must be a non-negative integer")
    if not math.isfinite(timestep_seconds) or timestep_seconds <= 0:
        raise ValueError("timestep_seconds must be positive and finite")
    return f"at {(int(step_index) + 1) * timestep_seconds:.1f} s"


def _field(value: str, name: str) -> str:
    normalized = str(value).strip().replace(";", ",")
    if not normalized:
        raise ValueError(f"{name} must be non-empty")
    if RISK_START in normalized or RISK_END in normalized:
        raise ValueError(f"{name} must not contain risk-span markers")
    return normalized


@dataclass(frozen=True)
class GroundedRiskRecord:
    """One candidate-specific CoR record in the paper's exact field order."""

    entity: str
    interaction_time: str
    conflict: str
    consequence: str
    strategy: str
    severity: str
    risk_score: float

    def __post_init__(self) -> None:
        for name in (
            "entity",
            "interaction_time",
            "conflict",
            "consequence",
        ):
            object.__setattr__(self, name, _field(getattr(self, name), name))
        strategy = _field(self.strategy, "strategy").lower()
        object.__setattr__(self, "strategy", strategy)
        if _TIME_TEXT.fullmatch(self.interaction_time) is None:
            raise ValueError("interaction_time must use the canonical 'at X.X s' form")
        severity = _field(self.severity, "severity").lower()
        if severity not in SEVERITY_LEVELS:
            raise ValueError(f"severity must be one of {SEVERITY_LEVELS}")
        score = canonical_risk_score(self.risk_score)
        expected_severity, expected_strategy = severity_and_strategy_from_score(score)
        if severity != expected_severity or strategy != expected_strategy:
            raise ValueError("severity and strategy must agree with the binned risk score")
        object.__setattr__(self, "severity", severity)
        object.__setattr__(self, "risk_score", score)

    def serialize(self) -> str:
        fields = (
            self.entity,
            self.interaction_time,
            self.conflict,
            self.consequence,
            self.strategy,
            self.severity,
            f"{self.risk_score:.2f}",
        )
        return f"{RISK_START}{'; '.join(fields)}{RISK_END}"

    @classmethod
    def parse(cls, text: str) -> "GroundedRiskRecord":
        """Strictly parse one canonical span, including two-decimal precision.

        This validates structure and the canonical time grammar. Deployment
        must additionally call :meth:`validate_grounding` (or
        :meth:`parse_grounded`) with the candidate's TIG support.
        """

        stripped = str(text).strip()
        if stripped.count(RISK_START) != 1 or stripped.count(RISK_END) != 1:
            raise ValueError("expected exactly one canonical risk span")
        if not stripped.startswith(RISK_START) or not stripped.endswith(RISK_END):
            raise ValueError("risk output must contain only its canonical span")
        inner = stripped[len(RISK_START):-len(RISK_END)]
        if RISK_START in inner or RISK_END in inner:
            raise ValueError("expected exactly one canonical risk span")
        fields = [part.strip() for part in inner.split(";")]
        if len(fields) != 7 or any(not field for field in fields):
            raise ValueError("risk span must contain seven non-empty fields")
        if _SCORE_TEXT.fullmatch(fields[6]) is None:
            raise ValueError("risk score must use exactly two decimals in [0, 1]")
        record = cls(
            entity=fields[0],
            interaction_time=fields[1],
            conflict=fields[2],
            consequence=fields[3],
            strategy=fields[4],
            severity=fields[5],
            risk_score=float(fields[6]),
        )
        if record.serialize() != stripped:
            raise ValueError("risk output is not in canonical serialized form")
        record.grounded_step_index()
        return record

    def grounded_step_index(
        self,
        *,
        timestep_seconds: float = 0.5,
        horizon: int = 6,
    ) -> int:
        """Recover and validate the waypoint index named by the time field."""

        if not math.isfinite(timestep_seconds) or timestep_seconds <= 0:
            raise ValueError("timestep_seconds must be positive and finite")
        if isinstance(horizon, bool) or int(horizon) != horizon or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        match = _TIME_TEXT.fullmatch(self.interaction_time)
        if match is None:
            raise ValueError("invalid interaction time")
        step_float = float(match.group(1)) / timestep_seconds - 1.0
        step_index = round(step_float)
        if not math.isclose(step_float, step_index, abs_tol=1e-8):
            raise ValueError("interaction time does not lie on a waypoint step")
        if not 0 <= step_index < horizon:
            raise ValueError("interaction time lies outside the planning horizon")
        if self.interaction_time != interaction_time_for_step(
            step_index, timestep_seconds=timestep_seconds
        ):
            raise ValueError("interaction time is not canonical")
        return int(step_index)

    def validate_grounding(
        self,
        supported_entities_by_step: Mapping[int, Collection[str]],
        *,
        timestep_seconds: float = 0.5,
        horizon: int = 6,
    ) -> int:
        """Require the entity to lie in TIG support at the named ``(k,t)``."""

        step_index = self.grounded_step_index(
            timestep_seconds=timestep_seconds, horizon=horizon
        )
        supported = supported_entities_by_step.get(step_index)
        if supported is None or self.entity not in set(supported):
            raise ValueError("risk entity is not in TIG support at the interaction step")
        return step_index

    @classmethod
    def parse_grounded(
        cls,
        text: str,
        supported_entities_by_step: Mapping[int, Collection[str]],
        *,
        timestep_seconds: float = 0.5,
        horizon: int = 6,
    ) -> "GroundedRiskRecord":
        """Deployment parser: strict serialization plus TIG support checking."""

        record = cls.parse(text)
        record.validate_grounding(
            supported_entities_by_step,
            timestep_seconds=timestep_seconds,
            horizon=horizon,
        )
        return record


def build_candidate_risk_target(
    *,
    entity: str,
    interaction_step: int,
    collision: bool,
    route_violation: bool,
    drivable_violation: bool,
    box_clearance_m: Optional[float] = None,
    center_distance_m: Optional[float] = None,
    timestep_seconds: float = 0.5,
    horizon: int = 6,
) -> GroundedRiskRecord:
    """Construct the supplementary training target with exact precedence.

    ``entity`` must already have been selected from the corresponding detached
    geometric TIG target support ``A*``. This function is for offline target
    construction only and must not be called during inference.
    """

    if not isinstance(horizon, Integral) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if (
        not isinstance(interaction_step, Integral)
        or isinstance(interaction_step, bool)
        or not 0 <= interaction_step < horizon
    ):
        raise ValueError("interaction_step must lie inside the planning horizon")
    if collision:
        if box_clearance_m is None or not math.isfinite(float(box_clearance_m)):
            raise ValueError("collision targets require finite box_clearance_m")
        if float(box_clearance_m) < 0.0:
            raise ValueError("box_clearance_m must be non-negative")
        raw_score = min(1.0, max(0.8, (5.0 - float(box_clearance_m)) / 5.0))
        conflict = "collision"
        consequence = "oriented footprints intersect"
    elif route_violation or drivable_violation:
        raw_score = 0.7
        conflict = "route violation" if route_violation else "drivable-region violation"
        consequence = "candidate leaves the command-compatible safe region"
    elif center_distance_m is not None and float(center_distance_m) < 5.0:
        distance = float(center_distance_m)
        if not math.isfinite(distance) or distance < 0.0:
            raise ValueError("center_distance_m must be non-negative and finite")
        raw_score = min(0.79, max(0.2, (5.0 - distance) / 5.0))
        conflict = "nearby-agent interaction"
        consequence = "candidate has limited agent clearance"
    else:
        if center_distance_m is not None and (
            not math.isfinite(float(center_distance_m)) or float(center_distance_m) < 0.0
        ):
            raise ValueError("center_distance_m must be non-negative and finite")
        raw_score = 0.0
        conflict = "no conflict"
        consequence = "normal margin remains sufficient"

    score = canonical_risk_score(raw_score)
    severity, strategy = severity_and_strategy_from_score(score)
    return GroundedRiskRecord(
        entity=entity,
        interaction_time=interaction_time_for_step(
            interaction_step, timestep_seconds=timestep_seconds
        ),
        conflict=conflict,
        consequence=consequence,
        strategy=strategy,
        severity=severity,
        risk_score=score,
    )
