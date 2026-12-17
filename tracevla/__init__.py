"""Core, framework-light implementation of TRACE-VLA."""

from .adaptive_planning import (
    DecodingPassConfig,
    PlanningPassResult,
    UncertaintyAdaptiveDecoder,
    fuse_uncertainty,
)
from .calibration import MonotonePlattScaler
from .conformal import AdaptiveConformalCalibrator
from .evidential import (
    GroundingAwareEvidentialHead,
    action_uncertainty,
    candidate_unsafe_probability,
    candidate_unsafe_target,
    expected_unsafe_probability,
)
from .grounding import TIGOutput, TrajectoryIndexedGrounding
from .risk import (
    GroundedRiskRecord,
    build_candidate_risk_target,
    severity_and_strategy_from_score,
)

__all__ = [
    "AdaptiveConformalCalibrator",
    "DecodingPassConfig",
    "GroundedRiskRecord",
    "GroundingAwareEvidentialHead",
    "MonotonePlattScaler",
    "PlanningPassResult",
    "TIGOutput",
    "TrajectoryIndexedGrounding",
    "UncertaintyAdaptiveDecoder",
    "action_uncertainty",
    "build_candidate_risk_target",
    "candidate_unsafe_probability",
    "candidate_unsafe_target",
    "expected_unsafe_probability",
    "fuse_uncertainty",
    "severity_and_strategy_from_score",
]
