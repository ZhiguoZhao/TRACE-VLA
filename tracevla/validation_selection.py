"""Fail-closed contract for validation-selected TraceVLA hyperparameters.

Adapted from the Apache-2.0 OpenDriveVLA research implementation and renamed
for the paper-facing TRACE-VLA release.

The paper fixes the planning-error threshold, adaptive-decoding thresholds,
candidate configuration, and conformal scale before calibration labels are
inspected.  This module loads one inspectable JSON artifact that records that
selection and binds it to the exact validation split.

The provenance flags are assertions made by the artifact producer.  They make
accidental calibration/test leakage fail closed, but cannot prove that an
untrusted producer reported its data use honestly.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Dict, Iterable, Mapping, Tuple


VALIDATION_SELECTION_SCHEMA_VERSION = 1
VALIDATION_SELECTION_SCOPE = "validation_only"

_TOP_LEVEL_FIELDS = frozenset(
    {
        "schema_version",
        "selection_complete",
        "selection_scope",
        "validation_split",
        "objective",
        "epsilon_plan",
        "theta_g",
        "theta_a",
        "gamma",
        "candidate_config",
        "selection_provenance",
    }
)
_SPLIT_FIELDS = frozenset(
    {"dataset", "name", "role", "sample_count", "sample_ids_sha256"}
)
_CANDIDATE_FIELDS = frozenset(
    {
        "num_candidates_nominal",
        "num_candidates_expanded",
        "support_cap_nominal",
        "support_cap_expanded",
        "corridor_radius_nominal",
        "corridor_radius_expanded",
    }
)
_PROVENANCE_FIELDS = frozenset(
    {
        "calibration_labels_used",
        "test_labels_used",
        "future_inference_inputs_used",
    }
)
_CONFIG_FIELDS = frozenset(
    {
        "validation_split",
        "objective",
        "epsilon_plan",
        "theta_g",
        "theta_a",
        "gamma",
        "candidate_config",
    }
)


def _unique_object(pairs: Iterable[Tuple[str, object]]) -> dict:
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key in validation selection: {key!r}")
        value[key] = item
    return value


def _reject_nonfinite_json(value: str):
    raise ValueError(f"validation selection contains non-finite JSON value {value}")


def _require_exact_fields(value, expected, context: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a JSON object")
    missing = sorted(expected - set(value))
    extra = sorted(set(value) - expected)
    if missing or extra:
        raise ValueError(
            f"{context} fields do not match the schema: "
            f"missing={missing}, extra={extra}"
        )
    return value


def _nonempty_string(value, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a non-empty string")
    if value != value.strip():
        raise ValueError(f"{context} must not contain surrounding whitespace")
    return value


def _positive_integer(value, context: str) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise ValueError(f"{context} must be a positive integer")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{context} must be a positive integer")
    return result


def _finite_number(value, context: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{context} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{context} must be a finite number")
    return result


def _sha256_hex(value, context: str) -> str:
    result = _nonempty_string(value, context)
    if len(result) != 64 or any(character not in "0123456789abcdef" for character in result):
        raise ValueError(f"{context} must be a lowercase 64-character SHA-256")
    return result


def _canonical_json(value: Mapping[str, object]) -> str:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"selection config must contain finite JSON values: {exc}") from exc


@dataclass(frozen=True)
class ValidationSplit:
    dataset: str
    name: str
    sample_count: int
    sample_ids_sha256: str

    def as_dict(self) -> dict:
        return {
            "dataset": self.dataset,
            "name": self.name,
            "role": "validation",
            "sample_count": self.sample_count,
            "sample_ids_sha256": self.sample_ids_sha256,
        }


@dataclass(frozen=True)
class CandidateConfig:
    num_candidates_nominal: int
    num_candidates_expanded: int
    support_cap_nominal: int
    support_cap_expanded: int
    corridor_radius_nominal: float
    corridor_radius_expanded: float

    def as_dict(self) -> dict:
        return {
            "num_candidates_nominal": self.num_candidates_nominal,
            "num_candidates_expanded": self.num_candidates_expanded,
            "support_cap_nominal": self.support_cap_nominal,
            "support_cap_expanded": self.support_cap_expanded,
            "corridor_radius_nominal": self.corridor_radius_nominal,
            "corridor_radius_expanded": self.corridor_radius_expanded,
        }


@dataclass(frozen=True)
class ValidationSelectionArtifact:
    path: str
    sha256: str
    validation_split: ValidationSplit
    objective: str
    epsilon_plan: float
    theta_g: float
    theta_a: float
    gamma: float
    candidate_config: CandidateConfig

    def selection_config(self) -> dict:
        """Return the exact runtime configuration selected on validation."""

        return {
            "validation_split": self.validation_split.as_dict(),
            "objective": self.objective,
            "epsilon_plan": self.epsilon_plan,
            "theta_g": self.theta_g,
            "theta_a": self.theta_a,
            "gamma": self.gamma,
            "candidate_config": self.candidate_config.as_dict(),
        }

    def contract(self) -> dict:
        """Return checkpoint/method-config provenance for this artifact."""

        return {
            "schema_version": VALIDATION_SELECTION_SCHEMA_VERSION,
            "selection_complete": True,
            "selection_scope": VALIDATION_SELECTION_SCOPE,
            "artifact_sha256": self.sha256,
            **self.selection_config(),
            "selection_provenance": {
                "calibration_labels_used": False,
                "test_labels_used": False,
                "future_inference_inputs_used": False,
            },
        }

    def require_config_match(self, config: Mapping[str, object]) -> None:
        """Fail closed unless ``config`` is the exact selected configuration."""

        actual = _parse_selection_config(config)
        expected = self.selection_config()
        expected_json = _canonical_json(expected)
        actual_json = _canonical_json(actual)
        if expected_json == actual_json:
            return
        expected_sha256 = hashlib.sha256(expected_json.encode("utf-8")).hexdigest()
        actual_sha256 = hashlib.sha256(actual_json.encode("utf-8")).hexdigest()
        raise ValueError(
            "validation-selected config mismatch: "
            f"expected sha256={expected_sha256}, got sha256={actual_sha256}"
        )


def _parse_split(value) -> ValidationSplit:
    value = _require_exact_fields(value, _SPLIT_FIELDS, "validation_split")
    if value["role"] != "validation":
        raise ValueError("validation_split.role must be 'validation'")
    name = _nonempty_string(value["name"], "validation_split.name")
    lowered_name = name.lower()
    if "calib" in lowered_name or "test" in lowered_name:
        raise ValueError("validation_split.name must not identify calibration or test data")
    return ValidationSplit(
        dataset=_nonempty_string(value["dataset"], "validation_split.dataset"),
        name=name,
        sample_count=_positive_integer(
            value["sample_count"], "validation_split.sample_count"
        ),
        sample_ids_sha256=_sha256_hex(
            value["sample_ids_sha256"], "validation_split.sample_ids_sha256"
        ),
    )


def _parse_candidate_config(value) -> CandidateConfig:
    value = _require_exact_fields(value, _CANDIDATE_FIELDS, "candidate_config")
    nominal_candidates = _positive_integer(
        value["num_candidates_nominal"], "candidate_config.num_candidates_nominal"
    )
    expanded_candidates = _positive_integer(
        value["num_candidates_expanded"], "candidate_config.num_candidates_expanded"
    )
    nominal_support = _positive_integer(
        value["support_cap_nominal"], "candidate_config.support_cap_nominal"
    )
    expanded_support = _positive_integer(
        value["support_cap_expanded"], "candidate_config.support_cap_expanded"
    )
    nominal_radius = _finite_number(
        value["corridor_radius_nominal"], "candidate_config.corridor_radius_nominal"
    )
    expanded_radius = _finite_number(
        value["corridor_radius_expanded"], "candidate_config.corridor_radius_expanded"
    )
    if nominal_radius <= 0 or expanded_radius <= 0:
        raise ValueError("candidate corridor radii must be positive")
    if expanded_candidates < nominal_candidates:
        raise ValueError("expanded candidate count must not be smaller than nominal")
    if expanded_support < nominal_support:
        raise ValueError("expanded support cap must not be smaller than nominal")
    if expanded_radius < nominal_radius:
        raise ValueError("expanded corridor radius must not be smaller than nominal")
    return CandidateConfig(
        num_candidates_nominal=nominal_candidates,
        num_candidates_expanded=expanded_candidates,
        support_cap_nominal=nominal_support,
        support_cap_expanded=expanded_support,
        corridor_radius_nominal=nominal_radius,
        corridor_radius_expanded=expanded_radius,
    )


def _parse_selection_config(value: Mapping[str, object]) -> Dict[str, object]:
    value = _require_exact_fields(value, _CONFIG_FIELDS, "selection config")
    epsilon_plan = _finite_number(value["epsilon_plan"], "epsilon_plan")
    theta_g = _finite_number(value["theta_g"], "theta_g")
    theta_a = _finite_number(value["theta_a"], "theta_a")
    gamma = _finite_number(value["gamma"], "gamma")
    if epsilon_plan <= 0:
        raise ValueError("epsilon_plan must be positive")
    if not 0 <= theta_g <= 1 or not 0 <= theta_a <= 1:
        raise ValueError("theta_g and theta_a must lie in [0, 1]")
    if gamma < 0:
        raise ValueError("gamma must be non-negative")
    return {
        "validation_split": _parse_split(value["validation_split"]).as_dict(),
        "objective": _nonempty_string(value["objective"], "objective"),
        "epsilon_plan": epsilon_plan,
        "theta_g": theta_g,
        "theta_a": theta_a,
        "gamma": gamma,
        "candidate_config": _parse_candidate_config(
            value["candidate_config"]
        ).as_dict(),
    }


def load_validation_selection(path: str) -> ValidationSelectionArtifact:
    """Load and validate a complete validation-only selection artifact."""

    if path is None or not str(path).strip():
        raise ValueError("validation selection artifact path is required")
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"validation selection artifact not found: {resolved}")
    raw = resolved.read_bytes()
    try:
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_nonfinite_json,
        )
    except UnicodeDecodeError as exc:
        raise ValueError("validation selection artifact must be UTF-8 JSON") from exc
    payload = _require_exact_fields(payload, _TOP_LEVEL_FIELDS, "validation selection")
    if (
        not isinstance(payload["schema_version"], int)
        or isinstance(payload["schema_version"], bool)
        or payload["schema_version"] != VALIDATION_SELECTION_SCHEMA_VERSION
    ):
        raise ValueError("unsupported validation selection schema_version")
    if payload["selection_complete"] is not True:
        raise ValueError("validation selection must declare selection_complete=true")
    if payload["selection_scope"] != VALIDATION_SELECTION_SCOPE:
        raise ValueError("validation selection scope must be validation_only")

    provenance = _require_exact_fields(
        payload["selection_provenance"],
        _PROVENANCE_FIELDS,
        "selection_provenance",
    )
    for field in _PROVENANCE_FIELDS:
        if provenance[field] is not False:
            raise ValueError(f"selection_provenance.{field} must be false")

    config = _parse_selection_config(
        {field: payload[field] for field in _CONFIG_FIELDS}
    )
    split = _parse_split(config["validation_split"])
    candidates = _parse_candidate_config(config["candidate_config"])
    return ValidationSelectionArtifact(
        path=str(resolved),
        sha256=hashlib.sha256(raw).hexdigest(),
        validation_split=split,
        objective=str(config["objective"]),
        epsilon_plan=float(config["epsilon_plan"]),
        theta_g=float(config["theta_g"]),
        theta_a=float(config["theta_a"]),
        gamma=float(config["gamma"]),
        candidate_config=candidates,
    )
