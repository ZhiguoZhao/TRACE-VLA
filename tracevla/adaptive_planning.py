"""Two-pass uncertainty-guided trajectory planning for TraceVLA.

Adapted from the Apache-2.0 OpenDriveVLA research implementation; the public
version uses the paper's one-pass expansion settings and abstention contract.

The nominal/expanded control flow here deliberately mirrors the paper.  It is
not the earlier three-level temperature heuristic: expansion is triggered only
by the selected candidate's mean grounding or inverse-evidence uncertainty,
and the expanded callback must recompute all candidate outputs once.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, TypeVar, Union

import numpy as np
import torch

from .planning_constraints import kinematic_violation_penalty

from .objectives import candidate_selection_scores


Trajectory = List[Tuple[float, float]]
Number = Union[float, torch.Tensor]


@dataclass(frozen=True)
class DecodingPassConfig:
    name: str
    num_candidates: int
    corridor_radius: float
    support_cap: int
    max_new_tokens: int


@dataclass
class PlanningPassResult:
    trajectories: Sequence[Trajectory]
    action_log_likelihood: torch.Tensor       # (K,)
    action_uncertainty: torch.Tensor           # (K,T)
    grounding_uncertainty: torch.Tensor        # (K,T)
    cor_risk_score: torch.Tensor               # (K,)
    feasibility_penalty: torch.Tensor          # (K,)
    risk_valid: Optional[torch.Tensor] = None   # (K,), strict CoR parser status
    payload: Optional[Dict[str, object]] = None

    def validate(self) -> None:
        candidate_count = len(self.trajectories)
        for name, tensor, ndim in (
            ("action_log_likelihood", self.action_log_likelihood, 1),
            ("action_uncertainty", self.action_uncertainty, 2),
            ("grounding_uncertainty", self.grounding_uncertainty, 2),
            ("cor_risk_score", self.cor_risk_score, 1),
            ("feasibility_penalty", self.feasibility_penalty, 1),
        ):
            if tensor.dim() != ndim or tensor.shape[0] != candidate_count:
                raise ValueError(f"{name} must have candidate dimension K={candidate_count}")
        if self.action_uncertainty.shape != self.grounding_uncertainty.shape:
            raise ValueError("action and grounding uncertainty must share (K,T)")
        for name, tensor in (
            ("action_log_likelihood", self.action_log_likelihood),
            ("action_uncertainty", self.action_uncertainty),
            ("grounding_uncertainty", self.grounding_uncertainty),
            ("feasibility_penalty", self.feasibility_penalty),
        ):
            if not bool(torch.isfinite(tensor).all().item()):
                raise ValueError(f"{name} must be finite")
        for name, tensor in (
            ("action_uncertainty", self.action_uncertainty),
            ("grounding_uncertainty", self.grounding_uncertainty),
            ("feasibility_penalty", self.feasibility_penalty),
        ):
            if bool(((tensor < 0.0) | (tensor > 1.0)).any().item()):
                raise ValueError(f"{name} must lie in [0, 1]")
        if self.risk_valid is not None:
            if self.risk_valid.dim() != 1 or self.risk_valid.shape[0] != candidate_count:
                raise ValueError(f"risk_valid must have candidate dimension K={candidate_count}")
            parsed_scores = self.cor_risk_score[self.risk_valid.to(dtype=torch.bool)]
        else:
            parsed_scores = self.cor_risk_score
        if not bool(torch.isfinite(parsed_scores).all().item()) or bool(
            ((parsed_scores < 0.0) | (parsed_scores > 1.0)).any().item()
        ):
            raise ValueError("parser-valid cor_risk_score values must be finite and in [0, 1]")


def _validate_fusion_weights(beta_action: float, beta_grounding: float, beta_risk: float) -> None:
    weights = (beta_action, beta_grounding, beta_risk)
    if any(weight < 0 for weight in weights):
        raise ValueError("uncertainty fusion weights must be nonnegative")
    if not math.isclose(
        beta_action + beta_grounding, 1.0, rel_tol=1e-6, abs_tol=1e-6
    ):
        raise ValueError("beta_action + beta_grounding must equal 1")


def fuse_uncertainty(
    action_uncertainty: Number,
    grounding_uncertainty: Number,
    cor_risk_score: Number,
    *,
    beta_action: float = 0.5,
    beta_grounding: float = 0.5,
    beta_risk: float = 0.25,
) -> Number:
    """Fuse the two normalized uncertainty scores and independent CoR risk.

    Inputs may already be time-averaged ``(K,)`` values or waypoint-level
    ``(K,T)`` tensors.  When tensors have one extra dimension relative to the
    CoR score, that final waypoint dimension is averaged as in the paper.
    """

    _validate_fusion_weights(beta_action, beta_grounding, beta_risk)
    if torch.is_tensor(action_uncertainty) or torch.is_tensor(grounding_uncertainty) or torch.is_tensor(cor_risk_score):
        reference = next(
            value for value in (action_uncertainty, grounding_uncertainty, cor_risk_score)
            if torch.is_tensor(value)
        )
        action = torch.as_tensor(action_uncertainty, device=reference.device, dtype=reference.dtype)
        grounding = torch.as_tensor(grounding_uncertainty, device=reference.device, dtype=reference.dtype)
        risk = torch.as_tensor(cor_risk_score, device=reference.device, dtype=reference.dtype)
        if action.dim() == risk.dim() + 1:
            action = action.mean(dim=-1)
        if grounding.dim() == risk.dim() + 1:
            grounding = grounding.mean(dim=-1)
        return beta_action * action + beta_grounding * grounding + beta_risk * risk
    return (
        beta_action * float(action_uncertainty)
        + beta_grounding * float(grounding_uncertainty)
        + beta_risk * float(cor_risk_score)
    )


def length_normalized_action_log_likelihood(
    token_log_probabilities: torch.Tensor,
    action_token_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean trajectory-span log probability for every generated branch."""

    if token_log_probabilities.shape != action_token_mask.shape:
        raise ValueError("token log probabilities and action mask must have identical shape")
    if not bool(torch.isfinite(token_log_probabilities).all().item()):
        raise ValueError("token log probabilities must be finite")
    mask = action_token_mask.to(dtype=token_log_probabilities.dtype)
    token_count = mask.sum(dim=-1)
    if bool((token_count == 0).any().item()):
        raise ValueError("each candidate requires at least one trajectory token")
    return (token_log_probabilities * mask).sum(dim=-1) / token_count


def rerank_trajectories(
    action_log_likelihoods: Sequence[float],
    fused_uncertainties: Sequence[float],
    feasibility_penalties: Sequence[float],
    *,
    uncertainty_weight: float = 1.0,
    feasibility_weight: float = 1.0,
) -> List[Tuple[int, float]]:
    """Return descending indices under the paper's candidate score."""

    log_likelihood = torch.as_tensor(action_log_likelihoods, dtype=torch.float32).unsqueeze(0)
    uncertainty = torch.as_tensor(fused_uncertainties, dtype=torch.float32).unsqueeze(0)
    feasibility = torch.as_tensor(feasibility_penalties, dtype=torch.float32).unsqueeze(0)
    scores = candidate_selection_scores(
        log_likelihood,
        uncertainty,
        feasibility,
        uncertainty_weight=uncertainty_weight,
        feasibility_weight=feasibility_weight,
    )[0]
    return sorted(enumerate(scores.tolist()), key=lambda item: item[1], reverse=True)


def compute_trajectory_smoothness(trajectory: Trajectory) -> float:
    """Compatibility diagnostic; final selection uses feasibility ``C_k``."""

    if len(trajectory) < 3:
        return 0.0
    points = np.asarray(trajectory, dtype=np.float32)
    return -float(np.square(np.diff(points, n=2, axis=0)).sum())


class KinematicConstraints:
    def __init__(self, a_max: float = 4.0, kappa_max: float = 0.2, dt: float = 0.5):
        self.a_max = a_max
        self.kappa_max = kappa_max
        self.dt = dt

    def trajectory_penalty(self, trajectory: Trajectory, ego_speed: float = 0.0) -> float:
        if not trajectory:
            return 1.0
        points = torch.as_tensor(trajectory, dtype=torch.float64).unsqueeze(0)
        penalty = kinematic_violation_penalty(
            points,
            ego_speed=ego_speed,
            dt=self.dt,
            a_max=self.a_max,
            kappa_max=self.kappa_max,
        )
        return float(penalty.item())

    def is_feasible_waypoint(
        self,
        prev_xy: Tuple[float, float],
        curr_xy: Tuple[float, float],
        prev_speed: float,
    ) -> bool:
        displacement = math.dist(prev_xy, curr_xy)
        speed = displacement / self.dt
        return abs(speed - prev_speed) / self.dt <= self.a_max


PassCallback = Callable[[DecodingPassConfig], PlanningPassResult]


class UncertaintyAdaptiveDecoder:
    """Controller for the nominal pass and optional single expanded pass."""

    def __init__(
        self,
        grounding_threshold: float = 0.50,
        action_threshold: float = 0.50,
        num_candidates_nominal: int = 1,
        num_candidates_expanded: int = 6,
        support_cap_nominal: int = 4,
        support_cap_expanded: int = 8,
        corridor_radius_nominal: float = 2.0,
        corridor_radius_expanded: float = 4.0,
        max_new_tokens: int = 512,
        beta_action: float = 0.5,
        beta_grounding: float = 0.5,
        beta_risk: float = 0.25,
        uncertainty_weight: float = 1.0,
        feasibility_weight: float = 1.0,
    ):
        if num_candidates_expanded < num_candidates_nominal:
            raise ValueError("expanded pass must not reduce the candidate set")
        if support_cap_expanded < support_cap_nominal:
            raise ValueError("expanded pass must not reduce evidence support")
        if corridor_radius_expanded < corridor_radius_nominal:
            raise ValueError("expanded pass must not tighten the corridor")
        _validate_fusion_weights(beta_action, beta_grounding, beta_risk)
        self.grounding_threshold = grounding_threshold
        self.action_threshold = action_threshold
        self.beta_action = beta_action
        self.beta_grounding = beta_grounding
        self.beta_risk = beta_risk
        self.uncertainty_weight = uncertainty_weight
        self.feasibility_weight = feasibility_weight
        self.kinematic_constraints = KinematicConstraints()
        self.nominal = DecodingPassConfig(
            "nominal",
            num_candidates_nominal,
            corridor_radius_nominal,
            support_cap_nominal,
            max_new_tokens,
        )
        self.expanded = DecodingPassConfig(
            "expanded",
            num_candidates_expanded,
            corridor_radius_expanded,
            support_cap_expanded,
            max_new_tokens,
        )

    def get_pass_config(self, expanded: bool = False) -> DecodingPassConfig:
        return self.expanded if expanded else self.nominal

    def get_generation_config(self, expanded: bool = False) -> Dict[str, object]:
        """Per-branch generation kwargs; candidate branches are looped explicitly."""

        config = self.get_pass_config(expanded)
        return {
            "do_sample": False,
            "num_beams": 1,
            "num_return_sequences": 1,
            "max_new_tokens": config.max_new_tokens,
        }

    def fused_uncertainty(self, result: PlanningPassResult) -> torch.Tensor:
        result.validate()
        risk_score = result.cor_risk_score
        if result.risk_valid is not None:
            # Parser-invalid outputs are removed before risk aggregation, as
            # specified in the supplementary deployment protocol.
            risk_score = risk_score.masked_fill(
                ~result.risk_valid.to(device=risk_score.device, dtype=torch.bool),
                0.0,
            )
        return fuse_uncertainty(
            result.action_uncertainty,
            result.grounding_uncertainty,
            risk_score,
            beta_action=self.beta_action,
            beta_grounding=self.beta_grounding,
            beta_risk=self.beta_risk,
        )

    def candidate_scores(self, result: PlanningPassResult) -> torch.Tensor:
        fused = self.fused_uncertainty(result)
        return candidate_selection_scores(
            result.action_log_likelihood.unsqueeze(0),
            fused.unsqueeze(0),
            result.feasibility_penalty.unsqueeze(0),
            uncertainty_weight=self.uncertainty_weight,
            feasibility_weight=self.feasibility_weight,
        )[0]

    def select_candidate_index(
        self,
        result: PlanningPassResult,
        *,
        collision_free: Optional[Sequence[bool]] = None,
        route_valid: Optional[Sequence[bool]] = None,
    ) -> Tuple[Optional[int], Dict[str, object]]:
        result.validate()
        scores = self.candidate_scores(result)
        valid = torch.ones_like(scores, dtype=torch.bool)
        if result.risk_valid is not None:
            valid &= result.risk_valid.to(device=scores.device, dtype=torch.bool)
        if collision_free is not None:
            collision_mask = torch.as_tensor(
                collision_free, device=scores.device, dtype=torch.bool
            )
            if collision_mask.shape != valid.shape:
                raise ValueError("collision_free must have shape (K,)")
            valid &= collision_mask
        if route_valid is not None:
            route_mask = torch.as_tensor(
                route_valid, device=scores.device, dtype=torch.bool
            )
            if route_mask.shape != valid.shape:
                raise ValueError("route_valid must have shape (K,)")
            valid &= route_mask
        all_filtered = not bool(valid.any().item())
        selected = None
        if not all_filtered:
            filtered = scores.masked_fill(~valid, float("-inf"))
            selected = int(filtered.argmax().item())
        return selected, {
            "selected_index": selected,
            "candidate_scores": scores.detach().cpu().tolist(),
            "action_log_likelihood": result.action_log_likelihood.detach().cpu().tolist(),
            "fused_uncertainty": self.fused_uncertainty(result).detach().cpu().tolist(),
            "feasibility_penalty": result.feasibility_penalty.detach().cpu().tolist(),
            "valid_after_filter": valid.detach().cpu().tolist(),
            "abstained": all_filtered,
        }

    def should_expand(self, result: PlanningPassResult, selected_index: int) -> Tuple[bool, Dict[str, object]]:
        mean_grounding = float(result.grounding_uncertainty[selected_index].mean().item())
        mean_action = float(result.action_uncertainty[selected_index].mean().item())
        expand = mean_grounding > self.grounding_threshold or mean_action > self.action_threshold
        return expand, {
            "selected_grounding_uncertainty": mean_grounding,
            "selected_action_uncertainty": mean_action,
            "grounding_threshold": self.grounding_threshold,
            "action_threshold": self.action_threshold,
        }

    @staticmethod
    def _boolean_filter(value: object, name: str) -> bool:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if torch.is_tensor(value) and value.numel() == 1 and value.dtype == torch.bool:
            return bool(value.item())
        raise ValueError(f"{name} must be an explicit boolean")

    @staticmethod
    def _final_filters(
        result: PlanningPassResult,
    ) -> Tuple[Sequence[bool], Sequence[bool]]:
        """Read mandatory final collision and route/drivable filters.

        Missing filter evidence is an integration error, never an implicit
        safe value. Parser-invalid branches are handled independently through
        ``PlanningPassResult.risk_valid``.
        """

        payload = result.payload or {}
        branches = payload.get("branches", None)
        if (
            not isinstance(branches, Sequence)
            or isinstance(branches, (str, bytes))
            or len(branches) != len(result.trajectories)
        ):
            raise ValueError("final filtering requires one branch record per candidate")
        collision_free = []
        map_boundary_valid = []
        for branch in branches:
            if not isinstance(branch, Mapping):
                raise ValueError("each final-filter branch must be a mapping")
            if "collision_free" not in branch:
                raise ValueError("final-filter branch is missing collision_free")
            collision_free.append(
                UncertaintyAdaptiveDecoder._boolean_filter(
                    branch["collision_free"], "collision_free"
                )
            )
            if "map_boundary_valid" in branch:
                map_boundary_valid.append(
                    UncertaintyAdaptiveDecoder._boolean_filter(
                        branch["map_boundary_valid"], "map_boundary_valid"
                    )
                )
            elif "route_valid" in branch and "drivable_region_valid" in branch:
                map_boundary_valid.append(
                    UncertaintyAdaptiveDecoder._boolean_filter(
                        branch["route_valid"], "route_valid"
                    )
                    and UncertaintyAdaptiveDecoder._boolean_filter(
                        branch["drivable_region_valid"], "drivable_region_valid"
                    )
                )
            else:
                raise ValueError(
                    "final-filter branch requires map_boundary_valid or both "
                    "route_valid and drivable_region_valid"
                )
        return collision_free, map_boundary_valid

    def run_two_pass(
        self,
        nominal_pass: PassCallback,
        expanded_pass: PassCallback,
        *,
        enforce_final_filters: bool = True,
    ) -> Tuple[PlanningPassResult, Optional[int], Dict[str, object]]:
        nominal_result = nominal_pass(self.nominal)
        nominal_result.validate()
        # Eq. candidate_selection chooses k0* before the expansion decision.
        # Collision/map-boundary filtering is reserved for the final set.
        nominal_index, nominal_selection = self.select_candidate_index(
            nominal_result
        )
        if nominal_index is None:
            return nominal_result, None, {
                "pass_count": 1,
                "expanded": False,
                "nominal_selection": nominal_selection,
                "trigger": {"reason": "no parser-valid nominal candidate"},
                "final_selection": nominal_selection,
                "final_filters_enforced": bool(enforce_final_filters),
            }
        expand, trigger = self.should_expand(nominal_result, nominal_index)
        if expand:
            final_result = expanded_pass(self.expanded)
            final_result.validate()
            if enforce_final_filters:
                final_collision, final_route = self._final_filters(final_result)
                final_index, final_selection = self.select_candidate_index(
                    final_result,
                    collision_free=final_collision,
                    route_valid=final_route,
                )
            else:
                final_index, final_selection = self.select_candidate_index(
                    final_result
                )
            pass_count = 2
        else:
            final_result = nominal_result
            if enforce_final_filters:
                final_collision, final_route = self._final_filters(final_result)
                final_index, final_selection = self.select_candidate_index(
                    final_result,
                    collision_free=final_collision,
                    route_valid=final_route,
                )
            else:
                final_index, final_selection = self.select_candidate_index(
                    final_result
                )
            pass_count = 1
        return final_result, final_index, {
            "pass_count": pass_count,
            "expanded": expand,
            "nominal_selection": nominal_selection,
            "trigger": trigger,
            "final_selection": final_selection,
            "final_filters_enforced": bool(enforce_final_filters),
        }

    def select_best_trajectory(
        self,
        candidate_trajs: Sequence[Trajectory],
        *,
        action_log_likelihoods: Sequence[float],
        fused_uncertainties: Sequence[float],
        feasibility_penalties: Sequence[float],
        collision_free: Optional[Sequence[bool]] = None,
        route_valid: Optional[Sequence[bool]] = None,
    ) -> Tuple[Optional[Trajectory], Dict[str, object]]:
        """Compatibility wrapper around the exact final score and filters."""

        horizon = 1
        result = PlanningPassResult(
            trajectories=candidate_trajs,
            action_log_likelihood=torch.as_tensor(action_log_likelihoods, dtype=torch.float32),
            action_uncertainty=torch.as_tensor(fused_uncertainties, dtype=torch.float32).view(-1, horizon),
            grounding_uncertainty=torch.zeros(len(candidate_trajs), horizon),
            cor_risk_score=torch.zeros(len(candidate_trajs)),
            feasibility_penalty=torch.as_tensor(feasibility_penalties, dtype=torch.float32),
        )
        # The supplied values are already fused, so use them directly here.
        scores = candidate_selection_scores(
            result.action_log_likelihood.unsqueeze(0),
            torch.as_tensor(fused_uncertainties, dtype=torch.float32).unsqueeze(0),
            result.feasibility_penalty.unsqueeze(0),
            uncertainty_weight=self.uncertainty_weight,
            feasibility_weight=self.feasibility_weight,
        )[0]
        valid = torch.ones_like(scores, dtype=torch.bool)
        if collision_free is not None:
            valid &= torch.as_tensor(collision_free, dtype=torch.bool)
        if route_valid is not None:
            valid &= torch.as_tensor(route_valid, dtype=torch.bool)
        abstained = not bool(valid.any().item())
        selected = None if abstained else int(
            scores.masked_fill(~valid, float("-inf")).argmax()
        )
        trajectory = None if selected is None else list(candidate_trajs[selected])
        return trajectory, {
            "selected_index": selected,
            "candidate_scores": scores.tolist(),
            "valid_after_filter": valid.tolist(),
            "abstained": abstained,
        }


class SafetyConstrainedLogitsProcessor:
    """Removed legacy interface.

    TraceVLA filters final candidates with explicit collision/map/kinematic
    feasibility rather than silently applying a no-op token processor.
    """

    def __init__(self, *args, **kwargs):
        raise RuntimeError(
            "SafetyConstrainedLogitsProcessor is not part of the paper-aligned decoder; "
            "provide feasibility penalties and final candidate masks instead"
        )
