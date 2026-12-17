"""TraceVLA training and candidate-selection objectives.

Adapted from the Apache-2.0 OpenDriveVLA research implementation and renamed
for the paper-facing TRACE-VLA release.

The helpers in this file keep the five terms in the paper visible instead of
folding risk and trajectory spans into an opaque assistant-language loss.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


IGNORE_INDEX = -100


def tokens_between_markers(
    token_ids: torch.Tensor,
    start_token_id: int,
    end_token_id: int,
) -> torch.Tensor:
    """Return a boolean mask strictly inside each ordered marker pair."""

    if token_ids.dim() != 2:
        raise ValueError("token_ids must have shape (B,L)")
    mask = torch.zeros_like(token_ids, dtype=torch.bool)
    inside = torch.zeros(token_ids.shape[0], device=token_ids.device, dtype=torch.bool)
    for index in range(token_ids.shape[1]):
        current = token_ids[:, index]
        starts = current == start_token_id
        ends = current == end_token_id
        inside = inside | starts
        mask[:, index] = inside & ~starts & ~ends
        inside = inside & ~ends
    return mask


def tokens_including_markers(
    token_ids: torch.Tensor,
    start_token_id: int,
    end_token_id: int,
) -> torch.Tensor:
    """Return each ordered serialized span including its two delimiters.

    The paper losses remain attached to their named risk/trajectory sequences,
    while supervising the delimiters makes those sequences generatable at
    inference instead of treating the four marker tokens as prompt constants.
    """

    if token_ids.dim() != 2:
        raise ValueError("token_ids must have shape (B,L)")
    mask = torch.zeros_like(token_ids, dtype=torch.bool)
    inside = torch.zeros(token_ids.shape[0], device=token_ids.device, dtype=torch.bool)
    for index in range(token_ids.shape[1]):
        current = token_ids[:, index]
        starts = current == start_token_id
        ends = (current == end_token_id) & inside
        inside = inside | starts
        mask[:, index] = inside
        inside = inside & ~ends
    return mask


def masked_causal_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    span_mask: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Next-token CE restricted to a named serialized span."""

    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    shift_mask = span_mask[..., 1:].to(dtype=torch.bool)
    selected = torch.where(
        shift_mask & (shift_labels != ignore_index),
        shift_labels,
        torch.full_like(shift_labels, ignore_index),
    )
    if not (selected != ignore_index).any():
        return shift_logits.sum() * 0.0
    return F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        selected.reshape(-1),
        ignore_index=ignore_index,
    )


def build_planning_outcome_targets(
    candidate_trajectories: torch.Tensor,
    ground_truth_trajectory: torch.Tensor,
    *,
    waypoint_error_threshold: float,
    collision: Optional[torch.Tensor] = None,
    route_violation: Optional[torch.Tensor] = None,
    drivable_violation: Optional[torch.Tensor] = None,
    valid_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build paper-defined safe/unsafe labels for every candidate waypoint.

    Class 0 is safe and class 1 is unsafe.  Unsafe is the union of collision,
    route/drivable violation, and excessive same-time waypoint error.
    """

    if not math.isfinite(float(waypoint_error_threshold)) or waypoint_error_threshold <= 0:
        raise ValueError("waypoint_error_threshold must be positive and finite")
    if candidate_trajectories.dim() != 4 or candidate_trajectories.shape[-1] != 2:
        raise ValueError("candidate_trajectories must be (B,K,T,2)")
    gt = torch.as_tensor(
        ground_truth_trajectory,
        device=candidate_trajectories.device,
        dtype=candidate_trajectories.dtype,
    )
    if gt.dim() == 2:
        gt = gt.unsqueeze(0)
    if gt.shape[0] == 1 and candidate_trajectories.shape[0] > 1:
        gt = gt.expand(candidate_trajectories.shape[0], -1, -1)
    if gt.shape != (candidate_trajectories.shape[0], candidate_trajectories.shape[2], 2):
        raise ValueError("ground_truth_trajectory must be (B,T,2)")
    error = torch.linalg.norm(candidate_trajectories - gt[:, None], dim=-1)
    if valid_mask is None:
        error_valid = torch.ones_like(error, dtype=torch.bool)
    else:
        error_valid = torch.as_tensor(
            valid_mask, device=error.device, dtype=torch.bool
        )
        if error_valid.shape != error.shape:
            raise ValueError("valid_mask must be (B,K,T)")
    # A missing GT waypoint makes only the error predicate unknown.  A positive
    # collision/route/drivable event is independently sufficient to establish
    # the paper's unsafe union and must not be discarded with the GT mask.
    unsafe = (error > waypoint_error_threshold) & error_valid
    event_unsafe = torch.zeros_like(unsafe)
    for event in (collision, route_violation, drivable_violation):
        if event is None:
            continue
        event = torch.as_tensor(event, device=unsafe.device, dtype=torch.bool)
        if event.shape == unsafe.shape[:2]:
            event = event.unsqueeze(-1).expand_as(unsafe)
        if event.shape != unsafe.shape:
            raise ValueError("planning violation masks must be (B,K) or (B,K,T)")
        event_unsafe |= event
    unsafe |= event_unsafe
    # If GT is unavailable and every independent event is false, the complete
    # union is unknown rather than safely negative.
    valid = error_valid | event_unsafe
    return unsafe.long(), valid


def candidate_selection_scores(
    action_log_likelihood: torch.Tensor,
    fused_uncertainty: torch.Tensor,
    feasibility_penalty: torch.Tensor,
    *,
    uncertainty_weight: float = 1.0,
    feasibility_weight: float = 1.0,
) -> torch.Tensor:
    """Paper candidate score ``bar_l - beta_u U - beta_c C``."""

    if not (
        action_log_likelihood.shape
        == fused_uncertainty.shape
        == feasibility_penalty.shape
    ):
        raise ValueError("all candidate terms must have the same (B,K) shape")
    return (
        action_log_likelihood
        - uncertainty_weight * fused_uncertainty
        - feasibility_weight * feasibility_penalty
    )


def build_candidate_ranking_masks(
    candidate_errors: torch.Tensor,
    *,
    waypoint_error_threshold: float,
    collision: Optional[torch.Tensor] = None,
    route_violation: Optional[torch.Tensor] = None,
    drivable_violation: Optional[torch.Tensor] = None,
    grounding_inconsistency: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build the supplementary unique-positive and hard-negative masks.

    The positive is the unique lowest-error non-hard-negative candidate whose
    error does not exceed ``epsilon_plan``. Hard negatives are the union of
    collision, route/drivable violation, and grounded inconsistency. A sample
    without an eligible positive intentionally receives no ranking pair.
    """

    errors = torch.as_tensor(candidate_errors)
    if errors.dim() != 2 or errors.shape[1] < 1:
        raise ValueError("candidate_errors must have shape (B,K), K >= 1")
    if not math.isfinite(float(waypoint_error_threshold)) or waypoint_error_threshold <= 0:
        raise ValueError("waypoint_error_threshold must be positive and finite")
    if bool((errors[torch.isfinite(errors)] < 0.0).any().item()):
        raise ValueError("candidate_errors must be non-negative")

    hard_negative = torch.zeros_like(errors, dtype=torch.bool)
    for event in (
        collision,
        route_violation,
        drivable_violation,
        grounding_inconsistency,
    ):
        if event is None:
            continue
        mask = torch.as_tensor(event, device=errors.device, dtype=torch.bool)
        if mask.dim() == 3 and mask.shape[:2] == errors.shape:
            mask = mask.any(dim=-1)
        if mask.shape != errors.shape:
            raise ValueError("ranking event masks must have shape (B,K) or (B,K,T)")
        hard_negative |= mask

    eligible = (
        torch.isfinite(errors)
        & (errors <= waypoint_error_threshold)
        & ~hard_negative
    )
    positive = torch.zeros_like(eligible)
    masked_errors = errors.masked_fill(~eligible, float("inf"))
    best = masked_errors.argmin(dim=-1)
    rows = eligible.any(dim=-1).nonzero(as_tuple=False).flatten()
    if rows.numel():
        positive[rows, best[rows]] = True
    return positive, hard_negative


def candidate_ranking_loss(
    action_log_likelihood: torch.Tensor,
    fused_uncertainty: torch.Tensor,
    feasibility_penalty: torch.Tensor,
    positive_mask: torch.Tensor,
    hard_negative_mask: torch.Tensor,
    *,
    uncertainty_weight: float = 1.0,
    feasibility_weight: float = 1.0,
    margin: float = 0.2,
) -> torch.Tensor:
    """Pairwise margin loss: compatible low-error plans outrank hard negatives."""

    scores = candidate_selection_scores(
        action_log_likelihood,
        fused_uncertainty,
        feasibility_penalty,
        uncertainty_weight=uncertainty_weight,
        feasibility_weight=feasibility_weight,
    )
    positive_mask = positive_mask.to(device=scores.device, dtype=torch.bool)
    hard_negative_mask = hard_negative_mask.to(device=scores.device, dtype=torch.bool)
    if positive_mask.shape != scores.shape:
        raise ValueError("positive_mask must have shape (B,K)")
    if hard_negative_mask.shape != scores.shape:
        raise ValueError("hard_negative_mask must have shape (B,K)")
    if bool((positive_mask.sum(dim=-1) > 1).any().item()):
        raise ValueError("each sample may have at most one ranking positive")
    if bool((positive_mask & hard_negative_mask).any().item()):
        raise ValueError("a ranking candidate cannot be both positive and hard-negative")
    losses = []
    for batch_index in range(scores.shape[0]):
        positives = scores[batch_index][positive_mask[batch_index]]
        negatives = scores[batch_index][hard_negative_mask[batch_index]]
        if positives.numel() and negatives.numel():
            pairwise = margin - positives[:, None] + negatives[None, :]
            losses.append(F.relu(pairwise).mean())
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


@dataclass(frozen=True)
class TraceVLALossWeights:
    binding: float = 1.0
    cor: float = 1.0
    evidential: float = 1.0
    ranking: float = 1.0


def tracevla_total_loss(
    trajectory_loss: torch.Tensor,
    binding_loss: torch.Tensor,
    cor_loss: torch.Tensor,
    evidential_loss: torch.Tensor,
    ranking_loss: torch.Tensor,
    weights: TraceVLALossWeights = TraceVLALossWeights(),
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Exact five-term Stage-3B objective from the paper."""

    total = (
        trajectory_loss
        + weights.binding * binding_loss
        + weights.cor * cor_loss
        + weights.evidential * evidential_loss
        + weights.ranking * ranking_loss
    )
    return total, {
        "loss_traj": trajectory_loss.detach(),
        "loss_bind": binding_loss.detach(),
        "loss_cor": cor_loss.detach(),
        "loss_evi": evidential_loss.detach(),
        "loss_rank": ranking_loss.detach(),
        "loss_total": total.detach(),
    }
