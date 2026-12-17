"""Trajectory-indexed grounding (TIG) for TraceVLA.

Adapted from the Apache-2.0 OpenDriveVLA research implementation; renamed and
reconfigured for the paper-facing TRACE-VLA release.

This module follows the computation in ``main.tex``: command-compatible
candidate anchors define waypoint queries, plan-relative evidence is masked by
geometry, sparse 1.5-entmax produces an explicit binding tensor, and the same
grounded slots are exposed to the language decoder and uncertainty heads.

The implementation is configurable, while the reported AAAI operating point
is recorded in ``configs/trace_vla_aaai.json`` and used as the public default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .planning_constraints import point_to_polyline_distance


Trajectory = Sequence[Tuple[float, float]]


def entmax15(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Exact alpha=1.5 entmax with a differentiable closed-form threshold.

    Invalid entries should already have a large finite negative logit.  Using a
    finite value avoids ``0 * -inf`` in the Fenchel--Young objective while the
    squared threshold still assigns exact zero probability to masked entries.
    """

    if logits.numel() == 0:
        return logits
    original_dtype = logits.dtype
    compute_dtype = (
        torch.float32
        if logits.dtype in (torch.float16, torch.bfloat16)
        else logits.dtype
    )
    x = torch.nan_to_num(
        logits.to(compute_dtype),
        nan=-1e4,
        posinf=1e4,
        neginf=-1e4,
    ) / 2.0
    x_sorted, _ = torch.sort(x, dim=dim, descending=True)
    rho_shape = [1] * x.dim()
    rho_shape[dim] = x.shape[dim]
    rho = torch.arange(1, x.shape[dim] + 1, device=x.device, dtype=x.dtype).view(rho_shape)
    mean = x_sorted.cumsum(dim) / rho
    mean_sq = x_sorted.square().cumsum(dim) / rho
    ss = rho * (mean_sq - mean.square())
    delta = (1.0 - ss) / rho
    eps = torch.finfo(x.dtype).eps
    taus = mean - torch.sqrt(delta.clamp_min(eps))
    support = taus <= x_sorted
    support_size = support.sum(dim=dim, keepdim=True).clamp_min(1)
    tau_star = taus.gather(dim, support_size - 1)
    probs = (x - tau_star).clamp_min(0.0).square()
    probs = probs / probs.sum(dim=dim, keepdim=True).clamp_min(
        torch.finfo(probs.dtype).eps
    )
    return probs.to(original_dtype)


def entmax15_fenchel_young_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    dim: int = -1,
) -> torch.Tensor:
    """Mean Fenchel--Young loss paired with alpha=1.5 entmax.

    ``targets`` must be a probability distribution over valid keys.  The
    implementation uses the Tsallis regularizer whose gradient map is the
    ``entmax15`` function above; it never takes ``log(target)`` and is therefore
    well-defined for sparse targets and sparse predictions.
    """

    logits_float = torch.nan_to_num(
        logits.float(),
        nan=-1e4,
        posinf=1e4,
        neginf=-1e4,
    )
    targets = targets.float()
    if valid_mask is not None:
        targets = targets.masked_fill(~valid_mask, 0.0)
        logits_float = logits_float.masked_fill(~valid_mask, -1e4)
    targets = targets / targets.sum(dim=dim, keepdim=True).clamp_min(1e-12)
    probs = entmax15(logits_float, dim=dim)
    omega_probs = (probs.pow(1.5).sum(dim=dim) - 1.0) / 0.75
    omega_targets = (targets.pow(1.5).sum(dim=dim) - 1.0) / 0.75
    linear = ((probs - targets) * logits_float).sum(dim=dim)
    return (linear - omega_probs + omega_targets).clamp_min(0.0).mean()


@dataclass
class TIGOutput:
    """Structured TIG output.

    The final evidence key is the global fallback token and has original index
    ``-1``.  ``grounding_uncertainty`` is waypoint-level ``u_grd`` from the
    paper; ``alignment_entropy`` is only its time average for compatibility.
    """

    alignment: torch.Tensor                 # (B, K, T, N+1)
    binding_logits: torch.Tensor             # (B, K, T, N+1)
    valid_evidence_mask: torch.Tensor        # (B, K, T, N+1)
    grounded_slots: torch.Tensor             # (B, K, T, H)
    binding_conditioning_slots: torch.Tensor # (B, K, T, H), explicit A encoding
    evidence_values: torch.Tensor            # (B, K, T, N+1, H), W_u w_{k,i,n}
    candidate_trajectories: torch.Tensor     # (B, K, T, 2)
    visual_tokens: torch.Tensor              # (B, N+1, H)
    visual_mask: torch.Tensor                # (B, N+1)
    token_type_ids: torch.Tensor             # (B, N+1), fallback type == 3
    original_token_indices: torch.Tensor     # (N+1,), fallback == -1
    evidence_xy: torch.Tensor                 # (B, T, N+1, 2), NaN if undefined
    grounding_uncertainty: torch.Tensor      # (B, K, T)
    feasibility_penalty: torch.Tensor        # (B, K)
    relation_mode: str
    binding_target_mode: str = "none"
    binding_targets: Optional[torch.Tensor] = None
    binding_target_components: Optional[Dict[str, torch.Tensor]] = None
    binding_loss: Optional[torch.Tensor] = None
    temporal_binding_loss: Optional[torch.Tensor] = None
    collision_entity_indices: Optional[torch.Tensor] = None  # (B,K,T), original token id
    collision_clearances: Optional[torch.Tensor] = None       # (B,K,T), footprint meters
    command_route: Optional[torch.Tensor] = None               # (B,R,2), predicted-map route

    @property
    def alignment_entropy(self) -> torch.Tensor:
        return self.grounding_uncertainty.mean(dim=-1)

    @property
    def candidate_scores(self) -> torch.Tensor:
        """Grounding reliability only; this is not action log-likelihood."""

        return (1.0 - self.alignment_entropy).clamp(0.0, 1.0)

    @property
    def collision_free_scores(self) -> torch.Tensor:
        """Compatibility view of externally supplied feasibility penalties."""

        return (1.0 - self.feasibility_penalty).clamp(0.0, 1.0)

    def planning_slots(self, candidate_index: Optional[int] = None) -> torch.Tensor:
        """Return exactly one paper planning slot ``g_{k,i}`` per pair.

        With ``K=6`` and ``T=6`` the unselected tensor therefore contains 36
        planning slots.  The explicit binding tensor is exposed only through
        :meth:`cor_conditioning_slots`; it is never serialized as another
        planning slot or supplied to the trajectory decoder.
        """

        if candidate_index is not None:
            return self.grounded_slots[:, candidate_index]
        bsz, num_candidates, horizon, hidden = self.grounded_slots.shape
        return self.grounded_slots.reshape(
            bsz, num_candidates * horizon, hidden
        )

    def cor_conditioning_slots(
        self, candidate_index: Optional[int] = None
    ) -> torch.Tensor:
        """Return a one-slot-per-step CoR interface conditioned on ``G`` and ``A``.

        ``binding_conditioning_slots`` is a learned encoding of each complete
        row ``A_{k,i,:}``.  Adding its residual to the exact grounded value
        exposes both paper conditioning variables to the CoR-only decoder pass
        without changing the number or definition of planning slots.
        """

        cor_slots = self.grounded_slots + self.binding_conditioning_slots
        if candidate_index is not None:
            return cor_slots[:, candidate_index]
        bsz, num_candidates, horizon, hidden = cor_slots.shape
        return cor_slots.reshape(bsz, num_candidates * horizon, hidden)

    def conditioning_slots(self, candidate_index: Optional[int] = None) -> torch.Tensor:
        """Compatibility alias for the trajectory decoder's G-only slots."""

        return self.planning_slots(candidate_index)

    def decoder_conditioning_slots(
        self,
        candidate_index: Optional[int],
        *,
        mode: str,
    ) -> torch.Tensor:
        """Return the fixed ``K*T`` slot bank for one decoder branch.

        Every branch inserts all planning-slot positions required by the paper.
        Only its own candidate block carries information; the other blocks are
        fixed zeros, so branch ``k`` still conditions on ``G_k`` rather than on
        competing candidates.  CoR substitutes the selected block with its
        ``G+A`` side interface while trajectory generation remains G-only.
        """

        if mode == "trajectory":
            source = self.grounded_slots
        elif mode == "cor":
            source = self.grounded_slots + self.binding_conditioning_slots
        else:
            raise ValueError("decoder slot mode must be 'trajectory' or 'cor'")
        if candidate_index is not None:
            if not 0 <= int(candidate_index) < source.shape[1]:
                raise IndexError("candidate_index is outside the planning-slot bank")
            selector = torch.nn.functional.one_hot(
                torch.tensor(int(candidate_index), device=source.device),
                num_classes=source.shape[1],
            ).to(dtype=source.dtype)
            source = source * selector.view(1, -1, 1, 1)
        bsz, num_candidates, horizon, hidden = source.shape
        return source.reshape(bsz, num_candidates * horizon, hidden)

    def flattened_slots(self, candidate_index: Optional[int] = None) -> torch.Tensor:
        """Compatibility alias for the paper's G-only planning slots."""

        return self.planning_slots(candidate_index)

    def to_metadata(
        self, max_candidates: Optional[int] = None
    ) -> Dict[str, object]:
        reliability = self.candidate_scores.detach().float().cpu()
        uncertainty = self.grounding_uncertainty.detach().float().cpu()
        alignment = self.alignment.detach().float().cpu()
        top_key = alignment.argmax(dim=-1)
        original = self.original_token_indices.detach().cpu()
        traced = original[top_key]
        limit = reliability.shape[1]
        if max_candidates is not None:
            limit = min(int(max_candidates), limit)
        support_indices = []
        support_weights = []
        for candidate_index in range(limit):
            candidate_indices = []
            candidate_weights = []
            for step_index in range(alignment.shape[2]):
                row = alignment[0, candidate_index, step_index]
                active = row > 0
                candidate_indices.append(original[active].tolist())
                candidate_weights.append(row[active].tolist())
            support_indices.append(candidate_indices)
            support_weights.append(candidate_weights)
        return {
            "enabled": True,
            "relation_mode": self.relation_mode,
            "num_candidates": int(reliability.shape[1]),
            "horizon": int(self.grounded_slots.shape[2]),
            "num_visual_tokens": int(self.visual_tokens.shape[1] - 1),
            "has_global_fallback": True,
            "conditioning_order": (
                "one_slot_per_step_cor_g_plus_a_trajectory_g_only"
            ),
            "binding_target_mode": self.binding_target_mode,
            "grounding_reliability": reliability[0, :limit].tolist(),
            "grounding_uncertainty": uncertainty[0, :limit].tolist(),
            "top_visual_indices": traced[0, :limit].tolist(),
            "original_visual_indices": original.tolist(),
            "visual_token_type_ids": self.token_type_ids[0].detach().cpu().tolist(),
            "evidence_xy": self.evidence_xy[0].detach().float().cpu().tolist(),
            "binding_support_indices": support_indices,
            "binding_support_weights": support_weights,
            "valid_evidence_counts": self.valid_evidence_mask[0, :limit].sum(dim=-1).cpu().tolist(),
        }


def require_candidate_cor_target_support(
    output: TIGOutput,
    batch_index: int,
    candidate_index: int,
    step_index: int,
    original_token_index: int,
    expected_token_type: Optional[int] = None,
) -> int:
    """Validate a training CoR entity against the corresponding ``A*`` row.

    The learned entmax alignment may legitimately be sparse or still wrong at
    random initialization.  Training therefore requires the label entity to
    be present in the geometric target and retained in the final *eligible*
    alignment mask; :math:`L_{bind}` is what teaches its predicted mass.
    """

    targets = output.binding_targets
    if targets is None:
        raise RuntimeError("candidate CoR training requires binding target A*")
    if targets.shape != output.alignment.shape:
        raise RuntimeError("binding target A* and final alignment shapes differ")
    if output.valid_evidence_mask.shape != output.alignment.shape:
        raise RuntimeError("final alignment support mask has an invalid shape")
    if not (0 <= batch_index < targets.shape[0]):
        raise IndexError("candidate CoR batch index is out of range")
    if not (0 <= candidate_index < targets.shape[1]):
        raise IndexError("candidate CoR candidate index is out of range")
    if not (0 <= step_index < targets.shape[2]):
        raise IndexError("candidate CoR step index is out of range")

    matching = output.original_token_indices == int(original_token_index)
    if int(matching.sum().item()) != 1:
        raise RuntimeError(
            "candidate CoR entity does not identify exactly one evidence token"
        )
    key_index = int(matching.nonzero(as_tuple=False)[0].item())
    if expected_token_type is not None:
        actual_type = int(output.token_type_ids[batch_index, key_index].item())
        if actual_type != int(expected_token_type):
            raise RuntimeError("candidate CoR entity has the wrong evidence type")

    target_weight = targets[
        batch_index, candidate_index, step_index, key_index
    ]
    if not bool(torch.isfinite(target_weight).item()) or not bool(
        (target_weight > 0).item()
    ):
        raise RuntimeError(
            "candidate CoR entity/time is outside the corresponding A* nonzero support"
        )
    if not bool(
        output.valid_evidence_mask[
            batch_index, candidate_index, step_index, key_index
        ].item()
    ):
        raise RuntimeError(
            "candidate CoR A* entity was removed from the final alignment support"
        )
    return key_index


def _as_batched_tokens(tokens: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if tokens is None or tokens.numel() == 0:
        return None
    if tokens.dim() == 2:
        return tokens.unsqueeze(0)
    if tokens.dim() == 3:
        return tokens
    raise ValueError(f"Expected (N,H) or (B,N,H), got {tuple(tokens.shape)}")


def _linear_resample_horizon(trajs: torch.Tensor, horizon: int) -> torch.Tensor:
    if trajs.shape[-2] == horizon:
        return trajs
    bsz, num_candidates, old_horizon, xy_dim = trajs.shape
    flat = trajs.reshape(bsz * num_candidates, old_horizon, xy_dim).transpose(1, 2)
    resized = F.interpolate(flat, size=horizon, mode="linear", align_corners=True)
    return resized.transpose(1, 2).reshape(bsz, num_candidates, horizon, xy_dim)


def trajectories_to_tensor(
    trajectories: Sequence[Trajectory],
    device: torch.device,
    dtype: torch.dtype,
    horizon: int,
) -> torch.Tensor:
    if not trajectories:
        raise ValueError("trajectories must not be empty")
    arrays: List[torch.Tensor] = []
    for trajectory in trajectories:
        if not trajectory:
            raise ValueError("empty trajectory candidate")
        array = torch.as_tensor(trajectory, device=device, dtype=dtype)
        if array.dim() != 2 or array.shape[-1] != 2:
            raise ValueError(f"Expected trajectory (T,2), got {tuple(array.shape)}")
        arrays.append(array)
    max_len = max(array.shape[0] for array in arrays)
    padded = []
    for array in arrays:
        if array.shape[0] < max_len:
            array = torch.cat([array, array[-1:].expand(max_len - array.shape[0], 2)], dim=0)
        padded.append(array)
    return _linear_resample_horizon(torch.stack(padded).unsqueeze(0), horizon)


class TrajectoryIndexedGrounding(nn.Module):
    """Paper-aligned TIG module.

    ``visual_xy`` may be current/fixed geometry ``(B,N,2)`` or waypoint-aligned
    predicted geometry ``(B,T,N,2)``.  Missing scene geometry receives a learned
    type-conditioned relation.  Missing agent/map geometry is masked, while an
    appended global key is always valid.
    """

    def __init__(
        self,
        hidden_size: int,
        num_candidates: int = 6,
        horizon: int = 6,
        max_candidates: int = 6,
        relation_radius: float = 60.0,
        corridor_radius: float = 2.0,
        expanded_corridor_radius: float = 4.0,
        support_cap: int = 4,
        expanded_support_cap: int = 8,
        temporal_loss_weight: float = 0.1,
        weak_target_temperature: float = 4.0,
        insert_slots: bool = True,
        strict: bool = False,
    ):
        super().__init__()
        if support_cap < 1 or expanded_support_cap < 1:
            raise ValueError("support caps must be positive")
        if num_candidates < 1 or max_candidates < 1:
            raise ValueError("candidate counts must be positive")
        if num_candidates > max_candidates:
            raise ValueError("num_candidates cannot exceed max_candidates")
        self.hidden_size = hidden_size
        self.num_candidates = num_candidates
        self.horizon = horizon
        self.max_candidates = max_candidates
        self.relation_radius = relation_radius
        self.corridor_radius = corridor_radius
        self.expanded_corridor_radius = expanded_corridor_radius
        self.support_cap = support_cap
        self.expanded_support_cap = expanded_support_cap
        self.temporal_loss_weight = temporal_loss_weight
        self.weak_target_temperature = weak_target_temperature
        self.insert_slots = insert_slots
        self.strict = strict

        # W_v per structured token family.
        self.scene_proj = nn.Linear(hidden_size, hidden_size)
        self.track_proj = nn.Linear(hidden_size, hidden_size)
        self.map_proj = nn.Linear(hidden_size, hidden_size)
        self.type_embed = nn.Embedding(4, hidden_size)
        self.global_fallback = nn.Parameter(torch.zeros(1, 1, hidden_size))

        self.anchor_embed = nn.Linear(2, hidden_size)
        self.time_embed = nn.Embedding(horizon, hidden_size)
        self.candidate_embed = nn.Embedding(self.max_candidates, hidden_size)
        self.command_embed = nn.Embedding(4, hidden_size)
        self.query_mlp = nn.Sequential(
            nn.Linear(hidden_size * 5, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.query_proj = nn.Linear(hidden_size, hidden_size)

        # r=[dx,dy,dist,relative heading,type,geometry-validity].
        self.relation_proj = nn.Sequential(
            nn.Linear(6, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.missing_relation_embed = nn.Embedding(4, hidden_size)
        self.key_proj = nn.Linear(hidden_size, hidden_size)
        self.value_proj = nn.Linear(hidden_size, hidden_size)
        # A separate token represents each binding row A_{k,i,:}.  Token-index
        # sinusoids preserve evidence identity for arbitrary N; this branch is
        # deliberately separate from the exact grounded value sum below.
        self.binding_type_embed = nn.Embedding(4, hidden_size)
        self.binding_slot_proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        # Kept only so pre-alignment checkpoints remain loadable.  The paper's
        # slot is the exact weighted value sum, so this frozen module is not
        # used in forward().
        self.slot_norm = nn.LayerNorm(hidden_size)
        self.slot_norm.requires_grad_(False)

        anchors = self._build_default_anchors(num_candidates, horizon)
        self.anchor_offsets = nn.Parameter(anchors)
        nn.init.normal_(self.global_fallback, std=0.02)

    def intervene_evidence(
        self,
        output: TIGOutput,
        excluded_original_indices: Sequence[int],
    ) -> TIGOutput:
        """Recompute ``A`` and ``G`` after a controlled entity intervention.

        Indices are the original structured-token indices exported by
        :meth:`TIGOutput.to_metadata`.  The global fallback (index ``-1``)
        remains available, so removing all local support is well-defined.
        """

        excluded = torch.as_tensor(
            list(excluded_original_indices),
            device=output.binding_logits.device,
            dtype=output.original_token_indices.dtype,
        )
        if excluded.numel() == 0:
            return output
        if bool((excluded == -1).any().item()):
            raise ValueError("the always-valid global fallback cannot be excluded")
        remove = (
            output.original_token_indices.view(1, 1, 1, -1, 1)
            == excluded.view(1, 1, 1, 1, -1)
        ).any(dim=-1)
        valid = output.valid_evidence_mask & ~remove
        valid[..., -1] = True
        logits = output.binding_logits.masked_fill(~valid, -1e4)
        alignment = entmax15(logits, dim=-1).masked_fill(~valid, 0.0)
        alignment = alignment / alignment.sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-12)
        grounded = (alignment.unsqueeze(-1) * output.evidence_values).sum(dim=3)
        binding_conditioning = self.encode_binding_alignment(
            alignment, output.token_type_ids
        )
        counts = valid.sum(dim=-1)
        entropy = -(
            alignment.clamp_min(1e-12)
            * alignment.clamp_min(1e-12).log()
        ).sum(dim=-1)
        grounding_uncertainty = torch.where(
            counts > 1,
            entropy / counts.to(entropy.dtype).log().clamp_min(1e-12),
            torch.zeros_like(entropy),
        ).clamp(0.0, 1.0)
        return replace(
            output,
            alignment=alignment,
            binding_logits=logits,
            valid_evidence_mask=valid,
            grounded_slots=grounded,
            binding_conditioning_slots=binding_conditioning,
            grounding_uncertainty=grounding_uncertainty,
            relation_mode=output.relation_mode + "|controlled_intervention",
            binding_targets=None,
            binding_target_components=None,
            binding_loss=None,
            temporal_binding_loss=None,
        )

    @staticmethod
    def _build_default_anchors(num_candidates: int, horizon: int) -> torch.Tensor:
        """Return anchors in UniAD planning coordinates ``(right, forward)``."""

        steps = torch.linspace(1.0, float(horizon), horizon)
        forward = steps * 1.6
        patterns = [
            torch.stack([torch.zeros_like(steps), forward], dim=-1),
            torch.stack([0.25 * steps, forward * 0.95], dim=-1),
            torch.stack([-0.25 * steps, forward * 0.95], dim=-1),
            torch.stack([torch.zeros_like(steps), forward * 0.65], dim=-1),
            torch.stack([torch.zeros_like(steps), forward * 1.20], dim=-1),
        ]
        while len(patterns) < num_candidates:
            scale = 0.15 * (len(patterns) + 1)
            sign = -1.0 if len(patterns) % 2 else 1.0
            patterns.append(torch.stack([sign * scale * steps, forward], dim=-1))
        return torch.stack(patterns[:num_candidates], dim=0)

    @staticmethod
    def _canonical_serialized_candidates(candidates: torch.Tensor) -> torch.Tensor:
        """Use the exact two-decimal geometry consumed by the token decoder.

        The inherited trajectory interface serializes every coordinate with
        ``.2f``.  A straight-through estimator keeps candidate-anchor training
        differentiable while making TIG, event labels, ranking, and the
        emitted coordinate tokens refer to one numerical trajectory.
        """

        canonical = torch.round(candidates * 100.0) / 100.0
        return candidates + (canonical - candidates).detach()

    @staticmethod
    def _context_to_hidden(
        value: Optional[torch.Tensor],
        batch_size: int,
        hidden_size: int,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if value is None:
            return reference.new_zeros(batch_size, hidden_size)
        value = torch.as_tensor(value, device=reference.device, dtype=reference.dtype)
        if value.dim() == 0:
            value = value.view(1, 1)
        if value.dim() == 1:
            value = value.unsqueeze(0)
        if value.shape[0] == 1 and batch_size > 1:
            value = value.expand(batch_size, *value.shape[1:])
        if value.shape[0] != batch_size:
            raise ValueError("planning context batch does not match visual-token batch")
        value = value.reshape(batch_size, -1)
        if value.shape[-1] >= hidden_size:
            return value[:, :hidden_size]
        return F.pad(value, (0, hidden_size - value.shape[-1]))

    def _command_ids(
        self,
        command: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if command is None:
            if self.strict:
                raise ValueError("strict TIG requires navigation command c_t")
            return torch.full((batch_size,), 2, device=device, dtype=torch.long)
        command = torch.as_tensor(command, device=device)
        if command.dim() == 0:
            command = command.view(1)
        if command.dim() == 1 and batch_size == 1 and command.numel() == 3:
            command = command.argmax().view(1)
        elif command.dim() > 1:
            command = command.reshape(command.shape[0], -1)
            command = command.argmax(dim=-1) if command.shape[-1] > 1 else command[:, 0]
        if command.shape[0] == 1 and batch_size > 1:
            command = command.expand(batch_size)
        if command.shape != (batch_size,):
            raise ValueError("navigation command batch does not match visual tokens")
        if not bool(torch.isfinite(command.float()).all().item()):
            raise ValueError("navigation command contains non-finite values")
        command_ids = command.long()
        if not bool(((command_ids >= 0) & (command_ids <= 2)).all().item()):
            raise ValueError("navigation command ids must be 0, 1, or 2")
        return command_ids

    def command_route_prior(
        self,
        command: Optional[torch.Tensor],
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return the shared learned command-compatible route polyline.

        Candidate zero is the nominal route prior in both training and
        deployment.  Other anchors and decoded branches are assessed against
        this same route, avoiding any future-trajectory label at inference.
        """

        command_ids = self._command_ids(command, batch_size, device)
        return self._prepare_candidates(
            None,
            batch_size,
            device,
            dtype,
            command_ids,
            num_candidates=1,
        )[:, 0]

    def _project_tokens(
        self,
        tokens: Optional[torch.Tensor],
        projector: nn.Linear,
        type_id: int,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        tokens = _as_batched_tokens(tokens)
        if tokens is None:
            return None, None
        projected = projector(tokens)
        types = torch.full(projected.shape[:2], type_id, dtype=torch.long, device=projected.device)
        return projected, types

    def _collect_visual_tokens(
        self,
        scene_tokens: torch.Tensor,
        track_tokens: Optional[torch.Tensor],
        map_tokens: Optional[torch.Tensor],
        visual_token_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        parts: List[torch.Tensor] = []
        type_parts: List[torch.Tensor] = []
        for tokens, projector, type_id in (
            (scene_tokens, self.scene_proj, 0),
            (track_tokens, self.track_proj, 1),
            (map_tokens, self.map_proj, 2),
        ):
            projected, types = self._project_tokens(tokens, projector, type_id)
            if projected is not None:
                parts.append(projected)
                type_parts.append(types)
        if not parts:
            raise ValueError("TIG requires at least one visual token group")
        visual = torch.cat(parts, dim=1)
        types = torch.cat(type_parts, dim=1)
        batch_size, num_tokens, _ = visual.shape
        if visual_token_mask is None:
            mask = torch.ones(batch_size, num_tokens, dtype=torch.bool, device=visual.device)
        else:
            mask = torch.as_tensor(visual_token_mask, device=visual.device, dtype=torch.bool)
            if mask.dim() == 1:
                mask = mask.unsqueeze(0)
            if mask.shape != (batch_size, num_tokens):
                raise ValueError("visual_token_mask must match concatenated tokens")
        fallback = self.global_fallback.to(dtype=visual.dtype).expand(batch_size, -1, -1)
        visual = torch.cat([visual, fallback], dim=1)
        types = torch.cat(
            [types, torch.full((batch_size, 1), 3, device=visual.device, dtype=torch.long)], dim=1
        )
        mask = torch.cat([mask, torch.ones(batch_size, 1, device=visual.device, dtype=torch.bool)], dim=1)
        return visual, types, mask

    def _prepare_candidates(
        self,
        candidates: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        command_ids: torch.Tensor,
        num_candidates: Optional[int],
    ) -> torch.Tensor:
        if candidates is None:
            count = self.num_candidates if num_candidates is None else num_candidates
            if count > self.max_candidates:
                raise ValueError(f"num_candidates={count} exceeds max_candidates={self.max_candidates}")
            if count <= self.anchor_offsets.shape[0]:
                candidates = self.anchor_offsets[:count]
            else:
                extra = self._build_default_anchors(count, self.horizon).to(self.anchor_offsets)
                candidates = torch.cat([self.anchor_offsets, extra[self.anchor_offsets.shape[0]:]], dim=0)
            candidates = candidates.to(device=device, dtype=dtype).unsqueeze(0).expand(batch_size, -1, -1, -1)
            # OpenDriveVLA/UniAD command one-hots are [right, left, straight].
            # Keep the full anchor bank for straight driving and mirror the
            # lateral priors into the commanded half-plane for turns.  A
            # minimum turn prior prevents the nominal zero-lateral anchor from
            # contradicting a left/right command when K0=1.
            lateral = candidates[..., 0]
            sign = torch.where(command_ids == 0, 1.0, -1.0).to(dtype).view(batch_size, 1, 1)
            turn = (command_ids == 0) | (command_ids == 1)
            turn_prior = (
                torch.arange(
                    1, self.horizon + 1, device=device, dtype=dtype
                ).view(1, 1, self.horizon)
                * 0.25
            )
            commanded_lateral = torch.maximum(
                lateral.abs(), turn_prior
            ) * sign
            candidates = candidates.clone()
            candidates[..., 0] = torch.where(
                turn.view(batch_size, 1, 1), commanded_lateral, lateral
            )
            return self._canonical_serialized_candidates(candidates)

        candidates = torch.as_tensor(candidates, device=device, dtype=dtype)
        if candidates.dim() == 2:
            candidates = candidates.unsqueeze(0).unsqueeze(0)
        elif candidates.dim() == 3:
            candidates = candidates.unsqueeze(0)
        elif candidates.dim() != 4:
            raise ValueError("candidate_trajectories must be (T,2), (K,T,2), or (B,K,T,2)")
        if candidates.shape[0] == 1 and batch_size > 1:
            candidates = candidates.expand(batch_size, -1, -1, -1)
        if candidates.shape[0] != batch_size or candidates.shape[-1] != 2:
            raise ValueError("candidate trajectory shape does not match token batch")
        if candidates.shape[1] > self.max_candidates:
            raise ValueError(f"num_candidates={candidates.shape[1]} exceeds max_candidates={self.max_candidates}")
        candidates = _linear_resample_horizon(candidates, self.horizon)
        return self._canonical_serialized_candidates(candidates)

    def _prepare_geometry(
        self,
        visual_xy: Optional[torch.Tensor],
        visual_heading: Optional[torch.Tensor],
        batch_size: int,
        num_tokens_without_fallback: int,
        reference: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if visual_xy is None:
            xy = reference.new_full((batch_size, self.horizon, num_tokens_without_fallback, 2), float("nan"))
        else:
            xy = torch.as_tensor(visual_xy, device=reference.device, dtype=reference.dtype)
            if xy.dim() == 2:
                xy = xy.unsqueeze(0)
            if xy.dim() == 3:
                xy = xy[:, None].expand(-1, self.horizon, -1, -1)
            if xy.shape[0] == 1 and batch_size > 1:
                xy = xy.expand(batch_size, -1, -1, -1)
            if xy.shape[:3] != (batch_size, self.horizon, num_tokens_without_fallback) or xy.shape[-1] != 2:
                raise ValueError("visual_xy must be (B,N,2) or (B,T,N,2)")
        fallback_xy = reference.new_full((batch_size, self.horizon, 1, 2), float("nan"))
        xy = torch.cat([xy, fallback_xy], dim=2)

        if visual_heading is None:
            heading = reference.new_full((batch_size, self.horizon, num_tokens_without_fallback), float("nan"))
        else:
            heading = torch.as_tensor(visual_heading, device=reference.device, dtype=reference.dtype)
            if heading.dim() == 1:
                heading = heading.unsqueeze(0)
            if heading.dim() == 2:
                heading = heading[:, None].expand(-1, self.horizon, -1)
            if heading.shape[0] == 1 and batch_size > 1:
                heading = heading.expand(batch_size, -1, -1)
            if heading.shape != (batch_size, self.horizon, num_tokens_without_fallback):
                raise ValueError("visual_heading must be (B,N) or (B,T,N)")
        heading = torch.cat(
            [heading, reference.new_full((batch_size, self.horizon, 1), float("nan"))], dim=2
        )
        return xy, heading

    @staticmethod
    def _candidate_heading(candidates: torch.Tensor) -> torch.Tensor:
        previous = torch.cat([candidates.new_zeros(*candidates.shape[:2], 1, 2), candidates[:, :, :-1]], dim=2)
        delta = candidates - previous
        return torch.atan2(delta[..., 1], delta[..., 0])

    @staticmethod
    def _top_m_mask(logits: torch.Tensor, valid: torch.Tensor, cap: int) -> torch.Tensor:
        # The last key is the conceptual always-valid global fallback.  Count
        # it inside m and spend the remaining m-1 slots on highest-logit local
        # evidence so support never exceeds the paper's cap.
        if cap < 1:
            raise ValueError("support cap must be positive")
        selected = torch.zeros_like(valid)
        selected[..., -1] = valid[..., -1]
        local_cap = min(cap - 1, logits.shape[-1] - 1)
        if local_cap <= 0:
            return selected
        local_valid = valid[..., :-1]
        if local_cap >= local_valid.shape[-1]:
            selected[..., :-1] = local_valid
            return selected
        local_logits = logits[..., :-1].masked_fill(~local_valid, -1e4)
        top_indices = local_logits.topk(k=local_cap, dim=-1).indices
        local_selected = torch.zeros_like(local_valid)
        local_selected.scatter_(-1, top_indices, True)
        selected[..., :-1] = local_valid & local_selected
        return selected

    def _weak_binding_targets(
        self,
        distance: torch.Tensor,
        valid: torch.Tensor,
        token_types: torch.Tensor,
    ) -> torch.Tensor:
        weights = torch.exp(-distance / max(self.weak_target_temperature, 1e-6))
        # Weak labels come from agent--path and map--path geometry. Coordinate-
        # free scene tokens remain available to attention, but do not acquire
        # target mass merely because there are many of them.
        types = token_types[:, None, None, :]
        weights = torch.where((types == 1) | (types == 2), weights, weights.new_zeros(()))
        weights = weights.masked_fill(~valid, 0.0)
        local_mass = weights[..., :-1].sum(dim=-1, keepdim=True)
        fallback = (local_mass <= 0).to(weights.dtype)
        weights = torch.cat([weights[..., :-1], fallback], dim=-1)
        return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    def _binding_index_basis(
        self,
        token_types: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build a deterministic evidence-index basis for explicit A tokens."""

        num_tokens = token_types.shape[-1]
        index = torch.arange(num_tokens, device=token_types.device, dtype=dtype)
        half = self.hidden_size // 2
        if half:
            frequency = torch.exp(
                torch.arange(half, device=token_types.device, dtype=dtype)
                * (-math.log(10000.0) / max(half - 1, 1))
            )
            phase = index[:, None] * frequency[None]
            basis = torch.cat([phase.sin(), phase.cos()], dim=-1)
        else:
            basis = index[:, None]
        if basis.shape[-1] < self.hidden_size:
            basis = F.pad(basis, (0, self.hidden_size - basis.shape[-1]))
        elif basis.shape[-1] > self.hidden_size:
            basis = basis[:, :self.hidden_size]
        return basis.unsqueeze(0) + self.binding_type_embed(token_types).to(dtype=dtype)

    def encode_binding_alignment(
        self,
        alignment: torch.Tensor,
        token_types: torch.Tensor,
    ) -> torch.Tensor:
        """Encode ``A_{k,i,:}`` without modifying the grounded slot ``g``."""

        if alignment.shape[0] != token_types.shape[0] or alignment.shape[-1] != token_types.shape[-1]:
            raise ValueError("alignment and token_types must share batch/evidence dimensions")
        basis = self._binding_index_basis(token_types, alignment.dtype)
        explicit_alignment = (
            alignment.unsqueeze(-1) * basis[:, None, None]
        ).sum(dim=3)
        return self.binding_slot_proj(explicit_alignment)

    @staticmethod
    def _batched_tensor(
        value,
        batch_size: int,
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        tensor = torch.as_tensor(value, device=device, dtype=dtype)
        if tensor.shape[0] != batch_size:
            tensor = tensor.unsqueeze(0)
        if tensor.shape[0] == 1 and batch_size > 1:
            tensor = tensor.expand(batch_size, *tensor.shape[1:])
        if tensor.shape[0] != batch_size:
            raise ValueError("binding supervision batch does not match token batch")
        return tensor

    def _rich_binding_targets(
        self,
        *,
        candidates: torch.Tensor,
        distance: torch.Tensor,
        valid: torch.Tensor,
        token_types: torch.Tensor,
        command_ids: torch.Tensor,
        supervision: Dict[str, object],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Construct A* from the five geometric signals specified in the paper."""

        # A* is supervision, not an optimization target for the candidate
        # anchors.  Detaching here keeps L_bind gradients on the binding logits
        # while preventing the labels from moving the plans they describe.
        candidates = candidates.detach()

        required = (
            "agent_worldlines",
            "map_token_masks",
            "map_token_labels",
            "map_token_points",
            "map_token_point_mask",
            "map_pc_range",
            "route_xy",
            "route_valid_mask",
            "coordinate_frame",
            "command",
        )
        missing = [name for name in required if supervision.get(name) is None]
        if missing:
            raise RuntimeError(
                "rich TIG supervision is missing: " + ", ".join(missing)
            )

        batch_size, num_candidates, horizon, num_keys = distance.shape
        dtype, device = candidates.dtype, candidates.device
        if supervision["coordinate_frame"] != "uniad_lidar_right_forward":
            raise RuntimeError(
                "rich TIG supervision requires the UniAD LIDAR_TOP "
                "(right, forward) coordinate frame"
            )
        supervised_command_ids = self._command_ids(
            supervision["command"], candidates.shape[0], candidates.device
        )
        if not torch.equal(supervised_command_ids, command_ids):
            raise RuntimeError("binding supervision command differs from query command")
        track_mask = token_types == 1
        map_mask = token_types == 2
        num_tracks = int(track_mask[0].sum().item())
        num_maps = int(map_mask[0].sum().item())
        if not torch.equal(track_mask, track_mask[:1].expand_as(track_mask)):
            raise ValueError("track-token layout must be identical across a TIG batch")
        if not torch.equal(map_mask, map_mask[:1].expand_as(map_mask)):
            raise ValueError("map-token layout must be identical across a TIG batch")

        worldlines = self._batched_tensor(
            supervision["agent_worldlines"], batch_size, device, dtype
        )
        if worldlines.shape != (batch_size, horizon, num_tracks, 2):
            raise ValueError("agent_worldlines must have shape (B,T,N_agent,2)")

        masks = self._batched_tensor(
            supervision["map_token_masks"], batch_size, device, dtype
        )
        labels = self._batched_tensor(
            supervision["map_token_labels"], batch_size, device
        ).long()
        points = self._batched_tensor(
            supervision["map_token_points"], batch_size, device, dtype
        )
        point_mask = self._batched_tensor(
            supervision["map_token_point_mask"], batch_size, device
        ).bool()
        pc_range = self._batched_tensor(
            supervision["map_pc_range"], batch_size, device, dtype
        ).reshape(batch_size, -1)
        if masks.dim() != 4 or masks.shape[1] != num_maps or min(masks.shape[-2:]) < 1:
            raise ValueError("map_token_masks must have shape (B,N_map,H,W)")
        if labels.shape != (batch_size, num_maps):
            raise ValueError("map_token_labels must have shape (B,N_map)")
        if (
            points.dim() != 4
            or points.shape[:2] != (batch_size, num_maps)
            or points.shape[2] < 1
            or points.shape[-1] != 2
        ):
            raise ValueError("map_token_points must have shape (B,N_map,P,2)")
        if point_mask.shape != points.shape[:-1]:
            raise ValueError("map_token_point_mask must match map_token_points")
        valid_map_geometry = (
            pc_range.shape[1] >= 5
            and bool(torch.isfinite(pc_range[:, :5]).all().item())
            and bool((pc_range[:, 3:5] > pc_range[:, :2]).all().item())
        )
        if not valid_map_geometry:
            if bool(
                getattr(self, "allow_route_projection_fallback_ablation", False)
            ):
                if not getattr(self, "_map_geometry_fallback_warned", False):
                    self._map_geometry_fallback_warned = True
            else:
                raise RuntimeError("map_pc_range is invalid")

        route = self._batched_tensor(
            supervision["route_xy"], batch_size, device, dtype
        )
        route_valid = self._batched_tensor(
            supervision["route_valid_mask"], batch_size, device
        ).bool()
        route = route.reshape(batch_size, -1, route.shape[-1])[..., :2]
        route_valid = route_valid.reshape(batch_size, -1)
        if route.shape[1] != route_valid.shape[1]:
            raise ValueError("route_xy and route_valid_mask lengths differ")
        if not bool(route_valid.any(dim=-1).all().item()):
            raise RuntimeError("each sample requires at least one valid route point")
        if not bool(torch.isfinite(route.masked_select(route_valid.unsqueeze(-1))).all().item()):
            raise RuntimeError("valid route points contain non-finite geometry")

        components = {
            "agent_worldline": candidates.new_zeros(distance.shape),
            "map_lane_assignment": candidates.new_zeros(distance.shape),
            "map_boundary_proximity": candidates.new_zeros(distance.shape),
            "map_route_compatibility": candidates.new_zeros(distance.shape),
            "map_command_consistency": candidates.new_zeros(distance.shape),
        }

        if num_tracks:
            worldline_valid = torch.isfinite(worldlines).all(dim=-1)
            safe_worldlines = torch.where(
                worldline_valid.unsqueeze(-1), worldlines, torch.zeros_like(worldlines)
            )
            same_time_distance = torch.linalg.norm(
                candidates[:, :, :, None] - safe_worldlines[:, None], dim=-1
            )
            agent_signal = torch.exp(
                -same_time_distance / max(self.weak_target_temperature, 1e-6)
            ) * worldline_valid[:, None].to(dtype)
            components["agent_worldline"][..., track_mask[0]] = agent_signal

        if num_maps and valid_map_geometry:
            height, width = masks.shape[-2:]
            x_min, y_min, x_max, y_max = (
                pc_range[:, 0], pc_range[:, 1], pc_range[:, 3], pc_range[:, 4]
            )
            x_norm = 2.0 * (candidates[..., 0] - x_min[:, None, None]) / (
                x_max - x_min
            )[:, None, None].clamp_min(1e-6) - 1.0
            y_norm = 2.0 * (candidates[..., 1] - y_min[:, None, None]) / (
                y_max - y_min
            )[:, None, None].clamp_min(1e-6) - 1.0
            grid = torch.stack([x_norm, y_norm], dim=-1)
            sampled = F.grid_sample(
                masks,
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            ).permute(0, 2, 3, 1)

            safe_points = torch.where(
                point_mask.unsqueeze(-1), points, candidates.new_full((), 1e6)
            )
            point_distance = torch.linalg.norm(
                candidates[:, :, :, None, None] - safe_points[:, None, None],
                dim=-1,
            )
            nearest_point = point_distance.min(dim=-1).values
            # UniAD exposes lane-divider/crossing/contour instances rather
            # than dense lane IDs.  Construct the paper's weak lane assignment
            # explicitly: every candidate waypoint is assigned to exactly one
            # valid predicted lane element, using mask membership plus nearest
            # element geometry.  The drivable ``stuff`` token is excluded from
            # the instance assignment and remains available to the independent
            # map-boundary signal.
            lane_element = (labels < 3) & point_mask.any(dim=-1)
            lane_scores = (
                sampled
                + torch.exp(
                    -nearest_point
                    / max(self.weak_target_temperature, 1e-6)
                )
            ) * lane_element[:, None, None].to(dtype)
            assigned_index = lane_scores.argmax(dim=-1)
            assigned_strength = lane_scores.amax(dim=-1)
            lane_assignment = F.one_hot(
                assigned_index, num_classes=num_maps
            ).to(dtype) * assigned_strength.unsqueeze(-1)
            lane_assignment = lane_assignment * (
                assigned_strength > 0
            ).unsqueeze(-1).to(dtype)
            components["map_lane_assignment"][..., map_mask[0]] = (
                lane_assignment
            )

            is_boundary = ((labels == 0) | (labels == 2)).to(dtype)
            boundary_signal = torch.exp(
                -nearest_point / max(self.weak_target_temperature, 1e-6)
            ) * is_boundary[:, None, None]
            components["map_boundary_proximity"][..., map_mask[0]] = boundary_signal

            candidate_route_distance_rows = []
            point_route_distance_rows = []
            for batch_index in range(batch_size):
                valid_route_points = route[batch_index, route_valid[batch_index]]
                candidate_route_distance_rows.append(
                    point_to_polyline_distance(
                        candidates[batch_index], valid_route_points
                    )
                )
                map_point_distance = point_to_polyline_distance(
                    points[batch_index], valid_route_points
                ).masked_fill(~point_mask[batch_index], 1e6)
                point_route_distance_rows.append(
                    map_point_distance.amin(dim=-1)
                )
            candidate_route_distance = torch.stack(
                candidate_route_distance_rows, dim=0
            )
            point_route_distance = torch.stack(
                point_route_distance_rows, dim=0
            )
            route_signal = torch.exp(
                -candidate_route_distance / max(self.weak_target_temperature, 1e-6)
            ).unsqueeze(-1) * torch.exp(
                -point_route_distance[:, None, None]
                / max(self.weak_target_temperature, 1e-6)
            )
            components["map_route_compatibility"][..., map_mask[0]] = route_signal

            map_lateral = (
                (points[..., 0] * point_mask.to(dtype)).sum(dim=-1)
                / point_mask.sum(dim=-1).clamp_min(1).to(dtype)
            )
            candidate_lateral = candidates[..., 0]
            scale = max(self.weak_target_temperature, 1e-6)
            right = torch.sigmoid(candidate_lateral / scale).unsqueeze(-1) * torch.sigmoid(
                map_lateral[:, None, None] / scale
            )
            left = torch.sigmoid(-candidate_lateral / scale).unsqueeze(-1) * torch.sigmoid(
                -map_lateral[:, None, None] / scale
            )
            straight = torch.exp(-candidate_lateral.abs() / scale).unsqueeze(-1) * torch.exp(
                -map_lateral[:, None, None].abs() / scale
            )
            command_signal = torch.where(
                (command_ids == 0)[:, None, None, None],
                right,
                torch.where((command_ids == 1)[:, None, None, None], left, straight),
            )
            components["map_command_consistency"][..., map_mask[0]] = command_signal

        for name, component in components.items():
            components[name] = torch.nan_to_num(component).masked_fill(~valid, 0.0)
        weights = sum(components.values())
        weights = weights.masked_fill(~valid, 0.0)
        local_mass = weights[..., :-1].sum(dim=-1, keepdim=True)
        fallback = (local_mass <= 0).to(dtype)
        weights = torch.cat([weights[..., :-1], fallback], dim=-1)
        targets = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return targets.detach(), {
            name: component.detach() for name, component in components.items()
        }

    @staticmethod
    def _temporal_consistency_loss(
        alignment: torch.Tensor,
        targets: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        if alignment.shape[2] < 2:
            return alignment.new_zeros(())
        overlap = torch.minimum(targets[:, :, 1:], targets[:, :, :-1])
        pair_valid = valid[:, :, 1:] & valid[:, :, :-1]
        weight = overlap * pair_valid.to(overlap.dtype)
        difference = (alignment[:, :, 1:] - alignment[:, :, :-1]).square()
        return (difference * weight).sum() / weight.sum().clamp_min(1.0)

    def forward(
        self,
        scene_tokens: torch.Tensor,
        track_tokens: Optional[torch.Tensor] = None,
        map_tokens: Optional[torch.Tensor] = None,
        candidate_trajectories: Optional[torch.Tensor] = None,
        visual_xy: Optional[torch.Tensor] = None,
        visual_heading: Optional[torch.Tensor] = None,
        visual_token_mask: Optional[torch.Tensor] = None,
        language_context: Optional[torch.Tensor] = None,
        ego_state: Optional[torch.Tensor] = None,
        ego_history: Optional[torch.Tensor] = None,
        command: Optional[torch.Tensor] = None,
        binding_targets: Optional[torch.Tensor] = None,
        binding_supervision: Optional[Dict[str, object]] = None,
        feasibility_penalty: Optional[torch.Tensor] = None,
        expanded: bool = False,
        num_candidates: Optional[int] = None,
        corridor_radius: Optional[float] = None,
        support_cap: Optional[int] = None,
        compute_binding_loss: bool = True,
    ) -> TIGOutput:
        visual, token_types, visual_mask = self._collect_visual_tokens(
            scene_tokens, track_tokens, map_tokens, visual_token_mask
        )
        batch_size, num_keys, hidden = visual.shape
        if hidden != self.hidden_size:
            raise ValueError(f"Expected hidden size {self.hidden_size}, got {hidden}")
        original_indices = torch.cat(
            [torch.arange(num_keys - 1, device=visual.device), torch.tensor([-1], device=visual.device)]
        )
        command_ids = self._command_ids(command, batch_size, visual.device)
        candidates = self._prepare_candidates(
            candidate_trajectories,
            batch_size,
            visual.device,
            visual.dtype,
            command_ids,
            num_candidates,
        )
        num_candidates_actual = candidates.shape[1]

        pooled_visual = (visual * visual_mask.unsqueeze(-1)).sum(dim=1) / visual_mask.sum(
            dim=1, keepdim=True
        ).clamp_min(1)
        language = self._context_to_hidden(
            language_context, batch_size, hidden, visual
        ) if language_context is not None else pooled_visual
        ego = self._context_to_hidden(ego_state, batch_size, hidden, visual)
        history = self._context_to_hidden(ego_history, batch_size, hidden, visual)
        command_context = self.command_embed(command_ids)

        time_ids = torch.arange(self.horizon, device=visual.device)
        candidate_ids = torch.arange(num_candidates_actual, device=visual.device)
        plan = (
            self.anchor_embed(candidates)
            + self.time_embed(time_ids).view(1, 1, self.horizon, hidden)
            + self.candidate_embed(candidate_ids).view(1, num_candidates_actual, 1, hidden)
        )
        expand_shape = (-1, num_candidates_actual, self.horizon, -1)
        query_input = torch.cat(
            [
                plan,
                language[:, None, None].expand(*expand_shape),
                ego[:, None, None].expand(*expand_shape),
                history[:, None, None].expand(*expand_shape),
                command_context[:, None, None].expand(*expand_shape),
            ],
            dim=-1,
        )
        queries = self.query_mlp(query_input)

        xy, evidence_heading = self._prepare_geometry(
            visual_xy, visual_heading, batch_size, num_keys - 1, visual
        )
        geometry_valid = torch.isfinite(xy).all(dim=-1)
        safe_xy = torch.where(geometry_valid.unsqueeze(-1), xy, torch.zeros_like(xy))
        delta = candidates[:, :, :, None, :] - safe_xy[:, None, :, :, :]
        distance = torch.linalg.norm(delta, dim=-1)
        candidate_heading = self._candidate_heading(candidates)
        heading_valid = torch.isfinite(evidence_heading)
        safe_evidence_heading = torch.where(
            heading_valid,
            evidence_heading,
            candidate_heading.new_zeros(evidence_heading.shape),
        )
        relative_heading_raw = torch.atan2(
            torch.sin(candidate_heading[:, :, :, None] - safe_evidence_heading[:, None]),
            torch.cos(candidate_heading[:, :, :, None] - safe_evidence_heading[:, None]),
        )
        relative_heading = torch.where(
            heading_valid[:, None],
            relative_heading_raw,
            torch.zeros_like(relative_heading_raw),
        )
        types = token_types[:, None, None, :].expand(batch_size, num_candidates_actual, self.horizon, num_keys)
        valid_geometry_expanded = geometry_valid[:, None].expand_as(distance)
        relation = torch.stack(
            [
                delta[..., 0] / self.relation_radius,
                delta[..., 1] / self.relation_radius,
                distance / self.relation_radius,
                relative_heading / math.pi,
                types.to(visual.dtype) / 3.0,
                valid_geometry_expanded.to(visual.dtype),
            ],
            dim=-1,
        )
        missing = self.missing_relation_embed(token_types)[:, None, None].expand(
            batch_size, num_candidates_actual, self.horizon, num_keys, hidden
        )
        geometric_relation = self.relation_proj(relation)
        relation_state = torch.where(
            valid_geometry_expanded.unsqueeze(-1), geometric_relation, missing
        )
        evidence = (
            visual[:, None, None]
            + self.type_embed(token_types)[:, None, None]
            + relation_state
        )
        keys = self.key_proj(evidence)
        values = self.value_proj(evidence)
        logits = (self.query_proj(queries).unsqueeze(3) * keys).sum(dim=-1) / math.sqrt(float(hidden))

        radius = corridor_radius
        if radius is None:
            radius = self.expanded_corridor_radius if expanded else self.corridor_radius
        base_valid = visual_mask[:, None, None].expand_as(logits)
        scene_or_fallback = (types == 0) | (types == 3)
        corridor_valid = scene_or_fallback | (valid_geometry_expanded & (distance <= radius))
        # Binding supervision is defined over the complete geometrically valid
        # corridor.  It must be constructed before the adaptive inference-only
        # Top-m cap, otherwise current prediction logits can erase their own
        # geometric targets before L_bind sees them.
        full_valid = base_valid & corridor_valid
        full_valid[..., -1] = True
        prepared_targets = None
        target_components = None
        target_mode = "none"
        binding_loss = None
        temporal_loss = None
        if binding_targets is not None:
            prepared_targets = torch.as_tensor(binding_targets, device=visual.device, dtype=visual.dtype)
            if prepared_targets.shape[-1] == num_keys - 1:
                prepared_targets = F.pad(prepared_targets, (0, 1))
            if prepared_targets.shape != logits.shape:
                raise ValueError("binding_targets must match (B,K,T,N) evidence dimensions")
            prepared_targets = prepared_targets.masked_fill(~full_valid, 0.0)
            empty = prepared_targets.sum(dim=-1, keepdim=True) <= 0
            fallback_target = torch.zeros_like(prepared_targets)
            fallback_target[..., -1] = 1.0
            prepared_targets = torch.where(empty, fallback_target, prepared_targets)
            prepared_targets = prepared_targets / prepared_targets.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            target_mode = "provided"
        elif compute_binding_loss and binding_supervision is not None:
            prepared_targets, target_components = self._rich_binding_targets(
                candidates=candidates,
                distance=distance,
                valid=full_valid,
                token_types=token_types,
                command_ids=command_ids,
                supervision=binding_supervision,
            )
            target_mode = "rich_geometry"
        elif compute_binding_loss:
            if self.strict:
                raise RuntimeError(
                    "strict TIG training requires rich binding supervision; "
                    "distance-only targets are not paper-equivalent"
                )
            prepared_targets = self._weak_binding_targets(
                distance, full_valid, token_types
            )
            target_mode = "distance_weak"

        valid = full_valid
        if not self.training:
            cap = support_cap
            if cap is None:
                cap = (
                    self.expanded_support_cap if expanded else self.support_cap
                )
            valid = self._top_m_mask(logits, valid, cap)
            # A supervised evaluation call is not an adaptive inference call.
            # Retain its A* support so loss evaluation cannot discard targets.
            if prepared_targets is not None:
                valid = valid | (prepared_targets > 0)
        # Guarantee the conceptual always-valid fallback in the degenerate case.
        no_valid = ~valid.any(dim=-1)
        valid[..., -1] |= no_valid
        if prepared_targets is not None and bool(
            ((prepared_targets > 0) & ~valid).any().item()
        ):
            raise RuntimeError("binding target A* was removed from alignment support")

        masked_logits = logits.masked_fill(~valid, -1e4)
        alignment = entmax15(masked_logits, dim=-1).masked_fill(~valid, 0.0)
        alignment = alignment / alignment.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        # Eq. (grounded_slot): g_{k,i} is exactly the sparse weighted value
        # aggregation.  The query affects A, but is not added back into g.
        grounded = (alignment.unsqueeze(-1) * values).sum(dim=3)
        binding_conditioning = self.encode_binding_alignment(alignment, token_types)

        counts = valid.sum(dim=-1)
        entropy = -(alignment.clamp_min(1e-12) * alignment.clamp_min(1e-12).log()).sum(dim=-1)
        grounding_uncertainty = torch.where(
            counts > 1,
            entropy / counts.to(entropy.dtype).log().clamp_min(1e-12),
            torch.zeros_like(entropy),
        ).clamp(0.0, 1.0)

        if compute_binding_loss and prepared_targets is not None:
            fy_loss = entmax15_fenchel_young_loss(masked_logits, prepared_targets, valid)
            temporal_loss = self._temporal_consistency_loss(alignment, prepared_targets, valid)
            binding_loss = fy_loss + self.temporal_loss_weight * temporal_loss

        if feasibility_penalty is None:
            feasibility = visual.new_zeros(batch_size, num_candidates_actual)
        else:
            feasibility = torch.as_tensor(feasibility_penalty, device=visual.device, dtype=visual.dtype)
            if feasibility.shape != (batch_size, num_candidates_actual):
                raise ValueError("feasibility_penalty must have shape (B,K)")

        if geometry_valid[..., :-1].any():
            relation_mode = "geometry" if geometry_valid[..., :-1].all() else "geometry_partial"
        else:
            relation_mode = "type_conditioned"
        return TIGOutput(
            alignment=alignment,
            binding_logits=masked_logits,
            valid_evidence_mask=valid,
            grounded_slots=grounded,
            binding_conditioning_slots=binding_conditioning,
            evidence_values=values,
            candidate_trajectories=candidates,
            visual_tokens=visual,
            visual_mask=visual_mask,
            token_type_ids=token_types,
            original_token_indices=original_indices,
            evidence_xy=xy,
            grounding_uncertainty=grounding_uncertainty,
            feasibility_penalty=feasibility,
            relation_mode=relation_mode,
            binding_target_mode=target_mode,
            binding_targets=prepared_targets,
            binding_target_components=target_components,
            binding_loss=binding_loss,
            temporal_binding_loss=temporal_loss,
        )


def _unwrap_model(model_engine):
    return model_engine.module if hasattr(model_engine, "module") else model_engine


def get_tig_body(core_model):
    if hasattr(core_model, "get_model") and callable(core_model.get_model):
        return core_model.get_model()
    return getattr(core_model, "model", core_model)


def attach_tig_to_model(
    model_engine,
    hidden_size: Optional[int] = None,
    num_candidates: int = 6,
    horizon: int = 6,
    insert_slots: bool = True,
    strict: bool = False,
    **tig_kwargs,
) -> TrajectoryIndexedGrounding:
    core_model = _unwrap_model(model_engine)
    body = get_tig_body(core_model)
    existing = getattr(body, "planning_alignment", None)
    if isinstance(existing, TrajectoryIndexedGrounding):
        return existing
    if hidden_size is None:
        hidden_size = int(getattr(core_model.config, "hidden_size"))
    module = TrajectoryIndexedGrounding(
        hidden_size=hidden_size,
        num_candidates=num_candidates,
        horizon=horizon,
        insert_slots=insert_slots,
        strict=strict,
        **tig_kwargs,
    )
    try:
        reference = next(core_model.parameters())
        module = module.to(device=reference.device, dtype=reference.dtype)
    except StopIteration:
        pass
    body.planning_alignment = module
    for name, value in {
        "use_tig": True,
        "tig_num_candidates": num_candidates,
        "tig_horizon": horizon,
        "tig_insert_slots": insert_slots,
    }.items():
        setattr(core_model.config, name, value)
    return module


def score_trajectories_with_cached_tig(
    model_engine,
    trajectories: Sequence[Trajectory],
    *,
    expanded: bool = False,
) -> Optional[Dict[str, object]]:
    """Recompute candidate-indexed bindings for parsed trajectories.

    The returned reliability is grounding-only.  Final selection must combine
    the decoder's trajectory-span log-likelihood, fused uncertainty, and a real
    feasibility penalty; this function deliberately does not invent a collision
    proxy from attention entropy.
    """

    core_model = _unwrap_model(model_engine)
    body = get_tig_body(core_model)
    module = getattr(body, "planning_alignment", None)
    cache = getattr(body, "_last_tig_inputs", None)
    if module is None or cache is None or cache.get("scene_tokens") is None:
        return None
    candidates = trajectories_to_tensor(
        trajectories,
        device=cache["scene_tokens"].device,
        dtype=cache["scene_tokens"].dtype,
        horizon=module.horizon,
    )
    with torch.no_grad():
        output = module(
            scene_tokens=cache["scene_tokens"],
            track_tokens=cache.get("track_tokens"),
            map_tokens=cache.get("map_tokens"),
            candidate_trajectories=candidates,
            visual_xy=cache.get("visual_xy"),
            visual_heading=cache.get("visual_heading"),
            visual_token_mask=cache.get("visual_token_mask"),
            language_context=cache.get("language_context"),
            ego_state=cache.get("ego_state"),
            ego_history=cache.get("ego_history"),
            command=cache.get("command"),
            expanded=expanded,
            compute_binding_loss=False,
        )
    return {
        "grounding_reliability": output.candidate_scores[0].detach().float().cpu().tolist(),
        "candidate_scores": output.candidate_scores[0].detach().float().cpu().tolist(),
        "grounding_uncertainty": output.grounding_uncertainty[0].detach().float().cpu().tolist(),
        "alignment_entropy": output.alignment_entropy[0].detach().float().cpu().tolist(),
        "grounded_slots": output.grounded_slots,
        "alignment": output.alignment,
        "valid_evidence_mask": output.valid_evidence_mask,
        "metadata": output.to_metadata(max_candidates=len(trajectories)),
    }
