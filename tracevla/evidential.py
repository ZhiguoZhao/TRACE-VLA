"""
Evidential heads used by TraceVLA.

Adapted from the Apache-2.0 OpenDriveVLA research implementation and reduced
to the paper-facing TRACE-VLA interfaces.

Adds Evidential Deep Learning (Dirichlet-based) supervision alongside the
paper's standard autoregressive trajectory-token cross entropy.  A single
forward pass produces both the plan and decision-relevant uncertainty.

Key idea:
  Standard LLM: logits -> softmax -> Cat(p)
  Evidential:   logits -> softplus+1 -> Dir(alpha)  =>  p ~ Dir(alpha)

Uncertainty decomposition (from Dirichlet parameters):
  - total uncertainty   = K / (alpha_0 * (alpha_0 + 1))
  - aleatoric (data)    = sum_k alpha_k(1 - alpha_k/alpha_0) / (K * alpha_0 * (alpha_0+1))
  - epistemic (model)   = K / alpha_0

``EvidentialHead`` is the legacy vocabulary-sized token branch retained only
as the auxiliary checkpoint bridge described in the paper.  The primary
planning uncertainty is produced by ``GroundingAwareEvidentialHead`` from a
grounded waypoint slot and the mean-pooled decoder states for that waypoint.
"""

import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict


class EvidentialHead(nn.Module):
    """
    Lightweight head that converts LLM hidden states into Dirichlet
    concentration parameters alpha for trajectory tokens.

    Architecture:
        h_t  ->  Linear(hidden_size, hidden_size//4)
             ->  GELU
             ->  Linear(hidden_size//4, vocab_size)
             ->  softplus + 1   =>  alpha  (all > 1)
    """

    def __init__(self, hidden_size: int, vocab_size: int, intermediate_factor: int = 4):
        super().__init__()
        intermediate_size = hidden_size // intermediate_factor
        self.net = nn.Sequential(
            nn.Linear(hidden_size, intermediate_size),
            nn.GELU(),
            nn.Linear(intermediate_size, vocab_size),
        )
        # Initialize last layer to small values so initial alpha ≈ 1 (uniform Dir)
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.net[-1].weight, std=0.01)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: (batch, seq_len, hidden_size) or (batch*seq, hidden_size)
        Returns:
            alpha: same leading dims, last dim = vocab_size, all values > 1
        """
        return F.softplus(self.net(hidden_states)) + 1.0


class GroundingAwareEvidentialHead(nn.Module):
    """Primary ``[g_{k,i}; h_traj_{k,i}] -> Dir(safe, unsafe)`` head."""

    def __init__(self, hidden_size: int, intermediate_factor: int = 2):
        super().__init__()
        intermediate_size = max(hidden_size // intermediate_factor, 1)
        self.net = nn.Sequential(
            nn.Linear(hidden_size * 2, intermediate_size),
            nn.GELU(),
            nn.Linear(intermediate_size, 2),
        )
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.net[-1].weight, std=0.01)

    def forward(
        self,
        grounded_slots: torch.Tensor,
        trajectory_states: torch.Tensor,
    ) -> torch.Tensor:
        if grounded_slots.shape != trajectory_states.shape:
            raise ValueError(
                "grounded_slots and trajectory_states must both have shape (B,K,T,H)"
            )
        return F.softplus(self.net(torch.cat([grounded_slots, trajectory_states], dim=-1))) + 1.0


def pool_waypoint_hidden_states(
    hidden_states: torch.Tensor,
    waypoint_block_ids: torch.Tensor,
    horizon: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mean-pool the ordered coordinate-token block for every waypoint.

    Args:
        hidden_states: ``(B,L,H)`` or candidate-specific ``(B,K,L,H)``.
        waypoint_block_ids: matching ``(B,L)`` or ``(B,K,L)`` integer IDs;
            values ``0..T-1`` identify :math:`\\mathcal{J}_{k,i}` and ``-1``
            marks non-trajectory tokens.
        horizon: number of future waypoints ``T``.

    Returns:
        pooled states ``(B,K,T,H)`` and a ``(B,K,T)`` validity mask.
    """

    if hidden_states.dim() == 3:
        hidden_states = hidden_states.unsqueeze(1)
    if waypoint_block_ids.dim() == 2:
        waypoint_block_ids = waypoint_block_ids.unsqueeze(1)
    if hidden_states.dim() != 4 or waypoint_block_ids.dim() != 3:
        raise ValueError("expected hidden (B,[K],L,H) and block ids (B,[K],L)")
    if hidden_states.shape[:3] != waypoint_block_ids.shape:
        if waypoint_block_ids.shape[1] == 1 and hidden_states.shape[1] > 1:
            waypoint_block_ids = waypoint_block_ids.expand(-1, hidden_states.shape[1], -1)
        else:
            raise ValueError("waypoint_block_ids do not align with hidden states")

    masks = waypoint_block_ids.unsqueeze(2) == torch.arange(
        horizon, device=hidden_states.device
    ).view(1, 1, horizon, 1)
    counts = masks.sum(dim=-1)
    pooled = torch.einsum("bktl,bklh->bkth", masks.to(hidden_states.dtype), hidden_states)
    pooled = pooled / counts.clamp_min(1).unsqueeze(-1).to(hidden_states.dtype)
    return pooled, counts > 0


def split_trajectory_mask_into_waypoints(
    trajectory_token_mask: torch.Tensor,
    horizon: int,
) -> torch.Tensor:
    """Deterministic fallback when exact tokenizer spans are unavailable.

    Production data should supply exact ``waypoint_block_ids`` from the
    serialized coordinate blocks.  This helper only partitions the ordered
    trajectory tokens contiguously so legacy datasets remain debuggable.
    """

    if trajectory_token_mask.dim() != 2:
        raise ValueError("trajectory_token_mask must be (B,L)")
    block_ids = torch.full_like(trajectory_token_mask, -1, dtype=torch.long)
    for batch_index in range(trajectory_token_mask.shape[0]):
        positions = trajectory_token_mask[batch_index].nonzero(as_tuple=False).flatten()
        if positions.numel() == 0:
            continue
        chunks = torch.tensor_split(positions, horizon)
        for waypoint_index, chunk in enumerate(chunks):
            if chunk.numel() > 0:
                block_ids[batch_index, chunk] = waypoint_index
    return block_ids


_COORDINATE_BLOCK = re.compile(
    r"[\[(]\s*[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
    r"\s*,\s*[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?\s*[\])]"
)


def waypoint_block_ids_from_serialized_tokens(
    token_ids: torch.Tensor,
    tokenizer,
    horizon: int,
    start_token_id: int,
    end_token_id: int,
    *,
    strict: bool = True,
) -> torch.Tensor:
    """Map every coordinate-span token to its exact serialized waypoint.

    Token boundaries are recovered with prefix decoding, so variable-width
    numbers and signs do not get mixed by an equal-size token partition.
    """

    if token_ids.dim() == 1:
        token_ids = token_ids.unsqueeze(0)
    if token_ids.dim() != 2:
        raise ValueError("token_ids must have shape (B,L)")
    result = torch.full_like(token_ids, -1, dtype=torch.long)

    def decode(ids):
        try:
            return tokenizer.decode(
                ids, skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        except TypeError:
            return tokenizer.decode(ids, skip_special_tokens=False)

    for batch_index in range(token_ids.shape[0]):
        row = token_ids[batch_index]
        starts = (row == start_token_id).nonzero(as_tuple=False).flatten()
        ends = (row == end_token_id).nonzero(as_tuple=False).flatten()
        if starts.numel() == 0 or ends.numel() == 0:
            if strict:
                raise ValueError("missing trajectory span markers")
            continue
        span_errors = []
        fallback_positions = None
        matched = False
        for start_value in starts.tolist():
            start = int(start_value)
            valid_ends = ends[ends > start]
            if valid_ends.numel() == 0:
                span_errors.append("end marker does not follow start marker")
                continue
            end = int(valid_ends[0].item())
            positions = torch.arange(start + 1, end, device=row.device)
            if fallback_positions is None:
                fallback_positions = positions
            inner_ids = row[positions]
            if (inner_ids < 0).any():
                span_errors.append("ignored/invalid token IDs")
                continue
            ids = inner_ids.detach().cpu().tolist()
            text = decode(ids)
            matches = list(_COORDINATE_BLOCK.finditer(text))
            if len(matches) != horizon:
                span_errors.append(f"{len(matches)} coordinate blocks")
                continue
            prefix_lengths = [
                len(decode(ids[:index])) for index in range(len(ids) + 1)
            ]
            centers = [0.5 * (match.start() + match.end()) for match in matches]
            for token_offset, position in enumerate(positions.tolist()):
                left = prefix_lengths[token_offset]
                right = prefix_lengths[token_offset + 1]
                overlaps = [
                    max(0, min(right, match.end()) - max(left, match.start()))
                    for match in matches
                ]
                if max(overlaps, default=0) > 0:
                    waypoint = max(
                        range(horizon), key=lambda index: overlaps[index]
                    )
                else:
                    midpoint = 0.5 * (left + right)
                    waypoint = min(
                        range(horizon),
                        key=lambda index: abs(midpoint - centers[index]),
                    )
                result[batch_index, position] = waypoint
            matched = True
            break
        if matched:
            continue
        if strict:
            if span_errors == ["ignored/invalid token IDs"]:
                raise ValueError("trajectory span contains ignored/invalid token IDs")
            if len(span_errors) == 1 and span_errors[0].endswith(
                " coordinate blocks"
            ):
                count = span_errors[0].split(" ", 1)[0]
                raise ValueError(
                    f"expected {horizon} serialized coordinate blocks, got {count}"
                )
            details = ", ".join(span_errors) if span_errors else "no candidate spans"
            raise ValueError(
                f"expected {horizon} serialized coordinate blocks in any "
                f"trajectory span; found {details}"
            )
        if fallback_positions is not None:
            fallback_mask = torch.zeros_like(row, dtype=torch.bool).unsqueeze(0)
            fallback_mask[0, fallback_positions] = True
            result[batch_index] = split_trajectory_mask_into_waypoints(
                fallback_mask, horizon
            )[0]
    return result


def dirichlet_strength(alpha: torch.Tensor) -> torch.Tensor:
    """Dirichlet strength S = sum(alpha) over last dim."""
    return alpha.sum(dim=-1)


def compute_uncertainties(alpha: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    Decompose uncertainty from Dirichlet parameters.

    Args:
        alpha: (..., K) Dirichlet concentration params, all > 0
    Returns:
        dict with keys:
          'total':     (...,)  total predictive uncertainty
          'aleatoric': (...,)  data (irreducible) uncertainty
          'epistemic': (...,)  model (reducible) uncertainty
          'strength':  (...,)  Dirichlet strength (higher = more evidence)
    """
    K = alpha.shape[-1]
    S = dirichlet_strength(alpha)  # (...,)

    # Expected probabilities
    p = alpha / S.unsqueeze(-1)  # (..., K)

    # Entropy of expected Categorical (total uncertainty proxy)
    total = -(p * torch.log(p + 1e-10)).sum(dim=-1)

    # Expected entropy of Categorical under Dirichlet (aleatoric)
    # Correct formula: E[θ_k ln θ_k] = (α_k/S) * (ψ(α_k+1) - ψ(S+1))
    digamma_alpha_p1 = torch.digamma(alpha + 1.0)
    digamma_S_p1 = torch.digamma(S + 1.0).unsqueeze(-1)
    aleatoric = -(p * (digamma_alpha_p1 - digamma_S_p1)).sum(dim=-1)

    # Mutual information = total - aleatoric = epistemic
    # Clamp for numerical stability (should be >= 0 theoretically)
    epistemic = torch.clamp(total - aleatoric, min=0.0)

    return {
        "total": total,
        "aleatoric": aleatoric,
        "epistemic": epistemic,
        "strength": S,
    }


def action_uncertainty(alpha: torch.Tensor) -> torch.Tensor:
    """Inverse evidence ``u_act=C/S`` for the two planning outcomes."""

    if alpha.shape[-1] != 2:
        raise ValueError("planning outcome Dirichlet must have exactly two classes")
    return (2.0 / alpha.sum(dim=-1)).clamp(0.0, 1.0)


def expected_unsafe_probability(alpha: torch.Tensor) -> torch.Tensor:
    """Return ``alpha_unsafe / S`` for the paper's safe/unsafe Dirichlet."""

    if alpha.shape[-1] != 2:
        raise ValueError("planning outcome Dirichlet must have exactly two classes")
    return alpha[..., 1] / alpha.sum(dim=-1)


def candidate_unsafe_probability(
    alpha: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Average expected unsafe probability over valid waypoints.

    The result is the candidate-level quantity fitted by monotone Platt
    calibration after the complete selection policy has been fixed.
    """

    waypoint_probability = expected_unsafe_probability(alpha)
    if waypoint_probability.dim() < 1:
        raise ValueError("alpha must include a waypoint dimension")
    if valid_mask is None:
        return waypoint_probability.mean(dim=-1)
    valid = torch.as_tensor(
        valid_mask, device=alpha.device, dtype=torch.bool
    )
    if valid.shape != waypoint_probability.shape:
        raise ValueError("valid_mask must match alpha without its class dimension")
    counts = valid.sum(dim=-1)
    if bool((counts == 0).any().item()):
        raise ValueError("each candidate requires at least one valid waypoint")
    return (
        waypoint_probability * valid.to(waypoint_probability.dtype)
    ).sum(dim=-1) / counts.to(waypoint_probability.dtype)


def candidate_unsafe_target(
    waypoint_targets: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute the candidate label ``max_i y_{k,i,unsafe}``."""

    labels = torch.as_tensor(waypoint_targets)
    if labels.dim() < 1:
        raise ValueError("waypoint_targets must include a waypoint dimension")
    if not bool(((labels == 0) | (labels == 1)).all().item()):
        raise ValueError("waypoint_targets must be binary")
    if valid_mask is None:
        return labels.amax(dim=-1)
    valid = torch.as_tensor(valid_mask, device=labels.device, dtype=torch.bool)
    if valid.shape != labels.shape:
        raise ValueError("valid_mask must match waypoint_targets")
    if bool((valid.sum(dim=-1) == 0).any().item()):
        raise ValueError("each candidate requires at least one valid waypoint")
    return labels.masked_fill(~valid, 0).amax(dim=-1)


def _dirichlet_kl_to_uniform(alpha: torch.Tensor) -> torch.Tensor:
    """KL(Dir(alpha) || Dir(1)) along the final class dimension."""

    num_classes = alpha.shape[-1]
    strength = alpha.sum(dim=-1)
    return (
        torch.lgamma(strength)
        - torch.lgamma(alpha).sum(dim=-1)
        - torch.lgamma(alpha.new_tensor(float(num_classes)))
        + ((alpha - 1.0) * (
            torch.digamma(alpha) - torch.digamma(strength).unsqueeze(-1)
        )).sum(dim=-1)
    )


def grounded_evidential_loss(
    alpha: torch.Tensor,
    targets: torch.Tensor,
    *,
    valid_mask: Optional[torch.Tensor] = None,
    kl_weight: float = 0.01,
    auxiliary_token_loss: Optional[torch.Tensor] = None,
    auxiliary_weight: float = 0.001,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Paper Eq. (fit + KL + auxiliary token-evidence regularizer)."""

    if alpha.shape[-1] != 2:
        raise ValueError("alpha must have shape (B,K,T,2)")
    if targets.shape == alpha.shape:
        one_hot = targets.to(dtype=alpha.dtype)
    elif targets.shape == alpha.shape[:-1]:
        one_hot = F.one_hot(targets.long(), num_classes=2).to(dtype=alpha.dtype)
    else:
        raise ValueError("targets must be class IDs (B,K,T) or one-hot (B,K,T,2)")
    if valid_mask is None:
        valid_mask = torch.ones(alpha.shape[:-1], device=alpha.device, dtype=torch.bool)
    else:
        valid_mask = valid_mask.to(device=alpha.device, dtype=torch.bool)
        if valid_mask.shape != alpha.shape[:-1]:
            raise ValueError("valid_mask must have shape (B,K,T)")
    if not valid_mask.any():
        zero = alpha.sum() * 0.0
        return zero, {"loss_fit": zero.detach(), "loss_kl": zero.detach(), "n_waypoints": 0}

    alpha_float = alpha.float()
    one_hot_float = one_hot.float()
    strength = alpha_float.sum(dim=-1)
    fit_per_step = (
        one_hot_float
        * (torch.digamma(strength).unsqueeze(-1) - torch.digamma(alpha_float))
    ).sum(dim=-1)
    loss_fit = fit_per_step[valid_mask].mean()

    alpha_tilde = one_hot_float + (1.0 - one_hot_float) * alpha_float
    kl_per_step = _dirichlet_kl_to_uniform(alpha_tilde)
    loss_kl = kl_per_step[valid_mask].mean()
    auxiliary = alpha.new_zeros(()) if auxiliary_token_loss is None else auxiliary_token_loss
    loss = loss_fit + kl_weight * loss_kl + auxiliary_weight * auxiliary
    with torch.no_grad():
        accuracy = (alpha_float.argmax(dim=-1)[valid_mask] == one_hot_float.argmax(dim=-1)[valid_mask]).float().mean()
    return loss, {
        "loss_fit": loss_fit.detach(),
        "loss_kl": loss_kl.detach(),
        "loss_token_aux": auxiliary.detach(),
        "accuracy": accuracy,
        "mean_strength": strength[valid_mask].mean().detach(),
        "n_waypoints": int(valid_mask.sum().item()),
    }


def evidential_loss(
    alpha: torch.Tensor,
    targets: torch.LongTensor,
    kl_weight: float = 0.01,
    ignore_index: int = -100,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Evidential Deep Learning loss (Type-II MLE + KL regularization).

    L = L_mle + kl_weight * L_kl

    Where:
      L_mle  = log Gamma(S) - sum_k log Gamma(alpha_k)
               + sum_k (alpha_k - 1) * log(p_k^*)
             (p_k^* is one-hot target distribution)

      L_kl   = KL[ Dir(alpha_tilde) || Dir(1) ]
             where alpha_tilde removes evidence for the correct class

    Args:
        alpha:    (batch, seq_len, vocab_size) Dirichlet concentrations > 1
        targets:  (batch, seq_len) target token ids; entries == ignore_index
                  are excluded from loss
        kl_weight: weight for KL regularization term
        ignore_index: label value to ignore
    Returns:
        loss: scalar
        info: dict with diagnostic values
    """
    # Flatten
    B, T, K = alpha.shape
    alpha_flat = alpha.reshape(-1, K)          # (B*T, K)
    targets_flat = targets.reshape(-1)         # (B*T,)

    # Mask out ignored positions
    mask = targets_flat != ignore_index       # (B*T,)
    if mask.sum() == 0:
        return alpha.new_tensor(0.0), {"n_tokens": 0}

    alpha_sel = alpha_flat[mask]               # (N, K)
    targets_sel = targets_flat[mask]           # (N,)
    N = alpha_sel.shape[0]

    # Cast to float32 for digamma/lgamma (not implemented for bf16 on CUDA)
    alpha_sel = alpha_sel.float()

    S = alpha_sel.sum(dim=-1)                  # (N,)

    # --- Type-II MLE loss (Bayes risk of cross-entropy) ---
    # For one-hot target y_k, the expected cross-entropy under Dir(alpha) is:
    #   L_mle = digamma(S) - digamma(alpha_correct)
    # This is the correct formulation that avoids log(0) issues.
    alpha_correct = alpha_sel.gather(1, targets_sel.unsqueeze(-1)).squeeze(-1)  # (N,)
    loss_mle = (torch.digamma(S) - torch.digamma(alpha_correct)).mean()

    # --- KL regularization ---
    # Remove evidence for correct class: set alpha_correct to 1
    one_hot = F.one_hot(targets_sel, num_classes=K).float()  # (N, K)
    alpha_tilde = alpha_sel * (1.0 - one_hot) + one_hot  # (N, K)
    S_tilde = alpha_tilde.sum(dim=-1)

    kl = _dirichlet_kl_to_uniform(alpha_tilde)
    # Normalize by vocab size K so the KL magnitude is independent of vocabulary size.
    # Without this, KL grows linearly with K (e.g. 1.6M for K=151684).
    loss_kl = kl.mean() / K

    loss = loss_mle + kl_weight * loss_kl

    # Diagnostic info
    with torch.no_grad():
        pred = alpha_sel.argmax(dim=-1)
        accuracy = (pred == targets_sel).float().mean()
        mean_strength = S.mean()

    return loss, {
        "loss_mle": loss_mle.detach(),
        "loss_kl": loss_kl.detach(),
        "accuracy": accuracy,
        "mean_strength": mean_strength,
        "n_tokens": N,
    }


def token_level_uncertainty(alpha: torch.Tensor) -> torch.Tensor:
    """
    Compute per-token scalar uncertainty (epistemic) for use in
    downstream adaptive decoding.

    Args:
        alpha: (..., K) Dirichlet concentrations
    Returns:
        u: (...,) normalized uncertainty in [0, 1]
    """
    K = alpha.shape[-1]
    S = alpha.sum(dim=-1)
    # epistemic uncertainty = K / S, normalized
    u = K / S
    # Clamp to [0, 1] — when S = K (uniform), u = 1
    return u.clamp(0.0, 1.0)
