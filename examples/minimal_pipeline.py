"""CPU-only synthetic walkthrough of the released TRACE-VLA core."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from tracevla import (
    AdaptiveConformalCalibrator,
    DecodingPassConfig,
    GroundedRiskRecord,
    GroundingAwareEvidentialHead,
    MonotonePlattScaler,
    PlanningPassResult,
    TrajectoryIndexedGrounding,
    UncertaintyAdaptiveDecoder,
    action_uncertainty,
    candidate_unsafe_probability,
    severity_and_strategy_from_score,
)
from tracevla.risk import interaction_time_for_step


@torch.no_grad()
def main() -> None:
    config_path = Path(__file__).parents[1] / "configs" / "trace_vla_aaai.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    torch.manual_seed(config["seed"])
    tig_cfg = config["tig"]
    ugtp_cfg = config["ugtp"]

    hidden, horizon = 32, config["backbone"]["horizon"]
    tig = TrajectoryIndexedGrounding(
        hidden_size=hidden,
        num_candidates=tig_cfg["num_candidates_max"],
        max_candidates=tig_cfg["num_candidates_max"],
        horizon=horizon,
        support_cap=tig_cfg["support_cap_nominal"],
        expanded_support_cap=tig_cfg["support_cap_expanded"],
        corridor_radius=tig_cfg["corridor_radius_nominal_m"],
        expanded_corridor_radius=tig_cfg["corridor_radius_expanded_m"],
    ).eval()

    scene = torch.randn(1, 2, hidden)
    tracks = torch.randn(1, 3, hidden)
    maps = torch.randn(1, 2, hidden)
    evidence_xy = torch.full((1, horizon, 7, 2), float("nan"))
    evidence_xy[:, :, 2] = torch.tensor([0.5, 4.0])
    evidence_xy[:, :, 3] = torch.tensor([-1.0, 6.0])
    evidence_xy[:, :, 4] = torch.tensor([8.0, 8.0])
    evidence_xy[:, :, 5] = torch.tensor([0.0, 5.0])
    evidence_xy[:, :, 6] = torch.tensor([3.0, 10.0])

    head = GroundingAwareEvidentialHead(hidden).eval()
    controller = UncertaintyAdaptiveDecoder(
        action_threshold=ugtp_cfg["action_uncertainty_threshold"],
        grounding_threshold=ugtp_cfg["grounding_uncertainty_threshold"],
        num_candidates_nominal=tig_cfg["num_candidates_nominal"],
        num_candidates_expanded=tig_cfg["num_candidates_expanded"],
        support_cap_nominal=tig_cfg["support_cap_nominal"],
        support_cap_expanded=tig_cfg["support_cap_expanded"],
        corridor_radius_nominal=tig_cfg["corridor_radius_nominal_m"],
        corridor_radius_expanded=tig_cfg["corridor_radius_expanded_m"],
    )
    token_names = ["scene 0", "scene 1", "agent 0", "agent 1", "agent 2",
                   "map 0", "map 1", "global"]
    mock_scores = [0.78, 0.55, 0.35, 0.20, 0.10, 0.05]

    def decode(budget: DecodingPassConfig) -> PlanningPassResult:
        k = budget.num_candidates
        output = tig(
            scene, tracks, maps, visual_xy=evidence_xy, command=torch.tensor([2]),
            num_candidates=k, corridor_radius=budget.corridor_radius,
            support_cap=budget.support_cap, compute_binding_loss=False,
        )
        # Stand in for the upstream decoder and its trajectory replay.
        decoder_states = torch.randn_like(output.grounded_slots)
        alpha = head(output.grounded_slots, decoder_states)
        records = []
        for weights, score in zip(output.alignment[0], mock_scores[:k]):
            support = {
                step: [token_names[i] for i in row.nonzero().flatten().tolist()]
                for step, row in enumerate(weights)
            }
            step = 3
            severity, strategy = severity_and_strategy_from_score(score)
            record = GroundedRiskRecord(
                entity=token_names[weights[step].argmax().item()],
                interaction_time=interaction_time_for_step(step),
                conflict="possible route conflict",
                consequence="reduced clearance",
                strategy=strategy, severity=severity, risk_score=score,
            )
            records.append(GroundedRiskRecord.parse_grounded(record.serialize(), support))

        # All synthetic records parsed successfully. In a real adapter, mark
        # failed parses invalid and compute the filter flags from predictions.
        return PlanningPassResult(
            trajectories=output.candidate_trajectories[0].tolist(),
            action_log_likelihood=torch.linspace(-0.9, -0.4, len(mock_scores))[:k],
            action_uncertainty=action_uncertainty(alpha)[0],
            grounding_uncertainty=output.grounding_uncertainty[0],
            cor_risk_score=torch.tensor([record.risk_score for record in records]),
            feasibility_penalty=torch.zeros(k),
            risk_valid=torch.ones(k, dtype=torch.bool),
            payload={
                "branches": [
                    {"collision_free": True, "map_boundary_valid": True}
                    for _ in range(k)
                ],
                "records": records,
                "unsafe": candidate_unsafe_probability(alpha)[0],
                "alignment_shape": list(output.alignment.shape),
            },
        )

    result, selected, info = controller.run_two_pass(decode, decode)
    if selected is None:
        raise RuntimeError("synthetic example unexpectedly abstained")

    platt = MonotonePlattScaler().fit(
        [0.05, 0.20, 0.40, 0.60, 0.80, 0.95], [0, 0, 1, 0, 1, 1]
    )
    raw_unsafe = float(result.payload["unsafe"][selected])
    calibrated_unsafe = float(platt.predict_proba([raw_unsafe])[0])

    selected_traj = np.asarray(result.trajectories[selected], dtype=float)
    calibrator = AdaptiveConformalCalibrator(alpha=0.1, gamma=1.0, metric="ade")
    calibrator.calibrate_from_selected(
        [selected_traj + offset for offset in np.linspace(0.05, 0.50, 10)],
        [selected_traj for _ in range(10)],
        np.linspace(0.1, 0.5, 10),
    )
    radius = calibrator.get_adaptive_radius(
        float(controller.fused_uncertainty(result)[selected].detach())
    )

    print(json.dumps({
        "alignment_shape": result.payload["alignment_shape"],
        "pass_count": info["pass_count"],
        "selected_candidate": selected,
        "expanded_by_threshold": info["expanded"],
        "risk_record": result.payload["records"][selected].serialize(),
        "calibrated_unsafe_probability": round(calibrated_unsafe, 4),
        "conformal_ade_radius_m": round(float(radius), 4),
        "candidate_scores": info["final_selection"]["candidate_scores"],
    }, indent=2))


if __name__ == "__main__":
    main()
