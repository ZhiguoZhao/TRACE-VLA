"""Focused tests for the public GERR, UGTP, and calibration API."""

import unittest

import numpy as np
import torch

from tracevla.adaptive_planning import PlanningPassResult, UncertaintyAdaptiveDecoder
from tracevla.calibration import MonotonePlattScaler
from tracevla.evidential import (
    GroundingAwareEvidentialHead,
    action_uncertainty,
    candidate_unsafe_probability,
    candidate_unsafe_target,
)
from tracevla.risk import GroundedRiskRecord, build_candidate_risk_target


class PublicCoreTest(unittest.TestCase):
    def test_seven_field_risk_record_round_trip(self):
        record = GroundedRiskRecord(
            "agent token 4", "at 1.5 s", "crossing", "collision", "emergency", "high", 0.734
        )
        encoded = record.serialize()
        self.assertEqual(encoded.count(";"), 6)
        self.assertEqual(GroundedRiskRecord.parse(encoded), record)
        self.assertTrue(encoded.endswith("0.73<risk_end>"))
        grounded = GroundedRiskRecord.parse_grounded(
            encoded,
            {2: {"agent token 4"}},
        )
        self.assertEqual(grounded, record)

    def test_strict_risk_parser_rejects_noncanonical_or_ungrounded_output(self):
        canonical = (
            "<risk_start>agent token 4; at 1.5 s; crossing; collision; "
            "emergency; high; 0.73<risk_end>"
        )
        invalid = (
            canonical.replace("0.73", "0.7"),
            canonical.replace("high", "extreme"),
            canonical.replace("emergency", "normal"),
            canonical + canonical,
            canonical.replace("at 1.5 s", "at 1.6 s"),
        )
        for text in invalid:
            with self.subTest(text=text), self.assertRaises(ValueError):
                GroundedRiskRecord.parse(text)
        with self.assertRaisesRegex(ValueError, "not in TIG support"):
            GroundedRiskRecord.parse_grounded(canonical, {2: {"agent token 3"}})

    def test_supplementary_risk_target_precedence_and_bins(self):
        collision = build_candidate_risk_target(
            entity="agent token 1",
            interaction_step=0,
            collision=True,
            route_violation=True,
            drivable_violation=True,
            box_clearance_m=0.0,
            center_distance_m=4.0,
        )
        self.assertEqual((collision.risk_score, collision.severity, collision.strategy), (1.0, "high", "emergency"))
        route = build_candidate_risk_target(
            entity="map token 2",
            interaction_step=1,
            collision=False,
            route_violation=True,
            drivable_violation=False,
            center_distance_m=1.0,
        )
        self.assertEqual((route.risk_score, route.interaction_time), (0.7, "at 1.0 s"))
        nearby = build_candidate_risk_target(
            entity="agent token 3",
            interaction_step=5,
            collision=False,
            route_violation=False,
            drivable_violation=False,
            center_distance_m=4.9,
        )
        self.assertEqual((nearby.risk_score, nearby.severity, nearby.strategy), (0.2, "medium", "cautious"))
        fallback = build_candidate_risk_target(
            entity="global fallback token",
            interaction_step=0,
            collision=False,
            route_violation=False,
            drivable_violation=False,
            center_distance_m=5.0,
        )
        self.assertEqual((fallback.risk_score, fallback.severity, fallback.strategy), (0.0, "low", "normal"))

    def test_grounded_evidence_head_produces_bkt_uncertainty(self):
        head = GroundingAwareEvidentialHead(hidden_size=8)
        alpha = head(torch.randn(2, 3, 4, 8), torch.randn(2, 3, 4, 8))
        self.assertEqual(alpha.shape, (2, 3, 4, 2))
        uncertainty = action_uncertainty(alpha)
        self.assertEqual(uncertainty.shape, (2, 3, 4))
        self.assertTrue(((uncertainty >= 0.0) & (uncertainty <= 1.0)).all())

        waypoint_probability = candidate_unsafe_probability(alpha)
        self.assertEqual(waypoint_probability.shape, (2, 3))
        targets = candidate_unsafe_target(
            torch.tensor([[[0, 0, 1, 0], [0, 0, 0, 0]]])
        )
        torch.testing.assert_close(targets, torch.tensor([[1, 0]]))

    def test_all_filtered_candidates_abstain(self):
        controller = UncertaintyAdaptiveDecoder()
        result = PlanningPassResult(
            trajectories=[[(0.0, 1.0)], [(1.0, 1.0)]],
            action_log_likelihood=torch.tensor([-0.2, -0.1]),
            action_uncertainty=torch.zeros(2, 1),
            grounding_uncertainty=torch.zeros(2, 1),
            cor_risk_score=torch.zeros(2),
            feasibility_penalty=torch.zeros(2),
        )
        selected, info = controller.select_candidate_index(
            result, collision_free=[False, False], route_valid=[True, False]
        )
        self.assertIsNone(selected)
        self.assertTrue(info["abstained"])

    def test_parser_invalid_candidates_are_removed_before_selection(self):
        controller = UncertaintyAdaptiveDecoder()
        result = PlanningPassResult(
            trajectories=[[(0.0, 1.0)], [(1.0, 1.0)]],
            action_log_likelihood=torch.tensor([-0.1, -0.2]),
            action_uncertainty=torch.zeros(2, 1),
            grounding_uncertainty=torch.zeros(2, 1),
            cor_risk_score=torch.tensor([float("nan"), 0.0]),
            feasibility_penalty=torch.zeros(2),
            risk_valid=torch.tensor([False, True]),
        )
        selected, info = controller.select_candidate_index(result)
        self.assertEqual(selected, 1)
        self.assertEqual(info["valid_after_filter"], [False, True])

    def test_two_pass_final_filters_fail_closed_when_missing(self):
        controller = UncertaintyAdaptiveDecoder()

        def nominal(_):
            return PlanningPassResult(
                trajectories=[[(0.0, 1.0)]],
                action_log_likelihood=torch.tensor([-0.1]),
                action_uncertainty=torch.zeros(1, 1),
                grounding_uncertainty=torch.zeros(1, 1),
                cor_risk_score=torch.zeros(1),
                feasibility_penalty=torch.zeros(1),
            )

        with self.assertRaisesRegex(ValueError, "final filtering requires"):
            controller.run_two_pass(nominal, nominal)

    def test_expansion_uses_strict_or_trigger_and_only_one_extra_pass(self):
        controller = UncertaintyAdaptiveDecoder()
        calls = []

        def make_result(candidate_count, action_value, grounding_value):
            return PlanningPassResult(
                trajectories=[[(float(index), 1.0)] for index in range(candidate_count)],
                action_log_likelihood=torch.linspace(-0.2, -0.1, candidate_count),
                action_uncertainty=torch.full((candidate_count, 1), action_value),
                grounding_uncertainty=torch.full((candidate_count, 1), grounding_value),
                cor_risk_score=torch.zeros(candidate_count),
                feasibility_penalty=torch.zeros(candidate_count),
                risk_valid=torch.ones(candidate_count, dtype=torch.bool),
                payload={
                    "branches": [
                        {"collision_free": True, "route_valid": True, "drivable_region_valid": True}
                        for _ in range(candidate_count)
                    ]
                },
            )

        def nominal(_):
            calls.append("nominal")
            return make_result(1, 0.51, 0.10)

        def expanded(_):
            calls.append("expanded")
            return make_result(6, 0.10, 0.10)

        final_result, selected, info = controller.run_two_pass(nominal, expanded)
        self.assertEqual(calls, ["nominal", "expanded"])
        self.assertEqual(len(final_result.trajectories), 6)
        self.assertIsNotNone(selected)
        self.assertEqual(info["pass_count"], 2)

        calls.clear()

        def equality_nominal(_):
            calls.append("nominal")
            return make_result(1, 0.50, 0.50)

        _, _, equality_info = controller.run_two_pass(equality_nominal, expanded)
        self.assertEqual(calls, ["nominal"])
        self.assertFalse(equality_info["expanded"])
        self.assertEqual(equality_info["pass_count"], 1)

    def test_platt_map_is_strictly_monotone(self):
        scaler = MonotonePlattScaler().fit(
            [0.05, 0.10, 0.25, 0.55, 0.75, 0.90], [0, 0, 0, 1, 1, 1]
        )
        calibrated = scaler.predict_proba(np.linspace(0.05, 0.95, 20))
        self.assertTrue(np.all(np.diff(calibrated) >= 0.0))
        self.assertGreater(calibrated[-1], calibrated[0])
        self.assertGreater(scaler.slope, 0.0)
        restored = MonotonePlattScaler.from_state_dict(scaler.state_dict())
        np.testing.assert_allclose(restored.predict_proba([0.2, 0.8]), scaler.predict_proba([0.2, 0.8]))


if __name__ == "__main__":
    unittest.main()
