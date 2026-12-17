"""Regression tests for contracts stated in the main paper and supplement."""

import inspect
import json
from pathlib import Path
import unittest

import torch

from tracevla.adaptive_planning import (
    KinematicConstraints,
    UncertaintyAdaptiveDecoder,
    fuse_uncertainty,
    length_normalized_action_log_likelihood,
)
from tracevla.evidential import grounded_evidential_loss
from tracevla.conformal import (
    compute_selected_nonconformity_score,
    conformal_order_statistic,
)
from tracevla.grounding import TrajectoryIndexedGrounding
from tracevla.objectives import (
    build_candidate_ranking_masks,
    build_planning_outcome_targets,
    candidate_ranking_loss,
    candidate_selection_scores,
    TraceVLALossWeights,
)
from tracevla.planning_constraints import aggregate_constraint_penalty


class PaperConfigurationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).parents[1] / "configs" / "trace_vla_aaai.json"
        cls.config = json.loads(path.read_text(encoding="utf-8"))

    def test_backbone_and_decoder_architecture_matches_supplement_table_19(self):
        backbone = self.config["backbone"]
        expected = {
            "decoder_blocks": 24,
            "hidden_size": 896,
            "ffn_size": 4864,
            "query_heads": 14,
            "key_value_heads": 2,
            "head_dimension": 64,
            "position_encoding": "rope",
            "attention_dropout": 0.0,
            "tied_input_output_embeddings": True,
            "visual_projection": [256, 896, 896],
            "visual_projection_activation": "gelu",
            "horizon": 6,
            "planning_interval_seconds": 0.5,
        }
        for key, value in expected.items():
            self.assertEqual(backbone[key], value, key)
        interfaces = self.config["decoder_interfaces"]
        self.assertEqual(interfaces["trajectory_conditioning"], "G_k")
        self.assertEqual(interfaces["cor_conditioning"], "G_k+encoded_A_k")
        self.assertEqual(interfaces["inactive_candidate_blocks"], "zero")
        self.assertEqual(interfaces["inference_state_replay_passes"], 1)
        tig = TrajectoryIndexedGrounding(hidden_size=8)
        self.assertEqual(tig.query_mlp[0].in_features, 5 * 8)
        self.assertEqual(tig.query_mlp[-1].out_features, 8)
        self.assertEqual(tig.relation_proj[0].in_features, 6)

    def test_complete_fixed_hyperparameters_match_supplement_table_18(self):
        training = self.config["training"]
        expected_training = {
            "stage_3a_epochs": 2,
            "stage_3b_epochs": 4,
            "optimizer": "adamw_torch",
            "learning_rate": 2e-5,
            "weight_decay": 0.01,
            "warmup_ratio": 0.05,
            "scheduler": "cosine",
            "per_device_batch_size": 1,
            "gradient_accumulation_steps": 8,
            "world_size": 4,
            "precision": "bf16+tf32",
            "max_sequence_length": 2048,
            "gradient_checkpointing": True,
            "deepspeed": "zero2",
            "dataloader_workers_per_process": 4,
            "additional_random_augmentation": False,
            "lambda_binding": 1.0,
            "lambda_cor": 1.0,
            "lambda_evidential": 1.0,
            "lambda_ranking": 1.0,
            "lambda_kl": 0.01,
            "lambda_aux": 0.001,
            "lambda_temporal": 0.1,
            "ranking_margin": 0.2,
        }
        for key, value in expected_training.items():
            self.assertEqual(training[key], value, key)
        self.assertEqual(
            training["per_device_batch_size"]
            * training["gradient_accumulation_steps"]
            * training["world_size"],
            32,
        )
        self.assertTrue(training["visual_encoder_frozen"])

        tig = self.config["tig"]
        self.assertEqual(
            [tig["num_candidates_nominal"], tig["num_candidates_expanded"], tig["num_candidates_max"]],
            [1, 6, 6],
        )
        self.assertEqual([tig["support_cap_nominal"], tig["support_cap_expanded"]], [4, 8])
        self.assertEqual([tig["corridor_radius_nominal_m"], tig["corridor_radius_expanded_m"]], [2.0, 4.0])
        self.assertEqual(tig["distance_temperature_m"], 4.0)
        self.assertEqual(tig["entmax_alpha"], 1.5)

        ugtp = self.config["ugtp"]
        for key, value in {
            "action_uncertainty_threshold": 0.5,
            "grounding_uncertainty_threshold": 0.5,
            "beta_action": 0.5,
            "beta_grounding": 0.5,
            "beta_risk": 0.25,
            "beta_caution": 1.0,
            "beta_constraint": 1.0,
            "unsafe_waypoint_error_m": 2.0,
            "route_radius_m": 2.0,
            "collision_clearance_m": 0.0,
            "max_acceleration_mps2": 4.0,
            "max_curvature_inv_m": 0.2,
            "max_new_tokens": 512,
            "max_expansion_passes": 1,
        }.items():
            self.assertEqual(ugtp[key], value, key)
        self.assertEqual(self.config["seed"], 42)
        self.assertEqual(self.config["stability_audit_seeds"], [7, 42, 123, 2025, 2026])
        calibration = self.config["calibration"]
        self.assertEqual(
            calibration,
            {
                "score_method": "monotone_platt",
                "conformal_alpha": 0.1,
                "conformal_gamma": 1.0,
                "conformal_metric": "ade",
            },
        )

    def test_code_defaults_equal_reported_operating_point(self):
        decoder = inspect.signature(UncertaintyAdaptiveDecoder.__init__).parameters
        expected_decoder = {
            "grounding_threshold": 0.5,
            "action_threshold": 0.5,
            "num_candidates_nominal": 1,
            "num_candidates_expanded": 6,
            "support_cap_nominal": 4,
            "support_cap_expanded": 8,
            "corridor_radius_nominal": 2.0,
            "corridor_radius_expanded": 4.0,
            "max_new_tokens": 512,
            "beta_action": 0.5,
            "beta_grounding": 0.5,
            "beta_risk": 0.25,
            "uncertainty_weight": 1.0,
            "feasibility_weight": 1.0,
        }
        for key, value in expected_decoder.items():
            self.assertEqual(decoder[key].default, value, key)

        tig = inspect.signature(TrajectoryIndexedGrounding.__init__).parameters
        self.assertEqual(tig["num_candidates"].default, 6)
        self.assertEqual(tig["max_candidates"].default, 6)
        self.assertEqual(tig["horizon"].default, 6)
        self.assertEqual(tig["temporal_loss_weight"].default, 0.1)
        self.assertEqual(tig["weak_target_temperature"].default, 4.0)
        with self.assertRaisesRegex(ValueError, "cannot exceed"):
            TrajectoryIndexedGrounding(hidden_size=8, num_candidates=7)

        evidential = inspect.signature(grounded_evidential_loss).parameters
        self.assertEqual(evidential["kl_weight"].default, 0.01)
        self.assertEqual(evidential["auxiliary_weight"].default, 0.001)
        self.assertEqual(
            TraceVLALossWeights(),
            TraceVLALossWeights(binding=1.0, cor=1.0, evidential=1.0, ranking=1.0),
        )
        constraints = KinematicConstraints()
        self.assertEqual((constraints.a_max, constraints.kappa_max, constraints.dt), (4.0, 0.2, 0.5))


class PaperEquationTest(unittest.TestCase):
    def test_length_normalized_likelihood_and_risk_aware_score(self):
        likelihood = length_normalized_action_log_likelihood(
            torch.tensor([[-1.0, -3.0, -100.0], [-2.0, -4.0, -6.0]]),
            torch.tensor([[True, True, False], [True, True, True]]),
        )
        torch.testing.assert_close(likelihood, torch.tensor([-2.0, -4.0]))
        caution = fuse_uncertainty(
            torch.tensor([[0.2, 0.4], [0.6, 0.8]]),
            torch.tensor([[0.4, 0.6], [0.2, 0.4]]),
            torch.tensor([0.8, 0.4]),
        )
        torch.testing.assert_close(caution, torch.tensor([0.6, 0.6]))
        score = candidate_selection_scores(
            likelihood.unsqueeze(0),
            caution.unsqueeze(0),
            torch.tensor([[0.1, 0.3]]),
        )
        torch.testing.assert_close(score, torch.tensor([[-2.7, -4.9]]))

    def test_constraint_penalty_is_maximum(self):
        result = aggregate_constraint_penalty(
            torch.tensor([0.1, 0.8]),
            torch.tensor([0.5, 0.2]),
            torch.tensor([0.0, 0.7]),
        )
        torch.testing.assert_close(result, torch.tensor([0.5, 0.8]))

    def test_waypoint_unsafe_union_matches_paper(self):
        candidates = torch.zeros(1, 2, 2, 2)
        candidates[0, 0, 1, 0] = 3.0
        targets, valid = build_planning_outcome_targets(
            candidates,
            torch.zeros(1, 2, 2),
            waypoint_error_threshold=2.0,
            collision=torch.tensor([[False, True]]),
        )
        torch.testing.assert_close(targets, torch.tensor([[[0, 1], [1, 1]]]))
        self.assertTrue(valid.all())

    def test_ranking_masks_select_one_lowest_error_positive(self):
        positive, hard_negative = build_candidate_ranking_masks(
            torch.tensor([[0.3, 0.1, 0.2], [3.0, 4.0, 5.0]]),
            waypoint_error_threshold=2.0,
            collision=torch.tensor([[False, True, False], [False, False, False]]),
            grounding_inconsistency=torch.tensor([[False, False, True], [False, False, False]]),
        )
        torch.testing.assert_close(positive, torch.tensor([[True, False, False], [False, False, False]]))
        torch.testing.assert_close(hard_negative, torch.tensor([[False, True, True], [False, False, False]]))
        with self.assertRaisesRegex(ValueError, "at most one"):
            candidate_ranking_loss(
                torch.zeros(1, 3),
                torch.zeros(1, 3),
                torch.zeros(1, 3),
                torch.tensor([[True, True, False]]),
                torch.tensor([[False, False, True]]),
            )

    def test_selected_trajectory_conformal_score_and_finite_sample_rank(self):
        selected = torch.tensor([[0.0, 0.0], [2.0, 0.0]]).numpy()
        target = torch.tensor([[0.0, 0.0], [0.0, 0.0]]).numpy()
        score = compute_selected_nonconformity_score(
            selected,
            target,
            metric="ade",
            uncertainty=0.5,
            gamma=1.0,
        )
        self.assertAlmostEqual(score, 1.0 / 1.5)
        self.assertEqual(
            conformal_order_statistic([0.1, 0.2, 0.3, 0.4], alpha=0.2),
            0.4,
        )
        with self.assertRaisesRegex(ValueError, "Candidate lists are not valid"):
            compute_selected_nonconformity_score(
                torch.zeros(2, 2, 2).numpy(),
                target,
            )


if __name__ == "__main__":
    unittest.main()
