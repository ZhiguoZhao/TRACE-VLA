"""Method-contract tests for trajectory-indexed grounding (TIG).

Adapted from the Apache-2.0 OpenDriveVLA research implementation.

These tests intentionally use tiny tensors and do not import the UniAD/LLM
stack.  Run them with::

    python -m unittest -v tests.test_grounding
"""

import unittest

import torch

from tracevla.grounding import (
    TrajectoryIndexedGrounding,
    entmax15,
    entmax15_fenchel_young_loss,
    require_candidate_cor_target_support,
)


class EntmaxContractTest(unittest.TestCase):
    def test_entmax15_is_normalized_and_exactly_sparse(self):
        logits = torch.tensor([[4.0, 1.0, -20.0]], requires_grad=True)
        probabilities = entmax15(logits)

        torch.testing.assert_close(probabilities.sum(dim=-1), torch.ones(1))
        self.assertEqual(probabilities[0, 2].item(), 0.0)
        probabilities[0, 0].backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_bfloat16_entmax_binding_loss_has_finite_gradients(self):
        logits = torch.tensor(
            [[0.0, 0.0, -1e4, -1e4]],
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        targets = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.bfloat16)
        valid = torch.tensor([[True, True, False, False]])

        probabilities = entmax15(logits)
        self.assertTrue(torch.isfinite(probabilities.float()).all())
        loss = entmax15_fenchel_young_loss(logits, targets, valid)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad.float()).all())


class TIGContractTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.hidden_size = 16
        self.horizon = 4

    def test_paper_configuration_exposes_exactly_thirty_six_planning_slots(self):
        poa = TrajectoryIndexedGrounding(
            hidden_size=self.hidden_size,
            num_candidates=6,
            horizon=6,
        )
        output = poa(
            torch.randn(1, 2, self.hidden_size),
            compute_binding_loss=False,
        )

        self.assertEqual(output.planning_slots().shape, (1, 36, self.hidden_size))
        self.assertEqual(output.planning_slots(2).shape, (1, 6, self.hidden_size))
        self.assertEqual(
            output.cor_conditioning_slots().shape, (1, 36, self.hidden_size)
        )
        trajectory_bank = output.decoder_conditioning_slots(
            2, mode="trajectory"
        ).reshape(1, 6, 6, self.hidden_size)
        torch.testing.assert_close(
            trajectory_bank[:, 2], output.grounded_slots[:, 2]
        )
        self.assertEqual(torch.count_nonzero(trajectory_bank[:, :2]).item(), 0)
        self.assertEqual(torch.count_nonzero(trajectory_bank[:, 3:]).item(), 0)
        cor_bank = output.decoder_conditioning_slots(
            2, mode="cor"
        ).reshape(1, 6, 6, self.hidden_size)
        torch.testing.assert_close(
            cor_bank[:, 2],
            output.grounded_slots[:, 2]
            + output.binding_conditioning_slots[:, 2],
        )

    def test_adaptive_nominal_pass_uses_k0_times_t_slots(self):
        poa = TrajectoryIndexedGrounding(
            hidden_size=self.hidden_size,
            num_candidates=6,
            horizon=6,
        )
        nominal = poa(
            torch.randn(1, 2, self.hidden_size),
            num_candidates=1,
            compute_binding_loss=False,
        )
        expanded = poa(
            torch.randn(1, 2, self.hidden_size),
            num_candidates=6,
            expanded=True,
            compute_binding_loss=False,
        )

        self.assertEqual(
            nominal.decoder_conditioning_slots(0, mode="trajectory").shape,
            (1, 6, self.hidden_size),
        )
        self.assertEqual(
            expanded.decoder_conditioning_slots(0, mode="trajectory").shape,
            (1, 36, self.hidden_size),
        )

    def test_global_fallback_adds_one_key_and_handles_empty_evidence(self):
        poa = TrajectoryIndexedGrounding(
            hidden_size=self.hidden_size,
            num_candidates=2,
            horizon=self.horizon,
            support_cap=2,
        )
        scene = torch.randn(1, 2, self.hidden_size)
        tracks = torch.randn(1, 1, self.hidden_size)
        map_tokens = torch.randn(1, 1, self.hidden_size)
        # Mask every real key.  The appended global key must still provide a
        # valid, normalized grounding distribution.
        real_key_mask = torch.zeros(1, 4, dtype=torch.bool)

        output = poa(
            scene,
            tracks,
            map_tokens,
            visual_token_mask=real_key_mask,
            compute_binding_loss=False,
        )

        self.assertEqual(output.alignment.shape, (1, 2, self.horizon, 5))
        self.assertEqual(output.grounded_slots.shape, (1, 2, self.horizon, self.hidden_size))
        self.assertEqual(
            output.flattened_slots(1).shape,
            (1, self.horizon, self.hidden_size),
        )
        self.assertEqual(
            output.planning_slots().shape,
            (1, 2 * self.horizon, self.hidden_size),
        )
        self.assertEqual(output.original_token_indices.tolist(), [0, 1, 2, 3, -1])
        self.assertTrue(torch.equal(output.token_type_ids[:, -1], torch.tensor([3])))
        self.assertTrue(output.visual_mask[:, -1].all())
        self.assertTrue(output.valid_evidence_mask[..., -1].all())
        self.assertFalse(output.valid_evidence_mask[..., :-1].any())
        torch.testing.assert_close(output.alignment[..., -1], torch.ones(1, 2, self.horizon))
        self.assertEqual(torch.count_nonzero(output.alignment[..., :-1]).item(), 0)
        self.assertEqual(torch.count_nonzero(output.grounding_uncertainty).item(), 0)

    def test_command_compatible_anchors_use_right_left_straight_convention(self):
        poa = TrajectoryIndexedGrounding(
            hidden_size=self.hidden_size,
            num_candidates=3,
            horizon=self.horizon,
        )
        commands = torch.eye(3)  # [right, left, straight]
        command_ids = poa._command_ids(commands, 3, commands.device)
        candidates = poa._prepare_candidates(
            None, 3, commands.device, torch.float32, command_ids, 3
        )

        self.assertTrue((candidates[..., 1] > 0).all())
        self.assertTrue((candidates[0, :, :, 0] > 0).all())
        self.assertTrue((candidates[1, :, :, 0] < 0).all())
        self.assertTrue((candidates[2, 1, :, 0] > 0).all())
        self.assertTrue((candidates[2, 2, :, 0] < 0).all())

    def test_candidate_geometry_matches_two_decimal_tokens_with_ste_gradient(self):
        poa = TrajectoryIndexedGrounding(
            hidden_size=self.hidden_size,
            num_candidates=1,
            horizon=self.horizon,
        )
        candidates = torch.full(
            (1, 1, self.horizon, 2), 2.004, requires_grad=True
        )
        output = poa(
            torch.randn(1, 1, self.hidden_size),
            candidate_trajectories=candidates,
            compute_binding_loss=False,
        )

        torch.testing.assert_close(
            output.candidate_trajectories,
            torch.full_like(output.candidate_trajectories, 2.0),
        )
        output.candidate_trajectories.sum().backward()
        torch.testing.assert_close(candidates.grad, torch.ones_like(candidates))

    def test_corridor_mask_then_top_m_produces_exact_zeros(self):
        poa = TrajectoryIndexedGrounding(
            hidden_size=self.hidden_size,
            num_candidates=1,
            horizon=self.horizon,
            corridor_radius=2.0,
            support_cap=2,
        )
        poa.eval()
        scene = torch.randn(1, 1, self.hidden_size)
        tracks = torch.randn(1, 2, self.hidden_size)
        map_tokens = torch.randn(1, 1, self.hidden_size)
        candidates = torch.zeros(1, 1, self.horizon, 2)

        # Original key order is [scene, track-near, track-far, map-far].
        # Scene geometry is intentionally unavailable; structured far-away
        # keys must be rejected by the plan corridor before Top-m/entmax.
        visual_xy = torch.full((1, self.horizon, 4, 2), float("nan"))
        visual_xy[:, :, 1] = 0.25
        visual_xy[:, :, 2] = 100.0
        visual_xy[:, :, 3] = -100.0

        output = poa(
            scene,
            tracks,
            map_tokens,
            candidate_trajectories=candidates,
            visual_xy=visual_xy,
            compute_binding_loss=False,
        )

        self.assertEqual(output.alignment.shape[-1], 5)
        self.assertTrue((output.valid_evidence_mask.sum(dim=-1) <= 2).all())
        self.assertFalse(output.valid_evidence_mask[..., 2].any())
        self.assertFalse(output.valid_evidence_mask[..., 3].any())
        self.assertEqual(torch.count_nonzero(output.alignment[..., 2]).item(), 0)
        self.assertEqual(torch.count_nonzero(output.alignment[..., 3]).item(), 0)
        self.assertEqual(
            torch.count_nonzero(output.alignment.masked_select(~output.valid_evidence_mask)).item(),
            0,
        )
        torch.testing.assert_close(
            output.alignment.sum(dim=-1),
            torch.ones(1, 1, self.horizon),
        )

    def test_training_builds_a_star_before_inference_only_top_m(self):
        poa = TrajectoryIndexedGrounding(
            hidden_size=self.hidden_size,
            num_candidates=1,
            horizon=self.horizon,
            corridor_radius=2.0,
            support_cap=1,
        )
        scene = torch.randn(1, 1, self.hidden_size)
        tracks = torch.randn(1, 1, self.hidden_size)
        candidates = torch.zeros(1, 1, self.horizon, 2)
        visual_xy = torch.full((1, self.horizon, 2, 2), float("nan"))
        visual_xy[:, :, 1] = 0.25
        targets = torch.zeros(1, 1, self.horizon, 3)
        targets[..., 1] = 1.0

        poa.train()
        trained = poa(
            scene,
            tracks,
            candidate_trajectories=candidates,
            visual_xy=visual_xy,
            binding_targets=targets,
        )
        self.assertTrue(trained.valid_evidence_mask[..., 1].all())
        self.assertTrue((trained.valid_evidence_mask.sum(dim=-1) > 1).all())
        torch.testing.assert_close(
            trained.binding_targets[..., 1],
            torch.ones(1, 1, self.horizon),
        )

        poa.eval()
        inferred = poa(
            scene,
            tracks,
            candidate_trajectories=candidates,
            visual_xy=visual_xy,
            compute_binding_loss=False,
        )
        torch.testing.assert_close(
            inferred.valid_evidence_mask.sum(dim=-1),
            torch.ones(1, 1, self.horizon, dtype=torch.long),
        )
        self.assertTrue(inferred.valid_evidence_mask[..., -1].all())

    def test_cor_target_support_uses_a_star_not_random_entmax_mass(self):
        poa = TrajectoryIndexedGrounding(
            hidden_size=self.hidden_size,
            num_candidates=1,
            horizon=self.horizon,
            support_cap=1,
        )
        scene = torch.randn(1, 1, self.hidden_size)
        tracks = torch.randn(1, 1, self.hidden_size)
        targets = torch.zeros(1, 1, self.horizon, 3)
        targets[..., 1] = 1.0
        output = poa(
            scene,
            tracks,
            candidate_trajectories=torch.zeros(1, 1, self.horizon, 2),
            visual_xy=torch.zeros(1, self.horizon, 2, 2),
            binding_targets=targets,
        )
        # Simulate the legitimate random-initialization case where entmax has
        # not yet learned the supervised agent.  A* and the eligible mask, not
        # current predicted mass, are the fail-closed training contract.
        output.alignment[..., 1] = 0.0
        output.alignment[..., -1] = 1.0

        self.assertEqual(
            require_candidate_cor_target_support(
                output, 0, 0, 0, original_token_index=1,
                expected_token_type=1,
            ),
            1,
        )
        output.binding_targets[..., 1] = 0.0
        output.binding_targets[..., -1] = 1.0
        with self.assertRaisesRegex(RuntimeError, "A\\* nonzero support"):
            require_candidate_cor_target_support(
                output, 0, 0, 0, original_token_index=1,
                expected_token_type=1,
            )

    def test_metadata_exports_full_sparse_support_and_intervention_recomputes(self):
        poa = TrajectoryIndexedGrounding(
            hidden_size=self.hidden_size,
            num_candidates=1,
            horizon=self.horizon,
            support_cap=4,
        )
        output = poa(
            torch.randn(1, 2, self.hidden_size),
            compute_binding_loss=False,
        )

        metadata = output.to_metadata()
        self.assertEqual(
            metadata["conditioning_order"],
            "one_slot_per_step_cor_g_plus_a_trajectory_g_only",
        )
        self.assertEqual(len(metadata["binding_support_indices"]), 1)
        self.assertEqual(
            len(metadata["binding_support_indices"][0]), self.horizon
        )
        for indices, weights in zip(
            metadata["binding_support_indices"][0],
            metadata["binding_support_weights"][0],
        ):
            self.assertEqual(len(indices), len(weights))
            self.assertAlmostEqual(sum(weights), 1.0, places=5)

        intervened = poa.intervene_evidence(output, [0])
        self.assertFalse(intervened.valid_evidence_mask[..., 0].any())
        self.assertEqual(torch.count_nonzero(intervened.alignment[..., 0]).item(), 0)
        torch.testing.assert_close(
            intervened.grounded_slots,
            (
                intervened.alignment.unsqueeze(-1)
                * intervened.evidence_values
            ).sum(dim=3),
        )
        for candidate in intervened.to_metadata()["binding_support_indices"]:
            for step in candidate:
                self.assertNotIn(0, step)

    def test_grounded_slots_and_binding_objective_backpropagate(self):
        batch_size, num_candidates = 2, 3
        poa = TrajectoryIndexedGrounding(
            hidden_size=self.hidden_size,
            num_candidates=num_candidates,
            horizon=self.horizon,
            support_cap=16,
        )
        scene = torch.randn(batch_size, 2, self.hidden_size, requires_grad=True)
        tracks = torch.randn(batch_size, 2, self.hidden_size, requires_grad=True)
        map_tokens = torch.randn(batch_size, 1, self.hidden_size, requires_grad=True)
        candidates = torch.randn(batch_size, num_candidates, self.horizon, 2)
        # N real keys + one appended fallback key.
        targets = torch.zeros(batch_size, num_candidates, self.horizon, 6)
        targets[..., 0] = 1.0

        output = poa(
            scene,
            tracks,
            map_tokens,
            candidate_trajectories=candidates,
            binding_targets=targets,
        )

        self.assertEqual(
            output.grounded_slots.shape,
            (batch_size, num_candidates, self.horizon, self.hidden_size),
        )
        self.assertEqual(
            output.alignment.shape,
            (batch_size, num_candidates, self.horizon, 6),
        )
        self.assertIsNotNone(output.binding_loss)
        self.assertIsNotNone(output.temporal_binding_loss)
        self.assertTrue(torch.isfinite(output.binding_loss))

        loss = output.grounded_slots.square().mean() + output.binding_loss
        loss.backward()
        for tensor in (scene, tracks, map_tokens):
            self.assertIsNotNone(tensor.grad)
            self.assertTrue(torch.isfinite(tensor.grad).all())
        for parameter in (
            poa.query_mlp[0].weight,
            poa.relation_proj[0].weight,
            poa.value_proj.weight,
        ):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_grounded_sum_and_cor_side_interface_are_independent_contracts(self):
        poa = TrajectoryIndexedGrounding(
            hidden_size=self.hidden_size,
            num_candidates=1,
            horizon=self.horizon,
            support_cap=8,
        )
        scene = torch.randn(1, 2, self.hidden_size)
        candidates = torch.zeros(1, 1, self.horizon, 2)
        output = poa(
            scene,
            candidate_trajectories=candidates,
            compute_binding_loss=False,
        )

        expected_grounded = (
            output.alignment.unsqueeze(-1) * output.evidence_values
        ).sum(dim=3)
        torch.testing.assert_close(output.grounded_slots, expected_grounded)

        alignment_a = torch.zeros_like(output.alignment)
        alignment_b = torch.zeros_like(output.alignment)
        alignment_a[..., 0] = 1.0
        alignment_b[..., 1] = 1.0
        token_a = poa.encode_binding_alignment(alignment_a, output.token_type_ids)
        token_b = poa.encode_binding_alignment(alignment_b, output.token_type_ids)
        self.assertFalse(torch.allclose(token_a, token_b))

        conditioning = output.conditioning_slots(0)
        self.assertEqual(
            conditioning.shape, (1, self.horizon, self.hidden_size)
        )
        torch.testing.assert_close(conditioning, output.grounded_slots[:, 0])
        cor_conditioning = output.cor_conditioning_slots(0)
        self.assertEqual(
            cor_conditioning.shape, (1, self.horizon, self.hidden_size)
        )
        torch.testing.assert_close(
            cor_conditioning,
            output.grounded_slots[:, 0]
            + output.binding_conditioning_slots[:, 0],
        )

    def test_rich_binding_targets_expose_all_paper_signals(self):
        poa = TrajectoryIndexedGrounding(
            hidden_size=self.hidden_size,
            num_candidates=1,
            horizon=self.horizon,
            support_cap=8,
            strict=True,
        )
        scene = torch.randn(1, 1, self.hidden_size)
        tracks = torch.randn(1, 1, self.hidden_size)
        maps = torch.randn(1, 2, self.hidden_size)
        candidates = torch.zeros(1, 1, self.horizon, 2)
        visual_xy = torch.full((1, self.horizon, 4, 2), float("nan"))
        visual_xy[:, :, 1] = torch.tensor([0.2, 0.0])
        visual_xy[:, :, 2] = torch.tensor([0.0, 0.0])
        visual_xy[:, :, 3] = torch.tensor([1.0, 0.0])

        map_masks = torch.zeros(1, 2, 8, 8)
        map_masks[:, 0, 3:5, 3:5] = 1.0
        map_masks[:, 1, 3:5, 4:6] = 1.0
        supervision = {
            "agent_worldlines": visual_xy[:, :, 1:2],
            "map_token_masks": map_masks,
            "map_token_labels": torch.tensor([[3, 2]]),
            "map_token_points": torch.tensor(
                [[[[0.0, 0.0], [0.0, 0.5]], [[1.0, 0.0], [1.0, 0.5]]]]
            ),
            "map_token_point_mask": torch.ones(1, 2, 2, dtype=torch.bool),
            "map_pc_range": torch.tensor([[-4.0, -4.0, -1.0, 4.0, 4.0, 1.0]]),
            "route_xy": torch.zeros(1, self.horizon, 2),
            "route_valid_mask": torch.ones(1, self.horizon, dtype=torch.bool),
            "coordinate_frame": "uniad_lidar_right_forward",
            "command": torch.tensor([[0.0, 0.0, 1.0]]),
        }
        output = poa(
            scene,
            tracks,
            maps,
            candidate_trajectories=candidates,
            visual_xy=visual_xy,
            command=torch.tensor([[0.0, 0.0, 1.0]]),
            binding_supervision=supervision,
        )

        self.assertEqual(output.binding_target_mode, "rich_geometry")
        self.assertEqual(
            set(output.binding_target_components),
            {
                "agent_worldline",
                "map_lane_assignment",
                "map_boundary_proximity",
                "map_route_compatibility",
                "map_command_consistency",
            },
        )
        for component in output.binding_target_components.values():
            self.assertGreater(component.sum().item(), 0.0)
        lane_assignment = output.binding_target_components[
            "map_lane_assignment"
        ]
        self.assertTrue(
            bool(((lane_assignment > 0).sum(dim=-1) <= 1).all().item())
        )
        torch.testing.assert_close(
            output.binding_targets.sum(dim=-1),
            torch.ones(1, 1, self.horizon),
        )
        self.assertFalse(output.binding_targets.requires_grad)
        for component in output.binding_target_components.values():
            self.assertFalse(component.requires_grad)
        self.assertTrue(torch.isfinite(output.binding_loss))

    def test_strict_training_rejects_distance_only_targets(self):
        poa = TrajectoryIndexedGrounding(
            hidden_size=self.hidden_size,
            num_candidates=1,
            horizon=self.horizon,
            strict=True,
        )
        with self.assertRaisesRegex(RuntimeError, "rich binding supervision"):
            poa(
                torch.randn(1, 1, self.hidden_size),
                command=torch.tensor([1]),
            )

    def test_route_fallback_ablation_skips_invalid_map_geometry(self):
        poa = TrajectoryIndexedGrounding(
            hidden_size=self.hidden_size,
            num_candidates=1,
            horizon=self.horizon,
            strict=True,
        )
        poa.allow_route_projection_fallback_ablation = True
        scene = torch.randn(1, 1, self.hidden_size)
        tracks = torch.randn(1, 1, self.hidden_size)
        maps = torch.randn(1, 1, self.hidden_size)
        candidates = torch.zeros(1, 1, self.horizon, 2)
        visual_xy = torch.full((1, self.horizon, 3, 2), float("nan"))
        visual_xy[:, :, 1] = torch.tensor([0.2, 0.0])
        supervision = {
            "agent_worldlines": visual_xy[:, :, 1:2],
            "map_token_masks": torch.zeros(1, 1, 4, 4),
            "map_token_labels": torch.tensor([[3]]),
            "map_token_points": torch.zeros(1, 1, 1, 2),
            "map_token_point_mask": torch.ones(1, 1, 1, dtype=torch.bool),
            "map_pc_range": torch.zeros(1, 6),
            "route_xy": torch.zeros(1, self.horizon, 2),
            "route_valid_mask": torch.ones(1, self.horizon, dtype=torch.bool),
            "coordinate_frame": "uniad_lidar_right_forward",
            "command": torch.tensor([[0.0, 0.0, 1.0]]),
        }

        output = poa(
            scene,
            tracks,
            maps,
            candidate_trajectories=candidates,
            visual_xy=visual_xy,
            command=torch.tensor([[0.0, 0.0, 1.0]]),
            binding_supervision=supervision,
        )

        self.assertGreater(
            output.binding_target_components["agent_worldline"].sum().item(),
            0.0,
        )
        for name in (
            "map_lane_assignment",
            "map_boundary_proximity",
            "map_route_compatibility",
            "map_command_consistency",
        ):
            self.assertEqual(
                output.binding_target_components[name].sum().item(), 0.0
            )
        torch.testing.assert_close(
            output.binding_targets.sum(dim=-1),
            torch.ones(1, 1, self.horizon),
        )

    def test_rich_targets_mask_token_level_missing_geometry(self):
        poa = TrajectoryIndexedGrounding(
            hidden_size=self.hidden_size,
            num_candidates=1,
            horizon=self.horizon,
            strict=True,
        )
        scene = torch.randn(1, 1, self.hidden_size)
        maps = torch.randn(1, 1, self.hidden_size)
        visual_xy = torch.full((1, self.horizon, 2, 2), float("nan"))
        supervision = {
            "agent_worldlines": torch.empty(1, self.horizon, 0, 2),
            "map_token_masks": torch.zeros(1, 1, 8, 8),
            "map_token_labels": torch.tensor([[3]]),
            "map_token_points": torch.zeros(1, 1, 1, 2),
            "map_token_point_mask": torch.zeros(1, 1, 1, dtype=torch.bool),
            "map_pc_range": torch.tensor([[-4.0, -4.0, -1.0, 4.0, 4.0, 1.0]]),
            "route_xy": torch.zeros(1, self.horizon, 2),
            "route_valid_mask": torch.ones(1, self.horizon, dtype=torch.bool),
            "coordinate_frame": "uniad_lidar_right_forward",
            "command": torch.tensor([[0.0, 0.0, 1.0]]),
        }
        output = poa(
            scene,
            map_tokens=maps,
            visual_xy=visual_xy,
            command=torch.tensor([[0.0, 0.0, 1.0]]),
            binding_supervision=supervision,
        )

        self.assertFalse(output.valid_evidence_mask[..., 1].any())
        for component in output.binding_target_components.values():
            self.assertTrue(torch.isfinite(component).all())
            self.assertEqual(component[..., 1].count_nonzero().item(), 0)
        torch.testing.assert_close(
            output.binding_targets[..., -1],
            torch.ones(1, 1, self.horizon),
        )


if __name__ == "__main__":
    unittest.main()
