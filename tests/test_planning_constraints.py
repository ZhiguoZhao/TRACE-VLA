"""Focused tests for shared training/inference planning constraints.

Adapted from the Apache-2.0 OpenDriveVLA research implementation.
"""

import math
import unittest

import torch

from tracevla.adaptive_planning import KinematicConstraints
from tracevla.planning_constraints import (
    candidate_agent_footprint_clearances,
    ego_size_from_state,
    ego_speed_from_state,
    footprint_collision_events,
    kinematic_violation_penalty,
    project_command_route_to_drivable,
)


class FootprintCollisionTest(unittest.TestCase):
    @staticmethod
    def _scene(agent_xy, agent_heading, margin):
        candidates = torch.tensor([[[[0.0, 0.0]]]])
        agents = torch.tensor([[[agent_xy]]], dtype=torch.float32)
        headings = torch.tensor([[[agent_heading]]], dtype=torch.float32)
        agent_size = torch.tensor([[[[4.0, 2.0]]]])
        ego_size = torch.tensor([[4.0, 2.0]])
        return footprint_collision_events(
            candidates,
            agents,
            headings,
            agent_size,
            ego_size,
            clearance_margin=margin,
        )

    def test_physical_footprints_collide_beyond_two_meter_center_distance(self):
        collision, clearance, penalty = self._scene(
            [0.0, 3.5], math.pi / 2.0, 0.0
        )
        self.assertTrue(collision.item())
        self.assertEqual(clearance.item(), 0.0)
        self.assertEqual(penalty.item(), 1.0)

    def test_yaw_changes_oriented_footprint_collision(self):
        longitudinal, _, _ = self._scene([2.6, 0.0], 0.0, 0.0)
        lateral, clearance, _ = self._scene(
            [2.6, 0.0], math.pi / 2.0, 0.0
        )
        self.assertTrue(longitudinal.item())
        self.assertFalse(lateral.item())
        self.assertAlmostEqual(clearance.item(), 0.6, places=5)

    def test_clearance_is_extra_margin_outside_footprints(self):
        safe, clearance, _ = self._scene(
            [0.0, 5.0], math.pi / 2.0, 0.5
        )
        guarded, _, penalty = self._scene(
            [0.0, 5.0], math.pi / 2.0, 1.5
        )
        self.assertAlmostEqual(clearance.item(), 1.0, places=5)
        self.assertFalse(safe.item())
        self.assertTrue(guarded.item())
        self.assertAlmostEqual(penalty.item(), 1.0 / 3.0, places=5)

    def test_nonfinite_agent_geometry_is_ignored(self):
        collision, clearance, penalty = self._scene(
            [float("nan"), 0.0], 0.0, 2.0
        )
        self.assertFalse(collision.item())
        self.assertTrue(torch.isinf(clearance).item())
        self.assertEqual(penalty.item(), 0.0)

    def test_batched_candidates_and_agents_broadcast(self):
        batch_size, candidates, horizon, agents = 2, 3, 4, 5
        collision, clearance, penalty = footprint_collision_events(
            torch.randn(batch_size, candidates, horizon, 2),
            torch.randn(batch_size, horizon, agents, 2),
            torch.randn(batch_size, horizon, agents),
            torch.rand(batch_size, horizon, agents, 2) + 0.5,
            torch.tensor([[4.0, 2.0], [4.5, 1.8]]),
            clearance_margin=2.0,
        )
        self.assertEqual(collision.shape, (batch_size, candidates, horizon))
        self.assertEqual(clearance.shape, collision.shape)
        self.assertEqual(penalty.shape, (batch_size, candidates))
        self.assertTrue(torch.isfinite(penalty).all())

    def test_collision_entity_uses_footprint_not_nearest_center(self):
        candidates = torch.tensor([[[[0.0, 0.0]]]])
        agents = torch.tensor([[[[0.0, 6.0], [5.0, 0.0]]]])
        headings = torch.tensor([[[math.pi / 2.0, 0.0]]])
        sizes = torch.tensor([[[[12.0, 2.0], [0.5, 0.5]]]])
        clearances, valid = candidate_agent_footprint_clearances(
            candidates,
            agents,
            headings,
            sizes,
            torch.tensor([[4.0, 2.0]]),
        )
        self.assertTrue(valid.all())
        self.assertEqual(int(clearances.argmin(dim=-1).item()), 0)
        self.assertEqual(clearances[..., 0].item(), 0.0)
        self.assertGreater(clearances[..., 1].item(), 0.0)


class KinematicConsistencyTest(unittest.TestCase):
    def test_measured_speed_avoids_false_standing_start_penalty(self):
        trajectory = torch.tensor(
            [[[[0.0, 2.0], [0.0, 4.0], [0.0, 6.0]]]]
        )
        matched = kinematic_violation_penalty(trajectory, ego_speed=4.0)
        from_rest = kinematic_violation_penalty(trajectory, ego_speed=0.0)
        self.assertEqual(matched.item(), 0.0)
        self.assertGreater(from_rest.item(), 0.0)

    def test_tensor_and_adaptive_decoder_use_identical_curvature_formula(self):
        trajectory = [(0.0, 1.0), (0.0, 2.0), (1.0, 2.0)]
        tensor_penalty = kinematic_violation_penalty(
            torch.tensor([[trajectory]]), ego_speed=2.0
        )
        decoder_penalty = KinematicConstraints().trajectory_penalty(
            trajectory, ego_speed=2.0
        )
        self.assertAlmostEqual(tensor_penalty.item(), 0.2, places=6)
        self.assertAlmostEqual(decoder_penalty, tensor_penalty.item(), places=6)

    def test_lcf_state_supplies_speed_and_physical_ego_size(self):
        state = torch.tensor(
            [[3.0, 4.0, 0.0, 0.0, 0.0, 4.5, 1.9, 5.0, 0.0]]
        )
        reference = torch.zeros(1)
        speed = ego_speed_from_state(
            state, batch_size=1, reference=reference
        )
        size = ego_size_from_state(
            state, batch_size=1, reference=reference
        )
        torch.testing.assert_close(speed, torch.tensor([5.0]))
        torch.testing.assert_close(size, torch.tensor([[4.5, 1.9]]))


class CommandRouteProjectionTest(unittest.TestCase):
    def test_projection_follows_connected_road_instead_of_cutting_u_turn(self):
        drivable = torch.zeros(7, 7, dtype=torch.bool)
        drivable[1:6, 1] = True
        drivable[5, 1:6] = True
        drivable[1:6, 5] = True
        route = project_command_route_to_drivable(
            torch.tensor([[[5.5, 1.5], [5.5, 2.5]]]),
            drivable,
            torch.tensor([0.0, 0.0, 0.0, 7.0, 7.0, 1.0]),
        )[0]
        route = route[torch.isfinite(route).all(dim=-1)]
        cells = torch.floor(route).long()
        self.assertTrue(drivable[cells[:, 1], cells[:, 0]].all())
        steps = (cells[1:] - cells[:-1]).abs().sum(dim=-1)
        self.assertTrue((steps == 1).all())
        self.assertGreater(len(route), 7)


if __name__ == "__main__":
    unittest.main()
