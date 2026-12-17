"""Shared geometric and kinematic constraints for TRACE-VLA planning.

Adapted from the Apache-2.0 OpenDriveVLA research implementation and reduced
to the constraints required by the released method core.

All planar values use the method's UniAD numeric frame: ``(right, forward)``.
Box sizes are always ordered as ``(length, width)`` and headings are radians
from the positive right axis.
"""

import math
from collections import deque
from typing import Optional, Tuple

import torch


DEFAULT_EGO_LENGTH = 4.084
DEFAULT_EGO_WIDTH = 1.730


def aggregate_constraint_penalty(*penalties: torch.Tensor) -> torch.Tensor:
    """Return ``pi_con`` as the maximum normalized constraint penalty."""

    if not penalties:
        raise ValueError("at least one constraint penalty is required")
    tensors = [torch.as_tensor(value) for value in penalties]
    shape = tensors[0].shape
    if any(value.shape != shape for value in tensors):
        raise ValueError("all constraint penalties must have the same shape")
    if any(not bool(torch.isfinite(value).all().item()) for value in tensors):
        raise ValueError("constraint penalties must be finite")
    if any(bool(((value < 0.0) | (value > 1.0)).any().item()) for value in tensors):
        raise ValueError("constraint penalties must lie in [0, 1]")
    return torch.stack(tensors, dim=0).amax(dim=0)


def _batch_rows(value, batch_size: int, reference: torch.Tensor) -> Optional[torch.Tensor]:
    if value is None:
        return None
    rows = torch.as_tensor(value, device=reference.device, dtype=reference.dtype)
    while rows.dim() > 2 and rows.shape[0] == 1:
        rows = rows.squeeze(0)
    if rows.dim() == 1:
        rows = rows.unsqueeze(0)
    if rows.dim() != 2:
        return None
    if rows.shape[0] == 1 and batch_size > 1:
        rows = rows.expand(batch_size, -1)
    if rows.shape[0] != batch_size:
        return None
    return rows


def ego_speed_from_state(
    ego_state,
    *,
    can_bus=None,
    batch_size: int,
    reference: torch.Tensor,
) -> torch.Tensor:
    """Return planar ego speed, preferring the cache's LCF velocity pair."""

    state = _batch_rows(ego_state, batch_size, reference)
    if state is not None and state.shape[1] >= 2:
        speed = torch.linalg.norm(state[:, :2], dim=-1)
        return torch.where(torch.isfinite(speed), speed, torch.zeros_like(speed))
    metadata = _batch_rows(can_bus, batch_size, reference)
    if metadata is not None and metadata.shape[1] >= 15:
        speed = torch.linalg.norm(metadata[:, 13:15], dim=-1)
        return torch.where(torch.isfinite(speed), speed, torch.zeros_like(speed))
    return reference.new_zeros(batch_size)


def ego_size_from_state(
    ego_state,
    *,
    batch_size: int,
    reference: torch.Tensor,
) -> torch.Tensor:
    """Return ego ``(length, width)`` with nuScenes defaults as fallback."""

    default = reference.new_tensor(
        [DEFAULT_EGO_LENGTH, DEFAULT_EGO_WIDTH]
    ).expand(batch_size, -1)
    state = _batch_rows(ego_state, batch_size, reference)
    if state is None or state.shape[1] < 7:
        return default
    size = state[:, 5:7]
    valid = torch.isfinite(size).all(dim=-1) & (size > 0).all(dim=-1)
    return torch.where(valid[:, None], size, default)


def project_command_route_to_drivable(
    nominal_route: torch.Tensor,
    drivable,
    pc_range,
) -> torch.Tensor:
    """Project a command prior onto the predicted drivable map.

    This constructs the deployment-time map/navigation route from only the
    learned command prior and predicted map geometry.  No future ego labels or
    ground-truth lane masks are accepted.
    """

    route = torch.as_tensor(nominal_route)
    if route.dim() != 3 or route.shape[-1] != 2:
        raise ValueError("nominal_route must be (B,T,2)")
    if not bool(torch.isfinite(route).all().item()):
        raise ValueError("nominal command route contains non-finite coordinates")
    masks = torch.as_tensor(drivable, device=route.device).bool()
    while masks.dim() > 3 and masks.shape[0] == 1:
        masks = masks.squeeze(0)
    if masks.dim() == 2:
        masks = masks.unsqueeze(0).expand(route.shape[0], -1, -1)
    elif masks.dim() == 3 and masks.shape[0] == 1 and route.shape[0] > 1:
        masks = masks.expand(route.shape[0], -1, -1)
    if masks.dim() != 3 or masks.shape[0] != route.shape[0]:
        raise ValueError("predicted drivable mask must be (H,W) or (B,H,W)")

    bounds = torch.as_tensor(
        pc_range, device=route.device, dtype=route.dtype
    )
    while bounds.dim() > 2 and bounds.shape[0] == 1:
        bounds = bounds.squeeze(0)
    if bounds.dim() == 1:
        bounds = bounds.unsqueeze(0).expand(route.shape[0], -1)
    elif bounds.dim() == 2 and bounds.shape[0] == 1 and route.shape[0] > 1:
        bounds = bounds.expand(route.shape[0], -1)
    if bounds.dim() != 2 or bounds.shape[0] != route.shape[0] or bounds.shape[1] < 5:
        raise ValueError("map pc_range must provide batched x/y bounds")

    projected = []
    for batch_index in range(route.shape[0]):
        mask = masks[batch_index]
        current_bounds = bounds[batch_index]
        valid_bounds = (
            bool(torch.isfinite(current_bounds[:5]).all().item())
            and bool((current_bounds[3:5] > current_bounds[:2]).all().item())
        )
        indices = mask.nonzero(as_tuple=False)
        if not valid_bounds or indices.numel() == 0:
            raise ValueError("predicted drivable map has no valid route support")
        height, width = mask.shape
        row, col = indices[:, 0], indices[:, 1]
        x = current_bounds[0] + (
            col.to(route.dtype) + 0.5
        ) / float(width) * (current_bounds[3] - current_bounds[0])
        y = current_bounds[1] + (
            row.to(route.dtype) + 0.5
        ) / float(height) * (current_bounds[4] - current_bounds[1])
        all_cell_centers = torch.stack([x, y], dim=-1)

        # A per-waypoint nearest-cell projection can jump onto a disconnected
        # road island.  A navigation route must remain on the drivable
        # component reachable from the current ego pose.  Seed that component
        # with the drivable cell closest to (0, 0) in the current LIDAR frame,
        # then flood it with 4-neighbour connectivity.
        seed_position = int(
            all_cell_centers.square().sum(dim=-1).argmin().item()
        )
        seed_row = int(row[seed_position].item())
        seed_col = int(col[seed_position].item())
        host_mask = mask.detach().to(device="cpu", dtype=torch.bool)
        visited = torch.zeros_like(host_mask)
        visited[seed_row, seed_col] = True
        frontier = deque([(seed_row, seed_col)])
        while frontier:
            current_row, current_col = frontier.popleft()
            for row_delta, col_delta in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                next_row = current_row + row_delta
                next_col = current_col + col_delta
                if not (0 <= next_row < height and 0 <= next_col < width):
                    continue
                if host_mask[next_row, next_col] and not visited[next_row, next_col]:
                    visited[next_row, next_col] = True
                    frontier.append((next_row, next_col))
        component_indices = visited.nonzero(as_tuple=False).to(route.device)
        component_row, component_col = (
            component_indices[:, 0], component_indices[:, 1]
        )
        component_x = current_bounds[0] + (
            component_col.to(route.dtype) + 0.5
        ) / float(width) * (current_bounds[3] - current_bounds[0])
        component_y = current_bounds[1] + (
            component_row.to(route.dtype) + 0.5
        ) / float(height) * (current_bounds[4] - current_bounds[1])
        cell_centers = torch.stack([component_x, component_y], dim=-1)
        nearest = torch.cdist(
            route[batch_index].unsqueeze(0), cell_centers.unsqueeze(0)
        )[0].argmin(dim=-1)
        target_cells = component_indices[nearest].detach().cpu()

        def shortest_path(start, goal):
            if start == goal:
                return [start]
            queue = deque([start])
            parent = {start: None}
            while queue:
                current = queue.popleft()
                for row_delta, col_delta in (
                    (-1, 0), (1, 0), (0, -1), (0, 1)
                ):
                    neighbour = (
                        current[0] + row_delta,
                        current[1] + col_delta,
                    )
                    if not (
                        0 <= neighbour[0] < height
                        and 0 <= neighbour[1] < width
                        and bool(host_mask[neighbour].item())
                        and neighbour not in parent
                    ):
                        continue
                    parent[neighbour] = current
                    if neighbour == goal:
                        path = [goal]
                        while parent[path[-1]] is not None:
                            path.append(parent[path[-1]])
                        return list(reversed(path))
                    queue.append(neighbour)
            raise ValueError("command waypoint is unreachable from the ego component")

        current_cell = (seed_row, seed_col)
        ordered_cells = [current_cell]
        for target in target_cells.tolist():
            target_cell = (int(target[0]), int(target[1]))
            segment_path = shortest_path(current_cell, target_cell)
            ordered_cells.extend(segment_path[1:])
            current_cell = target_cell
        ordered = torch.as_tensor(
            ordered_cells, device=route.device, dtype=torch.long
        )
        ordered_x = current_bounds[0] + (
            ordered[:, 1].to(route.dtype) + 0.5
        ) / float(width) * (current_bounds[3] - current_bounds[0])
        ordered_y = current_bounds[1] + (
            ordered[:, 0].to(route.dtype) + 0.5
        ) / float(height) * (current_bounds[4] - current_bounds[1])
        projected.append(torch.stack([ordered_x, ordered_y], dim=-1))

    max_length = max(value.shape[0] for value in projected)
    padded = route.new_full((route.shape[0], max_length, 2), float("nan"))
    for batch_index, value in enumerate(projected):
        padded[batch_index, :value.shape[0]] = value
    return padded


def point_to_polyline_distance(
    points: torch.Tensor,
    polyline: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Return exact Euclidean distance from arbitrary points to a polyline."""

    if points.shape[-1] != 2:
        raise ValueError("points must end in xy")
    if polyline.dim() != 2 or polyline.shape[-1] != 2 or polyline.shape[0] < 1:
        raise ValueError("polyline must have shape (R,2) with R >= 1")
    if not bool(torch.isfinite(polyline).all().item()):
        raise ValueError("polyline contains non-finite coordinates")
    if polyline.shape[0] == 1:
        return torch.linalg.norm(points - polyline[0], dim=-1)
    segment_start = polyline[:-1]
    segment = polyline[1:] - segment_start
    relative = points.unsqueeze(-2) - segment_start
    fraction = (
        (relative * segment).sum(dim=-1)
        / segment.square().sum(dim=-1).clamp_min(eps)
    ).clamp(0.0, 1.0)
    projection = segment_start + fraction.unsqueeze(-1) * segment
    return torch.linalg.norm(
        points.unsqueeze(-2) - projection, dim=-1
    ).amin(dim=-1)


def trajectory_headings(
    trajectories: torch.Tensor,
    *,
    initial_heading: float = math.pi / 2.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Infer waypoint headings while retaining heading through stopped steps."""

    if trajectories.dim() < 2 or trajectories.shape[-1] != 2:
        raise ValueError("trajectories must have shape (...,T,2)")
    if trajectories.shape[-2] == 0:
        raise ValueError("trajectories must contain at least one waypoint")
    previous = torch.zeros_like(trajectories[..., 0, :])
    heading = trajectories.new_full(trajectories.shape[:-2], initial_heading)
    values = []
    for step in range(trajectories.shape[-2]):
        current = trajectories[..., step, :]
        displacement = current - previous
        moving = torch.linalg.norm(displacement, dim=-1) > eps
        proposed = torch.atan2(displacement[..., 1], displacement[..., 0])
        heading = torch.where(moving, proposed, heading)
        values.append(heading)
        previous = current
    return torch.stack(values, dim=-1)


def kinematic_violation_penalty(
    trajectories: torch.Tensor,
    *,
    ego_speed=0.0,
    dt: float = 0.5,
    a_max: float = 4.0,
    kappa_max: float = 0.2,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute the shared acceleration-and-curvature violation fraction.

    The initial acceleration check uses the measured ego speed.  Each future
    segment contributes one acceleration check, and each moving segment after
    the first valid heading contributes one curvature check.
    """

    if trajectories.dim() < 2 or trajectories.shape[-1] != 2:
        raise ValueError("trajectories must have shape (...,T,2)")
    if trajectories.shape[-2] == 0:
        raise ValueError("trajectories must contain at least one waypoint")
    if dt <= 0 or a_max <= 0 or kappa_max <= 0:
        raise ValueError("kinematic limits and dt must be positive")
    leading_shape = trajectories.shape[:-2]
    initial_speed = torch.as_tensor(
        ego_speed, device=trajectories.device, dtype=trajectories.dtype
    )
    while initial_speed.dim() < len(leading_shape):
        initial_speed = initial_speed.unsqueeze(-1)
    try:
        initial_speed = torch.broadcast_to(initial_speed, leading_shape)
    except RuntimeError as exc:
        raise ValueError("ego_speed is not broadcastable to trajectory batches") from exc

    previous_xy = torch.zeros_like(trajectories[..., 0, :])
    previous_speed = initial_speed
    previous_heading = trajectories.new_zeros(leading_shape)
    has_heading = torch.zeros(
        leading_shape, device=trajectories.device, dtype=torch.bool
    )
    violations = trajectories.new_zeros(leading_shape)
    checks = trajectories.new_zeros(leading_shape)

    for step in range(trajectories.shape[-2]):
        current = trajectories[..., step, :]
        displacement = current - previous_xy
        distance = torch.linalg.norm(displacement, dim=-1)
        speed = distance / dt
        violations = violations + (
            torch.abs(speed - previous_speed) / dt > a_max
        ).to(trajectories.dtype)
        checks = checks + 1.0

        moving = distance > eps
        heading = torch.atan2(displacement[..., 1], displacement[..., 0])
        heading_delta = torch.atan2(
            torch.sin(heading - previous_heading),
            torch.cos(heading - previous_heading),
        )
        curvature_check = moving & has_heading
        curvature = torch.abs(heading_delta) / distance.clamp_min(eps)
        violations = violations + (
            curvature_check & (curvature > kappa_max)
        ).to(trajectories.dtype)
        checks = checks + curvature_check.to(trajectories.dtype)

        previous_heading = torch.where(moving, heading, previous_heading)
        has_heading = has_heading | moving
        previous_xy = current
        previous_speed = speed
    return (violations / checks.clamp_min(1.0)).clamp(0.0, 1.0)


def _oriented_box_corners(
    center: torch.Tensor,
    heading: torch.Tensor,
    size: torch.Tensor,
) -> torch.Tensor:
    longitudinal = torch.stack([torch.cos(heading), torch.sin(heading)], dim=-1)
    lateral = torch.stack([-torch.sin(heading), torch.cos(heading)], dim=-1)
    half_length = size[..., 0:1] * 0.5
    half_width = size[..., 1:2] * 0.5
    front = longitudinal * half_length
    side = lateral * half_width
    return torch.stack(
        [center + front + side, center + front - side,
         center - front - side, center - front + side],
        dim=-2,
    )


def _point_segment_distance(
    points: torch.Tensor,
    segment_start: torch.Tensor,
    segment_end: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    edge = segment_end - segment_start
    offset = points - segment_start
    scale = (offset * edge).sum(dim=-1) / edge.square().sum(dim=-1).clamp_min(eps)
    projection = segment_start + scale.clamp(0.0, 1.0).unsqueeze(-1) * edge
    return torch.linalg.norm(points - projection, dim=-1)


def oriented_box_clearance(
    center_a: torch.Tensor,
    heading_a: torch.Tensor,
    size_a: torch.Tensor,
    center_b: torch.Tensor,
    heading_b: torch.Tensor,
    size_b: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Exact unsigned distance between broadcast-compatible 2-D OBBs."""

    corners_a = _oriented_box_corners(center_a, heading_a, size_a)
    corners_b = _oriented_box_corners(center_b, heading_b, size_b)

    axis_a = torch.stack(
        [torch.cos(heading_a), torch.sin(heading_a)], dim=-1
    )
    side_a = torch.stack([-axis_a[..., 1], axis_a[..., 0]], dim=-1)
    axis_b = torch.stack(
        [torch.cos(heading_b), torch.sin(heading_b)], dim=-1
    )
    side_b = torch.stack([-axis_b[..., 1], axis_b[..., 0]], dim=-1)
    axis_a, side_a, axis_b, side_b = torch.broadcast_tensors(
        axis_a, side_a, axis_b, side_b
    )
    axes = torch.stack([axis_a, side_a, axis_b, side_b], dim=-2)
    delta = center_b - center_a
    radius_a = (
        torch.abs((axes * axis_a.unsqueeze(-2)).sum(dim=-1))
        * size_a[..., 0:1] * 0.5
        + torch.abs((axes * side_a.unsqueeze(-2)).sum(dim=-1))
        * size_a[..., 1:2] * 0.5
    )
    radius_b = (
        torch.abs((axes * axis_b.unsqueeze(-2)).sum(dim=-1))
        * size_b[..., 0:1] * 0.5
        + torch.abs((axes * side_b.unsqueeze(-2)).sum(dim=-1))
        * size_b[..., 1:2] * 0.5
    )
    separation = torch.abs((axes * delta.unsqueeze(-2)).sum(dim=-1)) - radius_a - radius_b
    overlap = (separation <= eps).all(dim=-1)

    next_a = corners_a.roll(shifts=-1, dims=-2)
    next_b = corners_b.roll(shifts=-1, dims=-2)
    distance_a_to_b = _point_segment_distance(
        corners_a.unsqueeze(-2),
        corners_b.unsqueeze(-3),
        next_b.unsqueeze(-3),
        eps,
    )
    distance_b_to_a = _point_segment_distance(
        corners_b.unsqueeze(-2),
        corners_a.unsqueeze(-3),
        next_a.unsqueeze(-3),
        eps,
    )
    boundary_distance = torch.minimum(
        distance_a_to_b.amin(dim=(-2, -1)),
        distance_b_to_a.amin(dim=(-2, -1)),
    )
    return torch.where(overlap, torch.zeros_like(boundary_distance), boundary_distance)


def candidate_agent_footprint_clearances(
    candidates: torch.Tensor,
    agent_xy: torch.Tensor,
    agent_heading: torch.Tensor,
    agent_size: torch.Tensor,
    ego_size: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return per-agent oriented-footprint clearances and validity.

    Shapes are ``(B,K,T,A)`` so callers that need a grounded collision entity
    can retain the identity of the footprint that actually triggered an event.
    """

    if candidates.dim() != 4 or candidates.shape[-1] != 2:
        raise ValueError("candidates must be (B,K,T,2)")
    batch_size, _, horizon, _ = candidates.shape
    if agent_xy.dim() != 4 or agent_xy.shape[:2] != (batch_size, horizon):
        raise ValueError("agent_xy must be (B,T,A,2)")
    if agent_xy.shape[-1] != 2:
        raise ValueError("agent_xy must end in xy")
    if agent_heading.shape != agent_xy.shape[:-1]:
        raise ValueError("agent_heading must be (B,T,A)")
    if agent_size.shape != agent_xy.shape:
        raise ValueError("agent_size must be (B,T,A,2)")
    if ego_size.shape != (batch_size, 2):
        raise ValueError("ego_size must be (B,2)")
    if agent_xy.shape[2] == 0:
        clearance = candidates.new_full(
            (*candidates.shape[:3], 0), float("inf")
        )
        return clearance, torch.zeros_like(clearance, dtype=torch.bool)

    valid_agent = (
        torch.isfinite(agent_xy).all(dim=-1)
        & torch.isfinite(agent_heading)
        & torch.isfinite(agent_size).all(dim=-1)
        & (agent_size > 0).all(dim=-1)
    )
    safe_xy = torch.where(valid_agent[..., None], agent_xy, torch.zeros_like(agent_xy))
    safe_heading = torch.where(valid_agent, agent_heading, torch.zeros_like(agent_heading))
    safe_size = torch.where(valid_agent[..., None], agent_size, torch.ones_like(agent_size))
    ego_heading = trajectory_headings(candidates)

    clearance = oriented_box_clearance(
        candidates.unsqueeze(-2),
        ego_heading.unsqueeze(-1),
        ego_size[:, None, None, None, :],
        safe_xy.unsqueeze(1),
        safe_heading.unsqueeze(1),
        safe_size.unsqueeze(1),
    )
    valid_pairs = valid_agent.unsqueeze(1).expand_as(clearance)
    clearance = clearance.masked_fill(~valid_pairs, float("inf"))
    return clearance, valid_pairs


def candidate_agent_footprint_clearance(
    candidates: torch.Tensor,
    agent_xy: torch.Tensor,
    agent_heading: torch.Tensor,
    agent_size: torch.Tensor,
    ego_size: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return closest oriented-footprint clearance for every candidate step."""

    clearance, valid_pairs = candidate_agent_footprint_clearances(
        candidates, agent_xy, agent_heading, agent_size, ego_size
    )
    if clearance.shape[-1] == 0:
        closest = candidates.new_full(candidates.shape[:3], float("inf"))
        return closest, torch.zeros_like(closest, dtype=torch.bool)
    closest = clearance.amin(dim=-1)
    has_agent = valid_pairs.any(dim=-1)
    return closest, has_agent


def footprint_collision_events(
    candidates: torch.Tensor,
    agent_xy: torch.Tensor,
    agent_heading: torch.Tensor,
    agent_size: torch.Tensor,
    ego_size: torch.Tensor,
    *,
    clearance_margin: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return collision events, clearances, and candidate-level penalties.

    ``clearance_margin`` is additional free space outside both physical
    footprints.  It is not a center-distance threshold.
    """

    if clearance_margin < 0:
        raise ValueError("clearance_margin must be non-negative")
    closest, has_agent = candidate_agent_footprint_clearance(
        candidates, agent_xy, agent_heading, agent_size, ego_size
    )
    collision = has_agent & (closest <= clearance_margin)
    if clearance_margin > 0:
        step_penalty = torch.where(
            has_agent,
            ((clearance_margin - closest) / clearance_margin).clamp(0.0, 1.0),
            torch.zeros_like(closest),
        )
    else:
        step_penalty = collision.to(closest.dtype)
    return collision, closest, step_penalty.amax(dim=-1)
