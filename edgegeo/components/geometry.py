"""Edge-aligned depth evidence for a residual on local ghost features."""

import math

import torch


FEATURE_SIZE = 51  # DUNE3D's 45 point features plus six segment statistics.
SEGMENTS = 3
SOURCES = 2  # Current view and pose-aligned history, kept separate until readout.


def _camera_axes(headings):
    zeros = torch.zeros_like(headings)
    right = torch.stack((headings.cos(), zeros, -headings.sin()), dim=-1)
    forward = torch.stack((-headings.sin(), zeros, -headings.cos()), dim=-1)
    return right, forward


class DepthFrame:
    """Metric axial depth and lifted points in the Habitat world frame."""

    @torch.no_grad()
    def __init__(self, depth, position, heading, sensor_position, hfov,
                 min_depth, max_depth, normalized, stride=4):
        depth = depth.detach().float()
        if normalized:
            depth = depth * (max_depth - min_depth) + min_depth
        self.depth = depth.masked_fill(
            ~torch.isfinite(depth) | (depth <= min_depth) | (depth >= max_depth),
            float('nan'),
        )
        views, self.height, self.width = depth.shape
        self.focal = self.width * 0.5 / math.tan(math.radians(hfov) * 0.5)
        self.cx = (self.width - 1) * 0.5
        self.cy = (self.height - 1) * 0.5
        headings = torch.arange(views, device=depth.device) * (2 * math.pi / views)
        self.right, self.forward = _camera_axes(headings + heading)
        agent_right, agent_forward = _camera_axes(depth.new_tensor(heading))
        sx, sy, sz = sensor_position
        self.origin = (depth.new_tensor(position) + sx * agent_right - sz * agent_forward
                       + depth.new_tensor([0, sy, 0]))

        rows = torch.arange(stride // 2, self.height, stride, device=depth.device)
        cols = torch.arange(stride // 2, self.width, stride, device=depth.device)
        axial = self.depth[:, rows][:, :, cols]
        x = (cols[None, None, :] - self.cx) * axial / self.focal
        y = (self.cy - rows[None, :, None]) * axial / self.focal
        world = (self.origin + x[..., None] * self.right[:, None, None, :]
                 + axial[..., None] * self.forward[:, None, None, :])
        world[..., 1] += y
        finite = torch.isfinite(axial)
        self.points = world[finite]
        self.point_views = torch.arange(views, device=depth.device)[:, None, None].expand_as(axial)[finite]

    def visibility(self, points, tolerance=0.06, view=None, return_fov=False):
        """Test whether a sample is observed up to the first measured surface."""
        relative = points - self.origin
        right, forward, depth = self.right, self.forward, self.depth
        if view is not None:
            right, forward, depth = right[view:view + 1], forward[view:view + 1], depth[view:view + 1]
        axial = relative @ forward.T
        positive = axial > 0.05
        safe = axial.clamp_min(0.05)
        u = (relative @ right.T) * self.focal / safe + self.cx
        v = -relative[:, 1, None] * self.focal / safe + self.cy
        u, v = u.round().long(), v.round().long()
        in_view = (positive & (u >= 0) & (u < self.width)
                   & (v >= 0) & (v < self.height))
        indices = torch.arange(depth.size(0), device=points.device)
        measured = depth[indices, v.clamp(0, self.height - 1), u.clamp(0, self.width - 1)]
        visible = (in_view & (axial <= measured + tolerance)).any(dim=-1)
        return (visible, in_view.any(dim=-1)) if return_fov else visible


@torch.no_grad()
def _sample_segments(start, end, current, history, half_extents, max_points, corridor_only):
    origin = current.points.new_tensor(start)
    delta = current.points.new_tensor(end) - origin
    delta[1] = 0
    length = delta.norm()
    if length <= 0.05:
        return []

    heading = delta / length
    right = torch.stack((-heading[2], heading[1], heading[0]))
    half_width, half_height = half_extents[1:]
    corridor_width = half_width + 0.35
    segment = torch.arange(SEGMENTS, device=origin.device, dtype=origin.dtype)
    center = (segment + 0.5) * length / SEGMENTS
    ray_along = (segment[:, None] + origin.new_tensor([0.2, 0.5, 0.8])) * length / SEGMENTS
    ray_lateral = origin.new_tensor([-1., 0., 1.]) * half_width
    samples = (origin + ray_along[:, :, None, None] * heading
               + ray_lateral[None, None, :, None] * right)
    samples[..., 1] += half_height
    samples = samples.reshape(-1, 3)

    selected = []
    for source, frames in enumerate(((current,), history)):
        if not frames:
            continue
        point_sets, visible_samples = [], []
        for frame in frames:
            if corridor_only is None:
                point_sets.append(frame.points)
                visible_samples.append(frame.visibility(samples))
            else:
                view = int((frame.forward @ heading).argmax())
                point_sets.append(frame.points[frame.point_views == view])
                visible_samples.append(frame.visibility(samples, view=view))
        seen = torch.stack(visible_samples).any(0)
        points = torch.cat(point_sets)
        coverage = seen.reshape(SEGMENTS, -1).float().mean(-1)
        points = points - origin
        along, lateral = points @ heading, points @ right
        vertical = points[:, 1] - half_height
        # Filter floor and overhead returns before the optional lateral crop.
        eligible = ((along >= 0) & (along <= length)
                    & (points[:, 1] > 0.08) & (vertical <= half_height + 0.05))
        if corridor_only is not False:
            eligible &= lateral.abs() <= corridor_width
        distance_bin = (along / length * SEGMENTS).long().clamp(0, SEGMENTS - 1)
        for index in range(SEGMENTS):
            keep = eligible & (distance_bin == index)
            relative = torch.stack((along[keep] - center[index], lateral[keep], vertical[keep]), -1)
            count = relative.size(0)
            if count:
                box_distance = (relative.abs() - half_extents).clamp_min(0).norm(dim=-1)
                relative = relative[box_distance.topk(min(count, max_points), largest=False).indices]
            outside = (relative[:, 1].abs() > corridor_width).sum()
            selected.append((source, index, relative, count, coverage[index], length, outside))
    return selected


def describe_edge(start, end, current, history, dune, max_points=32, corridor_only=None, counts=None):
    """Encode three ordered strips around the straight current-to-ghost edge."""
    tokens = current.points.new_zeros(SOURCES, SEGMENTS, FEATURE_SIZE)
    valid = torch.zeros(SOURCES, SEGMENTS, dtype=torch.bool, device=tokens.device)
    sampled = _sample_segments(start, end, current, history, dune.half_extents, max_points, corridor_only)
    for source, index, points, count, coverage, length, outside in sampled:
        tokens[source, index, 48] = coverage
        tokens[source, index, 49] = length / 3.0
        tokens[source, index, 50] = float(source)
        valid[source, index] = count > 0 or coverage > 0
        if count:
            if counts is not None:
                counts['outside_samples'] += outside
                counts['sampled_points'] += len(points)
            result = dune(points)
            tokens[source, index, :45] = result['features'].mean(0)
            tokens[source, index, 45] = result['distance'].min()
            tokens[source, index, 46] = result['distance'].mean()
            tokens[source, index, 47] = math.log1p(min(count, 256)) / math.log(257)
    return tokens, valid


def describe_single_corridor(start, end, current, history, dune, max_points=32,
                             corridor_only=None, counts=None, with_position=False, fov_prefix=False, point_bank=None, bank_arm=None):
    """Use one token for one current-view swept corridor."""
    if history or corridor_only is not True:
        raise ValueError("The single-corridor audit requires current-view corridor sampling.")
    tokens = current.points.new_zeros(SOURCES, SEGMENTS, FEATURE_SIZE + (5 if with_position else 0))
    valid = torch.zeros((SOURCES, SEGMENTS), device=tokens.device, dtype=torch.bool)
    origin = current.points.new_tensor(start)
    delta = current.points.new_tensor(end) - origin
    delta[1] = 0
    length = delta.norm()
    if point_bank is not None:
        from .ige import evidence, MAX_POINTS, POINT_DIM
        point_bank.append(current.points.new_zeros(MAX_POINTS, POINT_DIM + 1))
    if length <= .05:
        return tokens, valid

    direction = delta / length
    right = torch.stack((-direction[2], direction[1], direction[0]))
    half_width, half_height = dune.half_extents[1:]
    corridor = half_width + .35
    stations = torch.linspace(.08, .92, 9, device=origin.device, dtype=origin.dtype) * length
    lanes = origin.new_tensor([-1., 0., 1.]) * half_width
    rays = (origin + stations[:, None, None] * direction + lanes[None, :, None] * right).reshape(-1, 3)
    rays[:, 1] += half_height

    view = int((current.forward @ direction).argmax())
    in_view = None
    if fov_prefix:
        visible, in_view = current.visibility(rays, view=view, return_fov=True)
    else:
        visible = current.visibility(rays, view=view)
    coverage = visible.float().mean()
    points = current.points[current.point_views == view] - origin
    along, lateral = points @ direction, points @ right
    height = points[:, 1] - half_height
    keep = ((along >= 0) & (along <= length) & (points[:, 1] > .08)
            & (height <= half_height + .05) & (lateral.abs() <= corridor))
    along = along[keep]
    centers = (along / .25).round().mul(.25).clamp_min(0)
    relative = torch.stack((along - torch.minimum(centers, length), lateral[keep], height[keep]), dim=-1)
    count = len(relative)
    tokens[0, 0, 48] = coverage
    tokens[0, 0, 49] = length / 3.
    valid[0, 0] = count > 0 or coverage > 0
    if count:
        nearest = (relative.abs() - dune.half_extents).clamp_min(0).norm(dim=-1)
        chosen = nearest.topk(min(count, max_points * SEGMENTS), largest=False).indices
        picked = relative[chosen]
        encoded = dune(picked)
        if point_bank is not None:
            point_bank[-1] = evidence(bank_arm, encoded["features"], chosen, along, lateral[keep],
                                      length, corridor, direction, current, visible)
        tokens[0, 0, :45] = encoded["features"].mean(0)
        tokens[0, 0, 45] = encoded["distance"].min()
        tokens[0, 0, 46] = encoded["distance"].mean()
        tokens[0, 0, 47] = math.log1p(min(count, 256)) / math.log(257)
        if counts is not None:
            counts["outside_samples"] += (picked[:, 1].abs() > corridor).sum()
            counts["sampled_points"] += len(picked)
    if with_position:
        from .lg1 import position_features
        tokens[0, 0, FEATURE_SIZE:] = position_features(
            along, lateral[keep], nearest if count else along, length, corridor, visible, in_view)
    return tokens, valid
