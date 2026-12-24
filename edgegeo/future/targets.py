"""Offline supervision builders. Never import this module in the planner."""
from collections import deque
import math
from typing import Dict, NamedTuple

import torch

from ..components.geometry import describe_single_corridor
from .model import CandidateKey, Spec


class Evidence(NamedTuple):
    value: torch.Tensor
    known: torch.Tensor


class Label(NamedTuple):
    key: CandidateKey
    spec: Spec
    fields: Dict[str, Evidence]


def _field(value, known=True):
    x = torch.as_tensor(value, dtype=torch.float32).detach().flatten()
    mask = torch.as_tensor(known, dtype=torch.bool, device=x.device).flatten()
    return Evidence(x.clone(), mask.expand_as(x).clone())


def _label(spec, arm, key, **fields):
    if spec.arm != arm:
        raise ValueError("Wrong target builder for " + spec.arm)
    return Label(key, spec, fields)


@torch.no_grad()
def dune_target(spec, key, next_frame, landing, next_endpoint, dune):
    """P1: frozen point representation of the *next* executed corridor, at t+1."""
    token, valid = describe_single_corridor(landing, next_endpoint, next_frame, (),
                                             dune, corridor_only=True)
    observed = valid[0, 0] & (token[0, 0, 47] > 0)
    return _label(spec, "P1", key, dune=_field(token[0, 0, :45], observed))


def _axes(start, end):
    origin = torch.as_tensor(end, dtype=torch.float32).detach()
    forward = origin - torch.as_tensor(start, dtype=torch.float32, device=origin.device)
    if forward.shape != (3,) or not torch.isfinite(forward).all():
        raise ValueError("Expected finite Habitat XYZ positions")
    forward[1] = 0
    if forward.norm() < 1e-5:
        raise ValueError("A candidate must have a horizontal direction")
    forward = forward / forward.norm()
    right = torch.stack((-forward[2], forward[1], forward[0]))
    return origin, right, forward


@torch.no_grad()
def depth_grid(spec, start, end, future_frames, body_height=1.5, *, landing=None):
    """P2 proxy on a level floor. +row forward from endpoint, +column right.

    A measured body-height return wins over free rays. Missing depth never
    proves free space. This is observed occupancy, not a robot navmesh.
    """
    origin, right, forward = _axes(start, end)
    if not math.isfinite(body_height) or body_height <= .08:
        raise ValueError("Invalid body height")
    device = origin.device
    r = torch.arange(spec.rows, device=device)
    c = torch.arange(spec.cols, device=device) - spec.cols // 2
    centers = origin + spec.cell_m * (r[:, None, None]*forward + c[None, :, None]*right)
    probes = centers.reshape(-1, 1, 3).repeat(1, 3, 1)
    probes[..., 1] += origin.new_tensor([.2, .5, .8]) * body_height
    grid = torch.full((spec.rows, spec.cols), -1, device=device, dtype=torch.long)
    for frame in future_frames:
        free = frame.visibility(probes.reshape(-1, 3).to(frame.points), tolerance=0.)
        free = free.reshape(-1, 3).all(-1).view_as(grid).to(device)
        grid[free & (grid < 0)] = 0
        delta = frame.points - origin.to(frame.points)
        delta = delta[(delta[:, 1] > .08) & (delta[:, 1] <= body_height)]
        row = ((delta @ forward.to(delta)) / spec.cell_m).round().long()
        col = ((delta @ right.to(delta)) / spec.cell_m).round().long() + spec.cols // 2
        keep = (row >= 0) & (row < spec.rows) & (col >= 0) & (col < spec.cols)
        grid[row[keep].to(device), col[keep].to(device)] = 1
    # A level camera cannot see the cell under itself. Only a measured
    # landing inside that cell can establish free space there without rays.
    if landing is not None:
        actual = torch.as_tensor(landing, dtype=origin.dtype, device=device)
        if actual.shape != (3,) or not torch.isfinite(actual).all():
            raise ValueError("Expected measured XYZ landing")
        if (actual - origin).norm() < spec.cell_m / 2:
            center = spec.cols // 2
            if grid[0, center] < 0:
                grid[0, center] = 0
    return grid


def _reaches_far(passable):
    h, w = len(passable), len(passable[0])
    queue = deque([(0, w // 2)])
    seen = set()
    while queue:
        r, c = queue.popleft()
        if not (0 <= r < h and 0 <= c < w) or (r, c) in seen or not passable[r][c]:
            continue
        if r == h - 1:
            return True
        seen.add((r, c))
        queue.extend(((r-1, c), (r+1, c), (r, c-1), (r, c+1)))
    return False


def occupancy_target(spec, key, grid):
    """P2: -1 unknown, 0 free, 1 occupied. Mask ambiguous connectivity."""
    grid = torch.as_tensor(grid).detach().cpu()
    if grid.shape != (spec.rows, spec.cols) or not ((grid == -1) | (grid == 0) | (grid == 1)).all():
        raise ValueError("Expected a ternary grid with the configured dimensions")
    certain = _reaches_far((grid == 0).tolist())
    possible = _reaches_far((grid != 1).tolist())
    return _label(spec, "P2", key, occupied=_field(grid == 1, grid != -1),
                  connected=_field(certain, certain == possible))


@torch.no_grad()
def path_target(spec, key, start, end, suffix, *, matched, tolerance_m=.25):
    """P3: sample a verified reference suffix by 3D arc length in edge axes.

    The caller must establish route order and candidate identity. Proximity
    alone is insufficient at a loop. No labels past the last reference point.
    """
    if type(matched) is not bool or not math.isfinite(tolerance_m) or tolerance_m < 0:
        raise ValueError("Explicit route match and non-negative tolerance required")
    if not matched:
        return _label(spec, "P3", key)
    origin, right, forward = _axes(start, end)
    points = torch.as_tensor(suffix, device=origin.device, dtype=origin.dtype)
    if points.ndim != 2 or points.size(1) != 3 or not points.numel() or not torch.isfinite(points).all():
        raise ValueError("Expected a finite XYZ suffix beginning at the matched endpoint")
    if (points[0] - origin).norm() > tolerance_m:
        raise ValueError("Reference does not begin at this candidate")
    lengths = (points[1:] - points[:-1]).norm(dim=1)
    keep = lengths > 1e-6
    if not keep.any():
        return _label(spec, "P3", key)
    lo, hi, lengths = points[:-1][keep], points[1:][keep], lengths[keep]
    arc = lengths.cumsum(0)
    s = torch.arange(1, spec.steps+1, device=origin.device, dtype=origin.dtype) * spec.stride_m
    idx = torch.searchsorted(arc, s).clamp_max(arc.numel()-1)
    fraction = ((s - (arc[idx] - lengths[idx])) / lengths[idx]).clamp(0, 1)
    xyz = lo[idx] + fraction[:, None] * (hi[idx] - lo[idx]) - origin
    path = torch.stack((xyz @ right, xyz @ forward, xyz[:, 1]), dim=1)
    valid = (s <= arc[-1] + 1e-6)[:, None].expand_as(path)
    return _label(spec, "P3", key, path=_field(path, valid))


def semantic_target(spec, key, observations, room=None):
    """P4: named landmark bools. Omitted classes lack evidence, never negatives."""
    if set(observations).difference(spec.landmarks) or any(type(v) is not bool for v in observations.values()):
        raise ValueError("Expected known landmark names and explicit booleans")
    landmark = _field([observations.get(k, False) for k in spec.landmarks],
                      [k in observations for k in spec.landmarks])
    fields = {"landmark": landmark}
    if room is not None:
        fields["room"] = _field(spec.rooms.index(room))
    return _label(spec, "P4", key, **fields)


def outcome_target(spec, key, *, executed, complete, success=None,
                   remaining_m=None, recovery_m=None):
    """P5: one completed branch rollout. Missing costs carry no supervision."""
    if type(executed) is not bool or type(complete) is not bool:
        raise ValueError("Explicit execution and completion flags required")
    if not executed or not complete:
        if any(v is not None for v in (success, remaining_m, recovery_m)):
            raise ValueError("Do not label incomplete or unexecuted branches")
        return _label(spec, "P5", key)
    if type(success) is not bool:
        raise ValueError("A completed rollout needs its actual success flag")
    if (success and recovery_m is not None) or (not success and remaining_m is not None):
        raise ValueError("Remaining distance is conditional on success, recovery on failure")
    fields = {"success": _field(success)}
    for name, metres in (("remaining_m", remaining_m), ("recovery_m", recovery_m)):
        if metres is not None:
            if not math.isfinite(metres) or metres < 0:
                raise ValueError("Invalid measured distance")
            fields[name] = _field(metres)
    return _label(spec, "P5", key, **fields)
