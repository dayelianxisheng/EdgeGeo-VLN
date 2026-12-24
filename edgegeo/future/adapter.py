"""Opt-in call immediately after native ETP-R1 navigation, no trainer patch."""
import torch

from ..components.geometry import FEATURE_SIZE, describe_single_corridor
from ..components.ige import MAX_POINTS, POINT_DIM, POSE
from .model import ego_offsets, predict_graph


def predict_current(branch, local_head, dune, out, kwargs, i, graph, current, frame,
                    episode, rollout, step):
    """Collect exactly the original single-frame direct corridors, in graph order."""
    raw = out["global_logits"][i]
    legal = kwargs["gmap_masks"][i].bool() & ~kwargs["gmap_visited_masks"][i].bool()
    indices, geometry, bank, endpoints = [], [], [], []
    start = graph.node_pos[current]
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
        for slot in (legal & torch.isfinite(raw)).nonzero(as_tuple=False).flatten().tolist():
            if slot == 0:
                continue
            ghost = kwargs["gmap_vp_ids"][i][slot]
            if current not in graph.ghost_fronts.get(ghost, ()):
                continue
            _, front = graph.front_to_ghost_dist(ghost)
            if front != current:
                continue
            end = graph.ghost_aug_pos[ghost]
            token, valid = describe_single_corridor(start, end, frame, (), dune,
                                                   corridor_only=True, point_bank=bank,
                                                   bank_arm=POSE)
            indices.append(slot - 1)
            geometry.append(token[0, 0] * valid[0, 0])
            endpoints.append(end)
        offsets = ego_offsets(start, endpoints, frame)
        geo = torch.stack(geometry) if geometry else raw.new_zeros((0, FEATURE_SIZE))
        points = torch.stack(bank) if bank else raw.new_zeros((0, MAX_POINTS, POINT_DIM+1))
    return predict_graph(branch, local_head, out, kwargs, i, indices, geo, points,
                         offsets, episode, rollout, step)
