"""Offline CPU audit on two synthetic ghosts. No optimizer, data or checkpoints."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from edgegeo.components.dune3d import Dune3D
from edgegeo.future import FutureBranch, Spec, predict_current, prediction_loss
from edgegeo.future import targets
from edgegeo.components.geometry import DepthFrame
from edgegeo.components.ige import POSE
from edgegeo.methods.local_global import LocalGlobalReadout


class Graph:
    node_pos = {"here": [0, 0, 0]}
    ghost_fronts = {"a": ["here"], "b": ["here"], "remote": ["past"]}
    ghost_aug_pos = {"a": [0, 0, -2], "b": [1, 0, -2]}

    def front_to_ghost_dist(self, ghost):
        return 1., self.ghost_fronts[ghost][0]


def frame(position, depth=.15):
    return DepthFrame(torch.full((1, 64, 64), depth), position, 0., [0, 1.25, 0],
                      90, 0, 10, True, 4)


def fixture(hidden=768):
    out = dict(global_logits=torch.tensor([[0., 2., 1., 1.8, -float("inf")]]),
               gmap_embeds=torch.randn(1, 5, hidden, requires_grad=True))
    kwargs = dict(gmap_masks=torch.ones(1, 5, dtype=torch.bool),
                  gmap_visited_masks=torch.tensor([[False, False, False, False, True]]),
                  gmap_vp_ids=[[None, "a", "remote", "b", "visited"]],
                  gmap_img_fts=torch.randn(1, 5, hidden, requires_grad=True),
                  txt_embeds=torch.randn(1, 4, hidden, requires_grad=True),
                  txt_masks=torch.tensor([[1, 1, 1, 0]]))
    dune = Dune3D([.1, .1, .75]).eval().requires_grad_(False)
    return dict(dune=dune, local_head=LocalGlobalReadout(POSE, hidden),
                out=out, kwargs=kwargs, i=0, graph=Graph(), current="here",
                frame=frame([0, 0, 0]), episode="demo", rollout="r0", step=0)


def example_label(spec, key, dune):
    start, end = [0, 0, 0], [0, 0, -2]
    if spec.arm == "P1":
        return targets.dune_target(spec, key, frame(end), end, [0, 0, -4], dune)
    if spec.arm == "P2":
        grid = targets.depth_grid(spec, start, end, [frame(end)], landing=end)
        return targets.occupancy_target(spec, key, grid)
    if spec.arm == "P3":
        return targets.path_target(spec, key, start, end,
                                   [end, [0, 0, -3], [2, 0, -3]], matched=True)
    if spec.arm == "P4":
        return targets.semantic_target(spec, key, {"door": True}, "hall")
    return targets.outcome_target(spec, key, executed=True, complete=True,
                                  success=True, remaining_m=4.2)


def main(arms=("P1", "P2", "P3", "P4", "P5"), seed=23):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    inputs = fixture()
    reports = []
    for arm in arms:
        spec = Spec(arm, landmarks=("door", "stairs"), rooms=("hall", "kitchen")) if arm == "P4" else Spec(arm)
        branch = FutureBranch(spec)
        result = predict_current(branch, **inputs)
        pred = result.prediction
        label = example_label(spec, pred.keys[0], inputs["dune"])
        report = prediction_loss(pred, [label])
        report.total.backward()
        assert torch.isfinite(report.total) and branch.head.weight.grad.abs().sum() > 0
        assert branch.score.weight.grad is None and not pred.delta.detach().ne(0).any()
        assert result.choice.item() == 1 and result.slots.tolist() == [1, 3]
        row = dict(arm=arm, parameters=sum(p.numel() for p in branch.parameters()),
                   sizes=spec.sizes, known=report.counts, initial_choice="a",
                   prediction_backward=True)
        reports.append(row)
        print(json.dumps(row))
    return reports


if __name__ == "__main__":
    main()
