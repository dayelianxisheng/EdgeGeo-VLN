"""MOON-inspired judge for frozen ETPNav. The model never accepts route or outcome data."""
from collections import defaultdict
from hashlib import sha256
import math

import torch
from torch import nn
from torch.nn import functional as F


def partition(episodes):
    """Hold out ~7.5% of train routes per scene. No checkpoint-selection split needed."""
    scenes = defaultdict(lambda: defaultdict(list))
    for ep in episodes:
        scenes[ep["scene_id"]][str(ep["trajectory_id"])].append(str(ep["episode_id"]))
    fit, calibration = [], []
    for scene, paths in sorted(scenes.items()):
        keys = sorted(paths, key=lambda k: sha256(("moon-v1/"+scene+"/"+k).encode()).digest())
        n = max(1, round(.075*len(keys)))
        if n >= len(keys):
            raise ValueError("Need separate calibration and fit routes per scene")
        for i, key in enumerate(keys):
            (calibration if i < n else fit).extend(sorted(paths[key]))
    if len(set(fit+calibration)) != len(episodes):
        raise ValueError("Non-unique episode IDs")
    return dict(fit=fit, calibration=calibration)


def label_moves(starts, positions, distance):
    """At terminal only. positions[0] is reset; final index is immediately before STOP."""
    cache = {}
    def geo(i):
        key = tuple(positions[i])
        if key not in cache:
            d = float(distance(positions[i]))
            if not math.isfinite(d) or d < 0:
                raise ValueError("Invalid geodesic to reference")
            cache[key] = d
        return cache[key]

    rows = []
    for t in starts:
        offsets = [t+j for j in range(3, 16, 3) if t+j < len(positions)]
        future = [geo(j) for j in offsets] if len(offsets) >= 3 else []
        now = geo(t)
        lost = now > 2 and 2*sum(d > 2 for d in future) >= len(future)
        rows.append(dict(atomic=t, distance=now, future=future, lost=int(lost)))
    return rows


def smooth(scores):
    return [sum(scores[max(0, i-2):i+1])/min(i+1, 3) for i in range(len(scores))]


def threshold(success_maxima, alpha):
    """None represents +infinity. A no-MOVE episode has maximum -infinity."""
    if not 0 < alpha < 1 or not success_maxima:
        raise ValueError("No successful calibration data or invalid alpha")
    z = sorted(-math.inf if v is None else v for v in success_maxima)
    k = math.ceil((len(z)+1)*(1-alpha))
    if k > len(z):
        return None
    if not math.isfinite(z[k-1]):
        raise ValueError("Degenerate calibration threshold")
    return z[k-1]


def balanced_loss(logits, labels):
    values = torch.stack(logits)
    y = values.new_tensor(labels)
    loss = F.binary_cross_entropy_with_logits(values, y, reduction="none")
    return torch.stack([loss[y == c].mean() for c in (0, 1) if (y == c).any()]).mean()


class DeviationJudge(nn.Module):
    """Causal history of language-conditioned current/proposed node pairs and policy confidence."""
    def __init__(self, hidden=32, width=768):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(width*2), nn.Linear(width*2, hidden), nn.ReLU())
        self.memory = nn.GRUCell(hidden+3, hidden)
        self.readout = nn.Linear(hidden, 1)

    def forward(self, embeddings, logits, current, proposed, previous):
        x = embeddings.detach().float()
        h = self.project(torch.cat([x[current], x[proposed]]))
        p = logits.detach().float().softmax(0)
        confidence = torch.stack([p[proposed], p[0], p.topk(2).values[1]])
        hx = previous if previous is not None else torch.zeros_like(h)
        state = self.memory(torch.cat([h, confidence])[None], hx[None])[0]
        return self.readout(state).squeeze(-1), state
