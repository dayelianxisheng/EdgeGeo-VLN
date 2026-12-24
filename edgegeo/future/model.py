"""One decision graph at a time. Only quantities available at t enter forward."""
from dataclasses import dataclass
from typing import Dict, NamedTuple, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from ..components.ige import POSE
from ..components.lg1 import direct_group
from ..methods.move import hybrid_scores


class CandidateKey(NamedTuple):
    episode: str
    rollout: str  # unique even for repeated visits to the same episode
    step: int
    ghost: str


@dataclass(frozen=True)
class Spec:
    arm: str
    rows: int = 6
    cols: int = 5
    cell_m: float = 0.5
    steps: int = 3
    stride_m: float = 1.0
    landmarks: Tuple[str, ...] = ()
    rooms: Tuple[str, ...] = ()

    def __post_init__(self):
        if self.arm not in ("P1", "P2", "P3", "P4", "P5"):
            raise ValueError("Select a single prediction task P1..P5")
        if self.rows < 2 or self.cols < 1 or self.cols % 2 != 1 or self.steps < 1:
            raise ValueError("Invalid grid or path dimensions")
        if not (0 < self.cell_m < float("inf") and 0 < self.stride_m < float("inf")):
            raise ValueError("Invalid spatial resolution")
        if self.arm == "P4":
            for names in (self.landmarks, self.rooms):
                if not names or len(set(names)) != len(names) or not all(names):
                    raise ValueError("Supply ordered, unique landmark and room vocabularies")
            if len(self.rooms) < 2:
                raise ValueError("Room classification needs at least two classes")

    @property
    def sizes(self):
        return {
            "P1": {"dune": 45},
            "P2": {"occupied": self.rows * self.cols, "connected": 1},
            "P3": {"path": self.steps * 3},
            "P4": {"landmark": len(self.landmarks), "room": len(self.rooms)},
            "P5": {"success": 1, "remaining_m": 1, "recovery_m": 1},
        }[self.arm]


class Prediction(NamedTuple):
    spec: Spec
    keys: Tuple[CandidateKey, ...]
    raw: Dict[str, torch.Tensor]  # classification logits / unbounded regressions
    values: Dict[str, torch.Tensor]  # physical units / probabilities
    delta: torch.Tensor


def decode(name, x):
    if name in ("occupied", "connected", "landmark", "success"):
        return x.sigmoid()
    if name == "room":
        return x.softmax(-1)
    if name in ("remaining_m", "recovery_m"):
        return F.softplus(x)
    return x


class FutureBranch(nn.Module):
    """ETP's current language-conditioned graph plus ego-relative candidate pose."""

    def __init__(self, spec, hidden=768, width=64):
        super().__init__()
        self.spec = spec
        self.context = nn.Linear(hidden + 3, width)
        self.head = nn.Linear(width, sum(spec.sizes.values()))
        self.score = nn.Linear(self.head.out_features, 1, bias=False)
        nn.init.zeros_(self.score.weight)

    def forward(self, keys, graph_nodes, poses):
        keys = tuple(keys)
        n = len(keys)
        if len(set(keys)) != n or len({k[:3] for k in keys}) > 1:
            raise ValueError("Expect unique ghosts for a single rollout decision")
        if graph_nodes.shape != (n, self.context.in_features - 3) or poses.shape != (n, 3):
            raise ValueError("Keys, contextual graph nodes and poses must be aligned")
        x = F.layer_norm(graph_nodes.detach().float(), (graph_nodes.size(-1),))
        x = torch.cat((x, poses.detach().float()), dim=-1)
        output = self.head(F.gelu(self.context(x)))
        sizes = self.spec.sizes
        raw = dict(zip(sizes, output.split(list(sizes.values()), dim=-1)))
        values = {name: decode(name, z) for name, z in raw.items()}
        # No shortcut from the hidden state. Navigation learns the readout only;
        # the predictor is trained by its own labels, so its units remain auditable.
        features = torch.cat(list(values.values()), dim=-1).detach()
        delta = self.score(features).squeeze(-1)
        return Prediction(self.spec, keys, raw, values, delta)


class Decision(NamedTuple):
    prediction: Prediction
    slots: torch.Tensor
    local: torch.Tensor
    train_logits: torch.Tensor
    choice: torch.Tensor


def predict_graph(branch, local_head, out, kwargs, i, indices, geometry, bank,
                  offsets, episode, rollout, step):
    """Sidecar for local_map.forward, before it replaces contextual nodes with RGB.

    indices: direct legal MOVE indices (graph slot minus one), in feature order.
    offsets: [E,3] candidate minus front in ego right/forward/up metres.
    Supply the existing POSE module. No future labels or teacher actions here.
    """
    if local_head.arm != POSE:
        raise ValueError("Expected the original IGE-Pose local branch")
    raw = out["global_logits"][i].detach().float()
    idx = torch.as_tensor(indices, device=raw.device, dtype=torch.long)
    if idx.ndim != 1 or idx.unique().numel() != idx.numel() or ((idx < 0) | (idx >= raw.numel()-1)).any():
        raise ValueError("Invalid or repeated direct MOVE index")
    slots = idx + 1
    legal = kwargs["gmap_masks"][i].bool() & ~kwargs["gmap_visited_masks"][i].bool()
    if not (legal & torch.isfinite(raw))[slots].all():
        raise ValueError("A supplied ghost is masked, visited or has invalid logits")
    keys = tuple(CandidateKey(str(episode), str(rollout), step, str(kwargs["gmap_vp_ids"][i][j]))
                 for j in slots.tolist())
    nodes = out["gmap_embeds"][i].index_select(0, slots)
    visual = kwargs["gmap_img_fts"][i].index_select(0, slots)
    with torch.cuda.amp.autocast(enabled=False):
        local, _ = local_head(geometry, visual, kwargs["txt_embeds"][i],
                              kwargs["txt_masks"][i], bank)
        pred = branch(keys, nodes, offsets)
    direct = torch.zeros_like(raw[1:], dtype=torch.bool)
    direct[idx] = True
    allowed = direct_group(raw[None], direct[None])
    adjusted = raw[1:].index_add(0, idx, local + pred.delta)
    logits = hybrid_scores(raw[None], adjusted[None], allowed)[0]
    # Preserve native STOP / indirect decisions even if another logit is larger
    # after normalization. For native direct decisions only rank direct MOVEs.
    choice = raw.argmax()
    if allowed.any():
        choice = adjusted.masked_fill(~allowed[0], float("-inf")).argmax() + 1
    return Decision(pred, slots, local, logits, choice)


def ego_offsets(start, endpoints, frame):
    """Use the same reference axes as the original IGE-Pose branch."""
    xyz = torch.as_tensor(endpoints, device=frame.points.device, dtype=torch.float32).reshape(-1, 3)
    delta = xyz - xyz.new_tensor(start)
    return torch.stack((delta @ frame.right[0], delta @ frame.forward[0], delta[:, 1]), -1)
