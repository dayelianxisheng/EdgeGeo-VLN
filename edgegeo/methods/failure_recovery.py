"""ETPNav historical alternatives. No simulator, geometry adapter or oracle at inference."""
import math
from dataclasses import dataclass, field
from typing import Dict

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Fork:
    step: int
    gap: float
    embedding: torch.Tensor


@dataclass
class RecoveryState:
    # Only genuine, unchosen options at a visited fork, keyed by stable ghost ID.
    alternatives: Dict[str, Dict[str, Fork]] = field(default_factory=dict)
    interventions: int = 0


@dataclass
class Decision:
    keep: int
    indices: list
    logits: torch.Tensor
    fronts: list

    def choose(self, threshold):
        # KEEP has logit 0. A single alternative must beat KEEP and the others.
        prob, action = self.logits.detach().softmax(0).max(0)
        k = int(action)
        return self.indices[k - 1] if k and float(prob) >= threshold else self.keep

    def target(self, teacher):
        # A teacher choosing a different direct MOVE gives no target for which
        # direct MOVE to take. It still labels the decision not to backtrack.
        if teacher <= 0:
            return None
        return self.indices.index(teacher) + 1 if teacher in self.indices else 0


class FailureRecovery(nn.Module):
    """Rank past forks against keeping the frozen policy's proposed MOVE."""

    def __init__(self, width=768, hidden=32):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden), nn.ReLU())
        self.rank = nn.Sequential(nn.Linear(4 * hidden + 6, hidden), nn.ReLU(),
                                  nn.Linear(hidden, 1))
        # Exact KEEP on ties. A fresh branch never overrides the base policy.
        nn.init.zeros_(self.rank[-1].weight)
        nn.init.zeros_(self.rank[-1].bias)

    def score(self, state, graph, current, ids, raw, embeddings, step):
        """Use only information observable before executing this action."""
        scores = raw.detach().float().tolist()
        best = int(raw.argmax())
        if best == 0 or not state.alternatives:
            return None
        indices, fronts, old, features = [], [], [], []
        by_id = {v: j for j, v in enumerate(ids)}
        for j, ghost in enumerate(ids):
            if j == 0 or j == best or ghost not in state.alternatives:
                continue
            if ghost not in graph.ghost_fronts or not math.isfinite(scores[j]):
                continue
            # Use exactly the anchor the native controller will traverse.
            _, front = graph.front_to_ghost_dist(ghost)
            if front == current or front not in graph.shortest_dist[current]:
                continue
            fork = state.alternatives[ghost].get(front)
            if fork is None:
                continue
            indices.append(j)
            fronts.append(front)
            old.append(fork.embedding)
            features.append([
                (scores[j] - scores[best]) / 10., fork.gap / 10.,
                (step - fork.step) / 15., graph.shortest_dist[current][front] / 10.,
                (scores[best] - scores[0]) / 10., step / 15.,
            ])
        if not indices:
            return None
        # gmap_embeds are already conditioned on the full instruction.
        x = embeddings.detach().float()
        count = len(indices)
        rows = torch.stack([x[indices], x[[by_id[v] for v in fronts]],
                            torch.stack(old), x[best].expand(count, -1)], dim=1)
        encoded = self.project(rows).flatten(1)
        changes = self.rank(torch.cat([encoded, x.new_tensor(features)], dim=-1)).flatten()
        return Decision(best, indices, torch.cat([changes.new_zeros(1), changes]), fronts)

    @staticmethod
    def remember(state, graph, current, ids, raw, embeddings, step, executed):
        """Call after sampling, including teacher forcing. Visibility is not a visit."""
        if executed <= 0:
            return
        chosen = ids[executed]
        state.alternatives = {k: v for k, v in state.alternatives.items()
                              if k in graph.ghost_fronts and k != chosen}
        scores = raw.detach().float().tolist()
        for j, ghost in enumerate(ids):
            if j == 0 or ghost == chosen or current not in graph.ghost_fronts.get(ghost, ()):
                continue
            if not math.isfinite(scores[j]):
                continue
            state.alternatives.setdefault(ghost, {})[current] = Fork(
                step, scores[j] - scores[executed], embeddings[j].detach().float().clone())


def recovery_loss(examples):
    # Each eligible decision is one listwise choice. No padding or STOP class.
    if not examples:
        raise ValueError("No supervised historical choices in this batch")
    return torch.stack([-F.log_softmax(scores, dim=0)[target]
                        for scores, target in examples]).mean()
