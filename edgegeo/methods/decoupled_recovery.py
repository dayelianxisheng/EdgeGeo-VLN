"""Frozen-policy failure prediction and conditional recovery ranking, with disjoint parameters."""
from collections import defaultdict
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .failure_recovery import Decision, FailureRecovery
from .recovery_options import RecoveryOptions

DECOUPLED = ("hfr_split", "repair_split")


@dataclass
class SplitDecision(Decision):
    risk: torch.Tensor
    diagnostics: dict

    def route(self):
        """Choose a type by total conditional mass, then its best exit. KEEP never competes."""
        weights = self.logits[1:].detach().softmax(0).tolist()
        kinds = [o["kind"] for o in self.diagnostics["options"]]
        totals = {k: sum(p for p, t in zip(weights, kinds) if t == k)
                  for k in dict.fromkeys(kinds)}
        kind = max(totals, key=totals.get)
        index = max((i for i, t in enumerate(kinds) if t == kind), key=weights.__getitem__)
        return self.indices[index], weights, totals

    def choose(self, threshold):
        return self.route()[0] if self.risk.detach().sigmoid().item() > threshold else self.keep

    def trace(self):
        _, weights, totals = self.route()
        return dict(failure_probability=self.risk.detach().sigmoid().item(),
                    conditional_probabilities=weights, type_probabilities=totals)


class SplitRecovery(nn.Module):
    def __init__(self, method, width=768, hidden=32):
        super().__init__()
        if method not in DECOUPLED:
            raise ValueError(method)
        # Same detector initialization and data for both variants, no ranker inputs.
        with torch.random.fork_rng(devices=[]):
            self.detector = nn.Sequential(
                nn.LayerNorm(2*width), nn.Linear(2*width, hidden), nn.ReLU())
            self.risk_head = nn.Linear(hidden + 2, 1)
            nn.init.zeros_(self.risk_head.weight)
            nn.init.constant_(self.risk_head.bias, -1.)
        self.ranker = (FailureRecovery(width, hidden) if method == "hfr_split"
                       else RecoveryOptions("repair", width=width, hidden=hidden))

    def score(self, state, graph, current, ids, raw, embeddings, step):
        if step == 0 or int(raw.argmax()) == 0:
            return None
        choice = self.ranker.score(state, graph, current, ids, raw, embeddings, step)
        if choice is None:
            return None
        risk = self.failure_risk(embeddings, ids, current, choice.keep, raw, step)
        diagnostics = getattr(choice, "diagnostics", None)
        if diagnostics is None:
            diagnostics = dict(options=[dict(kind="return") for _ in choice.indices])
        return SplitDecision(choice.keep, choice.indices, choice.logits, choice.fronts, risk, diagnostics)

    def failure_risk(self, embeddings, ids, current, keep, raw, step):
        # Input is frozen, instruction-conditioned current and proposed-node state.
        x = embeddings.detach().float()
        h = self.detector(torch.cat((x[ids.index(current)], x[keep])))
        gap = (raw[keep] - raw[0]).detach().float().clamp(-50, 50)/10
        risk = self.risk_head(torch.cat((h, gap.view(1), h.new_tensor([step/15.])))).squeeze(0)
        return risk

    def remember(self, *args):
        self.ranker.remember(*args)


def split_loss(examples, failed):
    """Uniform weight per eligible episode for detection. Only legal expert exits train ranking."""
    by_ep = defaultdict(list)
    ranking = []
    positives = 0
    for ep, choice, target in examples:
        by_ep[ep].append(choice.risk)
        if target:
            positives += 1
            if len(choice.indices) > 1:
                ranking.append(-F.log_softmax(choice.logits[1:], 0)[target-1])
    if not by_ep:
        raise ValueError("No eligible failure detection decisions")
    terms = []
    for ep, logits in by_ep.items():
        scores = torch.stack(logits)
        terms.append(F.binary_cross_entropy_with_logits(scores, torch.full_like(scores, float(failed[ep]))))
    detect = torch.stack(terms).mean()
    rank = torch.stack(ranking).mean() if ranking else detect.new_zeros(())
    return detect + rank, dict(detection_loss=detect.item(), ranking_loss=rank.item(),
                               detection_episodes=len(terms), failed_rollouts=sum(failed.values()),
                               expert_alternatives=positives, ranked_decisions=len(ranking))
