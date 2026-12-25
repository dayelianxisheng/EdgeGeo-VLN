"""Navigation adaptations. Only the train-time collector ever sees outcomes."""
import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch
from torch import nn

from .failure_recovery import Decision, FailureRecovery, Fork, RecoveryState

PAIRED = {"counterplay", "handoff"}
METHODS = {"belief", "anchor", "repair", "localize"} | PAIRED


@dataclass
class RouteState(RecoveryState):
    # One state per GraphMap, never indexed by a transient vector-env slot.
    expected: Optional[Tuple] = None
    previous: Optional[str] = None
    arrivals: Dict[str, float] = field(default_factory=dict)
    misses: Dict[str, float] = field(default_factory=dict)
    evidence: Dict[Tuple, float] = field(default_factory=dict)


@dataclass
class OptionDecision(Decision):
    diagnostics: dict
    paired: bool

    def choose(self, threshold):
        if not self.paired:
            return super().choose(threshold)
        # Training compares one executed alternative with KEEP at a time.
        value, index = self.logits.detach()[1:].max(0)
        if value.item() > 0 and value.sigmoid().item() >= threshold:
            return self.indices[int(index)]
        return self.keep


def grouped_logits(scores, groups, gate):
    """P(action) = P(group) P(action | group), independent of group cardinality at ties."""
    result = []
    for group in dict.fromkeys(groups):
        members = [i for i, k in enumerate(groups) if k == group]
        within = scores[members]
        conditional = within.log_softmax(0)
        group_logit = gate[members].mean()
        result.extend((j, group_logit + conditional[k]) for k, j in enumerate(members))
    return torch.stack([s for _, s in sorted(result)])


class RecoveryOptions(FailureRecovery):
    """Choose between native MOVE, a local alternative and an executable return."""
    def __init__(self, method, width=768, hidden=32, arrival_m=.75):
        if method not in METHODS or not math.isfinite(arrival_m) or arrival_m <= 0:
            raise ValueError("Invalid recovery variant or arrival radius")
        super().__init__(width, hidden)
        self.method, self.arrival_m = method, arrival_m
        # Shared HFR inputs plus observed landing error and option type.
        extra = {"belief": 2, "anchor": 1, "localize": 1}.get(method, 0)
        n = 4 * hidden + 8 + extra
        self.rank[0] = nn.Linear(n, hidden)
        if method in ("repair", "localize"):
            self.gate = nn.Linear(n, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def score(self, state, graph, current, ids, raw, embeddings, step, return_features=False):
        pos = graph.node_pos[current]
        arrival = 0. if state.expected is None else math.dist(pos, state.expected)
        if state.previous is not None:
            state.misses[state.previous] = arrival
        state.arrivals[current] = arrival
        best = int(raw.argmax())
        if best == 0 or step == 0:  # No preceding action to recover at the start.
            return None
        scores, x = raw.detach().float().tolist(), embeddings.detach().float()
        slots = {v: j for j, v in enumerate(ids)}
        choices = []
        for j, ghost in enumerate(ids):
            if not j or j == best or not math.isfinite(scores[j]) or ghost not in graph.ghost_fronts:
                continue
            _, front = graph.front_to_ghost_dist(ghost)
            if front not in slots or front not in graph.shortest_dist[current]:
                continue
            if front == current:
                if self.method not in ("repair", "handoff"):
                    continue
                fork = Fork(step, scores[j] - scores[best], x[j])
            else:
                fork = state.alternatives.get(ghost, {}).get(front)
                if fork is None:
                    continue
            choices.append((j, front, fork))
        if self.method == "anchor":
            # Physical arrival is a proxy, never a claim of sub-instruction completion.
            valid = [c for c in choices if state.arrivals.get(c[1], math.inf) <= self.arrival_m]
            if valid:
                latest = max(c[2].step for c in valid)
                valid = [c for c in valid if c[2].step == latest]
            choices = valid
        if not choices:
            return None
        indices, fronts, features, old, info = [], [], [], [], []
        for j, front, fork in choices:
            local = front == current
            cost = float(graph.shortest_dist[current][front])
            gap = scores[j] - scores[best]
            change = gap - fork.gap
            fields = [gap/10, fork.gap/10, (step-fork.step)/15, cost/10,
                      (scores[best]-scores[0])/10, step/15, min(arrival, 5.)/5, float(local)]
            detail = dict(kind="local" if local else "return", distance_m=cost,
                          fork_step=fork.step + 1, evidence_change=change)
            if self.method == "belief":
                key = (ids[j], front)
                past = state.evidence.get(key, 0.)
                state.evidence[key] = .7 * past + .3 * change
                fields.extend([state.evidence[key]/10, (change-past)/10])
                detail["filtered_change"] = state.evidence[key]
            if self.method == "anchor":
                fields.append(state.arrivals[front]/self.arrival_m)
                detail["anchor_miss_m"] = state.arrivals[front]
            if self.method == "localize":
                fields.append(min(state.misses[front], 5.)/5)
                detail["departure_miss_m"] = state.misses[front]
            indices.append(j)
            fronts.append(front)
            old.append(fork.embedding)
            info.append(detail)
            features.append(fields)
        rows = torch.stack([x[indices], x[[slots[v] for v in fronts]],
                            torch.stack(old), x[best].expand(len(indices), -1)], dim=1)
        if return_features:
            return (indices, fronts, rows, x.new_tensor(features),
                    dict(arrival_error_m=arrival, options=info))
        z = torch.cat([self.project(rows).flatten(1), x.new_tensor(features)], dim=1)
        values = self.rank(z).flatten()
        if self.method in ("repair", "localize"):
            groups = fronts if self.method == "localize" else [it["kind"] for it in info]
            values = grouped_logits(values, groups, self.gate(z).flatten())
        logits = torch.cat([values.new_zeros(1), values])
        return OptionDecision(best, indices, logits, fronts,
                              dict(arrival_error_m=arrival, options=info), self.method in PAIRED)

    @staticmethod
    def remember(state, graph, current, ids, raw, embeddings, step, executed):
        FailureRecovery.remember(state, graph, current, ids, raw, embeddings, step, executed)
        if executed > 0:
            state.previous = current
            state.expected = tuple(map(float, graph.ghost_aug_pos[ids[executed]]))
            state.evidence = {k: v for k, v in state.evidence.items()
                              if k[1] in state.alternatives.get(k[0], {})}


def make_head(options):
    from .decoupled_recovery import DECOUPLED, SplitRecovery
    from .recovery_screen import SCREENS, RecoveryScreen
    if options.get("method") in SCREENS:
        return RecoveryScreen(options["method"], options["hidden"])
    if options.get("method") == "moon_repair":
        from .moon_repair import MoonRepair
        return MoonRepair(hidden=options["hidden"])
    if options.get("method") == "moon_detector":
        from .persistent_deviation import DeviationJudge
        return DeviationJudge(hidden=options["hidden"])
    if options.get("method") == "localize_split":
        from .counterfactual_localize import LocalizeSplit
        return LocalizeSplit(hidden=options["hidden"])
    if options.get("method") in DECOUPLED:
        return SplitRecovery(options["method"], hidden=options["hidden"])
    if "method" not in options:
        return FailureRecovery(hidden=options["hidden"])
    return RecoveryOptions(options["method"], hidden=options["hidden"],
                           arrival_m=options.get("arrival_m", .75))
