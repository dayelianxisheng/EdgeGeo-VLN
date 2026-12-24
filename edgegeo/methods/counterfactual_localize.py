"""Learn which historical fork to revisit from matched, executed interventions."""
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .decoupled_recovery import SplitDecision, SplitRecovery, split_loss
from .recovery_options import RecoveryOptions


@dataclass
class LocalizeDecision(SplitDecision):
    fork_values: dict

    def route(self):
        front = max(self.fork_values, key=lambda k: float(self.fork_values[k].detach()))
        values = self.logits[1:].detach().tolist()
        i = max((i for i, f in enumerate(self.fronts) if f == front), key=values.__getitem__)
        return self.indices[i], values, front

    def trace(self):
        _, values, front = self.route()
        return dict(failure_probability=self.risk.detach().sigmoid().item(),
                    fork_values={k: float(v.detach()) for k, v in self.fork_values.items()},
                    exit_values=values, selected_front=front)


class LocalizeSplit(SplitRecovery):
    def __init__(self, width=768, hidden=32):
        super().__init__("hfr_split", width, hidden)
        self.ranker = RecoveryOptions("localize", width, hidden)
        del self.ranker.gate
        # Independent weights. Mean pooling gives one score per observed fork.
        self.locator = deepcopy(self.ranker)
        assert not set(self.locator.parameters()).intersection(self.ranker.parameters())

    def score(self, state, graph, current, ids, raw, embeddings, step):
        data = self.ranker.score(state, graph, current, ids, raw, embeddings, step,
                                 return_features=True)
        if data is None:
            return None
        indices, fronts, rows, fields, info = data
        keep = int(raw.argmax())
        risk = self.failure_risk(embeddings, ids, current, keep, raw, step)

        def features(net):
            return torch.cat([net.project(rows).flatten(1), fields], dim=1)

        exits = self.ranker.rank(features(self.ranker)).flatten()
        z = features(self.locator)
        groups = defaultdict(list)
        for i, front in enumerate(fronts):
            groups[front].append(i)
        means = torch.stack([z[members].mean(0) for members in groups.values()])
        forks = dict(zip(groups, self.locator.rank(means).flatten().unbind()))
        return LocalizeDecision(keep, indices, torch.cat([exits.new_zeros(1), exits]),
                                fronts, risk, info, forks)


def counterfactual_loss(examples, failed, probes):
    """Only score observed alternatives. Equal outcomes give zero estimated success gain."""
    detect, log = split_loss(examples, failed)
    fork_terms, exit_terms = [], []
    across = within = decisive = 0
    for ep, (choice, tested) in probes.items():
        if not tested:
            continue
        by_front = defaultdict(list)
        exits = []
        for k, success in tested.items():
            gain = float(success) - (1 - failed[ep])
            by_front[choice.fronts[k]].append(gain)
            exits.append((choice.logits[1+k] - gain).square())
        exit_terms.append(torch.stack(exits).mean())
        fork_terms.append(torch.stack([
            (choice.fork_values[f] - sum(gains)/len(gains)).square()
            for f, gains in by_front.items()]).mean())
        if len(tested) == 2:
            across += int(len(by_front) == 2)
            within += int(len(by_front) == 1)
            decisive += int(len(by_front) == 2 and len(set(tested.values())) == 2)
    fork = torch.stack(fork_terms).mean() if fork_terms else detect.new_zeros(())
    exit_loss = torch.stack(exit_terms).mean() if exit_terms else detect.new_zeros(())
    log.update(fork_loss=fork.item(), ranking_loss=exit_loss.item(),
               ranked_decisions=len(exit_terms), two_forks=across, two_exits_same_fork=within,
               different_fork_success=decisive)
    return detect + fork + exit_loss, log
