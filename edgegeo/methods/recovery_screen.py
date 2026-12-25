"""Three frozen-MOON screens. No teacher distance is available to the inference branch."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from .moon_repair import MoonRepair, AlarmDecision
from .recovery_options import RecoveryOptions, grouped_logits

SCREENS = ("moon_history", "moon_keep", "moon_fork")


class HistoricalRanker(RecoveryOptions):
    """Identical features and eligible exits for direct and hierarchical ranking."""
    def __init__(self, hierarchical, hidden=32):
        super().__init__("localize", hidden=hidden)
        self.hierarchical = hierarchical
        if not hierarchical:
            del self.gate

    def score(self, state, graph, current, ids, raw, embeddings, step):
        data = super().score(state, graph, current, ids, raw, embeddings, step, return_features=True)
        if data is None:
            return None
        indices, fronts, rows, fields, info = data
        z = torch.cat([self.project(rows).flatten(1), fields], dim=1)
        values = self.rank(z).flatten()
        if self.hierarchical:
            values = grouped_logits(values, fronts, self.gate(z).flatten())
        from .recovery_options import OptionDecision
        return OptionDecision(int(raw.argmax()), indices, torch.cat([values.new_zeros(1),values]),
                              fronts, info, False)


@dataclass
class ScreenDecision(AlarmDecision):
    mode: str
    payoff: object = None

    def route(self):
        if self.mode != "moon_fork":
            return super().route()
        weights = self.logits[1:].detach().softmax(0).tolist()
        totals = {f:sum(p for p,g in zip(weights,self.fronts) if g == f) for f in dict.fromkeys(self.fronts)}
        f = max(totals, key=totals.get)
        i = max((i for i,g in enumerate(self.fronts) if g == f),key=weights.__getitem__)
        return self.indices[i],weights,totals

    def choose(self, cut):
        if self.payoff is not None and not bool(self.payoff.softmax(0)[2] > self.payoff.softmax(0)[0]):
            return self.keep
        return super().choose(cut)

    def trace(self):
        d=super().trace()
        d["screen"]=self.mode
        if self.payoff is not None:
            d["break_tie_rescue"]=self.payoff.softmax(0).tolist()
        return d


class RecoveryScreen(MoonRepair):
    def __init__(self, mode, hidden=32):
        super().__init__(hidden)
        if mode not in SCREENS:
            raise ValueError(mode)
        self.mode=mode
        if mode == "moon_keep":
            # Input is a detached summary of the native and proposed action, never the trial outcome.
            self.gain=nn.Sequential(nn.LayerNorm(1536),nn.Linear(1536,hidden),nn.ReLU(),
                                    nn.Linear(hidden,3))
        else:
            self.ranker=HistoricalRanker(mode=="moon_fork",hidden)

    def import_frozen(self, path, plan):
        with torch.random.fork_rng(devices=[]):
            base=MoonRepair()
            base.restore(path,plan)
        self.judge.load_state_dict(base.judge.state_dict())
        if self.mode == "moon_keep":
            self.ranker.load_state_dict(base.ranker.state_dict())
        self.judge.eval()
        if self.mode == "moon_keep":
            self.ranker.eval()

    def score(self, state, graph, current, ids, raw, embeddings, step):
        decision=super().score(state, graph, current, ids, raw, embeddings, step)
        if decision is None:
            return None
        choice=ScreenDecision(**vars(decision), mode=self.mode)
        if self.mode == "moon_keep":
            selected=choice.route()[0]
            x=embeddings.detach().float()
            choice.payoff=self.gain(torch.cat((x[choice.keep],x[selected])))
        return choice


def teacher_distribution(distances):
    if not all(math.isfinite(x) and x>=0 for x in distances):
        raise ValueError("Invalid geodesic")
    minimum=min(distances)
    # Equal reward for physically tied exits, not their arbitrary insertion order.
    ties=[int(x<=minimum+1e-5) for x in distances]
    return [t/sum(ties) for t in ties]
