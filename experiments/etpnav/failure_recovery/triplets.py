"""Training only. Match two one-action interventions to a single native prefix."""
from collections import defaultdict
import math

import torch

from .paired import signature


class ForkTrials:
    def __init__(self):
        self.prefix = defaultdict(list)
        self.examples, self.ids = [], []
        self.plans, self.scores, self.priorities = {}, {}, {}
        self.start(-1)

    def start(self, arm):
        self.arm = arm
        self.changed, self.rejected = {}, set()

    def act(self, ep, step, graph, current, orientation, ids, raw, decision, native):
        if step == 0:
            self.ids.append(ep)
        if ep in self.changed or ep in self.rejected:
            return native
        values = raw.detach().tolist()
        sig = signature(graph, current, orientation, ids, values)
        if self.arm == -1:
            self.prefix[ep].append(sig)
            if decision is None:
                return native
            self.examples.append((ep, decision, None))
            ordered = sorted(range(len(decision.indices)),
                             key=lambda k: values[decision.indices[k]], reverse=True)
            first = ordered[0]
            others = [k for k in ordered if decision.fronts[k] != decision.fronts[first]]
            selected = [first] + (others[:1] or ordered[1:2])
            gap = values[decision.indices[selected[-1]]] - values[native]
            # Prefer a genuine comparison across two forks, then within one fork.
            priority = (bool(others), len(selected), gap)
            if ep not in self.plans or priority > self.priorities[ep]:
                self.priorities[ep] = priority
                self.scores[ep] = decision
                self.plans[ep] = [dict(step=step, native=ids[native], move=ids[decision.indices[k]],
                                       front=decision.fronts[k], index=k) for k in selected]
            return native
        plans = self.plans.get(ep, [])
        if len(plans) <= self.arm:
            return native
        target = plans[self.arm]
        if step >= len(self.prefix[ep]) or self.prefix[ep][step] != sig:
            self.rejected.add(ep)
            return native
        if step < target["step"]:
            return native
        if step == target["step"] and decision is not None:
            for j, f in zip(decision.indices, decision.fronts):
                if (ids[j], f) == (target["move"], target["front"]):
                    self.changed[ep] = target["index"]
                    return j
        self.rejected.add(ep)
        return native


def collect_triplets(trainer, write):
    if not trainer.training_branch or trainer.config.TASK_CONFIG.DATASET.SPLIT != "train":
        raise RuntimeError("Counterfactual labels require train")
    trainer.pair = trials = ForkTrials()
    records = {}
    for arm in (-1, 0, 1):
        trials.start(arm)
        trials.ids.clear()
        trainer.stat_eps = {}
        with torch.set_grad_enabled(arm == -1):
            trainer.rollout("eval")  # greedy controller, on train scenes only
        results = {str(i): m for i, m in trainer.stat_eps.items()}
        if (set(trials.ids) != results.keys() or len(trials.ids) != len(results)
                or any(not math.isfinite(m["distance_to_goal"]) or
                       m["success"] != int(m["distance_to_goal"] <= 3.) for m in results.values())):
            raise RuntimeError("Invalid trial identities or terminal outcomes")
        if arm == -1:
            trainer.rollout_ids.extend(trials.ids)
            trainer.examples.extend(trials.examples)
            trainer.failed = {ep: 1-int(m["success"]) for ep, m in results.items()}
            trainer.probes = {ep: (d, {}) for ep, d in trials.scores.items()}
            records = {ep: dict(episode=ep, native=m, trials=[]) for ep, m in results.items()}
            continue
        if results.keys() != records.keys():
            raise RuntimeError("Replay returned a different train batch")
        for ep, m in results.items():
            plans = trials.plans.get(ep, [])
            target = plans[arm] if len(plans) > arm else None
            if ep in trials.changed:
                k = trials.changed[ep]
                trainer.probes[ep][1][k] = int(m["success"])
                gain = int(m["success"]) - int(records[ep]["native"]["success"])
                trainer.counts[{-1:"broken", 0:"tied", 1:"rescued"}[gain]] += 1
                status = "matched"
            else:
                status = "unmatched" if target else "no_alternative"
            trainer.counts[status] += 1
            records[ep]["trials"].append(dict(proposal=target, status=status, outcome=m))
    trainer.pair = None
    trainer.counts["eligible"] += len(trainer.examples)
    for row in records.values():
        write(trainer.output / "triplets.jsonl", row, True)
