"""Train-only matched rollouts for checking whether a single intervention helps."""
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path

import torch


def prefer_retry(before, after):
    # Require a rescue or a shorter successful path. No reward for a shorter failure.
    if after["success"] != before["success"]:
        return int(after["success"])
    return int(after["success"] and after["spl"] > before["spl"] + 1e-5)


def signature(graph, current, orientation, ids, raw):
    def coords(values):
        return tuple(round(float(v), 4) for v in values)
    options = tuple((g, graph.front_to_ghost_dist(g)[1], coords(graph.ghost_aug_pos[g]))
                    for j, g in enumerate(ids) if j and g in graph.ghost_fronts
                    and math.isfinite(float(raw[j])))
    return current, coords(graph.node_pos[current]), coords(orientation), ids[max(range(len(ids)), key=raw.__getitem__)], options


class PairedBatch:
    def __init__(self):
        self.factual = True
        self.prefix = defaultdict(list)
        self.proposals = {}
        self.changed = {}
        self.rejected = set()
        self.ids = []

    def act(self, ep, step, graph, current, orientation, ids, raw, decision, native):
        if not step:
            if self.factual:
                self.ids.append(ep)
            elif ep not in self.prefix:
                raise RuntimeError("Reset returned another instruction")
        if ep in self.changed or ep in self.rejected:
            return native
        sig = signature(graph, current, orientation, ids, raw.tolist())
        if self.factual:
            self.prefix[ep].append(sig)
            if decision is not None:
                # Most competitive native alternative over the whole factual trajectory.
                # The actual final outcome is not read until both executions terminate.
                k = max(range(len(decision.indices)), key=lambda i: float(raw[decision.indices[i]]))
                alt = decision.indices[k]
                gap = float(raw[alt]-raw[native])
                if ep not in self.proposals or gap > self.proposals[ep]["gap"]:
                    self.proposals[ep] = dict(step=step, gap=gap, move=ids[alt], native=ids[native],
                                              front=decision.fronts[k], kind=decision.diagnostics["options"][k]["kind"])
            return native
        target = self.proposals.get(ep)
        if target is None:
            return native
        if step >= len(self.prefix[ep]) or self.prefix[ep][step] != sig:
            self.rejected.add(ep)
            return native
        if step != target["step"]:
            return native
        if decision is not None:
            for k, alt in enumerate(decision.indices):
                if (ids[alt], decision.fronts[k]) == (target["move"], target["front"]):
                    # Train only the alternative actually executed. Other options are unlabeled.
                    self.changed[ep] = torch.stack([decision.logits[0], decision.logits[k+1]])
                    return alt
        self.rejected.add(ep)
        return native


class Progress:
    def update(self):
        pass


def prepare_pairs(trainer):
    if trainer.config.TASK_CONFIG.DATASET.SPLIT != "train" or not trainer.training_branch:
        raise RuntimeError("Counterfactual replay is train-only")
    path = Path(trainer.plan["upstream"]) / "data/datasets/R2R_VLNCE_v1-2_preprocessed/train/train_gt.json.gz"
    with gzip.open(path, "rt") as stream:
        trainer.gt_data = json.load(stream)
    trainer.pbar = Progress()


def collect_pairs(trainer, write):
    trainer.pair = pair = PairedBatch()
    trainer.stat_eps = {}
    with torch.no_grad():
        trainer.rollout("eval")
    before = {str(i): m for i, m in trainer.stat_eps.items()}
    trainer.stat_eps = {}
    pair.factual = False
    trainer.rollout("eval")
    after = {str(i): m for i, m in trainer.stat_eps.items()}
    trainer.pair = None
    if set(pair.ids) != before.keys() or before.keys() != after.keys() or len(pair.ids) != len(before):
        raise RuntimeError("Unpaired train rollouts")
    trainer.rollout_ids.extend(pair.ids)
    for ep in pair.ids:
        detail = dict(episode=ep, proposal=pair.proposals.get(ep), native=before[ep], retry=after[ep])
        if ep in pair.changed:
            target = prefer_retry(before[ep], after[ep])
            trainer.examples.append((pair.changed[ep], target))
            trainer.counts["retry_targets" if target else "keep_targets"] += 1
            detail.update(status="matched", target=target)
        else:
            reason = "prefix_mismatch" if ep in pair.proposals else "no_alternative"
            trainer.counts[reason] += 1
            detail.update(status=reason)
        write(trainer.output / "pairs.jsonl", detail, True)
