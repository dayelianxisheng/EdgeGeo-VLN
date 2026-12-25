"""Frozen composition. Only the detector is replaced, not the Repair route policy."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import torch
from torch import nn

from edgegeo.experiments.execute import digest
from .decoupled_recovery import SplitDecision, SplitRecovery
from .persistent_deviation import DeviationJudge, threshold


@dataclass
class AlarmDecision(SplitDecision):
    def choose(self, cut):
        return self.route()[0] if self.diagnostics["smoothed_margin"] > cut else self.keep

    def trace(self):
        _, weights, totals = self.route()
        return dict(moon_margin=self.diagnostics["smoothed_margin"],
                    conditional_probabilities=weights, type_probabilities=totals)


class MoonRepair(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.judge = DeviationJudge(hidden=hidden)
        self.ranker = SplitRecovery("repair_split", hidden=hidden).ranker
        self.requires_grad_(False)

    def restore(self, manifest, plan):
        from edgegeo.experiments.catalog import resolve
        manifest = Path(manifest)
        files = json.loads(manifest.read_text())
        def verified(name):
            entry = files[name]
            path = manifest.parent/entry["path"]
            if digest(path) != entry["sha256"]:
                raise ValueError("Wrong input: "+name)
            return path
        def load(name):
            obj = torch.load(str(verified(name)), map_location="cpu")
            spec = resolve("failure_recovery/"+name, "train")
            if (obj["format"] != "historical-fork-v1" or obj["variant"] != spec["variant"]
                    or obj["smoke"] or obj["updates"] != 500
                    or obj["policy_sha256"] != plan["policy_sha256"]):
                raise ValueError("Expected matching production step500: "+name)
            return obj
        moon, repair = load("moon_detector"), load("repair_split")
        self.judge.load_state_dict(moon["branch"], strict=True)
        self.ranker.load_state_dict({k[len("ranker."):]:v for k,v in repair["branch"].items()
                                     if k.startswith("ranker.")}, strict=True)
        if not all(torch.isfinite(p).all() for p in self.parameters()):
            raise ValueError("Nonfinite adapter")
        cal = json.loads(verified("calibration").read_text())
        maxima = [cal["maxima"][key] for key in cal["successful"]]
        cut = threshold(maxima, plan["variant"]["alpha"])
        if (len(set(cal["successful"])) != 768 or cal["episodes"] != 833 or
                threshold(maxima, cal["alpha"]) != moon["threshold"] or
                cut != plan["variant"]["threshold"]):
            raise ValueError("Mismatched training calibration")
        print("Frozen MOON and Repair ranker; train-calibrated logit cut", cut)
        return 500

    def score(self, state, graph, current, ids, raw, embeddings, step):
        best = int(raw.argmax())
        if best == 0:
            return None
        # Every MOVE enters the GRU, even when it cannot be overridden.
        logit, state.moon_hidden = self.judge(embeddings, raw, ids.index(current), best,
                                              getattr(state, "moon_hidden", None))
        window = getattr(state, "moon_window", [])[-2:] + [float(logit)]
        state.moon_window = window
        margin = sum(window)/len(window)
        if not math.isfinite(margin):
            raise ValueError("Invalid MOON score")
        choice = self.ranker.score(state, graph, current, ids, raw, embeddings, step)
        if choice is None:
            return None
        choice.diagnostics.update(smoothed_margin=margin, window=window)
        return AlarmDecision(best, choice.indices, choice.logits, choice.fronts, logit, choice.diagnostics)

    def remember(self, *args):
        self.ranker.remember(*args)
