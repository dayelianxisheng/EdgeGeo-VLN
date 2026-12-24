"""Compare closed-loop outcomes on identical instruction IDs, clustered by route."""

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np


def read_json(path):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError(f"Duplicate JSON key in {path}")
        return result
    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def summarize(rows):
    if not rows:
        raise ValueError("Empty evaluation")
    keys = set(next(iter(rows.values())))
    for eid, row in rows.items():
        if row.keys() != keys or not all(math.isfinite(v) for v in row.values()):
            raise ValueError(f"Invalid metrics for {eid}")
        if not (0 <= row["spl"] <= row["success"] <= row["oracle_success"] <= 1
                and row["success"] == int(row["distance_to_goal"] <= 3)):
            raise ValueError(f"R2R-CE success/SPL check failed for {eid}")
    return {k: math.fsum(r[k] for r in rows.values()) / len(rows) for k in sorted(keys)}


def compare(new, ref, ids, aggregate, seed=20261224):
    if new.keys() != ref.keys() or new.keys() != ids.keys():
        raise ValueError("Different episode sets")
    current, previous = summarize(new), summarize(ref)
    if current.keys() != aggregate.keys() or not all(
        math.isclose(v, aggregate[k], abs_tol=1e-5, rel_tol=1e-5)
        for k, v in current.items()
    ):
        raise ValueError("Aggregate does not match per-episode metrics")
    groups = {}
    for eid, (route, scene) in ids.items():
        groups.setdefault((scene, route), []).append(eid)
    if len(groups) != 613 or any(len(g) != 3 for g in groups.values()):
        raise ValueError("Expected all 613 R2R-CE val_unseen routes with 3 instructions each")
    gain = [k for k in new if new[k]["success"] > ref[k]["success"]]
    loss = [k for k in new if new[k]["success"] < ref[k]["success"]]
    keys = ["success", "spl", "oracle_success", "distance_to_goal"]
    pairs = np.array([[[new[i][k] - ref[i][k] for k in keys] for i in g]
                      for g in groups.values()]).mean(axis=1) * [100, 100, 100, 1]
    rng = np.random.default_rng(seed)
    samples = [pairs[rng.integers(0, len(pairs), (250, len(pairs)))].mean(axis=1)
               for _ in range(40)]
    low, high = np.percentile(np.concatenate(samples), [2.5, 97.5], axis=0)
    return {
        "current": current, "previous": previous, "episodes": len(new),
        "routes": len(groups), "successes": int(sum(r["success"] for r in new.values())),
        "rescued": len(gain), "regressed": len(loss), "net": len(gain) - len(loss),
        "all_metrics_exactly_equal": sum(new[k] == ref[k] for k in new),
        "bootstrap_seed": seed, "bootstrap_reps": 10000,
        "paired_by_route": {
            k: {"delta": float(pairs[:, i].mean()), "ci95": [low[i], high[i]],
                "unit": "m" if k == "distance_to_goal" else "pp"}
            for i, k in enumerate(keys)
        },
        "rescued_ids": gain, "regressed_ids": loss,
    }


def audit_official(plan):
    """Check coverage against ground truth and recalculate every reported metric."""
    out = Path(plan["output"])
    root = Path(plan["upstream"])
    gt, = [root / key for key in read_json(out / "inputs.json")
           if key.endswith("/val_unseen_gt.json.gz")]
    with gzip.open(gt, "rt") as f:
        ids = json.load(f)
    episode_file, = (out / "result").rglob("stats_ep_ckpt_*_val_unseen_r0_w1.json")
    rows = read_json(episode_file)
    if rows.keys() != ids.keys() or len(rows) != plan["settings"]["episodes"]:
        raise ValueError("Official evaluation did not cover the validation split")
    aggregate, = episode_file.parent.glob("stats_ckpt_*_val_unseen.json")
    means = summarize(rows)
    reported = read_json(aggregate)
    if means.keys() != reported.keys() or not all(
            math.isclose(v, reported[k], abs_tol=1e-5, rel_tol=1e-5) for k, v in means.items()):
        raise ValueError("Official aggregate disagrees with per-episode metrics")
    log = (out / "run.log").read_text()
    if f"Loaded weights from checkpoint: {root / plan['policy']}," not in log:
        raise ValueError("Expected policy load is absent from log")
    if plan["backbone"] == "etp_r1" and not all(line in log for line in (
            "All network layers present in the model were found in the weight file.",
            "There are no extra network layers in the weight file.")):
        raise ValueError("ETP-R1 did not confirm full network weight coverage")
    return dict(episodes=len(rows), metrics=means, source=str(episode_file),
                training_samples=0, updates=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("current", "reference", "routes", "aggregate", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = compare(*[read_json(path) for path in
                       (args.current, args.reference, args.routes, args.aggregate)])
    result["inputs"] = {k: str(v) for k, v in vars(args).items() if k != "output"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: v for k, v in result.items()
                      if not k.endswith("_ids") and k != "inputs"}, indent=2))
