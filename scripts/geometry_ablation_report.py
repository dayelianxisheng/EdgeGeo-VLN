"""Audit G1–G3 and bootstrap paired differences by reference trajectory."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


ARMS = ("G1", "G2", "G3")
FIELDS = ("success", "spl")


def read(path):
    return json.loads(path.read_text())


def matched_deltas(reference, other, keys):
    return np.array([[other[key][field] - reference[key][field] for field in FIELDS] for key in keys])


def bootstrap(delta, strata, draws=10_000):
    rng = np.random.default_rng(170)
    numerator = np.zeros((draws, len(FIELDS)))
    denominator = np.zeros(draws, dtype=np.int64)
    for clusters in strata.values():
        indexes = list(clusters.values())
        sizes = np.array([len(idx) for idx in indexes])
        sums = np.stack([delta[idx].sum(axis=0) for idx in indexes])
        choices = rng.integers(len(indexes), size=(draws, len(indexes)))
        numerator += sums[choices].sum(axis=1)
        denominator += sizes[choices].sum(axis=1)
    return np.quantile(numerator / denominator[:, None] * 100., [.025, .975], axis=0).T.tolist()


def compare(reference, other, keys, strata):
    delta = matched_deltas(reference, other, keys)
    rescued = [key for key, row in zip(keys, delta) if row[0] > 0]
    lost = [key for key, row in zip(keys, delta) if row[0] < 0]
    sr, spl = delta.mean(axis=0) * 100.
    sr_ci, spl_ci = bootstrap(delta, strata)
    return {
        "delta_sr_pp": float(sr), "delta_spl_pp": float(spl),
        "sr_ci95_pp": sr_ci, "spl_ci95_pp": spl_ci,
        "rescued": rescued, "lost": lost, "net_successes": len(rescued) - len(lost),
        "meets_removal_rule": bool(sr >= -1. and spl >= 0.),
        "ci_excludes_loss_beyond_thresholds": sr_ci[0] >= -1. and spl_ci[0] >= 0.,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    entries = read(args.manifest)["episodes"]
    keys = [item["episode_id"] for item in entries]
    assert len(keys) == len(set(keys)) == 1839
    strata = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(entries):
        strata[row["scene"]][row["trajectory"]].append(i)
    trained, raw, training, metrics = {}, {}, {}, {}
    for arm in ARMS:
        folder = args.output / "paired" / arm
        status = read(folder / "train/status.json")
        updates = [json.loads(line) for line in (folder / "train/updates.jsonl").read_text().splitlines()]
        assert status["status"] == "complete" and len(updates) == status["optimizer_updates"] == 200
        assert status["envs"] == 8 and status["rollouts"] == 1600 and status["gradient_accumulation"] == 1
        assert all(row["update"] == i and row["rollouts"] == 8*i and len(row["episode_ids"]) == 8
                   for i, row in enumerate(updates, 1))
        trained[arm] = [row["episode_ids"] for row in updates]
        results, = (folder / "eval/results").glob("stats_ep_ckpt_0_*.json")
        raw[arm] = read(results)
        assert set(raw[arm]) == set(keys)
        assert read(folder / "eval/status.json")["status"] == "complete"
        assert all(item["success"] in (0., 1.) and 0. <= item["spl"] <= 1. for item in raw[arm].values())
        assert status["unique_episodes"] == len({key for batch in trained[arm] for key in batch})
        training[arm] = status
        metrics[arm] = {field: float(np.mean([row[field] for row in raw[arm].values()]) * 100)
                        for field in FIELDS}
        metrics[arm]["successful_episodes"] = int(sum(row["success"] for row in raw[arm].values()))
    paired = {arm: compare(raw["G1"], raw[arm], keys, strata) for arm in ARMS[1:]}
    summary = {
        "evaluation_episodes_per_arm": len(keys), "reference_trajectories": sum(map(len, strata.values())),
        "scenes": len(strata), "bootstrap_draws": 10_000, "bootstrap_seed": 170,
        "bootstrap_unit": "Same-scene reference trajectories; keep paired instructions together",
        "same_training_episode_order": trained["G1"] == trained["G2"] == trained["G3"],
        "training": training, "metrics_percent": metrics, "comparisons_against_G1": paired,
        "both_meet_removal_rule": all(item["meets_removal_rule"] for item in paired.values()),
    }
    text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    temporary = args.output / "paired_summary.tmp"
    temporary.write_text(text)
    temporary.replace(args.output / "paired_summary.json")
    print(text, flush=True)


if __name__ == "__main__":
    main()
