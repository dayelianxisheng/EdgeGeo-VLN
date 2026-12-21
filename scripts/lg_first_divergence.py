"""Audit paired closed-loop choices. Matching prefixes do not guarantee identical poses."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def load(folder):
    result, = (folder / "results").glob("stats_ep_ckpt_0_*.json")
    metrics = json.loads(result.read_text())
    paths = defaultdict(list)
    with (folder / "planner.jsonl").open() as stream:
        for line in stream:
            step = json.loads(line)
            paths[str(step["episode_id"])].append(step)
    if set(metrics) != set(paths):
        raise ValueError("Missing or extra planner episode IDs")
    return metrics, paths


def group(step):
    if step["choice"] == "STOP":
        return "stop"
    return "direct" if any(d["id"] == step["choice"] for d in step["direct"]) else "other"


def audit(root, target):
    a, pa = load(root / "local")
    b, pb = load(root / target)
    if set(a) != set(b):
        raise ValueError("Unpaired episode IDs")
    groups = defaultdict(lambda: dict(count=0, rescued=0, lost=0, matched=0,
                                      matched_rescued=0, matched_lost=0))
    rows = []
    for key in sorted(a):
        diff = int(b[key]["success"]) - int(a[key]["success"])
        kind, matched = "same", False
        for n, (x, y) in enumerate(zip(pa[key], pb[key]), 1):
            if x["choice"] == y["choice"]:
                continue
            kind = group(x) + "_to_" + group(y)
            left, right = [{p["id"]: p["raw"] for p in s["direct"]} for s in (x, y)]
            gap = max((abs(left[k] - right[k]) for k in left), default=0.) if left.keys() == right.keys() else None
            matched = x["native"] == y["native"] and gap is not None and gap < 1e-3
            rows.append(dict(episode_id=key, step=n, change=kind, success_delta=diff,
                             matched=matched, max_raw_gap=gap, local=x, target=y))
            break
        else:
            if len(pa[key]) != len(pb[key]):
                kind = "prefix_only"
        g = groups[kind]
        g["count"] += 1
        g["matched"] += int(matched)
        for name, flag in (("rescued", diff == 1), ("lost", diff == -1)):
            g[name] += int(flag)
            g["matched_" + name] += int(matched and flag)
    return dict(reference="local", target=target, episodes=len(a), groups=groups, divergences=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval_dir", type=Path)
    parser.add_argument("--target", default="both")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.eval_dir, args.target)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["groups"], indent=2))
