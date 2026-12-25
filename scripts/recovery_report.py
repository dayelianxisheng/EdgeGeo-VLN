"""Closed-loop recovery audit. Takes native raw results, never summary percentages."""
import argparse
import gzip
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edgegeo.experiments.results import compare, read_json


def read_metrics(directory):
    episode, = directory.glob("stats_ep_ckpt_*_val_unseen_r0_w1.json")
    aggregate, = directory.glob("stats_ckpt_*_val_unseen.json")
    return read_json(episode), read_json(aggregate)


def check_traces(trace, ids, threshold):
    seen, events, eligible = set(), {}, set()
    for row in trace:
        ep, step = row["episode"], row["step"]
        if ep not in ids or (ep, step) in seen or not 1 <= step < 15:
            raise ValueError("Invalid trace episode or step")
        seen.add((ep, step))
        eligible.add(ep)
        choices = row["alternatives"]
        if not choices or len(set(choices)) != len(choices) or row["native"] in choices:
            raise ValueError("Invalid recovery alternatives")
        if "fork_values" in row:
            risk, forks, scores = row["failure_probability"], row["fork_values"], row["exit_values"]
            fronts = row["fronts"]
            if (not 0 <= risk <= 1 or set(fronts) != set(forks) or len(scores) != len(choices)
                    or len(fronts) != len(scores) or not all(math.isfinite(x) for x in scores+list(forks.values()))
                    or [o["kind"] for o in row["diagnostics"]["options"]] != ["return"]*len(scores)):
                raise ValueError("Invalid localized alternative")
            best = max(dict.fromkeys(fronts), key=forks.__getitem__)
            if best != row["selected_front"]:
                raise ValueError("Unexpected localization")
            winner = 1 + max((i for i, f in enumerate(fronts) if f == best), key=scores.__getitem__)
            change = ep not in events and risk > threshold
        elif "failure_probability" in row or "moon_margin" in row:
            moon = "moon_margin" in row
            risk = row["moon_margin"] if moon else row["failure_probability"]
            if moon:
                window = row["diagnostics"]["window"]
                if len(window) != min(step,3) or sum(window)/len(window) != risk:
                    raise ValueError("Invalid MOON window")
            weights = row["conditional_probabilities"]
            kinds = [o["kind"] for o in row["diagnostics"]["options"]]
            if (len(weights) != len(choices) or len(kinds) != len(weights)
                    or not math.isfinite(risk) or (not moon and not 0 <= risk <= 1) or not all(0 <= p <= 1 for p in weights)
                    or not math.isclose(sum(weights), 1., abs_tol=1e-5)):
                raise ValueError("Invalid detector or conditional ranking")
            screen = row.get("screen")
            if screen in ("moon_history","moon_fork") and set(kinds)!={"return"}:
                raise ValueError("Local move in a history-only study")
            groups = row["fronts"] if screen == "moon_fork" else kinds
            totals = {k: sum(p for p,t in zip(weights,groups) if t==k) for k in dict.fromkeys(groups)}
            if not set(kinds) <= {"local", "return"} or totals != row["type_probabilities"]:
                raise ValueError("Recovery types disagree with scores")
            kind = max(totals, key=totals.get)
            winner = 1 + max((i for i,t in enumerate(groups) if t == kind), key=weights.__getitem__)
            change = ep not in events and risk > threshold
            if screen == "moon_keep":
                gains=row["break_tie_rescue"]
                if len(gains)!=3 or not all(0<=v<=1 for v in gains) or abs(sum(gains)-1)>1e-5:
                    raise ValueError("Invalid recovery payoff probabilities")
                change = change and gains[2]>gains[0]
        else:
            if "probabilities_keep_first" in row:
                probs = row["probabilities_keep_first"]
                if not math.isclose(sum(probs), 1., abs_tol=1e-5):
                    raise ValueError("Invalid listwise probability sum")
            else:
                probs = [.5] + row["pairwise_retry_probabilities"]
            if len(probs) != len(choices)+1 or not all(0 <= p <= 1 for p in probs):
                raise ValueError("Invalid choice scores")
            winner = probs.index(max(probs))
            change = ep not in events and winner > 0 and probs[winner] >= threshold
        actual = choices[winner-1] if change else row["native"]
        if change != row["changed"] or actual != row["executed"]:
            raise ValueError(f"Intervention mismatch at {ep}/{step}")
        if change:
            options = row.get("diagnostics", {}).get("options")
            events[ep] = dict(step=step, native=row["native"], executed=actual,
                              kind=options[winner-1]["kind"] if options else "return")
    return eligible, events


def report(ref_dir, evaluation, route_file):
    plan = read_json(evaluation / "plan.json")
    state = read_json(evaluation / "status.json")
    if (state["state"] != "complete" or plan.get("smoke") or plan["phase"] != "eval"
            or plan["settings"]["split"] != "val_unseen" or plan["settings"]["episodes"] != 1839):
        raise ValueError("Requires a complete R2R-CE val_unseen evaluation")
    with gzip.open(route_file, "rt") as f:
        paths = json.load(f)["episodes"]
    ids = {str(row["episode_id"]): (str(row["trajectory_id"]), row["scene_id"]) for row in paths}
    if len(paths) != len(ids) or len(ids) != 1839:
        raise ValueError("Expected all 1839 distinct validation instruction IDs")
    ref, previous = read_metrics(ref_dir)
    trial, current = read_metrics(evaluation/"result")
    compare(ref, ref, ids, previous)
    stats = compare(trial, ref, ids, current)
    counts = read_json(evaluation/"recovery.json")["counts"]
    trace = evaluation/"decisions.jsonl"
    rows = [json.loads(s) for s in trace.read_text().splitlines()] if trace.exists() else []
    eligible, events = check_traces(rows, ids, plan["variant"]["threshold"])
    if len(events) != counts.get("interventions", 0) or len(rows) != counts.get("eligible", 0):
        raise ValueError("Trace disagrees with recovery counters")

    def group(members):
        gain = sorted(members.intersection(stats["rescued_ids"]))
        loss = sorted(members.intersection(stats["regressed_ids"]))
        return dict(episodes=len(members), rescued=len(gain), regressed=len(loss),
                    net=len(gain)-len(loss), rescued_ids=gain, regressed_ids=loss,
                    extra_distance_m=math.fsum(trial[i]["path_length"] - ref[i]["path_length"]
                                               for i in members),
                    spl_contribution_pp=100 * math.fsum(trial[i]["spl"] - ref[i]["spl"]
                                                        for i in members) / len(ids))

    stats.update(name=plan["name"], policy_sha256=plan["policy_sha256"],
                 eligible_episodes=len(eligible), eligible_decisions=len(rows),
                 trigger_rate=len(events)/len(ids), event_count=len(events),
                 trigger_rate_when_eligible=len(events)/len(eligible) if eligible else None,
                 triggered=group(set(events)), untriggered=group(set(ids)-set(events)),
                 by_kind={kind:group({e for e,x in events.items() if x["kind"] == kind})
                          for kind in ("local","return")}, events=events)
    if plan["variant"].get("method") in {"hfr_split", "repair_split", "localize_split", "moon_repair","moon_history","moon_keep","moon_fork"}:
        # Evaluate the detector against the original policy only before any divergence.
        negatives = sum(1 for value in ref.values() if value["success"])
        hits = sum(1 for ep in events if not ref[ep]["success"])
        stats["detection_vs_reference"] = dict(
            triggered_on_failure=hits, triggered_on_success=len(events)-hits,
            missed_failures=len(ids)-negatives-hits,
            precision=hits/len(events) if events else None,
            recall=hits/(len(ids)-negatives) if len(ids)>negatives else None,
            false_positive_rate=(len(events)-hits)/negatives if negatives else None)
        bins = {}
        done = set()
        for row in rows:
            ep = row["episode"]
            if ep in done:
                continue
            key = "one" if len(row["alternatives"]) == 1 else "multiple"
            bucket = bins.setdefault(key, dict(decisions=0, interventions=0))
            bucket["decisions"] += 1
            if row["changed"]:
                bucket["interventions"] += 1
                done.add(ep)
        stats["candidate_counts_before_intervention"] = bins
        if plan["variant"].get("method") == "localize_split":
            multiple = {r["episode"] for r in rows if r["changed"] and len(r["fork_values"]) > 1}
            stats["by_fork_count"] = {"multiple": group(multiple), "one": group(set(events)-multiple)}
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Original ETPNav result directory")
    parser.add_argument("--eval", type=Path, required=True, help="Completed recovery eval directory")
    parser.add_argument("--routes", type=Path, required=True, help="val_unseen_bertidx.json.gz")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = report(args.baseline, args.eval, args.routes)
    with args.out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k: data[k] for k in ("name","episodes","routes","event_count","trigger_rate",
                                            "rescued","regressed","net","paired_by_route")}, indent=2))
