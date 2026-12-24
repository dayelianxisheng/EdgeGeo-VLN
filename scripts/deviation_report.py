"""Audit passive detection against the complete, unmodified ETPNav outcomes."""
from collections import Counter, defaultdict
import gzip
import json
import math

import numpy as np

from edgegeo.experiments.results import read_json, summarize
from edgegeo.methods.persistent_deviation import partition, smooth, threshold
from scripts.recovery_report import read_metrics


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def manifest(root, split):
    path = root/"data/datasets/R2R_VLNCE_v1-2_preprocessed_BERTidx"/split/(split+"_bertidx.json.gz")
    with gzip.open(path, "rt") as stream:
        return json.load(stream)["episodes"]


def audit_data(root):
    fit = manifest(root, "train")
    val = manifest(root, "val_unseen")
    parts = partition(fit)
    with gzip.open(root/"data/datasets/R2R_VLNCE_v1-2_preprocessed/train/train_gt.json.gz", "rt") as fp:
        gt = json.load(fp)
    if (len(fit) != 10819 or len(val) != 1839 or {str(e["episode_id"]) for e in fit} != gt.keys()
            or {e["scene_id"] for e in fit} & {e["scene_id"] for e in val}):
        raise ValueError("Unexpected train/val populations")
    for scene in {e["scene_id"] for e in fit+val}:
        file = root/"data/scene_datasets"/scene
        if not file.is_file() or not file.with_suffix(".navmesh").is_file():
            raise ValueError("Missing scene or navmesh: "+scene)
    routes = {}
    for e in fit:
        key = str(e["episode_id"])
        routes[key] = (e["scene_id"], e["trajectory_id"])
        ref = np.asarray(gt[key]["locations"])
        if (not len(ref) or not np.isfinite(ref).all() or ref.shape[1] != 3 or
                np.linalg.norm(ref[0]-np.array(e["start_position"])) > .1):
            raise ValueError("Invalid train reference "+key)
    a,b = [{routes[i] for i in ids} for ids in parts.values()]
    if a & b:
        raise ValueError("Calibration route leakage")
    return dict(fit=len(parts["fit"]), calibration=len(parts["calibration"]),
                fit_routes=len(a), calibration_routes=len(b), val_unseen=len(val))


def operating_point(traces, reference, cut):
    if traces.keys() != reference.keys():
        raise ValueError("Missing episodes, including any immediate STOP")
    counts = Counter()
    steps = []
    for ep, row in traces.items():
        success = bool(reference[ep]["success"])
        alarm = next((i+1 for i,x in enumerate(row["smoothed"]) if cut is not None and x > cut), None)
        counts[("false_positive" if success else "true_positive") if alarm else
               ("true_negative" if success else "false_negative")] += 1
        if alarm and not success:
            steps.append(alarm)
    tp, fp, fn, tn = (counts[k] for k in ("true_positive","false_positive","false_negative","true_negative"))
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, alarms=tp+fp,
                failure_recall=tp/(tp+fn) if tp+fn else None,
                false_positive_rate=fp/(fp+tn) if fp+tn else None,
                precision=tp/(tp+fp) if tp+fp else None,
                median_first_true_alarm_step=float(np.median(steps)) if steps else None)


def traces_by_id(path):
    rows = {}
    for r in lines(path):
        key = r["episode"]
        if (key in rows or not all(math.isfinite(x) for x in r["margins"]) or
                r["smoothed"] != smooth(r["margins"]) or r["maximum"] != max(r["smoothed"], default=None)
                or [m["step"] for m in r["moves"]] != list(range(1,len(r["margins"])+1))
                or len(r["moves"]) > 14):
            raise ValueError("Invalid observer trace "+key)
        rows[key] = r
    return rows


def audit(directory, root, baseline, smoke=False):
    train, ev = directory/"train", directory/"eval"
    updates = lines(train/"updates.jsonl")
    fit = manifest(root, "train")
    split = partition(fit)
    cal = read_json(train/"calibration.json")
    crows = traces_by_id(train/"calibration_scores.jsonl")
    if (read_json(train/"partition.json") != split or cal["alpha"] != .1 or
            cal["maxima"] != {i:r["maximum"] for i,r in crows.items()} or
            not crows.keys() <= set(split["calibration"]) or
            not smoke and crows.keys() != set(split["calibration"])):
        raise ValueError("Invalid calibration sample")
    maxima = [cal["maxima"][i] for i in cal["successful"]]
    cut = threshold(maxima,.10) if maxima else None
    if cut != cal["threshold"] or (not smoke and cut is None):
        raise ValueError("Threshold mismatch")
    used = [e for row in updates for e in row["episodes"]]
    if (len(updates) != (1 if smoke else 500) or not set(used) <= set(split["fit"]) or
            any(u["update"] != n or u["rollouts"] != n*8 or len(set(u["episodes"])) != 8
                or not 0 < u["grad_norm"] < math.inf or not math.isfinite(u["loss"])
                or u["peak_mib"] > 40000 for n,u in enumerate(updates,1))):
        raise ValueError("Wrong training split, gradient, memory or budget")
    supervision = lines(train/"supervision.jsonl")
    labels = defaultdict(list)
    by_step = defaultdict(list)
    for r in supervision:
        if len(r["labels"]) != len(r["moves"]):
            raise ValueError("Missing label")
        by_step[r["update"]].append(r["episode"])
        for v in r["labels"]:
            future = v["future"]
            y = int(v["distance"] > 2 and 2*sum(d > 2 for d in future) >= len(future))
            if len(future) not in (0,3,4,5) or v["lost"] != y:
                raise ValueError("Bad persistence label")
            labels[r["update"]].append(y)
    for u in updates:
        k = u["update"]
        if (sorted(by_step[k]) != sorted(u["episodes"]) or u["supervised"] != len(labels[k])
                or u["lost"] != sum(labels[k])):
            raise ValueError("Supervision count mismatch")
    rows, agg = read_metrics(ev/"result")
    averages = summarize(rows)
    if len(rows) != (8 if smoke else 1839) or any(abs(averages[k]-agg[k]) > 1e-5 for k in averages):
        raise ValueError("Wrong evaluation size or aggregate")
    traces = traces_by_id(ev/"decisions.jsonl")
    for r in traces.values():
        first = next((j+1 for j,z in enumerate(r["smoothed"]) if cut is not None and z > cut), None)
        if r["threshold"] != cut or r["first_alarm"] != first:
            raise ValueError("Online alarm did not match calibrated rule")
    ref, _ = read_metrics(baseline)
    if not smoke and rows != ref:
        raise ValueError("Passive trajectories differ from official evaluation")
    unique = set(used)
    routes = {(e["scene_id"], e["trajectory_id"]) for e in fit if str(e["episode_id"]) in unique}
    return dict(parameters=read_json(train/"recovery.json")["trainable_parameters"],
                updates=len(updates), train_rollouts=len(used), train_unique=len(set(used)),
                train_routes=len(routes), train_scenes=len({s for s,_ in routes}),
                supervised=sum(u["supervised"] for u in updates), lost=sum(u["lost"] for u in updates),
                calibration=len(crows), calibration_success=len(maxima), threshold=cut,
                evaluation=len(rows), avg=averages, identical_to_baseline=rows == ref,
                no_move=sum(not r["moves"] for r in traces.values()),
                primary=operating_point(traces,rows,cut),
                secondary={str(a):operating_point(traces,rows,threshold(maxima,a))
                           for a in (.01,.05) if maxima})
