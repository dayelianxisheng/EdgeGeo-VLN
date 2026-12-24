"""Serialize recovery studies behind HFR, or two decoupled variants behind the original queue."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edgegeo.experiments.catalog import resolve
from edgegeo.experiments.commands import make_plan
from edgegeo.experiments.results import read_json
from scripts.recovery_report import report

ORDER = ("repair", "localize", "anchor", "belief", "counterplay", "handoff")


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def progress(out):
    log = out / "updates.jsonl"
    if log.exists():
        lines = log.read_text().splitlines()
        if lines:
            return "%d/500 updates" % len(lines)
    log = out / "run.log"
    if log.exists():
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 1024))
            lines = f.read().decode(errors="replace").strip().splitlines()
            if lines:
                return lines[-1][:150]
    return "initializing"


def run_phase(name, phase, directory, log, run_id, smoke=False):
    args = [sys.executable, "scripts/experiment.py", "run", "failure_recovery/" + name,
            "--phase", phase, "--id", run_id]
    if smoke:
        args.append("--smoke")
    if phase == "eval":
        checkpoint = "recovery.step1.pt" if smoke else "recovery.step500.pt"
        args.extend(["--checkpoint", str(directory / "train" / checkpoint)])
    with log.open("x") as stream:
        with subprocess.Popen(args, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT) as proc:
            while True:
                try:
                    code = proc.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    print(now(), name, phase, progress(directory / phase), flush=True)
    if code or read_json(directory / phase / "status.json")["state"] != "complete":
        raise RuntimeError("Failed, inspect " + str(log))


def validate_smoke(directory):
    from scripts.recovery_report import read_metrics, check_traces
    from edgegeo.experiments.results import summarize
    train, ev = directory/"train", directory/"eval"
    u = read_json(train/"updates.jsonl")
    if (u["update"] != 1 or u["rollouts"] != 8 or set(u["terminal_failure"]) != set(u["episodes"])
            or len(u["terminal_failure"]) != 8 or not 0 < u["detector_grad"] < float("inf")):
        raise RuntimeError("Missing or invalid smoke training signals")
    rows, aggregate = read_metrics(ev/"result")
    means = summarize(rows)
    if len(rows) != 8 or any(abs(means[k]-aggregate[k]) > 1e-5 for k in means):
        raise RuntimeError("Invalid smoke metrics")
    trace = [json.loads(line) for line in (ev/"decisions.jsonl").read_text().splitlines()]
    if not trace or any("failure_probability" not in row for row in trace):
        raise RuntimeError("Missing split decisions")
    check_traces(trace, rows, read_json(ev/"plan.json")["variant"]["threshold"])
    print(now(), "smoke verified", directory, "peak_mib", u["peak_mib"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--after-recovery", action="store_true")
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--id", required=True)
    args = parser.parse_args()
    out, prior = args.out.resolve(), args.prior.resolve()
    order = ("hfr_split", "repair_split") if args.after_recovery else ORDER
    if args.after_recovery:
        predecessor = read_json(prior/"queue.json")
        if tuple(predecessor["order"]) != ORDER:
            raise ValueError("Unexpected predecessor queue")
    upstream = Path(os.environ["EDGEGEO_ETPNAV_ROOT"]).resolve()
    routes = upstream / "data/datasets/R2R_VLNCE_v1-2_preprocessed_BERTidx/val_unseen/val_unseen_bertidx.json.gz"
    previous = prior / "repo/outputs/failure_recovery/failure_recovery/hfr500"
    lock = (out / "serial.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out/"queue.json").exists():
        raise FileExistsError("Use a fresh run directory")
    dirs = {v:ROOT/"outputs"/"failure_recovery"/v/args.id for v in order}
    if not routes.is_file() or not (prior/"queue.log").is_file() or any(p.exists() for p in dirs.values()):
        raise ValueError("Missing predecessor or data, or existing run")
    configs = []
    for v, d in dirs.items():
        for phase in ("train", "eval"):
            ckpt = d/"train/recovery.step500.pt" if phase == "eval" else None
            plan = make_plan(resolve("failure_recovery/"+v, phase), upstream, d/phase, checkpoint=ckpt)
            s = plan["settings"]
            if s["envs"] != 8 or s.get("iterations",500) != 500 or s.get("episodes",1839) != 1839 or s.get("gradient_accumulation",1) != 1:
                raise ValueError("Unexpected protocol")
            configs.append(plan)
    atomic(out/"plans.json", configs)
    state = dict(started=now(), pid=os.getpid(), order=order, predecessor=str(prior),
                 groups={n:"queued" for n in order}, results={}, errors={})

    def update(name, phase):
        state.update(current=name, phase=phase, updated=now())
        if name in order:
            state["groups"][name] = phase
        atomic(out/"queue.json", state)
        print(now(), name, phase, flush=True)

    def summarize(name, d):
        result = report(out/"baseline", d/"eval", routes)
        atomic(out/(name+".paired.json"), result)
        if args.after_recovery:
            original = (Path(predecessor["predecessor"])/"repo/outputs/failure_recovery/failure_recovery/hfr500/eval"
                        if name == "hfr_split" else prior/"repo/outputs/failure_recovery/repair/serial500/eval")
            comparison = report(original/"result", d/"eval", routes)
            comparison["reference"] = str(original)
            atomic(out/(name+".vs_parent.json"), comparison)
        t = read_json(d/"train/recovery.json")
        state["results"][name] = dict(updates=t["iterations"], rollouts=t["episodes"],
            parameters=t["trainable_parameters"], SR=100*result["current"]["success"],
            SPL=100*result["current"]["spl"], episodes=result["episodes"],
            triggered=result["event_count"],rescued=result["rescued"], regressed=result["regressed"],
            net=result["net"], triggered_only=result["triggered"])
        print(now(), name, json.dumps(state["results"][name]), flush=True)

    if args.after_recovery:
        update("recovery500", "waiting")
        while True:
            current = read_json(prior/"queue.json")
            if (prior/"exit_code").exists():
                if (current["phase"] not in ("complete", "finished_with_errors")
                        or any(current["groups"][v] not in ("complete","failed") for v in ORDER)):
                    raise RuntimeError("Predecessor was interrupted, refusing to overlap")
                break
            print(now(), "waiting recovery500", current["current"], current["phase"], flush=True)
            time.sleep(30)
    else:
        update("HFR", "waiting")
        while not (prior/"exit_code").exists():
            active = previous/("eval" if (previous/"eval").exists() else "train")
            print(now(), "waiting HFR", active.name, progress(active), flush=True)
            time.sleep(30)
        try:
            if (prior/"exit_code").read_text().strip() != "0":
                raise RuntimeError("Predecessor failed, see predecessor queue.log")
            summarize("HFR", previous)
        except Exception as exc:
            state["errors"]["HFR"] = repr(exc)
            print(now(), repr(exc), flush=True)
    for name, d in dirs.items():
        try:
            if args.after_recovery:
                smoke_id = args.id + "_smoke"
                smoke_dir = d.parent / smoke_id
                for phase in ("train","eval"):
                    update(name,"smoke_"+phase)
                    run_phase(name, phase, smoke_dir, out/(name+".smoke."+phase+".log"), smoke_id, smoke=True)
                validate_smoke(smoke_dir)
            for phase in ("train","eval"):
                update(name,phase)
                run_phase(name, phase, d, out/(name+"."+phase+".log"), args.id)
            update(name,"audit")
            summarize(name,d)
            update(name,"complete")
        except Exception as exc:
            state["errors"][name] = repr(exc)
            print(now(), repr(exc), flush=True)
            update(name,"failed")
    update(None, "finished_with_errors" if state["errors"] else "complete")
    return int(bool(state["errors"]))


if __name__ == "__main__":
    sys.exit(main())
