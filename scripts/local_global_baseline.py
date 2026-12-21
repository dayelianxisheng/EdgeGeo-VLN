"""Run one explicit R2R-CE stage. Default only checks inputs and prints commands."""

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from geometry_ablation_report import compare, read

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from edgegeo.io import sha256, write_json
from edgegeo.settings import resolve

ARMS = ("local", "global", "both")


def check_stock(result_path, settings_path, expected_settings, entries):
    if read(settings_path) != expected_settings:
        raise ValueError(f"Original R1 settings differ from the evaluated protocol: {settings_path}")
    rows = read(result_path)
    if set(rows) != {str(row["episode_id"]) for row in entries}:
        raise ValueError(f"Original R1 episode IDs differ from the evaluation manifest: {result_path}")
    for episode, metrics in rows.items():
        if (metrics["success"] not in (0, 1) or not 0 <= metrics["spl"] <= metrics["success"]
                or not math.isfinite(metrics["path_length"]) or metrics["path_length"] < 0):
            raise ValueError(f"Invalid original R1 metrics for episode {episode}: {result_path}")


def store_stock(folder, result_path, settings_path, manifest_path, episodes):
    result = folder / "results" / "stats_ep_ckpt_0_reused.json"
    result.parent.mkdir(parents=True)
    shutil.copyfile(result_path, result)
    shutil.copyfile(settings_path, folder / "settings.json")
    write_json(folder / "status.json", {
        "status": "complete",
        "episodes": episodes,
        "result_json": str(result),
        "reused": True,
        "source": {
            name: {"path": str(path), "sha256": sha256(path)}
            for name, path in (
                ("results", result_path), ("settings", settings_path), ("manifest", manifest_path)
            )
        },
    })


def report(folder, entries, training, steps):
    keys = [str(row["episode_id"]) for row in entries]
    strata = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(entries):
        strata[row["scene"]][row["trajectory"]].append(i)
    raw, metrics, order = {}, {}, None
    for arm in ("stock",) + ARMS:
        run = folder / arm
        path, = (run / "results").glob("stats_ep_ckpt_0_*.json")
        rows = read(path)
        eval_status = read(run / "status.json")
        if set(rows) != set(keys) or eval_status["status"] != "complete":
            raise ValueError(f"Incomplete evaluation in {run}")
        raw[arm] = rows
        metrics[arm] = {field: 100 * sum(rows[k][field] for k in keys) / len(keys)
                        for field in ("success", "spl")}
        if arm == "stock":
            if eval_status.get("reused"):
                metrics[arm]["reused_source"] = eval_status["source"]
            continue
        source = training / arm
        status = read(source / "status.json")
        updates = [json.loads(line) for line in (source / "updates.jsonl").read_text().splitlines()]
        ids = [u["episode_ids"] for u in updates]
        if (status["status"] != "complete" or len(ids) != steps or status["optimizer_updates"] != steps
                or status["gradient_accumulation"] != 1 or status["rollouts"] != steps * 8
                or any(len(batch) != 8 for batch in ids) or (order is not None and ids != order)):
            raise ValueError(f"Unmatched training budget or order in {source}")
        order = ids
        for head in (("local", "global") if arm == "both" else (arm,)):
            if not any(u[head + "_head_grad_l1"] > 0 for u in updates):
                raise ValueError(f"No gradient for {arm}/{head}")
        metrics[arm]["source_training"] = status
    pairs = {}
    for target, ref in [("local","stock"), ("global","stock"), ("both","stock"),
                        ("both","local"), ("both","global")]:
        change = compare(raw[ref], raw[target], keys, strata)
        for k in ("meets_removal_rule", "ci_excludes_loss_beyond_thresholds"):
            change.pop(k)
        shared = [k for k in keys if raw[target][k]["success"] and raw[ref][k]["success"]]
        change.update(rescued_count=len(change["rescued"]), lost_count=len(change["lost"]),
                      shared_successes=len(shared),
                      shared_path_delta_m=(sum(raw[target][k]["path_length"] - raw[ref][k]["path_length"]
                                               for k in shared) / len(shared) if shared else None))
        pairs[f"{target}-vs-{ref}"] = change
    result = dict(episodes_per_arm=len(keys), routes=sum(map(len, strata.values())),
                  metrics_percent=metrics, pairs=pairs, bootstrap_by="scene-stratified trajectory")
    (folder / "paired.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["smoke", "dev", "unseen"])
    p.add_argument("--root", type=Path, required=True, help="103 ETP-R1 with existing frozen inputs")
    p.add_argument("--output", type=Path, required=True, help="New workspace, shared by all stages")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    root, out = a.root.resolve(strict=True), a.output.resolve()
    exp = root / "experiments"
    train = exp / "166_supervised_geometry_progress_20261218/train.manifest.json"
    dune = exp / "58_geometry_modality/outputs/stage_a_s58_20261127/best_dune3d.pt"
    train_cfg = exp / "170_geometry_ablation_20261218/train.yaml"
    unseen = exp / "192_r1_safe_unseen_20261220.retry01"
    seen = exp / "204_local_map_20261221.retry02"
    stage = a.stage
    eval_cfg = (unseen if stage == "unseen" else exp / "173_obstacle_penalty_dev_20261219.retry02") / "eval.yaml"
    manifest = (unseen if stage == "unseen" else seen) / (stage + ".manifest.json")
    for path in (train, train_cfg, eval_cfg, manifest, dune):
        if not path.is_file():
            raise FileNotFoundError(path)
    eval_manifest = read(manifest)
    entries = eval_manifest["episodes"]
    train_entries = read(train)["episodes"]
    for rows, count in [(entries, {"smoke":8, "dev":200, "unseen":1839}[stage]), (train_entries,9738)]:
        if len(rows) != count or len({str(r["episode_id"]) for r in rows}) != count:
            raise ValueError("Unexpected or duplicate manifest entries")
    routes = lambda rows: {(r["scene"], r["trajectory"]) for r in rows}
    if routes(entries) & routes(train_entries):
        raise ValueError("Train/evaluation reference trajectory overlap")
    stock = None
    if stage != "smoke":
        expected = resolve(eval_cfg, root, sampling="baseline")
        if eval_manifest["split"] != expected["split"]:
            raise ValueError("Evaluation manifest split differs from the evaluation settings")
        if stage == "dev":
            directory = seen / "eval-stock"
            status = read(directory / "status.json")
            if status["status"] != "complete" or status["episodes"] != len(entries):
                raise ValueError("Exp204 original R1 development evaluation is incomplete")
            stock = (directory / "results/stats_ep_ckpt_0_val_seen_r0_w1.json",
                     directory / "settings.json")
        else:
            stock = (unseen / "stock.json", unseen / "stock.settings.json")
        check_stock(*stock, expected, entries)
    steps, warmup = (2, 1) if stage == "smoke" else (200, 20)
    training = out / ("smoke" if stage == "smoke" else "dev") / "train"
    folder = out / stage / "eval"
    env = dict(os.environ, EDGEGEO_ETP_R1_ROOT=str(root), PYTHONPATH=f"{REPO}:{root}",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               MAGNUM_LOG="quiet", GLOG_minloglevel="2")
    env.setdefault("EDGEGEO_GPU_CAP_MIB", "21000")
    if a.execute and stage == "unseen":
        for arm in ARMS:
            checkpoint = training / arm / "adapter.step200.pt"
            if not checkpoint.is_file() or not (out / "dev/eval/paired.json").is_file():
                raise ValueError("Complete the matched dev comparison before running unseen")
    if a.execute:
        (out / stage).mkdir(parents=True, exist_ok=False)

    def run(script, config, ids, dest, options):
        cmd = list(map(str, [sys.executable, "-u", REPO / "scripts" / script, "--config", config,
                            "--manifest", ids, "--output", dest] + options))
        print(shlex.join(cmd), flush=True)
        if a.execute:
            with (out / stage / "run.log").open("a") as log:
                print(shlex.join(cmd), file=log, flush=True)
                subprocess.run(cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    def flags(arm):
        return ["--geometry-query","full","--corridor-layout","single","--geometry-ablation","move-lg-" + arm]

    if stage != "unseen":
        for arm in ARMS:
            run("train.py", train_cfg, train, training / arm, flags(arm) +
                ["--iterations",steps,"--warmup",warmup,"--envs",8,"--dune-checkpoint",dune])
    if stock is None:
        run("evaluate.py", eval_cfg, manifest, folder / "stock", ["--sampling","baseline"])
    else:
        print(f"Reuse original ETP-R1 results from {stock[0]}", flush=True)
        if a.execute:
            store_stock(folder / "stock", *stock, manifest, len(entries))
    for arm in ARMS:
        run("evaluate.py", eval_cfg, manifest, folder / arm, flags(arm) +
            ["--checkpoint",training / arm / f"adapter.step{steps}.pt"])
    if a.execute:
        report(folder, entries, training, steps)


if __name__ == "__main__":
    main()
