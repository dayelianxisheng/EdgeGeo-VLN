#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
out=$(dirname "$repo")
root=$(cd "$out/../.." && pwd)
prior="$root/experiments/166_supervised_geometry_progress_20261218"
pretrained="$root/experiments/58_geometry_modality/outputs/stage_a_s58_20261127/best_dune3d.pt"
smoke="$root/experiments/161_high_level_progress_fit_20261218/smoke_eval.manifest.json"
py=${EDGEGEO_PYTHON:-"$HOME/miniconda3/envs/etpr1/bin/python"}
mode=$1
case "$mode" in smoke|paired) ;; *) exit 2 ;; esac
export EDGEGEO_ETP_R1_ROOT="$root" EDGEGEO_GPU_CAP_MIB=21000 PYTHONPATH="$repo:$root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 MAGNUM_LOG=quiet GLOG_minloglevel=2
cd "$root"
exec >>"$out/$mode.log" 2>&1
started=$(date -Is)
phase=preflight
monitor=
state() {
    local code=
    if (( $# > 1 )); then code=$2; fi
    printf 'state=%s\nphase=%s\nstarted=%s\nupdated=%s\nexit_code=%s\n' "$1" "$phase" "$started" "$(date -Is)" "$code" >"$out/$mode.tmp"
    mv "$out/$mode.tmp" "$out/$mode.status"
}
finish() {
    local code=$?
    if [[ -n "$monitor" ]]; then kill "$monitor" 2>/dev/null || true; fi
    if ((code)); then state failed "$code"; else state complete 0; fi
}
trap finish EXIT
state running
echo "[$started] $(hostname) $mode tmux=edgegeo103/geometry_ablation"
(cd "$repo" && sha256sum -c --quiet "$out/source.sha256")
(cd "$prior" && sha256sum -c --quiet manifests.sha256)
"$py" - "$out" "$repo" <<'PY'
from pathlib import Path
import sys, yaml
out, repo = map(Path, sys.argv[1:])
for name in ("train", "eval"):
    cfg = yaml.safe_load((repo / f"configs/r2r/{name}.yaml").read_text())
    cfg["task_config"] = str(repo / "configs/r2r/task.yaml")
    if name == "train":
        cfg["train"].update(iterations=200, save_every=50, warmup=20)
    else:
        cfg["envs"] = 4
    path = out / f"{name}.yaml"
    if not path.exists():
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    else:
        assert yaml.safe_load(path.read_text()) == cfg
PY
nvidia-smi -i 0 --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -lms 2500 >"$out/$mode.gpu.csv" &
monitor=$!
if [[ "$mode" == smoke ]]; then
    sha256sum "$pretrained" "$root/data/logs/checkpoints/release_r2r_grpo/store/ckpt.iter270.pth" >"$out/initial_weights.sha256"
    iterations=2
    warmup=0
    eval_set="$smoke"
else
    grep -q '^state=complete$' "$out/smoke.status"
    sha256sum -c --quiet "$out/initial_weights.sha256"
    iterations=200
    warmup=20
    eval_set="$prior/eval.manifest.json"
fi
for arm in G1 G2 G3; do
    phase="train_$arm"
    state running
    flag=none
    init=(--dune-checkpoint "$pretrained")
    if [[ "$arm" == G2 ]]; then flag=analytic; init=(); fi
    if [[ "$arm" == G3 ]]; then flag=linear; fi
    dest="$out/$mode/$arm"
    "$py" -u "$repo/scripts/train.py" --config "$out/train.yaml" --output "$dest/train" \
        --manifest "$prior/train.manifest.json" --envs 8 --iterations "$iterations" --warmup "$warmup" \
        --geometry-query full --corridor-layout single --geometry-ablation "$flag" "${init[@]}"
done
"$py" - "$out/$mode" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
a, b, c = [json.loads((path / group / "train/initial_parameters.sha256.json").read_text())
           for group in ("G1", "G2", "G3")]
assert a["fusion."] == b["fusion."] and a["dune."] == c["dune."]
PY
for arm in G1 G2 G3; do
    phase="eval_$arm"
    state running
    flag=none
    if [[ "$arm" == G2 ]]; then flag=analytic; fi
    if [[ "$arm" == G3 ]]; then flag=linear; fi
    dest="$out/$mode/$arm"
    "$py" -u "$repo/scripts/evaluate.py" --config "$out/eval.yaml" --output "$dest/eval" \
        --manifest "$eval_set" --checkpoint "$dest/train/adapter.step$iterations.pt" \
        --geometry-query full --corridor-layout single --geometry-ablation "$flag"
done
if [[ "$mode" == paired ]]; then
    phase=compare
    state running
    "$py" "$repo/scripts/geometry_ablation_report.py" --output "$out" --manifest "$eval_set"
fi
phase=done
(cd "$out" && find "$mode" -type f \( -name 'updates.jsonl' -o -name 'adapter.step*.pt' \
    -o -name 'stats_ep_ckpt_0_*.json' -o -name 'status.json' -o -name 'initial_parameters.sha256.json' \) -print0 \
    | sort -z | xargs -0 sha256sum >"$mode.results.sha256")
