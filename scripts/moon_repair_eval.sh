#!/usr/bin/env bash
set -eo pipefail
out="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$out"
test ! -e queue.log
exec > >(tee -a "$out/queue.log") 2>&1
trap 'rc=$?; echo "$(date -Is) EXIT code=$rc"; echo "$rc" >"$out/exit_code.tmp"; mv "$out/exit_code.tmp" "$out/exit_code"' EXIT
echo "$(date -Is) START host=$(hostname) user=$(id -un) cwd=$out pid=$$ tmux=edgegeo103/moonrepair01 fresh revision=$(cat "$out/revision.txt")"
sha256sum --quiet -c snapshot.sha256
source ./environment.sh
set -x
op=(failure_recovery/moon_repair --phase eval --checkpoint "$out/inputs/manifest.json")
python -m unittest discover -s tests -p test_moon_repair.py
python scripts/experiment.py check "${op[@]}" --id combined01
base=outputs/failure_recovery/moon_repair
python scripts/experiment.py run "${op[@]}" --id combined01_smoke --smoke
python - <<'PY'
import json
from pathlib import Path
from scripts.recovery_report import read_metrics,check_traces
from edgegeo.experiments.results import read_json,summarize
d=Path("outputs/failure_recovery/moon_repair/combined01_smoke/eval")
rows,agg=read_metrics(d/"result")
trace=[json.loads(x) for x in (d/"decisions.jsonl").read_text().splitlines()]
cut=read_json(d/"plan.json")["variant"]["threshold"]
eligible,events=check_traces(trace,rows,cut)
s=read_json(d/"recovery.json")
assert len(rows)==8 and eligible and s["iterations"]==s["trainable_parameters"]==0
assert len(events)==s["counts"].get("interventions",0) and s["peak_mib"]<40000
assert all(abs(v-agg[k]) < 1e-5 for k,v in summarize(rows).items())
print("smoke passed",s)
PY
echo "$(date -Is) formal eval"
python scripts/experiment.py run "${op[@]}" --id combined01
python scripts/recovery_report.py --baseline "$out/baseline" --eval "$base/combined01/eval" \
  --routes "$EDGEGEO_ETPNAV_ROOT/data/datasets/R2R_VLNCE_v1-2_preprocessed_BERTidx/val_unseen/val_unseen_bertidx.json.gz" \
  --out "$out/combined01.paired.json"
