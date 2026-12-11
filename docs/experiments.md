# Training and paired evaluation

## Geometry initialization and adaptation

1. Train DUNE3D on synthetic point-to-box distances or use a compatible
   `best_dune3d.pt`. The box half extents match the Habitat agent radius and
   half height for the chosen benchmark.
2. Load the task's released ETP-R1 checkpoint. Freeze its parameters and run
   native online imitation training, updating DUNE3D and the geometry fusion
   branch. The zero-initialized residual starts with the original candidate
   features. Each optimizer update consumes one rollout per environment.
3. Evaluate the released ETP-R1 policy and the adapted policies on the same
   episode IDs, seed, split, and low-level control configuration. Compare
   SR, OSR, SPL, navigation error, and path length using the original
   per-episode result JSON.

The R2R-CE config defaults to 800 updates, 8 rollout environments, and a
500-update warmup. `--envs 32` changes the rollout batch size. Record
optimizer updates and collected rollouts separately when comparing runs.
The RxR-CE config uses one environment and two updates for the initial
interface smoke test.

## Geometry modes

| Mode | Evaluation |
| --- | --- |
| `baseline` | Released ETP-R1, with no EdgeGeo checkpoint |
| `view` | Candidate direction's camera view, with points grouped by distance along the edge |
| `corridor` | Same view and distance bins, with a lateral crop around the candidate edge |

`geometry.history` controls the number of prior depth panoramas retained per
episode. They are backprojected into the same Habitat world frame and encoded
as a separate source. The initial experiment configs use `history: 0`.

```bash
python scripts/evaluate.py --config configs/r2r/eval.yaml --sampling baseline \
  --manifest manifests/r2r/val_unseen_dev1000.json \
  --output outputs/r2r-baseline-eval1000

python scripts/evaluate.py --config configs/rxr/eval.yaml --sampling baseline \
  --episodes 1 --output outputs/rxr-baseline-smoke
```

For a paired RxR-CE comparison, provide a fixed
[episode manifest](../manifests/rxr/README.md). Train separate adapters for the
`view` and `corridor` comparisons and select the matching mode during eval.

## Resume and outputs

```bash
python scripts/train.py --config configs/r2r/train.yaml --envs 32 \
  --resume outputs/r2r-corridor/adapter.step200.pt \
  --output outputs/r2r-corridor-resume
```

The optimizer, scheduler, and gradient scaler are restored with the adapter.
Resume continues the update budget in a new output directory and restarts
Habitat's rollout iterator. A legacy checkpoint without a rollout counter
requires `--prior-rollouts` with the recorded count. Keep the same benchmark,
sampling mode, geometry settings, and warmup when resuming.

Training records `updates.jsonl`, `status.json`, and
`adapter.step<iteration>.pt`. Evaluation records `planner.jsonl` and
per-episode metrics under `results/`. Keep these files in the run directory
along with the resolved settings and the input episode manifest.
