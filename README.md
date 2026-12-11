# EdgeGeo-VLN

EdgeGeo-VLN is a depth-geometry adapter for ETP-R1 high-level planning on
R2R-CE and RxR-CE. It lifts depth to 3D, builds near, middle, and far geometry
tokens for each local candidate edge, and uses the instruction to read those
tokens. A learned residual updates the candidate feature before topological
action scoring.

![EdgeGeo geometry branch](assets/edgegeo-architecture.png)

## Quick start

Set up the ETP-R1 environment, checkpoints, and benchmark assets using the
[installation guide](docs/setup.md). Run commands from the EdgeGeo-VLN root.

```bash
python -m pip install -e . --no-deps
export EDGEGEO_ETP_R1_ROOT=/path/to/ETP-R1

python scripts/train.py --config configs/r2r/train.yaml --check-config
python scripts/evaluate.py --config configs/rxr/eval.yaml --check-config
```

Geometry initialization uses the Habitat agent half extents. The script
writes a DUNE3D checkpoint from analytic point-to-box distance supervision.

```bash
python scripts/pretrain_dune3d.py --half-extents 0.10 0.10 0.75 \
  --output outputs/dune3d-r2r
python scripts/pretrain_dune3d.py --half-extents 0.18 0.18 0.44 \
  --output outputs/dune3d-rxr
```

Use the task's matching geometry checkpoint for adaptation and the
resulting adapter checkpoint for evaluation.

```bash
python scripts/train.py --config configs/r2r/train.yaml \
  --dune-checkpoint outputs/dune3d-r2r/best_dune3d.pt \
  --output outputs/r2r-corridor

python scripts/evaluate.py --config configs/r2r/eval.yaml \
  --checkpoint outputs/r2r-corridor/adapter.step800.pt \
  --manifest manifests/r2r/val_unseen_dev1000.json \
  --output outputs/r2r-corridor-eval1000
```

For RxR-CE, use `configs/rxr/train.yaml` and `configs/rxr/eval.yaml` with
`outputs/dune3d-rxr/best_dune3d.pt`. The RxR-CE training config has a
two-update smoke budget. See the [experiment guide](docs/experiments.md) for
paired evaluation and resume commands.

## Repository layout

| Path | Contents |
| --- | --- |
| `edgegeo/dune3d.py` | Dual distance features and the analytic box reference |
| `edgegeo/geometry.py` | Depth lifting, visibility, and per-edge segmentation |
| `edgegeo/fusion.py` | Candidate- and instruction-conditioned geometry readout |
| `edgegeo/adapters/etp_r1.py` | ETP-R1 graph integration and Habitat dataset registration |
| `scripts/` | Geometry pretraining, adapter training, and evaluation entry points |
| `configs/` | Backbone pin and benchmark-specific settings |
| `manifests/` | Episode selection for deterministic paired evaluation |

Third-party notices are in [LICENSE](LICENSE).
