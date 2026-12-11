# Environment and benchmark assets

EdgeGeo runs with an external ETP-R1 checkout. The reference ETP-R1 revision is
recorded in [the backbone configuration](../configs/backbone/etp_r1.yaml).

```bash
git clone https://github.com/Cepillar/ETP-R1.git /path/to/ETP-R1
git -C /path/to/ETP-R1 checkout --detach 1570c82c1a6acde9d7d55ad8b9d3f02682152b1f
```

The tested configuration used Python 3.8.20, PyTorch 2.0.1+cu118, NumPy 1.23.5,
Gym 0.21.0, transformers 4.12.5, and Habitat-Lab and headless Habitat-Sim 0.1.7.
An existing compatible ETP-R1 environment can be reused. The
[base Conda environment](../environment.yml) supplies Python, NumPy, and
PyYAML. Set up Habitat and ETP-R1's dependencies following the
[upstream installation guide](https://github.com/Cepillar/ETP-R1/tree/1570c82c1a6acde9d7d55ad8b9d3f02682152b1f#installation),
using builds for Python 3.8 and PyTorch 2.0 or later for the optimizer hook.

For an ETP-R1 environment without TensorFlow, apply the optional compatibility
patch to a clean copy of the pinned revision. This removes imports that the
trainers do not use.

```bash
git -C /path/to/ETP-R1 apply "$PWD/patches/etp_r1-remove-unused-tensorflow.patch"
python -m pip install -e . --no-deps
export EDGEGEO_ETP_R1_ROOT=/path/to/ETP-R1
```

## Data and weights

Paths below are relative to the ETP-R1 root. Use the
[official ETP-R1 extra files](https://huggingface.co/datasets/cepillarskeira/ETP-R1-extra-files/tree/main)
and place licensed Matterport3D scene assets separately.

| Asset | Location |
| --- | --- |
| Matterport3D scenes | `data/scene_datasets/mp3d/<scene>/<scene>.glb` |
| R2R-CE encoded annotations and GT | `data/datasets/R2R_VLNCE_v1-3_preprocessed_xlmr/` |
| RxR-CE encoded guide annotations and GT | `data/datasets/RxR_VLNCE_v0_enc_xlmr/` |
| R2R-CE ETP-R1 policy | `data/logs/checkpoints/release_r2r_grpo/store/ckpt.iter270.pth` |
| RxR-CE ETP-R1 policy | `data/logs/checkpoints/release_rxr_grpo/store/ckpt.iter1320.pth` |
| Joint model initialization | `pretrained/r2r_rxr_ce/mlm.sap_habitat_depth/store2/model_step_367500.pt` |
| Waypoint weights | `data/wp_pred/check_cwp_bestdist_hfov90` or `check_cwp_bestdist_hfov63` in the same folder |
| DDPPO depth encoder | The `MODEL.DEPTH_ENCODER.ddppo_checkpoint` path from the native ETP-R1 config |

R2R trains on the `_90` annotations and evaluates on the default
`val_unseen` annotations. RxR uses the encoded guide instructions and
ground-truth files, with all available languages by default. The native task
config supplies the camera field of view, depth range, and agent dimensions.

`--dry-run` resolves the EdgeGeo settings without importing Habitat.
`--check-config` loads the native Habitat configuration and registers the
datasets. A regular invocation checks the required asset paths before
initializing the trainer.
