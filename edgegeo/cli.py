"""Command line entry points shared by R2R-CE and RxR-CE."""

import argparse
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch

from .io import sha256, write_json
from .settings import resolve
from .methods import ABLATIONS


def initialize_upstream(root):
    # ETP-R1 uses paths relative to its own working directory.
    root = Path(root).resolve()
    os.environ["EDGEGEO_ETP_R1_ROOT"] = str(root)
    sys.path.insert(0, str(root))
    os.chdir(root)
    import habitat_extensions  # noqa: F401
    import vlnce_baselines  # noqa: F401
    from .adapters.etp_r1 import register_datasets

    register_datasets()


def manifest_ids(path, split, phase):
    if path is None:
        return None
    manifest = json.loads(path.read_text())
    if manifest.get("split", split) != split:
        raise ValueError("Manifest split differs from the configured split")
    if "episodes" in manifest:
        entries = manifest["episodes"]
    else:
        group = "train" if phase == "train" else "dev"
        entries = [entry for scene in manifest[group].values() for entry in scene]
    ids = [str(entry["episode_id"] if isinstance(entry, dict) else entry) for entry in entries]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Manifest must contain unique, nonempty episode IDs")
    return ids


def native_config(settings, args, ids, phase):
    from vlnce_baselines.config.default import get_config

    config = get_config(settings["upstream_config"])
    config.defrost()
    config.GPU_NUMBERS = 1
    config.SIMULATOR_GPU_IDS = [0]
    config.TORCH_GPU_ID = 0
    config.TORCH_GPU_IDS = [0]
    config.NUM_ENVIRONMENTS = settings["envs"]
    config.local_rank = 0
    config.TASK_CONFIG.SEED = settings["seed"]
    config.TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.ALLOW_SLIDING = True
    config.VIDEO_OPTION = []
    config.MODEL.pretrained_path = settings["joint_pretrain"]
    if config.MODEL.task_type != settings["task"]:
        raise ValueError("Backbone task and EdgeGeo configuration differ")
    if float(config.TASK_CONFIG.SIMULATOR.DEPTH_SENSOR.HFOV) != settings["depth_hfov"]:
        raise ValueError("Backbone and EdgeGeo depth HFOV differ")
    if hasattr(config.MODEL, "WAYPOINT_EVIDENCE"):
        config.MODEL.WAYPOINT_EVIDENCE.enable_pointcloud = False
        config.MODEL.WAYPOINT_EVIDENCE.enable_slots = False
    config.CHECKPOINT_FOLDER = str(args.output)
    config.RESULTS_DIR = str(args.output / "results")
    config.TENSORBOARD_DIR = str(args.output / "tensorboard")
    data = config.TASK_CONFIG.DATASET
    data.TYPE = "EdgeGeo-RxR" if settings["task"] == "rxr" else "EdgeGeo-R2R"
    data.SPLIT = settings["split"]
    data.SUFFIX = settings["suffix"]
    data.EPISODES_ALLOWED = ids
    if settings["task"] == "rxr":
        data.ROLES = settings["roles"]
        data.LANGUAGES = settings["languages"]
        # The stock evaluator otherwise looks in a second, unencoded data tree.
        config.IL.RECOLLECT_TRAINER.gt_file = config.TASK_CONFIG.TASK.NDTW.GT_PATH
    config.IL.load_from_ckpt = True
    config.IL.ckpt_to_load = settings["policy_checkpoint"]
    config.IL.is_requeue = False
    if phase == "train":
        train = settings["train"]
        config.IL.iters = train["iterations"]
        config.IL.log_every = train["save_every"]
        config.IL.batch_size = settings["envs"]
        config.IL.lr = train["lr"]
        config.IL.warmup_iters = train["warmup"]
        config.IL.min_lr_ratio = 1.0
        config.IL.waypoint_aug = train["waypoint_aug"]
        config.IL.sample_ratio = train["teacher_ratio"]
        config.IL.max_traj_len = train["max_decisions"]
    else:
        config.IL.back_algo = "control"
        config.EVAL.SPLIT = settings["split"]
        config.EVAL.LANGUAGES = settings["languages"]
        config.EVAL.EPISODE_ID = ids
        config.EVAL.EPISODE_COUNT = len(ids) if ids else (args.episodes or -1)
        config.EVAL.CKPT_PATH_DIR = settings["policy_checkpoint"]
        config.EVAL.SAVE_RESULTS = True
    config.freeze()
    return config


def check_assets(settings, config, phase):
    data = config.TASK_CONFIG.DATASET
    gt = config.TASK_CONFIG.TASK.NDTW.GT_PATH
    roles = (["guide"] if phase == "evaluate" else settings["roles"]) if settings["task"] == "rxr" else ["guide"]
    files = [settings["joint_pretrain"], settings["policy_checkpoint"], settings["waypoint_checkpoint"],
             config.MODEL.DEPTH_ENCODER.ddppo_checkpoint]
    for role in roles:
        values = {"split": settings["split"], "suffix": settings["suffix"], "role": role}
        files.extend([data.DATA_PATH.format(**values), gt.format(**values)])
    missing = [path for path in files if not Path(path).is_file()]
    if not Path(data.SCENES_DIR).is_dir():
        missing.append(data.SCENES_DIR)
    if missing:
        raise FileNotFoundError("Missing ETP-R1 assets:\n" + "\n".join(missing))


def entrypoint(phase):
    parser = argparse.ArgumentParser(description=f"EdgeGeo-VLN {phase}")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--etp-root", default=os.environ.get("EDGEGEO_ETP_R1_ROOT"))
    parser.add_argument("--output", type=lambda path: Path(path).resolve())
    parser.add_argument("--sampling", choices=("view", "corridor", "baseline"))
    parser.add_argument("--geometry-query", choices=("full", "progress"),
                        help="Query candidate geometry with the full instruction or estimated clause progress")
    parser.add_argument("--corridor-layout", choices=("segments", "single"), default="segments")
    parser.add_argument("--geometry-ablation", choices=ABLATIONS, default="none")
    parser.add_argument("--manifest", type=lambda path: Path(path).resolve())
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved settings without Habitat or assets")
    parser.add_argument("--check-config", action="store_true", help="Load and print the native ETP-R1 config on CPU")
    parser.add_argument("--envs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--policy-sha256", help="Pin the frozen upstream weights for a study")
    if phase == "train":
        parser.add_argument("--dune-checkpoint", type=lambda path: Path(path).resolve())
        parser.add_argument("--resume", type=lambda path: Path(path).resolve())
        parser.add_argument("--prior-rollouts", type=int)
        parser.add_argument("--iterations", type=int)
        parser.add_argument("--warmup", type=int)
    else:
        parser.add_argument("--checkpoint", type=lambda path: Path(path).resolve())
        parser.add_argument("--episodes", type=int)
        parser.add_argument("--trace-geometry", action="store_true",
                            help="Record clause probabilities and candidate segment attention")
    args = parser.parse_args()
    if args.etp_root is None:
        parser.error("provide --etp-root or set EDGEGEO_ETP_R1_ROOT")
    settings = resolve(args.config, args.etp_root, args.sampling,
                       getattr(args, "envs", None), getattr(args, "iterations", None),
                       getattr(args, "warmup", None), geometry_query=args.geometry_query)
    if args.policy_sha256:
        settings["policy_sha256"] = args.policy_sha256
    if args.seed is not None:
        settings["seed"] = args.seed
    if (phase == "train") != ("train" in settings):
        parser.error("use the matching train or eval configuration")
    args.sampling = settings["geometry"]["sampling"]
    if args.corridor_layout == "single":
        geometry = settings["geometry"]
        if args.sampling != "corridor" or geometry["history"] or geometry["query"] != "full":
            parser.error("--corridor-layout single requires current-frame corridor sampling with full query")
        geometry["layout"] = "single"
    if args.geometry_ablation != "none":
        if args.corridor_layout != "single":
            parser.error("Geometry ablations require --corridor-layout single")
        settings["geometry"]["ablation"] = args.geometry_ablation
    if args.sampling not in ("view", "corridor", "baseline"):
        parser.error("unknown geometry sampling mode")
    if phase == "train" and args.sampling == "baseline":
        parser.error("baseline is evaluation only")
    if getattr(args, "trace_geometry", False) and settings["geometry"]["query"] != "progress":
        parser.error("--trace-geometry requires --geometry-query progress")
    ids = manifest_ids(args.manifest, settings["split"], phase)
    if phase == "evaluate" and args.episodes is not None:
        if args.episodes < 1 or ids is not None:
            parser.error("--episodes must be positive and cannot be combined with --manifest")
    if args.dry_run:
        print(json.dumps(settings, indent=2))
        return
    if args.output is None:
        if not args.check_config:
            parser.error("provide --output")
        args.output = Path.cwd() / "outputs" / "config_check"
    initialize_upstream(settings["upstream_root"])
    config = native_config(settings, args, ids, phase)
    if args.check_config:
        print(config.dump())
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Habitat navigation runs require a CUDA-enabled ETP-R1 environment")
    check_assets(settings, config, phase)
    if args.policy_sha256 and sha256(settings["policy_checkpoint"]) != args.policy_sha256:
        raise ValueError("Policy SHA256 differs from the pinned study weights")
    if phase == "train":
        if args.resume is not None and args.dune_checkpoint is not None:
            parser.error("choose --resume or --dune-checkpoint")
        if args.geometry_ablation == "analytic" and args.dune_checkpoint is not None:
            parser.error("The analytic variant derives its footprint from Habitat")
        if args.prior_rollouts is not None and (args.resume is None or args.prior_rollouts < 1):
            parser.error("--prior-rollouts requires --resume and a positive count")
        required_checkpoint = args.resume or args.dune_checkpoint
    else:
        required_checkpoint = args.checkpoint
    fresh_analytic = phase == "train" and args.geometry_ablation == "analytic" and args.resume is None
    if args.sampling != "baseline" and not fresh_analytic and (
            required_checkpoint is None or not required_checkpoint.is_file()):
        parser.error("provide a valid DUNE3D or adapter checkpoint")

    from habitat.core.logging import logger
    from habitat_baselines.common.baseline_registry import baseline_registry
    from .engine.etp_r1 import evaluate, train

    args.output.mkdir(parents=True, exist_ok=False)
    logger.add_filehandler(str(args.output / "trainer.log"))
    (args.output / "config.yaml").write_text(config.dump())
    write_json(args.output / "settings.json", settings)
    write_json(args.output / "status.json", {"status": "starting", "phase": phase,
               "manifest_sha256": sha256(args.manifest) if args.manifest else None})
    seed = settings["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)
    trainer = baseline_registry.get_trainer(config.TRAINER_NAME)(config)
    if phase == "train":
        train(trainer, args, settings)
    else:
        evaluate(trainer, args, ids, settings)
