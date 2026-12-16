"""Resolve a task and its runtime assets before importing Habitat."""

from pathlib import Path

from .io import yaml_config


def resolve(config_path, etp_root, sampling=None, envs=None, iterations=None, warmup=None, geometry_query=None):
    path = Path(config_path).resolve()
    settings = yaml_config(path)
    task_path = (path.parent / settings["task_config"]).resolve()
    task = yaml_config(task_path)
    backbone_path = (task_path.parent / task["backbone"]).resolve()
    backbone = yaml_config(backbone_path)
    root = Path(etp_root).resolve()
    if task["task"] not in ("r2r", "rxr"):
        raise ValueError("Expected an R2R or RxR task")
    settings["task"] = task["task"]
    settings["roles"] = task.get("roles", ["guide"])
    settings["languages"] = task.get("languages", ["*"])
    settings["upstream_root"] = str(root)
    settings["upstream_revision"] = backbone["revision"]
    settings["upstream_config"] = str(root / task["upstream_config"])
    settings["policy_checkpoint"] = str(root / task["policy_checkpoint"])
    settings["waypoint_checkpoint"] = str(root / task["waypoint_checkpoint"])
    settings["joint_pretrain"] = str(root / backbone["joint_pretrain"])
    settings["depth_hfov"] = task["depth_hfov"]
    if not Path(settings["upstream_config"]).is_file():
        raise FileNotFoundError(settings["upstream_config"])
    if sampling is not None:
        settings["geometry"]["sampling"] = sampling
    geometry = settings["geometry"]
    geometry["query"] = geometry_query or geometry.get("query", "full")
    if geometry["query"] not in ("full", "progress"):
        raise ValueError("Geometry query must be full or progress")
    if geometry["query"] == "progress" and (
        settings["task"] != "r2r" or geometry["sampling"] != "corridor" or geometry["history"] != 0
    ):
        raise ValueError("Progress queries require R2R-CE and single-frame corridor geometry")
    if envs is not None:
        settings["envs"] = envs
    if settings["envs"] < 1 or settings["geometry"]["depth_stride"] < 1 or settings["geometry"]["history"] < 0:
        raise ValueError("Invalid number of environments, depth stride, or history length")
    if "train" in settings:
        if iterations is not None:
            settings["train"]["iterations"] = iterations
        if warmup is not None:
            settings["train"]["warmup"] = warmup
        train = settings["train"]
        if min(train["iterations"], train["save_every"], train["max_decisions"]) < 1:
            raise ValueError("Training iterations, save interval and decision limit must be positive")
        if not 0 <= train["warmup"] <= train["iterations"]:
            raise ValueError("Warmup must fit the training budget, set --warmup for short smoke runs")
    return settings
