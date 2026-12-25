"""Translate one experiment definition into an argv list, without running a shell."""

import sys
from pathlib import Path

from .catalog import ROOT, identifier, mapping


def _reject_keys(options, allowed):
    extra = options.keys() - set(allowed)
    if extra:
        raise ValueError(f"Unrecognized variant options: {sorted(extra)}")


def make_plan(spec, upstream, output, checkpoint=None, dune=None, manifest=None):
    phase, options = spec["phase"], spec["variant"]
    params, backend = spec["settings"], spec["backend"]
    task = spec["task"]
    run_id = "_".join([*spec["name"].split("/"), identifier(output.parent.name), phase])
    run_dir = output / "result"
    plan = dict(spec, output=str(output), upstream=str(upstream))
    argv = [sys.executable, "-u"]
    cwd = ROOT
    if backend == "official":
        _reject_keys(options, ["backbone", "dataset", "policy"])
        if phase != "eval" or task != "r2r" or any((checkpoint, dune, manifest)):
            raise ValueError("Official baselines only support full R2R-CE evaluation with pinned weights")
        model = options["backbone"]
        if model not in ("etpnav", "etp_r1"):
            raise ValueError(f"Unknown released policy: {model}")
        cwd = upstream
        policy = options["policy"]
        argv += ["run.py", "--exp_name", run_id, "--run-type", "eval",
                 "--exp-config", "run_r2r/iter_train.yaml", "GPU_NUMBERS", "1",
                 "SIMULATOR_GPU_IDS", "[0]", "TORCH_GPU_IDS", "[0]",
                 "NUM_ENVIRONMENTS", str(params["envs"]), "TASK_CONFIG.SEED", str(params["seed"]),
                 "TASK_CONFIG.SIMULATOR.HABITAT_SIM_V0.ALLOW_SLIDING", "True",
                 "EVAL.CKPT_PATH_DIR", str(upstream / policy), "EVAL.SPLIT", params["split"],
                 "EVAL.EPISODE_COUNT", str(params["episodes"]), "EVAL.SAVE_RESULTS", "True",
                 "IL.back_algo", "control", "VIDEO_OPTION", "[]",
                 "RESULTS_DIR", str(run_dir) + "/", "CHECKPOINT_FOLDER", str(output / "checkpoints") + "/",
                 "TENSORBOARD_DIR", str(output / "tb") + "/"]
        if model == "etp_r1":
            argv += ["MODEL.pretrained_path", mapping(ROOT / "configs/backbone/etp_r1.yaml")["joint_pretrain"]]
    elif backend == "adapter":
        if spec["group"] == "etpnav":
            raise ValueError("The shared adapter backend supports ETP-R1. Use an ETPNav-specific entry point.")
        _reject_keys(options, ["sampling", "layout", "query", "ablation"])
        model = "etp_r1"
        config = ROOT / "configs" / task / (phase + ".yaml")
        config_data = mapping(config)
        task_cfg = mapping(config.parent / config_data["task_config"])
        policy = task_cfg["policy_checkpoint"]
        plan["inputs_config"] = [str(config), str(config.parent / config_data["task_config"])]
        if phase == "train":
            plan["settings"] = {**config_data["train"], **params, "gradient_accumulation": 1}
            if params["iterations"] % config_data["train"]["save_every"]:
                raise ValueError("Choose an update budget divisible by the save interval")
        if config_data["split"] != params["split"]:
            raise ValueError("Protocol and dataset split do not match")
        sampling = options.get("sampling", "corridor")
        layout = options.get("layout", "segments")
        query = options.get("query", "full")
        ablation = options.get("ablation", "none")
        if sampling not in ("baseline", "view", "corridor") or layout not in ("single", "segments"):
            raise ValueError("Invalid geometry sampling or layout")
        if query not in ("full", "progress") or (query == "progress" and (task != "r2r" or sampling != "corridor")):
            raise ValueError("Invalid query")
        if layout == "single" and (sampling != "corridor" or query != "full"):
            raise ValueError("Single corridor requires full queries")
        if ablation != "none" and layout != "single":
            raise ValueError("Ablations require one corridor")
        argv += [str(ROOT / "scripts" / ("train.py" if phase == "train" else "evaluate.py")),
                 "--config", str(config), "--etp-root", str(upstream), "--output", str(run_dir),
                 "--envs", str(params["envs"]), "--seed", str(params["seed"]),
                 "--sampling", sampling, "--geometry-query", query,
                 "--corridor-layout", layout, "--geometry-ablation", ablation]
        if manifest:
            argv += ["--manifest", str(manifest)]
            plan["manifest"] = str(manifest)
            if phase == "eval":
                plan["settings"] = dict(params, episodes="from_manifest", routes="from_manifest")
        if sampling == "baseline":
            if phase != "eval" or checkpoint or dune:
                raise ValueError("Stock adapter control is evaluation-only with no additional checkpoint")
        elif phase == "train":
            if checkpoint or (ablation == "analytic" and dune):
                raise ValueError("Unexpected checkpoint for this training variant")
            argv += ["--iterations", str(params["iterations"]), "--warmup", str(params["warmup"])]
            if ablation != "analytic":
                argv += ["--dune-checkpoint", str(dune or "<DUNE_CHECKPOINT>")]
        else:
            if dune:
                raise ValueError("Evaluate the trained adapter, not an encoder initialization")
            argv += ["--checkpoint", str(checkpoint or "<ADAPTER_CHECKPOINT>")]
    elif backend == "etpnav_recovery":
        from .catalog import resolve
        if task != "r2r" or options["backbone"] != "etpnav" or dune or manifest:
            raise ValueError("ETPNav recovery requires the native R2R split and no geometry inputs")
        model = "etpnav"
        policy = resolve("official/etpnav", "eval")["variant"]["policy"]
        control = options.get("sampling") == "baseline"
        if control and phase != "eval" or checkpoint and (phase != "eval" or control):
            raise ValueError("Only recovery evaluation accepts a trained recovery checkpoint")
        script = Path(spec["study_directory"]) / "run.py"
        plan["inputs_config"] = [str(script), str(script.with_name("study.yaml")),
                                 str(ROOT / "edgegeo/methods/failure_recovery.py"),
                                 str(ROOT / "edgegeo/methods/recovery_options.py"),
                                 str(ROOT / "edgegeo/methods/decoupled_recovery.py"),
                                 str(script.with_name("paired.py")), str(script.with_name("replay_env.py"))]
        if options.get("method") in ("moon_history","moon_keep","moon_fork"):
            import os
            plan["question"] = "Which recovery rule helps after a frozen MOON alarm?"
            inputs = Path(os.environ.get("EDGEGEO_MOON_INPUTS", ROOT.parent/"inputs"))
            plan["frozen_manifest"] = str(inputs/"manifest.json")
            plan["inputs_config"].extend([str(inputs/f) for f in ("manifest.json","moon.pt","repair.pt","calibration.json")])
            plan["inputs_config"].extend([str(ROOT/"edgegeo/methods"/(n+".py")) for n in
                                            ("persistent_deviation","moon_repair","recovery_screen")])
            plan["inputs_config"].append(str(script.with_name("screen.py")))
        if options.get("method") == "moon_repair":
            plan["question"] = "Can MOON at alpha 1% improve closed-loop SR and SPL with the frozen Repair ranker?"
            plan["inputs_config"].extend([str(ROOT/"edgegeo/methods/persistent_deviation.py"),
                                          str(ROOT/"edgegeo/methods/moon_repair.py")])
        if options.get("method") == "moon_detector":
            plan["question"] = "Can a causal judge detect persistent deviation before STOP without editing actions?"
            plan["inputs_config"].extend([str(ROOT/"edgegeo/methods/persistent_deviation.py"),
                                          str(script.with_name("deviation.py")),
                                          str(script.with_name("deviation_env.py"))])
        if options.get("method") == "localize_split":
            plan["inputs_config"].extend([str(ROOT/"edgegeo/methods/counterfactual_localize.py"),
                                          str(script.with_name("triplets.py"))])
        argv += [str(script), "--plan", str(output / "plan.json")]
        if phase == "train":
            plan["settings"] = dict(params, gradient_accumulation=1)
        elif not control:
            argv += ["--checkpoint", str(checkpoint or "<RECOVERY_CHECKPOINT>")]
    elif backend == "custom":
        # Each exploratory study owns its Python entry point and its own options.
        if checkpoint or dune or manifest:
            raise ValueError("Declare custom inputs in the study's variant mapping")
        script = Path(spec["study_directory"]) / "run.py"
        if not script.is_file():
            raise ValueError(f"Missing custom experiment entry point {script}")
        argv += [str(script), "--plan", str(output / "plan.json")]
        return dict(plan, argv=argv, cwd=str(ROOT))
    else:
        raise ValueError(f"Unknown backend {backend}")
    checksums = ROOT / "configs/releases" / f"{model}_{task}.sha256"
    if not checksums.exists():
        raise ValueError("Use the task-specific CLI for protocols without a release manifest")
    expected = {path: digest for digest, path in
                (line.split(maxsplit=1) for line in checksums.read_text().splitlines())}
    if policy not in expected:
        raise ValueError(f"Unpinned policy: {policy}")
    if backend == "adapter":
        argv += ["--policy-sha256", expected[policy]]
    return dict(plan, argv=argv, cwd=str(cwd), backbone=model, policy=policy, policy_sha256=expected[policy],
                revision=mapping(ROOT / "configs/backbone" / (identifier(model) + ".yaml"))["revision"])
