"""Custom experiment entry point for ETPNav failure recovery training.

This script fine-tunes the failure recovery module while keeping the official
ETPNav weights frozen, following the protocol in ../failure_recovery/README.md.
"""

import json
import os
import sys
from pathlib import Path
import subprocess

import torch

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    """Entry point for failure recovery experiment."""
    import argparse
    parser = argparse.ArgumentParser(description="ETPNav Failure Recovery Experiment")
    parser.add_argument("--plan", type=Path, required=True, help="Plan JSON file from experiment.py")
    args = parser.parse_args()

    # Load plan configuration
    plan = json.loads(args.plan.read_text())

    # Extract configuration
    phase = plan["phase"]
    variant = plan["variant"]
    settings = plan["settings"]
    upstream = Path(plan["upstream"])
    output = Path(plan["output"])

    # Get failure recovery parameters
    train_iterations = variant.get("train_iterations", 500)
    failure_threshold = variant.get("failure_threshold", 3)
    stall_threshold = variant.get("stall_threshold", 5)
    recovery_boost = variant.get("recovery_boost", 2.0)
    policy_path = variant.get("policy", "")

    print(f"=== ETPNav Failure Recovery Experiment ===")
    print(f"Phase: {phase}")
    print(f"Train iterations: {train_iterations}")
    print(f"Failure threshold: {failure_threshold}")
    print(f"Stall threshold: {stall_threshold}")
    print(f"Recovery boost: {recovery_boost}")
    print(f"Upstream: {upstream}")
    print(f"Output: {output}")
    print()

    output.mkdir(parents=True, exist_ok=True)

    if phase == "train":
        run_training(upstream, output, settings, train_iterations,
                     failure_threshold, stall_threshold, recovery_boost, policy_path)
    elif phase == "eval":
        run_evaluation(upstream, output, settings, policy_path,
                       failure_threshold, stall_threshold, recovery_boost)
    else:
        raise ValueError(f"Unsupported phase: {phase}")

    print(f"\n=== Complete ===")


def run_training(upstream, output, settings, iterations, failure_threshold, stall_threshold, recovery_boost, policy_path):
    """Run failure recovery training."""
    from edgegeo.cli import initialize_upstream

    # Initialize upstream
    initialize_upstream(str(upstream))

    # Training command using adapter backend pattern
    train_script = upstream / "scripts" / "train.py"
    if not train_script.exists():
        print(f"Error: train.py not found at {train_script}", file=sys.stderr)
        # Fall back to local train.py
        train_script = PROJECT_ROOT / "scripts" / "train.py"

    envs = settings.get("envs", 8)
    seed = settings.get("seed", 61)

    # Build training command
    cmd = [
        sys.executable, "-u", str(train_script),
        "--config", str(upstream / "run_r2r/iter_train.yaml"),
        "--etp-root", str(upstream),
        "--output", str(output / "checkpoints"),
        "--envs", str(envs),
        "--seed", str(seed),
        "--geometry-ablation", "move-local",
        "--iterations", str(iterations),
    ]

    # Set environment variables for failure recovery
    env = os.environ.copy()
    env["EDGEGEO_FAILURE_RECOVERY"] = "1"
    env["EDGEGEO_FAILURE_THRESHOLD"] = str(failure_threshold)
    env["EDGEGEO_STALL_THRESHOLD"] = str(stall_threshold)
    env["EDGEGEO_RECOVERY_BOOST"] = str(recovery_boost)

    print(f"Running training: {' '.join(cmd)}")
    print(f"Environment: EDGEGEO_FAILURE_RECOVERY=1, threshold={failure_threshold}, stall={stall_threshold}")
    print()

    result = subprocess.run(cmd, env=env, cwd=str(upstream))

    if result.returncode != 0:
        print(f"Training failed with code {result.returncode}", file=sys.stderr)
        sys.exit(result.returncode)

    print(f"Training complete. Checkpoints saved to {output / 'checkpoints'}")


def run_evaluation(upstream, output, settings, policy_path, failure_threshold, stall_threshold, recovery_boost):
    """Run evaluation."""
    from edgegeo.cli import initialize_upstream

    # Initialize upstream
    initialize_upstream(str(upstream))

    # Evaluation parameters
    split = settings.get("split", "val_unseen")
    episodes = settings.get("episodes", 1839)
    envs = settings.get("envs", 8)
    seed = settings.get("seed", 100)

    # Use policy path if provided, otherwise use upstream's official checkpoint
    if policy_path:
        ckpt_path = upstream / policy_path
    else:
        ckpt_path = upstream / "data/logs/checkpoints/release_r2r/ckpt.iter12000.pth"

    eval_script = upstream / "scripts" / "evaluate.py"
    if not eval_script.exists():
        eval_script = PROJECT_ROOT / "scripts" / "evaluate.py"

    run_id = f"failure_recovery_eval_{split}"

    cmd = [
        sys.executable, "-u", str(eval_script),
        "--config", str(upstream / "run_r2r/iter_train.yaml"),
        "--checkpoint", str(ckpt_path),
        "--etp-root", str(upstream),
        "--output", str(output / "result"),
        "--split", split,
        "--envs", str(envs),
        "--seed", str(seed),
    ]

    # Set environment variables for failure recovery
    env = os.environ.copy()
    env["EDGEGEO_FAILURE_RECOVERY"] = "1"
    env["EDGEGEO_FAILURE_THRESHOLD"] = str(failure_threshold)
    env["EDGEGEO_STALL_THRESHOLD"] = str(stall_threshold)
    env["EDGEGEO_RECOVERY_BOOST"] = str(recovery_boost)

    print(f"Running evaluation: {' '.join(cmd)}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Split: {split}, Episodes: {episodes}")
    print()

    result = subprocess.run(cmd, env=env, cwd=str(upstream))

    if result.returncode != 0:
        print(f"Evaluation failed with code {result.returncode}", file=sys.stderr)
        sys.exit(result.returncode)

    print(f"Evaluation complete. Results saved to {output / 'result'}")


if __name__ == "__main__":
    main()