"""Parse the pinned project's CLI settings without constructing a simulator or policy."""

import os
from pathlib import Path
import subprocess
import sys

from .catalog import ROOT
from .execute import check_files


def check(plan):
    root = Path(plan["upstream"])
    if plan["backend"] == "custom":
        return {"entry": check_files(plan), "native_config": "custom"}
    hashes = check_files(plan)
    cmd = plan["argv"]
    if plan["backend"] == "official":
        os.chdir(root)
        sys.path.insert(0, str(root))
        import run  # noqa: F401  Keep the release's native import order.
        from vlnce_baselines.config.default import get_config

        pos = cmd.index("--exp-config") + 1
        cfg = get_config(cmd[pos], cmd[pos + 1:])
        if (cfg.EVAL.CKPT_PATH_DIR != str(root / plan["policy"]) or
                cfg.EVAL.EPISODE_COUNT != plan["settings"]["episodes"] or
                cfg.EVAL.SPLIT != plan["settings"]["split"] or
                cfg.NUM_ENVIRONMENTS != plan["settings"]["envs"] or
                cfg.TASK_CONFIG.SEED != plan["settings"]["seed"] or
                cfg.GPU_NUMBERS != 1):
            raise ValueError("Native evaluator resolved a different protocol")
    else:
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(root), env.get("PYTHONPATH", "")])
        subprocess.run(cmd + ["--check-config"], cwd=ROOT, env=env, check=True,
                       stdout=subprocess.DEVNULL)
    return {"files_verified": len(hashes), "native_config": "ok",
            "policy_sha256": hashes[plan["policy"]], "new_episodes": 0, "updates": 0}
