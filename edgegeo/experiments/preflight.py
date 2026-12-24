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
    cmd = plan["argv"]
    # Planning placeholders are missing inputs, never filenames. Execute requires them.
    verified_cmd = list(cmd)
    missing = []
    for flag in ("--dune-checkpoint", "--checkpoint"):
        if flag in cmd and cmd[cmd.index(flag) + 1].startswith("<"):
            missing.append(flag)
            index = verified_cmd.index(flag)
            del verified_cmd[index:index + 2]
    hashes = check_files(dict(plan, argv=verified_cmd))
    if plan["backend"] == "etpnav_recovery":
        from tempfile import TemporaryDirectory
        import json
        with TemporaryDirectory() as temp:
            path = Path(temp) / "plan.json"
            path.write_text(json.dumps(plan))
            verified_cmd[verified_cmd.index("--plan") + 1] = str(path)
            subprocess.run(verified_cmd + ["--check-config"], cwd=ROOT, check=True)
    elif plan["backend"] == "official":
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
        subprocess.run(verified_cmd + ["--check-config"], cwd=ROOT, env=env, check=True,
                       stdout=subprocess.DEVNULL)
    return {"required_before_run": missing, "files_verified": len(hashes), "native_config": "ok",
            "policy_sha256": hashes[plan["policy"]], "new_episodes": 0, "updates": 0}
