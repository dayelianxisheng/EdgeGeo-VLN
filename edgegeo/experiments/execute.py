"""Record isolated runs, verify release files, then call the selected native entry."""

import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess

from .catalog import ROOT


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_files(plan):
    hashes = {}
    if plan["backend"] == "custom":
        return {plan["argv"][2]: digest(Path(plan["argv"][2]))}
    upstream = Path(plan["upstream"])
    for name in ("run.py", "run_r2r/iter_train.yaml"):
        if not (upstream / name).is_file():
            raise FileNotFoundError(upstream / name)
    model, task = plan["backbone"], plan["task"]
    if task != "r2r":
        raise ValueError("No pinned asset list for this task. Use the task-specific CLI.")
    metadata = ROOT / "configs/releases"
    files = {}
    for suffix in ("source", task):
        for line in (metadata / f"{model}_{suffix}.sha256").read_text().splitlines():
            expected, rel = line.split(maxsplit=1)
            if "/checkpoints/" in rel and rel != plan["policy"]:
                continue
            if "/datasets/" in rel and "/" + plan["settings"]["split"] + "/" not in rel:
                continue
            files[rel] = expected
    if files.get(plan["policy"]) != plan["policy_sha256"]:
        raise ValueError(f"Unpinned policy {plan['policy']}")
    for rel, expected in files.items():
        found = digest(upstream / rel)
        if found != expected:
            raise ValueError(f"SHA256 mismatch for {rel}: {found} != {expected}")
        hashes[rel] = found
    for name in plan.get("inputs_config", []):
        hashes[name] = digest(Path(name))
    for flag in ("--checkpoint", "--dune-checkpoint", "--manifest"):
        if flag in plan["argv"]:
            path = Path(plan["argv"][plan["argv"].index(flag) + 1])
            hashes[str(path)] = digest(path)
    return hashes


def timestamp():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def git(*args):
    p = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else None


def execute(plan):
    if any(x.startswith("<") for x in plan["argv"]):
        raise ValueError("Supply the required adapter or DUNE checkpoint")
    out = Path(plan["output"])
    out.mkdir(parents=True, exist_ok=False)
    status = dict(started=timestamp(), host=socket.gethostname(), pid=os.getpid(),
                  state="preflight", exit_code=None, fresh=True)

    def update(**changes):
        status.update(changes)
        temp = out / "status.tmp"
        temp.write_text(json.dumps(status, indent=2) + "\n")
        temp.replace(out / "status.json")

    update()
    with (out / "run.log").open("x", encoding="utf-8") as log:
        def record(message):
            print(timestamp(), message, file=log, flush=True)
        try:
            info = dict(plan, git_commit=git("rev-parse", "HEAD"),
                        worktree=git("status", "--porcelain"), **status)
            (out / "plan.json").write_text(json.dumps(info, indent=2) + "\n")
            record(json.dumps(info))
            record(shlex.join(plan["argv"]))
            hashes = check_files(plan)
            (out / "inputs.json").write_text(json.dumps(hashes, indent=2) + "\n")
            env = os.environ.copy()
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [
                str(ROOT), plan["upstream"], env.get("PYTHONPATH")]))
            env["PYTHONUNBUFFERED"] = "1"
            for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                env[var] = "1"
            if plan["backend"] == "official":
                (Path(plan["upstream"]) / "data/logs/running_log").mkdir(parents=True, exist_ok=True)
            update(state="running")
            with subprocess.Popen(plan["argv"], env=env, cwd=plan["cwd"], stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, errors="replace") as process:
                update(child_pid=process.pid)
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                code = process.wait()
                if code:
                    raise subprocess.CalledProcessError(code, plan["argv"])
            if plan["backend"] == "etpnav_recovery":
                summary = json.loads((out / "recovery.json").read_text())
                for field in ("iterations", "episodes"):
                    if field in plan["settings"] and summary[field] != plan["settings"][field]:
                        raise RuntimeError("Incomplete recovery run: " + field)
                if plan["phase"] == "eval" and not plan.get("smoke"):
                    from .results import audit_official
                    result = audit_official(plan)
                    (out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
            elif plan["backend"] == "official":
                from .results import audit_official
                result = audit_official(plan)
                (out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
            elif plan["backend"] == "adapter":
                native = json.loads((out / "result/status.json").read_text())
                if native.get("status") != "complete":
                    raise RuntimeError("Adapter exited without a complete status")
                if plan["phase"] == "train" and native["optimizer_updates"] != plan["settings"]["iterations"]:
                    raise RuntimeError("Unexpected optimizer update count")
                if (plan["phase"] == "eval" and "--manifest" not in plan["argv"]
                        and native["episodes"] != plan["settings"]["episodes"]):
                    raise RuntimeError("Incomplete validation split")
        except BaseException as exc:
            update(state="failed", error=str(exc), ended=timestamp(), exit_code=getattr(exc, "returncode", 1))
            record(json.dumps(status))
            raise
        update(state="complete", ended=timestamp(), exit_code=0)
        record(json.dumps(status))
