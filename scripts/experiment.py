"""List, preview, or explicitly launch one study variant."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from edgegeo.experiments.catalog import ROOT, available_phases, catalog, identifier, resolve
from edgegeo.experiments.commands import make_plan
from edgegeo.experiments.execute import execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list")
    for action in ("plan", "check", "run"):
        p = sub.add_parser(action)
        p.add_argument("name")
        p.add_argument("--phase", choices=["train", "eval", "audit"], default="eval")
        p.add_argument("--id", required=action == "run", default="preview")
        for flag in ("upstream", "checkpoint", "dune-checkpoint", "manifest"):
            p.add_argument("--" + flag, type=lambda x: Path(x).expanduser().resolve())
    args = parser.parse_args()
    if args.action == "list":
        for name, study, variant in catalog():
            phases = ", ".join(available_phases(study, variant))
            print(f"{name:26} {phases:12} {study['question']}")
        return
    try:
        spec = resolve(args.name, args.phase)
        model = spec["variant"].get("backbone", "etp_r1")
        key = "EDGEGEO_" + model.upper() + "_ROOT"
        root = args.upstream or os.environ.get(key)
        if not root and args.action != "plan" and spec["backend"] != "custom":
            parser.error(f"Supply --upstream or set {key}")
        upstream = Path(root).expanduser().resolve() if root else ROOT / "external" / model
        out = ROOT / "outputs" / spec["name"] / identifier(args.id) / args.phase
        plan = make_plan(spec, upstream, out, args.checkpoint, args.dune_checkpoint, args.manifest)
    except (KeyError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(plan, indent=2), flush=True)
    if args.action == "check":
        from edgegeo.experiments.preflight import check
        print(json.dumps(check(plan), indent=2))
    elif args.action == "run":
        execute(plan)


if __name__ == "__main__":
    main()
