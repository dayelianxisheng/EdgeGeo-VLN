"""List, preview, or explicitly launch one study variant."""

import argparse
from itertools import groupby
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from edgegeo.experiments.catalog import (
    EXPERIMENT_GROUPS, ROOT, available_phases, catalog, identifier, mapping, resolve,
)
from edgegeo.experiments.commands import make_plan
from edgegeo.experiments.execute import execute


def list_studies(group, flat):
    entries = list(catalog())
    if flat:
        for name, study, variant in sorted(entries, key=lambda entry: entry[0].split("/")[0]):
            if group is None or study["group"] == group:
                phases = ", ".join(available_phases(study, variant))
                print(f"{name:26} {phases:12} {study['question']}")
        return
    primary = mapping(ROOT / "configs/baseline.yaml")["experiment"]
    for current in (EXPERIMENT_GROUPS if group is None else [group]):
        members = [entry for entry in entries if entry[1]["group"] == current]
        if not members and current == "ungrouped":
            continue
        print(f"[{current}] {EXPERIMENT_GROUPS[current]}")
        if not members:
            print("  No method runs registered.")
        for family, study_entries in groupby(members, key=lambda entry: entry[0].split("/")[0]):
            variants = list(study_entries)
            study = variants[0][1]
            print(f"  {study.get('title', family)}")
            for name, _, variant in variants:
                phases = ", ".join(available_phases(study, variant))
                role = " [primary baseline]" if name == primary else ""
                if name.split("/")[1] == study.get("control"):
                    role = " [control]"
                print(f"    {name:24} {phases:12} {variant.get('label', name)}{role}")
        print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    listing = sub.add_parser("list")
    listing.add_argument("--group", choices=EXPERIMENT_GROUPS)
    listing.add_argument("--flat", action="store_true", help="Use the original one-line listing.")
    for action in ("plan", "check", "run"):
        p = sub.add_parser(action)
        p.add_argument("name")
        p.add_argument("--smoke", action="store_true", help="ETPNav recovery only: 1 update or 8 eval episodes")
        p.add_argument("--phase", choices=["train", "eval", "audit"], default="eval")
        p.add_argument("--id", required=action == "run", default="preview")
        for flag in ("upstream", "checkpoint", "dune-checkpoint", "manifest"):
            p.add_argument("--" + flag, type=lambda x: Path(x).expanduser().resolve())
    args = parser.parse_args()
    if args.action == "list":
        list_studies(args.group, args.flat)
        return
    try:
        spec = resolve(args.name, args.phase)
        if args.smoke:
            if spec["backend"] != "etpnav_recovery":
                raise ValueError("--smoke is specific to ETPNav recovery")
            spec["smoke"] = True
            if args.phase == "train":
                spec["settings"].update(iterations=1, warmup=0)
            else:
                spec["settings"].update(episodes=8, routes=None)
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
