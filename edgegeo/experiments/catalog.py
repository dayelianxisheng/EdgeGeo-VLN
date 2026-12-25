"""Discover studies from small YAML files. Listing and planning need no GPU libraries."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_GROUPS = {
    "baselines": "Released model baselines",
    "etpnav": "ETPNav method experiments",
    "etp_r1": "ETP-R1 method experiments",
    "prototypes": "Standalone prototypes",
    "ungrouped": "Ungrouped studies",
}


def mapping(path):
    with path.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return data


def identifier(name):
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError(f"Invalid experiment identifier: {name!r}")
    return name


def catalog(root=ROOT):
    directory = root / "experiments"
    # A group-level outline is not an executable study. Keep legacy ungrouped studies.
    standalone = [p for p in directory.glob("*/study.yaml")
                  if p.parent.name not in EXPERIMENT_GROUPS]
    paths = sorted([*standalone, *directory.glob("*/*/study.yaml")])
    seen = set()
    for path in paths:
        group = path.parent.parent.name if path.parent.parent != directory else "ungrouped"
        if group not in EXPERIMENT_GROUPS:
            raise ValueError(f"Unknown experiment group in {path}: {group}")
        study = dict(mapping(path), group=group, directory=str(path.parent.resolve()))
        family = identifier(path.parent.name)
        if family in seen:
            raise ValueError(f"Duplicate study ID: {family}")
        seen.add(family)
        variants = study["variants"]
        if not variants or not isinstance(variants, dict):
            raise ValueError(f"Missing variants in {path}")
        if "control" in study and study["control"] not in variants:
            raise ValueError(f"Unknown control in {path}")
        for name, variant in variants.items():
            if not isinstance(variant, dict):
                raise ValueError(f"Expected options for {name} in {path}")
            yield f"{family}/{identifier(name)}", study, variant


def available_phases(study, variant, root=ROOT):
    protocol = mapping(root / "configs/protocols" / (identifier(variant.get("protocol",study["protocol"])) + ".yaml"))
    if variant.get("eval_only") or study["backend"] == "official" or (study["backend"] in ("adapter", "etpnav_recovery") and variant.get("sampling") == "baseline"):
        return ("eval",)
    return tuple(phase for phase in ("train", "eval", "audit") if phase in protocol)


def resolve(name, phase, root=ROOT):
    if name == "baseline":
        name = mapping(root / "configs/baseline.yaml")["experiment"]
    for key, study, variant in catalog(root):
        if name == key:
            break
    else:
        raise ValueError(f"Unknown experiment {name!r}. Run 'list' to see available variants.")
    protocol = mapping(root / "configs/protocols" / (identifier(variant.get("protocol",study["protocol"])) + ".yaml"))
    if phase not in available_phases(study, variant, root) or phase not in protocol:
        raise ValueError(f"No {phase} protocol for {name}")
    params = protocol[phase]
    if phase != "audit" and params["envs"] < 1:
        raise ValueError("Expected a positive number of environments")
    if phase == "train" and not (params["iterations"] > 0 and
                                  0 <= params["warmup"] <= params["iterations"]):
        raise ValueError("Invalid training budget")
    options = dict(variant)
    label = options.pop("label", key)
    protocol_name = options.pop("protocol",study["protocol"])
    return {
        "name": key, "phase": phase, "question": study["question"],
        "group": study["group"], "study_directory": study["directory"], "label": label,
        "control": study.get("control"), "backend": study["backend"],
        "protocol": protocol_name, "task": identifier(protocol["task"]),
        "settings": params, "variant": options,
    }
