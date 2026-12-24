"""Discover studies from small YAML files. Listing and planning need no GPU libraries."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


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
    for path in sorted((root / "experiments").glob("*/study.yaml")):
        study = mapping(path)
        family = identifier(path.parent.name)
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
    protocol = mapping(root / "configs/protocols" / (identifier(study["protocol"]) + ".yaml"))
    if study["backend"] == "official" or (study["backend"] == "adapter" and variant.get("sampling") == "baseline"):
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
    protocol = mapping(root / "configs/protocols" / (identifier(study["protocol"]) + ".yaml"))
    if phase not in available_phases(study, variant, root) or phase not in protocol:
        raise ValueError(f"No {phase} protocol for {name}")
    params = protocol[phase]
    if phase != "audit" and params["envs"] < 1:
        raise ValueError("Expected a positive number of environments")
    if phase == "train" and not (params["iterations"] > 0 and
                                  0 <= params["warmup"] <= params["iterations"]):
        raise ValueError("Invalid training budget")
    return {
        "name": key, "phase": phase, "question": study["question"],
        "control": study.get("control"), "backend": study["backend"],
        "protocol": study["protocol"], "task": identifier(protocol["task"]),
        "settings": params, "variant": variant,
    }
