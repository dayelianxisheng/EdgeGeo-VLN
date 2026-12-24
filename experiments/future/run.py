"""A minimal independent study. The only inputs are the plan and a synthetic fixture."""
import argparse
import json
from pathlib import Path

from scripts.audit_future import main as audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if plan["phase"] != "audit":
        raise ValueError("These prediction heads have no closed-loop training backend")
    arm = plan["name"].split("/")[-1]
    report, = audit([arm], seed=plan["settings"]["seed"])
    report.update(episodes=0, updates=0, training_samples=0, protocol=plan["protocol"])
    (args.plan.parent / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
