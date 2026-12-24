"""Pretrain the DUNE3D encoder on synthetic point-to-box distances."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from edgegeo.components.dune3d import Dune3D, analytic_distance, analytic_dual
from edgegeo.io import write_json


def sample_points(count, half_extents, seed):
    rng = np.random.RandomState(seed)
    # 40% uniform in a 12 m cube, 40% near robot surfaces, 20% inside.
    points = rng.uniform(-6.0, 6.0, (count, 3)).astype(np.float32)
    near = slice(count * 2 // 5, count * 4 // 5)
    size = near.stop - near.start
    points[near] = rng.uniform(-1.0, 1.0, (size, 3)) * half_extents
    axis = rng.randint(0, 3, size)
    sign = rng.choice([-1.0, 1.0], size)
    points[np.arange(near.start, near.stop), axis] = sign * (
        half_extents[axis] + rng.uniform(-0.05, 0.30, size)
    )
    points[near.stop:] = rng.uniform(-1.0, 1.0, (count - near.stop, 3)) * half_extents
    rng.shuffle(points)
    values = torch.from_numpy(points)
    labels = analytic_distance(values, torch.from_numpy(half_extents))
    return values, labels


@torch.no_grad()
def measure(model, points, target):
    result = model.eval()(points)
    error = (result["distance"] - target).abs()
    return {
        "mae_m": float(error.mean()),
        "rmse_m": float(error.square().mean().sqrt()),
        "lower_bound_violation_m": float((result["distance"] - target).clamp_min(0).max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--half-extents", type=float, nargs=3, default=(0.10, 0.10, 0.75),
                        metavar=("X", "Y", "Z"))
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--validate-every", type=int, default=200)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.updates, args.batch_size, args.validate_every) < 1:
        parser.error("updates, batch size, and validation interval must be positive")
    if any(not np.isfinite(value) or value <= 0 for value in args.half_extents):
        parser.error("half extents must be finite positive metres")

    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    torch.manual_seed(58)
    half_extents = np.asarray(args.half_extents, dtype=np.float32)
    train_x, train_y = [value.to(device) for value in sample_points(65536, half_extents, 58001)]
    val_x, val_y = [value.to(device) for value in sample_points(8192, half_extents, 58002)]
    test_x, test_y = [value.to(device) for value in sample_points(8192, half_extents, 58003)]
    model = Dune3D(half_extents).to(device)
    box = model.half_extents
    residual = torch.cat((val_x - box, -val_x - box), dim=-1)
    exact = (residual * analytic_dual(val_x, box)).sum(-1)
    torch.testing.assert_close(exact, val_y, atol=2e-6, rtol=1e-6)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0)
    best = float("inf")
    checkpoint = args.output / "best_dune3d.pt"
    selected = None
    for update in range(1, args.updates + 1):
        model.train()
        idx = torch.randint(len(train_x), (args.batch_size,), device=device)
        loss = F.smooth_l1_loss(model(train_x[idx])["dual_objective"], train_y[idx])
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at update {update}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        if update % args.validate_every == 0 or update == args.updates:
            metrics = measure(model, val_x, val_y)
            print(f"update={update} loss={float(loss.detach()):.6f} val_mae_m={metrics['mae_m']:.6f}", flush=True)
            if metrics["mae_m"] < best:
                selected = {"model": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                            "step": update, "half_extents": list(args.half_extents), "validation": metrics}
                best = metrics["mae_m"]
                temporary = checkpoint.with_suffix(".tmp")
                torch.save(selected, temporary)
                temporary.replace(checkpoint)
    model.load_state_dict(selected["model"])
    write_json(args.output / "metrics.json", {
        "half_extents_m": list(args.half_extents),
        "updates": args.updates, "batch_size": args.batch_size, "selected_update": selected["step"],
        "validation": selected["validation"], "test": measure(model, test_x, test_y),
    })


if __name__ == "__main__":
    main()
