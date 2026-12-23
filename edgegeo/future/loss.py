"""Join offline labels by identity, then average over observed elements per field."""
from typing import Dict, NamedTuple

import torch
from torch.nn import functional as F


class LossReport(NamedTuple):
    total: torch.Tensor
    terms: Dict[str, torch.Tensor]
    counts: Dict[str, int]


def prediction_loss(pred, labels):
    """One prediction task and decision. Empty supervision gives connected zero."""
    index = {key: i for i, key in enumerate(pred.keys)}
    seen = set()
    rows = {name: [] for name in pred.raw}
    for label in labels:
        if label.key not in index or label.key in seen or label.spec != pred.spec:
            raise ValueError("Unknown, duplicate or incompatible candidate label")
        seen.add(label.key)
        for name, field in label.fields.items():
            if name not in rows:
                raise ValueError("Unexpected target field " + name)
            n = 1 if name == "room" else pred.raw[name].size(1)
            if field.value.shape != (n,) or field.known.shape != (n,) or field.known.dtype != torch.bool:
                raise ValueError("Invalid value or mask shape for " + name)
            rows[name].append((index[label.key], field))

    terms, counts = {}, {}
    for name, raw in pred.raw.items():
        # Empty slice avoids NaN * 0 on unobserved values.
        terms[name], counts[name] = raw[:0].sum(), 0
        if not rows[name]:
            continue
        idx, fields = zip(*rows[name])
        ids = torch.tensor(idx, device=raw.device, dtype=torch.long)
        known = torch.stack([f.known.to(raw.device) for f in fields])
        y = torch.stack([f.value.detach().to(raw) for f in fields])[known]
        if not y.numel():
            continue
        if not torch.isfinite(y).all():
            raise ValueError("Non-finite observed target for " + name)
        counts[name] = y.numel()
        if name == "room":
            if not ((y == y.round()) & (y >= 0) & (y < raw.size(1))).all():
                raise ValueError("Invalid room class")
            terms[name] = F.cross_entropy(raw[ids][known[:, 0]], y.long())
        elif name in ("occupied", "connected", "landmark", "success"):
            if not ((y == 0) | (y == 1)).all():
                raise ValueError("Expected binary labels")
            terms[name] = F.binary_cross_entropy_with_logits(raw[ids][known], y)
        else:
            terms[name] = F.smooth_l1_loss(pred.values[name][ids][known], y)
    return LossReport(sum(terms.values()), terms, counts)
