"""Local-only reranking experiments. No state, future observations or goal labels."""
import torch

LG1 = tuple('move-lg1-' + arm for arm in ('a', 'b', 'c', 'd', 'd2'))
RELATIVE, CONFIDENCE, POSITION, POSITION_FOV = LG1[1:]


def transform(x, arm):
    """One row per direct MOVE, zero rows denote unobserved corridors."""
    if not x.size(0):
        return x
    if arm == RELATIVE:
        valid = ((x[:, 47:48] > 0) | (x[:, 48:49] > 0)).float()
        n = valid.sum(0).clamp_min(1)
        centered = (x - (x * valid).sum(0) / n) * valid
        scale = (centered.square().sum(0) / n).clamp_min(1e-4).sqrt()
        return centered / scale
    if arm == CONFIDENCE:
        # A visible free corridor needs no obstacle returns. Dense observed
        # obstacles still give evidence if they occlude the rest of the path.
        coverage, density = x[:, 48:49], x[:, 47:48]
        confidence = coverage + (1 - coverage) * density * .5
        return x * confidence
    return x


def direct_group(raw, direct):
    """Keep the native action group and guard STOP, including all-empty rows."""
    native = raw.argmax(1)
    eligible = torch.cat((torch.zeros_like(raw[:, :1], dtype=torch.bool), direct), 1)
    return direct & eligible.gather(1, native[:, None])


def position_features(along, lateral, clear, length, width, visible, in_view=None):
    """Normalized locations and a signed change in observed corridor width."""
    out = visible.new_zeros(5, dtype=torch.float32)
    # Leading visible interval among nine stations, at least two of three rays.
    seen = (visible.reshape(9, 3).sum(1) >= 2).float()
    if in_view is None:
        out[3] = seen.cumprod(0).mean()
    else:
        # Skip only the initial blind zone. A missing or blocked depth *in*
        # the FOV must break the run, even if a farther station is visible.
        projectable = in_view.reshape(9, 3).sum(1) >= 2
        started = projectable.long().cumsum(0) > 0
        prefix = torch.where(started, seen, torch.ones_like(seen)).cumprod(0)
        out[3] = (prefix * started.float()).mean()
    if not along.numel():
        return out
    t = (along / length).clamp(0, 1)
    k = t.masked_fill(clear > clear.min() + 1e-6, 2.).argmin()
    out[0], out[1] = t[k], lateral[k] / width
    # 1 means no observed low-clearance point (or right at the endpoint).
    out[2] = t.masked_fill(clear > .08, 1.).min()
    # Width in the first and final thirds, clipped at the corridor boundaries.
    # Suppress the difference when either third has no visibility evidence.
    offset = lateral.abs() / width
    windows = torch.stack((t < 1/3, t >= 2/3))
    left = offset.masked_fill(~windows | (lateral >= 0), 1.).min(1).values
    right = offset.masked_fill(~windows | (lateral < 0), 1.).min(1).values
    widths = (left + right) * .5
    out[4] = (widths[1] - widths[0]) * seen[:3].max() * seen[-3:].max()
    return out
