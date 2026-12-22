"""Task-conditioned single-corridor pooling for frozen ETP-R1."""
import torch
from torch import nn
from torch.nn import functional as F
from .lg1 import CONFIDENCE, transform

IGE = tuple('move-ige-'+name for name in ('fixed','text','pose','shape','visual'))
FIXED, TEXT, POSE, SHAPE, VISUAL = IGE
POINT_DIM = 53  # DUNE 45, normalized position/bearing 4, local section measurements 4
MAX_POINTS = 96


def evidence(arm, encoded, chosen, along, lateral, length, width, direction, frame, visible):
    """Preserve the original DUNE sample. Profile uses all corridor returns."""
    bank = encoded.new_zeros(MAX_POINTS, POINT_DIM + 1)
    n = encoded.size(0)
    bank[:n, :45] = encoded
    bank[:n, -1] = 1
    if arm in (POSE, SHAPE, VISUAL):
        t = (along / length).clamp(0, 1)
        bank[:n, 45] = t[chosen] * 2 - 1
        bank[:n, 46] = lateral[chosen] / width
        bank[:n, 47] = direction @ frame.right[0]
        bank[:n, 48] = direction @ frame.forward[0]
    if arm == SHAPE:
        bucket = (t * 9).long().clamp(max=8)
        slices = torch.arange(9, device=t.device)[:, None] == bucket[None]
        side = lateral / width
        left = (-side).masked_fill(~slices | (side >= 0), 1.).min(1).values
        right = side.masked_fill(~slices | (side < 0), 1.).min(1).values
        coverage = visible.reshape(9, 3).float().mean(1)
        observed = slices.any(1) | (coverage >= 2/3)
        span = .5 * (left+right)
        change = torch.zeros_like(span)
        change[1:] = (span[1:]-span[:-1]) * (observed[1:] & observed[:-1])
        profile = torch.stack((span*observed, change, coverage, observed.float()),1)
        bank[:n, 49:53] = profile[bucket[chosen]]
    return bank


class InstructionPool(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.query = nn.Linear(hidden, 16, bias=False)
        self.key = nn.Linear(POINT_DIM, 16, bias=False)
        self.register_buffer('fixed', (torch.arange(hidden) % 2).float()*2-1)

    def forward(self, arm, base, bank, words, mask, visual):
        """Pool only observed points. No text-only score or unobserved-edge bias."""
        valid = mask.bool().reshape(-1, 1)
        word = words.detach().float().masked_fill(~valid, 0)
        sentence = word.sum(0) / valid.sum().clamp_min(1)
        text = self.fixed if arm == FIXED else F.layer_norm(sentence,(sentence.size(-1),))
        if arm == VISUAL:
            visual = F.layer_norm(visual.detach().float(),(text.size(-1),))
            text = (text[None] + visual) * (2 ** -.5)
        query = self.query(text).view(1,1,16) if arm != VISUAL else self.query(text).unsqueeze(1)
        tokens, obs = bank[..., :-1].detach().float(), bank[..., -1].bool()
        scores = (self.key(tokens)*query).sum(-1) / 4
        weights = torch.softmax(scores.masked_fill(~obs, -1.e4), -1) * obs.float()
        pooled = (weights.unsqueeze(-1)*tokens).sum(1)
        # Preserve LG1-C channel offsets for the gate.
        x = torch.cat((pooled[:,:45], base[:,45:], pooled[:,45:]),1)
        return transform(x, CONFIDENCE)
