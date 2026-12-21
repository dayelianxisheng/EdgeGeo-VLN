"""Independent local and global residual scores on MOVE candidates."""

import torch
from torch import nn
from torch.nn import functional as F

from .geometry import FEATURE_SIZE


ALL_MOVES = "move-lg-both-all"
ARMS = ("move-lg-local", "move-lg-global", "move-lg-both", ALL_MOVES)


class LocalGlobalReadout(nn.Module):
    """Use frozen contextual graph nodes, with a diagonal text matching head.

    All arms observe exactly the same candidates. Disabled heads own no weights.
    No rollout state or target annotation is held by this module.
    """

    def __init__(self, arm, hidden):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.hidden = hidden
        self.local_head = None if arm == "move-lg-global" else nn.Linear(FEATURE_SIZE, 1, bias=False)
        self.global_head = None if arm == "move-lg-local" else nn.Linear(hidden, 1, bias=False)
        for param in self.parameters():
            nn.init.zeros_(param)

    def forward(self, geometry, nodes, words, mask):
        """One graph: [edges,51], [edges,D], [tokens,D], [tokens]."""
        if nodes.shape != (geometry.size(0), self.hidden) or words.shape != (mask.numel(), self.hidden):
            raise ValueError("Inconsistent ETP-R1 graph/text dimensions")
        zero = geometry.new_zeros(geometry.size(0), dtype=torch.float32)
        local, task = zero, zero
        if self.local_head is not None:
            local = self.local_head(geometry.detach().float()).squeeze(-1).float()
        if self.global_head is not None:
            valid = mask.bool().reshape(-1, 1)
            # Exclude padding even when padded embeddings contain NaNs.
            text = words.detach().float().masked_fill(~valid, 0).sum(0) / valid.sum().clamp_min(1)
            context = F.layer_norm(nodes.detach().float(), (self.hidden,))
            interaction = context * F.layer_norm(text, (self.hidden,))
            task = self.global_head(interaction).squeeze(-1).float()
        return local, task

    def gradients(self):
        return {name + "_grad_l1": float(head.weight.grad.detach().abs().sum())
                if head.weight.grad is not None else 0.0
                for name, head in self.named_children()}
