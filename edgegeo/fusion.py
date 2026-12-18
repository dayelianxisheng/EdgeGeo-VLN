"""Read candidate-aligned geometry with the navigation instruction."""

import torch
from torch import nn

from .geometry import FEATURE_SIZE, SEGMENTS, SOURCES


class EdgeGeometryResidual(nn.Module):
    """Read available segments using candidate-conditioned instruction features."""

    def __init__(self, nav_size=768, width=96):
        super().__init__()
        self.node_query = nn.Linear(nav_size, width)
        self.language_key = nn.Linear(nav_size, width)
        self.token_encoder = nn.Sequential(
            nn.Linear(FEATURE_SIZE, width), nn.LayerNorm(width), nn.GELU(),
        )
        self.segment = nn.Parameter(torch.empty(SEGMENTS, width))
        self.source = nn.Parameter(torch.empty(SOURCES, width))
        nn.init.normal_(self.segment, std=0.02)
        nn.init.normal_(self.source, std=0.02)
        self.read_key = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, nav_size, bias=False)
        nn.init.zeros_(self.output.weight)
        self.fusion_weight = nn.Parameter(torch.zeros(()))
        self.scale = width ** -0.5

    def forward(self, nodes, language, language_mask, tokens, token_mask, language_log_prior=None):
        query = self.node_query(nodes)
        words = self.language_key(language)
        language_logits = (query @ words.T) * self.scale
        if language_log_prior is not None:
            language_logits = language_logits.float() + language_log_prior
        language_scores = _masked_softmax(language_logits, language_mask).to(words.dtype)
        query = query + language_scores @ words
        geometry = self.token_encoder(tokens)
        geometry = geometry + self.segment[None, None] + self.source[None, :, None]
        geometry = geometry.flatten(1, 2)
        keys = self.read_key(geometry)
        logits = (keys * query[:, None]).sum(-1) * self.scale
        weights = _masked_softmax(logits, token_mask.flatten(1, 2))
        readout = (weights[..., None] * geometry).sum(1)
        return self.fusion_weight.sigmoid() * self.output(readout), weights


class LinearGeometryResidual(nn.Module):
    """Project the one current-frame corridor token at its candidate node."""

    def __init__(self, nav_size):
        super().__init__()
        self.output = nn.Linear(FEATURE_SIZE, nav_size, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, nodes, language, language_mask, tokens, token_mask, language_log_prior=None):
        valid = token_mask[:, 0, 0]
        delta = self.output(tokens[:, 0, 0]) * valid[:, None]
        return delta, token_mask.flatten(1, 2).to(delta.dtype)


def _masked_softmax(logits, mask):
    weights = logits.float().masked_fill(~mask, -1e8).softmax(dim=-1)
    weights = weights * mask
    return (weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)).to(logits.dtype)
