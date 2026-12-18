"""Three-dimensional DUNE-inspired dual features, not NeuPAN's original model.
Architecture follows Ruihua Han's NeuPAN ObsPointNet (GPL-3.0-or-later),
upstream revision 29c35f7c8edbd466c9ea2a6e7fa15878961b5714.
Added: 3D box geometry, feasible dual normalization, exposed hidden features.
"""
# SPDX-License-Identifier: GPL-3.0-or-later
import torch
from torch import nn


class Dune3D(nn.Module):
    def __init__(self, half_extents):
        super().__init__()
        self.register_buffer('half_extents', torch.tensor(half_extents, dtype=torch.float32))
        layers = []
        for block in range(2):
            layers.extend([nn.Linear(3 if block == 0 else 32, 32), nn.LayerNorm(32),
                           nn.Tanh(), nn.Linear(32, 32), nn.ReLU()])
        layers.extend([nn.Linear(32, 32), nn.LayerNorm(32), nn.Tanh()])
        self.encoder = nn.Sequential(*layers)
        self.dual_head = nn.Linear(32, 6)
        nn.init.constant_(self.dual_head.bias, 0.1)

    def forward(self, points):
        hidden = self.encoder(points)
        raw = torch.relu(self.dual_head(hidden))
        # G=[I;-I], so G^T mu = mu[:3]-mu[3:]. Normalize to dual feasibility.
        normal = raw[..., :3] - raw[..., 3:]
        scale = normal.norm(dim=-1, keepdim=True).clamp_min(1.)
        mu = raw / scale
        direction = -(mu[..., :3] - mu[..., 3:])
        residual = torch.cat([points - self.half_extents, -points - self.half_extents], -1)
        dual_objective = (mu * residual).sum(-1)
        distance = dual_objective.clamp_min(0.)
        features = torch.cat([points, mu, direction, distance.unsqueeze(-1), hidden], -1)
        return dict(features=features, mu=mu, direction=direction,
                    distance=distance, dual_objective=dual_objective)


def analytic_distance(points, half_extents):
    return (points.abs() - half_extents).clamp_min(0.).norm(dim=-1)


def analytic_dual(points, half_extents):
    delta = (points.abs() - half_extents).clamp_min(0.)
    unit = delta / delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.cat([unit * (points >= 0), unit * (points < 0)], -1)


class AnalyticBoxFeatures(nn.Module):
    """Match the DUNE3D channels using exact box geometry and zero learned channels."""

    def __init__(self, half_extents):
        super().__init__()
        self.register_buffer("half_extents", torch.tensor(half_extents, dtype=torch.float32))

    def forward(self, points):
        distance = analytic_distance(points, self.half_extents)
        dual = analytic_dual(points, self.half_extents)
        direction = -(dual[..., :3] - dual[..., 3:])
        hidden_padding = points.new_zeros((*points.shape[:-1], 32))
        features = torch.cat((points, dual, direction, distance.unsqueeze(-1), hidden_padding), dim=-1)
        return {"features": features, "distance": distance}
