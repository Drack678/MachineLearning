"""Neural function approximators of the agents.

``hidden_dim = 0`` turns every network into a linear model; together with classical
features this is the ``no_deep`` ablation.
"""

from __future__ import annotations

import torch
from torch import nn


def mlp(in_dim: int, hidden_dim: int) -> tuple[nn.Module, int]:
    """Two-layer SiLU trunk (W3 style). Returns (module, output dim)."""
    if hidden_dim <= 0:
        return nn.Identity(), in_dim
    trunk = nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.SiLU(),
    )
    return trunk, hidden_dim


class CandidateDuelingQNet(nn.Module):
    """Dueling Q-network over a *set* of candidates (writer).

    Every candidate is embedded with the same trunk together with the context, so the
    network is permutation-equivariant and independent of where a sentence appears in the
    candidate list:

        h_k = phi([c_k, ctx]);  A_k = a(h_k);  V = v(mean_k h_k)
        Q_k = V + A_k - mean_k A_k
    """

    def __init__(self, n_candidates: int, cand_dim: int, ctx_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.k, self.f, self.c = n_candidates, cand_dim, ctx_dim
        self.phi, out = mlp(cand_dim + ctx_dim, hidden_dim)
        self.adv = nn.Linear(out, 1)
        self.value = nn.Linear(out, 1)

    def split_obs(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cands = obs[:, : self.k * self.f].reshape(-1, self.k, self.f)
        ctx = obs[:, self.k * self.f :]
        return cands, ctx

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        cands, ctx = self.split_obs(obs)
        x = torch.cat([cands, ctx.unsqueeze(1).expand(-1, self.k, -1)], dim=-1)
        h = self.phi(x)
        adv = self.adv(h).squeeze(-1)
        value = self.value(h.mean(1))
        return value + adv - adv.mean(-1, keepdim=True)


class DuelingQNet(nn.Module):
    """Classic dueling Q-network on a flat observation (evaluator), as in W3."""

    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int) -> None:
        super().__init__()
        self.trunk, out = mlp(obs_dim, hidden_dim)
        self.value = nn.Linear(out, 1)
        self.adv = nn.Linear(out, n_actions)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        h = self.trunk(obs)
        adv = self.adv(h)
        return self.value(h) + adv - adv.mean(-1, keepdim=True)


class BernoulliPolicy(nn.Module):
    """Editor actor-critic: logit of P(flag | sentence) and a state-value baseline V(sentence)."""

    def __init__(self, obs_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.trunk, out = mlp(obs_dim, hidden_dim)
        self.head = nn.Linear(out, 1)
        self.value = nn.Linear(out, 1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(obs)).squeeze(-1)

    def forward_with_value(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(obs)
        return self.head(h).squeeze(-1), self.value(h).squeeze(-1)
