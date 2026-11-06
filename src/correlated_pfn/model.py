"""Prior-data fitted transformer with a low-rank-plus-diagonal Gaussian head.

Context tokens (x, y) and target tokens (x) go through one transformer encoder.
Context attends to context; each target attends to the context and to itself, never
to other targets. So a target's prediction does not depend on which other targets
were queried, and the covariance Sigma_ij = <l_i, l_j> + d_i delta_ij is consistent
across target sets.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Distribution, Independent, LowRankMultivariateNormal, Normal

MIN_VAR = 1e-4


@dataclass
class ModelConfig:
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 512
    rank: int = 32        # r = 0 gives the diagonal-only baseline
    dropout: float = 0.0


def mlp(d_in: int, d: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Linear(d, d))


def attention_mask(n_ctx: int, n_tgt: int, device=None) -> torch.Tensor:
    """(N+M, N+M) boolean mask, True = blocked.

    Rows are queries, columns are keys. Every token may attend to the context;
    a target may also attend to itself.
    """
    S = n_ctx + n_tgt
    blocked = torch.ones(S, S, dtype=torch.bool, device=device)
    blocked[:, :n_ctx] = False
    idx = torch.arange(n_ctx, S, device=device)
    blocked[idx, idx] = False
    return blocked


class CorrelatedPFN(nn.Module):
    def __init__(self, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = cfg
        self.ctx_embed = mlp(2, cfg.d_model)   # (x, y)
        self.tgt_embed = mlp(1, cfg.d_model)   # (x)
        layer = nn.TransformerEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg.n_layers, norm=nn.LayerNorm(cfg.d_model),
                                             enable_nested_tensor=False)
        self.head = nn.Linear(cfg.d_model, 2 + cfg.rank)   # mean, raw variance, factor row

    def forward(self, xc: torch.Tensor, yc: torch.Tensor,
                xt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """xc, yc: (B, N); xt: (B, M)  ->  mean (B, M), d (B, M), L (B, M, r)"""
        N, M = xc.shape[1], xt.shape[1]
        ctx = self.ctx_embed(torch.stack([xc, yc], dim=-1))   # (B, N, d)
        tgt = self.tgt_embed(xt.unsqueeze(-1))                # (B, M, d)
        h = self.encoder(torch.cat([ctx, tgt], dim=1), mask=attention_mask(N, M, xc.device))
        out = self.head(h[:, N:])                             # (B, M, 2 + r)
        mean = out[..., 0]
        d = F.softplus(out[..., 1]) + MIN_VAR
        L = out[..., 2:]
        return mean, d, L


def predictive(mean: torch.Tensor, d: torch.Tensor, L: torch.Tensor) -> Distribution:
    """The joint Gaussian N(mean, L L^T + diag(d)) over the M targets of each task."""
    if L.shape[-1] == 0:
        return Independent(Normal(mean, d.sqrt()), 1)
    return LowRankMultivariateNormal(mean, cov_factor=L, cov_diag=d)


def joint_nll(mean: torch.Tensor, d: torch.Tensor, L: torch.Tensor, yt: torch.Tensor) -> torch.Tensor:
    """Mean joint negative log-likelihood per target point (scalar).

    LowRankMultivariateNormal uses the Woodbury identity: O(M r^2), no M x M inverse.
    """
    return -predictive(mean, d, L).log_prob(yt).mean() / yt.shape[-1]
