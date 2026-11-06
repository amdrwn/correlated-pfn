"""M0 check: how much rank does the true posterior covariance need?

The model's covariance is L L^T + diag(d). The GP posterior predictive is
K_post + sn^2 I, so diag(d) can absorb the noise and L L^T must capture K_post.
Effective rank here = number of eigenvalues of K_post above the noise floor sn^2
(smaller directions are swamped by observation noise anyway).

Usage: python scripts/rank_check.py
"""

import torch

from correlated_pfn.data import sample_tasks
from correlated_pfn.oracle import gp_posterior

D = torch.float64
g = torch.Generator().manual_seed(0)
M, B = 64, 200

print(f"{'ell':>6} {'N':>4} {'median rank':>12} {'90th pct':>9} {'max':>5}")
for ell_val in [0.1, 0.2, 0.3, 0.5, 1.0]:
    for n_ctx in [1, 10, 50]:
        ell = torch.full((B,), ell_val, dtype=D)
        sn = torch.full((B,), 0.05, dtype=D)
        tb = sample_tasks(B, n_ctx, M, generator=g, dtype=torch.float64, ell=ell, sn=sn)
        _, cov, _ = gp_posterior(tb.xc, tb.yc, tb.xt, tb.ell, tb.sn)
        k_post = cov - (sn**2)[:, None, None] * torch.eye(M, dtype=D)
        eig = torch.linalg.eigvalsh(k_post)
        rank = (eig > (sn**2)[:, None]).sum(-1).double()
        print(f"{ell_val:>6.2f} {n_ctx:>4} {rank.median().item():>12.0f} "
              f"{rank.quantile(0.9).item():>9.0f} {rank.max().item():>5.0f}")
