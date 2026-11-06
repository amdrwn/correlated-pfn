"""M0 check: is the Bayes-oracle hyperparameter grid fine enough?

The Bayes oracle is a quadrature approximation over (log ell, log sn). Refine the
grid and see how much the mixture NLL per target point changes. We want the
change from the chosen grid to the next refinement to be < 0.005 nats per point.

Usage: python scripts/grid_convergence.py
"""

import torch

from correlated_pfn.data import sample_tasks
from correlated_pfn.oracle import bayes_oracle, hyper_grid, mixture_log_prob

D = torch.float64
GRIDS = [(10, 5), (20, 10), (40, 20), (80, 40)]
M, TASKS = 64, 40
g = torch.Generator().manual_seed(0)

print(f"{'N':>4} " + " ".join(f"{f'{a}x{b}':>9}" for a, b in GRIDS) + "   (mean |NLL - finest| per point, nats)")
for n_ctx in [1, 10, 50]:
    tb = sample_tasks(TASKS, n_ctx, M, generator=g, dtype=D)
    nll = torch.zeros(len(GRIDS), TASKS, dtype=D)
    for gi, (a, b) in enumerate(GRIDS):
        ell_k, sn_k = hyper_grid(a, b)
        for t in range(TASKS):  # one task at a time keeps memory small
            sl = slice(t, t + 1)
            log_w, means, covs = bayes_oracle(tb.xc[sl], tb.yc[sl], tb.xt[sl], ell_k, sn_k)
            nll[gi, t] = -mixture_log_prob(tb.yt[sl], log_w, means, covs)[0] / M
    err = (nll - nll[-1]).abs().mean(1)
    worst = (nll - nll[-1]).abs().max(1).values
    print(f"{n_ctx:>4} " + " ".join(f"{e:>9.4f}" for e in err)
          + "   worst: " + " ".join(f"{w:.4f}" for w in worst))
