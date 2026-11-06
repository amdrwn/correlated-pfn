"""Oracle NLLs on the training script's fixed validation set.

Joint NLL per target point, per context size, of:
    true-hyper GP   knows ell and sn (an unreachable lower bound)
    Bayes mixture   averages over the hyperprior (the bound for any model)
    moment-matched  best single Gaussian (the achievable target for our model)
Compare with the val_nll_n* columns in runs/<name>/log.csv.

Usage: python scripts/oracle_reference.py
"""

import torch

from correlated_pfn.oracle import (bayes_oracle, gaussian_log_prob, gp_posterior, hyper_grid,
                                   mixture_log_prob, moment_match)
from correlated_pfn.train import TrainConfig, make_val_set

cfg = TrainConfig()
ell_k, sn_k = hyper_grid()

print(f"{'N':>4} {'true-hyper GP':>14} {'Bayes mixture':>14} {'moment-matched':>15}")
for n_ctx, tb in make_val_set(cfg, torch.device("cpu")).items():
    yt = tb.yt.double()
    mean, cov, _ = gp_posterior(tb.xc, tb.yc, tb.xt, tb.ell, tb.sn)
    true_nll = -gaussian_log_prob(yt, mean, cov).mean()

    mix, mm = [], []
    for i in range(0, yt.shape[0], 16):
        s = slice(i, i + 16)
        log_w, means, covs = bayes_oracle(tb.xc[s], tb.yc[s], tb.xt[s], ell_k, sn_k)
        mix.append(-mixture_log_prob(yt[s], log_w, means, covs))
        mu, c = moment_match(log_w, means, covs)
        mm.append(-gaussian_log_prob(yt[s], mu, c))
    m = cfg.n_tgt
    print(f"{n_ctx:>4} {true_nll / m:>14.4f} {torch.cat(mix).mean() / m:>14.4f} {torch.cat(mm).mean() / m:>15.4f}")
