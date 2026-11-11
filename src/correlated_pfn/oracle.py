"""Reference predictors for evaluation. float64 throughout, so CPU only on a Mac.

gp_posterior   exact posterior predictive given the true (ell, sn)
bayes_oracle   posterior predictive averaged over the hyperprior: a mixture of GP
               posteriors on a (log ell, log sn) grid, weighted by marginal likelihood
moment_match   the Gaussian with the mixture's mean and covariance, i.e. the best a
               Gaussian-output model trained on NLL can converge to
"""

import math

import torch

from .data import ELL_MAX, ELL_MIN, SN_MAX, SN_MIN, kernel

LOG_2PI = math.log(2.0 * math.pi)


def gaussian_log_prob(y: torch.Tensor, mean: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
    """log N(y | mean, cov) for batched dense covariances.

    y, mean: (..., P), cov: (..., P, P)  ->  (...)
    """
    L = torch.linalg.cholesky(cov)
    r = (y - mean).unsqueeze(-1)
    alpha = torch.linalg.solve_triangular(L, r, upper=False).squeeze(-1)
    P = y.shape[-1]
    logdet = 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
    return -0.5 * ((alpha**2).sum(-1) + logdet + P * LOG_2PI)


def gp_posterior(xc: torch.Tensor, yc: torch.Tensor, xt: torch.Tensor,
                 ell: torch.Tensor, sn: torch.Tensor, kind: str = "rbf") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Posterior predictive of noisy targets, plus the context log marginal likelihood.

    xc, yc: (B, N); xt: (B, M); ell, sn: (B,)
    returns mean (B, M), cov (B, M, M), log p(y_c | ell, sn) (B,)

        mu    = K_tc (K_cc + sn^2 I)^-1 y_c
        Sigma = K_tt - K_tc (K_cc + sn^2 I)^-1 K_ct + sn^2 I
    """
    xc, yc, xt, ell, sn = (t.to(torch.float64) for t in (xc, yc, xt, ell, sn))
    N, M = xc.shape[1], xt.shape[1]
    eye_n = torch.eye(N, dtype=torch.float64, device=xc.device)
    eye_m = torch.eye(M, dtype=torch.float64, device=xc.device)
    noise = (sn**2)[:, None, None]

    Kcc = kernel(xc, xc, ell, kind) + noise * eye_n
    Ktc = kernel(xt, xc, ell, kind)
    Ktt = kernel(xt, xt, ell, kind)

    L = torch.linalg.cholesky(Kcc)
    alpha = torch.cholesky_solve(yc.unsqueeze(-1), L)            # (B, N, 1)
    mean = (Ktc @ alpha).squeeze(-1)                              # (B, M)
    V = torch.linalg.solve_triangular(L, Ktc.transpose(-1, -2), upper=False)  # (B, N, M)
    cov = Ktt - V.transpose(-1, -2) @ V + noise * eye_m
    cov = 0.5 * (cov + cov.transpose(-1, -2))                     # symmetrise

    logdet = 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
    lml = -0.5 * ((yc.unsqueeze(-1) * alpha).sum((-1, -2)) + logdet + N * LOG_2PI)
    return mean, cov, lml


def hyper_grid(n_ell: int = 40, n_sn: int = 20, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Cell midpoints of an n_ell x n_sn grid in (log ell, log sn).

    The hyperprior is log-uniform, so every cell carries equal prior mass.
    40 x 20 is within 0.004 nats/point of an 80 x 40 grid (see DECISIONS.md).
    returns ell_k, sn_k: (K,) with K = n_ell * n_sn
    """
    def mids(lo: float, hi: float, n: int) -> torch.Tensor:
        edges = torch.linspace(math.log(lo), math.log(hi), n + 1, dtype=torch.float64, device=device)
        return torch.exp(0.5 * (edges[:-1] + edges[1:]))

    ell_g, sn_g = torch.meshgrid(mids(ELL_MIN, ELL_MAX, n_ell), mids(SN_MIN, SN_MAX, n_sn), indexing="ij")
    return ell_g.reshape(-1), sn_g.reshape(-1)


def bayes_oracle(xc: torch.Tensor, yc: torch.Tensor, xt: torch.Tensor,
                 ell_k: torch.Tensor, sn_k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hyperparameter-marginalised posterior predictive as a Gaussian mixture.

    xc, yc: (B, N); xt: (B, M); ell_k, sn_k: (K,)
    returns log_w (B, K), means (B, K, M), covs (B, K, M, M)

    ~26 MB per task at K = 800, M = 64, so call it on chunks of ~20 tasks.
    """
    B, K = xc.shape[0], ell_k.shape[0]

    def rep(t: torch.Tensor) -> torch.Tensor:  # (B, P) -> (B*K, P), task-major
        return t.repeat_interleave(K, dim=0)

    ell = ell_k.repeat(B).to(xc.device)
    sn = sn_k.repeat(B).to(xc.device)
    mean, cov, lml = gp_posterior(rep(xc), rep(yc), rep(xt), ell, sn)
    M = xt.shape[1]
    lml = lml.view(B, K)
    log_w = lml - torch.logsumexp(lml, dim=1, keepdim=True)  # equal prior mass per cell
    return log_w, mean.view(B, K, M), cov.view(B, K, M, M)


def mixture_log_prob(y: torch.Tensor, log_w: torch.Tensor, means: torch.Tensor,
                     covs: torch.Tensor) -> torch.Tensor:
    """log sum_k w_k N(y | mu_k, Sigma_k).   y: (B, M) -> (B,)"""
    y = y.to(torch.float64)
    comp = gaussian_log_prob(y.unsqueeze(1), means, covs)  # (B, K)
    return torch.logsumexp(log_w + comp, dim=1)


def moment_match(log_w: torch.Tensor, means: torch.Tensor,
                 covs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and covariance of a Gaussian mixture.

        mu    = sum_k w_k mu_k
        Sigma = sum_k w_k (Sigma_k + mu_k mu_k^T) - mu mu^T
    """
    w = torch.exp(log_w)                                   # (B, K)
    mu = torch.einsum("bk,bkm->bm", w, means)
    second = torch.einsum("bk,bkmn->bmn", w, covs + means.unsqueeze(-1) * means.unsqueeze(-2))
    cov = second - mu.unsqueeze(-1) * mu.unsqueeze(-2)
    cov = 0.5 * (cov + cov.transpose(-1, -2))
    return mu, cov
