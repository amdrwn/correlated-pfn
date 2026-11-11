"""Per-task metrics for a Gaussian prediction N(mean, cov) of the M targets.

Everything is float64 on dense M x M covariances (M = 64 is small), so the same
code scores the model, the oracle and the diagonal baseline. Each function
returns one value per task, shape (B,); NLLs, KL and scores are per target point.
"""

import math

import torch
from scipy.stats import chi2

from .oracle import gaussian_log_prob

LOG_2PI = math.log(2.0 * math.pi)


def joint_nll(y: torch.Tensor, mean: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
    return -gaussian_log_prob(y, mean, cov) / y.shape[-1]


def marginal_nll(y: torch.Tensor, mean: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
    """Average of the per-point univariate NLLs: blind to correlations by design."""
    var = torch.diagonal(cov, dim1=-2, dim2=-1)
    return 0.5 * (LOG_2PI + torch.log(var) + (y - mean) ** 2 / var).mean(-1)


def kl_gauss(mu_p: torch.Tensor, cov_p: torch.Tensor, mu_q: torch.Tensor, cov_q: torch.Tensor) -> torch.Tensor:
    """KL(p || q) between Gaussians, per target point."""
    M = mu_p.shape[-1]
    Lq = torch.linalg.cholesky(cov_q)
    Lp = torch.linalg.cholesky(cov_p)
    A = torch.linalg.solve_triangular(Lq, Lp, upper=False)               # Lq^-1 Lp
    trace = (A**2).sum((-1, -2))
    r = torch.linalg.solve_triangular(Lq, (mu_q - mu_p).unsqueeze(-1), upper=False)
    maha = (r**2).sum((-1, -2))
    logdet = 2 * (torch.log(torch.diagonal(Lq, dim1=-2, dim2=-1)).sum(-1)
                  - torch.log(torch.diagonal(Lp, dim1=-2, dim2=-1)).sum(-1))
    return 0.5 * (trace + maha - M + logdet) / M


def coverage(y: torch.Tensor, mean: torch.Tensor, cov: torch.Tensor, level: float) -> torch.Tensor:
    """Fraction of targets inside the central `level` interval of their marginal."""
    z = torch.distributions.Normal(0.0, 1.0).icdf(torch.tensor(0.5 + level / 2, dtype=torch.float64))
    sd = torch.diagonal(cov, dim1=-2, dim2=-1).sqrt()
    return ((y - mean).abs() <= z * sd).double().mean(-1)


def chi2_pit(y: torch.Tensor, mean: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
    """chi^2_M CDF of the squared Mahalanobis distance: uniform for a correct Gaussian."""
    L = torch.linalg.cholesky(cov)
    r = torch.linalg.solve_triangular(L, (y - mean).unsqueeze(-1), upper=False)
    d2 = (r**2).sum((-1, -2))
    return torch.from_numpy(chi2.cdf(d2.numpy(), df=y.shape[-1]))


def _samples(mean: torch.Tensor, cov: torch.Tensor, n: int, generator: torch.Generator) -> torch.Tensor:
    L = torch.linalg.cholesky(cov)
    z = torch.randn(*mean.shape[:-1], n, mean.shape[-1], generator=generator, dtype=mean.dtype)
    return mean.unsqueeze(-2) + z @ L.transpose(-1, -2)                  # (B, n, M)


def energy_score(y: torch.Tensor, mean: torch.Tensor, cov: torch.Tensor, n: int = 100,
                 generator: torch.Generator | None = None) -> torch.Tensor:
    """E||X - y|| - 0.5 E||X - X'||, per target point (lower is better)."""
    g = generator or torch.Generator().manual_seed(0)
    X = _samples(mean, cov, n, g)
    term1 = (X - y.unsqueeze(-2)).norm(dim=-1).mean(-1)
    term2 = (X[:, :n // 2] - X[:, n // 2:]).norm(dim=-1).mean(-1)
    return (term1 - 0.5 * term2) / y.shape[-1]


def variogram_score(y: torch.Tensor, mean: torch.Tensor, cov: torch.Tensor, p: float = 0.5,
                    n: int = 100, generator: torch.Generator | None = None) -> torch.Tensor:
    """sum_ij (|y_i - y_j|^p - E|X_i - X_j|^p)^2 / M^2: sensitive to getting correlations wrong."""
    g = generator or torch.Generator().manual_seed(0)
    X = _samples(mean, cov, n, g)
    obs = (y.unsqueeze(-1) - y.unsqueeze(-2)).abs() ** p                 # (B, M, M)
    pred = ((X.unsqueeze(-1) - X.unsqueeze(-2)).abs() ** p).mean(1)      # (B, M, M)
    return ((obs - pred) ** 2).mean((-1, -2))


def all_metrics(y, mean, cov, mm_mean=None, mm_cov=None, gp_mean=None, gp_cov=None) -> dict:
    """Every metric for one predictor on one batch of tasks. Returns {name: (B,) tensor}."""
    out = {
        "joint_nll": joint_nll(y, mean, cov),
        "marginal_nll": marginal_nll(y, mean, cov),
        "cov50": coverage(y, mean, cov, 0.5),
        "cov90": coverage(y, mean, cov, 0.9),
        "cov95": coverage(y, mean, cov, 0.95),
        "pit": chi2_pit(y, mean, cov),
        "energy": energy_score(y, mean, cov),
        "variogram": variogram_score(y, mean, cov),
    }
    if mm_mean is not None:
        out["kl_from_mm"] = kl_gauss(mm_mean, mm_cov, mean, cov)
    if gp_mean is not None:
        out["kl_from_gp"] = kl_gauss(gp_mean, gp_cov, mean, cov)
    return out
