"""GP task sampler: the prior the PFN is trained on.

Each task is one function f ~ GP(0, k) on x in [-1, 1] with an RBF kernel,
observed with Gaussian noise. Hyperparameters are drawn per task:
    lengthscale ell ~ LogUniform[ELL_MIN, ELL_MAX]
    noise std   sn  ~ LogUniform[SN_MIN,  SN_MAX]
    output scale sf = 1 (fixed)

Shapes use B = batch of tasks, N = context points, M = target points.
"""

import math
from dataclasses import dataclass

import torch

ELL_MIN, ELL_MAX = 0.1, 1.0
SN_MIN, SN_MAX = 0.01, 0.2
X_MIN, X_MAX = -1.0, 1.0


def rbf_kernel(x1: torch.Tensor, x2: torch.Tensor, ell: torch.Tensor, sf: float = 1.0) -> torch.Tensor:
    """RBF kernel k(x, x') = sf^2 exp(-(x - x')^2 / (2 ell^2)).

    x1: (B, P), x2: (B, Q), ell: (B,)  ->  (B, P, Q)
    """
    diff = x1.unsqueeze(-1) - x2.unsqueeze(-2)  # (B, P, Q)
    return sf**2 * torch.exp(-0.5 * (diff / ell[:, None, None]) ** 2)


PERIOD = 0.5  # periodic kernel, used only for out-of-distribution tests


def matern12_kernel(x1: torch.Tensor, x2: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
    """Matern-1/2 (exponential) kernel exp(-|x - x'| / ell): rough, non-differentiable paths."""
    diff = (x1.unsqueeze(-1) - x2.unsqueeze(-2)).abs()
    return torch.exp(-diff / ell[:, None, None])


def periodic_kernel(x1: torch.Tensor, x2: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
    """Periodic kernel exp(-2 sin^2(pi |x - x'| / PERIOD) / ell^2)."""
    diff = (x1.unsqueeze(-1) - x2.unsqueeze(-2)).abs()
    return torch.exp(-2 * torch.sin(math.pi * diff / PERIOD) ** 2 / ell[:, None, None] ** 2)


KERNELS = {"rbf": rbf_kernel, "matern12": matern12_kernel, "periodic": periodic_kernel}


def kernel(x1: torch.Tensor, x2: torch.Tensor, ell: torch.Tensor, kind: str = "rbf") -> torch.Tensor:
    return KERNELS[kind](x1, x2, ell)


def log_uniform(n: int, low: float, high: float, generator: torch.Generator | None = None,
                device=None, dtype=torch.float32) -> torch.Tensor:
    """n draws with log(value) uniform on [log low, log high]."""
    u = torch.rand(n, generator=generator, device=device, dtype=dtype)
    return torch.exp(math.log(low) + u * (math.log(high) - math.log(low)))


def sample_hypers(batch: int, generator: torch.Generator | None = None, device=None,
                  dtype=torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw (ell, sn) for each task from the log-uniform hyperpriors."""
    ell = log_uniform(batch, ELL_MIN, ELL_MAX, generator, device, dtype)
    sn = log_uniform(batch, SN_MIN, SN_MAX, generator, device, dtype)
    return ell, sn


def sample_gp(x: torch.Tensor, ell: torch.Tensor, sn: torch.Tensor,
              generator: torch.Generator | None = None, kind: str = "rbf") -> torch.Tensor:
    """Noisy GP observations at x: y ~ N(0, K + sn^2 I), sampled via Cholesky.

    x: (B, P), ell, sn: (B,)  ->  (B, P)
    """
    B, P = x.shape
    C = kernel(x, x, ell, kind) + (sn**2)[:, None, None] * torch.eye(P, dtype=x.dtype, device=x.device)
    L = torch.linalg.cholesky(C)
    z = torch.randn(B, P, 1, generator=generator, dtype=x.dtype, device=x.device)
    return (L @ z).squeeze(-1)


@dataclass
class TaskBatch:
    xc: torch.Tensor   # (B, N) context inputs
    yc: torch.Tensor   # (B, N) noisy context observations
    xt: torch.Tensor   # (B, M) target inputs
    yt: torch.Tensor   # (B, M) noisy target observations (what the model predicts)
    ell: torch.Tensor  # (B,)   true lengthscale (never shown to the model)
    sn: torch.Tensor   # (B,)   true noise std   (never shown to the model)


def sample_tasks(batch: int, n_ctx: int, n_tgt: int, generator: torch.Generator | None = None,
                 device=None, dtype=torch.float32, ell: torch.Tensor | None = None,
                 sn: torch.Tensor | None = None, kind: str = "rbf") -> TaskBatch:
    """A batch of GP regression tasks sharing one context size N.

    y is drawn jointly at all N + M locations, then split into context and targets.
    Pass ell / sn to fix the hyperparameters, or kind to change the kernel
    (both only for out-of-distribution test sets).
    """
    if ell is None or sn is None:
        ell_s, sn_s = sample_hypers(batch, generator, device, dtype)
        ell = ell_s if ell is None else ell
        sn = sn_s if sn is None else sn
    ell, sn = ell.to(device=device, dtype=dtype), sn.to(device=device, dtype=dtype)
    x = X_MIN + (X_MAX - X_MIN) * torch.rand(batch, n_ctx + n_tgt, generator=generator,
                                             device=device, dtype=dtype)
    y = sample_gp(x, ell, sn, generator, kind)
    return TaskBatch(xc=x[:, :n_ctx], yc=y[:, :n_ctx], xt=x[:, n_ctx:], yt=y[:, n_ctx:],
                     ell=ell, sn=sn)
