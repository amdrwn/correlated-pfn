import math

import numpy as np
import pytest
import torch
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF

from correlated_pfn.data import sample_gp, sample_tasks
from correlated_pfn.oracle import (bayes_oracle, gaussian_log_prob, gp_posterior, hyper_grid,
                          mixture_log_prob, moment_match)

D = torch.float64


@pytest.fixture
def tasks():
    g = torch.Generator().manual_seed(0)
    return sample_tasks(4, n_ctx=12, n_tgt=9, generator=g, dtype=torch.float64)


def test_gp_posterior_matches_sklearn(tasks):
    mean, cov, lml = gp_posterior(tasks.xc, tasks.yc, tasks.xt, tasks.ell, tasks.sn)
    for b in range(4):
        ell, sn = tasks.ell[b].item(), tasks.sn[b].item()
        gpr = GaussianProcessRegressor(kernel=RBF(length_scale=ell, length_scale_bounds="fixed"),
                                       alpha=sn**2, optimizer=None, normalize_y=False)
        gpr.fit(tasks.xc[b].numpy()[:, None], tasks.yc[b].numpy())
        m_sk, c_sk = gpr.predict(tasks.xt[b].numpy()[:, None], return_cov=True)
        # sklearn predicts the latent f; our cov is for noisy y, so add sn^2 I
        c_sk = c_sk + sn**2 * np.eye(len(m_sk))
        np.testing.assert_allclose(mean[b].numpy(), m_sk, atol=1e-6)
        np.testing.assert_allclose(cov[b].numpy(), c_sk, atol=1e-6)
        assert math.isclose(lml[b].item(), gpr.log_marginal_likelihood_value_, rel_tol=1e-8, abs_tol=1e-8)


def test_gaussian_log_prob_matches_torch(tasks):
    mean, cov, _ = gp_posterior(tasks.xc, tasks.yc, tasks.xt, tasks.ell, tasks.sn)
    ours = gaussian_log_prob(tasks.yt, mean, cov)
    ref = torch.distributions.MultivariateNormal(mean, covariance_matrix=cov).log_prob(tasks.yt)
    assert torch.allclose(ours, ref, atol=1e-8)


def test_posterior_cov_is_positive_definite(tasks):
    _, cov, _ = gp_posterior(tasks.xc, tasks.yc, tasks.xt, tasks.ell, tasks.sn)
    assert (torch.linalg.eigvalsh(cov) > 0).all()


def test_hyper_grid_midpoints():
    ell_k, sn_k = hyper_grid(20, 10)
    assert ell_k.shape == (200,) and sn_k.shape == (200,)
    assert ell_k.min() > 0.1 and ell_k.max() < 1.0
    assert sn_k.min() > 0.01 and sn_k.max() < 0.2


def test_bayes_oracle_single_point_reduces_to_gp(tasks):
    """With one grid point at the true hyperparameters, the mixture is the GP posterior."""
    b = 0
    sl = slice(b, b + 1)
    log_w, means, covs = bayes_oracle(tasks.xc[sl], tasks.yc[sl], tasks.xt[sl],
                                      tasks.ell[sl], tasks.sn[sl])
    mean, cov, _ = gp_posterior(tasks.xc[sl], tasks.yc[sl], tasks.xt[sl], tasks.ell[sl], tasks.sn[sl])
    assert torch.allclose(log_w, torch.zeros_like(log_w))
    assert torch.allclose(means[:, 0], mean) and torch.allclose(covs[:, 0], cov)
    mu_mm, cov_mm = moment_match(log_w, means, covs)
    assert torch.allclose(mu_mm, mean) and torch.allclose(cov_mm, cov)
    assert torch.allclose(mixture_log_prob(tasks.yt[sl], log_w, means, covs),
                          gaussian_log_prob(tasks.yt[sl], mean, cov))


def test_bayes_oracle_weights_normalised_and_concentrate():
    """With lots of data, posterior mass over ell should sit near the true value."""
    g = torch.Generator().manual_seed(3)
    ell_true = torch.tensor([0.3], dtype=D)
    tb = sample_tasks(1, n_ctx=150, n_tgt=4, generator=g, dtype=torch.float64,
                      ell=ell_true, sn=torch.tensor([0.05], dtype=D))
    ell_k, sn_k = hyper_grid(20, 10)
    log_w, _, _ = bayes_oracle(tb.xc, tb.yc, tb.xt, ell_k, sn_k)
    w = torch.exp(log_w[0])
    assert math.isclose(w.sum().item(), 1.0, rel_tol=1e-10)
    post_mean_log_ell = (w * torch.log(ell_k)).sum().item()
    assert abs(post_mean_log_ell - math.log(0.3)) < 0.2


def test_moment_match_against_monte_carlo():
    torch.manual_seed(4)
    M = 3
    means = torch.tensor([[[0.0, 1.0, -1.0], [2.0, -1.0, 0.5]]], dtype=D)        # (1, 2, M)
    A = torch.randn(2, M, M, dtype=D)
    covs = (A @ A.transpose(-1, -2) + 0.1 * torch.eye(M, dtype=D)).unsqueeze(0)  # (1, 2, M, M)
    log_w = torch.log(torch.tensor([[0.3, 0.7]], dtype=D))
    mu, cov = moment_match(log_w, means, covs)

    n = 400_000
    comp = torch.multinomial(torch.exp(log_w[0]), n, replacement=True)
    z = torch.distributions.MultivariateNormal(means[0], covariance_matrix=covs[0]).sample((n,))
    samples = z[torch.arange(n), comp]
    assert torch.allclose(mu[0], samples.mean(0), atol=0.02)
    assert torch.allclose(cov[0], torch.cov(samples.T), atol=0.05)


def test_mixture_of_identical_components_is_that_component(tasks):
    mean, cov, _ = gp_posterior(tasks.xc, tasks.yc, tasks.xt, tasks.ell, tasks.sn)
    K = 3
    means = mean.unsqueeze(1).expand(-1, K, -1)
    covs = cov.unsqueeze(1).expand(-1, K, -1, -1)
    log_w = torch.full((4, K), -math.log(K), dtype=D)
    assert torch.allclose(mixture_log_prob(tasks.yt, log_w, means, covs),
                          gaussian_log_prob(tasks.yt, mean, cov), atol=1e-10)


def test_sampler_and_oracle_agree():
    """The oracle must describe the distribution the sampler actually draws from.

    Residuals y_t - E[y_t | y_c] should have exactly the oracle's covariance.
    Targets sit on context points with tiny noise so the variance is ~sn^2 and a
    small modelling mismatch shows up clearly. (Caught the old 1e-5 jitter bug.)
    """
    g = torch.Generator().manual_seed(5)
    B = 50_000
    xc = torch.linspace(-0.9, 0.9, 8, dtype=D)
    x = torch.cat([xc, xc[:4]]).expand(B, 12).contiguous()
    ell = torch.full((B,), 0.5, dtype=D)
    sn = torch.full((B,), 0.01, dtype=D)
    y = sample_gp(x, ell, sn, g)
    yc, yt = y[:, :8], y[:, 8:]
    mean, cov, _ = gp_posterior(x[:, :8], yc, x[:, 8:], ell, sn)
    r = yt - mean
    emp = torch.cov(r.T)
    assert r.mean(0).abs().max() < 4 * cov[0].diagonal().sqrt().max() / B**0.5
    torch.testing.assert_close(emp.diagonal(), cov[0].diagonal(), rtol=0.03, atol=0)
    # off-diagonals too: within 3% of the typical variance scale
    torch.testing.assert_close(emp, cov[0], rtol=0, atol=0.03 * cov[0].diagonal().mean().item())


def test_default_grid_has_converged():
    """The default 40 x 20 grid should be within 0.005 nats/point of a 2x finer grid."""
    g = torch.Generator().manual_seed(6)
    tb = sample_tasks(3, n_ctx=50, n_tgt=64, generator=g, dtype=D)
    nll = []
    for a, b in [(40, 20), (80, 40)]:
        ell_k, sn_k = hyper_grid(a, b)
        per_task = []
        for t in range(3):
            sl = slice(t, t + 1)
            log_w, means, covs = bayes_oracle(tb.xc[sl], tb.yc[sl], tb.xt[sl], ell_k, sn_k)
            per_task.append(-mixture_log_prob(tb.yt[sl], log_w, means, covs)[0] / 64)
        nll.append(torch.stack(per_task))
    assert (nll[0] - nll[1]).abs().max() < 0.005
