import numpy as np
import torch
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ExpSineSquared, Matern

from correlated_pfn.data import PERIOD, kernel, sample_tasks
from correlated_pfn.metrics import (chi2_pit, coverage, energy_score, joint_nll, kl_gauss,
                                    marginal_nll, variogram_score)
from correlated_pfn.oracle import gp_posterior

D = torch.float64


def random_gaussian(B=3, M=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(B, M, M, generator=g, dtype=D)
    return torch.randn(B, M, generator=g, dtype=D), A @ A.transpose(-1, -2) + 0.1 * torch.eye(M, dtype=D)


def draw(mean, cov, n, seed=1):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, *mean.shape, generator=g, dtype=D)
    return mean + (z.unsqueeze(-2) @ torch.linalg.cholesky(cov).transpose(-1, -2)).squeeze(-2)


def test_kl_zero_for_identical_and_matches_torch():
    mp, cp = random_gaussian(seed=0)
    mq, cq = random_gaussian(seed=1)
    assert torch.allclose(kl_gauss(mp, cp, mp, cp), torch.zeros(3, dtype=D), atol=1e-10)
    ref = torch.distributions.kl_divergence(torch.distributions.MultivariateNormal(mp, cp),
                                            torch.distributions.MultivariateNormal(mq, cq)) / 6
    assert torch.allclose(kl_gauss(mp, cp, mq, cq), ref, atol=1e-8)


def test_joint_equals_marginal_for_diagonal_covariance():
    mean, cov = random_gaussian()
    diag = torch.diag_embed(torch.diagonal(cov, dim1=-2, dim2=-1))
    y = draw(mean, cov, 1)[0]
    assert torch.allclose(joint_nll(y, mean, diag), marginal_nll(y, mean, diag), atol=1e-10)


def test_coverage_and_pit_calibrated_for_correct_model():
    mean, cov = random_gaussian(B=1, M=8)
    y = draw(mean.expand(20_000, 8), cov.expand(20_000, 8, 8), 1)[0]
    m, c = mean.expand_as(y), cov.expand(20_000, 8, 8)
    for level in (0.5, 0.9):
        assert abs(coverage(y, m, c, level).mean().item() - level) < 0.01
    pit = chi2_pit(y, m, c)
    assert abs(pit.mean().item() - 0.5) < 0.01
    assert abs((pit < 0.1).double().mean().item() - 0.1) < 0.01


def test_scores_prefer_the_true_correlated_distribution():
    """Energy and variogram scores are proper: ignoring correlations must score worse."""
    x = torch.linspace(-1, 1, 16, dtype=D)
    cov = kernel(x[None], x[None], torch.tensor([0.4], dtype=D))[0] + 0.01 * torch.eye(16, dtype=D)
    mean = torch.zeros(16, dtype=D)
    B = 400
    y = draw(mean.expand(B, 16), cov.expand(B, 16, 16), 1)[0]
    m, c = mean.expand(B, 16), cov.expand(B, 16, 16)
    c_diag = torch.diag_embed(torch.diagonal(c, dim1=-2, dim2=-1))
    assert variogram_score(y, m, c).mean() < variogram_score(y, m, c_diag).mean()
    assert energy_score(y, m, c).mean() < energy_score(y, m, c_diag).mean()


def test_extra_kernels_match_sklearn_posteriors():
    g = torch.Generator().manual_seed(7)
    for kind, sk_kernel, ell in [("matern12", Matern(length_scale=0.3, length_scale_bounds="fixed", nu=0.5), 0.3),
                                 ("periodic", ExpSineSquared(length_scale=1.0, periodicity=PERIOD,
                                                             length_scale_bounds="fixed",
                                                             periodicity_bounds="fixed"), 1.0)]:
        tb = sample_tasks(1, 10, 7, generator=g, dtype=D, ell=torch.tensor([ell], dtype=D),
                          sn=torch.tensor([0.05], dtype=D), kind=kind)
        mean, cov, _ = gp_posterior(tb.xc, tb.yc, tb.xt, tb.ell, tb.sn, kind)
        gpr = GaussianProcessRegressor(kernel=sk_kernel, alpha=0.05**2, optimizer=None)
        gpr.fit(tb.xc[0].numpy()[:, None], tb.yc[0].numpy())
        m_sk, c_sk = gpr.predict(tb.xt[0].numpy()[:, None], return_cov=True)
        np.testing.assert_allclose(mean[0].numpy(), m_sk, atol=1e-6)
        np.testing.assert_allclose(cov[0].numpy(), c_sk + 0.05**2 * np.eye(7), atol=1e-6)
