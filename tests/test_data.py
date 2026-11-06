import math

import torch

from correlated_pfn.data import (ELL_MAX, ELL_MIN, SN_MAX, SN_MIN, rbf_kernel, sample_gp,
                        sample_hypers, sample_tasks)


def test_rbf_kernel_unit_diagonal_and_symmetry():
    x = torch.rand(4, 7, dtype=torch.float64) * 2 - 1
    ell = torch.full((4,), 0.3, dtype=torch.float64)
    K = rbf_kernel(x, x, ell)
    assert K.shape == (4, 7, 7)
    assert torch.allclose(torch.diagonal(K, dim1=-2, dim2=-1), torch.ones(4, 7, dtype=torch.float64))
    assert torch.allclose(K, K.transpose(-1, -2))


def test_rbf_kernel_value():
    x1 = torch.tensor([[0.0]], dtype=torch.float64)
    x2 = torch.tensor([[0.5]], dtype=torch.float64)
    K = rbf_kernel(x1, x2, torch.tensor([0.25], dtype=torch.float64))
    assert math.isclose(K.item(), math.exp(-0.5 * (0.5 / 0.25) ** 2), rel_tol=1e-12)


def test_hyperpriors_are_log_uniform():
    g = torch.Generator().manual_seed(0)
    ell, sn = sample_hypers(200_000, g, dtype=torch.float64)
    assert ell.min() >= ELL_MIN and ell.max() <= ELL_MAX
    assert sn.min() >= SN_MIN and sn.max() <= SN_MAX
    # log-uniform => log values have mean at the midpoint of the log range
    assert abs(torch.log(ell).mean().item() - 0.5 * (math.log(ELL_MIN) + math.log(ELL_MAX))) < 0.01
    assert abs(torch.log(sn).mean().item() - 0.5 * (math.log(SN_MIN) + math.log(SN_MAX))) < 0.01


def test_sampler_empirical_covariance_matches_kernel():
    """y at fixed locations should have covariance K + sn^2 I."""
    g = torch.Generator().manual_seed(1)
    B, P = 40_000, 5
    x = torch.linspace(-1, 1, P, dtype=torch.float64).expand(B, P).contiguous()
    ell = torch.full((B,), 0.3, dtype=torch.float64)
    sn = torch.full((B,), 0.1, dtype=torch.float64)
    y = sample_gp(x, ell, sn, g)
    emp = torch.cov(y.T)
    target = rbf_kernel(x[:1], x[:1], ell[:1])[0] + 0.1**2 * torch.eye(P, dtype=torch.float64)
    assert torch.allclose(emp, target, atol=0.03), (emp - target).abs().max()
    assert y.mean(0).abs().max() < 0.03


def test_sample_tasks_shapes_and_ranges():
    g = torch.Generator().manual_seed(2)
    tb = sample_tasks(8, n_ctx=10, n_tgt=64, generator=g)
    assert tb.xc.shape == (8, 10) and tb.yc.shape == (8, 10)
    assert tb.xt.shape == (8, 64) and tb.yt.shape == (8, 64)
    assert tb.ell.shape == (8,) and tb.sn.shape == (8,)
    assert tb.xc.min() >= -1 and tb.xt.max() <= 1


def test_sample_tasks_respects_fixed_hypers():
    ell = torch.full((3,), 2.0)
    sn = torch.full((3,), 0.05)
    tb = sample_tasks(3, 5, 5, ell=ell, sn=sn)
    assert torch.equal(tb.ell, ell) and torch.equal(tb.sn, sn)
