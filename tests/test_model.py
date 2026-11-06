import torch

from correlated_pfn.data import sample_tasks
from correlated_pfn.model import CorrelatedPFN, ModelConfig, attention_mask, joint_nll, predictive

SMALL = ModelConfig(d_model=32, n_layers=2, n_heads=2, d_ff=64, rank=8)


def make(cfg=SMALL, seed=0):
    torch.manual_seed(seed)
    return CorrelatedPFN(cfg).eval()


def batch(n_ctx=7, n_tgt=5, B=3, seed=1):
    return sample_tasks(B, n_ctx, n_tgt, generator=torch.Generator().manual_seed(seed))


def test_attention_mask():
    m = attention_mask(3, 2)
    assert not m[:, :3].any()          # everyone sees the context
    assert m[:3, 3:].all()             # context never sees targets
    assert not m[3, 3] and not m[4, 4] # a target sees itself
    assert m[3, 4] and m[4, 3]         # but not other targets


def test_output_shapes_and_positive_variance():
    tb = batch()
    mean, d, L = make()(tb.xc, tb.yc, tb.xt)
    assert mean.shape == (3, 5) and d.shape == (3, 5) and L.shape == (3, 5, 8)
    assert (d > 0).all()


def test_covariance_is_positive_definite():
    tb = batch()
    _, d, L = make()(tb.xc, tb.yc, tb.xt)
    cov = L @ L.transpose(-1, -2) + torch.diag_embed(d)
    assert (torch.linalg.eigvalsh(cov) > 0).all()


def test_context_order_does_not_matter():
    tb = batch()
    model = make()
    perm = torch.randperm(tb.xc.shape[1])
    a = model(tb.xc, tb.yc, tb.xt)
    b = model(tb.xc[:, perm], tb.yc[:, perm], tb.xt)
    for u, v in zip(a, b):
        torch.testing.assert_close(u, v, atol=1e-5, rtol=1e-5)


def test_targets_do_not_affect_each_other():
    """A target's outputs must not change when other targets are added or removed."""
    tb = batch(n_tgt=6)
    model = make()
    full = model(tb.xc, tb.yc, tb.xt)
    keep = torch.tensor([4, 1])
    sub = model(tb.xc, tb.yc, tb.xt[:, keep])
    for u, v in zip(full, sub):
        torch.testing.assert_close(u[:, keep], v, atol=1e-5, rtol=1e-5)


def test_low_rank_nll_matches_dense_gaussian():
    tb = batch()
    mean, d, L = make()(tb.xc, tb.yc, tb.xt)
    cov = L @ L.transpose(-1, -2) + torch.diag_embed(d)
    dense = torch.distributions.MultivariateNormal(mean.double(), covariance_matrix=cov.double())
    expected = -dense.log_prob(tb.yt.double()).mean() / tb.yt.shape[-1]
    torch.testing.assert_close(joint_nll(mean, d, L, tb.yt).double(), expected, atol=1e-4, rtol=1e-4)


def test_diagonal_model_is_independent_normals():
    tb = batch()
    mean, d, L = make(ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64, rank=0))(tb.xc, tb.yc, tb.xt)
    assert L.shape[-1] == 0
    expected = -torch.distributions.Normal(mean, d.sqrt()).log_prob(tb.yt).sum(-1).mean() / tb.yt.shape[-1]
    torch.testing.assert_close(joint_nll(mean, d, L, tb.yt), expected)
    assert predictive(mean, d, L).event_shape == (5,)


def test_gradients_finite_and_overfits_one_batch():
    """Sanity: the loss is trainable. On one fixed batch it should drop substantially."""
    torch.manual_seed(0)
    model = CorrelatedPFN(SMALL)
    tb = batch(n_ctx=10, n_tgt=16, B=16)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = None
    for _ in range(200):
        loss = joint_nll(*model(tb.xc, tb.yc, tb.xt), tb.yt)
        opt.zero_grad()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        opt.step()
        first = loss.item() if first is None else first
    assert loss.item() < first - 1.0
