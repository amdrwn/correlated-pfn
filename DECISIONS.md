# Decisions

Dated log of design choices. Thresholds for H1–H3 are frozen here after the M1 sanity run.

## 2026-11-02 — M0 setup
- Prior: 1D GP, RBF kernel, x ~ U[-1, 1]; ell ~ LogUniform[0.1, 1.0]; sn ~ LogUniform[0.01, 0.2]; sf = 1.
- The model predicts noisy targets y_t (not latent f_t), so the training signal is realistic.
- Bayes oracle: mixture over a grid of cell midpoints in (log ell, log sn); equal prior mass per cell (grid size: see 2026-11-03).
- Achievable target for a Gaussian-output network: the moment-matched Gaussian of the Bayes mixture.

## 2026-11-02 — Covariance rank (M0 rank check)
- `scripts/rank_check.py`: eigenvalues of the posterior K_post above the noise floor (sn = 0.05, M = 64).
- Median rank needed: ell 0.1 -> 16–25; ell 0.2 -> 9–15; ell >= 0.3 -> <= 11; max observed 27.
- P(ell < 0.2) under the prior is ~30%, so r = 16 would cap the core model on a large share of tasks.
- Decision: core model r = 32; r = 16 moves to the ablation sweep {4, 16}.

## 2026-11-03 — External review fixes
- Bug: the sampler drew f ~ N(0, K + 1e-5 I) then added noise, but the oracle assumed y ~ N(0, K + sn^2 I).
  At sn = 0.01 the extra 1e-5 is 10% of the noise variance. New test `test_sampler_and_oracle_agree`
  detected it (target variances off by up to 11%).
- Fix: sample y ~ N(0, K + sn^2 I) directly; jitter removed. float32 Cholesky checked at the worst case
  (ell = 1, sn = 0.01, P = 114): 0 failures in 51,200 draws.
- Grid: `scripts/grid_convergence.py` (40 tasks per N, M = 64) vs an 80 x 40 reference:
  20 x 10 mean error up to 0.0075, worst 0.033 nats/point; 40 x 20 mean <= 0.0004, worst 0.0041.
  Decision: default grid 40 x 20 (800 components). New test `test_default_grid_has_converged`.
- Rank: an independent check at sn = 0.01 found up to 30 directions at ell = 0.1, N = 10. r = 32 still covers it;
  keep the rank ablation as the empirical test. Note: rank is judged on the true-hyperparameter posterior,
  a heuristic for the Bayes predictive.
- The oracle runs in float64, which MPS does not support: evaluate on CPU; generate training data in float32 on MPS.

## 2026-11-05 — M1 model and training loop
- Model: context tokens MLP([x, y]), target tokens MLP([x]) -> pre-norm transformer encoder
  (d = 128, 4 layers, 4 heads, ff 512, GELU, no dropout, no positional encoding) -> linear head giving
  mean, d = softplus + 1e-4, and a factor row l_i of length r. 0.83M parameters at r = 32.
- Mask: context attends to context; each target attends to the context and itself only.
  Tests check context-order invariance and that other targets never change a target's outputs.
- Loss: joint Gaussian NLL per target point via LowRankMultivariateNormal (Woodbury);
  r = 0 uses independent Normals. Tested against a dense MultivariateNormal.
- Training: AdamW 3e-4, wd 0.01, 1k warmup + cosine, clip 1.0, batch 256, M = 64, N ~ U{1..50} per step,
  fresh tasks every step. Fixed validation set (seed 12345, 256 tasks at N = 1, 10, 50).
- Oracle reference on that validation set (`scripts/oracle_reference.py`), NLL per target point:

  | N  | true-hyper GP | Bayes mixture | moment-matched |
  |----|---------------|---------------|----------------|
  | 1  | -1.1233       | -1.0623       | -0.4563        |
  | 10 | -1.5064       | -1.4716       | -1.1811        |
  | 50 | -1.5581       | -1.5469       | -1.5409        |

  With little context the true predictive is strongly non-Gaussian (a mix of smooth and wiggly
  functions): the best single Gaussian is 0.61 nats/point behind the mixture at N = 1, 0.006 at N = 50.
  This is why H1 is judged against the moment-matched Gaussian.
- M1 sanity run (CPU, batch 64, 800 steps, short schedule), validation joint NLL per point:

  | model     | N = 1  | N = 10 | N = 50 |
  |-----------|--------|--------|--------|
  | r = 0     | 1.299  | 0.146  | -0.430 |
  | r = 32    | -0.378 | -0.621 | -0.573 |
  | mm target | -0.456 | -1.181 | -1.541 |

  The loop trains, the full model is far ahead of the diagonal one on joint NLL already, and the full model
  is 0.08 nats from the target at N = 1 after 800 small steps. Large N needs the full M2 schedule.
- Proposed thresholds (to freeze before M2): H1 mean gap to moment-matched <= 0.05 nats/point over the
  test set; H2 diagonal within 0.02 nats of full on marginal NLL but >= 0.1 worse on joint NLL; H3 reported, no threshold.
