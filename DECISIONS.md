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

## 2026-11-06 — M2 training runs (MacBook Pro M5 Pro, MPS)
- 6 runs: r in {32, 0} x seeds {0, 1, 2}, 50k steps, batch 256, ~15 steps/s, ~1 h each.
- Final validation joint NLL per point (mean of 3 seeds; seed spread ~0.005):

  | model     | N = 1  | N = 10 | N = 50 |
  |-----------|--------|--------|--------|
  | r = 32    | -0.456 | -1.112 | -1.495 |
  | r = 0     | 1.253  | -0.491 | -1.403 |
  | mm target | -0.456 | -1.181 | -1.541 |

  Monitoring only (256 tasks seen every 1k steps); the verdicts on H1–H2 come from the M3 test sets.
- H1 and H2 thresholds frozen as proposed on 2026-11-05.

## 2026-11-06 — M3 evaluation design
- Test sets, seed 2026, never used in training: id (N in {1, 3, 10, 30, 50}, 400 tasks each); short_ell
  (ell in [0.03, 0.1]); long_ell ([1, 3]); matern12 and periodic (unseen kernels); more_ctx (N = 100).
- References per task: true-hyperparameter GP with the true kernel; Bayes mixture and its moment-matched
  Gaussian under the RBF training prior. Out of distribution, the Bayes oracle is the best answer under the
  (now wrong) training prior, i.e. what a perfect PFN would output; the true-kernel GP is what is achievable.
- Metrics (dense float64): joint and marginal NLL, KL from the oracles, 50/90/95% coverage (full marginal
  variance), chi^2 PIT, energy and variogram (p = 0.5) scores from 100 samples. Chunked over tasks for memory.
- Kernels added for E3: Matern-1/2 and periodic (period 0.5, ell = 1), both checked against scikit-learn.
- E2 (gap by lengthscale) uses the id set binned by true ell; the r = 4 / 16 sweep stays a stretch goal.

## 2026-11-07 — M3 results (test seed 2026; mean ± std over 3 seeds; per target point)
- **H1 supported.** In-distribution, full model's joint NLL is 0.029 ± 0.002 above the moment-matched
  Bayes Gaussian (threshold 0.05); KL from it 0.030; 90% coverage 0.900.
- **H2 supported.** Diagonal model's marginal NLL is within 0.009 of the full model's (threshold 0.02;
  diagonal slightly better), but its joint NLL is 0.81 worse (threshold 0.1). Variogram score 0.078 vs 0.063
  (24% worse); energy score barely separates them (0.035 vs 0.034), a known insensitivity to dependence.
- Of the full model's 0.32 gap to the exact Bayes mixture, 0.29 is the single-Gaussian limit and 0.03 is learning error.
- Gap by lengthscale (F5): full model flat at 0.02–0.05 for ell in [0.1, 1], rising slightly at ell = 0.1 as the
  rank check predicted; diagonal 0.67–1.0, worst for wiggly functions. Gap by N (F3): diagonal 1.67 at N = 1 falling to
  0.13 at N = 50, as noise starts to dominate the posterior.
- **H3 (reported).** Joint NLL, full vs diagonal, and full model's 90% coverage:

  | test set          | full − diagonal | coverage |
  |-------------------|-----------------|----------|
  | long_ell [1, 3]   | −0.12 (full better) | 0.91 |
  | more_ctx (N=100)  | −0.02           | 0.91     |
  | periodic          | −0.34           | 0.81     |
  | short_ell [0.03, 0.1] | +0.54 (diagonal better) | 0.75 |
  | matern12          | +0.22 (diagonal better) | 0.78 |

  On functions rougher than the prior allows, learned smooth correlations are worse than none, and both models
  become overconfident. On smoother functions and longer contexts the full model still generalises. On the rough sets
  the full model is 0.07–0.09 better than the moment-matched RBF-prior Bayes Gaussian (which is equally
  overconfident, 72–74% coverage); the exact mixture remains far better (e.g. 0.83 vs 1.59 on short_ell).
