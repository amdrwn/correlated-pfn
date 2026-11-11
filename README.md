# correlated-pfn

A prior-data fitted transformer that predicts **joint** predictive distributions for Gaussian process regression, and a controlled comparison against the Bayes-optimal answer.

![One test task: oracle, full model and diagonal model](results/figures/f1_predictions.png)

*Three context points from an unknown function. Left: the Bayes-optimal Gaussian prediction. Middle: the trained model with a low-rank covariance. Right: the same model restricted to independent per-point uncertainty. All three have similar means and error bands, but only the first two produce plausible functions when sampled.*

## Question

A prior-data fitted network (PFN) learns Bayesian inference by training on datasets sampled from a prior. Most work evaluates such models point by point. But many uses of uncertainty need the **joint** distribution over several outputs: whether nearby predictions move together, not just how uncertain each one is.

This project asks: how close does a learned joint predictive get to the Bayes-optimal one, where does modelling correlation matter, and what happens outside the training prior?

Gaussian process regression is the test bed because the exact answer can be computed.

## Results

On 2,000 held-out tasks from the training prior (3 seeds; per target point; lower is better):

| predictor | joint NLL | gap to best Gaussian | marginal NLL | 90% coverage | variogram score |
|---|---|---|---|---|---|
| full model (r = 32) | −1.006 ± 0.002 | **0.029** | −0.217 | 0.900 | 0.063 |
| diagonal model (r = 0) | −0.226 ± 0.002 | 0.809 | −0.226 | 0.901 | 0.078 |
| best single Gaussian (oracle) | −1.035 | 0 | −0.268 | 0.902 | 0.061 |
| exact Bayes (mixture over hyperparameters) | −1.329 | | | | |

- **The full model is within 0.029 nats per point of the best achievable Gaussian**, and its 90% intervals cover 90.0% of points.
- **Ignoring correlation costs 0.81 nats per point jointly, but almost nothing marginally.** The diagonal model's per-point NLL is 0.009 *better* than the full model's. Per-point metrics cannot tell these two models apart.
- **Most of the remaining gap to exact Bayes is the Gaussian output family, not learning.** The exact predictive is a mixture over plausible lengthscales and noise levels; the best single Gaussian is already 0.29 nats behind it on average, and the gap is largest when context is scarce.
- **Correlation matters most with little data and wiggly functions** (figures below). The diagonal model's joint gap falls from 1.67 at one context point to 0.13 at fifty, as observation noise starts to dominate the remaining uncertainty.
- The variogram score separates the two models (24% worse for the diagonal); the energy score barely does, consistent with its known insensitivity to dependence structure.

![Joint and marginal NLL gap by context size](results/figures/f3_gap_by_n.png)

![Joint NLL gap by lengthscale](results/figures/f5_gap_by_lengthscale.png)

### Outside the training prior

| test set | full − diagonal (joint NLL) | full model 90% coverage |
|---|---|---|
| longer lengthscales, ℓ ∈ [1, 3] | −0.12 | 0.91 |
| twice the training context, N = 100 | −0.02 | 0.91 |
| periodic functions (unseen kernel) | −0.34 | 0.81 |
| shorter lengthscales, ℓ ∈ [0.03, 0.1] | **+0.54** | 0.75 |
| rough Matérn-1/2 functions (unseen kernel) | **+0.22** | 0.78 |

On functions smoother than the prior, or with more context, the full model still generalises and stays calibrated. **On functions rougher than anything in training, its learned correlations become a liability**: it imposes smoothness that isn't there, and does worse than predicting each point independently. Both models become overconfident there.

This is a property of the prior rather than of the network: the best single Gaussian under the same (now wrong) prior is just as overconfident (72–74% coverage), and on the rough test sets the trained model is in fact 0.07–0.09 nats better than it.

## Method

**Tasks.** Each task is one function from a 1D GP with an RBF kernel on [−1, 1], with lengthscale ℓ ~ LogUniform[0.1, 1] and noise σ ~ LogUniform[0.01, 0.2]. The model sees N ∈ {1, …, 50} noisy points and predicts 64 more. Tasks are generated fresh at every training step.

**Model.** A transformer encoder with no positional encoding. Context points (x, y) and target locations (x) are embedded separately. Targets attend to the context and to themselves, never to each other, so a target's prediction does not depend on which other targets are queried. Each target outputs a mean μᵢ, a residual variance dᵢ and a factor row lᵢ ∈ ℝʳ, giving a low-rank-plus-diagonal covariance:

$$\Sigma = LL^\top + \operatorname{diag}(d), \qquad \Sigma_{ij} = \langle l_i, l_j\rangle + d_i\,\delta_{ij}$$

Training minimises the joint Gaussian NLL of the targets (O(Mr²) via the Woodbury identity). The rank r = 32 was chosen by counting the eigenvalues of exact posterior covariances above the noise floor (up to 30 at ℓ = 0.1). The diagonal baseline is the same network with r = 0.

**References for evaluation.**
- *True-hyperparameter GP*: the exact posterior given the true ℓ and σ. A lower bound the model cannot reach, since it never sees them.
- *Exact Bayes*: the posterior predictive averaged over the hyperprior, computed as a mixture of GP posteriors on a 40 × 20 grid (checked within 0.004 nats of an 80 × 40 grid).
- *Best single Gaussian*: the moment-matched Gaussian of that mixture. Training a Gaussian-output model on expected NLL drives it towards exactly this distribution, so it is the achievable target.

**Metrics.** Joint and marginal NLL, KL divergence from the references, interval coverage, a χ² calibration check, and the energy and variogram scores.

Design decisions, checks and every result are logged with dates in [`DECISIONS.md`](DECISIONS.md), including a bug the tests caught: a sampler/oracle mismatch that made target variances 11% too large at low noise.

## Limitations

- One-dimensional inputs, synthetic data and a single training kernel family. Spatial and real-world data would be the natural next step.
- The output family is a single Gaussian, which cannot represent the multimodal predictive at very small N. A mixture or flow head would address this.
- Only the r = 0 vs r = 32 contrast was trained; the intermediate rank sweep is not done yet.
- The Bayes reference is a quadrature approximation, and "best single Gaussian" is the target only for an unrestricted Gaussian. The low-rank family is smaller.
- Three seeds per model. Seed variation is small (about 0.002 nats) relative to every effect reported.

## Reproduce

```bash
pip install -e ".[dev]"
pytest -q                                   # 29 tests
python -m correlated_pfn.train --name r32_s0 --rank 32 --seed 0
python -m correlated_pfn.train --name r0_s0  --rank 0  --seed 0
python -m correlated_pfn.evaluate           # writes results/
python scripts/make_figures.py
```

Each training run takes about an hour on an Apple M5 Pro (MPS). Evaluation takes 10–20 minutes on CPU.

```
src/correlated_pfn/   data.py  oracle.py  model.py  train.py  metrics.py  evaluate.py
scripts/              rank_check.py  grid_convergence.py  benchmark.py  oracle_reference.py  make_figures.py
tests/                29 tests: sampler, oracles (vs scikit-learn), model invariances, likelihood, metrics
```

## Related work

- S. Müller, N. Hollmann, S. Pineda Arango, J. Grabocka, F. Hutter. [Transformers Can Do Bayesian Inference](https://arxiv.org/abs/2112.10510). ICLR 2022.
- M. Garnelo et al. [Conditional Neural Processes](https://arxiv.org/abs/1807.01613). ICML 2018.
- W. Bruinsma et al. [The Gaussian Neural Process](https://arxiv.org/abs/2101.03606). AABI 2021.
- S. Markou, J. Requeima, W. Bruinsma, A. Vaughan, R. Turner. [Practical Conditional Neural Processes via Tractable Dependent Predictions](https://arxiv.org/abs/2203.08775). ICLR 2022.
- T. Nguyen, A. Grover. [Transformer Neural Processes](https://arxiv.org/abs/2207.04179). ICML 2022.
- C. Rasmussen, C. Williams. [Gaussian Processes for Machine Learning](https://gaussianprocess.org/gpml/). MIT Press, 2006.
- T. Gneiting, A. Raftery. Strictly Proper Scoring Rules, Prediction, and Estimation. JASA, 2007.
- M. Scheuerer, T. Hamill. Variogram-Based Proper Scoring Rules for Probabilistic Forecasts of Multivariate Quantities. Monthly Weather Review, 2015.
