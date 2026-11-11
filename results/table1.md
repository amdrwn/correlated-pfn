# Table 1

Per target point; lower is better except coverage (nominal 0.90).
Each set averages its N values. ± is the std over seeds.

### id

| predictor | joint_nll | gap_to_mm | marginal_nll | kl_from_mm | cov90 | variogram | energy |
|---|---|---|---|---|---|---|---|
| full (r=32) | -1.006 ± 0.002 | 0.029 ± 0.002 | -0.217 ± 0.003 | 0.030 ± 0.001 | 0.900 ± 0.001 | 0.063 ± 0.000 | 0.034 ± 0.000 |
| diagonal (r=0) | -0.226 ± 0.002 | 0.809 ± 0.002 | -0.226 ± 0.002 | 0.809 ± 0.002 | 0.901 ± 0.000 | 0.078 ± 0.000 | 0.035 ± 0.000 |
| oracle: moment-matched | -1.035 | 0.000 | -0.268 | 0.000 | 0.902 | 0.061 | 0.034 |
| oracle: true-hyper GP | -1.366 | -0.331 | -0.404 | 7.361 | 0.901 | 0.054 | 0.031 |
| oracle: Bayes mixture | -1.329 | | | | | | |

### short_ell

| predictor | joint_nll | gap_to_mm | marginal_nll | kl_from_mm | cov90 | variogram | energy |
|---|---|---|---|---|---|---|---|
| full (r=32) | 1.591 ± 0.084 | -0.089 ± 0.084 | 1.175 ± 0.048 | 0.153 ± 0.028 | 0.747 ± 0.010 | 0.122 ± 0.001 | 0.060 ± 0.001 |
| diagonal (r=0) | 1.047 ± 0.023 | -0.633 ± 0.023 | 1.047 ± 0.023 | 0.660 ± 0.004 | 0.759 ± 0.003 | 0.115 ± 0.000 | 0.057 ± 0.000 |
| oracle: moment-matched | 1.680 | 0.000 | 1.361 | 0.000 | 0.717 | 0.121 | 0.060 |
| oracle: true-hyper GP | -0.672 | -2.352 | 0.096 | 11.078 | 0.901 | 0.084 | 0.044 |
| oracle: Bayes mixture | 0.826 | | | | | | |

### long_ell

| predictor | joint_nll | gap_to_mm | marginal_nll | kl_from_mm | cov90 | variogram | energy |
|---|---|---|---|---|---|---|---|
| full (r=32) | -1.406 ± 0.011 | 0.050 ± 0.011 | -1.267 ± 0.015 | 0.030 ± 0.003 | 0.909 ± 0.000 | 0.016 ± 0.000 | 0.009 ± 0.000 |
| diagonal (r=0) | -1.287 ± 0.003 | 0.169 ± 0.003 | -1.287 ± 0.003 | 0.181 ± 0.001 | 0.905 ± 0.001 | 0.017 ± 0.000 | 0.008 ± 0.000 |
| oracle: moment-matched | -1.456 | 0.000 | -1.349 | 0.000 | 0.905 | 0.014 | 0.008 |
| oracle: true-hyper GP | -1.547 | -0.091 | -1.480 | 0.257 | 0.899 | 0.012 | 0.007 |
| oracle: Bayes mixture | -1.516 | | | | | | |

### matern12

| predictor | joint_nll | gap_to_mm | marginal_nll | kl_from_mm | cov90 | variogram | energy |
|---|---|---|---|---|---|---|---|
| full (r=32) | 1.102 ± 0.030 | -0.070 ± 0.030 | 0.879 ± 0.018 | 0.046 ± 0.003 | 0.775 ± 0.007 | 0.094 ± 0.000 | 0.045 ± 0.000 |
| diagonal (r=0) | 0.881 ± 0.010 | -0.291 ± 0.010 | 0.881 ± 0.010 | 0.463 ± 0.001 | 0.772 ± 0.003 | 0.095 ± 0.000 | 0.045 ± 0.000 |
| oracle: moment-matched | 1.172 | 0.000 | 0.999 | 0.000 | 0.742 | 0.097 | 0.047 |
| oracle: true-hyper GP | 0.042 | -1.131 | 0.399 | 0.684 | 0.899 | 0.078 | 0.040 |
| oracle: Bayes mixture | 0.613 | | | | | | |

### periodic

| predictor | joint_nll | gap_to_mm | marginal_nll | kl_from_mm | cov90 | variogram | energy |
|---|---|---|---|---|---|---|---|
| full (r=32) | 0.000 ± 0.008 | 0.062 ± 0.008 | 0.466 ± 0.006 | 0.172 ± 0.027 | 0.812 ± 0.002 | 0.095 ± 0.000 | 0.043 ± 0.000 |
| diagonal (r=0) | 0.339 ± 0.013 | 0.400 ± 0.013 | 0.339 ± 0.013 | 0.660 ± 0.008 | 0.829 ± 0.006 | 0.091 ± 0.000 | 0.042 ± 0.000 |
| oracle: moment-matched | -0.061 | 0.000 | 0.366 | 0.000 | 0.818 | 0.088 | 0.041 |
| oracle: true-hyper GP | -1.482 | -1.420 | -1.143 | 186.315 | 0.903 | 0.016 | 0.011 |
| oracle: Bayes mixture | -0.321 | | | | | | |

### more_ctx

| predictor | joint_nll | gap_to_mm | marginal_nll | kl_from_mm | cov90 | variogram | energy |
|---|---|---|---|---|---|---|---|
| full (r=32) | -1.427 ± 0.004 | 0.046 ± 0.004 | -1.391 ± 0.005 | 0.045 ± 0.003 | 0.907 ± 0.002 | 0.009 ± 0.000 | 0.007 ± 0.000 |
| diagonal (r=0) | -1.404 ± 0.001 | 0.069 ± 0.001 | -1.404 ± 0.001 | 0.073 ± 0.001 | 0.903 ± 0.003 | 0.009 ± 0.000 | 0.007 ± 0.000 |
| oracle: moment-matched | -1.473 | 0.000 | -1.462 | 0.000 | 0.906 | 0.009 | 0.007 |
| oracle: true-hyper GP | -1.482 | -0.008 | -1.470 | 0.007 | 0.903 | 0.009 | 0.007 |
| oracle: Bayes mixture | -1.475 | | | | | | |
