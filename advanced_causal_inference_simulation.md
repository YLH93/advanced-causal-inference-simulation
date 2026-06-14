# Advanced Causal Inference Simulation

## Purpose

This simulation study compares advanced causal inference methods for estimating causal effects and discovering causal relationships in complex observational data. The study is designed around a known data-generating process so that true treatment effects, confounders, treatment predictors, outcome predictors, effect modifiers, and noise variables are all known.

The main goal is to compare:

- Doubly robust double machine learning
- Augmented inverse probability treatment weighting
- Regular double machine learning
- BART-based causal models

The comparison focuses on both causal effect estimation and causal relation discovery.

## Visual Summary

These figures summarize the current advanced simulation design and the results already available in the workspace. The advanced performance dashboard uses the current smoke-run outputs and should be treated as a pipeline check, not a final benchmark.

![Advanced multi-agent simulation flow](reports/figures/advanced_multi_agent_architecture.png)

![Advanced DGP covariate roles](reports/figures/advanced_covariate_roles.png)

![Advanced pilot performance dashboard](reports/figures/advanced_pilot_performance_dashboard.png)

![Completed baseline simulation performance](reports/figures/baseline_full_simulation_performance.png)

## Methods Compared

| Method | Main Role | Strength |
|---|---|---|
| Doubly robust DML | ATE, ATT, CATE estimation | Robust when either outcome or propensity nuisance model is well estimated |
| Augmented IPTW / AIPW | ATE and ATT estimation | Combines outcome regression with propensity weighting |
| Regular DML | Orthogonalized ATE estimation | Strong for partially linear constant-effect settings |
| BART causal models | Flexible outcome and CATE modeling | Strong for nonlinear effects, heterogeneity, and variable discovery |

## Estimands

The study will evaluate:

- Average treatment effect
- Average treatment effect on the treated
- Conditional average treatment effects
- Subgroup treatment effects
- Null-effect false discovery behavior

The primary treatment is binary and the primary outcome is continuous.

## Data-Generating Process

Each simulated dataset will contain a high-dimensional covariate set with known causal roles.

| Variable Group | Example Count | Role |
|---|---:|---|
| True confounders | 8 | Affect both treatment and outcome |
| Treatment-only predictors | 6 | Affect treatment only |
| Outcome-only predictors | 6 | Affect outcome only |
| Effect modifiers | 6 | Modify the treatment effect |
| Instruments | 4 | Strongly affect treatment but not outcome |
| Noise variables | 76 | Affect neither treatment nor outcome |

The treatment model should include nonlinearities, interactions, and different overlap conditions. The outcome model should include linear effects, nonlinear effects, interactions, and heterogeneous treatment effects.

## Simulation Scenarios

Recommended scenarios:

| Scenario | Purpose |
|---|---|
| Linear constant effect | Simple benchmark |
| Nonlinear confounding with constant effect | Tests flexible nuisance modeling |
| Nonlinear confounding with heterogeneous effect | Tests CATE recovery |
| High-dimensional sparse signal | Tests robustness to many noise variables |
| Poor overlap | Tests propensity instability |
| Instrument-heavy treatment assignment | Tests sensitivity to instruments |
| Null treatment effect | Tests false causal discovery |
| Small sample, high dimension | Tests finite-sample behavior |

Recommended sample sizes:

- `n = 250`
- `n = 1000`
- `n = 5000`
- optional large run: `n = 10000`

Recommended repetitions:

- pilot: `100`
- full study: `1000`

## Performance Metrics

### Causal Effect Estimation

For ATE and ATT:

- Mean estimate
- Bias
- Absolute bias
- RMSE
- Empirical standard deviation
- Monte Carlo standard error
- Confidence interval coverage
- Average confidence interval width
- Type I error under the null-effect scenario

For CATE:

- Mean absolute CATE error
- Integrated squared error
- Subgroup treatment effect bias
- CATE calibration
- Ranking accuracy for high-benefit individuals

### Causal Relation Discovery

Discovery targets:

- Treatment drivers
- Outcome predictors
- True confounders
- Effect modifiers
- Null variables
- Whether treatment has a true causal effect

Discovery metrics:

- True positive rate
- False positive rate
- Precision
- Recall
- F1 score
- Area under the precision-recall curve
- Top-k variable recovery
- Stability across repetitions

## Expected Findings

Doubly robust DML is expected to perform best or near-best for ATE estimation, especially when either the propensity model or outcome model is well learned. Regular DML should perform well for constant-effect settings but may be less informative for effect heterogeneity. Augmented IPTW should be competitive but more sensitive to extreme propensity scores and overfitting when cross-fitting is not used. BART should be strongest for nonlinear outcome surfaces, heterogeneous treatment effects, and relation discovery, but may require more computation.

## Recommended Workflow

1. Run a pilot study with `n = 250` and `n = 1000`, `100` repetitions, and three core scenarios: constant effect, heterogeneous effect, and null effect.
2. Validate that all methods return stable estimates and that discovery metrics correctly identify known signal variables.
3. Run the full study with `1000` repetitions across all scenarios.
4. Produce raw results, summary tables, effect-estimation plots, discovery heatmaps, and a notebook report.
5. Compare methods by causal effect accuracy, uncertainty calibration, CATE recovery, and causal relation discovery performance.

## Final Deliverables

- Reproducible simulation code
- Raw simulation estimates
- Summary tables by method, scenario, and sample size
- ATE, ATT, CATE, bias, RMSE, and coverage plots
- Causal relation discovery tables and heatmaps
- Final notebook report with interpretation and practical recommendations
