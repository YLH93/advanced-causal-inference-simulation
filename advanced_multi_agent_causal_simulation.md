# Advanced Multi-Agent Causal Inference Simulation

## Purpose

This report defines a multi-agent architecture for an advanced causal inference simulation study. The goal is to compare causal effect estimation and causal relation discovery across Doubly Robust DML, Augmented IPTW, Regular DML, and BART causal models while keeping data generation, method execution, and final reporting as separate responsibilities.

The design is intentionally interface-based: each agent can be implemented independently as long as it reads and writes the agreed schemas below.

## Visual Summary

The figures below show the multi-agent execution flow, the known causal-role labels produced by the data agent, and the current smoke/full-result dashboards available in this workspace. The advanced pilot performance dashboard is illustrative because it uses smoke-run outputs.

![Advanced multi-agent simulation flow](reports/figures/advanced_multi_agent_architecture.png)

![Advanced DGP covariate roles](reports/figures/advanced_covariate_roles.png)

![Advanced pilot performance dashboard](reports/figures/advanced_pilot_performance_dashboard.png)

![Completed baseline simulation performance](reports/figures/baseline_full_simulation_performance.png)

## Agent Responsibilities

| Agent | Primary Responsibility | Inputs | Outputs |
|---|---|---|---|
| Data Simulation Agent | Generate datasets from known structural causal models with labeled causal roles | Simulation config, sample size, scenario, repetition seed | Dataset files, truth files, scenario metadata |
| Doubly Robust DML Agent | Estimate ATE, ATT, CATE, and discovery scores using cross-fitted doubly robust scores | Dataset, truth metadata, method config | Method results, nuisance diagnostics, variable discovery scores |
| Augmented IPTW Agent | Estimate ATE and ATT using augmented inverse probability weighting | Dataset, truth metadata, method config | Method results, propensity diagnostics, variable discovery scores |
| Regular DML Agent | Estimate orthogonalized causal effects under the partially linear DML framework | Dataset, truth metadata, method config | Method results, nuisance diagnostics, variable discovery scores |
| BART Causal Model Agent | Estimate flexible outcome surfaces, posterior ATE/CATE, and variable inclusion evidence | Dataset, truth metadata, method config | Posterior summaries, method results, variable discovery scores |
| Final Markdown Report Agent | Combine result tables into a concise final study report | All method outputs, truth metadata, simulation config | Markdown report with effect-estimation and discovery summaries |

## Data Agent Design

The Data Simulation Agent owns the full data-generating process. It should generate one dataset per `(scenario, sample_size, repetition)` and write enough metadata for all downstream method agents to evaluate performance without needing to know the internal DGP code.

Expected covariate roles:

- Confounders: affect treatment and outcome.
- Treatment-only predictors: affect treatment assignment only.
- Outcome-only predictors: affect baseline outcome only.
- Effect modifiers: change the treatment effect.
- Instruments: strongly affect treatment but not outcome.
- Noise variables: affect neither treatment nor outcome.

Expected outputs:

- `datasets/{scenario}/n_{n}/rep_{rep}.parquet`
- `truth/{scenario}/n_{n}/rep_{rep}_truth.json`
- `truth/scenario_manifest.csv`

Minimum dataset columns:

| Column | Meaning |
|---|---|
| `unit_id` | Unit identifier within simulated dataset |
| `A` | Binary treatment indicator |
| `Y` | Observed continuous outcome |
| `X_*` | Baseline covariates |

Minimum truth fields:

| Field | Meaning |
|---|---|
| `scenario` | DGP scenario name |
| `n` | Sample size |
| `rep` | Repetition number |
| `seed` | Random seed |
| `true_ate` | True average treatment effect |
| `true_att` | True average treatment effect among treated |
| `true_cate` | Unit-level or file-referenced CATE values |
| `variable_roles` | Mapping of variable names to causal roles |
| `true_propensity` | Unit-level or file-referenced treatment probabilities |

## Method Agent Interfaces

Each method agent runs independently on the same data/truth files and writes standardized outputs. Agents should not edit shared input files.

### Effect Estimate Schema

Each method should write one row per `(scenario, n, rep, method, estimand)`.

| Column | Meaning |
|---|---|
| `scenario` | Simulation scenario |
| `n` | Sample size |
| `rep` | Repetition number |
| `method` | Method name |
| `estimand` | `ATE`, `ATT`, `CATE`, or subgroup estimand |
| `estimate` | Estimated causal effect |
| `truth` | True causal effect for that estimand |
| `bias` | `estimate - truth` |
| `se` | Estimated standard error, if available |
| `ci_low` | Lower confidence or credible interval bound |
| `ci_high` | Upper confidence or credible interval bound |
| `runtime_seconds` | Method runtime for that dataset |
| `status` | `success`, `failed`, or `skipped` |
| `message` | Optional diagnostic message |

### Relation Discovery Schema

Each method should write one row per `(scenario, n, rep, method, variable)`.

| Column | Meaning |
|---|---|
| `scenario` | Simulation scenario |
| `n` | Sample size |
| `rep` | Repetition number |
| `method` | Method name |
| `variable` | Variable name |
| `true_role` | Known DGP role |
| `target_type` | `treatment_driver`, `outcome_predictor`, `confounder`, `effect_modifier`, or `null` |
| `importance_score` | Method-specific discovery score |
| `rank` | Rank by discovery score within method/run |
| `selected_top_k` | Whether the variable is selected by the top-k rule |

### Method-Specific Notes

| Method Agent | Required Modeling Behavior | Discovery Signal |
|---|---|---|
| Doubly Robust DML | Cross-fit outcome models for treated/control potential outcomes and propensity model; estimate efficient influence-function scores | Nuisance-model importance and DR CATE learner importance |
| Augmented IPTW | Estimate outcome regressions and propensity scores; use clipped propensities for AIPW/AIPTW scores | Propensity and outcome model importance |
| Regular DML | Cross-fit residualized outcome and treatment models; estimate treatment effect from residual-on-residual regression | Nuisance-model importance and residual model diagnostics |
| BART Causal Model | Estimate flexible posterior outcome surfaces and counterfactual predictions | Posterior variable inclusion, posterior CATE heterogeneity, subgroup evidence |

## Evaluation Metrics

### Causal Effect Estimation

The report agent should summarize each method by scenario and sample size using:

- Mean estimate.
- Bias and absolute bias.
- RMSE.
- Empirical standard deviation.
- Monte Carlo standard error.
- Confidence or credible interval coverage.
- Average interval width.
- Type I error in null-effect scenarios.
- CATE mean absolute error and integrated squared error when unit-level CATE is available.
- Subgroup effect bias for predefined effect-modifier groups.

### Causal Relation Discovery

Discovery metrics should be computed against the known variable roles from the Data Agent:

- Precision, recall, and F1 score.
- True positive rate and false positive rate.
- Area under the precision-recall curve when continuous importance scores are available.
- Top-k recovery for confounders, treatment drivers, outcome predictors, and effect modifiers.
- Null-variable false discovery rate.
- Stability of selected variables across repetitions.
- Treatment-effect false discovery rate in null-effect scenarios.

## Intended Execution Flow

1. Define the simulation grid: scenarios, sample sizes, repetitions, seeds, and overlap settings.
2. Data Simulation Agent creates all datasets and truth metadata.
3. Method agents run independently on the generated datasets.
4. Each method agent writes effect estimates, discovery outputs, and diagnostics using the common schemas.
5. Final Markdown Report Agent validates that required result columns exist.
6. Report Agent aggregates results by method, scenario, sample size, and estimand.
7. Report Agent writes a final Markdown report with summary tables, ranking of methods, discovery metrics, and interpretation.

Recommended execution order:

```text
Data Agent
  -> Doubly Robust DML Agent
  -> Augmented IPTW Agent
  -> Regular DML Agent
  -> BART Causal Model Agent
  -> Final Markdown Report Agent
```

The four method agents can run in parallel after the Data Agent finishes because they only read shared datasets and write method-specific result files.

## Recommended Output Layout

```text
advanced_outputs/
  datasets/
  truth/
  method_results/
    dr_dml/
    augmented_iptw/
    regular_dml/
    bart/
  summaries/
  reports/
```

Expected final report artifacts:

- `advanced_outputs/summaries/effect_estimation_summary.csv`
- `advanced_outputs/summaries/relation_discovery_summary.csv`
- `advanced_outputs/reports/advanced_causal_inference_final_report.md`

## Reporting Expectations

The final Markdown report should state:

- Which method has the lowest ATE and ATT bias by scenario.
- Which method has the lowest RMSE by scenario and sample size.
- Which method gives calibrated uncertainty.
- Which method best recovers confounders and effect modifiers.
- Which methods are most sensitive to poor overlap, high dimensional noise, and null effects.
- Practical recommendations for causal effect estimation and causal relation discovery.

This architecture lets the study scale naturally: new methods can be added as additional method agents, and new scenarios can be added by extending only the Data Simulation Agent and truth metadata.
