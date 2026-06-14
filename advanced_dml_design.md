# Advanced DML Design

## Goal

The advanced study now treats **Doubly Robust DML** as the default best DML candidate. It is exposed as `BEST_DML_ESTIMATOR` in `dml_vs_ps_sim.advanced_methods`.

## Estimator

The estimator uses the interactive regression / AIPW structure for binary treatment and continuous outcome:

- Cross-fitted treated outcome nuisance model: `mu1(X)`
- Cross-fitted control outcome nuisance model: `mu0(X)`
- Cross-fitted propensity nuisance model: `e(X)`
- Orthogonal doubly robust score for ATE
- Unit-level CATE estimate from `mu1(X) - mu0(X)`

## Performance-Oriented Defaults

The implementation is designed for simulation performance and stability:

- `n_splits=5` by default
- `n_repeats=3` repeated cross-fitting by default
- normalized IPW corrections by default
- propensity clipping at `[0.02, 0.98]`
- stratified folds for treatment balance
- explicit `NaN` return when both treatment arms are not present

## Nuisance Model Selection

Each nuisance model uses gradient boosting. When the training fold is large enough, the estimator selects among three nuisance profiles using an inner validation split:

- `conservative`
- `balanced`
- `expressive`

For small folds, the estimator skips noisy inner tuning and uses the stable `balanced` profile.

## Diagnostics

The estimator reports:

- repeat-specific ATE estimates
- repeated-split standard deviation
- standard error from the averaged orthogonal score
- propensity range and mean
- treated/control IPW weight means
- selected nuisance profiles
- mean validation RMSE for `mu1` and `mu0`
- mean validation log loss for propensity
- fallback fold counts

## Rationale

This design follows the main DML ingredients: Neyman-orthogonal scoring, cross-fitting, high-quality nuisance estimation, and repeated sample splitting. Normalized IPW corrections are used as the default finite-sample stabilizer, especially for small samples and poor-overlap scenarios.

