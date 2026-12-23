# Benchmarks
<!-- agent-hint
covers: the bench suite: how tasks and submissions are written, how the harness runs, how the test gate uses it
source: bench/harness.py, bench/_run_one.py, tests/test_bench.py, bench/results.json
generated: tools/regenerate.py --aggregates (figure, alt text and task table)
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: 06-reading-guide.md
-->

`bench/` is a small benchmark suite with one rule: a solution may import only nupyml, numpy, scipy and the standard library. The suite also tests the library end to end.

## Example

```python
import sys

sys.path.insert(0, "bench")
import harness

task_dir = harness.BENCH_DIR / "digits_classification"
score, runtime, status = harness.run_submission(task_dir, task_dir / "submissions" / "baseline_svc.py")
print(round(score, 4), status)
print(harness.check_imports(task_dir / "submissions" / "baseline_svc.py"))
# 0.9833 ok
# []
```

![Best baseline score for 26 of 35 benchmark tasks on a 0 to 1 scale: 9 tasks reach 0.99 or more, and the lowest is diabetes_regression at 0.365.](img/bench_scoreboard.png)

`img/plot_bench_scoreboard.py` makes this figure from `bench/results.json`. The tasks that report RMSE, PSNR or log-likelihood use other scales and are in the table below.

## Layout

```text
bench/
  harness.py            # discovery, import check, subprocess runner, scoreboards
  _run_one.py           # runs one submission in a child process
  results.json          # every score of the last full run
  <task>/
    README.md           # goal, data, metric, protocol (some tasks)
    task.py             # KIND, GOAL, METRIC, HIGHER_IS_BETTER, MIN_SCORE, load(), metric()
    submissions/
      baseline_*.py     # shipped baselines. Community entries use <name>.py
    SCOREBOARD.md       # generated ranking for the task
  SCOREBOARD.md         # generated best score per task
```

## Write a submission

A submission is one script with one function, `solve`. The `KIND` of the task sets the signature.

| KIND | Signature |
| :--- | :--- |
| `supervised` | `solve(X_train, y_train, X_test) -> y_pred` |
| `clustering` | `solve(X) -> labels` (or one score per row, as in `anomaly_detection`) |
| `forecast` | `solve(y_history, horizon) -> y_future` |
| `ranking` | `solve(X_train, y_train, groups_train, X_test, groups_test) -> scores` |
| `survival` | `solve(X_train, durations_train, events_train, X_test) -> risk_scores` |
| `density` | `solve(X_train, X_test) -> log_density` |

1. Pick a task folder and read its `task.py`, and its `README.md` when it has one.
2. Write `bench/<task>/submissions/<name>.py` with a `solve` function. Set `random_state` where a model takes one.
3. Run `python bench/harness.py <task>`. Your entry appears in `bench/<task>/SCOREBOARD.md`.

```python
from nupyml.svm import SVC


def solve(X_train, y_train, X_test):
    return SVC(kernel="rbf", C=5.0, gamma=0.03).fit(X_train, y_train).predict(X_test)
```

## Write a task

Create `bench/<task>/` with a `task.py`, a `README.md` and a `submissions/` folder that holds at least one `baseline_*.py`.

| Name in `task.py` | Meaning |
| :--- | :--- |
| `KIND` | One of the kinds in the table above |
| `GOAL`, `METRIC` | Strings |
| `HIGHER_IS_BETTER` | `True` or `False` |
| `MIN_SCORE` | The quality floor that every baseline must clear |
| `load()` | Returns the split. It is deterministic. For `supervised`: `(X_train, y_train, X_test, y_test)`. For `clustering`: `(X, y_true)`. For `forecast`: `(y_history, y_future)` |
| `metric(...)` | Returns a float. Its arguments depend on `KIND`: `(y_true, y_pred)`, with `groups_test` added for `ranking`. `(durations, events, y_pred)` for `survival`. `(y_pred)` for `density` |

Use the loaders and `make_*` generators of `nupyml.datasets`, so that no data file is needed. Set `MIN_SCORE` below the baseline scores with a margin.

## Run the harness

```bash
python bench/harness.py                          # every task, refreshes the boards
python bench/harness.py digits_classification    # one task
python bench/harness.py --results                # also writes bench/results.json
```

`--results` takes no task name: `bench/results.json` always holds every task.

The harness checks the imports of each submission with `ast`. It never executes the file for that check. A banned import is recorded as `import_violation`. It then runs the submission in a child process with a timeout of 300 seconds. A crash, a hang or an invalid output is recorded with a status and cannot affect another entry. The parent process holds the test labels and never gives them to the child. The status starts with one of `ok`, `import_violation`, `error`, `timeout` and `invalid_output`. Three of them add a detail in parentheses, for example `import_violation(sklearn)`.

## Test gate

`tests/test_bench.py` runs every `baseline_*.py` through the harness and fails when a baseline does not run, or when its score is below `MIN_SCORE` (above it, for lower-is-better metrics). A change that quietly breaks an estimator shows up as a scoreboard drop.

## Tasks

Best score of each task from the last full run. The `Submissions` column counts the entries.

| Task | Metric | Direction | Best submission | Best score | Submissions |
| :--- | :--- | :--- | :--- | ---: | ---: |
| `anomaly_detection` | `roc_auc` | higher | `baseline_isolation_forest` | 1.0000 | 4 |
| `blobs_clustering` | `adjusted_rand_index` | higher | `baseline_agglomerative` | 1.0000 | 3 |
| `density_estimation` | `mean_log_likelihood` | higher | `baseline_gmm` | -5.3229 | 3 |
| `diabetes_regression` | `r2` | higher | `baseline_ridge` | 0.3652 | 4 |
| `digits_classification` | `accuracy` | higher | `baseline_svc` | 0.9833 | 4 |
| `fraud_imbalanced` | `macro_f1` | higher | `baseline_gradient_boosting` | 0.7645 | 4 |
| `gp_regression` | `r2` | higher | `baseline_exact_gp` | 0.9951 | 3 |
| `hierarchical_forecast` | `rmse` | lower | `baseline_naive` | 0.4966 | 3 |
| `hyperbolic_hierarchy` | `spearman_rho` | higher | `baseline_graph_distance` | 1.0000 | 3 |
| `image_denoising` | `psnr_db` | higher | `baseline_non_local_means` | 24.8427 | 3 |
| `image_feature_classification` | `accuracy` | higher | `baseline_pixels_rf` | 0.9759 | 2 |
| `image_segmentation` | `adjusted_rand` | higher | `baseline_kmeans` | 1.0000 | 3 |
| `intermittent_forecast` | `rmse` | lower | `baseline_mean_rate` | 1.9870 | 4 |
| `keypoint_matching` | `accuracy` | higher | `baseline_hog_lbp_rf` | 0.8593 | 2 |
| `learning_to_rank` | `ndcg@10` | higher | `baseline_pointwise_ridge` | 0.9884 | 3 |
| `link_prediction` | `roc_auc` | higher | `baseline_logistic` | 0.8576 | 3 |
| `matrix_completion` | `rmse` | lower | `baseline_matrix_factorization` | 0.8394 | 2 |
| `moons_classification` | `accuracy` | higher | `baseline_mlp` | 0.9700 | 4 |
| `multi_output_regression` | `avg_r2` | higher | `baseline_ridge` | 0.8174 | 3 |
| `multilabel_emotions` | `macro_f1_multilabel` | higher | `baseline_binary_relevance` | 0.8106 | 3 |
| `multivariate_forecast` | `rmse` | lower | `baseline_var` | 0.3725 | 3 |
| `node_classification` | `accuracy` | higher | `baseline_logistic` | 1.0000 | 3 |
| `ood_detection` | `roc_auc` | higher | `baseline_pca_recon` | 0.9695 | 3 |
| `point_cloud_classification` | `accuracy` | higher | `baseline_bag_of_points` | 1.0000 | 2 |
| `ratings_recommender` | `rmse` | lower | `baseline_matrix_factorization` | 0.5572 | 4 |
| `regime_detection` | `adjusted_rand` | higher | `baseline_kmeans` | 0.7099 | 3 |
| `semi_supervised` | `accuracy` | higher | `baseline_self_training` | 0.9533 | 3 |
| `sequence_mining` | `accuracy` | higher | `baseline_bag_of_symbols` | 1.0000 | 2 |
| `sine_forecast` | `rmse` | lower | `baseline_holt_winters` | 1.1988 | 3 |
| `survival_risk` | `concordance_index` | higher | `baseline_coxph` | 0.8100 | 3 |
| `symbolic_regression` | `r2` | higher | `baseline_poly_ridge` | 0.9997 | 2 |
| `text_classification` | `accuracy` | higher | `baseline_tfidf_logreg` | 0.8667 | 2 |
| `timeseries_anomaly` | `roc_auc` | higher | `baseline_isolation_forest` | 0.9295 | 3 |
| `ts_classification` | `accuracy` | higher | `baseline_flatten_svc` | 0.9633 | 4 |
| `volatility_forecast` | `rmse` | lower | `baseline_garch` | 2.6227 | 3 |

---
[← Library map](04-library-map.md) · [Home](index.md) · [Reading guide →](06-reading-guide.md)
