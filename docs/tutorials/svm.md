# Support vector machines and kernel approximation
<!-- agent-hint
covers: the svm, kernel_approximation and random_projection packages: margin, kernel trick, cost, the SMO and linear solvers
source: nupyml/svm/__init__.py, nupyml/kernel_approximation/, nupyml/random_projection/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: neighbors-bayes-gp.md
-->

An SVM looks for the boundary with the widest margin between two classes. Only the points on the margin matter. These are the support vectors.

## Example

```python
from nupyml.datasets import make_moons
from nupyml.model_selection import train_test_split
from nupyml.svm import SVC

X, y = make_moons(n_samples=300, noise=0.2, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
model = SVC(C=1.0, kernel="rbf").fit(Xtr, ytr)
print(round(model.score(Xte, yte), 4))
# 0.9444
```

## The idea

Many boundaries separate two classes. An SVM picks the one that is furthest from both classes. A boundary that is squeezed against the training points is one noisy sample away from an error.

Real data is rarely separable. The soft margin allows violations at a price `C`. A large `C` means few violations and a narrow margin, with a risk of overfitting. A small `C` means a wide margin that tolerates errors.

## The kernel trick

The optimisation uses the data only through inner products. Replace each inner product with `k(x_i, x_j)` and the SVM works in the space of that kernel. An RBF kernel corresponds to an infinite-dimensional space. The algorithm never maps the data there.

## The optimiser

An SVM is a constrained optimisation with box constraints and one equality. Gradient descent does not apply. The `_smo` function in `nupyml/svm/__init__.py` implements Sequential Minimal Optimization. It works with a working set of two variables, picks a violating pair by second-order selection, and keeps the gradient up to date incrementally, so each step costs O(n). It is a worked example of KKT conditions.

`NuSVC`, `NuSVR` and `nupyml.outlier.OneClassSVM` use the same loop. The nu formulations keep one sum of alpha for each class, so both variables of a pair come from one class.

`NuSVC` divides the model by its margin `r`, so `tol` applies to the divided problem. If `r` is small, the loop continues with a smaller tolerance. If two classes have no margin, the pair casts no vote and a warning names it. If no pair has a margin, `fit` raises `ValueError`, as it does for an infeasible `nu`.

`OneClassSVM` warns when its margin `rho` is not above the solver tolerance. The signs of `decision_function` are then noise. A linear kernel on centred data does this, because its optimum is `w = 0`.

## Step limits and warnings

`max_iter` counts pair updates in `SVC`, `NuSVC`, `NuSVR` and `OneClassSVM`. The default of the last three is one million. The default of `SVC` is -1, which means at least ten million. A fit that stops at the limit warns, and the warning names the KKT violation.

Unscaled features make SMO slow, most of all with a linear kernel. A small margin does the same to `NuSVC`. Such a fit can run for minutes and then warn. Scale the features first.

## The linear solver

`LinearSVC` minimises the hinge loss `0.5 ||w||^2 + C sum max(0, 1 - t (w x + b))`. With `loss="squared_hinge"`, it squares each term of the sum. That is the default loss of `sklearn.svm.LinearSVC`. The intercept is the weight of a constant column, so the penalty includes it. The solver warns when the relative duality gap stays above `tol`.

The solver depends on the input. For a dense `X`, and for a sparse `X` with 200 columns or fewer, a primal-dual interior point method solves the hinge loss, and Newton steps on the primal problem solve the squared hinge. Both take tens of steps, also on unscaled features.

Each step solves one linear system. Its size is the smaller of the row count and the column count, and its memory is that size squared. Data with many rows and many columns is therefore slow. At 3000 rows and 3000 columns, one fit takes about 28 CPU seconds and 0.64 GB at peak.

Use a sparse `X` for wide text features. With more than 200 columns, dual coordinate descent (Hsieh et al. 2008) visits one row at a time and updates all classes together. For the hinge loss, each second pass after the ninth also solves a linear system for the variables between their bounds. This solver needs features of similar size, as TF-IDF gives. On unscaled features it can stop at `max_iter`, far from the optimum, and warn. Divide each column by its largest value first. This keeps `X` sparse. The scalers of `nupyml.preprocessing` need a dense `X`.

The solver is deterministic. `random_state` has no effect.

## Speed

`python benchmarks/svm_speed.py` measures the CPU time of the fits against scikit-learn. It writes `benchmarks/results/svm_speed.json`, which records the versions, the times and the ratios.

## The cost

The kernel matrix is n by n, so kernel SVMs fit thousands of samples, not millions. For more data, use `LinearSVC`, which never forms a kernel. Or approximate the kernel explicitly with `kernel_approximation` and feed a linear model.

The margin is a distance, not a probability. `SVC(probability=True)` fits a Platt sigmoid. See also `nupyml.calibration`.

## Classes

| Package | Classes |
| :--- | :--- |
| `svm` | `SVC` (SMO, one-vs-one), `SVR`, `NuSVC`, `NuSVR` (SMO), `LinearSVC` (interior point, Newton, coordinate descent) |
| `kernel_approximation` | `Nystroem`, `RBFSampler`, `SkewedChi2Sampler`, `AdditiveChi2Sampler` |
| `random_projection` | `GaussianRandomProjection`, `SparseRandomProjection`, `johnson_lindenstrauss_min_dim` |

`SVC`, `NuSVC` and `SVR` take `sample_weight` in `fit`.

---
[← Trees and ensembles](trees-and-ensembles.md) · [Home](../index.md) · [Neighbours, naive Bayes, Gaussian processes and wrappers →](neighbors-bayes-gp.md)
