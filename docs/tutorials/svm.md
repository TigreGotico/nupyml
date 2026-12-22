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

`NuSVC` raises `ValueError` if `nu` is not feasible for two classes, or if the solution has no margin.

## The linear solver

`LinearSVC` minimises the hinge loss `0.5 ||w||^2 + C sum max(0, 1 - t (w x + b))`. The intercept is the weight of a constant column, so the penalty includes it. A primal-dual interior point method solves the dual. It takes a few tens of steps, and it stops when the duality gap is below `tol / 100` of the objective.

Each step solves one linear system. The system size is the smaller of the row count and the column count. Data with many rows and many columns is therefore slow.

The solver is deterministic. `random_state` has no effect.

## Speed

`python benchmarks/svm_speed.py` measures the CPU time of the fits against scikit-learn. It writes `benchmarks/results/svm_speed.json`, which records the versions, the times and the ratios.

## The cost

The kernel matrix is n by n, so kernel SVMs fit thousands of samples, not millions. For more data, use `LinearSVC`, which never forms a kernel. Or approximate the kernel explicitly with `kernel_approximation` and feed a linear model.

The margin is a distance, not a probability. `SVC(probability=True)` fits a Platt sigmoid. See also `nupyml.calibration`.

## Classes

| Package | Classes |
| :--- | :--- |
| `svm` | `SVC` (SMO, one-vs-one), `SVR`, `NuSVC`, `NuSVR` (SMO), `LinearSVC` (interior point) |
| `kernel_approximation` | `Nystroem`, `RBFSampler`, `SkewedChi2Sampler`, `AdditiveChi2Sampler` |
| `random_projection` | `GaussianRandomProjection`, `SparseRandomProjection`, `johnson_lindenstrauss_min_dim` |

`SVC`, `NuSVC` and `SVR` take `sample_weight` in `fit`.

---
[← Trees and ensembles](trees-and-ensembles.md) · [Home](../index.md) · [Neighbours, naive Bayes, Gaussian processes and wrappers →](neighbors-bayes-gp.md)
