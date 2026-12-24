"""MiniRocket: a fixed set of 84 convolutional kernels with PPV pooling.

Each kernel has 9 weights, three equal to 2 and six equal to -1, so the weights
sum to zero. There are C(9, 3) = 84 such kernels. Each one runs over a series at
several dilations, and the feature is the proportion of positive values (PPV):
the fraction of the convolution output above a bias. The bias is a quantile of
the output of that kernel on one training series, so the only random step is the
choice of that series. A linear classifier reads the features.

Use it as the cheap first choice to classify short series of equal length, such
as sensor traces or sound frames. :class:`~nupyml.tsclass.Rocket` draws random
kernels instead and also keeps the maximum.

Dempster, Schmidt and Webb (2021), "MiniRocket: A Very Fast (Almost)
Deterministic Transform for Time Series Classification", KDD,
arXiv:2012.08791. Dilations, padding, biases and the grid of ridge penalties
follow the paper and the authors' code. Differences: the arithmetic is float64,
not float32; the convolutions use numpy slices and not the paper's compiled
loops, so the transform is slower than the reference; only one channel is read.
"""
from itertools import combinations

import numpy as np

from ..base import BaseEstimator, TransformerMixin, ClassifierMixin, check_is_fitted
from ..utils import check_array, check_X_y, check_random_state

# positions of the three weights of value 2 in each kernel
_KERNELS = tuple(combinations(range(9), 3))
_BATCH = 64     # series convolved together, to bound the memory


def _fit_dilations(length, n_features, max_dilations):
    """The dilations for one length, and the number of biases at each."""
    per_kernel = n_features // len(_KERNELS)
    n_exponents = min(per_kernel, max_dilations)
    exponents = np.linspace(0, np.log2((length - 1) / 8), n_exponents)
    dilations, counts = np.unique((2 ** exponents).astype(int), return_counts=True)
    counts = (counts * (per_kernel / n_exponents)).astype(int)
    for i in range(per_kernel - counts.sum()):
        counts[i % len(counts)] += 1
    return dilations, counts


def _shifted(X, dilation):
    """The 9 zero-padded copies of each series that a dilated kernel adds up."""
    length = X.shape[1]
    padded = np.pad(X, ((0, 0), (4 * dilation, 4 * dilation)))
    return np.stack([padded[:, j * dilation:j * dilation + length]
                     for j in range(9)])


def _convolve(shifted, total, kernel):
    """Output of one kernel: -1 on all nine taps, plus 3 on three of them."""
    a, b, c = kernel
    return 3 * (shifted[a] + shifted[b] + shifted[c]) - total


class MiniRocket(BaseEstimator, TransformerMixin):
    """Transform series of one length into PPV features of 84 fixed kernels.

    ``X`` has one series in each row, with at least 9 points. ``n_features`` is
    rounded down to a multiple of 84. ``max_dilations_per_kernel`` limits the
    number of different dilations. ``random_state`` picks the training series
    that each set of biases comes from.
    """

    _estimator_tags = {"input": "panel"}

    def __init__(self, n_features=10000, max_dilations_per_kernel=32,
                 random_state=None):
        self.n_features = n_features
        self.max_dilations_per_kernel = max_dilations_per_kernel
        self.random_state = random_state

    def fit(self, X, y=None):
        X = check_array(X)
        if len(X) == 0:
            raise ValueError("MiniRocket needs at least one series")
        if X.shape[1] < 9:
            raise ValueError(f"each series needs at least 9 points, got {X.shape[1]}")
        if self.n_features < len(_KERNELS):
            raise ValueError(f"n_features must be at least {len(_KERNELS)}")
        if self.max_dilations_per_kernel < 1:
            raise ValueError("max_dilations_per_kernel must be at least 1")
        rng = check_random_state(self.random_state)
        self.n_features_in_ = X.shape[1]
        self.dilations_, self.n_biases_per_dilation_ = _fit_dilations(
            X.shape[1], self.n_features, self.max_dilations_per_kernel)
        self.n_features_out_ = int(len(_KERNELS) * self.n_biases_per_dilation_.sum())
        # golden-ratio sequence: spreads the quantile levels evenly over (0, 1)
        levels = np.arange(1, self.n_features_out_ + 1) * (1 + 5 ** 0.5) / 2 % 1
        biases = []
        start = 0
        for dilation, count in zip(self.dilations_, self.n_biases_per_dilation_):
            for kernel in _KERNELS:
                shifted = _shifted(X[[rng.randint(len(X))]], dilation)
                output = _convolve(shifted, shifted.sum(axis=0), kernel)[0]
                biases.append(np.quantile(output, levels[start:start + count]))
                start += count
        self.biases_ = np.concatenate(biases)
        return self

    def transform(self, X):
        check_is_fitted(self, "biases_")
        X = check_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} points in each series; "
                             f"fit saw {self.n_features_in_}")
        features = np.empty((len(X), self.n_features_out_))
        for first in range(0, len(X), _BATCH):
            rows = slice(first, first + _BATCH)
            start = 0
            for i, (dilation, count) in enumerate(
                    zip(self.dilations_, self.n_biases_per_dilation_)):
                shifted = _shifted(X[rows], dilation)
                total = shifted.sum(axis=0)
                for k, kernel in enumerate(_KERNELS):
                    output = _convolve(shifted, total, kernel)
                    # every other (dilation, kernel) pair drops the padded ends
                    if (i + k) % 2:
                        output = output[:, 4 * dilation:-4 * dilation]
                    biases = self.biases_[start:start + count]
                    features[rows, start:start + count] = (
                        output[:, None, :] > biases[:, None]).mean(axis=2)
                    start += count
        return features


def _leave_one_out_alpha(F, y):
    """The ridge penalty with the smallest squared leave-one-out error.

    The columns of ``F`` have mean 0. The grid is that of the authors, who scale
    each column to norm 1: a column with standard deviation 1 needs n times more.
    """
    n = len(F)
    alphas = n * np.logspace(-3, 3, 10)
    targets = np.where(y[:, None] == np.unique(y), 1.0, -1.0)
    targets -= targets.mean(axis=0)
    U, s, _ = np.linalg.svd(F, full_matrices=False)
    errors = []
    for alpha in alphas:
        shrink = s ** 2 / (s ** 2 + alpha)
        residual = targets - U @ (shrink[:, None] * (U.T @ targets))
        leverage = 1 / n + U ** 2 @ shrink
        errors.append(np.mean((residual / (1 - leverage)[:, None]) ** 2))
    return float(alphas[np.argmin(errors)])


class MiniRocketClassifier(BaseEstimator, ClassifierMixin):
    """:class:`MiniRocket` features, standardised, and a ridge classifier.

    ``alpha`` is the ridge penalty. None takes the one of 10 values with the
    smallest leave-one-out error, and ``alpha_`` holds the value in use. The
    other parameters are those of :class:`MiniRocket`.
    """

    _estimator_tags = {"input": "panel"}

    def __init__(self, n_features=10000, max_dilations_per_kernel=32, alpha=None,
                 random_state=None):
        self.n_features = n_features
        self.max_dilations_per_kernel = max_dilations_per_kernel
        self.alpha = alpha
        self.random_state = random_state

    def fit(self, X, y):
        from ..linear_model import RidgeClassifier
        from ..preprocessing import StandardScaler
        X, y = check_X_y(X, y)
        self.transformer_ = MiniRocket(
            self.n_features, self.max_dilations_per_kernel, self.random_state).fit(X)
        F = self.transformer_.transform(X)
        self.scaler_ = StandardScaler().fit(F)
        F = self.scaler_.transform(F)
        # The ridge weights lie in the row space of F. A basis of that space
        # gives the same model from a solve of size min(n_series, n_features).
        self.basis_ = np.linalg.qr(F.T)[0]
        F = F @ self.basis_
        if self.alpha is not None:
            self.alpha_ = self.alpha
        elif len(np.unique(y)) == 1:       # each penalty gives the same model
            self.alpha_ = 1.0
        else:
            self.alpha_ = _leave_one_out_alpha(F, y)
        self.clf_ = RidgeClassifier(alpha=self.alpha_).fit(F, y)
        self.classes_ = self.clf_.classes_
        return self

    def decision_function(self, X):
        check_is_fitted(self, "clf_")
        F = self.scaler_.transform(self.transformer_.transform(X))
        return self.clf_.decision_function(F @ self.basis_)

    def predict(self, X):
        check_is_fitted(self, "clf_")
        F = self.scaler_.transform(self.transformer_.transform(X))
        return self.clf_.predict(F @ self.basis_)


__all__ = ["MiniRocket", "MiniRocketClassifier"]
