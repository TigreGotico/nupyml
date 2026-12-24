"""Regularised discriminant analysis: the path between QDA, LDA and a sphere."""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

from ..base import BaseEstimator, ClassifierMixin, check_is_fitted
from ..utils import check_X_y, check_array


class RegularizedDiscriminantAnalysis(BaseEstimator, ClassifierMixin):
    """Friedman's regularised discriminant analysis (Friedman, 1989).

    "Regularized Discriminant Analysis". Each class is a Gaussian. ``pooling``
    (lambda in the paper) mixes the scatter of a class with the scatter of all
    classes: 0 gives QDA and 1 gives LDA. ``shrinkage`` (gamma) then pulls the
    result towards a multiple of the identity with the same trace. Use it when
    there are too few samples in a class for QDA; choose both numbers by cross
    validation. The covariances are the maximum likelihood ones (they divide by
    the number of samples), and the priors are the class shares.
    """

    def __init__(self, pooling=0.5, shrinkage=0.0):
        self.pooling = pooling
        self.shrinkage = shrinkage

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        if len(X) == 0:
            raise ValueError("X has no rows")
        lam, gamma = self.pooling, self.shrinkage
        if not (0 <= lam <= 1 and 0 <= gamma <= 1):
            raise ValueError("pooling and shrinkage must be in [0, 1]")
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n, d = X.shape
        counts = np.bincount(y_idx)
        self.priors_ = counts / n
        self.means_ = np.array([X[y_idx == c].mean(axis=0)
                                for c in range(len(counts))])
        # the mean of equal values can differ from them by rounding, and a
        # constant feature would then get a tiny variance
        for c, mean in enumerate(self.means_):
            low, high = X[y_idx == c].min(axis=0), X[y_idx == c].max(axis=0)
            mean[low == high] = low[low == high]
        centred = X - self.means_[y_idx]
        pooled = centred.T @ centred
        self.covariances_, self._cholesky = [], []
        for c, n_c in enumerate(counts):
            own = centred[y_idx == c]
            cov = (((1 - lam) * own.T @ own + lam * pooled)
                   / ((1 - lam) * n_c + lam * n))
            cov = (1 - gamma) * cov + gamma * np.trace(cov) / d * np.eye(d)
            # a rank test: Cholesky can pass a singular matrix by rounding
            # of the correlations, so that the unit of a feature does not matter
            spread = np.sqrt(np.diag(cov))
            if (spread == 0).any() or np.linalg.matrix_rank(
                    cov / np.outer(spread, spread), hermitian=True) < d:
                raise ValueError(
                    f"the covariance of class {self.classes_[c]!r} is singular; "
                    "raise shrinkage" + (" or pooling" if lam < 1 else ""))
            self._cholesky.append(np.linalg.cholesky(cov))
            self.covariances_.append(cov)
        return self

    def decision_function(self, X):
        """Log of prior times Gaussian density, without the constant term."""
        check_is_fitted(self, "means_")
        X = check_array(X)
        scores = np.empty((len(X), len(self.classes_)))
        for c, lower in enumerate(self._cholesky):
            z = solve_triangular(lower, (X - self.means_[c]).T, lower=True)
            scores[:, c] = (np.log(self.priors_[c]) - 0.5 * (z ** 2).sum(axis=0)
                            - np.log(np.diag(lower)).sum())
        return scores

    def predict_proba(self, X):
        scores = self.decision_function(X)
        return np.exp(scores - logsumexp(scores, axis=1, keepdims=True))

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[np.argmax(scores, axis=1)]
