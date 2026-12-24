"""Discriminant analysis: model each class as a Gaussian, then apply Bayes.

Like ``GaussianNB``, these are generative: model ``P(x | class)`` per class and
turn it around with Bayes' rule. Unlike naive Bayes, they estimate the FULL
covariance, so they see correlations between features rather than assuming they
do not exist.

The only difference between the two is one question: do the classes share a
covariance?

* ``LinearDiscriminantAnalysis`` says yes. Every class has its own mean but
  one pooled covariance. In the Bayes rule, the quadratic terms then CANCEL
  between classes and the boundary comes out LINEAR -- that is where the name
  comes from, and it is a consequence, not a design choice.
* ``QuadraticDiscriminantAnalysis`` says no. Each class keeps its own
  covariance, nothing cancels, and the boundaries are quadratic -- ellipses and
  parabolas. More flexible, but it estimates a full covariance per class, which
  needs enough samples in every class to be non-singular.

That is a bias-variance choice in the open: LDA is more constrained and more
stable on little data; QDA fits more shapes and needs more data to do it.

LDA also doubles as a supervised dimensionality reduction. Where PCA finds
directions of maximum variance -- ignoring labels entirely -- LDA finds
directions maximising BETWEEN-class scatter relative to WITHIN-class scatter:
directions that pull classes apart. It yields at most ``n_classes - 1`` of them,
since that is the dimension the class means span.

``StreamingLinearDiscriminantAnalysis`` keeps the same classifier up to date
one sample at a time and accepts new classes.
"""
import numpy as np
from scipy.special import logsumexp

from ..base import BaseEstimator, ClassifierMixin, TransformerMixin, check_is_fitted
from ..covariance import LedoitWolf, ShrunkCovariance
from ..preprocessing import LabelEncoder
from ..utils import check_X_y, check_array
from ._streaming import StreamingLinearDiscriminantAnalysis


def _shrunk_covariance(X, shrinkage):
    if shrinkage == "auto":
        scale = X.std(axis=0)
        # the std of a constant column can be a rounding residue, and it can
        # underflow to 0 for a column that is not constant
        scale[(np.ptp(X, axis=0) == 0) | (scale == 0)] = 1.0
        return LedoitWolf().fit(X / scale).covariance_ * np.outer(scale, scale)
    if isinstance(shrinkage, str) or not 0 <= shrinkage <= 1:
        raise ValueError(f"shrinkage must be None, 'auto' or a number from 0 to "
                         f"1, got {shrinkage!r}")
    return ShrunkCovariance(shrinkage=shrinkage).fit(X).covariance_


def _mean(X):
    """The column means. The mean of equal values is that value, not a rounding of it."""
    return X[0] + (X - X[0]).mean(axis=0)     # about a row, so 0 is added to it


class LinearDiscriminantAnalysis(BaseEstimator, ClassifierMixin,
                                 TransformerMixin):
    """One Gaussian for each class, with one covariance for all classes.

    ``shrinkage`` blends the covariance of each class with a scaled identity.
    It helps when the features are many and the samples are few. A number from
    0 to 1 sets the part of the identity. "auto" computes it for each class
    with the formula of Ledoit and Wolf (2004), on standardised features. The
    shared covariance is then the mean over the classes, weighted by the class
    priors. With ``None``, it is the pooled covariance of the samples.

    ``reg`` is added to the diagonal in all cases.

    ``coef_`` and ``intercept_`` are those of the scores about the mean of X:
    ``coef_`` is ``(means_ - mean) @ inverse(covariance_)``. The scores are
    ``X @ coef_.T + intercept_``. Their terms grow with the distance of the data
    from 0, and the rounding error of a probability grows with them.
    """

    shrinkage = None        # a saved model can lack it

    def __init__(self, n_components=None, reg=1e-6, shrinkage=None):
        self.n_components = n_components
        self.reg = reg
        self.shrinkage = shrinkage

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self._le = LabelEncoder().fit(y)
        self.classes_ = self._le.classes_
        y_idx = self._le.transform(y)
        k = len(self.classes_)
        n, d = X.shape
        self.priors_ = np.bincount(y_idx, minlength=k) / n
        # all sums are on data centred at one point: a shift of the data then
        # changes nothing, and a constant column is exactly 0
        origin = _mean(X)
        X = X - origin
        means = np.array([X[y_idx == c].mean(axis=0) for c in range(k)])
        self.means_ = means + origin
        Sw = np.zeros((d, d))
        if self.shrinkage is None:
            # pooled within-class covariance
            for c in range(k):
                diff = X[y_idx == c] - means[c]
                Sw += diff.T @ diff
            Sw /= n - k
        else:
            for c in range(k):
                Sw += self.priors_[c] * _shrunk_covariance(X[y_idx == c],
                                                           self.shrinkage)
        Sw += self.reg * np.eye(d)
        self.covariance_ = Sw
        Sw_inv = np.linalg.inv(Sw)
        # the linear scores about the mean of X, as in the svd solver of
        # scikit-learn. The scores about 0 differ from them by a term that is
        # equal for all classes, so the probabilities are the same
        self.coef_ = means @ Sw_inv
        centred = np.log(self.priors_) - 0.5 * np.einsum("cd,cd->c", self.coef_, means)
        self.intercept_ = centred - self.coef_ @ origin
        # transform directions: eigenvectors of Sw^-1 Sb
        overall = X.mean(axis=0)
        Sb = np.zeros((d, d))
        for c in range(k):
            diff = (means[c] - overall)[:, None]
            Sb += self.priors_[c] * (diff @ diff.T)
        vals, vecs = np.linalg.eig(Sw_inv @ Sb)
        order = np.argsort(-vals.real)
        n_comp = self.n_components or min(k - 1, d)
        self.scalings_ = np.ascontiguousarray(vecs[:, order[:n_comp]].real)
        self._overall_mean = origin
        return self

    def decision_function(self, X):
        check_is_fitted(self, "coef_")
        scores = check_array(X) @ self.coef_.T + self.intercept_
        return scores

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]

    def predict_proba(self, X):
        scores = self.decision_function(X)
        return np.exp(scores - logsumexp(scores, axis=1, keepdims=True))

    def transform(self, X):
        check_is_fitted(self, "scalings_")
        return (check_array(X) - self._overall_mean) @ self.scalings_


class QuadraticDiscriminantAnalysis(BaseEstimator, ClassifierMixin):
    def __init__(self, reg_param=1e-6):
        self.reg_param = reg_param

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self._le = LabelEncoder().fit(y)
        self.classes_ = self._le.classes_
        y_idx = self._le.transform(y)
        k = len(self.classes_)
        n, d = X.shape
        self.priors_ = np.bincount(y_idx, minlength=k) / n
        self.means_ = np.array([_mean(X[y_idx == c]) for c in range(k)])
        self.covariances_ = []
        for c in range(k):
            Xc = X[y_idx == c]
            # np.cov takes its own mean, whose rounding gives a constant column
            # a variance
            diff = Xc - self.means_[c]
            cov = diff.T @ diff / (len(Xc) - 1) if len(Xc) > 1 else np.eye(d)
            cov = cov + self.reg_param * np.eye(d)
            self.covariances_.append(cov)
        return self

    def _log_posterior(self, X):
        check_is_fitted(self, "means_")
        X = check_array(X)
        k = len(self.classes_)
        ll = np.empty((len(X), k))
        for c in range(k):
            cov = self.covariances_[c]
            L = np.linalg.cholesky(cov)
            diff = X - self.means_[c]
            sol = np.linalg.solve(L, diff.T)
            maha = (sol ** 2).sum(axis=0)
            logdet = 2 * np.log(np.diag(L)).sum()
            ll[:, c] = -0.5 * (maha + logdet) + np.log(self.priors_[c])
        return ll

    def predict(self, X):
        return self.classes_[np.argmax(self._log_posterior(X), axis=1)]

    def predict_proba(self, X):
        lp = self._log_posterior(X)
        return np.exp(lp - logsumexp(lp, axis=1, keepdims=True))


from ._rda import RegularizedDiscriminantAnalysis  # noqa: E402

__all__ = ["LinearDiscriminantAnalysis", "QuadraticDiscriminantAnalysis",
           "RegularizedDiscriminantAnalysis", "StreamingLinearDiscriminantAnalysis"]
