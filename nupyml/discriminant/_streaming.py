"""Linear discriminant analysis that learns from a stream and accepts new classes."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp

from ..base import BaseEstimator, ClassifierMixin, check_is_fitted
from ..utils import check_X_y, check_array


class StreamingLinearDiscriminantAnalysis(BaseEstimator, ClassifierMixin):
    """Streaming LDA: one mean per class and one shared covariance.

    Hayes and Kanan, 2020, "Lifelong Machine Learning with Deep Streaming
    Linear Discriminant Analysis" (CVPR workshops, arXiv:1909.01520). The
    update of the within-class scatter for one sample is equations 7 to 9 of
    Pang, Ozawa and Kasabov, 2005, "Incremental Linear Discriminant Analysis
    for Classification of Data Streams", the source that Hayes and Kanan give
    for streaming LDA.

    ``partial_fit`` adds samples, and a label that the model has not seen adds
    a class. No sample is stored and no earlier sample is read again, so use it
    to teach a device a new intent or sound with no training run. The inputs
    are feature vectors, for example the output of a fixed encoder. After each
    call the model equals :class:`LinearDiscriminantAnalysis` fitted on all
    samples seen, apart from rounding.

    Parameters
    ----------
    reg : float
        Added to the diagonal of the covariance.

    Attributes
    ----------
    classes_, class_count_, priors_, means_, covariance_ : ndarray
    coef_, intercept_ : ndarray
        The linear scores about the mean of all samples, as in
        :class:`LinearDiscriminantAnalysis`: ``coef_`` is
        ``(means_ - mean) @ inverse(covariance_)``. They are solved at the
        first use after an update.

    Differences from the paper: the pooled within-class scatter is exact (the
    paper weights an update by the count of all samples, not of the class),
    the covariance divides by ``n - n_classes``, ``reg`` is added where the
    paper mixes ``(1 - eps) * cov + eps * I``, the scores include the log class
    priors, and there is no base initialisation and no frozen covariance.
    """

    def __init__(self, reg=1e-6):
        self.reg = reg

    def fit(self, X, y):
        """Forget all samples, then learn these."""
        X, y = self._check(X, y)
        self._reset(X.shape[1], y)
        return self._update(X, y)

    def partial_fit(self, X, y):
        """Add samples. A single sample is a batch of one row."""
        X, y = self._check(X, y)
        if not hasattr(self, "classes_"):
            self._reset(X.shape[1], y)
        elif X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, "
                             f"the model has {self.n_features_in_}")
        elif isinstance(y.tolist()[0], str) != isinstance(self.classes_.tolist()[0], str):
            raise ValueError("y mixes text labels and number labels")
        return self._update(X, y)

    def _check(self, X, y):
        if not self.reg >= 0:
            raise ValueError(f"reg must be >= 0, got {self.reg}")
        X, y = check_X_y(X, y)
        if len(X) == 0:
            raise ValueError("X has no samples")
        if y.dtype.kind == "f" and not np.isfinite(y).all():
            raise ValueError("y contains NaN or infinity")
        return X, y

    def _reset(self, n_features, y):
        self.n_features_in_ = n_features
        self.classes_ = y[:0]
        self.class_count_ = np.zeros(0)
        self.means_ = np.zeros((0, n_features))
        self._scatter = np.zeros((n_features, n_features))

    def _update(self, X, y):
        classes = np.union1d(self.classes_, y)
        old = np.searchsorted(classes, self.classes_)
        counts = np.zeros(len(classes))
        counts[old] = self.class_count_
        means = np.zeros((len(classes), self.n_features_in_))
        means[old] = self.means_
        y_idx = np.searchsorted(classes, y)
        for c in np.unique(y_idx):
            batch = X[y_idx == c]
            m = len(batch)
            # about the first row: the mean of equal values is that value
            batch_mean = batch[0] + (batch - batch[0]).mean(axis=0)
            centred = batch - batch_mean
            delta = batch_mean - means[c]
            total = counts[c] + m
            # Merge of two sets (Chan, Golub and LeVeque, 1979); for m = 1 it
            # is Welford's update.
            self._scatter += centred.T @ centred \
                + counts[c] * m / total * np.outer(delta, delta)
            means[c] += m / total * delta
            counts[c] = total
        self.classes_, self.class_count_, self.means_ = classes, counts, means
        n = counts.sum()
        self.priors_ = counts / n
        self.covariance_ = self._scatter / max(n - len(classes), 1) \
            + self.reg * np.eye(self.n_features_in_)
        self._linear = None
        return self

    def _solve(self):
        if self._linear is None:
            try:
                factor = cho_factor(self.covariance_)
            except np.linalg.LinAlgError:
                raise ValueError("the covariance is singular; set reg > 0") from None
            # Solve about the mean: means far from 0 would cost the digits of
            # the scores. The mean is taken from the first class mean, so that
            # a column with equal class means stays equal to them.
            mean = self.means_[0] + self.priors_ @ (self.means_ - self.means_[0])
            centred = self.means_ - mean
            coef = cho_solve(factor, centred.T).T
            intercept = -0.5 * np.einsum("cd,cd->c", coef, centred) \
                + np.log(self.priors_) - coef @ mean
            self._linear = coef, intercept
        return self._linear

    @property
    def coef_(self):
        return self._solve()[0]

    @property
    def intercept_(self):
        return self._solve()[1]

    def decision_function(self, X):
        """Score of each sample for each class, also with two classes."""
        check_is_fitted(self, "classes_")
        X = check_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, "
                             f"the model has {self.n_features_in_}")
        coef, intercept = self._solve()
        return X @ coef.T + intercept

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_proba(self, X):
        scores = self.decision_function(X)
        return np.exp(scores - logsumexp(scores, axis=1, keepdims=True))


__all__ = ["StreamingLinearDiscriminantAnalysis"]
