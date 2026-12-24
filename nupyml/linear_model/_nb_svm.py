"""NB-SVM: a linear SVM on features scaled by naive Bayes log-count ratios."""
import numpy as np
import scipy.optimize
import scipy.sparse as sp

from ..base import BaseEstimator, ClassifierMixin, check_is_fitted
from ..preprocessing import LabelEncoder
from ..utils import _check_not_nan, check_X_y, check_array


class NBSVMClassifier(BaseEstimator, ClassifierMixin):
    """Linear SVM with naive Bayes features (Wang and Manning, 2012).

    "Baselines and Bigrams: Simple, Good Sentiment and Topic Classification".
    Each count feature is multiplied by the log ratio of its smoothed share in
    the class and outside the class. A linear SVM with the squared hinge loss is
    fitted on the result, and its weights are pulled towards their mean
    magnitude. Use it as a strong baseline for text with few or short
    examples. ``X`` holds non-negative counts or weights, dense or CSR.

    Parameters
    ----------
    C : weight of the loss against ``0.5 * ||w||^2`` (the LIBLINEAR form).
    beta : 0 keeps only the mean magnitude of the weights (naive Bayes like),
        1 keeps the SVM weights.
    alpha : smoothing count of the ratio.
    binarize : use presence (``X > 0``) instead of the counts, as in the paper.

    The paper treats two classes. More classes are fitted one against the rest.
    The intercept is not penalised.
    """

    _estimator_tags = {"requires_positive_X": True}

    def __init__(self, C=1.0, beta=0.25, alpha=1.0, binarize=True,
                 fit_intercept=True, max_iter=1000, tol=1e-6):
        self.C = C
        self.beta = beta
        self.alpha = alpha
        self.binarize = binarize
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol

    def _features(self, X):
        data = X.data if sp.issparse(X) else X
        if (data < 0).any():
            raise ValueError("NBSVMClassifier requires non-negative features")
        if not self.binarize:
            return X
        if sp.issparse(X):
            X = X.copy()
            X.sum_duplicates()
            X.data = (X.data > 0).astype(np.float64)
            return X
        return (X > 0).astype(np.float64)

    def fit(self, X, y):
        _check_not_nan(self)
        if not (0 < self.C < np.inf and 0 < self.alpha < np.inf and self.max_iter >= 1):
            raise ValueError("C and alpha must be finite and above 0, and max_iter at least 1")
        X, y = check_X_y(X, y, accept_sparse=True)
        X = self._features(X)
        le = LabelEncoder().fit(y)
        self.classes_ = le.classes_
        k = len(self.classes_)
        if k < 2:
            raise ValueError("NBSVMClassifier needs at least two classes")
        y_idx = le.transform(y)
        total = np.asarray(X.sum(axis=0)).ravel()
        n_out = 1 if k == 2 else k
        d = X.shape[1]
        self.ratio_ = np.empty((n_out, d))
        self.coef_ = np.empty((n_out, d))
        self.intercept_ = np.empty(n_out)
        for row, c in enumerate([1] if k == 2 else range(k)):
            inside = y_idx == c
            p = self.alpha + np.asarray(X[inside].sum(axis=0)).ravel()
            q = self.alpha + total - (p - self.alpha)
            r = np.log(p / p.sum()) - np.log(q / q.sum())
            scaled = X @ sp.diags_array(r) if sp.issparse(X) else X * r
            w, b = self._fit_svm(scaled, np.where(inside, 1.0, -1.0))
            self.ratio_[row] = r
            self.coef_[row] = (1 - self.beta) * np.abs(w).mean() + self.beta * w
            self.intercept_[row] = b
        return self

    def _fit_svm(self, X, t):
        """Minimise ``0.5 w'w + C sum max(0, 1 - t (Xw + b))^2``."""
        d = X.shape[1]

        def loss_grad(theta):
            w = theta[:d]
            b = theta[d] if self.fit_intercept else 0.0
            slack = np.maximum(0.0, 1.0 - t * (X @ w + b))
            g = -2.0 * self.C * t * slack
            grad = w + X.T @ g
            if self.fit_intercept:
                grad = np.append(grad, g.sum())
            return 0.5 * w @ w + self.C * slack @ slack, grad

        res = scipy.optimize.minimize(
            loss_grad, np.zeros(d + self.fit_intercept), jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "gtol": self.tol, "ftol": 1e-15})
        return res.x[:d], res.x[d] if self.fit_intercept else 0.0

    def decision_function(self, X):
        """``x' (ratio_ * coef_) + intercept_`` on the features of ``fit``."""
        check_is_fitted(self, "coef_")
        X = self._features(check_array(X, accept_sparse=True))
        scores = np.asarray(X @ (self.ratio_ * self.coef_).T) + self.intercept_
        return scores.ravel() if scores.shape[1] == 1 else scores

    def predict(self, X):
        scores = self.decision_function(X)
        if scores.ndim == 1:
            return self.classes_[(scores > 0).astype(int)]
        return self.classes_[np.argmax(scores, axis=1)]
