"""WSABIE: a joint embedding of inputs and labels, trained with the WARP loss."""
import numpy as np

from ..base import BaseEstimator, ClassifierMixin, check_is_fitted
from ..preprocessing import LabelEncoder
from ..utils import check_X_y, check_array, check_random_state
from .ranking_losses import _harmonic, _sample_violator


class WSABIEClassifier(BaseEstimator, ClassifierMixin):
    """Classify among many labels by a dot product in a shared small space.

    The score of label ``y`` for input ``x`` is ``W[y] @ V @ x``. Training is
    stochastic gradient descent on the WARP loss (see :class:`WARPLoss`), one
    sample at a time, which puts the right label near the top. After each step
    the label vectors and the feature vectors (columns of ``V``) are shrunk to a
    norm of at most ``max_norm``. There is no intercept, and each sample has one
    label; add a constant feature when the classes do not surround the origin.
    Scale the features first (for example to unit variance): the fit depends on
    their scale.

    Weston, J., Bengio, S. and Usunier, N. (2011), "WSABIE: scaling up to large
    vocabulary image annotation".
    """

    def __init__(self, n_components=32, margin=1.0, learning_rate=0.01, max_norm=10.0,
                 max_iter=50, random_state=None):
        self.n_components = n_components
        self.margin = margin
        self.learning_rate = learning_rate
        self.max_norm = max_norm
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        rng = check_random_state(self.random_state)
        encoder = LabelEncoder().fit(y)
        self.classes_ = encoder.classes_
        y = encoder.transform(y)
        n_labels = len(self.classes_)
        d = self.n_components
        V = rng.normal(0, 1 / np.sqrt(d), size=(d, X.shape[1]))
        W = rng.normal(0, 1 / np.sqrt(d), size=(n_labels, d))
        self._shrink(V, 0)
        self._shrink(W, 1)
        labels = np.arange(n_labels)
        harmonic = _harmonic(n_labels)
        for _ in range(self.max_iter if n_labels > 1 else 0):
            for i in rng.permutation(len(X)):
                x, positive = X[i], y[i]
                embedded = V @ x
                wrong = labels[labels != positive]
                negative, draws = _sample_violator(W @ embedded, positive, wrong,
                                                   self.margin, rng)
                if negative is None:
                    continue
                step = self.learning_rate * harmonic[len(wrong) // draws]
                difference = W[positive] - W[negative]
                W[positive] += step * embedded
                W[negative] -= step * embedded
                V += step * np.outer(difference, x)
                self._shrink(V, 0)
                self._shrink(W, 1)
        self.label_embeddings_ = W
        self.projection_ = V
        self.n_features_in_ = X.shape[1]
        return self

    def _shrink(self, matrix, axis):
        norms = np.sqrt((matrix ** 2).sum(axis=axis, keepdims=True))
        matrix *= np.minimum(1.0, self.max_norm / np.maximum(norms, 1e-12))

    def decision_function(self, X):
        """``(n_samples, n_classes)``; for two classes, the score of the second minus the first."""
        check_is_fitted(self, "projection_")
        X = check_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, fit saw {self.n_features_in_}")
        scores = X @ self.projection_.T @ self.label_embeddings_.T
        return scores[:, 1] - scores[:, 0] if len(self.classes_) == 2 else scores

    def predict(self, X):
        scores = self.decision_function(X)
        if scores.ndim == 1:
            return self.classes_[(scores > 0).astype(int)]
        return self.classes_[scores.argmax(axis=1)]


__all__ = ["WSABIEClassifier"]
