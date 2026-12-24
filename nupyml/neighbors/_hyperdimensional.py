"""Hyperdimensional computing: classify with long random vectors."""
import numpy as np

from ..base import BaseEstimator, ClassifierMixin, check_is_fitted
from ..preprocessing import LabelEncoder
from ..utils import check_X_y, check_array, check_random_state

_BATCH = 256


class HyperdimensionalClassifier(BaseEstimator, ClassifierMixin):
    """Sum long random vectors into one vector per class (Rahimi et al., 2016).

    Each feature has a random vector of +1 and -1 (its name). Each of the
    ``n_levels`` values that a feature can take has a level vector. A row is the
    sum over the features of the product name times level. A class is the sum of
    its rows. A row gets the class with the largest cosine similarity.

    Use it for a very small classifier of sensor or sound features: training is
    one pass of integer additions, and a prediction is one dot product for each
    class. Stronger classifiers usually give a higher accuracy.

    The first level vector is random. Each next level flips more of the same
    random half of the components, in equal steps, so that close values have
    close vectors and the two extreme values have orthogonal vectors.

    Source: A. Rahimi, S. Benatti, P. Kanerva, L. Benini and J. M. Rabaey,
    "Hyperdimensional biosignal processing: a case study for EMG-based hand
    gesture recognition", ICRC 2016 (the spatial encoder). The vector
    operations are those of P. Kanerva, "Hyperdimensional computing",
    Cognitive Computation 1, 2009.

    Differences from the 2016 paper: each row is added to its class, while the
    paper skips a row that is already similar to the class (cosine 0.9 or
    more); each feature gets its range from the training data, while the paper
    has one fixed signal range; the temporal n-gram encoder is not included.

    Parameters
    ----------
    n_components : int, length of the random vectors.
    n_levels : int, number of evenly spaced values for each feature. A value
        goes to the nearest one. Values outside the training range are clipped,
        and a feature that is constant in training always has the first level.
    random_state : None, int or RandomState, for the random vectors.

    Attributes
    ----------
    feature_vectors_ : array (n_features, n_components) of +1 and -1.
    level_vectors_ : array (n_levels, n_components) of +1 and -1.
    class_vectors_ : integer array (n_classes, n_components).
    data_min_, data_max_ : arrays (n_features,), the training range.
    """

    def __init__(self, n_components=10000, n_levels=21, random_state=None):
        self.n_components = n_components
        self.n_levels = n_levels
        self.random_state = random_state

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        if self.n_components < 2 or self.n_levels < 2:
            raise ValueError("n_components and n_levels must be at least 2")
        with np.errstate(over="ignore"):
            span = X.max(axis=0) - X.min(axis=0)
        if not np.isfinite(span).all():
            raise ValueError("the range of a feature is above the largest float")
        le = LabelEncoder().fit(y)
        self.classes_ = le.classes_
        labels = le.transform(y)
        self.n_features_in_ = X.shape[1]
        self.data_min_ = X.min(axis=0)
        self.data_max_ = X.max(axis=0)

        rng = check_random_state(self.random_state)
        dim = self.n_components
        signs = np.array([-1, 1], dtype=np.int8)
        self.feature_vectors_ = rng.choice(signs, (X.shape[1], dim))
        first = rng.choice(signs, dim)
        order = rng.permutation(dim)[:dim // 2]
        self.level_vectors_ = np.tile(first, (self.n_levels, 1))
        for level in range(1, self.n_levels):
            n_flips = round(level * len(order) / (self.n_levels - 1))
            self.level_vectors_[level, order[:n_flips]] *= -1

        self.class_vectors_ = np.zeros((len(self.classes_), dim), dtype=np.int64)
        for start in range(0, len(X), _BATCH):
            rows = slice(start, start + _BATCH)
            np.add.at(self.class_vectors_, labels[rows], self._encode(X[rows]))
        return self

    def _encode(self, X):
        span = self.data_max_ - self.data_min_
        scaled = np.where(span > 0,
                          (X - self.data_min_) / np.where(span > 0, span, 1), 0)
        top = len(self.level_vectors_) - 1
        levels = np.floor(np.clip(scaled, 0, 1) * top + 0.5).astype(int)
        encoded = np.zeros((len(X), self.level_vectors_.shape[1]), dtype=np.int32)
        for j, name in enumerate(self.feature_vectors_):
            encoded += self.level_vectors_[levels[:, j]] * name
        return encoded

    def _check_input(self, X):
        check_is_fitted(self, "class_vectors_")
        X = check_array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, but the model was "
                             f"fitted with {self.n_features_in_}")
        return X

    def encode(self, X):
        """The integer vector of each row, shape (n_samples, n_components)."""
        return self._encode(self._check_input(X))

    def _similarities(self, X):
        X = self._check_input(X)
        classes = self.class_vectors_.astype(np.float64)
        classes /= np.maximum(np.linalg.norm(classes, axis=1, keepdims=True), 1)
        out = np.empty((len(X), len(classes)))
        for start in range(0, len(X), _BATCH):
            rows = slice(start, start + _BATCH)
            encoded = self._encode(X[rows]).astype(np.float64)
            norms = np.linalg.norm(encoded, axis=1, keepdims=True)
            out[rows] = encoded @ classes.T / np.maximum(norms, 1)
        return out

    def decision_function(self, X):
        """Cosine similarity of each row to each class vector.

        With two classes the result has one column: the similarity to the second
        class minus the similarity to the first.
        """
        sims = self._similarities(X)
        return sims[:, 1] - sims[:, 0] if sims.shape[1] == 2 else sims

    def predict(self, X):
        best = np.argmax(self._similarities(X), axis=1)
        return self.classes_[best]
