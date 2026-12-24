"""Rejection of unknown or doubtful input.

All rejectors have one shape. ``fit`` learns from known data.
``score_samples`` returns a number that is higher when the input is more
trustworthy. ``predict`` returns 1 (accept) where the score is at least
``threshold_``, and -1 (reject) elsewhere. A rejector that wraps a classifier
keeps it in ``estimator_``; the label comes from that classifier.

The rejectors with ``reject_fraction`` set the threshold so that this share of
the data of ``fit`` is rejected. Training scores are optimistic, so call
``calibrate`` with known data that ``fit`` did not see when there is some.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import beta

from ..base import BaseEstimator, check_is_fitted, clone
from ..linear_model import LogisticRegression
from ..utils import _check_count, check_array, check_X_y, check_random_state


class _Rejector(BaseEstimator):
    def predict(self, X):
        scores = self.score_samples(X)
        return np.where(scores >= self.threshold_, 1, -1)


class _QuantileRejector(_Rejector):
    def calibrate(self, X):
        """Set ``threshold_`` from the scores of known data."""
        # "lower": a score can be infinite, and interpolation would give nan
        self.threshold_ = np.quantile(self.score_samples(X), self.reject_fraction,
                                      method="lower")
        return self


def _fit_classifier(estimator, X, y):
    estimator = LogisticRegression() if estimator is None else clone(estimator)
    return estimator.fit(X, y)


class ChowRejector(_Rejector):
    """Chow's reject option: refuse when the best class is not probable enough.

    A higher ``score_samples`` means more trustworthy; ``predict`` gives 1 to
    accept and -1 to refuse.

    Chow (1970), "On optimum recognition error and reject tradeoff". An error
    costs 1, a correct answer 0 and a refusal ``reject_cost``. The rule with the
    lowest expected cost accepts when the largest posterior is at least
    ``1 - reject_cost``. It is optimal only when the probabilities of
    ``estimator`` are the true posteriors, so calibrate them first. With ``K``
    classes a ``reject_cost`` of ``1 - 1/K`` or more never refuses.

    ``estimator`` needs ``predict_proba``; None means logistic regression.
    """

    def __init__(self, estimator=None, reject_cost=0.2):
        self.estimator = estimator
        self.reject_cost = reject_cost

    def fit(self, X, y):
        if not 0 <= self.reject_cost <= 1:
            raise ValueError("reject_cost must be in [0, 1]")
        self.estimator_ = _fit_classifier(self.estimator, X, y)
        self.classes_ = self.estimator_.classes_
        # equal probabilities can sum to a rounding error below 1 - 1/K
        self.threshold_ = 1.0 - self.reject_cost - 1e-12
        return self

    def score_samples(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X).max(axis=1)


class MaxSoftmaxRejector(_QuantileRejector):
    """Maximum softmax probability as the confidence score.

    A higher ``score_samples`` means more trustworthy; ``predict`` gives 1 to
    accept and -1 to refuse.

    Hendrycks and Gimpel (2017), "A Baseline for Detecting Misclassified and
    Out-of-Distribution Examples in Neural Networks". The score is the largest
    class probability of ``estimator``. It is the baseline that other scores
    must beat. A classifier can be very sure far from its training data.

    ``estimator`` needs ``predict_proba``; None means logistic regression.
    """

    def __init__(self, estimator=None, reject_fraction=0.05):
        self.estimator = estimator
        self.reject_fraction = reject_fraction

    def fit(self, X, y):
        self.estimator_ = _fit_classifier(self.estimator, X, y)
        self.classes_ = self.estimator_.classes_
        return self.calibrate(X)

    def score_samples(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X).max(axis=1)


class MahalanobisRejector(_QuantileRejector):
    """Distance to the nearest class mean under one shared covariance.

    A higher ``score_samples`` means more trustworthy; ``predict`` gives 1 to
    accept and -1 to refuse.

    Lee, Lee, Lee and Shin (2018), "A Simple Unified Framework for Detecting
    Out-of-Distribution Samples and Adversarial Attacks". The score is the
    negative squared Mahalanobis distance to the closest class mean. Use it on
    the features of a trained model, or on any features that are roughly
    Gaussian for each class. The input perturbation and the mix of several
    network layers of the paper are not included.

    ``reg`` times the mean variance is added to the diagonal of the covariance,
    so the unit of the data does not change the answer. A training sample helps
    to make its own class mean, so ``fit`` sets the threshold from the score of
    each sample under the model without that sample.
    """

    def __init__(self, reject_fraction=0.05, reg=1e-6):
        self.reject_fraction = reject_fraction
        self.reg = reg

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.means_ = np.array([X[y_idx == c].mean(axis=0)
                                for c in range(len(self.classes_))])
        centred = X - self.means_[y_idx]
        self.covariance_ = centred.T @ centred / len(X)
        scale = np.trace(self.covariance_) / X.shape[1]
        self.covariance_ += self.reg * (scale or 1.0) * np.eye(X.shape[1])
        self.precision_ = np.linalg.inv(self.covariance_)
        self.threshold_ = np.quantile(self._left_out_scores(centred, X, y_idx),
                                      self.reject_fraction, method="lower")
        return self

    def _left_out_scores(self, centred, X, y_idx):
        """Score of each training sample under the model without that sample."""
        n = len(X)
        size = np.bincount(y_idx)[y_idx]
        with np.errstate(divide="ignore", invalid="ignore"):
            grow = np.where(size > 1, size / (size - 1.0), 0.0)
        weight = grow / n
        solved = centred @ self.precision_
        # zero only when the sample alone spans a direction
        left = np.maximum(1.0 - weight * np.einsum("ij,ij->i", solved, centred),
                          np.finfo(float).eps)
        distance = np.empty((n, len(self.means_)))
        for c, mean in enumerate(self.means_):
            own = y_idx == c
            diff = np.where(own[:, None], grow[:, None] * centred, X - mean)
            along = np.einsum("ij,ij->i", diff, solved)
            distance[:, c] = (np.einsum("ij,ij->i", diff @ self.precision_, diff)
                              + weight * along ** 2 / left)
            distance[own & (size == 1), c] = np.inf
        # the covariance without one sample divides by n - 1
        return -distance.min(axis=1) * (n - 1) / n

    def score_samples(self, X):
        check_is_fitted(self, "means_")
        X = check_array(X)
        distance = np.empty((len(X), len(self.means_)))
        for c, mean in enumerate(self.means_):
            diff = X - mean
            distance[:, c] = np.einsum("ij,ij->i", diff @ self.precision_, diff)
        return -distance.min(axis=1)


class DeepKNNRejector(_QuantileRejector):
    """Distance to the k-th nearest known sample in feature space.

    A higher ``score_samples`` means more trustworthy; ``predict`` gives 1 to
    accept and -1 to refuse.

    Sun, Ming, Zhu and Li (2022), "Out-of-Distribution Detection with Deep
    Nearest Neighbors". The features are scaled to unit length, and the score is
    the negative distance to the ``n_neighbors``-th nearest training feature. It
    assumes no shape for the classes. ``X`` holds the features, for example the
    last hidden layer of a network. The paper uses 50 neighbours for CIFAR and
    1000 for ImageNet; the default of 5 is for small data.

    ``fit`` sets the threshold from the training data, each sample without
    itself. The paper uses held-out data: use ``calibrate`` for that.
    """

    def __init__(self, n_neighbors=5, reject_fraction=0.05, normalize=True):
        self.n_neighbors = n_neighbors
        self.reject_fraction = reject_fraction
        self.normalize = normalize

    def _features(self, X):
        X = check_array(X)
        if not self.normalize:
            return X
        norm = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.where(norm > 0, norm, 1.0)

    def fit(self, X, y=None):
        _check_count(self.n_neighbors, "n_neighbors")
        X = self._features(X)
        if len(X) <= self.n_neighbors:
            raise ValueError(f"DeepKNNRejector needs more samples than n_neighbors = "
                             f"{self.n_neighbors}, got {len(X)}")
        self.tree_data_ = X
        distance, _ = cKDTree(X).query(X, k=[self.n_neighbors + 1])
        self.threshold_ = np.quantile(-distance[:, 0], self.reject_fraction)
        return self

    def score_samples(self, X):
        _check_count(self.n_neighbors, "n_neighbors")
        check_is_fitted(self, "tree_data_")
        distance, _ = cKDTree(self.tree_data_).query(self._features(X),
                                                     k=[self.n_neighbors])
        return -distance[:, 0]


class TrustScoreRejector(_QuantileRejector):
    """Trust score: is the predicted class also the nearest one?

    A higher ``score_samples`` means more trustworthy; ``predict`` gives 1 to
    accept and -1 to refuse.

    Jiang, Kim, Guan and Gupta (2018), "To Trust Or Not To Trust A Classifier".
    For each class, the ``alpha`` share of samples in the thinnest regions (the
    largest distance to the ``n_neighbors``-th neighbour in the class) is
    removed. The score is the distance to the nearest other class divided by the
    distance to the class that ``estimator`` predicts. A score below 1 means
    that another class is closer than the predicted one. As in the authors' code
    (github.com/google/TrustScore), 1e-12 is added to the distance below the
    line, so a row that lies on a training row has a large score and not an
    infinite one. A row on training rows of both classes scores 1. The constant
    makes the score depend on the scale of the data below about 1e-10.

    ``fit`` sets the threshold from the training data, each sample without
    itself.

    ``estimator`` None means logistic regression.
    """

    def __init__(self, estimator=None, n_neighbors=10, alpha=0.0,
                 reject_fraction=0.05):
        self.estimator = estimator
        self.n_neighbors = n_neighbors
        self.alpha = alpha
        self.reject_fraction = reject_fraction

    def fit(self, X, y):
        _check_count(self.n_neighbors, "n_neighbors")
        X, y = check_X_y(X, y)
        if not 0 <= self.alpha < 1:
            raise ValueError("alpha must be in [0, 1)")
        self.estimator_ = _fit_classifier(self.estimator, X, y)
        self.classes_ = self.estimator_.classes_
        if len(self.classes_) < 2:
            raise ValueError("TrustScoreRejector needs at least two classes")
        self.class_sets_ = []
        distance = np.empty((len(X), len(self.classes_)))
        for j, c in enumerate(self.classes_):
            members = X[y == c]
            k = min(self.n_neighbors, len(members))
            radius = cKDTree(members).query(members, k=[k])[0][:, 0]
            limit = np.sort(radius)[len(members) - 1 - int(self.alpha * len(members))]
            self.class_sets_.append(members[radius <= limit])
            near = cKDTree(self.class_sets_[-1]).query(X, k=[1, 2])[0]
            itself = y == c
            itself[itself] = radius <= limit
            distance[:, j] = np.where(itself, near[:, 1], near[:, 0])
        self.threshold_ = np.quantile(self._ratio(X, distance), self.reject_fraction,
                                      method="lower")
        return self

    def score_samples(self, X):
        check_is_fitted(self, "class_sets_")
        X = check_array(X)
        return self._ratio(X, np.column_stack(
            [cKDTree(s).query(X)[0] for s in self.class_sets_]))

    def _ratio(self, X, distance):
        rows = np.arange(len(X))
        predicted = np.searchsorted(self.classes_, self.estimator_.predict(X))
        own = distance[rows, predicted]
        distance[rows, predicted] = np.inf
        other = distance.min(axis=1)
        # the constant of the authors' code keeps a row at distance 0 finite
        score = other / (own + 1e-12)
        score[(own == 0) & (other == 0)] = 1.0
        return score


def binomial_risk_bound(errors, n, delta):
    """Upper bound on an error rate after ``errors`` errors in ``n`` trials.

    The ``b`` with ``P(Binomial(n, b) <= errors) = delta``: the true rate is
    above ``b`` with probability at most ``delta``.
    """
    if errors >= n:
        return 1.0
    return float(beta.ppf(1.0 - delta, errors + 1, n - errors))


def selective_threshold(confidence, correct, risk, delta=0.001):
    """Confidence limit with a bound on the error rate of the accepted input.

    Geifman and El-Yaniv (2017), "Selective Classification for Deep Neural
    Networks", algorithm SGR. ``confidence`` and ``correct`` come from a
    labelled sample that the classifier did not train on. A binary search tries
    limits among the confidence values and bounds the error rate of each with
    ``binomial_risk_bound``. With probability at least ``1 - delta`` over the
    sample, the error rate on new input with ``confidence >= threshold`` is at
    most ``bound``, and ``bound`` is below ``risk``.

    Returns ``(threshold, bound)``. When no tried limit reaches ``risk``, the
    threshold is infinite (refuse all) and the bound is 0. The paper returns the
    last tried limit; this returns the lowest tried limit that passed.
    """
    confidence = np.asarray(confidence, dtype=np.float64)
    wrong = ~np.asarray(correct, dtype=bool)
    m = len(confidence)
    if m == 0 or len(wrong) != m:
        raise ValueError("confidence and correct must have one same, non-zero length")
    ordered = np.sort(confidence)
    steps = max(1, int(np.ceil(np.log2(m))))
    low, high = 1, m
    best = (np.inf, 0.0)
    for _ in range(steps):
        z = (low + high + 1) // 2
        limit = ordered[z - 1]
        accepted = confidence >= limit
        bound = binomial_risk_bound(wrong[accepted].sum(), accepted.sum(), delta / steps)
        if bound < risk:
            high = z
            if limit < best[0]:
                best = (float(limit), bound)
        else:
            low = z
    return best


class SelectiveRejector(_Rejector):
    """Refuse enough input to keep the error rate under ``risk``, with a proof.

    A higher ``score_samples`` means more trustworthy; ``predict`` gives 1 to
    accept and -1 to refuse.

    Geifman and El-Yaniv (2017). ``fit`` trains ``estimator`` on a part of the
    data and calls ``selective_threshold`` on the rest, with the largest class
    probability as the confidence. The guarantee holds for new input from the
    same distribution, not for unknown input. A small ``risk`` or ``delta``
    needs a large calibration part, or else all input is refused.

    ``estimator`` needs ``predict_proba``; None means logistic regression.
    """

    def __init__(self, estimator=None, risk=0.05, delta=0.001,
                 calibration_fraction=0.5, random_state=None):
        self.estimator = estimator
        self.risk = risk
        self.delta = delta
        self.calibration_fraction = calibration_fraction
        self.random_state = random_state

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        order = check_random_state(self.random_state).permutation(len(y))
        n_cal = int(round(self.calibration_fraction * len(y)))
        if not 0 < n_cal < len(y):
            raise ValueError("calibration_fraction leaves no data for one part")
        held, rest = order[:n_cal], order[n_cal:]
        self.estimator_ = _fit_classifier(self.estimator, X[rest], y[rest])
        self.classes_ = self.estimator_.classes_
        correct = self.estimator_.predict(X[held]) == y[held]
        self.threshold_, self.risk_bound_ = selective_threshold(
            self.score_samples(X[held]), correct, self.risk, self.delta)
        return self

    def score_samples(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X).max(axis=1)
