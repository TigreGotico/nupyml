"""Rejection of unknown input: closed forms, brute force and counted bounds."""
import numpy as np
import pytest
from scipy.spatial.distance import cdist
from scipy.stats import binom, multivariate_normal

from nupyml.anomaly import (ChowRejector, DeepKNNRejector, MahalanobisRejector,
                            MaxSoftmaxRejector, SelectiveRejector,
                            TrustScoreRejector, binomial_risk_bound,
                            selective_threshold)
from nupyml.base import BaseEstimator, ClassifierMixin
from nupyml.utils.estimator_checks import check_estimator


class Posterior(BaseEstimator, ClassifierMixin):
    """X is the posterior itself, so every probability is known."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        return np.asarray(X, float)

    def predict(self, X):
        return self.classes_[np.argmax(X, axis=1)]


class FirstColumn(Posterior):
    def predict(self, X):
        return self.classes_[np.zeros(len(X), int)]


def _blobs(seed=0, n=60):
    rng = np.random.RandomState(seed)
    y = np.repeat(["a", "b", "c"], n)
    centres = np.array([[0, 0], [6, 0], [0, 6]], float)
    X = centres[np.repeat(np.arange(3), n)] + rng.normal(size=(3 * n, 2))
    return X, y


def test_chow_refuses_below_one_minus_cost():
    P = np.array([[0.9, 0.1], [0.75, 0.25], [0.5, 0.5], [0.2, 0.8], [0.76, 0.24]])
    model = ChowRejector(Posterior(), reject_cost=0.25).fit(P, [-1, 1, -1, 1, 1])
    assert model.predict(P).tolist() == [1, 1, -1, 1, 1]
    # the rule has the lowest expected cost of all limits
    top = P.max(axis=1)
    cost = [np.where(top >= t, 1 - top, 0.25).sum() for t in np.linspace(0, 1.01, 102)]
    chosen = np.where(model.predict(P) == 1, 1 - top, 0.25).sum()
    np.testing.assert_allclose(chosen, min(cost))
    with pytest.raises(ValueError):
        ChowRejector(reject_cost=1.5).fit(P, [0, 1, 0, 1, 0])


def test_max_softmax_score_and_quantile():
    p = np.linspace(0.5, 1.0, 101)
    P = np.column_stack([p, 1 - p])
    y = np.arange(101) % 2
    model = MaxSoftmaxRejector(Posterior(), reject_fraction=0.1).fit(P, y)
    np.testing.assert_allclose(model.score_samples(P), p)
    np.testing.assert_allclose(model.threshold_, 0.55)
    assert (model.predict(P) == -1).sum() == 10
    model.calibrate(P[50:])
    np.testing.assert_allclose(model.threshold_, 0.775)


def test_mahalanobis_two_gaussians_closed_form():
    X, y = _blobs()
    model = MahalanobisRejector(reg=0.0).fit(X, y)
    means = [X[y == c].mean(0) for c in "abc"]
    pooled = sum((X[y == c] - m).T @ (X[y == c] - m)
                 for c, m in zip("abc", means)) / len(X)
    Q = np.array([[1.0, 1.0], [3.0, 3.0], [20.0, -7.0]])
    # squared distance from the log density of a Gaussian
    want = np.max([2 * (multivariate_normal(m, pooled).logpdf(Q)
                        - multivariate_normal(m, pooled).logpdf(m))
                   for m in means], axis=0)
    np.testing.assert_allclose(model.score_samples(Q), want)
    assert model.predict([[6.0, 0.0], [20.0, -7.0]]).tolist() == [1, -1]


def test_deep_knn_by_brute_force():
    X, y = _blobs(1)
    Q = np.array([[5.0, 0.5], [-4.0, -4.0]])
    unit = X / np.linalg.norm(X, axis=1, keepdims=True)
    model = DeepKNNRejector(n_neighbors=4).fit(X)
    want = -np.sort(cdist(Q / np.linalg.norm(Q, axis=1, keepdims=True), unit))[:, 3]
    np.testing.assert_allclose(model.score_samples(Q), want)
    loo = -np.sort(cdist(unit, unit))[:, 4]   # column 0 is the sample itself
    np.testing.assert_allclose(model.threshold_, np.quantile(loo, 0.05))
    raw = DeepKNNRejector(n_neighbors=4, normalize=False).fit(X)
    np.testing.assert_allclose(raw.score_samples(Q), -np.sort(cdist(Q, X))[:, 3])
    with pytest.raises(ValueError):
        DeepKNNRejector(n_neighbors=5).fit(X[:5])


def test_trust_score_on_a_line():
    X = np.array([[0.0], [1.0], [2.0], [10.0], [11.0], [12.0], [100.0]])
    y = np.array(["lo"] * 3 + ["hi"] * 4)
    model = TrustScoreRejector(FirstColumn(), n_neighbors=2).fit(X, y)
    # FirstColumn always says "hi", the first class in sorted order
    np.testing.assert_allclose(model.score_samples([[4.0], [8.0]]),
                               [2.0 / 6.0, 6.0 / 2.0])
    assert model.score_samples([[11.0]])[0] == np.inf
    # alpha removes the point in the thinnest region: 100 has radius 88
    trimmed = TrustScoreRejector(FirstColumn(), n_neighbors=2, alpha=0.25).fit(X, y)
    assert sorted(trimmed.class_sets_[0].ravel()) == [10.0, 11.0, 12.0]
    np.testing.assert_allclose(model.score_samples([[60.0]]), [58.0 / 40.0])
    np.testing.assert_allclose(trimmed.score_samples([[60.0]]), [58.0 / 48.0])


@pytest.mark.parametrize("errors, n", [(0, 20), (3, 40), (17, 18)])
def test_binomial_bound_solves_the_tail_equation(errors, n):
    b = binomial_risk_bound(errors, n, 0.05)
    np.testing.assert_allclose(binom.cdf(errors, n, b), 0.05)
    assert binomial_risk_bound(n, n, 0.05) == 1.0


def test_selective_bound_holds_over_many_samples():
    # confidence is uniform and equals P(correct), so the true error rate of
    # "confidence >= t" is (1 - t) / 2
    rng = np.random.RandomState(0)
    delta, risk, trials = 0.2, 0.2, 600
    broken, coverage = 0, []
    for _ in range(trials):
        conf = rng.uniform(size=400)
        t, bound = selective_threshold(conf, rng.uniform(size=400) < conf, risk, delta)
        if np.isfinite(t):
            assert bound < risk
            broken += (1 - t) / 2 > bound
            coverage.append(1 - t)
    assert broken / trials <= delta
    assert len(coverage) > 0.8 * trials and np.mean(coverage) > 0.2


def test_selective_edge_cases():
    t, bound = selective_threshold([0.9] * 50, [False] * 50, 0.1)
    assert t == np.inf and bound == 0.0
    t, bound = selective_threshold([0.7] * 200, [True] * 200, 0.1, 0.05)
    assert t == 0.7 and bound < 0.1
    with pytest.raises(ValueError):
        selective_threshold([], [], 0.1)


def test_selective_rejector_and_unknown_input():
    X, y = _blobs(2, n=200)
    model = SelectiveRejector(risk=0.1, delta=0.05, random_state=0).fit(X, y)
    accept = model.predict(X) == 1
    assert model.risk_bound_ < 0.1 and accept.mean() > 0.8
    assert (model.estimator_.predict(X[accept]) != y[accept]).mean() < 0.1
    with pytest.raises(ValueError):
        SelectiveRejector(calibration_fraction=1.0).fit(X, y)


@pytest.mark.parametrize("cls", [ChowRejector, MaxSoftmaxRejector, MahalanobisRejector,
                                 DeepKNNRejector, TrustScoreRejector, SelectiveRejector])
def test_check_estimator(cls):
    check_estimator(cls())
