"""APS and RAPS against the definitions in their papers, and EnbPI over time.

The score of a label is ``rho + u * p + lam * max(0, rank - k_reg)`` (equation 4 of
Angelopoulos et al., 2021), where rho is the probability of the more likely labels.
Their algorithm 2 draws ``1 - u``. APS (Romano et al., 2020) is the case ``lam = 0``.
"""
import copy
import math
from fractions import Fraction

import numpy as np
import pytest

import nupyml
from nupyml.base import BaseEstimator
from nupyml.inference import APS, RAPS, EnbPI
from nupyml.linear_model import LogisticRegression
from nupyml.patterns import (apriori, eclat, fpgrowth, frequent_subgraphs, gsp,
                             prefixspan)

LAM, K_REG = 0.15, 2


class Given(BaseEstimator):
    """A classifier whose probabilities are the row itself."""

    def fit(self, X, y):
        self.classes_ = np.array(["a", "b", "c", "d", "e"])
        return self

    def predict_proba(self, X):
        return np.asarray(X)


class Zero(BaseEstimator):
    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X))


def _data(rng, n):
    X = rng.dirichlet([0.6] * 5, size=n)
    letters = np.array(list("abcde"))
    return X, letters[(rng.uniform(size=(n, 1)) > np.cumsum(X, axis=1)[:, :4]).sum(axis=1)]


def _make(cls, **kwargs):
    if cls is RAPS:
        kwargs.update(lam=LAM, k_reg=K_REG)
    return cls(Given(), 0.1, calibration_fraction=0.5, **kwargs)


def _score(cls, p, label, u):
    j = "abcde".index(label)
    more_likely = [q for q in p if q > p[j]]
    penalty = LAM * max(0, len(more_likely) + 1 - K_REG) if cls is RAPS else 0
    return sum(more_likely) + u * p[j] + penalty


@pytest.mark.parametrize("cls", [APS, RAPS])
def test_the_sets_follow_the_definition(cls):
    X, y = _data(np.random.RandomState(1), 80)
    draws = np.random.RandomState(7)
    expected = copy.deepcopy(draws)
    model = _make(cls, random_state=draws).fit(X, y)

    cal = expected.permutation(80)[:40]
    u = 1 - expected.uniform(size=40)
    scores = sorted(_score(cls, X[i], y[i], v) for i, v in zip(cal, u))
    tau = scores[math.ceil(Fraction(9, 10) * 41) - 1]
    assert model.tau_ == pytest.approx(tau, abs=1e-12)

    new = _data(np.random.RandomState(2), 300)[0]
    for _ in range(2):                   # each call has its own random numbers
        u = 1 - expected.uniform(size=300)
        assert model.predict_set(new) == [
            {c for c in "abcde" if _score(cls, p, c, v) <= tau} for p, v in zip(new, u)]


@pytest.mark.parametrize("cls", [APS, RAPS])
@pytest.mark.parametrize("n_cal", [9, 20, 100])
def test_the_coverage_is_the_rank_of_the_threshold(cls, n_cal):
    """Scores without ties cover with probability ceil((n + 1) * 0.9) / (n + 1)."""
    rng = np.random.RandomState(n_cal)
    covered = []
    for _ in range(400):
        X, y = _data(rng, 2 * n_cal)
        new, truth = _data(rng, 100)
        sets = _make(cls, random_state=rng).fit(X, y).predict_set(new)
        covered.append(np.mean([t in s for t, s in zip(truth, sets)]))
    exact = math.ceil(Fraction(9, 10) * (n_cal + 1)) / (n_cal + 1)
    assert abs(np.mean(covered) - exact) < 4 * np.std(covered) / 20


@pytest.mark.parametrize("cls", [APS, RAPS])
@pytest.mark.parametrize("randomized", [True, False])
def test_too_few_calibration_rows_give_every_class(cls, randomized):
    X, y = _data(np.random.RandomState(0), 16)
    model = _make(cls, random_state=0, randomized=randomized).fit(X, y)
    assert model.predict_set(X) == [set("abcde")] * 16


@pytest.mark.parametrize("cls", [APS, RAPS])
def test_without_random_numbers_a_set_ends_at_the_threshold(cls):
    X, y = _data(np.random.RandomState(3), 80)
    model = _make(cls, random_state=0, randomized=False).fit(X, y)
    cal = np.random.RandomState(0).permutation(80)[:40]
    tau = sorted(_score(cls, X[i], y[i], 1) for i in cal)[math.ceil(Fraction(9, 10) * 41) - 1]
    new = _data(np.random.RandomState(4), 200)[0]
    expected = []
    for p in new:
        ranked = sorted("abcde", key=lambda c: -p["abcde".index(c)])
        full = [_score(cls, p, c, 1) for c in ranked]
        expected.append(set(ranked[:next((i + 1 for i, s in enumerate(full) if s >= tau), 5)]))
    assert model.predict_set(new) == expected
    assert model.predict_set(new) == expected


def test_a_seed_repeats_the_sets_and_a_saved_model_goes_on(tmp_path):
    X, y = _data(np.random.RandomState(5), 80)
    first, second = (APS(LogisticRegression(), random_state=4).fit(X, y) for _ in range(2))
    assert first.predict_set(X) == second.predict_set(X)
    nupyml.save(first, tmp_path / "aps")
    assert nupyml.load(tmp_path / "aps").predict_set(X) == second.predict_set(X)


@pytest.mark.parametrize("cls, sizes", [(APS, [1, 1, 2, 3]), (RAPS, [1, 1, 2, 2])])
def test_a_model_saved_without_the_parameter_keeps_its_sets(cls, sizes):
    """The full sums are .6 .9 1, and with the penalties of all ranks .6 1.05 1.45."""
    X, y = _data(np.random.RandomState(6), 80)
    model = _make(cls, random_state=0).fit(X, y)
    model.__dict__ = {k: v for k, v in model.__dict__.items()
                      if k not in ("randomized", "_rng", "_penalty_per_rank")}
    if cls is RAPS:
        model.k_reg = 1
    row = np.array([[0.6, 0.3, 0.1, 0.0, 0.0]])
    found = []
    for tau in (0.5, 0.6, 0.8, 0.95):
        model.tau_ = tau
        found.append(len(model.predict_set(row)[0]))
    assert found == sizes
    if cls is RAPS:
        model.tau_ = 1.4                 # one penalty per rank gives .6 1.05 1.3 1.45
        assert len(model.predict_set(row)[0]) == 3


@pytest.mark.parametrize("n, rank", [(8, None), (9, 9), (10, 10), (20, 19), (100, 91)])
def test_enbpi_uses_the_rank_with_the_new_point(n, rank):
    y = np.random.RandomState(n).permutation(n) + 1.0
    model = EnbPI(Zero(), 0.1, n_estimators=60, random_state=0).fit(np.zeros((n, 1)), y)
    assert len(model.residuals_) == n
    low, high = model.predict_interval([[0.0]])
    expected = np.inf if rank is None else rank
    assert (low[0], high[0]) == (-expected, expected)


def test_enbpi_update_slides_the_window():
    y = np.arange(1.0, 21.0)
    model = EnbPI(Zero(), 0.1, n_estimators=60, random_state=0).fit(np.zeros((20, 1)), y)
    assert model.update(np.zeros((3, 1)), [-50, 60, 70]) is model
    np.testing.assert_array_equal(model.residuals_, [*range(4, 21), 50, 60, 70])
    assert model.predict_interval([[0.0]])[1][0] == 60          # rank 19 of 20
    model.update(np.zeros((25, 1)), np.arange(25.0))
    np.testing.assert_array_equal(model.residuals_, np.arange(5.0, 25.0))


def test_enbpi_update_follows_a_change_of_the_noise():
    rng = np.random.RandomState(0)
    X = np.zeros((200, 1))
    model = EnbPI(Zero(), 0.1, random_state=0).fit(X, rng.normal(size=200))
    late = 5 * rng.normal(size=4000)
    before = np.mean(np.abs(late) <= model.predict_interval([[0.0]])[1])
    after = np.mean(np.abs(late) <= model.update(X, 5 * rng.normal(size=200))
                    .predict_interval([[0.0]])[1])
    assert before < 0.4 and 0.85 < after < 0.95


@pytest.mark.parametrize("n, support, rows", [(100, 0.55, 55), (100, 0.07, 7), (25, 0.28, 7),
                                              (10, 0.25, 3)])
def test_a_support_equal_to_the_limit_is_frequent(n, support, rows):
    """0.55 * 100, 0.07 * 100 and 0.28 * 25 are above the whole number in floats."""
    for present, found in ((rows, True), (rows - 1, False)):
        baskets = [["x"]] * present + [["y" + str(i)] for i in range(n - present)]
        graphs = [(["x", "x"], [(0, 1, 0)])] * present + [(["x"], [])] * (n - present)
        for mine in (apriori, fpgrowth, eclat):
            assert (frozenset("x") in mine(baskets, support)) is found, mine
        for mine in (gsp, prefixspan):
            assert (("x",) in [tuple(p) for p, _ in mine(baskets, support)]) is found, mine
        assert bool(frequent_subgraphs(graphs, support, max_edges=1)) is found
