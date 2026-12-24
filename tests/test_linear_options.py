"""The options of the linear models that text classification needs.

The expected values come from scikit-learn, from a closed form, from the
optimality conditions of the problem, or from a plain loop in this file that
updates the whole dense weight matrix at each step.
"""
import copy
import tracemalloc
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn import datasets
from sklearn import linear_model as sk
from sklearn.preprocessing import StandardScaler

import nupyml
import nupyml.linear_model as lm
from nupyml.base import clone
from nupyml.linear_model import _ridge, _sgd

# scikit-learn before 1.8 ignores l1_ratio without this penalty, and 1.8 deprecates it
SK_L1 = {"solver": "saga", "tol": 1e-12, "max_iter": 100_000}
if sk.LogisticRegression().get_params().get("penalty") == "l2":
    SK_L1["penalty"] = "elasticnet"


def make_text(n, d, n_classes, seed=0, words=10):
    """TF-IDF rows of about ``words`` words. Each class has 40 words of its own."""
    rng = np.random.default_rng(seed)
    background = 1 / np.arange(1, d + 1)
    topics = np.array([rng.choice(d, 40, replace=False) for _ in range(n_classes)])
    favour = 1 / np.arange(1, 41) ** 0.7
    y = rng.integers(0, n_classes, n)
    rows = np.repeat(np.arange(n), 1 + rng.poisson(words - 1, n))
    columns = rng.choice(d, len(rows), p=background / background.sum())
    own = rng.random(len(rows)) < 0.4
    columns[own] = topics[y[rows[own]], rng.choice(40, own.sum(), p=favour / favour.sum())]
    cells = rows.astype(np.int32), columns.astype(np.int32)     # scikit-learn needs 32 bits
    X = sp.csr_array((np.ones(len(rows)), cells), shape=(n, d))
    X.data *= (np.log((1 + n) / (1 + np.bincount(X.indices, minlength=d))) + 1)[X.indices]
    X.data /= np.repeat(np.sqrt(X.multiply(X).sum(axis=1)), np.diff(X.indptr))
    return X, y


@pytest.fixture(scope="module")
def text():
    X, y = make_text(5000, 2000, 30)
    return X[:4000], y[:4000], X[4000:], y[4000:]


def small_problem(n_classes=3, n=90, d=12, seed=0):
    """Sparse rows, so that a batch leaves some columns out."""
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d) * (rng.rand(n, d) < 0.25)
    y = np.argmax(X @ rng.randn(d, n_classes) + rng.gumbel(size=(n, n_classes)) * 0.3, axis=1)
    return X, y


def signs(y, n_classes):
    if n_classes == 2:
        return np.where(y == 1, 1.0, -1.0)[:, None]
    return np.where(np.arange(n_classes) == y[:, None], 1.0, -1.0)


SLOPES = {
    "hinge": lambda m, t: -t if m < 1 else 0.0,
    "log": lambda m, t: -t / (1 + np.exp(m)),
    "modified_huber": lambda m, t: -4 * t if m < -1 else -2 * t * max(1 - m, 0.0),
}
SK_LOSS = {"hinge": "hinge", "log": "log_loss", "modified_huber": "modified_huber"}
STEEPEST = {"hinge": 1, "log": 1, "modified_huber": 4}


def step_size(schedule, t, alpha, loss, rows=1):
    """With eta0=0.5 and power_t=0.3. A batch takes the optimal step of its last row."""
    if schedule == "optimal":
        first = alpha ** -0.25 / STEEPEST[loss]
        return first / (1 + first * alpha * (t + rows - 1))      # the form in Bottou 2012, section 5.2
    return 0.5 / (t + 1) ** 0.3 if schedule == "invscaling" else 0.5


SCHEDULES = ["optimal", "invscaling", "constant"]


def slope_matrix(loss, scores, T):
    return np.array([[SLOPES[loss](z * t, t) for z, t in zip(*row)] for row in zip(scores, T)])


def traced_peak(work):
    tracemalloc.start()
    try:
        work()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


# ---------------------------------------------------------------------------
# SGD: one step, and the whole loop
# ---------------------------------------------------------------------------

@pytest.fixture
def no_stream_limit(monkeypatch):
    """``partial_fit`` then makes the step of the schedule, as ``fit`` does."""
    monkeypatch.setattr(_sgd, "_largest_safe_step", lambda *args: np.inf)


@pytest.mark.parametrize("loss", SLOPES)
@pytest.mark.parametrize("schedule", SCHEDULES)
def test_each_schedule_makes_the_step_of_its_formula(schedule, loss, no_stream_limit):
    alpha = 0.01
    x, y = np.array([[1.0, -2.0, 0.0, 3.0]]), np.array([1])
    model = lm.SGDClassifier(loss=loss, learning_rate=schedule, eta0=0.5, power_t=0.3,
                             alpha=alpha)
    w, b = np.zeros(4), 0.0
    for t in range(3):
        eta = step_size(schedule, t, alpha, loss)
        slope = SLOPES[loss](w @ x[0] + b, 1.0)
        w = (1 - eta * alpha) * w - eta * slope * x[0]
        b -= eta * 0.75 * slope                 # three of the four cells are not zero
        model.partial_fit(x, y, classes=[0, 1])
        np.testing.assert_allclose(model.coef_[0], w, rtol=1e-12)
        np.testing.assert_allclose(model.intercept_[0], b, rtol=1e-12)
        assert model.t_ == t + 1


def test_optimal_steps_are_the_ones_of_scikit_learn(no_stream_limit):
    X, y = np.array([[1.0, 2.0], [0.5, -1.0], [-1.0, 1.0]]), np.array([1, 0, 1])
    for alpha in (1e-4, 1e-2):
        ours = lm.SGDClassifier(alpha=alpha, batch_size=1).partial_fit(X, y, classes=[0, 1])
        theirs = sk.SGDClassifier(alpha=alpha, shuffle=False, max_iter=1, tol=None).fit(X, y)
        np.testing.assert_allclose(ours.coef_, theirs.coef_, rtol=1e-10)
        np.testing.assert_allclose(ours.intercept_, theirs.intercept_, rtol=1e-10)


@pytest.mark.parametrize("load", [datasets.load_wine, datasets.load_digits])
@pytest.mark.parametrize("alpha", [1e-3, 1e-2, 1e-1, 1.0])
def test_optimal_steps_in_batches_reach_the_score_of_scikit_learn(load, alpha):
    X, y = load(return_X_y=True)
    X = StandardScaler().fit_transform(X)
    ours, theirs = [np.mean([make(alpha=alpha, random_state=s).fit(X[::2], y[::2])
                             .score(X[1::2], y[1::2]) for s in range(5)])
                    for make in (lm.SGDClassifier, sk.SGDClassifier)]
    assert ours > theirs - 0.035


@pytest.mark.parametrize("rows, limited", [(1, False), (32, True)])
def test_a_batch_moves_the_intercept_by_a_limited_distance(rows, limited, no_stream_limit):
    X, y = np.ones((rows, 1)), np.ones(rows, dtype=int)
    model = lm.SGDClassifier(alpha=0.5, batch_size=32).partial_fit(X, y, classes=[0, 1])
    distance = 1 / (16 * 0.5) if limited else step_size("optimal", 0, 0.5, "hinge")
    np.testing.assert_allclose(model.intercept_, distance, rtol=1e-12)


def test_a_number_as_learning_rate_steps_on_the_mean_gradient_of_the_chunk():
    X, y = small_problem()
    model = lm.SGDClassifier(loss="log", learning_rate=0.3, alpha=0.05, batch_size=7)
    W, b, T = np.zeros((12, 3)), np.zeros(3), signs(y, 3)
    for _ in range(3):
        G = slope_matrix("log", X @ W + b, T)
        W, b = W - 0.3 * (X.T @ G / len(X) + 0.05 * W), b - 0.3 * G.mean(axis=0)
        model.partial_fit(X, y, classes=[0, 1, 2])
    np.testing.assert_allclose(model.coef_, W.T, rtol=1e-12)
    np.testing.assert_allclose(model.intercept_, b, rtol=1e-12)


def plain_loop(X, T, loss, epochs, batch_size, alpha, schedule, penalty, l1_ratio, seed):
    """SGD that decays each weight at each step, with no scale factor.

    The L1 part is algorithm 1 of Tsuruoka et al. 2009: a weight pays its debt
    when its column occurs, and once more at the end.
    """
    n, d = X.shape
    share = {"l2": 0.0, "l1": 1.0, "elasticnet": l1_ratio, None: 0.0}[penalty]
    l1, l2 = (0.0, 0.0) if penalty is None else (alpha * share, alpha * (1 - share))
    W, b = np.zeros((d, T.shape[1])), np.zeros(T.shape[1])
    rate = np.count_nonzero(X) / X.size
    due, paid = 0.0, np.zeros_like(W)
    rng, t = np.random.RandomState(seed), 0

    def pay(j):
        for k in range(W.shape[1]):
            w = W[j, k]
            W[j, k] = max(0, w - due - paid[j, k]) if w > 0 else min(0, w + due - paid[j, k])
            paid[j, k] += W[j, k] - w

    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            batch = order[start:start + batch_size]
            G = slope_matrix(loss, X[batch] @ W + b, T[batch])
            eta = step_size(schedule, t, alpha, loss, len(batch))
            W *= 1 - eta * len(batch) * l2
            W -= eta * X[batch].T @ G
            limited = schedule == "optimal" and len(batch) > 1
            step = min(eta * rate, 1 / (16 * alpha * len(batch))) if limited else eta * rate
            b = b - step * G.sum(axis=0)
            t += len(batch)
            if l1:
                due += eta * len(batch) * l1
                for j in np.flatnonzero(X[batch].any(axis=0)):
                    pay(j)
    if l1:
        for j in range(d):
            pay(j)
    return W, b


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("penalty", ["l2", "l1", "elasticnet", None])
@pytest.mark.parametrize("schedule", SCHEDULES)
def test_fit_equals_a_plain_loop_over_all_the_weights(schedule, penalty, n_classes):
    X, y = small_problem(n_classes)
    params = dict(loss="modified_huber", alpha=0.04, batch_size=8, penalty=penalty,
                  l1_ratio=0.4)
    W, b = plain_loop(X, signs(y, n_classes), epochs=4, schedule=schedule, seed=3, **params)
    if penalty == "l1":
        assert 0 < np.mean(W == 0) < 1
    for to_input in (np.asarray, sp.csr_matrix, sp.csr_array):
        model = lm.SGDClassifier(learning_rate=schedule, eta0=0.5, power_t=0.3, max_iter=4,
                                 tol=None, random_state=3, **params).fit(to_input(X), y)
        np.testing.assert_allclose(model.coef_, W.T, rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(model.intercept_, b, rtol=1e-7, atol=1e-9)
        np.testing.assert_array_equal(model.coef_ == 0, W.T == 0)
        assert model.t_ == 4 * len(X)


def test_a_decay_above_one_clears_the_weights():
    x, y = np.array([[1.0, 2.0]]), [1]
    model = lm.SGDClassifier(learning_rate="constant", eta0=1.0, alpha=2.0)
    model.partial_fit(x, y, classes=[0, 1]).partial_fit(x, y)
    # the margin of the second step is above 1, so only the decay acts
    np.testing.assert_array_equal(model.coef_, [[0.0, 0.0]])


def test_duplicate_csr_entries_add_up():
    X = sp.csr_matrix((np.array([1.0, 2.0, 1.0, 4.0]), np.array([0, 0, 1, 1]), [0, 3, 4]),
                      shape=(2, 2))
    for model in (lm.SGDClassifier(max_iter=3, random_state=0),
                  lm.Perceptron(random_state=0)):
        sparse = copy.deepcopy(model).fit(X, [0, 1])
        np.testing.assert_allclose(sparse.coef_, model.fit(X.toarray(), [0, 1]).coef_)
    np.testing.assert_array_equal(X.data, [1.0, 2.0, 1.0, 4.0])


def test_partial_fit_continues_the_schedule(no_stream_limit):
    X = np.ones((90, 3)) * np.random.RandomState(0).randn(90, 1)    # no zero cells
    y = (X[:, 0] > 0.3).astype(int)
    whole = lm.SGDClassifier(batch_size=10).partial_fit(X, y, classes=[0, 1])
    parts = lm.SGDClassifier(batch_size=10)
    for start in range(0, 90, 30):
        parts.partial_fit(X[start:start + 30], y[start:start + 30], classes=[0, 1])
    np.testing.assert_allclose(parts.coef_, whole.coef_, rtol=1e-12)
    np.testing.assert_allclose(parts.intercept_, whole.intercept_, rtol=1e-12)

    fitted = lm.SGDClassifier(max_iter=2, random_state=0).fit(X, y)
    assert fitted.t_ == 180
    before = fitted.coef_.copy()
    fitted.partial_fit(np.zeros((1, 3)), y[:1])         # a row of zeros: only the decay
    decay = 1 - 1e-4 * step_size("optimal", 180, 1e-4, "hinge")
    np.testing.assert_allclose(fitted.coef_, before * decay, rtol=1e-12)


@pytest.mark.parametrize("loss, curvature", [("hinge", 1), ("log", 0.25), ("modified_huber", 2)])
def test_a_step_of_a_stream_does_not_jump_over_the_minimum_of_its_batch(loss, curvature):
    x = np.array([[1.0, -2.0, 0.0, 3.0]])
    model = lm.SGDClassifier(loss=loss).partial_fit(x, [1], classes=[0, 1])
    limit = 1 / (curvature * (14 + 0.75))       # x'x, and the rate of the intercept
    np.testing.assert_allclose(model.coef_[0], -limit * SLOPES[loss](0.0, 1.0) * x[0], rtol=1e-12)
    if loss != "log":
        np.testing.assert_allclose(model.decision_function(x), 1.0)     # the margin


def test_partial_fit_after_fit_continues_with_the_last_small_step():
    X, y = small_problem()
    model = lm.SGDClassifier(random_state=0).fit(X, y)
    before = model.coef_.copy()
    row = X[:1] * 1e-3                          # so small that the limit is not active
    label = y[:1]
    slope = np.array([SLOPES["hinge"](z * t, t) for z, t in
                      zip(model.decision_function(row)[0], signs(label, 3)[0])])
    eta = step_size("optimal", model.t_, 1e-4, "hinge") / 625
    model.partial_fit(row, label)
    expected = (1 - eta * 1e-4) * before - eta * np.outer(slope, row[0])
    np.testing.assert_allclose(model.coef_, expected, rtol=1e-12, atol=1e-15)
    assert model.fit(X, y).step_cut_ == 1 / 625
    assert clone(model).set_params(max_iter=1).fit(X, y).step_cut_ == 1


def test_partial_fit_weights_the_slope_of_a_row():
    X, y = small_problem()
    weight = np.arange(90) % 3 + 0.5
    model = lm.SGDClassifier(loss="log", learning_rate="constant", eta0=0.1, batch_size=90,
                             penalty=None)
    model.partial_fit(X, y, classes=[0, 1, 2], sample_weight=weight)
    G = slope_matrix("log", np.zeros((90, 3)), signs(y, 3)) * weight[:, None]
    np.testing.assert_allclose(model.coef_, -0.1 * (X.T @ G).T, rtol=1e-12)


def test_sample_weight_stays_with_its_row_in_each_batch_of_a_chunk():
    X, y = small_problem()
    X[X == 0] = 0.5             # the step of the intercept depends on the zeros of a chunk
    weight = np.arange(90) % 3 + 0.5
    options = dict(loss="log", learning_rate="constant", eta0=0.1)
    whole = lm.SGDClassifier(batch_size=40, **options)
    whole.partial_fit(X, y, classes=[0, 1, 2], sample_weight=weight)
    parts = lm.SGDClassifier(batch_size=90, **options)
    for rows in (slice(0, 40), slice(40, 80), slice(80, 90)):
        parts.partial_fit(X[rows], y[rows], classes=[0, 1, 2], sample_weight=weight[rows])
    np.testing.assert_allclose(whole.coef_, parts.coef_, rtol=1e-10)


@pytest.mark.parametrize("loss", SLOPES)
def test_the_loss_of_the_stop_rule_is_the_one_that_the_steps_lower(loss):
    function = _sgd._CLASSIFIER_LOSSES[loss]
    Z, h = np.linspace(-3.05, 3.05, 40)[:, None], 1e-6
    for T in (np.ones_like(Z), -np.ones_like(Z)):
        numeric = [(function(z + h, t)[0] - function(z - h, t)[0]) / (2 * h) for z, t in zip(Z, T)]
        np.testing.assert_allclose(function(Z, T)[1].ravel(), numeric, atol=1e-6)
        assert function(4 * T, T)[0] < 1            # a clear right answer costs little


def test_stop_rule_ends_the_fit_after_four_cuts_of_the_step():
    X, y = small_problem()
    for patience in (1, 4):
        model = lm.SGDClassifier(tol=1e9, n_iter_no_change=patience, random_state=0).fit(X, y)
        assert model.n_iter_ == 1 + 5 * patience    # the first epoch always sets a best loss
    assert lm.SGDClassifier(tol=1e9, random_state=0).fit(X, y).n_iter_ == 16      # patience 3
    assert lm.SGDClassifier(tol=None, max_iter=37, random_state=0).fit(X, y).n_iter_ == 37


@pytest.mark.parametrize("losses, patience, cuts_after", [
    # epochs 4 and 5 improve on the epoch before them, but not on the best one
    ([5.0, 3.0, 4.0, 3.5, 2.999] + [2.0] * 30, 4, [10, 14, 18, 22, 26]),
    ([5.0, 3.0, 4.0, 3.5, 2.999] + [2.0] * 30, 3, [5, 9, 12, 15, 18]),
    # a loss of 100 must fall by 1, not by 0.01
    ([100.0, 98.0, 97.5, 97.2] + [97.1] * 30, 2, [4, 6, 8, 10, 12]),
    # a loss that still falls does not end the fit
    ([float(v) for v in range(60, 0, -1)] + [1.0] * 30, 2, [62, 64, 66, 68, 70]),
])
@pytest.mark.parametrize("schedule", SCHEDULES)
def test_a_level_loss_divides_the_step_by_five(monkeypatch, schedule, losses, patience,
                                               cuts_after):
    X, y = small_problem()
    values, cuts = iter(losses), []

    def one_pass(self, *args, cut, **kwargs):
        cuts.append(cut)
        return next(values) * len(X)

    monkeypatch.setattr(lm.SGDClassifier, "_pass", one_pass)
    model = lm.SGDClassifier(learning_rate=schedule, tol=1e-2, n_iter_no_change=patience)
    assert model.fit(X, y).n_iter_ == cuts_after[-1]
    expected = [0.2 ** sum(epoch >= end for end in cuts_after) for epoch in range(cuts_after[-1])]
    np.testing.assert_allclose(cuts, expected)


@pytest.mark.parametrize("cls", [lm.SGDClassifier, lm.SGDRegressor])
def test_a_number_as_learning_rate_keeps_its_step_and_its_stop_rule(cls):
    """One small change of the loss ends the fit, and the step stays the same."""
    X, y = small_problem(2)
    T = signs(y, 2)[:, 0] if cls is lm.SGDClassifier else 5 * X[:, 1] + 5 * np.random.RandomState(1).randn(90)
    model = cls(learning_rate=0.05, batch_size=16, random_state=4, tol=1e-3)
    model.fit(X, y if cls is lm.SGDClassifier else T)
    w, b, rng, previous = np.zeros(12), 0.0, np.random.RandomState(4), np.inf
    for epoch in range(1, 1001):
        order, total = rng.permutation(90), 0.0
        for start in range(0, 90, 16):
            batch = order[start:start + 16]
            z, t = X[batch] @ w + b, T[batch]
            if cls is lm.SGDClassifier:
                total += np.maximum(1 - t * z, 0).sum()
                slope = -t * (t * z < 1)
            else:
                total += np.sum((z - t) ** 2)
                slope = z - t
            w = w - 0.05 * (X[batch].T @ slope / len(batch) + 1e-4 * w)
            b -= 0.05 * slope.mean()
        if abs(previous - total / 90) < 1e-3 * max(1, previous):
            break
        previous = total / 90
    assert 3 < model.n_iter_ == epoch < 1000
    np.testing.assert_allclose(np.ravel(model.coef_), w, rtol=1e-9)
    np.testing.assert_allclose(model.intercept_, b, rtol=1e-9)


# ---------------------------------------------------------------------------
# SGD: accuracy, probabilities, penalties
# ---------------------------------------------------------------------------

def halves(X, y):
    return X[::2], y[::2], X[1::2], y[1::2]


def noisy_labels(seed):
    X, y = datasets.make_classification(1000, 20, n_informative=5, flip_y=0.2, random_state=seed)
    return halves(StandardScaler().fit_transform(X), y)


@pytest.mark.parametrize("loss", SLOPES)
@pytest.mark.parametrize("name, floor", [("raw iris", 0.9), ("raw wine", 0.64),
                                         ("noisy labels", 0.77), ("text", 0.87)])
def test_the_default_sgd_is_accurate_on_each_kind_of_data(text, name, floor, loss):
    """One default for all: a fixed step of 0.01 fails on iris and on text, and
    "optimal" steps with no cut fail on the three dense ones."""
    problems = {"raw iris": lambda: [halves(*datasets.load_iris(return_X_y=True))],
                "raw wine": lambda: [halves(*datasets.load_wine(return_X_y=True))],
                "noisy labels": lambda: [noisy_labels(seed) for seed in range(3)],
                "text": lambda: [text]}[name]()
    scores = [lm.SGDClassifier(loss=loss, random_state=seed).fit(X, y).score(X_test, y_test)
              for X, y, X_test, y_test in problems for seed in range(3)]
    assert np.mean(scores) > floor, scores


@pytest.mark.parametrize("loss", ["hinge", "log"])
@pytest.mark.parametrize("load, floor", [(datasets.load_digits, 0.55), (datasets.load_breast_cancer, 0.8)])
def test_default_sgd_learns_from_a_single_batch_of_raw_rows(load, floor, loss):
    X, y = load(return_X_y=True)
    scores = []
    for seed in range(8):
        order = np.random.RandomState(seed).permutation(len(y))
        fit, test = order[:32], order[32:]
        model = lm.SGDClassifier(loss=loss, random_state=seed).fit(X[fit], y[fit])
        scores.append(model.score(X[test], y[test]))
    assert np.mean(scores) > floor, scores


@pytest.fixture
def batch_sizes(monkeypatch):
    """The batch size of each pass over the rows."""
    seen = []
    batches = _sgd._batches

    def record(X, batch_size):
        seen.append(batch_size)
        return batches(X, batch_size)

    monkeypatch.setattr(_sgd, "_batches", record)
    return seen


@pytest.mark.parametrize("n, size, used", [
    (2, 32, 1), (15, 32, 1), (16, 32, 2), (32, 32, 4), (63, 32, 7), (64, 32, 8), (255, 32, 31),
    (256, 32, 32), (400, 32, 32), (64, 64, 8), (64, 8, 8), (64, 5, 5), (64, 1, 1)])
def test_an_optimal_batch_of_fit_has_at_most_an_eighth_of_the_rows(n, size, used, batch_sizes):
    X, y = np.random.RandomState(0).randn(n, 3), np.arange(n) % 2
    options = dict(batch_size=size, max_iter=2, random_state=0)
    lm.SGDClassifier(**options).fit(X, y)
    assert set(batch_sizes) == {used}
    batch_sizes.clear()
    lm.SGDClassifier(**options).partial_fit(X, y, classes=[0, 1])
    for schedule in ("constant", "invscaling", 0.01):
        lm.SGDClassifier(learning_rate=schedule, **options).fit(X, y)
    lm.SGDRegressor(learning_rate="optimal", **options).fit(X, y)
    assert set(batch_sizes) == {size}


@pytest.mark.parametrize("loss", SLOPES)
@pytest.mark.parametrize("n", range(2, 9))
def test_default_sgd_fits_one_row_of_each_class(n, loss):
    X = 10 * np.eye(n) + np.arange(n)       # row i has its largest value in column i
    labels = np.array(list("abcdefgh"))[:n]
    dense = lm.SGDClassifier(loss=loss, random_state=0).fit(X, labels)
    np.testing.assert_array_equal(dense.predict(X), labels)
    sparse = lm.SGDClassifier(loss=loss, random_state=0).fit(sp.csr_array(X), labels)
    np.testing.assert_allclose(sparse.coef_, dense.coef_, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("loss", SLOPES)
def test_a_stream_is_accurate_on_noisy_labels_and_on_text(text, loss):
    for problems, size, floor in (([noisy_labels(seed) for seed in range(3)], 10, 0.75),
                                  ([text], 100, 0.84)):
        scores = []
        for X, y, X_test, y_test in problems:
            model = lm.SGDClassifier(loss=loss)
            for start in range(0, X.shape[0], size):
                rows = slice(start, start + size)
                model.partial_fit(X[rows], y[rows], classes=np.unique(y))
            scores.append(model.score(X_test, y_test))
        assert np.mean(scores) > floor, scores


@pytest.mark.parametrize("loss", SLOPES)
def test_default_sgd_is_as_accurate_as_scikit_learn_on_text(text, loss):
    X, y, X_test, y_test = text
    ours = [lm.SGDClassifier(loss=loss, random_state=s).fit(X, y).score(X_test, y_test)
            for s in range(3)]
    theirs = [sk.SGDClassifier(loss=SK_LOSS[loss], random_state=s).fit(X, y)
              .score(X_test, y_test) for s in range(3)]
    assert np.mean(ours) > np.mean(theirs) - 0.01, (ours, theirs)


@pytest.mark.parametrize("n_classes", [2, 4])
@pytest.mark.parametrize("loss", ["log", "modified_huber"])
def test_predict_proba_is_the_one_of_scikit_learn(loss, n_classes):
    X, y = small_problem(n_classes, n=120)
    theirs = sk.SGDClassifier(loss=SK_LOSS[loss], random_state=0).fit(X, y)
    ours = lm.SGDClassifier(loss=loss, max_iter=1, random_state=0).fit(X, y)
    ours.coef_, ours.intercept_ = theirs.coef_, theirs.intercept_ - 1
    theirs.intercept_ = theirs.intercept_ - 1
    X = np.vstack([X, 5 * X, np.zeros((1, 12))])
    if n_classes == 4 and loss == "modified_huber":     # rows that every class refuses
        assert np.any(np.all(theirs.decision_function(X) <= -1, axis=1))
    for data in (X, sp.csr_matrix(X)):
        np.testing.assert_allclose(ours.predict_proba(data), theirs.predict_proba(X), atol=1e-12)


def test_predict_proba_of_a_saved_one_class_model_has_one_column():
    model = lm.SGDClassifier(loss="log")
    model.classes_, model.coef_, model.intercept_ = np.array([7]), np.ones((1, 3)), np.ones(1)
    np.testing.assert_array_equal(model.predict_proba(np.ones((4, 3))), np.ones((4, 1)))


def test_hinge_has_no_probabilities():
    model = lm.SGDClassifier()
    assert not hasattr(model, "predict_proba")
    with pytest.raises(AttributeError, match="loss='log'"):
        model.predict_proba
    assert hasattr(lm.SGDClassifier(loss="log"), "predict_proba")


def test_l1_gives_fewer_weights_with_a_larger_alpha(text):
    X, y, X_test, y_test = text
    share = {}
    for penalty, alpha in (("l2", 1e-4), ("l1", 1e-5), ("l1", 1e-4)):
        model = lm.SGDClassifier(penalty=penalty, alpha=alpha, random_state=0).fit(X, y)
        share[penalty, alpha] = np.mean(model.coef_ != 0)
        theirs = sk.SGDClassifier(penalty=penalty, alpha=alpha, random_state=0).fit(X, y)
        assert model.score(X_test, y_test) > theirs.score(X_test, y_test) - 0.02
    assert share["l1", 1e-4] < share["l1", 1e-5] < share["l2", 1e-4]


@pytest.mark.parametrize("params,message", [
    ({"learning_rate": "adaptive"}, "learning_rate must be"),
    ({"penalty": "l3"}, "penalty must be"),
    ({"alpha": 0.0}, "needs alpha > 0"),
    ({"loss": "squared"}, "Unknown loss"),
])
@pytest.mark.parametrize("method", ["fit", "partial_fit"])
def test_sgd_refuses_an_unknown_option(params, message, method):
    X, y = small_problem()
    kwargs = {"classes": [0, 1, 2]} if method == "partial_fit" else {}
    with pytest.raises(ValueError, match=message):
        getattr(lm.SGDClassifier(**params), method)(X, y, **kwargs)


# ---------------------------------------------------------------------------
# SGDRegressor
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("schedule", SCHEDULES)
def test_regressor_schedules_reach_the_least_squares_fit(schedule):
    X, y = datasets.load_diabetes(return_X_y=True)
    X, y = StandardScaler().fit_transform(X), (y - y.mean()) / y.std()
    best = sk.LinearRegression().fit(X, y).score(X, y)
    for data in (X, sp.csr_matrix(X)):
        model = lm.SGDRegressor(learning_rate=schedule, random_state=0).fit(data, y)
        assert model.score(data, y) > best - 0.03


def test_regressor_step_is_the_formula_and_never_above_the_safe_size():
    x, y = np.array([[0.1, 0.2]]), np.array([3.0])
    model = lm.SGDRegressor(learning_rate="constant", eta0=0.5).partial_fit(x, y)
    np.testing.assert_allclose(model.coef_, 0.5 * 3 * x[0], rtol=1e-12)
    model = lm.SGDRegressor(learning_rate="constant", eta0=1e6).partial_fit(x, y)
    size = 1 / (0.1 * 0.1 + 0.2 * 0.2 + 1)
    np.testing.assert_allclose(model.coef_, size * 3 * x[0], rtol=1e-12)


@pytest.mark.parametrize("to_input", [np.asarray, sp.csr_matrix])
def test_safe_step_is_below_the_inverse_of_the_largest_eigenvalue(to_input):
    rng = np.random.RandomState(0)
    for _ in range(20):
        X = rng.randn(16, 5) * rng.lognormal(size=5)
        for rate in (1.0, 0.01):
            largest = np.linalg.eigvalsh(X @ X.T + rate)[-1]
            assert 0 < _sgd._largest_safe_step(to_input(X), rate) <= 1 / largest


@pytest.mark.parametrize("max_iter", [6, 1000])
def test_regressor_raises_when_a_diverging_fit_ends(max_iter):
    X, y = datasets.load_wine(return_X_y=True)      # after 6 epochs the weights are finite
    with pytest.raises(ValueError, match="diverged"):
        lm.SGDRegressor(random_state=0, max_iter=max_iter).fit(X, y)


@pytest.mark.parametrize("eta0, diverges", [(1.05, True), (0.95, False)])
def test_regressor_raises_when_the_fit_is_worse_than_a_prediction_of_zero(eta0, diverges):
    # On X = [[1]], y = [1] a step on w alone multiplies the error by 1 - eta.
    # With the intercept the factor is 1 - 2 eta, so 1.05 grows and 0.95 shrinks.
    model = lm.SGDRegressor(learning_rate=eta0, penalty=None, max_iter=1000, random_state=0)
    X, y = np.ones((4, 1)), np.ones(4)
    if diverges:
        with pytest.raises(ValueError, match="diverged"):
            model.fit(X, y)                     # the factor is -1.1, so the loss grows
    else:
        np.testing.assert_allclose(model.fit(X, y).predict(X), y, atol=0.1)


@pytest.mark.parametrize("ratio, raises", [(1.9, False), (2.1, True)])
def test_regressor_limit_is_twice_the_loss_of_zero(monkeypatch, ratio, raises):
    X, y = np.eye(4), np.array([1.0, 2, 3, 4])
    monkeypatch.setattr(lm.SGDRegressor, "_pass", lambda *a, **k: ratio * np.sum(y ** 2))
    if raises:
        with pytest.raises(ValueError, match="diverged"):
            lm.SGDRegressor().fit(X, y)
    else:
        lm.SGDRegressor().fit(X, y)


def test_the_intercept_of_very_sparse_rows_moves_a_hundredth_of_a_step(no_stream_limit):
    X = sp.csr_array(([1.0], ([0], [3])), shape=(1, 1000))
    model = lm.SGDClassifier(learning_rate="constant", eta0=0.5, penalty=None)
    model.partial_fit(X, [1], classes=[0, 1])
    np.testing.assert_allclose([model.coef_[0, 3], model.intercept_[0]], [0.5, 0.005])


def test_regressor_accepts_a_fit_that_is_a_little_worse_than_zero():
    rng = np.random.RandomState(0)
    X, y = rng.randn(200, 20), rng.randn(200)   # nothing to learn, and noisy steps
    model = lm.SGDRegressor(learning_rate=0.15, random_state=0).fit(X, y)
    assert np.mean((model.predict(X) - y) ** 2) < 2 * np.mean(y ** 2)


def test_regressor_with_a_schedule_does_not_diverge_on_raw_features():
    X, y = datasets.load_wine(return_X_y=True)
    model = lm.SGDRegressor(learning_rate="invscaling", random_state=0).fit(X, y)
    assert np.mean((model.predict(X) - y) ** 2) < np.mean(y ** 2)


# ---------------------------------------------------------------------------
# Perceptron
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("to_input", [np.asarray, sp.csr_matrix, sp.csr_array])
@pytest.mark.parametrize("n_classes", [2, 4])
def test_perceptron_equals_the_plain_rule(n_classes, to_input):
    X, y = small_problem(n_classes, n=60)
    X = np.round(8 * X) / 8                     # sums without rounding, so ties are exact
    names = np.array(["ant", "bee", "cat", "dog"])[:n_classes]
    W, b = np.zeros((n_classes, 12)), np.zeros(n_classes)
    rng = np.random.RandomState(5)
    for _ in range(6):
        for i in rng.permutation(60):
            scores = W @ X[i] + b
            rivals = [c for c in range(n_classes) if c != y[i]]
            rival = max(rivals, key=lambda c: scores[c])
            if scores[rival] >= scores[y[i]]:
                for c, sign in ((y[i], 0.5), (rival, -0.5)):
                    W[c] += sign * X[i]
                    b[c] += sign
    model = lm.Perceptron(eta0=0.5, max_iter=6, tol=None, random_state=5)
    model.fit(to_input(X), names[y])
    if n_classes == 2:          # one weight vector: the second is its negative
        W, b = W[1], b[1]
    np.testing.assert_array_equal(model.coef_, W)
    np.testing.assert_array_equal(model.intercept_, b)
    index = np.argmax(X @ W.T + b, axis=1) if n_classes > 2 else (X @ W + b > 0).astype(int)
    np.testing.assert_array_equal(model.predict(to_input(X)), names[index])


def test_perceptron_stops_at_the_first_epoch_without_a_mistake():
    angles = np.repeat(np.arange(5) * 2 * np.pi / 5, 20)
    X = np.column_stack([np.cos(angles), np.sin(angles)]) * 5
    X += np.random.RandomState(0).randn(100, 2) * 0.2
    y = np.repeat(np.arange(5), 20)
    model = lm.Perceptron(random_state=0).fit(X, y)
    assert model.score(X, y) == 1.0
    assert model.n_iter_ < 1000


def test_perceptron_stops_when_the_loss_no_longer_falls():
    X = np.array([[1.0], [1.0]])                # the same row with two labels
    assert lm.Perceptron(random_state=0, tol=1e-3).fit(X, [0, 1]).n_iter_ < 20
    assert lm.Perceptron(random_state=0, max_iter=50).fit(X, [0, 1]).n_iter_ == 50


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("n_classes", [2, 3])
def test_perceptron_stop_rule_uses_the_size_of_each_miss(n_classes, seed):
    X, y = small_problem(n_classes, n=60)
    # the plain rule, with the mean over the rows of the size of a miss
    W, b, rng = np.zeros((n_classes, 12)), np.zeros(n_classes), np.random.RandomState(seed)
    best, stale, epochs = np.inf, 0, 0
    size = 1 if n_classes > 2 else 0.5          # one weight vector: half the difference
    while stale < 2:
        epochs, total = epochs + 1, 0.0
        for i in rng.permutation(60):
            scores = W @ X[i] + b
            rival = max((c for c in range(n_classes) if c != y[i]), key=lambda c: scores[c])
            if scores[rival] >= scores[y[i]]:
                total += size * (scores[rival] - scores[y[i]])
                for c, sign in ((y[i], 0.5), (rival, -0.5)):
                    W[c] += sign * X[i]
                    b[c] += sign
        stale = 0 if total / 60 < best - 0.02 else stale + 1
        best = min(best, total / 60)
    model = lm.Perceptron(eta0=0.5, tol=0.02, n_iter_no_change=2, random_state=seed).fit(X, y)
    assert model.n_iter_ == epochs
    assert epochs > 2


def test_perceptron_on_text_is_not_worse_than_scikit_learn(text):
    X, y, X_test, y_test = text
    ours = np.mean([lm.Perceptron(random_state=s).fit(X, y).score(X_test, y_test)
                    for s in range(3)])
    theirs = np.mean([sk.Perceptron(random_state=s).fit(X, y).score(X_test, y_test)
                      for s in range(3)])
    assert ours > theirs - 0.005


# ---------------------------------------------------------------------------
# LogisticRegression with an L1 term
# ---------------------------------------------------------------------------

def penalised_loss(model, X, y, C, l1_ratio):
    """The objective of scikit-learn, from the weights of the model."""
    scores = X @ model.coef_.T + model.intercept_
    if scores.shape[1] == 1:
        scores = np.hstack([np.zeros_like(scores), scores])
    fit = np.sum(np.logaddexp.reduce(scores, axis=1) - scores[np.arange(len(y)), y])
    w = model.coef_
    return C * fit + l1_ratio * np.abs(w).sum() + (1 - l1_ratio) / 2 * np.sum(w ** 2)


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("l1_ratio", [0.3, 1.0])
@pytest.mark.parametrize("C", [0.1, 1.0])
def test_l1_logistic_regression_reaches_the_optimum_of_scikit_learn(C, l1_ratio, n_classes):
    X, y = small_problem(n_classes, n=150)
    theirs = sk.LogisticRegression(C=C, l1_ratio=l1_ratio, **SK_L1).fit(X, y)
    for data in (X, sp.csr_matrix(X)):
        ours = lm.LogisticRegression(C=C, l1_ratio=l1_ratio, tol=1e-9, max_iter=5000)
        ours.fit(data, y)
        gap = (penalised_loss(ours, X, y, C, l1_ratio)
               - penalised_loss(theirs, X, y, C, l1_ratio))
        assert abs(gap) < 1e-8
        np.testing.assert_allclose(ours.coef_, theirs.coef_, atol=1e-5)
        np.testing.assert_array_equal(ours.coef_ == 0, theirs.coef_ == 0)
        np.testing.assert_allclose(ours.predict_proba(data), theirs.predict_proba(X), atol=1e-5)
    if C == 0.1:
        assert np.any(ours.coef_ == 0)


@pytest.mark.parametrize("l1_ratio", [0.5, 1.0])
def test_l1_logistic_regression_meets_the_optimality_conditions(l1_ratio):
    X, y = make_text(600, 400, 5)
    C, tol = 5.0, 1e-7
    model = lm.LogisticRegression(C=C, l1_ratio=l1_ratio, tol=tol, max_iter=5000).fit(X, y)
    error = model.predict_proba(X) - np.eye(5)[y]
    w = model.coef_
    slope = (X.T @ error).T + (1 - l1_ratio) / C * w
    limit = 1.01 * tol * len(y)
    kept = w != 0
    assert 0 < kept.mean() < 0.7
    assert np.abs(slope + np.sign(w) * l1_ratio / C)[kept].max() <= limit
    assert np.abs(slope)[~kept].max() <= l1_ratio / C + limit
    assert np.abs(error.sum(axis=0)).max() <= limit


def test_a_strong_l1_penalty_leaves_only_the_intercept():
    X, y = small_problem(2)
    share = np.mean(y == 1)
    largest = np.abs(X.T @ (y - share)).max()       # the slope at w = 0
    empty = lm.LogisticRegression(l1_ratio=1.0, C=0.99 / largest, tol=1e-9).fit(X, y)
    np.testing.assert_array_equal(empty.coef_, np.zeros((1, 12)))
    np.testing.assert_allclose(empty.intercept_, np.log(share / (1 - share)), atol=1e-6)
    one = lm.LogisticRegression(l1_ratio=1.0, C=1.02 / largest, tol=1e-9).fit(X, y)
    assert np.count_nonzero(one.coef_) == 1


def test_l1_sample_weight_counts_a_row_as_often_as_its_weight():
    X, y = small_problem(3)
    weight = np.arange(90) % 3
    params = dict(l1_ratio=1.0, tol=1e-9, max_iter=5000)
    weighted = lm.LogisticRegression(**params).fit(X, y, sample_weight=weight)
    repeated = lm.LogisticRegression(**params).fit(np.repeat(X, weight, axis=0),
                                                   np.repeat(y, weight))
    np.testing.assert_allclose(weighted.coef_, repeated.coef_, atol=1e-6)


def test_l1_tolerance_does_not_depend_on_the_number_of_rows():
    X, y = small_problem(3)
    once = lm.LogisticRegression(l1_ratio=1.0, C=1.0, tol=1e-4).fit(X, y)
    many = lm.LogisticRegression(l1_ratio=1.0, C=1 / 64, tol=1e-4)
    many.fit(np.tile(X, (64, 1)), np.tile(y, 64))       # the same mean loss and penalty
    assert many.n_iter_ == once.n_iter_
    np.testing.assert_allclose(many.coef_, once.coef_, atol=1e-8)


def test_l1_without_an_intercept_and_with_string_labels():
    X, y = small_problem(3)
    names = np.array(["x", "y", "z"])[y]
    ours = lm.LogisticRegression(l1_ratio=1.0, fit_intercept=False, tol=1e-9,
                                 max_iter=5000).fit(X, names)
    theirs = sk.LogisticRegression(l1_ratio=1.0, fit_intercept=False, **SK_L1).fit(X, names)
    np.testing.assert_allclose(ours.coef_, theirs.coef_, atol=1e-5)
    np.testing.assert_array_equal(ours.predict(X), theirs.predict(X))


def test_l1_logistic_regression_gives_the_one_class():
    X, _ = small_problem()
    model = lm.LogisticRegression(l1_ratio=1.0).fit(X, np.full(90, "only"))
    assert set(model.predict(X)) == {"only"}


def test_l1_ratio_outside_its_range_is_refused():
    X, y = small_problem()
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError, match="l1_ratio must be from 0 to 1"):
            lm.LogisticRegression(l1_ratio=bad).fit(X, y)


def test_l1_logistic_regression_goes_on_after_a_step_that_leaves_the_loss_equal():
    # L-BFGS-B alone reports success on some of these with a violation above 0.01
    rng = np.random.default_rng(11)
    for _ in range(12):
        n, d = int(rng.integers(30, 300)), int(rng.integers(2, 15))
        X = rng.normal(size=(n, d)) + rng.uniform(0, 30, d)
        y = (X[:, 0] - X[:, 0].mean() + rng.normal(size=n) * 0.5 > 0).astype(int)
        C = 10 ** rng.uniform(-1, 1.7)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            model = lm.LogisticRegression(C=C, l1_ratio=1.0, max_iter=50_000).fit(X, y)
        error = model.predict_proba(X)[:, 1] - y
        slope, w = X.T @ error / n, model.coef_[0]
        # a weight that is not zero balances the penalty; at zero the penalty is larger
        violation = np.where(w != 0, np.abs(slope + np.sign(w) / (C * n)),
                             np.abs(slope) - 1 / (C * n))
        assert max(violation.max(), abs(error.mean())) < 2 * model.tol
        # max_iter counts the iterations of all the starts
        with pytest.warns(UserWarning, match="did not converge"):
            short = clone(model).set_params(max_iter=model.n_iter_ - 1).fit(X, y)
        assert short.n_iter_ == model.n_iter_ - 1


def test_l1_logistic_regression_warns_when_it_stops_early():
    X, y = small_problem()
    with pytest.warns(UserWarning, match="did not converge in 3 iterations"):
        lm.LogisticRegression(l1_ratio=1.0, max_iter=3).fit(X, y)


# ---------------------------------------------------------------------------
# Ridge and RidgeClassifier
# ---------------------------------------------------------------------------

def closed_form(X, Y, alpha, weight, fit_intercept):
    """Ridge as ordinary least squares with one extra row for each penalty term."""
    n, d = X.shape
    root = np.sqrt(weight)[:, None]
    columns = np.hstack([X, np.full((n, 1), float(fit_intercept))])
    penalty = np.sqrt(alpha) * np.eye(d, d + 1)
    solution = np.linalg.lstsq(np.vstack([columns * root, penalty]),
                               np.vstack([Y * root, np.zeros((d, Y.shape[1]))]), rcond=None)[0]
    return solution[:-1].T, solution[-1]


@pytest.mark.parametrize("direct_side", [1000, 0], ids=["direct", "conjugate gradients"])
@pytest.mark.parametrize("shape", [(80, 30), (30, 80)])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_ridge_equals_the_closed_form(monkeypatch, direct_side, shape, weighted, fit_intercept):
    monkeypatch.setattr(_ridge, "_DIRECT_SIDE", direct_side)
    rng = np.random.RandomState(0)
    X = (rng.randn(*shape) + 1) * (rng.rand(*shape) < 0.25)
    Y = rng.randn(shape[0], 3) + 5
    weight = rng.rand(shape[0]) * 3 if weighted else np.ones(shape[0])
    coef, intercept = closed_form(X, Y, 0.7, weight, fit_intercept)
    for data in (X, sp.csr_matrix(X), sp.csr_array(X)):
        model = lm.Ridge(alpha=0.7, fit_intercept=fit_intercept)
        model.fit(data, Y, sample_weight=weight if weighted else None)
        np.testing.assert_allclose(model.coef_, coef, atol=1e-8)
        np.testing.assert_allclose(model.intercept_, intercept, atol=1e-8)
        model.fit(data, Y[:, 0], sample_weight=weight if weighted else None)
        assert model.coef_.shape == (shape[1],)
        np.testing.assert_allclose(model.coef_, coef[0], atol=1e-8)


@pytest.mark.parametrize("n_classes", [2, 4])
@pytest.mark.parametrize("shape", [(150, 60), (60, 200)])
@pytest.mark.parametrize("direct_side", [1000, 0])
def test_ridge_classifier_on_csr_equals_scikit_learn(monkeypatch, direct_side, shape, n_classes):
    monkeypatch.setattr(_ridge, "_DIRECT_SIDE", direct_side)
    X, y = make_text(*shape, n_classes)
    names = np.array(["a", "b", "c", "d"])[y]
    theirs = sk.RidgeClassifier(solver="svd").fit(X.toarray(), names)
    for data in (X, X.toarray()):
        ours = lm.RidgeClassifier().fit(data, names)
        np.testing.assert_allclose(ours.coef_, np.atleast_2d(theirs.coef_), atol=1e-8)
        np.testing.assert_allclose(ours.decision_function(data),
                                   theirs.decision_function(X.toarray()), atol=1e-8)
        np.testing.assert_array_equal(ours.predict(data), theirs.predict(X.toarray()))


def test_a_large_ridge_system_is_solved_without_its_gram_matrix():
    X, y = make_text(3000, 2500, 6)
    model = lm.RidgeClassifier()
    peak = traced_peak(lambda: model.fit(X, y))
    assert peak < 2500 ** 2 * 8 / 4             # a Gram matrix takes 50 MB
    dense = X.toarray()
    centred = dense - dense.mean(axis=0)
    T = signs(y, 6)
    residual = centred.T @ (T - T.mean(axis=0) - centred @ model.coef_.T) - model.coef_.T
    assert np.abs(residual).max() < 1e-7        # the slope of the objective


def test_ridge_without_a_penalty_fits_wide_sparse_data_exactly():
    rng = np.random.RandomState(0)
    X, y = sp.csr_matrix(rng.randn(20, 50) * (rng.rand(20, 50) < 0.25)), rng.randn(20)
    model = lm.Ridge(alpha=0.0).fit(X, y)
    np.testing.assert_allclose(model.predict(X), y, atol=1e-7)
    # two equal rows: many solutions, and the solver gives the shortest one
    X, y = sp.csr_matrix(np.round(X.toarray()[np.r_[:20, 0]])), y[np.r_[:20, 0]]
    model = lm.Ridge(alpha=0.0).fit(X, y)
    dense = X.toarray()
    shortest = np.linalg.pinv(dense - dense.mean(axis=0)) @ (y - y.mean())
    np.testing.assert_allclose(model.coef_, shortest, atol=1e-6)


def test_ridge_on_a_filled_csr_matrix_with_a_large_offset():
    rng = np.random.RandomState(0)
    X, y = np.round(rng.randn(40, 5) * 64) / 64, rng.randn(40)
    offset = X + 2.0 ** 30          # exact, and far above the spread of a column
    expected = lm.Ridge().fit(X, y)
    model = lm.Ridge().fit(sp.csr_matrix(offset), y)
    np.testing.assert_allclose(model.coef_, expected.coef_, rtol=1e-6)


@pytest.mark.parametrize("shape, filled, power", [
    ((1050, 1100), 0.1, 6), ((150, 200), 1.0, 6), ((400, 600), 1.0, 4.5)],
    ids=["conjugate gradients", "dense", "dense, smaller range"])
def test_ridge_on_columns_of_very_different_scales(shape, filled, power):
    rng = np.random.default_rng(0)
    X = rng.normal(size=shape) * (rng.random(shape) < filled) * 10.0 ** rng.uniform(-power, power, shape[1])
    y = rng.normal(size=shape[0]) + X[:, 0] / np.abs(X[:, 0]).max()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        model = lm.Ridge().fit(sp.csr_array(X) if filled < 1 else X, y)
    # least squares on scaled columns, which does not square the scales
    A = X - X.mean(axis=0)
    rows = np.vstack([A, np.eye(shape[1])])
    norms = np.linalg.norm(rows, axis=0)
    Q, R = np.linalg.qr(rows / norms)
    expected = np.linalg.solve(R, Q[:shape[0]].T @ (y - y.mean())) / norms
    np.testing.assert_allclose(A @ model.coef_, A @ expected, atol=1e-7)


@pytest.mark.parametrize("shape", [(100, 60), (60, 100)])
def test_ridge_warns_when_no_solver_reaches_the_solution(monkeypatch, shape):
    monkeypatch.setattr(_ridge, "_DIRECT_SIDE", 0)
    monkeypatch.setattr(_ridge, "_CG_MAX_ITER", 2)
    X, y = make_text(*shape, 2)
    solved = lm.Ridge().fit(X, y)               # by the direct solver
    np.testing.assert_allclose(solved.coef_, lm.Ridge().fit(X.toarray(), y).coef_, atol=1e-10)
    monkeypatch.setattr(_ridge, "_FALLBACK_SIDE", 0)
    with pytest.warns(UserWarning, match="ridge solver did not converge"):
        lm.Ridge().fit(X, y)


def test_ridge_warns_when_an_exact_system_is_singular_or_too_large(monkeypatch):
    X, y = make_text(60, 100, 2)
    with monkeypatch.context() as patch:
        patch.setattr(_ridge, "_CG_MAX_ITER", 2)
        with pytest.warns(UserWarning, match="ridge solver did not converge"):
            lm.Ridge(alpha=0.0).fit(X, y)
    monkeypatch.setattr(_ridge, "_FALLBACK_SIDE", 0)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(150, 200)) * 10.0 ** rng.uniform(-6, 6, 200)
    with pytest.warns(UserWarning, match="ridge solver did not converge"):
        lm.Ridge().fit(X, rng.normal(size=150))


@pytest.mark.parametrize("n_targets", [1, 3])
def test_ridge_with_a_constant_target_has_zero_weights(monkeypatch, n_targets):
    monkeypatch.setattr(_ridge, "_DIRECT_SIDE", 0)
    X, _ = make_text(100, 60, 2)
    Y = np.full((100, n_targets), 4.0)
    if n_targets > 1:
        Y[:, 1] = X[:, 0].toarray().ravel()     # one column that needs iterations
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        model = lm.Ridge().fit(X, Y)
    np.testing.assert_allclose(np.atleast_2d(model.coef_)[0], 0, atol=1e-12)
    np.testing.assert_allclose(np.atleast_1d(model.intercept_)[0], 4.0)


# ---------------------------------------------------------------------------
# Memory and saved models
# ---------------------------------------------------------------------------

WIDE = {
    "SGDClassifier": lambda: lm.SGDClassifier(max_iter=2, random_state=0),
    "SGDClassifier-l1": lambda: lm.SGDClassifier(max_iter=2, penalty="l1", random_state=0),
    "SGDRegressor": lambda: lm.SGDRegressor(max_iter=2, learning_rate="invscaling"),
    "Perceptron": lambda: lm.Perceptron(max_iter=2, random_state=0),
    "LogisticRegression-l1": lambda: lm.LogisticRegression(max_iter=3, l1_ratio=1.0),
    "Ridge": lm.Ridge,
    "RidgeClassifier": lm.RidgeClassifier,
}


@pytest.mark.filterwarnings("ignore:LogisticRegression did not converge")
@pytest.mark.parametrize("name", WIDE)
def test_wide_csr_input_stays_sparse(name):
    n, d = 5000, 200_000            # 8 GB as a dense array
    rng = np.random.RandomState(0)
    X = sp.csr_matrix((rng.rand(10 * n), (np.repeat(np.arange(n), 10), rng.randint(0, d, 10 * n))),
                      shape=(n, d))
    y = np.arange(n) % 3
    peak = traced_peak(lambda: WIDE[name]().fit(X, y).predict(X))
    # some copies of the weights, 4.8 MB for three classes; L-BFGS-B keeps 20 of twice that
    assert peak < (600e6 if name == "LogisticRegression-l1" else 60e6), peak


NEW_SGD = ["penalty", "l1_ratio", "eta0", "power_t", "n_iter_no_change", "t_", "step_cut_"]
OLD_STATE = {
    lm.SGDClassifier: (NEW_SGD, {"learning_rate": 0.01, "random_state": 0}),
    lm.SGDRegressor: (NEW_SGD, {"random_state": 0}),
    lm.Perceptron: (["tol", "n_iter_no_change", "n_iter_"], {"random_state": 0}),
    lm.LogisticRegression: (["l1_ratio"], {}),
}


@pytest.mark.parametrize("cls", OLD_STATE, ids=lambda c: c.__name__)
def test_a_model_saved_before_the_new_options_works(cls, tmp_path):
    X, y = small_problem(2)
    missing, params = OLD_STATE[cls]
    model = cls(**params).fit(X, y)
    expected = model.predict(X)
    for name in missing:
        del model.__dict__[name]
    np.testing.assert_array_equal(model.predict(X), expected)
    assert cls.__name__ in repr(model)
    assert np.isfinite(clone(model).fit(X, y).coef_).all()
    nupyml.save(model, tmp_path / "model.npz")
    np.testing.assert_array_equal(nupyml.load(tmp_path / "model.npz").predict(X), expected)
    if hasattr(model, "partial_fit"):
        model.partial_fit(X, y)
        assert model.t_ == len(X)


@pytest.mark.parametrize("model", [
    lm.SGDClassifier(loss="log", penalty="elasticnet", random_state=0),
    lm.Perceptron(random_state=0), lm.LogisticRegression(l1_ratio=1.0)],
    ids=lambda m: type(m).__name__)
def test_save_and_load_keep_a_multiclass_model(model, tmp_path):
    X, y = small_problem(3)
    model.fit(X, y)
    nupyml.save(model, tmp_path / "model.npz")
    loaded = nupyml.load(tmp_path / "model.npz")
    np.testing.assert_array_equal(loaded.decision_function(X), model.decision_function(X))
