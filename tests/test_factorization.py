"""Stability and labels of the factorization recommenders."""
import numpy as np
import pytest

from nupyml.recommend import (SVDpp, FactorizationMachine, MatrixFactorization,
                              factorization)
from nupyml.recommend.factorization import _check_finite


def brute_force(theta, x, d, k):
    """The FM prediction as a loop over all pairs of features."""
    w0, w, V = theta[0], theta[1:d + 1], theta[d + 1:].reshape(d, k)
    out = w0 + w @ x
    for i in range(d):
        for j in range(i + 1, d):
            out += (V[i] @ V[j]) * x[i] * x[j]
    return out


def data(seed=0, scale=12.0, n=90):
    rng = np.random.RandomState(seed)
    X = rng.uniform(0, scale, (n, 4))
    y = (X[:, 0] - X[:, 1] + 0.1 * X[:, 2] * X[:, 3]) / scale
    return X, y


@pytest.mark.parametrize("task,curvature,target", [("regression", 1.0, 2.0),
                                                   ("classification", 0.25, 1)])
def test_one_step_is_the_damped_gradient_step(task, curvature, target):
    d, k, lr, reg = 4, 3, 0.05, 0.1
    x = np.array([3.0, -1.0, 2.0, 0.5])
    start = np.r_[np.zeros(d + 1),
                  np.random.RandomState(0).normal(0, 0.1, size=(d, k)).ravel()]
    if task == "classification":
        # two samples of two classes give two steps; take the first one only
        X, y = np.array([x, x]), np.array([0, 1])
        first = np.random.RandomState(0)
        first.normal(0, 0.1, size=(d, k))
        target = y[first.permutation(2)[0]]
    else:
        X, y = x[None], np.array([target])
    eye = np.eye(len(start)) * 1e-6
    J = np.array([(brute_force(start + e, x, d, k) - brute_force(start - e, x, d, k)) / 2e-6
                  for e in eye])
    pred = brute_force(start, x, d, k)
    err = (1 / (1 + np.exp(-pred)) if task == "classification" else pred) - target
    step = lr / (1 + lr * (reg + curvature * J @ J))
    expected = start - step * (err * J + reg * np.r_[0.0, start[1:]])
    if task == "classification":
        x2_pred = brute_force(expected, x, d, k)
        J2 = np.array([(brute_force(expected + e, x, d, k)
                        - brute_force(expected - e, x, d, k)) / 2e-6 for e in eye])
        err2 = 1 / (1 + np.exp(-x2_pred)) - (1 - target)
        expected = expected - lr / (1 + lr * (reg + curvature * J2 @ J2)) * (
            err2 * J2 + reg * np.r_[0.0, expected[1:]])
    fm = FactorizationMachine(n_factors=k, learning_rate=lr, reg=reg, n_epochs=1,
                              task=task, random_state=0).fit(X, y)
    assert np.allclose(np.r_[fm.w0_, fm.w_, fm.V_.ravel()], expected, rtol=1e-6)


@pytest.mark.parametrize("scale", [12.0, 100.0, 10000.0])
@pytest.mark.parametrize("seed", range(5))
def test_unscaled_features_do_not_diverge(scale, seed):
    X, y = data(scale=scale)
    pred = FactorizationMachine(random_state=seed).fit(X, y).predict(X)
    assert np.isfinite(pred).all()
    assert np.mean((pred - y) ** 2) < np.var(y)


def test_a_fit_that_diverges_raises():
    X, y = data()
    with pytest.raises(ValueError, match="diverged"):
        FactorizationMachine(random_state=0).fit(X, y * 1e200)


@pytest.mark.parametrize("cls", [MatrixFactorization, SVDpp])
def test_large_ratings_do_not_diverge(cls):
    rng = np.random.RandomState(1)
    user, item = rng.normal(size=20), rng.normal(size=15)
    triples = [(u, i, 500 + 100 * (user[u] + item[i])) for u in range(20) for i in range(15)]
    model = cls(random_state=0).fit(triples)
    ratings = np.array([r for _, _, r in triples])
    pred = np.array([model.predict(u, i) for u, i, _ in triples])
    assert np.mean((pred - ratings) ** 2) < 0.1 * np.var(ratings)


@pytest.mark.parametrize("cls", [MatrixFactorization, SVDpp])
def test_ratings_that_overflow_raise(cls):
    with pytest.raises(ValueError, match="diverged"):
        cls(random_state=0).fit([(u, i, (u - i) * 1e300) for u in range(5) for i in range(5)])


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_check_finite_reads_each_parameter(value):
    for bad in range(3):
        parameters = [np.zeros(2) for _ in range(3)]
        parameters[bad][1] = value
        with pytest.raises(ValueError, match="SVDpp diverged"):
            _check_finite(SVDpp(), *parameters)


@pytest.mark.parametrize("learning_rate,reg", [(0.01, 210.0), (1.0, 2.1), (1.0, 50.0)])
def test_a_strong_l2_does_not_diverge(learning_rate, reg):
    X, y = data(scale=1.0)
    y = y - y.mean()
    fm = FactorizationMachine(learning_rate=learning_rate, reg=reg, random_state=0)
    assert np.mean((fm.fit(X, y).predict(X) - y) ** 2) < 1.1 * np.var(y)


def test_the_step_does_not_change_the_strength_of_l2():
    """With one feature the loss does not move V, so only the L2 term does."""
    fm = FactorizationMachine(n_factors=1, learning_rate=0.5, reg=0.1, n_epochs=1,
                              random_state=0)
    fm.fit([[3.0]], [5.0])
    assert np.isclose(fm.V_[0, 0], np.random.RandomState(0).normal(0, 0.1)
                      * (1 - 0.05 / (1 + 0.5 * (0.1 + 10))))


def test_regression_has_no_predict_proba():
    X, y = data()
    fm = FactorizationMachine(n_epochs=1, random_state=0).fit(X, y)
    assert not hasattr(fm, "predict_proba")


def two_classes(labels):
    X, y = data(scale=2.0)
    return X, np.asarray(labels)[(y > np.median(y)).astype(int)]


@pytest.mark.parametrize("labels", [[2, 5], [-1, 1], ["no", "yes"]])
def test_labels_other_than_0_and_1(labels):
    X, y = two_classes(labels)
    fm = FactorizationMachine(task="classification", random_state=0).fit(X, y)
    X01, y01 = two_classes([0, 1])
    ref = FactorizationMachine(task="classification", random_state=0).fit(X01, y01)
    assert list(fm.classes_) == labels
    assert np.array_equal(fm.predict(X), np.asarray(labels)[ref.predict(X01)])
    assert np.array_equal(fm.predict_proba(X), ref.predict_proba(X01))
    assert np.mean(fm.predict(X) == y) > 0.8


def test_probabilities_follow_classes():
    X, y = two_classes(["no", "yes"])
    fm = FactorizationMachine(task="classification", random_state=0).fit(X, y)
    assert np.array_equal(fm.classes_[fm.predict_proba(X).argmax(axis=1)], fm.predict(X))


@pytest.mark.parametrize("n_classes", [1, 3])
def test_classification_needs_two_classes(n_classes):
    X, _ = data()
    with pytest.raises(ValueError, match="two classes"):
        FactorizationMachine(task="classification").fit(X, np.arange(len(X)) % n_classes)


def test_a_model_saved_without_classes_predicts_0_and_1():
    X, y = two_classes([0, 1])
    fm = FactorizationMachine(task="classification", random_state=0).fit(X, y)
    expected = fm.predict(X)
    del fm.classes_
    assert np.array_equal(fm.predict(X), expected)


def test_a_regression_refit_drops_classes():
    X, y = two_classes([0, 1])
    fm = FactorizationMachine(task="classification", n_epochs=1).fit(X, y)
    fm.set_params(task="regression").fit(X, y)
    assert not hasattr(fm, "classes_")


def test_a_nan_label_is_refused():
    X, y = two_classes([0.0, np.nan])
    with pytest.raises(ValueError):
        FactorizationMachine(task="classification", n_epochs=1).fit(X, y)


@pytest.mark.parametrize("model,names", [
    (MatrixFactorization(n_epochs=1), "user_bias_ item_bias_ P_ Q_"),
    (SVDpp(n_epochs=1), "user_bias_ item_bias_ P_ Q_ Y_"),
    (FactorizationMachine(n_epochs=1), "w0_ w_ V_")])
def test_each_fitted_parameter_is_checked(monkeypatch, model, names):
    seen = []
    monkeypatch.setattr(factorization, "_check_finite", lambda _, *p: seen.extend(p))
    if isinstance(model, FactorizationMachine):
        model.fit(*data())
    else:
        model.fit([(u, i, 1.0 + u % 3) for u in range(4) for i in range(3)])
    assert [id(p) for p in seen] == [id(getattr(model, n)) for n in names.split()]
