"""Online linear learners: scikit-learn numbers, numerical optima, mistake bound.

The passive-aggressive weights are stored numbers of scikit-learn 1.7.2
(``PassiveAggressiveClassifier`` and ``Regressor``, ``C=0.3``,
``fit_intercept=False``, ``shuffle=False``, three passes); later versions
remove these classes.
"""
import numpy as np
import pytest
import scipy.optimize
import scipy.sparse as sp
from scipy.stats import norm

from nupyml.linear_model import (AROWClassifier, PassiveAggressiveClassifier,
                                 PassiveAggressiveRegressor, SCWClassifier,
                                 WinnowClassifier)
from nupyml.utils.estimator_checks import check_estimator

X = np.array([[1.8, 0., 0., -1.9], [0., 0., -0.1, 0.], [0., 0., -1.3, 0.9],
              [0.9, 1.7, 0., -0.4], [0., -1.5, 0., -1.1], [0., 0., 1.5, 0.],
              [-1., -0.7, 0.6, -0.2], [-0.8, 0., 0., 0.], [0., 0., 0., -2.4],
              [0., -1., 1.1, -0.1]])
Y3 = np.array([0, 1, 1, 0, 1, 0, 0, 1, 2, 2])
YR = np.array([-1., 0.9, -0.2, 1.8, 0.5, 0.7, 0.6, 0.2, -1.4, 1.4])
CLASSIFIERS = [PassiveAggressiveClassifier, AROWClassifier, SCWClassifier,
               WinnowClassifier]


@pytest.mark.parametrize("variant, binary, multi", [
    ("pa1", [-0.73760341, -0.96228003, -0.6781124, -0.44666667],
     [[0.73760341, 0.96228003, 0.6781124, 0.44666667],
      [-0.23350106, -0.60211776, -1.54563125, 0.41666667],
      [-0.0677923, 0.07632286, 0.36, -0.43316053]]),
    ("pa2", [-0.41916774, -0.83697271, -0.50175676, -0.3480064],
     [[0.41916774, 0.83697271, 0.50175676, 0.3480064],
      [-0.39879905, -0.39036124, -1.35726554, 0.37628433],
      [0.39475183, -0.14641884, 0.11713038, -0.27043516]])])
def test_passive_aggressive_matches_scikit_learn(variant, binary, multi):
    model = PassiveAggressiveClassifier(C=0.3, variant=variant, shuffle=False,
                                        fit_intercept=False, max_iter=3)
    np.testing.assert_allclose(model.fit(sp.csr_matrix(X), Y3 > 0).coef_[0], binary)
    np.testing.assert_allclose(model.fit(X, Y3).coef_, multi)


@pytest.mark.parametrize("variant, want", [
    ("pa1", [-0.125, -0.56350095, 0.717576, 0.52834545]),
    ("pa2", [0.11048376, -0.18976299, 0.83494583, 0.40277664])])
def test_passive_aggressive_regressor_matches_scikit_learn(variant, want):
    model = PassiveAggressiveRegressor(C=0.3, variant=variant, shuffle=False,
                                       fit_intercept=False, max_iter=3)
    np.testing.assert_allclose(model.fit(sp.csr_matrix(X), YR).coef_, want)


def test_plain_passive_aggressive_reaches_the_margin():
    x = np.array([[3.0, 0.0, 4.0]])
    model = PassiveAggressiveClassifier(variant="pa", shuffle=False)
    model.partial_fit(x, ["yes"], classes=["no", "yes"])
    # one step: loss 1, |x|^2 + 1 for the bias = 26
    np.testing.assert_allclose(model.coef_[0], x[0] / 26)
    np.testing.assert_allclose(model.decision_function(x), [1.0])
    reg = PassiveAggressiveRegressor(variant="pa", epsilon=0.5).partial_fit(x, [3.0])
    np.testing.assert_allclose(reg.predict(x), [2.5])
    with pytest.raises(ValueError, match="variant"):
        PassiveAggressiveClassifier(variant="pa3").fit(X, Y3)


def _gaussian_optimum(x, penalty, mu0, var0):
    """Minimise KL(N(mu, var) || N(mu0, var0)) + penalty for one weight."""
    def objective(theta):
        mu, var = theta[0], np.exp(theta[1])
        kl = 0.5 * (np.log(var0 / var) + var / var0 + (mu - mu0) ** 2 / var0 - 1)
        return kl + penalty(mu * x, x ** 2 * var)
    res = scipy.optimize.minimize(objective, [mu0, np.log(var0)], method="Nelder-Mead",
                                  options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 4000})
    return res.x[0], np.exp(res.x[1])


@pytest.mark.parametrize("model, penalty", [
    (AROWClassifier(r=0.7),
     lambda m, v: (max(0, 1 - m) ** 2 + v) / (2 * 0.7)),
    (SCWClassifier(C=10.0, eta=0.9),
     lambda m, v: 10.0 * max(0, norm.ppf(0.9) * np.sqrt(v) - m)),
    (SCWClassifier(C=0.2, eta=0.9),
     lambda m, v: 0.2 * max(0, norm.ppf(0.9) * np.sqrt(v) - m)),
    (SCWClassifier(C=0.6, eta=0.8, variant="scw2"),
     lambda m, v: 0.6 * max(0, norm.ppf(0.8) * np.sqrt(v) - m) ** 2)])
def test_confidence_update_is_the_optimum(model, penalty):
    model.set_params(fit_intercept=False, shuffle=False)
    mu, var = 0.0, 1.0
    for x in (2.0, 0.5, 1.5):
        model.partial_fit([[x]], [1], classes=[0, 1])
        mu, var = _gaussian_optimum(x, penalty, mu, var)
        np.testing.assert_allclose([model.coef_[0, 0], model.sigma_[0, 0]],
                                   [mu, var], rtol=1e-5)


@pytest.mark.parametrize("cls", [AROWClassifier, SCWClassifier])
def test_confidence_bias_is_one_more_feature(cls):
    with_bias = cls(shuffle=False, max_iter=2).fit(X, Y3)
    column = cls(shuffle=False, max_iter=2, fit_intercept=False).fit(
        np.column_stack([X, np.ones(len(X))]), Y3)
    np.testing.assert_allclose(with_bias.coef_, column.coef_[:, :-1])
    np.testing.assert_allclose(with_bias.intercept_, column.coef_[:, -1])
    np.testing.assert_allclose(with_bias.intercept_sigma_, column.sigma_[:, -1])


def test_winnow_hand_trace():
    model = WinnowClassifier(threshold=2.5, shuffle=False)
    # w'x = 2 is not above 2.5: a missed positive doubles the present weights
    model.partial_fit([[1, 0, 1, 0]], ["p"], classes=["n", "p"])
    assert model.coef_.tolist() == [[2, 1, 2, 1]]
    # w'x = 3 is above 2.5: a false positive halves them
    model.partial_fit([[0, 1, 1, 0]], ["n"])
    assert model.coef_.tolist() == [[2, 0.5, 1, 1]]
    model.partial_fit([[1, 0, 1, 0]], ["p"])   # 3 > 2.5, no mistake
    assert model.coef_.tolist() == [[2, 0.5, 1, 1]]
    assert model.intercept_.tolist() == [-2.5]


def test_winnow_stays_inside_the_mistake_bound():
    rng = np.random.RandomState(0)
    n, r = 200, 3
    data = (rng.uniform(size=(3000, n)) < 0.15).astype(float)
    target = data[:, :r].any(axis=1).astype(int)
    model = WinnowClassifier().partial_fit(data[:1], target[:1], classes=[0, 1])
    mistakes = 0
    for row, label in zip(data, target):
        mistakes += model.predict(row[None])[0] != label
        model.partial_fit(row[None], [label])
    # counting argument of Littlestone, theta = n/2, alpha = 2: a relevant
    # weight is never halved, so promotions u <= r (1 + log2 theta); the sum of
    # the weights stays positive, so demotions <= 2 n / theta + 2 u
    u = r * (1 + np.log2(n / 2))
    assert mistakes <= u + 4 + 2 * u


@pytest.mark.parametrize("cls", CLASSIFIERS + [PassiveAggressiveRegressor])
def test_sparse_input_is_never_made_dense(cls, monkeypatch):
    rng = np.random.RandomState(0)
    n, d = 300, 500_000
    stored = 10
    S = sp.csr_matrix((rng.uniform(0.5, 1.5, n * stored), rng.randint(d, size=n * stored),
                       np.arange(0, n * stored + 1, stored)), shape=(n, d))
    S.sum_duplicates()
    y = rng.randint(3, size=n)
    for name in ("toarray", "todense"):
        for kind in (sp.csr_matrix, sp.csc_matrix, sp.coo_matrix):
            monkeypatch.setattr(kind, name, None)
    model = cls(max_iter=2, random_state=0).fit(S, y)
    assert model.predict(S).shape == (n,)
    before = S.data.copy()
    model.partial_fit(S, y)
    np.testing.assert_array_equal(S.data, before)


@pytest.mark.parametrize("cls", CLASSIFIERS)
def test_learns_labels_of_any_kind_in_chunks(cls):
    rng = np.random.RandomState(0)
    y = np.repeat([0, 1, 2], 40)
    data = (rng.uniform(size=(120, 12)) < 0.1).astype(float)
    data[:, :3] = 0
    data[np.arange(120), y] = 1.0
    names = np.array(["stop", "ask", "play"])[y]
    model = cls(random_state=0).fit(data, names)
    assert list(model.classes_) == ["ask", "play", "stop"]
    assert (model.predict(data) == names).mean() > 0.95
    chunked = cls(shuffle=False, max_iter=1).partial_fit(
        data[::2], names[::2], classes=["stop", "play", "ask"])
    chunked.partial_fit(data[1::2], names[1::2])
    whole = cls(shuffle=False, max_iter=1).fit(np.vstack([data[::2], data[1::2]]),
                                               np.r_[names[::2], names[1::2]])
    np.testing.assert_allclose(chunked.coef_, whole.coef_)
    binary = cls(random_state=0).fit(data, np.where(y == 0, 1, -1))
    assert set(binary.predict(data)) == {-1, 1}


@pytest.mark.parametrize("cls", CLASSIFIERS)
def test_edge_input(cls):
    with pytest.raises(ValueError, match="two classes"):
        cls().fit(X, np.zeros(len(X)))
    with pytest.raises(ValueError, match="classes must be passed"):
        cls().partial_fit(np.abs(X), Y3)
    model = cls(random_state=0).fit(np.abs(X), Y3)
    with pytest.raises(ValueError, match="features"):
        model.partial_fit(np.zeros((1, 9)), [0])
    with pytest.raises(ValueError, match="unseen"):
        model.partial_fit(np.abs(X[:1]), [7])
    zero = cls(random_state=0).fit(np.zeros((4, 3)), [0, 1, 0, 1])
    assert np.isfinite(zero.coef_).all()


@pytest.mark.parametrize("cls", CLASSIFIERS + [PassiveAggressiveRegressor])
def test_check_estimator(cls):
    check_estimator(cls())


def test_winnow_count_is_the_exponent():
    model = WinnowClassifier(alpha=3.0, threshold=100.0)
    model.partial_fit([[2, 1, 0]], ["p"], classes=["n", "p"])
    assert model.coef_.tolist() == [[9, 3, 1]]


@pytest.mark.parametrize("cls", CLASSIFIERS + [PassiveAggressiveRegressor])
def test_shuffle_uses_the_seed(cls):
    data, target = np.abs(X), Y3 > 0
    a = cls(random_state=0, max_iter=2).fit(data, target)
    b = cls(random_state=3, max_iter=2).fit(data, target)
    assert not np.array_equal(a.coef_, b.coef_)


@pytest.mark.parametrize("model", [
    PassiveAggressiveClassifier(C=-1), AROWClassifier(r=-1), SCWClassifier(C=0),
    WinnowClassifier(alpha=1), PassiveAggressiveClassifier(max_iter=0),
    AROWClassifier(max_iter=0), SCWClassifier(max_iter=0), WinnowClassifier(max_iter=0),
    PassiveAggressiveRegressor(max_iter=0), PassiveAggressiveRegressor(C=0)])
def test_parameters_without_meaning(model):
    with pytest.raises(ValueError, match="must be"):
        model.fit(np.abs(X), Y3 > 0)


@pytest.mark.parametrize("cls", CLASSIFIERS)
def test_other_classes_in_a_second_call(cls):
    model = cls().partial_fit(np.abs(X), Y3, classes=[0, 1, 2])
    model.partial_fit(np.abs(X), Y3, classes=[2, 1, 0])
    with pytest.raises(ValueError, match="differ"):
        model.partial_fit(np.abs(X), Y3, classes=[0, 1, 2, 3])
