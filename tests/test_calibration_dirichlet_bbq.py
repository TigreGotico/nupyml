"""Dirichlet calibration, BBQ and conformal risk control."""
import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression

from nupyml import calibration as nc
from nupyml.base import clone


def _data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    truth = rng.dirichlet([1, 1, 1], n)
    y = np.array([rng.choice(3, p=p) for p in truth])
    return softmax(3 * np.log(truth), axis=1), truth, y  # overconfident


def test_dirichlet_without_penalty_is_multinomial_regression_on_logs():
    probs, truth, y = _data()
    got = nc.DirichletCalibration(reg_lambda=0).fit(probs, y).transform(probs)
    logs = np.log(np.clip(probs, 1e-12, None))
    ref = LogisticRegression(C=np.inf, tol=1e-10, max_iter=10_000).fit(logs, y)
    assert got == pytest.approx(ref.predict_proba(logs), abs=1e-4)
    # the true correction is a power 1/3
    assert np.abs(got - truth).mean() < 0.3 * np.abs(probs - truth).mean()


def test_dirichlet_penalty_shrinks_off_diagonal_and_intercept():
    probs, _, y = _data()
    free = nc.DirichletCalibration(reg_lambda=0).fit(probs, y)
    held = nc.DirichletCalibration(reg_lambda=100).fit(probs, y)
    off = ~np.eye(3, dtype=bool)
    assert np.abs(held.coef_[off]).max() < 0.01 < np.abs(free.coef_[off]).max()
    assert np.abs(held.intercept_).max() < 0.01
    assert np.diag(held.coef_).min() > 0.2


def test_dirichlet_contract_and_input():
    probs, _, y = _data(100)
    model = clone(nc.DirichletCalibration(reg_mu=0.5)).fit(probs, y + 5)
    assert model.reg_mu == 0.5 and list(model.classes_) == [5, 6, 7]
    assert model.transform(probs).sum(axis=1) == pytest.approx(1)
    with pytest.raises(ValueError, match="columns"):
        model.transform(probs[:, :2])
    with pytest.raises(ValueError):
        nc.DirichletCalibration().fit([[0.5, 0.5], [0.2, 0.8]], [0, 0])
    with pytest.raises(ValueError):
        nc.DirichletCalibration().fit([[-0.5, 1.5], [0.2, 0.8]], [0, 1])


def test_bbq_is_the_weighted_average_of_binnings():
    rng = np.random.default_rng(1)
    s = rng.random(27)
    y = (rng.random(27) < s).astype(int)
    model = nc.BBQCalibration(C=2).fit(s, y)
    assert model.n_bins_ == [1, 2, 3, 4, 5, 6]
    query = np.array([0.0, 0.31, 0.77, 1.0])
    scores, outputs = [], []
    for bins in range(1, 7):
        cuts = np.quantile(s, np.arange(1, bins) / bins)
        edges = np.r_[0, cuts, 1]
        which = lambda v: int((v >= cuts).sum())
        seen, hits, like = np.zeros(bins), np.zeros(bins), 1.0
        size = 2 / bins
        mid = (edges[:-1] + edges[1:]) / 2
        # the marginal likelihood as a product of one-step predictions
        for v, label in zip(s, y):
            b = which(v)
            p = (hits[b] + size * mid[b]) / (seen[b] + size)
            like *= p if label else 1 - p
            seen[b] += 1
            hits[b] += label
        scores.append(like)
        outputs.append([(hits[which(q)] + size * mid[which(q)])
                        / (seen[which(q)] + size) for q in query])
    expected = np.array(scores) @ np.array(outputs) / np.sum(scores)
    assert model.weights_ == pytest.approx(np.array(scores) / np.sum(scores))
    assert model.transform(query) == pytest.approx(expected)


def test_bbq_edges():
    one = nc.BBQCalibration().fit([0.4], [1])
    assert 0.5 < one.transform([0.4])[0] < 1
    constant = nc.BBQCalibration().fit(np.full(50, 0.3), np.arange(50) % 2)
    assert constant.transform([0.3]) == pytest.approx([0.5], abs=0.02)
    for scores, y in (([1.5], [1]), ([0.5], [2]), ([], [])):
        with pytest.raises(ValueError):
            nc.BBQCalibration().fit(scores, y)


def test_conformal_risk_control_formula():
    losses = np.array([[1, 1, 0], [1, 0, 0], [1, 0, 0], [0, 0, 0]], float)
    lambdas = [0.1, 0.2, 0.3]
    # bounds (sum + 1) / 5: 0.8, 0.4, 0.2
    assert nc.conformal_risk_control(losses, lambdas, 0.4) == 0.2
    assert nc.conformal_risk_control(losses, lambdas, 0.39) == 0.3
    with pytest.raises(ValueError, match="no lambda"):
        nc.conformal_risk_control(losses, lambdas, 0.1)
    with pytest.raises(ValueError, match="rise"):
        nc.conformal_risk_control(losses[:, ::-1], lambdas, 0.5)


@pytest.mark.parametrize("lambdas", [
    [0.1, np.nan, 0.3], [np.nan, 0.2, 0.3], [0.1, 0.2, np.nan],
    [0.1, np.inf, np.inf]])
def test_conformal_risk_control_refuses_lambdas_that_do_not_rise(lambdas):
    losses = np.array([[1, 1, 0], [0, 0, 0]], float)
    with pytest.raises(ValueError, match="lambdas must rise"):
        nc.conformal_risk_control(losses, lambdas, 0.5)


def test_conformal_risk_control_refuses_a_single_nan_lambda():
    with pytest.raises(ValueError, match="lambdas must rise"):
        nc.conformal_risk_control(np.zeros((4, 1)), [np.nan], 0.5)


def test_conformal_risk_control_holds_on_new_items():
    rng = np.random.default_rng(0)
    lambdas = np.linspace(0, 1, 201)
    risks = []
    for _ in range(2000):
        x = rng.random(21)
        losses = (x[:, None] > lambdas[None, :]).astype(float)
        chosen = nc.conformal_risk_control(losses[:-1], lambdas, 0.2)
        risks.append(float(x[-1] > chosen))
    assert np.mean(risks) <= 0.2 + 0.02
    assert np.mean(risks) >= 0.12


def test_dirichlet_minimises_the_penalised_log_loss():
    probs, _, y = _data(200)
    logs = np.log(np.clip(probs, 1e-12, None))
    off = ~np.eye(3, dtype=bool)

    def loss(theta):
        w, c = theta[:9].reshape(3, 3), theta[9:]
        z = logs @ w.T + c
        nll = -(z[np.arange(len(y)), y] - logsumexp(z, axis=1)).mean()
        return nll + 0.5 * (w[off] ** 2).sum() / 6 + 2.0 * (c ** 2).sum() / 3

    ref = minimize(loss, np.r_[np.eye(3).ravel(), np.zeros(3)], method="BFGS",
                   options={"gtol": 1e-8}).x
    model = nc.DirichletCalibration(reg_lambda=0.5, reg_mu=2.0).fit(probs, y)
    assert model.coef_.ravel() == pytest.approx(ref[:9], abs=1e-4)
    assert model.intercept_ == pytest.approx(ref[9:], abs=1e-4)


def test_dirichlet_takes_a_probability_of_zero():
    probs = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.4], [0.3, 0.7]])
    model = nc.DirichletCalibration().fit(probs, [0, 1, 1, 0])
    assert np.isfinite(model.coef_).all()
    assert np.isfinite(model.transform(probs)).all()


@pytest.mark.parametrize("scores", [[np.nan], [5.0], [-0.1]])
def test_bbq_transform_refuses_bad_scores(scores):
    model = nc.BBQCalibration().fit([0.2, 0.8], [0, 1])
    with pytest.raises(ValueError):
        model.transform(scores)


def test_bbq_bin_numbers_and_edges():
    # the cube root of 1000 is exactly 10: from 10 / 5 = 2 bins
    rng = np.random.default_rng(0)
    scores = rng.random(1000)
    assert nc.BBQCalibration(C=5).fit(scores, scores > 0.5).n_bins_[0] == 2
    tied = np.repeat([0.2, 0.8], 30)
    model = nc.BBQCalibration().fit(tied, np.tile([0, 1], 30))
    assert all((np.diff(edges) > 0).all() for edges in model.edges_)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="nupyml#198")
@pytest.mark.parametrize("n, root, C, low, high", [
    (27, np.nextafter(3, 4), 2, 1, 6), (3375, np.nextafter(15, 14), 5, 3, 75)])
def test_bbq_bin_range_ignores_the_last_bit_of_the_cube_root(
        monkeypatch, n, root, C, low, high):
    # the cube roots that glibc gives for 27 and 3375 on a CPU without AVX-512
    monkeypatch.setattr(np, "cbrt", lambda x: root)
    scores = np.random.default_rng(0).random(n)
    bins = nc.BBQCalibration(C=C).fit(scores, scores > 0.5).n_bins_
    assert (bins[0], bins[-1]) == (low, high)


def test_conformal_risk_control_scales_with_max_loss():
    losses = 3 * np.array([[1, 1, 0], [1, 0, 0], [1, 0, 0], [0, 0, 0]], float)
    lambdas = [0.1, 0.2, 0.3]
    # bounds (sum + 3) / 5: 2.4, 1.2, 0.6
    assert nc.conformal_risk_control(losses, lambdas, 1.2, max_loss=3) == 0.2
    assert nc.conformal_risk_control(losses, lambdas, 1.1, max_loss=3) == 0.3
    with pytest.raises(ValueError, match="max_loss"):
        nc.conformal_risk_control(losses, lambdas, 1.2)
