"""Statistics estimators against brute force, closed forms, scipy and scikit-learn."""
import itertools

import numpy as np
import pytest
from scipy import stats
from scipy.integrate import quad
from scipy.optimize import minimize

from nupyml.causal import CausalForest, DoubleML, SyntheticControl
from nupyml.copula import FrankCopula
from nupyml.inference import NestedSampling, SequentialMonteCarlo
from nupyml.inference.mcmc import effective_sample_size
from nupyml.nonparametric import BARTRegressor
from nupyml.preprocessing import PowerTransformer
from nupyml.stats import GLM
from nupyml.survival import AalenAdditiveHazards, CoxPH, time_dependent_auc
from nupyml.tree import DecisionTreeRegressor

def tied_survival_data():
    rng = np.random.RandomState(1)
    X = rng.normal(size=(40, 2))
    durations = np.ceil(rng.exponential(np.exp(-X @ [0.9, -0.5])) * 3)
    events = (rng.uniform(size=40) < 0.8).astype(int)
    return X, durations, events


def partial_likelihood_optimum(X, durations, events, ties):
    def neg(beta):
        risk = np.exp(X @ beta)
        total = 0.0
        for t in np.unique(durations[events == 1]):
            dead = np.where((durations == t) & (events == 1))[0]
            at_risk = risk[durations >= t].sum()
            total += (X[dead] @ beta).sum()
            for k in range(len(dead)):
                share = k / len(dead) if ties == "efron" else 0.0
                total -= np.log(at_risk - share * risk[dead].sum())
        return -total

    return minimize(neg, np.zeros(X.shape[1]), method="BFGS",
                    options={"gtol": 1e-9}).x


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cox_breslow_ties_and_row_order(seed):
    X, durations, events = tied_survival_data()
    order = np.random.RandomState(seed).permutation(len(X))
    cox = CoxPH().fit(X[order], durations[order], events[order])
    np.testing.assert_allclose(
        cox.coef_, partial_likelihood_optimum(X, durations, events, "breslow"),
        atol=1e-4)
    # Breslow's baseline hazard at the last time, from its definition
    risk = np.exp((X - X.mean(axis=0)) @ cox.coef_)
    cumhaz = sum(1 / risk[durations >= durations[i]].sum()
                 for i in np.where(events == 1)[0])
    np.testing.assert_allclose(
        cox.predict_survival(X.mean(axis=0)[None], durations.max()),
        np.exp(-cumhaz))


def test_cox_efron_ties():
    X, durations, events = tied_survival_data()
    cox = CoxPH(ties="efron").fit(X, durations, events)
    np.testing.assert_allclose(
        cox.coef_, partial_likelihood_optimum(X, durations, events, "efron"),
        atol=1e-4)
    with pytest.raises(ValueError, match="ties"):
        CoxPH(ties="exact").fit(X, durations, events)


def simplex_optimum(controls, treated):
    """The best weights over every support, each from its own linear system."""
    n = controls.shape[1]
    best_loss, best = np.inf, None
    for size in range(1, n + 1):
        for support in itertools.combinations(range(n), size):
            A = controls[:, support] - treated[:, None]
            G = np.ones((size + 1, size + 1))
            G[:size, :size] = A.T @ A
            G[size, size] = 0
            w = np.linalg.lstsq(G, np.r_[np.zeros(size), 1], rcond=None)[0][:size]
            if w.min() >= -1e-10:
                loss = np.sum((A @ w) ** 2)
                if loss < best_loss:
                    best_loss, best = loss, np.zeros(n)
                    best[list(support)] = w
    return best


@pytest.mark.parametrize("scale,level", [(1, 0), (50, 0), (1, 1000), (1e-3, 0)])
def test_synthetic_control_reaches_the_optimum(scale, level):
    rng = np.random.RandomState(0)
    controls = level + scale * np.cumsum(rng.normal(size=(30, 6)), axis=0)
    treated = level + controls[:, :3] @ [0.6, 0.3, 0.1] - level
    treated = treated + scale * rng.normal(0, 0.5, 30)
    w = SyntheticControl().fit(treated, controls).weights_
    best = simplex_optimum(controls, treated)
    assert w.min() >= 0 and w.sum() == pytest.approx(1)
    assert np.sum((controls @ w - treated) ** 2) == pytest.approx(
        np.sum((controls @ best - treated) ** 2), rel=1e-6)


@pytest.mark.parametrize("prior_mean,prior_sd,y,noise_sd", [
    (10.0, 1.0, 0.0, np.inf),      # flat likelihood: the posterior is the prior
    (3.0, 0.5, 4.0, 0.5),
])
def test_smc_posterior_of_a_normal_model(prior_mean, prior_sd, y, noise_sd):
    precision = prior_sd ** -2 + noise_sd ** -2
    mean = (prior_mean * prior_sd ** -2 + y * noise_sd ** -2) / precision
    smc = SequentialMonteCarlo(
        lambda p: -0.5 * ((p[0] - prior_mean) / prior_sd) ** 2,
        lambda p: -0.5 * ((y - p[0]) / noise_sd) ** 2,
        dim=1, n_particles=2000, random_state=0).fit()
    assert smc.weights_.shape == (2000,) and smc.weights_.sum() == pytest.approx(1)
    got = smc.weights_ @ smc.particles_[:, 0]
    assert smc.posterior_mean_[0] == pytest.approx(got)
    assert got == pytest.approx(mean, abs=0.1)
    var = smc.weights_ @ (smc.particles_[:, 0] - got) ** 2
    assert var == pytest.approx(1 / precision, rel=0.15)


def test_nested_sampling_narrow_peak():
    sd = 0.01

    def loglik(x):
        return float(-0.5 * np.sum((x / sd) ** 2) - np.log(2 * np.pi * sd ** 2))

    # a normalised density inside a box of area 100
    ns = NestedSampling(loglik, ([-5, -5], [5, 5]), random_state=0).run()
    assert ns.log_evidence_ == pytest.approx(-np.log(100), abs=0.8)


def test_nested_sampling_counts_the_final_live_points():
    ns = NestedSampling(lambda x: float(np.log(x[0])), ([0.0], [1.0]),
                        max_iter=50, random_state=0).run()
    assert ns.log_evidence_ == pytest.approx(np.log(0.5), abs=0.15)


def test_nested_sampling_flat_likelihood():
    ns = NestedSampling(lambda x: -3.0, ([0.0], [1.0]), random_state=0).run()
    assert ns.log_evidence_ == pytest.approx(-3.0, abs=1e-12)


def test_gamma_glm_log_link():
    rng = np.random.RandomState(0)
    x = rng.uniform(-2, 2, 300)
    y = rng.gamma(4.0, np.exp(1 + 0.5 * x) / 4.0)
    X = np.column_stack([np.ones(300), x])

    def neg(params):
        mu, shape = np.exp(X @ params[:2]), np.exp(params[2])
        return -stats.gamma.logpdf(y, shape, scale=mu / shape).sum()

    best = minimize(neg, [np.log(y.mean()), 0, 0], method="BFGS",
                    options={"gtol": 1e-8})
    model = GLM(family="gamma").fit(x[:, None], y)
    np.testing.assert_allclose(model.params_, best.x[:2], atol=1e-5)
    assert model.llf_ == pytest.approx(-best.fun, abs=1e-6)
    assert model.aic_ == pytest.approx(2 * 2 + 2 * best.fun, abs=1e-5)
    mu = np.exp(X @ best.x[:2])
    dispersion = np.sum((y / mu - 1) ** 2) / (300 - 2)
    np.testing.assert_allclose(
        model.bse_, np.sqrt(dispersion * np.diag(np.linalg.inv(X.T @ X))),
        rtol=1e-4)
    with pytest.raises(ValueError, match="positive"):
        GLM(family="gamma").fit(x[:, None], np.r_[0.0, y[1:]])


def test_box_cox_matches_scikit_learn():
    sk = pytest.importorskip("sklearn.preprocessing")
    X = np.random.RandomState(0).lognormal(size=(200, 2)) ** [1.0, 0.5]
    ours = PowerTransformer(method="box-cox").fit(X)
    theirs = sk.PowerTransformer(method="box-cox").fit(X)
    np.testing.assert_allclose(ours.lambdas_, theirs.lambdas_, atol=1e-4)
    np.testing.assert_allclose(ours.transform(X), theirs.transform(X), atol=1e-4)
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="positive"):
            PowerTransformer(method="box-cox").fit(np.r_[X, [[bad, 1.0]]])
        with pytest.raises(ValueError, match="positive"):
            ours.transform([[bad, 1.0]])
    with pytest.raises(ValueError, match="method"):
        PowerTransformer(method="boxcox").fit(X)


def test_box_cox_model_without_the_method_record_stays_yeo_johnson():
    # dev fitted "box-cox" models with Yeo-Johnson; they keep that transform
    X = np.random.RandomState(0).lognormal(size=(50, 2))
    old = PowerTransformer(method="box-cox")
    old.__dict__.update({k: v for k, v in vars(PowerTransformer().fit(X)).items()
                         if k in ("lambdas_", "_mean", "_std")})
    np.testing.assert_allclose(old.transform(X),
                               PowerTransformer().fit(X).transform(X))


def test_aalen_hazard_is_zero_before_the_first_event():
    X = np.random.RandomState(0).normal(size=(20, 1))
    durations = np.arange(2.0, 22.0)
    model = AalenAdditiveHazards().fit(X, durations, np.ones(20))
    np.testing.assert_array_equal(model.predict_cumulative_hazard(X, t=1.0), 0)


def test_double_ml_weights_the_effect_by_the_treatment_variance():
    x = np.repeat([0.0, 1.0], 4000)
    share = np.where(x == 0, 0.5, 0.95)
    T = np.concatenate([np.arange(4000) % 20 < 10, np.arange(4000) % 20 < 19])
    effect = 2 * x
    y = effect * T
    weight = share * (1 - share)
    model = DoubleML(DecisionTreeRegressor(max_depth=1),
                     DecisionTreeRegressor(max_depth=1),
                     random_state=0).fit(x[:, None], T.astype(float), y)
    assert model.effect_ == pytest.approx(
        np.sum(weight * effect) / weight.sum(), abs=0.02)


@pytest.mark.parametrize("tau", [0.8, 0.3, -0.5])
def test_frank_copula_keeps_kendall_tau(tau):
    rng = np.random.RandomState(0)
    rho = np.sin(np.pi * tau / 2)    # a Gaussian pair with this Kendall tau
    data = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], 20000)
    model = FrankCopula().fit(data)
    target = stats.kendalltau(*data.T)[0]
    theta = model.theta_
    debye = quad(lambda t: t / np.expm1(t), 0, theta)[0] / theta
    assert 1 - 4 / theta * (1 - debye) == pytest.approx(target, abs=1e-8)
    sample = model.sample(20000, random_state=1)
    assert stats.kendalltau(*sample.T)[0] == pytest.approx(target, abs=0.015)


def test_causal_forest_is_honest():
    # No effect and pure noise. Honest leaves do not see the outcomes that chose
    # the split, so each of the 2 leaves has E[rows * tau^2] = 4 and the sum is 8.
    rng = np.random.RandomState(0)
    total = []
    for seed in range(150):
        X = rng.normal(size=(400, 100))
        t = rng.permutation(np.arange(400) % 2)
        y = rng.normal(size=400)
        forest = CausalForest(n_estimators=1, max_depth=1, random_state=seed)
        tau = forest.fit(X, t, y).predict(X)
        total.append(200 * np.mean(tau ** 2))
    assert np.mean(total) == pytest.approx(8, rel=0.2)


def test_bart_predicts_new_rows_with_its_trees():
    rng = np.random.RandomState(0)
    X = np.column_stack([rng.uniform(0, 1, 300), rng.uniform(0, 1000, 300)])
    X = X[np.abs(X[:, 0] - 0.5) > 0.05]
    y = (X[:, 0] > 0.5).astype(float)
    model = BARTRegressor(n_trees=1, n_draws=10, burn_in=2, max_depth=1,
                          leaf_shrink=1.0, random_state=0).fit(X, y)
    new = np.column_stack([np.repeat([0.1, 0.9], 50), rng.uniform(0, 1000, 100)])
    np.testing.assert_allclose(model.predict(new), np.repeat([0.0, 1.0], 50),
                               atol=0.02)


def geyer_ess(x):
    x = x - x.mean()
    n = len(x)
    rho = [x[:n - k] @ x[k:] / (x @ x) for k in range(n)]
    total = 0.0
    for m in range(n // 2):
        pair = rho[2 * m] + rho[2 * m + 1]
        if pair <= 0:
            break
        total += pair
    return n / max(2 * total - 1, 1.0)


def test_effective_sample_size_sums_pairs_of_lags():
    rng = np.random.RandomState(0)
    slow = np.zeros(2000)
    for i in range(1, 2000):
        slow[i] = 0.95 * slow[i - 1] + rng.normal()
    # the alternating part makes the lag-1 correlation negative
    x = slow + 4 * (-1.0) ** np.arange(2000)
    assert effective_sample_size(x)[0] == pytest.approx(geyer_ess(x), rel=1e-8)


def test_effective_sample_size_is_at_most_the_chain_length():
    x = (-1.0) ** np.arange(101) + 0.01 * np.random.RandomState(0).normal(size=101)
    assert effective_sample_size(x)[0] == 101
    assert effective_sample_size(np.ones(10))[0] == 10


def test_time_dependent_auc_weights_for_censoring():
    rng = np.random.RandomState(0)
    n = 300
    risk = rng.normal(size=n)
    event_time = np.ceil(rng.exponential(np.exp(-risk)) * 5)
    censor_time = np.ceil(rng.exponential(1.5, n) * 5)
    durations = np.minimum(event_time, censor_time)
    events = (event_time <= censor_time).astype(int)
    horizon = 5.0

    # redistribute to the right: each censored row hands its mass to the rows
    # still observed later, so an event ends with mass 1 / (n * G(T-))
    mass = np.ones(n)
    order = np.lexsort((1 - events, durations))     # events first at equal times
    for place, i in enumerate(order):
        later = order[place + 1:]
        if events[i] == 0 and len(later):
            mass[later] += mass[i] / len(later)
    cases = (durations <= horizon) & (events == 1)
    controls = durations > horizon
    wins = ((risk[cases, None] > risk[controls]).mean(axis=1))
    expected = np.sum(mass[cases] * wins) / mass[cases].sum()
    assert time_dependent_auc(durations, events, risk, horizon) == pytest.approx(
        expected, abs=1e-12)


def test_models_saved_without_the_new_state_still_work():
    X, durations, events = tied_survival_data()
    cox = CoxPH().fit(X, durations, events)
    del cox.__dict__["ties"]
    assert cox.get_params()["ties"] == "breslow"
    np.testing.assert_allclose(cox.fit(X, durations, events).coef_,
                               CoxPH().fit(X, durations, events).coef_)

    bart = BARTRegressor(n_trees=3, n_draws=4, burn_in=1, random_state=0)
    bart.fit(X, durations)
    expected = bart.predict(X)
    del bart.__dict__["_trees"]           # the earlier state kept no trees
    np.testing.assert_allclose(bart.predict(X), expected)
    np.testing.assert_allclose(bart.predict(X + 1e-9), expected)


def test_gamma_glm_exact_fit():
    model = GLM(family="gamma").fit(np.arange(5.0)[:, None], np.full(5, 2.0))
    np.testing.assert_allclose(model.params_, [np.log(2), 0], atol=1e-12)


def test_nested_sampling_finds_a_region_no_live_point_is_in():
    # the likelihood is 0 outside 2 % of the box, where the 10 live points start
    ns = NestedSampling(lambda x: 0.0 if x[0] < 0.02 else -np.inf, ([0.0], [1.0]),
                        n_live=10, random_state=0).run()
    assert ns.log_evidence_ > -np.inf
