"""Statistics estimators against brute force, closed forms, scipy and scikit-learn."""
import itertools
import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.integrate import quad
from scipy.optimize import minimize

from nupyml.causal import CausalForest, DoubleML, SyntheticControl
from nupyml.copula import FrankCopula
from nupyml.inference import (MarkovSwitchingModel, NestedSampling,
                              SequentialMonteCarlo)
from nupyml.inference.mcmc import effective_sample_size
from nupyml.nonparametric import BARTRegressor
from nupyml.preprocessing import PowerTransformer
from nupyml.stats import GLM, OLS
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


@pytest.mark.parametrize("share", [0.5, 0.1, 0.03])
def test_nested_sampling_of_a_plateau(share):
    # the evidence of 1 on a share of the box and 0 elsewhere is the share
    z = [NestedSampling(lambda x: 0.0 if x[0] < share else -np.inf, ([0.0], [1.0]),
                        random_state=s).run().log_evidence_ for s in range(20)]
    assert np.mean(z) == pytest.approx(np.log(share), abs=0.25)


def test_smc_likelihood_without_a_value_outside_the_prior():
    def loglik(p):
        assert p[0] > 0
        return -10 * np.log(p[0]) - 10 / p[0]

    smc = SequentialMonteCarlo(lambda p: -p[0] if p[0] > 0 else -np.inf, loglik,
                               dim=1, n_particles=2000, random_state=0).fit()
    grid = np.linspace(0.01, 20, 20000)
    density = np.exp(-grid - 10 * np.log(grid) - 10 / grid)
    mean = np.sum(grid * density) / density.sum()
    assert smc.posterior_mean_[0] == pytest.approx(mean, abs=0.05)


def test_smc_warns_when_the_start_cloud_misses_the_posterior():
    with pytest.warns(RuntimeWarning, match="start cloud"):
        SequentialMonteCarlo(lambda p: -0.5 * (p[0] - 1000) ** 2, lambda p: 0.0,
                             dim=1, random_state=0).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        SequentialMonteCarlo(lambda p: -0.5 * (p[0] - 10) ** 2, lambda p: 0.0,
                             dim=1, random_state=0).fit()


@pytest.mark.parametrize("seed", range(20))
def test_gamma_glm_reaches_the_optimum_on_skewed_data(seed):
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(40, 2))
    y = np.maximum(rng.gamma(0.3, np.exp(X @ [1, -1]) / 0.3), 1e-300)
    model = GLM(family="gamma").fit(X, y)
    # the score of the coefficients is zero at the maximum of the likelihood
    score = np.column_stack([np.ones(40), X]).T @ (y / model.mu_ - 1)
    np.testing.assert_allclose(score, 0, atol=1e-3)


def test_gamma_glm_when_log_y_has_no_trend():
    model = GLM(family="gamma").fit([[0.0], [0], [1], [1]], [0.5, 2, 0.5, 2])
    np.testing.assert_allclose(model.params_, [np.log(1.25), 0], atol=1e-8)
    assert np.isfinite(model.llf_)


def test_gaussian_glm_has_the_errors_and_deviance_of_ols():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(50, 2))
    y = X @ [1.0, -1] + 3 * rng.normal(size=50)
    glm, ols = GLM().fit(X, y), OLS().fit(X, y)
    np.testing.assert_allclose(glm.bse_, ols.bse_)
    assert glm.deviance_ == pytest.approx(np.sum((y - ols.predict(X)) ** 2))


@pytest.mark.parametrize("family", ["poisson", "binomial", "gamma"])
def test_glm_deviance_against_the_saturated_likelihood(family):
    rng = np.random.RandomState(0)
    x = rng.normal(size=60)
    mu = np.exp(0.5 * x)
    y = {"poisson": rng.poisson(mu), "binomial": rng.uniform(size=60) < mu / (1 + mu),
         "gamma": rng.gamma(2, mu / 2)}[family].astype(float)
    model = GLM(family=family).fit(x[:, None], y)
    logp = {"poisson": lambda m: stats.poisson.logpmf(y, m),
            "binomial": lambda m: stats.bernoulli.logpmf(y, m),
            "gamma": lambda m: stats.gamma.logpdf(y, 1.0, scale=m)}[family]
    expected = 2 * np.sum(logp(y) - logp(model.mu_))
    assert model.deviance_ == pytest.approx(expected)


def test_markov_switching_reads_a_new_series():
    rng = np.random.RandomState(0)
    y = rng.normal(np.repeat([0, 8] * 5, 20), 1)
    model = MarkovSwitchingModel().fit(y)
    got = model.predict_regimes([8.0, 8, 0, 0, 1000])
    assert got.shape == (5, 2)
    np.testing.assert_allclose(got.sum(axis=1), 1)
    assert got.argmax(axis=1).tolist() == [1, 1, 0, 0, 1]
    np.testing.assert_allclose(model.predict_regimes(y), model.smoothed_, atol=0.05)


def test_synthetic_control_with_donors_of_different_scale():
    rng = np.random.RandomState(0)
    Y = np.cumsum(rng.normal(size=(30, 6)), axis=0) * np.logspace(0, 4, 6)
    treated = Y[:, :2] @ [0.5, 0.5]
    w = SyntheticControl().fit(treated, Y).weights_
    np.testing.assert_allclose(w, [0.5, 0.5, 0, 0, 0, 0], atol=1e-8)


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e4])
@pytest.mark.parametrize("power", [-1.5, 2.0])
def test_box_cox_lambda_does_not_depend_on_the_unit(power, scale):
    rng = np.random.RandomState(0)
    x = (1 + power * 0.15 * rng.normal(size=300).clip(-3, 3)) ** (1 / power)
    model = PowerTransformer(method="box-cox").fit(scale * x[:, None])
    want = stats.boxcox_normmax(x, method="mle")
    assert -2 < want < 3
    assert model.lambdas_[0] == pytest.approx(want, abs=1e-3)


def test_efron_baseline_hazard():
    X = np.array([[0.5], [-1.0], [0.3], [1.2], [-0.4], [0.1]])
    t, e = np.array([1.0, 1, 2, 2, 2, 3]), np.array([1, 1, 1, 1, 0, 1])
    model = CoxPH(ties="efron").fit(X, t, e)
    r = model.predict_risk(X)
    want = (1 / r.sum() + 1 / (r.sum() - r[:2].sum() / 2)
            + 1 / r[2:].sum() + 1 / (r[2:].sum() - r[2:4].sum() / 2))
    np.testing.assert_allclose(-np.log(model.predict_survival(X, 2.0)), want * r)


def test_smc_keeps_equal_weights_when_the_target_is_the_start():
    smc = SequentialMonteCarlo(lambda p: -p[0] ** 2 / 18, lambda p: 0.0, dim=1,
                               n_particles=4000, random_state=0).fit()
    np.testing.assert_allclose(smc.weights_, 1 / 4000)
    assert np.var(smc.particles_) == pytest.approx(9, rel=0.1)


def test_nested_samples_stay_in_the_box():
    ns = NestedSampling(lambda x: float(50 * np.sum(x)), ([0.0] * 3, [1.0] * 3),
                        random_state=0).run()
    assert ns.samples_.min() >= 0 and ns.samples_.max() <= 1
    assert ns.log_evidence_ == pytest.approx(3 * (50 - np.log(50)), abs=1.0)


def test_frank_theta_near_independence():
    assert FrankCopula()._theta_from_tau(5e-4) == pytest.approx(0.0045)
    assert FrankCopula()._theta_from_tau(-5e-4) == pytest.approx(-0.0045)


def test_bart_keeps_only_the_draws_after_burn_in():
    X = np.arange(20.0)[:, None]
    model = BARTRegressor(n_trees=2, n_draws=3, burn_in=4, random_state=0).fit(X, X[:, 0])
    assert len(model._draws) == len(model._trees[0]) == 3


@pytest.mark.parametrize("unit", [1e-3, 1.0, 1e12])
def test_gamma_glm_in_any_unit_and_on_slow_data(unit):
    for seed in (12, 572, 815):       # Fisher scoring stops short on these
        rng = np.random.RandomState(seed)
        n = rng.randint(15, 61)
        X = rng.normal(size=(n, 2))
        y = unit * rng.gamma(0.3, np.exp(X @ [1, -1]) / 0.3)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = GLM(family="gamma").fit(X, y)
        score = np.column_stack([np.ones(n), X]).T @ (y / model.mu_ - 1)
        np.testing.assert_allclose(score, 0, atol=1e-5)


def test_gamma_glm_warns_when_it_does_not_converge():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(40, 2))
    y = rng.gamma(0.3, np.exp(X @ [1, -1]) / 0.3)
    with pytest.warns(RuntimeWarning, match="converge"):
        GLM(family="gamma", max_iter=2).fit(X, y)


@pytest.mark.parametrize("unit", [1e2, 1e3, 1e4])
def test_yeo_johnson_lambda_of_large_values(unit):
    rng = np.random.RandomState(0)
    x = unit * (1 - 1.5 * 0.15 * rng.normal(size=300).clip(-3, 3)) ** (-1 / 1.5)
    want = stats.yeojohnson_normmax(x)
    assert -2 < want < 3
    model = PowerTransformer().fit(x[:, None])
    assert model.lambdas_[0] == pytest.approx(want, abs=1e-3)


@pytest.mark.parametrize("prior_mean,prior_sd", [
    (100.0, 1.0), (1000.0, 1.0), (10.0, 0.01), (0.0, 100.0)])
def test_smc_starts_from_the_prior_sampler(prior_mean, prior_sd):
    smc = SequentialMonteCarlo(
        lambda p: -0.5 * ((p[0] - prior_mean) / prior_sd) ** 2, lambda p: 0.0,
        dim=1, n_particles=2000, random_state=0,
        prior_sampler=lambda rng: rng.normal(prior_mean, prior_sd)).fit()
    mean = smc.weights_ @ smc.particles_[:, 0]
    sd = np.sqrt(smc.weights_ @ (smc.particles_[:, 0] - mean) ** 2)
    assert mean == pytest.approx(prior_mean, abs=0.1 * prior_sd)
    assert sd == pytest.approx(prior_sd, rel=0.1)


def test_smc_prior_sampler_with_a_bounded_prior():
    smc = SequentialMonteCarlo(
        lambda p: 0.0 if 8 < p[0] < 9 else -np.inf, lambda p: np.log(p[0] - 8),
        dim=1, n_particles=2000, random_state=0,
        prior_sampler=lambda rng: rng.uniform(8, 9)).fit()
    assert smc.posterior_mean_[0] == pytest.approx(8 + 2 / 3, abs=0.02)


def test_smc_moves_keep_the_target_in_ten_dimensions():
    smc = SequentialMonteCarlo(lambda p: -p @ p / 18, lambda p: 0.0, dim=10,
                               n_particles=2000, random_state=0).fit()
    assert np.var(smc.particles_, axis=0).mean() == pytest.approx(9, rel=0.05)


def test_smc_conjugate_posterior_in_five_dimensions():
    smc = SequentialMonteCarlo(
        lambda p: -0.5 * p @ p / 4, lambda p: -0.5 * np.sum((p - 3) ** 2) / 0.25,
        dim=5, n_particles=4000, random_state=0).fit()
    mean = smc.weights_ @ smc.particles_
    var = smc.weights_ @ (smc.particles_ - mean) ** 2
    np.testing.assert_allclose(mean, 3 * 4 / 4.25, atol=0.05)
    assert var.mean() == pytest.approx(1 / 4.25, rel=0.05)


def test_nested_sampling_stops_when_the_rest_cannot_count():
    sd = 0.01

    def loglik(x):
        return float(-0.5 * ((x[0] - 0.5) / sd) ** 2 - np.log(sd * np.sqrt(2 * np.pi)))

    ns = NestedSampling(loglik, ([0.0], [1.0]), random_state=0).run()
    # the evidence is 1, so the run ends when max(log L) - removed / n_live < -8
    removed = len(ns.samples_) - ns.n_live
    assert removed == pytest.approx(ns.n_live * (8 + loglik([0.5])), abs=20)


def test_causal_forest_leaves_have_both_arms_to_estimate_from():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(200, 4))
    t = (np.arange(200) % 8 == 0).astype(int)
    forest = CausalForest(n_estimators=20, max_depth=4, random_state=0).fit(X, t, 5 * t)
    np.testing.assert_allclose(forest.predict(X), 5)


def test_smc_saved_without_a_prior_sampler():
    smc = SequentialMonteCarlo(lambda p: -p[0] ** 2, lambda p: 0.0, dim=1,
                               n_particles=50, random_state=0)
    del smc.__dict__["prior_sampler"]
    assert smc.get_params()["prior_sampler"] is None
    assert np.isfinite(smc.fit().posterior_mean_).all()


@pytest.mark.parametrize("unit", [1e8, 1e12])
def test_box_cox_output_does_not_depend_on_the_unit(unit):
    rng = np.random.RandomState(0)
    x = (1 - 0.225 * rng.normal(size=(300, 1)).clip(-3, 3)) ** (-1 / 1.5)
    want = PowerTransformer(method="box-cox").fit_transform(x)
    np.testing.assert_allclose(
        PowerTransformer(method="box-cox").fit_transform(unit * x), want, atol=1e-6)


def test_smc_warns_for_a_posterior_much_wider_than_the_start_cloud():
    for seed in range(5):
        with pytest.warns(RuntimeWarning, match="still move"):
            SequentialMonteCarlo(lambda p: -0.5 * (p[0] / 100) ** 2, lambda p: 0.0,
                                 dim=1, n_particles=1000, random_state=seed).fit()


def test_gamma_glm_with_one_huge_value():
    for seed in range(20):
        rng = np.random.RandomState(seed)
        X = rng.normal(size=(40, 2))
        y = rng.gamma(1.0, np.exp(X @ [1, -1]))
        y[0] *= 1e8
        model = GLM(family="gamma").fit(X, y)
        score = np.column_stack([np.ones(40), X]).T @ (y / model.mu_ - 1)
        np.testing.assert_allclose(score, 0, atol=1e-5)


def test_nested_sampling_of_a_step():
    # 1 on half of the box and exp(-1) on the rest
    z = [NestedSampling(lambda x: 0.0 if x[0] < 0.5 else -1.0, ([0.0], [1.0]),
                        random_state=s).run().log_evidence_ for s in range(20)]
    assert np.mean(z) == pytest.approx(np.log(0.5 + 0.5 * np.exp(-1)), abs=0.05)


@pytest.mark.parametrize("standardize", [True, False])
@pytest.mark.parametrize("method", ["box-cox", "yeo-johnson"])
def test_power_transformer_inverse(method, standardize):
    sk = pytest.importorskip("sklearn.preprocessing")
    rng = np.random.RandomState(0)
    X = np.column_stack([rng.lognormal(size=200), rng.gamma(2.0, size=200),
                         rng.uniform(1, 2, 200)])
    if method == "yeo-johnson":
        X = X - 1.5                       # both signs
    ours = PowerTransformer(method=method, standardize=standardize).fit(X)
    np.testing.assert_allclose(ours.inverse_transform(ours.transform(X)), X,
                               rtol=0, atol=1e-10)
    theirs = sk.PowerTransformer(method=method, standardize=standardize).fit(X)
    Z = theirs.transform(X)[:20]
    np.testing.assert_allclose(ours.inverse_transform(Z),
                               theirs.inverse_transform(Z), atol=1e-3)


@pytest.mark.parametrize("lam", [0.0, 0.5, 2.0, -1.0])
def test_power_transformer_inverse_at_the_special_lambdas(lam):
    X = np.linspace(-0.7, 0.9, 17)[:, None]
    model = PowerTransformer(standardize=False).fit(X)
    model.lambdas_[:] = lam
    np.testing.assert_allclose(model.inverse_transform(model.transform(X)), X,
                               rtol=0, atol=1e-10)


def test_box_cox_inverse_in_a_large_unit_and_of_a_saved_model():
    X = 1e12 * np.random.RandomState(0).lognormal(size=(100, 1))
    model = PowerTransformer(method="box-cox").fit(X)
    np.testing.assert_allclose(model.inverse_transform(model.transform(X)), X,
                               rtol=1e-10)
    # a model saved as "box-cox" without the method record holds Yeo-Johnson
    X = X / 1e12
    old = PowerTransformer(method="box-cox")
    old.__dict__.update({k: v for k, v in vars(PowerTransformer().fit(X)).items()
                         if k in ("lambdas_", "_mean", "_std")})
    np.testing.assert_allclose(old.inverse_transform(old.transform(X)), X,
                               rtol=0, atol=1e-10)


@pytest.mark.parametrize("method, lam, y, x", [
    ("box-cox", -1.0, [0.9, 1.0, 1.5], [10, np.inf, np.nan]),
    ("box-cox", 2.0, [-0.48, -0.5, -0.9], [0.2, 0, np.nan]),
    ("yeo-johnson", -1.0, [0.9, 1.0, 1.5], [9, np.inf, np.nan]),
    ("yeo-johnson", 3.0, [-0.9, -1.0, -1.5], [-9, -np.inf, np.nan]),
])
def test_power_transformer_inverse_outside_the_range(method, lam, y, x):
    model = PowerTransformer(method=method, standardize=False).fit([[1.0], [2.0]])
    model.lambdas_[:] = lam
    with pytest.warns(RuntimeWarning):
        got = model.inverse_transform(np.array(y)[:, None])
    np.testing.assert_allclose(got[:, 0], x, atol=1e-12)
