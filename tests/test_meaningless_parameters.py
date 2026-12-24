"""A parameter that is NaN, or that has no meaning, is a ``ValueError`` that names it."""
import inspect
import warnings
from fractions import Fraction

import numpy as np
import pytest

from nupyml.changepoint import (bic_speaker_change, binary_segmentation, bocpd, cusum,
                                pelt)
from nupyml.image import (gamma_correction, niblack_threshold, sauvola_threshold,
                          wolf_jolion_threshold)
from nupyml.linear_model import (ElasticNet, GammaRegressor, HuberRegressor, Lasso, LinearSVR,
                                 LogisticRegression, MultiTaskElasticNet,
                                 MultiTaskLasso, NBSVMClassifier, PoissonRegressor,
                                 QuantileRegressor, Ridge, RidgeClassifier, SGDClassifier,
                                 SGDRegressor, TweedieRegressor, WinnowClassifier)
from nupyml.nonparametric import KernelRidge
from nupyml.ordinal import OrdinalRidge
from nupyml.ranking import trueskill_update
from nupyml.registry import all_estimators
from nupyml.sequence import SPRING
from nupyml.signal import yin
from nupyml.svm import SVC, SVR, LinearSVC, NuSVC, NuSVR

RNG = np.random.RandomState(0)
IMAGE = RNG.randint(0, 256, (16, 16)).astype(np.uint8)
SIGNAL = np.r_[RNG.randn(40), RNG.randn(40) + 5]
FRAMES = RNG.randn(300, 2)
TONE = np.sin(2 * np.pi * 200 * np.arange(2000) / 16000)
X = np.abs(RNG.randn(30, 2))
TARGET = X @ [1.0, 2.0] + 0.1
LABELS = (TARGET > 1.5).astype(int)
PLAYER = [(25.0, 8.0)]
NAN, INF = np.nan, np.inf

# (call with the value, the name that the message holds, the values that are refused)
CASES = {
    "gain": (lambda v: gamma_correction(IMAGE, 1.0, v), "gain", [NAN, INF]),
    "niblack k": (lambda v: niblack_threshold(IMAGE, 5, v), "k must", [NAN, INF]),
    "sauvola k": (lambda v: sauvola_threshold(IMAGE, 5, v), "k must", [NAN, INF]),
    "wolf k": (lambda v: wolf_jolion_threshold(IMAGE, 5, v), "k must", [NAN, INF]),
    "sauvola r": (lambda v: sauvola_threshold(IMAGE, 5, 0.5, v), "r must", [NAN, 0.0, -1.0]),
    "pelt": (lambda v: pelt(SIGNAL, v), "penalty", [NAN]),
    "binary": (lambda v: binary_segmentation(SIGNAL, v), "penalty", [NAN]),
    "cusum threshold": (lambda v: cusum(SIGNAL, v), "threshold", [NAN]),
    "cusum drift": (lambda v: cusum(SIGNAL, None, v), "drift", [NAN, INF]),
    "penalty_weight": (lambda v: bic_speaker_change(FRAMES, v), "penalty_weight", [NAN]),
    "bic reg": (lambda v: bic_speaker_change(FRAMES, reg=v), "reg must", [NAN, INF, -1.0]),
    "bocpd signal": (lambda v: bocpd(np.r_[SIGNAL, v]), "signal", [NAN, INF]),
    "mu0": (lambda v: bocpd(SIGNAL, mu0=v), "mu0", [NAN, INF]),
    "kappa0": (lambda v: bocpd(SIGNAL, kappa0=v), "kappa0", [NAN, INF, 0.0, -1.0]),
    "alpha0": (lambda v: bocpd(SIGNAL, alpha0=v), "alpha0", [NAN, INF, 0.0, -1.0]),
    "beta0": (lambda v: bocpd(SIGNAL, beta0=v), "beta0", [NAN, INF, 0.0, -1.0]),
    "yin": (lambda v: yin(TONE, threshold=v), "threshold", [NAN]),
    "spring": (lambda v: SPRING(threshold=v).fit(SIGNAL[:5]), "threshold", [NAN]),
    "beta": (lambda v: trueskill_update(PLAYER, PLAYER, 1, beta=v), "beta", [NAN, INF, -1.0]),
    "tau": (lambda v: trueskill_update(PLAYER, PLAYER, 1, tau=v), "tau", [NAN, INF, -1.0]),
    "Poisson alpha": (lambda v: PoissonRegressor(alpha=v).fit(X, TARGET), "alpha", [NAN, -1.0]),
    "Gamma alpha": (lambda v: GammaRegressor(alpha=v).fit(X, TARGET), "alpha", [NAN, -1.0]),
    "Tweedie alpha": (lambda v: TweedieRegressor(alpha=v).fit(X, TARGET), "alpha", [NAN, -1.0]),
    "SVC C": (lambda v: SVC(C=v).fit(X, LABELS), "C must", [NAN, 0.0, -1.0]),
    "SVR C": (lambda v: SVR(C=v).fit(X, TARGET), "C must", [NAN, 0.0, -1.0]),
    "LinearSVC C": (lambda v: LinearSVC(C=v).fit(X, LABELS), "C must", [NAN, INF, 0.0, -1.0]),
    "NuSVR C": (lambda v: NuSVR(C=v).fit(X, TARGET), "C must", [NAN, INF, 0.0, -1.0]),
    "NBSVM C": (lambda v: NBSVMClassifier(C=v).fit(X, LABELS), "C and alpha must", [INF, 0.0]),
    "NBSVM alpha": (lambda v: NBSVMClassifier(alpha=v).fit(X, LABELS), "C and alpha must",
                    [INF, 0.0]),
    "LinearSVR C": (lambda v: LinearSVR(C=v).fit(X, TARGET), "C must", [INF, 0.0, -1.0]),
}


@pytest.mark.parametrize("call, name, value",
                         [(call, name, value) for call, name, values in CASES.values()
                          for value in values],
                         ids=[f"{key}={v}" for key, (_, _, values) in CASES.items()
                              for v in values])
def test_a_parameter_with_no_meaning_is_refused(call, name, value):
    with pytest.raises(ValueError, match=name):
        call(value)


@pytest.mark.parametrize("key, value", [
    ("sauvola r", INF), ("pelt", INF), ("pelt", -1.0), ("binary", INF),
    ("cusum threshold", INF), ("cusum drift", -1.0), ("penalty_weight", INF), ("yin", -1.0),
    ("spring", INF), ("beta", 0.0), ("tau", 0.0), ("Poisson alpha", 0.0),
    ("Poisson alpha", INF), ("SVC C", INF),
])
def test_an_extreme_value_with_a_meaning_is_taken(key, value):
    CASES[key][0](value)


def test_one_gain_for_each_channel():
    colour = np.stack([IMAGE, IMAGE.T, IMAGE[::-1]], axis=-1)
    gain = np.array([1.0, 0.5, 2.0])
    want = np.stack([gamma_correction(colour[..., i], 2.0, gain[i]) for i in range(3)], axis=-1)
    np.testing.assert_array_equal(gamma_correction(colour, 2.0, gain), want)
    with pytest.raises(ValueError, match="gain"):
        gamma_correction(colour, 2.0, np.array([1.0, NAN, 2.0]))


@pytest.mark.parametrize("call, name", [
    (lambda v: niblack_threshold(IMAGE, 5, v), "k must"),
    (lambda v: sauvola_threshold(IMAGE, 5, v), "k must"),
    (lambda v: wolf_jolion_threshold(IMAGE, 5, v), "k must"),
    (lambda v: sauvola_threshold(IMAGE, 5, 0.5, v), "r must"),
])
def test_one_value_for_each_pixel(call, name):
    values = np.full(IMAGE.shape, 0.4)
    values[:, 8:] = 0.6
    want = np.hstack([call(0.4)[:, :8], call(0.6)[:, 8:]])
    np.testing.assert_allclose(call(values), want, rtol=1e-12)
    values[0, 0] = NAN
    with pytest.raises(ValueError, match=name):
        call(values)


def test_one_drift_for_each_step_and_one_reg_for_each_feature():
    assert cusum(SIGNAL, None, np.full(len(SIGNAL), 0.5)) == cusum(SIGNAL, None, 0.5)
    frames = np.r_[FRAMES[:150], FRAMES[150:] * 3 + 2]
    want = bic_speaker_change(frames, reg=0.01)
    assert want and bic_speaker_change(frames, reg=np.array([0.01, 0.01])) == want
    with pytest.raises(ValueError, match="reg must"):
        bic_speaker_change(frames, reg=np.array([0.01, -1.0]))


# parameters that take a float and whose default is not one
OPTIONAL_FLOATS = {"gamma", "tol", "residual_threshold", "threshold"}

# each float parameter of a linear model or an SVM
FLOATS = [(name, cls, p.name)
          for name, cls in all_estimators()
          if name.startswith(("linear_model.", "svm.")) or name == "outlier.OneClassSVM"
          for p in inspect.signature(cls).parameters.values()
          if isinstance(p.default, float)
          or p.name in OPTIONAL_FLOATS and (p.default is None or p.default == "scale")]


@pytest.mark.parametrize("name, cls, parameter", FLOATS,
                         ids=[f"{n}-{p}" for n, _, p in FLOATS])
def test_a_nan_parameter_of_a_linear_model_is_refused_by_name(name, cls, parameter):
    for method in ("fit", "partial_fit"):
        model = cls(**{parameter: NAN})
        if not hasattr(model, method):
            continue
        before = sorted(vars(model))
        with pytest.raises(ValueError, match=f"^{parameter} must"):
            getattr(model, method)(X, LABELS)
        assert sorted(vars(model)) == before


def test_each_value_for_each_lag_and_each_player():
    tone = np.sin(2 * np.pi * 200 * np.arange(1600) / 16000)
    np.testing.assert_array_equal(yin(tone, threshold=np.array([0.1])), yin(tone, threshold=0.1))
    teams = ([(25.0, 8.0), (20.0, 5.0)], [(25.0, 8.0), (30.0, 4.0)])      # two players each
    assert trueskill_update(*teams, 1, tau=np.array([0.1, 0.1])) == \
        trueskill_update(*teams, 1, tau=0.1)
    with pytest.raises(ValueError, match="tau must"):
        trueskill_update(*teams, 1, tau=np.array([0.1, -0.1]))


# the models with a penalty of weight alpha, outside the GLMs: those that give the
# limit for an infinite alpha, and those that cannot
LIMIT = [Ridge, RidgeClassifier, Lasso, ElasticNet, MultiTaskLasso, MultiTaskElasticNet,
         KernelRidge, OrdinalRidge]
NO_LIMIT = [SGDClassifier, SGDRegressor, HuberRegressor, QuantileRegressor]


def _target_of(cls):
    return np.c_[TARGET, TARGET] if cls.__name__.startswith("MultiTask") else LABELS


@pytest.mark.parametrize("cls, alpha", [(c, -1.0) for c in LIMIT + NO_LIMIT]
                         + [(c, INF) for c in NO_LIMIT])
def test_a_penalty_that_is_negative_or_has_no_limit_is_refused(cls, alpha):
    with pytest.raises(ValueError, match="alpha must"):
        cls(alpha=alpha).fit(X, _target_of(cls))


@pytest.mark.parametrize("cls", [SGDClassifier, SGDRegressor])
@pytest.mark.parametrize("alpha", [-1.0, INF])
def test_partial_fit_refuses_the_same_penalty(cls, alpha):
    model = cls().fit(X, LABELS).set_params(alpha=alpha)
    with pytest.raises(ValueError, match="alpha must"):
        model.partial_fit(X, LABELS)


@pytest.mark.parametrize("cls", [Lasso, ElasticNet, HuberRegressor])
def test_a_fraction_is_a_penalty(cls):
    np.testing.assert_array_equal(cls(alpha=Fraction(1, 8)).fit(X, TARGET).coef_,
                                  cls(alpha=0.125).fit(X, TARGET).coef_)


@pytest.mark.parametrize("model", [
    Ridge(alpha=INF), Lasso(alpha=INF), ElasticNet(alpha=INF), ElasticNet(alpha=INF, l1_ratio=0.0),
    ElasticNet(alpha=INF, l1_ratio=1.0), MultiTaskLasso(alpha=INF),
    MultiTaskElasticNet(alpha=INF), MultiTaskElasticNet(alpha=INF, l1_ratio=0.0),
    MultiTaskElasticNet(alpha=INF, l1_ratio=1.0)], ids=repr)
def test_an_infinite_penalty_leaves_the_mean(model):
    target = _target_of(type(model))
    model.fit(X, target)
    np.testing.assert_allclose(model.coef_, 0.0, atol=1e-250)
    np.testing.assert_allclose(model.intercept_, target.mean(axis=0))


def test_an_infinite_penalty_leaves_no_weight_in_the_other_ridges():
    assert not RidgeClassifier(alpha=INF).fit(X, LABELS).coef_.any()
    np.testing.assert_allclose(KernelRidge(alpha=INF).fit(X, TARGET).predict(X), 0.0, atol=1e-250)
    OrdinalRidge(alpha=INF).fit(X, LABELS)


@pytest.mark.parametrize("alpha", [1.0, INF])
def test_winnow_takes_only_a_finite_factor_above_1(alpha):
    with pytest.raises(ValueError, match="alpha must"):
        WinnowClassifier(alpha=alpha).fit(X, LABELS)


# the classes that gave a constant prediction at an infinite tol
TOL = [SVC, NuSVR, LinearSVC, LogisticRegression, HuberRegressor, PoissonRegressor,
       GammaRegressor, TweedieRegressor]


@pytest.mark.parametrize("cls", TOL + [NuSVC])
@pytest.mark.parametrize("tol", [-1.0, INF])
def test_a_tolerance_that_is_negative_or_infinite_is_refused(cls, tol):
    with pytest.raises(ValueError, match="tol must"):
        cls(tol=tol).fit(X, LABELS + 1)


@pytest.mark.parametrize("model", [SVC(tol=0.0), NuSVR(tol=0.0, max_iter=-1)], ids=repr)
def test_a_tolerance_of_0_without_a_limit_of_steps_is_refused(model):
    with pytest.raises(ValueError, match="tol must.*max_iter="):
        model.fit(X, LABELS)


@pytest.mark.parametrize("cls, args", [(SVC, {"max_iter": 2000}), (NuSVR, {"max_iter": 2000}),
                                       (NuSVC, {}), (NuSVC, {"max_iter": -1})])
def test_a_tolerance_of_0_is_taken_where_the_solver_ends(cls, args):
    model = cls(tol=0.0, **args)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")         # it stops at max_iter, above tol
        model.fit(X, LABELS)
    assert np.isfinite(model.predict(X)).all()


@pytest.mark.parametrize("cls", [SGDClassifier, SGDRegressor])
def test_sgd_without_a_penalty_does_not_use_alpha(cls):
    def fitted(alpha):
        return cls(penalty=None, learning_rate="constant", alpha=alpha,
                   random_state=0).fit(X, LABELS).coef_

    np.testing.assert_array_equal(fitted(INF), fitted(0.0))
    with pytest.raises(ValueError, match="alpha must"):
        cls(penalty=None, alpha=INF, learning_rate="optimal").fit(X, LABELS)
