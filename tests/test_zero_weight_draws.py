"""A draw of rows that all have weight 0 gives no NaN.

Each row of positive weight has the same target, so each prediction of a model
that trains on those rows alone is that target.
"""
import numpy as np
import pytest

from nupyml import ensemble

RNG = np.random.default_rng(0)
X = RNG.standard_normal((100, 4))
W = np.zeros(100)
W[::20] = 1.0                       # 95 rows have weight 0
Z = RNG.standard_normal((30, 4))
Y_REG = np.where(W > 0, 3.5, -100.0)
Y_CLF = np.where(W > 0, 1, 0)

REGRESSORS = [
    ensemble.BaggingRegressor(n_estimators=50, max_samples=0.2, random_state=0),
    ensemble.BaggingRegressor(n_estimators=50, max_samples=0.2, bootstrap=False,
                              random_state=0),
    ensemble.RandomForestRegressor(random_state=0),
    ensemble.ExtraTreesRegressor(bootstrap=True, random_state=0),
    ensemble.GradientBoostingRegressor(subsample=0.2, random_state=0),
]
CLASSIFIERS = [
    ensemble.BaggingClassifier(n_estimators=50, max_samples=0.2, random_state=0),
    ensemble.RandomForestClassifier(random_state=0),
    ensemble.ExtraTreesClassifier(bootstrap=True, random_state=0),
]


@pytest.mark.parametrize("model", REGRESSORS, ids=lambda m: type(m).__name__)
def test_regressor_predicts_the_target_of_the_weighted_rows(model):
    model.fit(X, Y_REG, sample_weight=W)
    np.testing.assert_allclose(model.predict(Z), np.full(30, 3.5), rtol=1e-12)


@pytest.mark.parametrize("model", CLASSIFIERS, ids=lambda m: type(m).__name__)
def test_classifier_predicts_the_class_of_the_weighted_rows(model):
    model.fit(X, Y_CLF, sample_weight=W)
    np.testing.assert_array_equal(model.predict_proba(Z), np.tile([0.0, 1.0], (30, 1)))


@pytest.mark.parametrize("model,y", [(m, Y_REG) for m in REGRESSORS]
                         + [(m, Y_CLF) for m in CLASSIFIERS],
                         ids=[type(m).__name__ for m in REGRESSORS + CLASSIFIERS])
def test_weights_that_are_all_zero_raise(model, y):
    with pytest.raises(ValueError, match="sample_weight is 0 for each row"):
        model.fit(X, y, sample_weight=np.zeros(100))


HIST = [ensemble.HistGradientBoostingRegressor, ensemble.HistGradientBoostingClassifier]


@pytest.mark.parametrize("cls", HIST)
def test_hist_gradient_boosting_refuses_weights_that_are_all_zero(cls):
    with pytest.raises(ValueError, match="sample_weight is 0 for each row"):
        cls(max_iter=3).fit(X, Y_CLF, sample_weight=np.zeros(100))


@pytest.mark.parametrize("seed", range(10))
def test_hist_regressor_stops_early_on_weighted_rows(seed):
    """A validation part of 10 rows often holds no row of positive weight."""
    model = ensemble.HistGradientBoostingRegressor(early_stopping=True, max_iter=20,
                                                   random_state=seed)
    model.fit(X, Y_REG, sample_weight=W)
    np.testing.assert_allclose(model.predict(Z), np.full(30, 3.5), rtol=1e-12)


def test_hist_classifier_weighs_the_prior_of_three_classes():
    """Each row of positive weight is of class 1."""
    y = np.where(W > 0, 1, np.arange(100) % 2 * 2)
    model = ensemble.HistGradientBoostingClassifier().fit(X, y, sample_weight=W)
    np.testing.assert_allclose(model.predict_proba(Z), np.tile([0.0, 1.0, 0.0], (30, 1)),
                               atol=1e-9)


@pytest.mark.parametrize("model,y", [(m, Y_REG) for m in REGRESSORS]
                         + [(m, Y_CLF) for m in CLASSIFIERS],
                         ids=[type(m).__name__ for m in REGRESSORS + CLASSIFIERS])
def test_weights_of_one_change_no_draw(model, y):
    expected = model.fit(X, y).predict(Z)
    np.testing.assert_array_equal(model.fit(X, y, sample_weight=np.ones(100)).predict(Z),
                                  expected)


def test_a_new_draw_keeps_its_size_and_its_kind():
    w = np.array([0.0, 0.0, 1.0, 1.0, 1.0])
    rng = np.random.RandomState(0)
    zero = np.array([0, 1, 0, 1])
    with_repeats = ensemble._redraw(rng, zero, w, True)
    assert len(with_repeats) == 4 and set(with_repeats) <= {2, 3, 4}
    for _ in range(20):
        assert sorted(ensemble._redraw(rng, zero, w, False)) == [2, 3, 4]
    kept = np.array([0, 2])
    assert ensemble._redraw(rng, kept, w, True) is kept


@pytest.mark.parametrize("n_weighted", [1, 2])
@pytest.mark.parametrize("seed", range(10))
def test_hist_regressor_splits_few_weighted_rows(n_weighted, seed):
    """With half of the rows held out, each part can lack a weighted row."""
    w = np.zeros(8)
    w[:n_weighted] = 1.0
    model = ensemble.HistGradientBoostingRegressor(
        early_stopping=True, validation_fraction=0.5, max_iter=5, random_state=seed)
    model.fit(X[:8], np.where(w > 0, 3.5, -100.0), sample_weight=w)
    np.testing.assert_allclose(model.predict(Z), np.full(30, 3.5), rtol=1e-12)


def test_hist_classifier_starts_from_the_weighted_shares():
    y = np.arange(100) % 3
    w = np.array([1.0, 2.0, 6.0])[y]
    model = ensemble.HistGradientBoostingClassifier(max_iter=1).fit(X, y, sample_weight=w)
    # 34, 33 and 33 rows
    np.testing.assert_allclose(np.exp(model.init_), np.array([34, 66, 198]) / 298)


@pytest.mark.parametrize("bad,message", [(-1.0, "negative value"),
                                         (np.nan, "NaN or infinity"),
                                         (np.inf, "NaN or infinity")])
@pytest.mark.parametrize("rows", [1, 100], ids=["one-row", "each-row"])
@pytest.mark.parametrize("model,y", [(m, Y_REG) for m in REGRESSORS + [HIST[0]()]]
                         + [(m, Y_CLF) for m in CLASSIFIERS + [HIST[1]()]],
                         ids=[type(m).__name__ for m in REGRESSORS] + [HIST[0].__name__]
                         + [type(m).__name__ for m in CLASSIFIERS] + [HIST[1].__name__])
def test_a_weight_that_is_no_weight_is_named(model, y, rows, bad, message):
    w = np.ones(100)
    w[:rows] = bad
    with pytest.raises(ValueError, match=f"sample_weight holds (a )?{message}"):
        model.fit(X, y, sample_weight=w)


@pytest.mark.parametrize("cls,y", [(ensemble.BaggingRegressor, Y_REG),
                                   (ensemble.BaggingClassifier, Y_CLF)])
def test_bagging_takes_a_column_of_weights(cls, y):
    flat = cls(random_state=0).fit(X, y, sample_weight=W)
    column = cls(random_state=0).fit(X, y, sample_weight=W[:, None])
    np.testing.assert_array_equal(column.predict(Z), flat.predict(Z))
