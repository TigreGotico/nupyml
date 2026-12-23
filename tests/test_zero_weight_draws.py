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
