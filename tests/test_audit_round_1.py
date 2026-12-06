import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression as SkPLS

from nupyml import nn
from nupyml.autograd import Tensor, no_grad
from nupyml.calibration import CalibratedClassifierCV
from nupyml.cross_decomposition import PLSRegression
from nupyml.linear_model import Ridge
from nupyml.model_selection import GridSearchCV, RandomizedSearchCV


def test_parameter_made_in_no_grad_keeps_requires_grad():
    with no_grad():
        lin = nn.Linear(2, 1)
    assert [p.requires_grad for p in lin.parameters()] == [True, True]


def test_no_grad_result_from_parameter_is_not_recorded():
    p = Tensor([1.0, 2.0], requires_grad=True)
    with no_grad():
        out = p * 2.0
    assert out.requires_grad is False
    assert out._prev == ()


def test_calibrated_classifier_requires_estimator():
    with pytest.raises(TypeError, match="estimator"):
        CalibratedClassifierCV()


@pytest.mark.parametrize("two_d", [False, True])
def test_pls_regression_matches_sklearn_for_1d_and_2d_target(two_d):
    rng = np.random.RandomState(0)
    X = rng.normal(size=(300, 8))
    y = X @ rng.normal(size=8) + 0.1 * rng.normal(size=300)
    if two_d:
        y = np.column_stack([y, X @ rng.normal(size=8)])
        y = y / y.std(axis=0)  # scikit-learn scales Y; nupyml does not
    ours = PLSRegression(n_components=2).fit(X, y).predict(X)
    ref = SkPLS(n_components=2, tol=1e-14, max_iter=5000).fit(X, y).predict(X)
    assert ours.shape == ref.shape
    np.testing.assert_allclose(ours, ref, atol=1e-6)


@pytest.mark.parametrize("search", [
    GridSearchCV(Ridge(), {"alpha": [1.0]}),
    RandomizedSearchCV(Ridge(), {"alpha": [1.0]}),
])
def test_search_set_params_rejects_unknown_name(search):
    with pytest.raises(ValueError):
        search.set_params(no_such_parameter=1)


def test_search_set_params_nested_estimator_parameter():
    g = GridSearchCV(Ridge(), {"alpha": [1.0]}).set_params(estimator__alpha=7.0)
    assert g.estimator.alpha == 7.0
    assert g.get_params()["estimator__alpha"] == 7.0
