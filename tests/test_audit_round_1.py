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


HASH_PROBE = """
import numpy as np
from nupyml.embed import FastText, HashEmbedding, feature_hashing

sents = [["running", "runner", "run", "walking", "walk", "walker"]] * 5
ft = FastText(dim=4, epochs=2, random_state=0).fit(sents)
he = HashEmbedding(dim=4, random_state=0).fit(sents)
print(np.round(ft.get_vector("runs"), 10).tolist())
print(np.round(he.get_vector("runs"), 10).tolist())
print(feature_hashing([{"a": 1.0, "bc": 2.0}, ["x", "y"]], n_features=8).tolist())
"""


def test_string_hashing_is_the_same_in_each_process():
    """Issue 22: the built-in hash() of a string changes with the process."""
    import os
    import subprocess
    import sys
    outputs = set()
    for seed in ("0", "1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=os.pathsep.join(sys.path))
        outputs.add(subprocess.run([sys.executable, "-c", HASH_PROBE], env=env, check=True,
                                   capture_output=True, text=True).stdout)
    assert len(outputs) == 1


def test_feature_hashing_columns_follow_crc32():
    from zlib import crc32
    from nupyml.embed import feature_hashing
    row = feature_hashing([{"alpha": 3.0}], n_features=16, seed=0)[0]
    h = crc32(b"0\x00alpha")
    expected = np.zeros(16)
    expected[h % 16] = 3.0 if (h >> 1) % 2 == 0 else -3.0
    assert np.array_equal(row, expected)
