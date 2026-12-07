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


def _blake(text, seed):
    import hashlib
    digest = hashlib.blake2b(text.encode(), digest_size=8,
                             salt=seed.to_bytes(2, "little")).digest()
    return int.from_bytes(digest, "little")


def test_feature_hashing_column_and_sign_follow_the_seeded_hash():
    from nupyml.embed import feature_hashing
    row = feature_hashing([{"alpha": 3.0}], n_features=16, seed=5)[0]
    h = _blake("alpha", 5)
    expected = np.zeros(16)
    expected[h % 16] = 3.0 if h >> 63 else -3.0
    assert np.array_equal(row, expected)


def _tokens(n, length=6):
    rng = np.random.RandomState(0)
    return ["".join(row) for row in rng.choice(list("abcdefghijklmnopqrstuvwxyz"), (n, length))]


def test_two_seeds_give_two_hash_functions():
    """With crc32 and a seed prefix, tokens that share a slot under one seed
    shared a slot under each seed (rate 1.0). Independent functions: 1/64."""
    from nupyml.embed import HashEmbedding
    he = HashEmbedding(pool_size=64, n_hashes=2).fit()
    slots = np.array([he._hashes(t) for t in _tokens(2000)])
    first, second = np.triu_indices(len(slots), k=1)
    share_0 = slots[first, 0] == slots[second, 0]
    rate = (slots[first, 1] == slots[second, 1])[share_0].mean()
    assert abs(rate - 1 / 64) < 0.005


def test_the_sign_of_a_hashed_feature_does_not_follow_its_column():
    from nupyml.embed import feature_hashing
    from nupyml.feature_extraction import FeatureHasher, HashingVectorizer
    tokens = _tokens(5000)
    dense = feature_hashing([tokens], n_features=256)[0]
    sparse = FeatureHasher(n_features=256).transform([tokens]).toarray()[0]
    text = HashingVectorizer(n_features=256).transform([" ".join(tokens)]).toarray()[0]
    # 5000 unit features with random signs in 256 columns: the sum of |column|
    # is near 256 * sqrt(2 / pi * 5000 / 256) = 903. With no cancellation it is 5000.
    for row in (dense, sparse, text):
        assert 700 < np.abs(row).sum() < 1100


def test_a_lone_surrogate_is_a_valid_key():
    from nupyml.embed import FastText, HashEmbedding, feature_hashing
    key = "a\ud800b"
    assert feature_hashing([[key]], n_features=8).sum() != 0
    assert HashEmbedding().fit().get_vector(key).shape == (16,)
    assert FastText(dim=4, epochs=1, random_state=0).fit([[key, "ab"]] * 3).get_vector(key).shape == (4,)


@pytest.mark.parametrize("target", [np.zeros(600), np.zeros((300, 2, 3)), np.zeros((600, 1))])
def test_a_target_of_the_wrong_length_or_rank_is_refused(target):
    from nupyml.cross_decomposition import CCA, PLSRegression
    X = np.random.RandomState(0).normal(size=(300, 8))
    for model in (PLSRegression(n_components=2), CCA(n_components=1)):
        with pytest.raises(ValueError):
            model.fit(X, target)


def test_cca_with_a_1d_target_equals_scikit_learn():
    from sklearn.cross_decomposition import CCA as SkCCA
    from nupyml.cross_decomposition import CCA
    rng = np.random.RandomState(0)
    X = rng.normal(size=(300, 8))
    y = X @ rng.normal(size=8) + 0.1 * rng.normal(size=300)
    model = CCA(n_components=1).fit(X, y)
    xs, ys = model.transform(X, y)
    assert xs.shape == (300, 1) and ys.shape == (300, 1)
    sk_x, sk_y = SkCCA(n_components=1).fit(X, y).transform(X, y)
    expected = abs(np.corrcoef(sk_x[:, 0], sk_y[:, 0])[0, 1])
    assert abs(np.corrcoef(xs[:, 0], ys[:, 0])[0, 1]) == pytest.approx(expected, abs=1e-8)


def test_pls_predict_keeps_a_column_target_2d():
    from sklearn.cross_decomposition import PLSRegression as SkPLS
    from nupyml.cross_decomposition import PLSRegression
    rng = np.random.RandomState(0)
    X = rng.normal(size=(300, 8))
    y = (X @ rng.normal(size=8)).reshape(-1, 1)
    assert PLSRegression(n_components=2).fit(X, y).predict(X).shape == SkPLS(n_components=2).fit(X, y).predict(X).shape == (300, 1)


def test_a_numpy_integer_is_a_valid_seed_and_distant_seeds_differ():
    from nupyml.embed import HashEmbedding, feature_hashing
    from nupyml.feature_extraction._hashing import _hash
    tokens = _tokens(200)
    np.testing.assert_array_equal(feature_hashing([tokens], n_features=64, seed=np.int64(3)),
                                  feature_hashing([tokens], n_features=64, seed=3))
    assert HashEmbedding(n_hashes=np.int64(2)).fit().get_vector("abc").shape == (16,)
    assert len({_hash("abc", seed) for seed in (0, 65536, 2 ** 40, -1, 65535)}) == 5


def _regression(n_targets):
    rng = np.random.RandomState(0)
    X = rng.normal(size=(300, 6))
    Y = X @ rng.normal(size=(6, n_targets)) + 0.1 * rng.normal(size=(300, n_targets))
    return X, Y


def test_pls_score_of_a_column_fit_equals_scikit_learn():
    from sklearn.cross_decomposition import PLSRegression as Reference
    from nupyml.cross_decomposition import PLSRegression
    X, Y = _regression(1)
    expected = Reference(n_components=2).fit(X, Y).score(X, Y[:, 0])
    model = PLSRegression(n_components=2).fit(X, Y)
    assert model.score(X, Y[:, 0]) == pytest.approx(expected, abs=1e-9)
    assert model.score(X, Y) == pytest.approx(expected, abs=1e-9)


def test_r2_score_equals_scikit_learn_for_each_target_shape():
    from sklearn.metrics import r2_score as reference
    from nupyml.metrics import r2_score
    rng = np.random.RandomState(0)
    truth = rng.normal(size=(50, 3)) * [1.0, 10.0, 100.0]
    guess = truth + rng.normal(size=(50, 3))
    weight = rng.uniform(0.5, 2.0, size=50)
    assert r2_score(truth, guess) == pytest.approx(reference(truth, guess), abs=1e-12)
    assert r2_score(truth, guess, weight) == pytest.approx(
        reference(truth, guess, sample_weight=weight), abs=1e-12)
    for a, b in ((truth[:, 0], guess[:, :1]), (truth[:, :1], guess[:, 0])):
        assert r2_score(a, b) == pytest.approx(reference(truth[:, 0], guess[:, 0]), abs=1e-12)
    with pytest.raises(ValueError, match="y_true has shape"):
        r2_score(truth, guess[:, :2])
