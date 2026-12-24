"""Scale, ties and bare strings: cases that the small classifiers must survive."""
import numpy as np
import pytest
from scipy.spatial.distance import cdist

from nupyml.anomaly import MahalanobisRejector, TrustScoreRejector
from nupyml.datasets import load_wine
from nupyml.discriminant import RegularizedDiscriminantAnalysis
from nupyml.imbalance import CondensedNearestNeighbour
from nupyml.text import GzipClassifier


def _blobs(seed, gap):
    rng = np.random.RandomState(seed)
    y = np.repeat([0, 1, 2], 200)
    return gap * np.array([[0, 0], [1, 0], [0, 1.0]])[y] + rng.normal(size=(600, 2)), y


@pytest.mark.parametrize("gap", [2, 5, 10])
def test_trust_score_refuses_about_the_asked_share(gap):
    model = TrustScoreRejector(reject_fraction=0.05).fit(*_blobs(0, gap))
    assert 0.01 < (model.predict(_blobs(1, gap)[0]) == -1).mean() < 0.12


@pytest.mark.parametrize("n, d", [(200, 20), (60, 50), (600, 300)])
def test_mahalanobis_refuses_about_the_asked_share(n, d):
    rng = np.random.RandomState(0)
    model = MahalanobisRejector(reject_fraction=0.05).fit(rng.normal(size=(n, d)), np.arange(n) % 3)
    assert (model.predict(rng.normal(size=(2000, d))) == -1).mean() < 0.12


@pytest.mark.parametrize("unit", [1e-5, 1e7])
def test_mahalanobis_does_not_depend_on_the_unit(unit):
    rng = np.random.RandomState(0)
    X = rng.normal(size=(400, 2)) @ np.array([[1, 0.99], [0, 0.1]])
    model = MahalanobisRejector().fit(unit * X, np.zeros(400))
    assert model.predict(unit * np.array([[1.0, -1.0]])) == -1


def test_condensed_store_is_right_with_equal_distances():
    X, y = np.array([[0.0], [3.0], [1.0], [2.0]]), np.array([0, 0, 1, 1])
    store, labels = CondensedNearestNeighbour().fit_resample(X, y)
    assert labels[cdist(X, store).argmin(axis=1)].tolist() == y.tolist()


def test_rda_does_not_depend_on_the_unit():
    X, y = load_wine(return_X_y=True)
    X = (X - X.mean(0)) / X.std(0)
    want = RegularizedDiscriminantAnalysis(1.0).fit(X, y).predict_proba(X)
    X[:, 0] *= 1e9
    np.testing.assert_allclose(RegularizedDiscriminantAnalysis(1.0).fit(X, y).predict_proba(X),
                               want, atol=1e-9)


def test_gzip_refuses_one_bare_text():
    model = GzipClassifier(1).fit(["turn on the light", "play music"], ["l", "m"])
    with pytest.raises(TypeError):
        model.predict("play")
    with pytest.raises(TypeError):
        GzipClassifier(1).fit("ab", ["x", "y"])
