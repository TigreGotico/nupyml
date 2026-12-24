"""Constant features, mostly zero columns and classes of one sample."""
import numpy as np
import pytest

from nupyml.anomaly import MahalanobisRejector, TrustScoreRejector
from nupyml.discriminant import RegularizedDiscriminantAnalysis
from nupyml.naive_bayes import AODE, TreeAugmentedNB


@pytest.mark.parametrize("value", [0.1, 1.0, 1234.567, 1e6 + 0.1])
@pytest.mark.parametrize("pooling", [0.0, 1.0])
def test_rda_refuses_a_constant_feature(value, pooling):
    rng = np.random.RandomState(0)
    y = np.repeat([0, 1], [89, 90])
    X = np.column_stack([rng.normal(size=(179, 3)) + y[:, None], np.full(179, value)])
    with pytest.raises(ValueError, match="singular"):
        RegularizedDiscriminantAnalysis(pooling).fit(X, y)


@pytest.mark.parametrize("cls", [TreeAugmentedNB, AODE])
@pytest.mark.parametrize("sign", [1, -1])
def test_a_mostly_zero_continuous_column_keeps_its_information(cls, sign):
    rng = np.random.RandomState(0)
    y = np.repeat([0, 1], 200)
    X = np.zeros((400, 2))
    X[200:260, 0] = sign * rng.uniform(0.1, 1.0, 60)     # non-zero only in class 1
    X[:, 1] = rng.normal(size=400)
    model = cls().fit(X, y)
    assert (model.predict(np.column_stack([np.full(20, sign * 0.5),
                                           rng.normal(size=20)])) == 1).all()


def test_trust_score_of_a_removed_sample_uses_its_first_neighbour():
    # alpha removes 9.0 from class 0: its nearest member is then 1.0, 8 away
    X = np.array([[0.0], [0.5], [1.0], [9.0], [20.0], [20.5], [21.0], [21.5]])
    y = np.repeat([0, 1], 4)

    class Truth(TrustScoreRejector):
        def fit(self, X, y):
            self.classes_ = np.unique(y)
            return self

        def predict(self, X):
            return (np.asarray(X)[:, 0] > 15).astype(int)

    model = TrustScoreRejector(Truth(), n_neighbors=2, alpha=0.25, reject_fraction=0.0).fit(X, y)
    assert model.threshold_ == pytest.approx(11 / 8)


def test_mahalanobis_a_class_of_one_sample_does_not_know_itself():
    rng = np.random.RandomState(0)
    X = np.vstack([rng.normal(size=(50, 2)), [[30.0, 30.0]]])
    model = MahalanobisRejector(reject_fraction=0.0).fit(X, np.repeat([0, 1], [50, 1]))
    assert model.threshold_ < -100
