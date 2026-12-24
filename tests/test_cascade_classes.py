"""The training part of ``CascadeForestClassifier`` can lack a class."""
import numpy as np
import pytest

from nupyml.datasets import make_blobs
from nupyml.ensemble import CascadeForestClassifier


@pytest.mark.parametrize("rare", [0, 1, 2])
def test_each_column_keeps_its_class_when_a_part_lacks_one(rare):
    X, y = make_blobs(n_samples=90, n_features=4, centers=3, cluster_std=1.0,
                      random_state=0)
    keep = y != rare
    keep[np.flatnonzero(y == rare)[0]] = True      # one row: some seeds hold it out
    X, y = X[keep], y[keep]
    common = y != rare
    lacked = 0
    for seed in range(10):
        model = CascadeForestClassifier(n_layers=2, n_estimators=5, random_state=seed)
        proba = model.fit(X, y).predict_proba(X)
        assert proba.shape == (len(X), 3)
        np.testing.assert_allclose(proba.sum(axis=1), 1)
        assert (model.predict(X)[common] == y[common]).mean() > 0.95
        lacked += not proba[:, rare].any()
    assert lacked
