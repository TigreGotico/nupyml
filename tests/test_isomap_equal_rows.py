"""Isomap on tables with equal rows, which are joined by edges of length 0."""
import numpy as np
import pytest
from scipy.spatial.distance import pdist
from sklearn import manifold as sk

from nupyml.manifold import Isomap

_rows = np.random.default_rng(0).normal(size=(120, 3))


@pytest.mark.parametrize("X", [
    np.vstack([_rows, _rows[:5]]),
    np.repeat(_rows[:40], 3, axis=0),
], ids=["5 pairs", "each row 3 times"])
def test_equal_rows_agree_with_scikit_learn(X):
    ours = Isomap(n_neighbors=10).fit_transform(X)
    theirs = sk.Isomap(n_neighbors=10).fit_transform(X)
    np.testing.assert_allclose(pdist(ours), pdist(theirs), atol=1e-6)
