"""H9: masked autoregressive flow, k-NN density, conditional KDE.

MAF must assign higher likelihood to in-distribution than out-of-distribution
data; k-NN density must be higher in dense regions; conditional KDE must recover
a bimodal p(y|x) that a mean-regressor would miss.
"""
import pickle

import numpy as np
import pytest

from nupyml.base import clone
from nupyml.nn import MAF
from nupyml.neighbors import KNNDensity
from nupyml.nonparametric import ConditionalKDE


def test_maf_scores_in_distribution_higher():
    rng = np.random.RandomState(0)
    X = rng.multivariate_normal([1, -1], [[1, 0.7], [0.7, 1]], 400)
    maf = MAF(2, n_transforms=4, hidden=(32, 32), n_epochs=150,
              random_state=0).fit(X)
    ll_in = maf.score_samples(X).mean()
    ll_out = maf.score_samples(rng.uniform(-6, 6, (200, 2))).mean()
    assert np.isfinite(ll_in)
    assert ll_in > ll_out                              # exact-likelihood density


def test_maf_training_reduces_nll():
    rng = np.random.RandomState(1)
    X = rng.randn(300, 2) @ np.array([[1.0, 0.5], [0.0, 1.0]])
    maf = MAF(2, n_transforms=3, n_epochs=5, random_state=0)
    before = -maf.log_prob(X).data.mean()
    maf.fit(X)
    after = -maf.log_prob(X).data.mean()
    assert after < before


def test_knn_density_is_higher_in_dense_regions():
    rng = np.random.RandomState(0)
    data = rng.randn(600, 2)                            # dense at the origin
    kd = KNNDensity(k=10).fit(data)
    center = kd.score_samples(np.array([[0.0, 0.0]]))[0]
    edge = kd.score_samples(np.array([[4.0, 4.0]]))[0]
    assert center > edge                               # denser -> higher log-density


def test_conditional_kde_recovers_bimodal_distribution():
    rng = np.random.RandomState(0)
    X = rng.uniform(-1, 1, (500, 1))
    # given x, y is +2 OR -2 -> the conditional MEAN (0) never occurs
    y = np.where(rng.rand(500) < 0.5, 2.0, -2.0) + 0.2 * rng.randn(500)
    ckde = ConditionalKDE(bandwidth_x=0.3, bandwidth_y=0.4).fit(X, y)
    grid = np.linspace(-4, 4, 200)
    dens = ckde.pdf([0.0], grid)
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(dens)
    modes = np.sort(grid[peaks])
    assert len(modes) >= 2                             # bimodal, not unimodal
    assert modes[0] < -1 and modes[-1] > 1             # near -2 and +2
    # the conditional mean sits between the modes (where no data is)
    assert abs(ckde.conditional_mean(np.array([[0.0]]))[0]) < 0.5


def test_maf_fit_uses_the_parameters_from_set_params():
    X = np.random.RandomState(0).randn(30, 3)
    maf = MAF(3, n_transforms=2, hidden=(8,), n_epochs=2, random_state=0)
    maf.set_params(n_transforms=5).fit(X)
    fresh = MAF(3, n_transforms=5, hidden=(8,), n_epochs=2, random_state=0).fit(X)
    assert len(maf.transforms) == 5
    np.testing.assert_array_equal(maf.score_samples(X), fresh.score_samples(X))


def test_a_maf_pickled_before_it_stored_its_parameters_still_works():
    X = np.random.RandomState(0).randn(30, 3)
    maf = MAF(3, n_transforms=2, hidden=(8, 6), n_epochs=2, random_state=0).fit(X)
    expected = maf.score_samples(X)
    # the attributes that such a pickle holds: d and _rng, and no n_features
    state = vars(maf)
    for name in ("n_features", "n_transforms", "hidden", "random_state"):
        del state[name]
    state.update(d=3, _rng=np.random.RandomState(0))
    old = pickle.loads(pickle.dumps(maf))
    np.testing.assert_array_equal(old.score_samples(X), expected)
    params = old.get_params()
    assert (params["n_features"], params["n_transforms"], params["hidden"]) == (3, 2, (8, 6))
    assert clone(old).fit(X).score_samples(X).shape == (30,)
    assert old.fit(X).score_samples(X).shape == (30,)


@pytest.mark.xfail(strict=True, reason="TigreGotico/nupyml#57 gatekeeper: G2")
def test_maf_fit_keeps_the_dtype_of_astype():
    X = np.random.RandomState(0).randn(30, 3)
    maf = MAF(3, n_transforms=2, hidden=(8,), n_epochs=2, random_state=0).astype(np.float32).fit(X)
    assert {p.data.dtype for p in maf.parameters()} == {np.dtype(np.float32)}


@pytest.mark.xfail(strict=True, reason="TigreGotico/nupyml#57 gatekeeper: G2")
def test_maf_with_a_random_state_instance_draws_its_weights_once():
    X = np.random.RandomState(0).randn(30, 3)
    make = dict(n_transforms=2, hidden=(8,), n_epochs=2)
    seeded = MAF(3, random_state=0, **make).fit(X)
    instance = MAF(3, random_state=np.random.RandomState(0), **make).fit(X)
    np.testing.assert_array_equal(instance.score_samples(X), seeded.score_samples(X))
