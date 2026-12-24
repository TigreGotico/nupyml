"""The solvers that start from a random vector take their seed from the estimator."""
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from nupyml.anomaly import PCAReconstructionDetector
from nupyml.cluster import SpectralClustering
from nupyml.decomposition import NMF, TruncatedSVD


def sparse_data(kind=sp.csr_array):
    rng = np.random.RandomState(0)
    X = rng.normal(size=(60, 40)) * (rng.uniform(size=(60, 40)) < 0.2)
    return kind(X)


@pytest.mark.parametrize("kind", [sp.csr_array, sp.csc_array, sp.csr_matrix])
def test_two_fits_of_a_sparse_matrix_give_equal_bits(kind):
    X = sparse_data(kind)
    first, second = (TruncatedSVD(5, random_state=0) for _ in range(2))
    assert np.array_equal(first.fit_transform(X), second.fit_transform(X))
    assert np.array_equal(first.components_, second.components_)


def test_the_global_seed_decides_a_fit_with_no_random_state():
    X, results = sparse_data(), []
    for _ in range(2):
        np.random.seed(3)
        results.append(TruncatedSVD(5).fit_transform(X))
    assert np.array_equal(*results)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_sparse_fit_equals_the_dense_svd_up_to_sign(seed):
    X = sparse_data()
    model = TruncatedSVD(5, random_state=seed)
    Z = model.fit_transform(X)
    U, S, Vt = np.linalg.svd(X.toarray(), full_matrices=False)
    assert model.singular_values_ == pytest.approx(S[:5])
    signs = np.sign(np.sum(model.components_ * Vt[:5], axis=1))
    np.testing.assert_allclose(model.components_, signs[:, None] * Vt[:5], atol=1e-8)
    np.testing.assert_allclose(Z, U[:, :5] * S[:5] * signs, atol=1e-8)


def test_a_truncated_svd_saved_without_a_seed_still_fits():
    model = TruncatedSVD(3)
    del model.random_state
    assert model.get_params()["random_state"] is None
    assert model.fit_transform(sparse_data()).shape == (60, 3)


@pytest.mark.parametrize("make", [lambda: TruncatedSVD(3),
                                  lambda: NMF(3, init="nndsvd", max_iter=2)],
                         ids=["tsvd", "nndsvd"])
def test_a_sparse_fit_does_not_warn_about_the_global_state(make):
    model = make()
    X = abs(sparse_data())
    np.random.seed(0)           # a seeded global state makes scipy warn when it reads it
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.fit(X)


def three_blobs():
    rng = np.random.RandomState(0)
    centres = np.repeat([[0.0, 0.0], [50.0, 0.0], [0.0, 50.0]], 100, axis=0)
    return centres + rng.normal(size=(300, 2))


def test_two_spectral_fits_give_equal_labels():
    # three parts with no link between them and two clusters: the eigenvalue 0 has three
    # eigenvectors, and the start vector decides which two parts share a cluster
    X = three_blobs()
    labels = [SpectralClustering(2, affinity="nearest_neighbors", random_state=0).fit(X).labels_
              for _ in range(8)]
    for other in labels[1:]:
        assert np.array_equal(other, labels[0])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_spectral_clustering_finds_three_separate_groups_of_a_large_table(seed):
    # no affinity links the groups, so the eigenvalue 0 occurs three times
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(500, 2))
    group = rng.randint(0, 3, 500)
    X += 8 * group[:, None]
    for _ in range(3):
        labels = SpectralClustering(3, random_state=0).fit(X).labels_
        assert np.array_equal(labels[:, None] == labels, group[:, None] == group)


def test_spectral_clustering_takes_fewer_rows_than_clusters():
    X = 3.0 * np.arange(5)[:, None]
    labels = SpectralClustering(random_state=0).fit(X).labels_
    assert len(set(labels.tolist())) == 5


def low_rank_table():
    rng = np.random.RandomState(0)
    return rng.normal(size=(600, 2)) @ rng.normal(size=(2, 100)) + rng.normal(size=(600, 100))


def test_the_detector_scores_do_not_depend_on_the_global_state():
    X, scores = low_rank_table(), []
    for global_seed in (1, 2):
        np.random.seed(global_seed)
        scores.append(PCAReconstructionDetector(random_state=0).fit(X).decision_function(X))
    assert np.array_equal(*scores)


def test_the_detector_scores_agree_with_the_dense_svd():
    X = low_rank_table()
    scores = PCAReconstructionDetector(random_state=0).fit(X).decision_function(X)
    Xc = X - X.mean(axis=0)
    Vt = np.linalg.svd(Xc, full_matrices=False)[2][:2]
    np.testing.assert_allclose(scores, np.linalg.norm(Xc - Xc @ Vt.T @ Vt, axis=1), rtol=1e-3)
