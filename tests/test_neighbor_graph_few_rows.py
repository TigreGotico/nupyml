"""A table with fewer rows than the neighbours that a class asks for."""
import numpy as np
import pytest

from nupyml.anomaly.detectors import KNN
from nupyml.anomaly.rejection import DeepKNNRejector
from nupyml.cluster import SpectralClustering
from nupyml.imbalance._selection import EditedNearestNeighbours
from nupyml.manifold import (UMAP, Isomap, LocallyLinearEmbedding, SpectralEmbedding,
                             TSNEBarnesHut)
from nupyml.neighbors import KNNDensity
from nupyml.outlier import LocalOutlierFactor
from nupyml.semi_supervised import LabelPropagation, LabelSpreading
from nupyml.text.compression import GzipClassifier

def table(n):
    return np.random.default_rng(0).normal(size=(n, 3))


def spectral(n):
    return SpectralClustering(n_clusters=2, affinity="nearest_neighbors", random_state=0)


@pytest.mark.parametrize("n", [2, 5, 9])
def test_spectral_clustering_names_the_parameter_and_the_rows(n):
    message = f"n_neighbors = 10, n_samples_fit = {n}$"
    with pytest.raises(ValueError, match=message):
        spectral(n).fit(table(n))


def test_spectral_clustering_with_as_many_rows_as_neighbours_joins_all_rows():
    W = spectral(10).fit(table(10)).affinity_matrix_
    np.testing.assert_array_equal(W, 1.0 - np.eye(10))


@pytest.mark.parametrize("cls", [Isomap, LocallyLinearEmbedding])
def test_manifold_names_the_parameter_and_the_rows(cls):
    for n in (2, 5):
        with pytest.raises(ValueError, match=f"n_neighbors = 5, n_samples_fit = {n}$"):
            cls().fit_transform(table(n))
    assert cls().fit_transform(table(6)).shape == (6, 2)


def test_knn_density_names_the_parameter_and_the_rows():
    model = KNNDensity().fit(table(9))
    with pytest.raises(ValueError, match="k = 10, n_samples_fit = 9$"):
        model.score_samples(table(2))
    assert np.isfinite(KNNDensity().fit(table(10)).score_samples(table(2))).all()


@pytest.mark.parametrize("n", [2, 3, 5])
def test_knn_detector_uses_the_other_rows(n):
    X = np.arange(n, dtype=float)[:, None] ** 2
    model = KNN().fit(X)
    # the largest distance to another row, which is the (n - 1)-th neighbour
    want = np.abs(X - X.T).max(axis=1)
    np.testing.assert_allclose(model.decision_function(X, _train=True), want)
    assert np.isfinite(model.threshold_)


@pytest.mark.parametrize("make, message", [
    (lambda: DeepKNNRejector().fit(table(4)), "n_neighbors = 5, got 4"),
    (lambda: EditedNearestNeighbours().fit_resample(table(3), [0, 1, 0]),
     "n_neighbors = 3 and 3 samples"),
    (lambda: GzipClassifier().fit(["a", "b"], [0, 1]), "n_neighbors = 3 and 2 texts"),
])
def test_message_names_the_number_of_rows(make, message):
    with pytest.raises(ValueError, match=message):
        make()


@pytest.mark.parametrize("make", [
    lambda: KNN().fit(table(1)),
    lambda: KNN(method="mean").fit(table(1)),
    lambda: SpectralClustering(n_clusters=1, affinity="nearest_neighbors",
                               n_neighbors=1).fit(table(1)),
], ids=["KNN largest", "KNN mean", "SpectralClustering"])
def test_one_row_has_no_neighbour(make):
    with pytest.raises(ValueError, match="at least 2 rows, got 1"):
        make()


@pytest.mark.parametrize("n", [2, 4, 5])
def test_knn_detector_scores_new_rows_with_the_number_of_the_training_rows(n):
    X, new = np.arange(float(n))[:, None], np.array([[-1.0]])
    # the distances from -1 are 1, 2, ..., n, and the (n - 1)-th is n - 1
    np.testing.assert_allclose(KNN().fit(X).decision_function(new), [n - 1])


@pytest.mark.parametrize("fit", [
    lambda X: LocalOutlierFactor().fit(X),
    lambda X: LocalOutlierFactor(novelty=True).fit(X),
    lambda X: SpectralEmbedding().fit(X),
    lambda X: TSNEBarnesHut(max_iter=2).fit(X),
    lambda X: UMAP(n_epochs=2).fit_transform(X),
    lambda X: LabelPropagation(kernel="knn").fit(X, [0]),
    lambda X: LabelSpreading(kernel="knn").fit(X, [0]),
], ids=["LOF", "LOF novelty", "SpectralEmbedding", "TSNEBarnesHut", "UMAP",
        "LabelPropagation", "LabelSpreading"])
def test_a_graph_of_one_row_names_the_rows(fit):
    with pytest.raises(ValueError, match="at least 2 rows, got 1"):
        fit(table(1))


def test_two_rows_are_a_graph():
    X, joined = table(2), 1.0 - np.eye(2)
    # each row is the only neighbour of the other, so the densities are equal
    np.testing.assert_allclose(LocalOutlierFactor().fit(X).negative_outlier_factor_, [-1, -1])
    np.testing.assert_array_equal(SpectralEmbedding().fit(X).affinity_matrix_, joined)
    clusters = SpectralClustering(affinity="nearest_neighbors", n_clusters=2, n_neighbors=1)
    np.testing.assert_array_equal(clusters.fit(X).affinity_matrix_, joined)
    for cls in (LabelPropagation, LabelSpreading):
        np.testing.assert_array_equal(cls(kernel="knn").fit(X, [0, 1]).transduction_, [0, 1])
    for model in (TSNEBarnesHut(max_iter=2), UMAP(n_epochs=2)):
        Y = model.fit_transform(X)
        assert Y.shape == (2, 2) and np.isfinite(Y).all()
