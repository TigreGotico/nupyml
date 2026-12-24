"""A number of neighbours below 1 is a ValueError that names the parameter."""
import subprocess
import sys

import numpy as np
import pytest

from nupyml.cluster import OPTICS, SpectralClustering
from nupyml.feature_selection import mutual_info_classif, mutual_info_regression
from nupyml.manifold import Isomap, LocallyLinearEmbedding, SpectralEmbedding, TSNEBarnesHut
from nupyml.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from nupyml.outlier import LocalOutlierFactor
from nupyml.semi_supervised import LabelPropagation, LabelSpreading

X = np.random.RandomState(0).normal(size=(40, 3))
y = np.arange(40) % 2

# A KD-tree that gets k=0 can stop the interpreter, so these run in a new process.
CRASHING = {
    "TrustScoreRejector-fit": "TrustScoreRejector(n_neighbors={k}).fit(X, y)",
    "DeepKNNRejector-fit": "DeepKNNRejector(n_neighbors={k}).fit(X)",
    "DeepKNNRejector-score": "DeepKNNRejector().fit(X).set_params(n_neighbors={k})"
                             ".score_samples(X)",
}


@pytest.mark.parametrize("k", [0, -1])
@pytest.mark.parametrize("case", CRASHING)
def test_a_rejector_refuses_the_count(case, k):
    code = ("import numpy as np\n"
            "from nupyml.anomaly import DeepKNNRejector, TrustScoreRejector\n"
            "X = np.random.RandomState(0).normal(size=(40, 3))\n"
            "y = np.arange(40) % 2\n" + CRASHING[case].format(k=k))
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         timeout=60)
    assert run.returncode == 1, run.returncode
    last = run.stderr.strip().splitlines()[-1]
    assert last == f"ValueError: n_neighbors must be a whole number of at least 1, got {k}"


CALLS = {
    "SpectralClustering": lambda k: SpectralClustering(
        affinity="nearest_neighbors", n_neighbors=k).fit(X),
    "SpectralEmbedding": lambda k: SpectralEmbedding(
        affinity="nearest_neighbors", n_neighbors=k).fit_transform(X),
    "TSNEBarnesHut": lambda k: TSNEBarnesHut(n_neighbors=k).fit(X),
    "Isomap": lambda k: Isomap(n_neighbors=k).fit(X),
    "LocallyLinearEmbedding": lambda k: LocallyLinearEmbedding(n_neighbors=k).fit(X),
    "LocalOutlierFactor": lambda k: LocalOutlierFactor(n_neighbors=k).fit(X),
    "LabelPropagation": lambda k: LabelPropagation(kernel="knn", n_neighbors=k).fit(X, y),
    "LabelSpreading": lambda k: LabelSpreading(kernel="knn", n_neighbors=k).fit(X, y),
    "mutual_info_classif": lambda k: mutual_info_classif(X, y, n_neighbors=k),
    "mutual_info_regression": lambda k: mutual_info_regression(X, X[:, 0], n_neighbors=k),
    "NearestNeighbors": lambda k: NearestNeighbors(n_neighbors=k).fit(X),
    "KNeighborsClassifier": lambda k: KNeighborsClassifier(n_neighbors=k).fit(X, y),
    "KNeighborsRegressor": lambda k: KNeighborsRegressor(n_neighbors=k).fit(X, X[:, 0]),
    "kneighbors-of-rows": lambda k: NearestNeighbors().fit(X).kneighbors(X, n_neighbors=k),
    "kneighbors-of-fit": lambda k: NearestNeighbors().fit(X).kneighbors(n_neighbors=k),
    "predict": lambda k: KNeighborsClassifier().fit(X, y).set_params(n_neighbors=k).predict(X),
}


@pytest.mark.parametrize("k", [0, -1])
@pytest.mark.parametrize("name", CALLS)
def test_the_count_is_refused_by_name(name, k):
    with pytest.raises(ValueError, match="n_neighbors must be a whole number of at least 1"):
        CALLS[name](k)


@pytest.mark.parametrize("k", [0, -1])
def test_optics_refuses_min_samples(k):
    with pytest.raises(ValueError, match="min_samples must be a whole number of at least 1"):
        OPTICS(min_samples=k).fit(X)


def test_a_kernel_without_neighbours_ignores_the_count():
    LabelPropagation(kernel="rbf", n_neighbors=0).fit(X, y)
    SpectralClustering(n_clusters=2, n_neighbors=0, random_state=0).fit(X)
    SpectralEmbedding(affinity="rbf", n_neighbors=0).fit_transform(X)
