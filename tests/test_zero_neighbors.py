"""A number of neighbours below 1 is a ValueError that names the parameter."""
import subprocess
import sys

import numpy as np
import pytest

from nupyml.anomaly import ABOD, KNN
from nupyml.cluster import OPTICS, SpectralClustering
from nupyml.embed import HNSW, IVFPQIndex
from nupyml.ensemble import KNORA
from nupyml.feature_selection import mutual_info_classif, mutual_info_regression
from nupyml.impute import KNNImputer
from nupyml.manifold import Isomap, LocallyLinearEmbedding, SpectralEmbedding, TSNEBarnesHut
from nupyml.multilabel import MLkNN
from nupyml.naive_bayes import GaussianNB
from nupyml.neighbors import KNNDensity, KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from nupyml.outlier import LocalOutlierFactor
from nupyml.recommend import ItemBasedCF, UserBasedCF
from nupyml.search import IVFIndex
from nupyml.semi_supervised import LabelPropagation, LabelSpreading
from nupyml.text import GzipClassifier
from nupyml.tree import DecisionTreeClassifier
from nupyml.tsclass import KNeighborsTimeSeriesClassifier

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


TRIPLES = [(u, i, float(u + i)) for u in range(4) for i in range(4) if u != i]

# A size that is set after the fit is read when the model is used.
SET_LATER = {
    "KNN": ("n_neighbors", lambda: KNN().fit(X), lambda m: m.decision_function(X)),
    "ABOD": ("n_neighbors", lambda: ABOD().fit(X), lambda m: m.decision_function(X)),
    "HNSW": ("ef", lambda: HNSW(random_state=0).fit(X), lambda m: m.query(X[0])),
    "KNORA": ("k", lambda: KNORA([GaussianNB(), DecisionTreeClassifier()], random_state=0).fit(X, y), lambda m: m.predict(X)),
    "KNNImputer": ("n_neighbors", lambda: KNNImputer().fit(X), lambda m: m.transform(X)),
    "IVFIndex": ("n_probe", lambda: IVFIndex(n_clusters=4, random_state=0).fit(X),
                 lambda m: m.query(X[0])),
    "IVFPQIndex": ("n_probe", lambda: IVFPQIndex(n_cells=4, n_subvectors=3, n_codes=4,
                                                 random_state=0).fit(X), lambda m: m.query(X[0])),
    "KNNDensity": ("k", lambda: KNNDensity().fit(X), lambda m: m.score_samples(X)),
    "UserBasedCF": ("k", lambda: UserBasedCF().fit(TRIPLES), lambda m: m.predict(0, 0)),
    "ItemBasedCF": ("k", lambda: ItemBasedCF().fit(TRIPLES), lambda m: m.predict(0, 0)),
    "MLkNN": ("k", lambda: MLkNN(k=3).fit(X, np.stack([y, 1 - y], axis=1)),
              lambda m: m.predict(X)),
    "GzipClassifier": ("n_neighbors", lambda: GzipClassifier().fit(["a b", "a c", "d e", "d f"],
                                                                   [0, 0, 1, 1]),
                       lambda m: m.predict(["a"])),
    "KNeighborsTimeSeriesClassifier": (
        "n_neighbors", lambda: KNeighborsTimeSeriesClassifier().fit(X, y),
        lambda m: m.predict(X[:2])),
    "LabelPropagation": ("n_neighbors", lambda: LabelPropagation(kernel="knn").fit(X, y),
                         lambda m: m.predict(X)),
}


@pytest.mark.parametrize("k", [0, -1])
@pytest.mark.parametrize("name", SET_LATER)
def test_a_size_set_after_the_fit_is_refused(name, k):
    size, fit, use = SET_LATER[name]
    model = fit()
    use(model)
    with pytest.raises(ValueError, match=f"^{size} must be a whole number of at least 1"):
        use(model.set_params(**{size: k}))


def test_a_kernel_without_neighbours_ignores_the_count():
    LabelPropagation(kernel="rbf", n_neighbors=0).fit(X, y)
    SpectralClustering(n_clusters=2, n_neighbors=0, random_state=0).fit(X)
    SpectralEmbedding(affinity="rbf", n_neighbors=0).fit_transform(X)
