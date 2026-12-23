"""nupyml builds scipy sparse arrays, not the deprecated matrices (issue 54)."""
import re
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn import manifold as sk_manifold
from sklearn import random_projection as sk_projection
from sklearn.feature_extraction import text as sk_text

import nupyml
import nupyml.linear_model as lm
import nupyml.naive_bayes as nb
import nupyml.neighbors as neighbors
from nupyml.cluster import SpectralClustering
from nupyml.ensemble import RandomTreesEmbedding
from nupyml.feature_extraction import (CountVectorizer, FeatureHasher,
                                       HashingVectorizer, TfidfVectorizer)
from nupyml.image.graph_cut import graph_cut_segmentation
from nupyml.manifold import Isomap, TSNEBarnesHut
from nupyml.manifold.tsne_barnes_hut import _joint_probabilities_nn
from nupyml.random_projection import (GaussianRandomProjection,
                                      SparseRandomProjection)
from nupyml.sequence import (HashedLinearTagger, LinearChainCRF, MEMM,
                             StructuredPerceptron)
from nupyml.tree import DecisionTreeClassifier
from nupyml.utils._index32 import narrow_indices
from test_sparse_input import case, make

MATRIX_CALL = re.compile(r"\b(csr|csc|coo|lil|dok|bsr|dia)_matrix\(")
MATRIX_WARNING = r"\s*(csr|csc|coo|lil|dok|bsr|dia)_matrix is being replaced"
DOCS = ["the cat sat on the mat", "the dog ate the cat food", "",
        "a mat and a dog dog"]
TAGGERS = [(HashedLinearTagger, {}), (HashedLinearTagger, {"loss": "perceptron"}),
           (LinearChainCRF, {}), (LinearChainCRF, {"solver": "adagrad"}),
           (MEMM, {}), (StructuredPerceptron, {})]
ONE_ROW = r"use X\[\[i\]\]"


@contextmanager
def matrix_warnings_fail():
    """scipy 2.0 warns when a matrix object is built; make that an error."""
    with warnings.catch_warnings():
        warnings.filterwarnings("error", MATRIX_WARNING, DeprecationWarning)
        yield


@pytest.fixture
def no_matrix_warning():
    """For a test whose oracle builds no matrix of its own."""
    with matrix_warnings_fail():
        yield


def assert_array32(A):
    """A CSR array with the index width that ``csr_matrix`` chose."""
    assert isinstance(A, sp.csr_array)
    assert A.indices.dtype == A.indptr.dtype == np.int32


def sentences():
    rng = np.random.RandomState(0)
    X, y = [], []
    for length in rng.randint(2, 6, size=12):
        counts = np.floor(rng.rand(length, 8) * (rng.rand(length, 8) < 0.4) * 3)
        X.append(counts)
        y.append(rng.randint(0, 3, size=length))
    return X, y


def test_library_code_builds_no_deprecated_sparse_matrix():
    root = Path(nupyml.__file__).parent
    calls = [f"{path.relative_to(root)}:{number}"
             for path in sorted(root.rglob("*.py")) if path.name != "persistence.py"
             for number, line in enumerate(path.read_text().splitlines(), 1)
             if MATRIX_CALL.search(line)]
    assert calls == []


@pytest.mark.parametrize("params", [{}, {"norm": "l1"}, {"norm": None},
                                    {"sublinear_tf": True}])
def test_tfidf_array(params):
    with matrix_warnings_fail():
        X = TfidfVectorizer(**params).fit_transform(DOCS)
    assert_array32(X)
    expected = sk_text.TfidfVectorizer(**params).fit_transform(DOCS).toarray()
    np.testing.assert_allclose(X.toarray(), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("binary", [False, True])
def test_count_array(binary):
    vectorizer = CountVectorizer()
    vectorizer.binary = binary
    with matrix_warnings_fail():
        X = vectorizer.fit_transform(DOCS)
    assert_array32(X)
    expected = sk_text.CountVectorizer(binary=binary).fit_transform(DOCS).toarray()
    np.testing.assert_array_equal(X.toarray(), expected)


def test_hashers_array(no_matrix_warning):
    hashed = FeatureHasher(n_features=8).transform([{"a": 2, "b": 1},
                                                    ["c", "c", "d"], []])
    text = HashingVectorizer(n_features=8).transform(["c c d", ""])
    assert_array32(hashed)
    assert_array32(text)
    # the same tokens go to the same columns with the same signs
    np.testing.assert_array_equal(hashed.toarray()[1], text.toarray()[0])
    assert not text.toarray()[1].any() and not hashed.toarray()[2].any()
    assert np.abs(hashed.toarray()[1]).sum() == 3
    assert_array32(FeatureHasher(n_features=8).transform([]))


def test_random_trees_embedding_array(no_matrix_warning):
    X = np.random.RandomState(0).rand(30, 4)
    make = dict(n_estimators=3, max_depth=3, random_state=0)
    embedded = RandomTreesEmbedding(**make).fit_transform(X)
    assert_array32(embedded)
    dense = RandomTreesEmbedding(sparse_output=False, **make).fit_transform(X)
    np.testing.assert_array_equal(embedded.toarray(), dense)


@pytest.mark.parametrize("to_input", [np.asarray, sp.csr_matrix, sp.csr_array])
def test_sparse_random_projection_array(to_input):
    X = np.random.RandomState(0).rand(20, 9)
    dense = SparseRandomProjection(n_components=4, random_state=0).fit(X)
    with matrix_warnings_fail():
        model = SparseRandomProjection(n_components=4, dense_output=False,
                                       random_state=0).fit(X)
    assert_array32(model.components_)
    np.testing.assert_array_equal(model.components_.toarray(), dense.components_)
    np.testing.assert_allclose(dense.transform(to_input(X)),
                               X @ dense.components_, rtol=0, atol=1e-12)
    np.testing.assert_allclose(model.transform(X), X @ dense.components_,
                               rtol=0, atol=1e-12)


def test_spectral_clustering_sparse_solver(no_matrix_warning):
    # more than 200 rows takes the sparse eigensolver
    rng = np.random.RandomState(0)
    truth = np.repeat([0, 1, 2], 80)
    X = rng.normal(scale=0.3, size=(240, 2)) + 10 * np.eye(3)[truth][:, :2]
    labels = SpectralClustering(n_clusters=3, random_state=0).fit(X).labels_
    assert len(set(zip(truth, labels))) == len(set(labels)) == 3


def test_isomap():
    X = np.random.RandomState(0).rand(40, 5)
    with matrix_warnings_fail():
        ours = Isomap(n_components=2, n_neighbors=8).fit_transform(X)
    theirs = sk_manifold.Isomap(n_components=2, n_neighbors=8,
                                eigen_solver="dense").fit_transform(X)
    np.testing.assert_allclose(np.abs(ours), np.abs(theirs), rtol=0, atol=1e-10)


def test_barnes_hut_tsne(no_matrix_warning):
    X = np.random.RandomState(0).rand(30, 4)
    P = _joint_probabilities_nn(X, 5.0, 10)
    assert isinstance(P, sp.csr_array)
    np.testing.assert_allclose(P.toarray(), P.toarray().T, rtol=0, atol=1e-15)
    np.testing.assert_allclose(P.sum(), 1.0, rtol=0, atol=1e-12)
    distance = ((X[:, None] - X[None]) ** 2).sum(axis=2)
    np.fill_diagonal(distance, np.inf)
    near = np.zeros((30, 30), bool)
    np.put_along_axis(near, np.argsort(distance, axis=1)[:, :10], True, axis=1)
    np.testing.assert_array_equal(P.toarray() > 0, near | near.T)
    embedding = TSNEBarnesHut(perplexity=5.0, max_iter=20,
                              random_state=0).fit_transform(X)
    assert np.isfinite(embedding).all()


def test_graph_cut(no_matrix_warning):
    truth = np.zeros((8, 8), int)
    truth[2:6, 2:6] = 1
    image = 0.1 + 0.8 * truth
    found = graph_cut_segmentation(image, [(3, 3)], [(0, 0)])
    np.testing.assert_array_equal(found, truth)


@pytest.mark.parametrize("cls, params", TAGGERS)
def test_taggers_take_matrices_and_arrays(cls, params):
    X, y = sentences()
    params = dict(params, n_labels=3)
    if "random_state" in cls().get_params():
        params["random_state"] = 0
    dense = cls(**params).fit(X, y)
    for to_input in (sp.csr_matrix, sp.coo_matrix, sp.csr_array):
        # built here, so that only nupyml's own matrices can warn below
        given = [to_input(s) for s in X]
        with warnings.catch_warnings():
            # scipy itself builds a csr_matrix to convert the caller's coo_matrix
            if to_input is not sp.coo_matrix:
                warnings.filterwarnings("error", MATRIX_WARNING, DeprecationWarning)
            model = cls(**params).fit(given, y)
            predicted = model.predict(given)
        np.testing.assert_allclose(model.weights_, dense.weights_, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(np.concatenate(predicted),
                                      np.concatenate(dense.predict(X)))


@pytest.mark.parametrize("cls, params", TAGGERS)
def test_taggers_build_no_matrix_from_dense_or_ids(no_matrix_warning, cls, params):
    X, y = sentences()
    ids = [np.where(s > 0, np.arange(8), -1) for s in X]
    for given in (X, ids):
        model = cls(n_labels=3, n_features=8, **params).fit(given, y)
        assert len(model.predict(given)) == len(X)


@pytest.mark.parametrize("dense_output", [True, False])
@pytest.mark.parametrize("to_input", [np.asarray, sp.csr_matrix, sp.csr_array])
def test_sparse_projection_output_form(to_input, dense_output):
    X = np.random.RandomState(0).rand(20, 9)
    X[X < 0.6] = 0.0
    model = SparseRandomProjection(n_components=4, dense_output=dense_output,
                                   random_state=0).fit(X)
    out = model.transform(to_input(X))
    theirs = sk_projection.SparseRandomProjection(
        n_components=4, dense_output=dense_output, random_state=0).fit(X)
    assert sp.issparse(out) == sp.issparse(theirs.transform(to_input(X)))
    if sp.issparse(out):
        assert_array32(out)
        out = out.toarray()
    components = model.components_
    if sp.issparse(components):
        components = components.toarray()
    np.testing.assert_allclose(out, X @ components, rtol=0, atol=1e-12)


def test_gaussian_projection_of_sparse_input_is_dense():
    X = np.random.RandomState(0).rand(20, 9)
    model = GaussianRandomProjection(n_components=4, random_state=0).fit(X)
    out = model.transform(sp.csr_array(X))
    np.testing.assert_allclose(out, X @ model.components_, rtol=0, atol=1e-12)


@pytest.mark.parametrize("cls", [lm.LinearRegression, lm.Ridge,
                                 lm.LogisticRegression, nb.MultinomialNB,
                                 nb.GaussianNB, neighbors.KNeighborsClassifier,
                                 DecisionTreeClassifier,
                                 SparseRandomProjection])
def test_one_sparse_row_is_refused(cls):
    X = np.random.RandomState(0).randint(0, 3, size=(20, 5)).astype(float)
    y = np.arange(20) % 2
    model = cls().fit(X, y)
    row = sp.csr_array(X)[0]
    method = getattr(model, "predict", None) or model.transform
    with pytest.raises(ValueError, match=ONE_ROW):
        method(row)
    with pytest.raises(ValueError, match=ONE_ROW):
        cls().fit(row, y[:5])


@pytest.mark.parametrize("cls, params", TAGGERS)
def test_taggers_refuse_one_sparse_row(cls, params):
    X, y = sentences()
    model = cls(n_labels=3, **params).fit(X, y)
    row = sp.csr_array(X[0])[0]
    for given in (row, [row], [sp.csr_array(X[0]), row]):
        with pytest.raises(ValueError, match=ONE_ROW):
            model.predict(given)


@pytest.mark.parametrize("name", lm.__all__ + nb.__all__ + neighbors.__all__)
def test_array_input_builds_no_matrix(name):
    module = next(m for m in (lm, nb, neighbors) if name in m.__all__)
    cls = getattr(module, name)
    X, y = case(name)
    given = sp.csr_array(X)
    with matrix_warnings_fail():
        try:
            model = make(cls).fit(given, y)
        except TypeError as refusal:
            # these neighbour estimators take dense input only
            assert module is neighbors and "Sparse input" in str(refusal)
            return
        for method in ("predict", "predict_proba", "predict_log_proba",
                       "decision_function", "transform"):
            if hasattr(model, method):
                getattr(model, method)(given)


@pytest.mark.parametrize("to_input", [sp.csr_matrix, sp.csr_array, sp.coo_array])
def test_a_sparse_table_is_one_sentence_for_each_row(to_input):
    X, y = sentences()
    model = LinearChainCRF(n_labels=3).fit(X, y)
    rows = [row[None] for row in np.concatenate(X)]
    np.testing.assert_array_equal(model.predict(to_input(np.concatenate(X))),
                                  model.predict(rows))


def test_narrow_indices_keeps_an_index_that_needs_64_bits():
    wide = 2 ** 40
    A = sp.csr_array((np.ones(1), ([0], [wide - 1])), shape=(1, wide))
    assert narrow_indices(A).indices.tolist() == [wide - 1]
