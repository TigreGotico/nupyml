import numpy as np
import pytest

from nupyml.pipeline import Pipeline, make_pipeline, FeatureUnion, ColumnTransformer
from nupyml.preprocessing import StandardScaler, MinMaxScaler
from nupyml.decomposition import PCA
from nupyml.linear_model import LogisticRegression
from nupyml.naive_bayes import MultinomialNB
from nupyml.feature_extraction import CountVectorizer, TfidfVectorizer
from nupyml.model_selection import GridSearchCV, cross_val_score
from nupyml.datasets import make_classification, make_blobs
from nupyml.base import clone

DOCS = [
    "the cat sat on the mat",
    "the dog barked at the cat",
    "dogs and cats are pets",
    "stock markets rallied today",
    "investors bought stocks and bonds",
    "the market closed higher today",
]
LABELS = np.array(["pets", "pets", "pets", "finance", "finance", "finance"])


def test_count_vectorizer_basics():
    cv = CountVectorizer()
    X = cv.fit_transform(DOCS)
    assert X.shape[0] == 6
    vocab = cv.vocabulary_
    assert "cat" in vocab and "the" in vocab
    row = X[0].toarray().ravel()
    assert row[vocab["the"]] == 2
    X2 = cv.transform(["the cat"])
    assert X2[0, vocab["cat"]] == 1


def test_count_vectorizer_ngrams_and_limits():
    cv = CountVectorizer(ngram_range=(1, 2), min_df=1)
    X = cv.fit_transform(DOCS)
    assert any(" " in t for t in cv.vocabulary_)
    cv2 = CountVectorizer(max_features=5)
    cv2.fit(DOCS)
    assert len(cv2.vocabulary_) == 5


def test_tfidf_matches_sklearn():
    import sklearn.feature_extraction.text as sktext
    ours = TfidfVectorizer().fit_transform(DOCS).toarray()
    ref = sktext.TfidfVectorizer().fit_transform(DOCS).toarray()
    assert ours.shape == ref.shape
    assert np.allclose(ours, ref, atol=1e-10)


def test_text_classification_pipeline():
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("nb", MultinomialNB()),
    ])
    pipe.fit(DOCS, LABELS)
    pred = pipe.predict(["my cat likes the dog", "stocks rallied"])
    assert pred[0] == "pets" and pred[1] == "finance"


def test_pipeline_with_gridsearch():
    X, y = make_classification(n_samples=200, n_features=10, n_informative=4,
                               random_state=0)
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("pca", PCA(n_components=5)),
        ("clf", LogisticRegression()),
    ])
    gs = GridSearchCV(pipe, {"pca__n_components": [2, 5],
                             "clf__C": [0.1, 1.0]}, cv=3)
    gs.fit(X, y)
    assert gs.best_score_ > 0.7
    assert set(gs.best_params_) == {"pca__n_components", "clf__C"}
    assert gs.predict(X).shape == (200,)


def test_pipeline_clone_and_params():
    pipe = make_pipeline(StandardScaler(), LogisticRegression())
    c = clone(pipe)
    assert c is not pipe
    params = pipe.get_params()
    assert "logisticregression__C" in params
    pipe.set_params(logisticregression__C=5.0)
    assert pipe.named_steps["logisticregression"].C == 5.0


def test_cross_val_score_on_pipeline():
    X, y = make_blobs(n_samples=150, centers=3, cluster_std=1.0, random_state=1)
    pipe = make_pipeline(StandardScaler(), LogisticRegression())
    scores = cross_val_score(pipe, X, y, cv=5)
    assert len(scores) == 5 and scores.mean() > 0.9


def test_feature_union():
    X = np.random.RandomState(0).normal(size=(50, 4))
    fu = FeatureUnion([("pca", PCA(n_components=2)),
                       ("scale", StandardScaler())])
    Xt = fu.fit_transform(X)
    assert Xt.shape == (50, 6)


def test_column_transformer():
    X = np.random.RandomState(1).normal(size=(30, 5))
    ct = ColumnTransformer([
        ("std", StandardScaler(), [0, 1]),
        ("mm", MinMaxScaler(), [2]),
    ], remainder="passthrough")
    Xt = ct.fit_transform(X)
    assert Xt.shape == (30, 5)
    assert np.allclose(Xt[:, 0].mean(), 0, atol=1e-10)
    assert Xt[:, 2].min() == 0 and Xt[:, 2].max() == 1
    assert np.allclose(Xt[:, 3:], X[:, 3:])


SKIPPED = ["passthrough", None]


def _pipelines(skip):
    """Our pipeline and the scikit-learn one, with a skipped step before and after."""
    from sklearn import linear_model, pipeline, preprocessing
    ours = Pipeline([("a", skip), ("scale", StandardScaler()), ("b", skip),
                     ("clf", LogisticRegression(max_iter=1000, tol=1e-10))])
    theirs = pipeline.Pipeline([("a", skip), ("scale", preprocessing.StandardScaler()),
                                ("b", skip),
                                ("clf", linear_model.LogisticRegression(tol=1e-10,
                                                                        max_iter=1000))])
    return ours, theirs


@pytest.mark.parametrize("skip", SKIPPED)
def test_pipeline_skips_a_passthrough_step(skip, tmp_path):
    from nupyml.persistence import load, save
    X, y = make_classification(n_samples=60, n_features=4, random_state=0)
    ours, theirs = _pipelines(skip)
    ours.fit(X, y)
    theirs.fit(X, y)
    save(ours, tmp_path / "model.nupy")
    for model in (ours, load(tmp_path / "model.nupy"), clone(ours).fit(X, y)):
        np.testing.assert_array_equal(model.predict(X), theirs.predict(X))
        np.testing.assert_allclose(model.predict_proba(X), theirs.predict_proba(X), atol=1e-5)
        np.testing.assert_allclose(model.decision_function(X), theirs.decision_function(X),
                                   atol=1e-4)
        assert model.score(X, y) == theirs.score(X, y)
        assert model.named_steps["a"] == skip


@pytest.mark.parametrize("skip", SKIPPED)
def test_pipeline_with_a_final_passthrough_transforms(skip):
    from sklearn import pipeline, preprocessing
    X = np.random.default_rng(0).standard_normal((20, 3))
    ours = Pipeline([("scale", StandardScaler()), ("end", skip)])
    theirs = pipeline.Pipeline([("scale", preprocessing.StandardScaler()), ("end", skip)])
    np.testing.assert_allclose(ours.fit_transform(X), theirs.fit_transform(X), atol=1e-12)
    np.testing.assert_allclose(ours.transform(X), theirs.transform(X), atol=1e-12)
    assert not hasattr(ours, "_estimator_type") or ours._estimator_type is None
    with pytest.raises(AttributeError):
        ours.predict(X)
    np.testing.assert_array_equal(Pipeline([("only", skip)]).fit_transform(X), X)


@pytest.mark.parametrize("skip", SKIPPED)
def test_onnx_export_of_a_pipeline_with_a_passthrough_step(skip):
    onnx_models = pytest.importorskip("onnx_models")
    from nupyml.export import to_onnx
    X, y = make_classification(n_samples=60, n_features=4, random_state=0)
    ours, theirs = _pipelines(skip)
    ours.fit(X, y)
    labels, proba = onnx_models.run(to_onnx(ours, dtype=np.float64), [X])
    theirs.fit(X, y)
    np.testing.assert_array_equal(labels, theirs.predict(X))
    np.testing.assert_allclose(proba, theirs.predict_proba(X), atol=1e-5)


def _unfinished(end):
    inner = Pipeline([("scale", StandardScaler()), ("end", end)])
    return {"last": inner,
            "nested": Pipeline([("inner", inner), ("end", end)]),
            "nothing left": Pipeline([("a", end), ("b", end)])}


@pytest.mark.parametrize("name", ["last", "nested", "nothing left"])
@pytest.mark.parametrize("end", SKIPPED)
def test_onnx_export_of_a_pipeline_that_ends_with_a_passthrough_step(end, name):
    onnx_models = pytest.importorskip("onnx_models")
    from sklearn import preprocessing
    from nupyml.export import to_onnx
    X = np.random.default_rng(0).standard_normal((20, 3))
    model = _unfinished(end)[name].fit(X)
    out, = onnx_models.run(to_onnx(model, dtype=np.float64), [X])
    expected = X if name == "nothing left" else preprocessing.StandardScaler().fit_transform(X)
    np.testing.assert_allclose(out, expected, atol=1e-12)
