"""``AnalyticIncrementalClassifier``: the recursive ridge head of ACIL (arXiv:2205.14922).

The oracle is Theorem 1 of the paper: after each phase the weights equal the
joint ridge fit on all rows seen so far, here from scikit-learn or a closed form.
"""
import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.linear_model import Ridge as SkRidge

import nupyml
from nupyml.base import clone
from nupyml.linear_model import AnalyticIncrementalClassifier as Head
from nupyml.utils.estimator_checks import check_estimator

# (rows, labels) of each phase: new classes, old classes again, single rows,
# and a phase with more rows than features, which is split into blocks
PHASES = [(30, [0, 1]), (12, [4]), (1, [2]), (1, [2]), (40, [0, 3, 4]), (7, [5, 6])]


def phases(d=6, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for n, labels in PHASES:
        y = np.array([labels[i % len(labels)] for i in range(n)])
        out.append((rng.standard_normal((n, d)) + y[:, None] * 0.3, y))
    return out


def joint_ridge(H, y, alpha):
    """scikit-learn's ridge on the one-hot targets of all rows, one row per class."""
    T = (y[:, None] == np.unique(y)).astype(float)
    model = SkRidge(alpha=alpha, fit_intercept=False, solver="cholesky").fit(H, T)
    return np.atleast_2d(model.coef_)


@pytest.mark.parametrize("alpha", [0.01, 1.0, 50.0])
@pytest.mark.parametrize("first", ["fit", "partial_fit"])
def test_each_phase_equals_the_joint_ridge_fit(alpha, first):
    model, X_seen, y_seen = Head(alpha=alpha), [], []
    for i, (X, y) in enumerate(phases()):
        getattr(model, first if i == 0 else "partial_fit")(X, y)
        X_seen.append(X)
        y_seen.append(y)
        A, b = np.vstack(X_seen), np.concatenate(y_seen)
        np.testing.assert_array_equal(model.classes_, np.unique(b))
        np.testing.assert_allclose(model.coef_, joint_ridge(A, b, alpha), atol=1e-9)
        np.testing.assert_allclose(model.inverse_gram_,
                                   np.linalg.inv(A.T @ A + alpha * np.eye(6)), atol=1e-9)


def test_hand_computed_example():
    # x=1 is class "a": R = 1/(1+1), w = 1/2.
    # x=2 is class "b": R = 1/(1+1+4), w_a = 1/6, w_b = 2/6.
    model = Head(alpha=1.0).fit([[1.0]], ["a"])
    np.testing.assert_allclose(model.inverse_gram_, [[0.5]])
    np.testing.assert_allclose(model.coef_, [[0.5]])
    model.partial_fit([[2.0]], ["b"])
    np.testing.assert_allclose(model.inverse_gram_, [[1 / 6]])
    np.testing.assert_allclose(model.coef_, [[1 / 6], [1 / 3]])


def test_random_layer_matches_the_joint_ridge_fit_on_its_output():
    W_hidden = np.random.RandomState(3).standard_normal((6, 25))
    model = Head(alpha=0.5, n_expanded=25, random_state=3)
    X_seen, y_seen = [], []
    for X, y in phases():
        model.partial_fit(X, y)
        X_seen.append(X)
        y_seen.append(y)
    H = np.maximum(np.vstack(X_seen) @ W_hidden, 0)
    np.testing.assert_allclose(model.coef_, joint_ridge(H, np.concatenate(y_seen), 0.5),
                               atol=1e-8)
    Q = np.random.default_rng(5).standard_normal((9, 6))
    np.testing.assert_allclose(model.decision_function(Q),
                               np.maximum(Q @ W_hidden, 0) @ model.coef_.T)


def test_later_calls_keep_the_random_layer_and_the_penalty():
    (X0, y0), (X1, y1) = phases()[:2]
    model = Head(alpha=2.0, n_expanded=8, random_state=1).fit(X0, y0)
    weights = model.expansion_.copy()
    model.set_params(alpha=100.0, n_expanded=3, random_state=2).partial_fit(X1, y1)
    np.testing.assert_array_equal(model.expansion_, weights)
    H = np.maximum(np.vstack([X0, X1]) @ weights, 0)
    np.testing.assert_allclose(model.coef_, joint_ridge(H, np.r_[y0, y1], 2.0), atol=1e-9)


def test_seed():
    X, y = phases()[0]
    a, b, c = (Head(n_expanded=10, random_state=s).fit(X, y) for s in (0, 0, 1))
    np.testing.assert_array_equal(a.coef_, b.coef_)
    assert not np.array_equal(a.expansion_, c.expansion_)


def test_text_labels_that_sort_before_and_after():
    X = np.eye(3)
    model = Head().fit(X[:1], ["music"])
    model.partial_fit(X[1:2], ["alarm"])
    model.partial_fit(X[2:], np.array(["weather forecast"], dtype=object))
    assert list(model.classes_) == ["alarm", "music", "weather forecast"]
    assert list(model.predict(X)) == ["music", "alarm", "weather forecast"]
    # with orthonormal rows each weight is 1 / (1 + alpha)
    np.testing.assert_allclose(model.coef_, [[0, .5, 0], [.5, 0, 0], [0, 0, .5]])


@pytest.mark.parametrize("first, later", [(["a", "b"], [b"c"]), (["a", "b"], [b"a"]),
                                          ([b"a", b"b"], ["c"])])
def test_byte_labels_and_text_labels_do_not_mix(first, later):
    X = np.eye(3)
    model = Head().fit(X[:2], first)
    coef = model.coef_.copy()
    with pytest.raises(ValueError, match="mixes"):
        model.partial_fit(X[2:], later)
    np.testing.assert_array_equal(model.coef_, coef)
    assert len(model.classes_) == 2


def _objects(*values):
    return np.array(values, dtype=object)


@pytest.mark.parametrize("first, later", [([b"a", b"b"], _objects(b"c")),
                                          (_objects(b"a", b"b"), [b"c"])])
def test_byte_labels_in_an_object_array_are_bytes(first, later):
    model = Head().fit(np.eye(3)[:2], first).partial_fit(np.eye(3)[2:], later)
    assert list(model.classes_) == [b"a", b"b", b"c"]
    np.testing.assert_allclose(model.coef_, np.eye(3) / 2)


def test_byte_labels_in_an_object_array_do_not_mix_with_text():
    model = Head().fit(np.eye(3)[:2], ["a", "b"])
    with pytest.raises(ValueError, match="mixes"):
        model.partial_fit(np.eye(3)[2:], _objects(b"a"))


@pytest.mark.parametrize("labels", [_objects("a", b"b"), _objects("a", 1),
                                    ["a", b"b"], ["a", 1], [b"a", 1], ["a", np.nan]])
def test_mixed_labels_in_the_first_call(labels):
    model = Head()
    with pytest.raises(ValueError, match="mixes|missing"):
        model.fit(np.eye(3)[:2], labels)
    assert not hasattr(model, "coef_")


def test_a_list_of_two_label_kinds_in_a_later_call():
    model = Head().fit(np.eye(4)[:2], ["a", "b"])
    with pytest.raises(ValueError, match="mixes"):
        model.partial_fit(np.eye(4)[2:], ["c", 1])
    assert list(model.classes_) == ["a", "b"]


def test_nan_in_an_object_array_of_labels():
    with pytest.raises(ValueError, match="NaN"):
        Head().fit(np.eye(3)[:2], _objects(1.0, np.nan))
    model = Head().fit(np.eye(3)[:2], [1.0, 2.0])
    with pytest.raises(ValueError, match="NaN"):
        model.partial_fit(np.eye(3)[2:], _objects(np.nan))


def test_byte_labels():
    X = np.eye(3)
    model = Head().fit(X[:2], [b"a", b"b"]).partial_fit(X[2:], [b"c"])
    assert list(model.predict(X)) == [b"a", b"b", b"c"]
    np.testing.assert_allclose(model.coef_, np.eye(3) / 2)


def test_scores_and_predictions():
    rng = np.random.default_rng(2)
    X, Q = rng.standard_normal((30, 4)), rng.standard_normal((11, 4))
    y = np.arange(30) % 3
    ref = Q @ joint_ridge(X, y, 1.0).T
    model = Head().fit(X, y)
    np.testing.assert_allclose(model.decision_function(Q), ref)
    np.testing.assert_array_equal(model.predict(Q), ref.argmax(axis=1))
    two = Head().fit(X, y % 2)
    ref = Q @ joint_ridge(X, y % 2, 1.0).T
    np.testing.assert_allclose(two.decision_function(Q), ref[:, 1] - ref[:, 0])
    np.testing.assert_array_equal(two.predict(Q), ref.argmax(axis=1))


def test_one_class_then_a_tie():
    model = Head().fit([[1.0, 0.0]], [7])
    np.testing.assert_allclose(model.decision_function([[4.0, 1.0]]), [2.0])
    assert model.predict([[-4.0, 1.0]])[0] == 7
    model.partial_fit([[0.0, 1.0]], [3])
    assert model.predict([[0.0, 0.0]])[0] == 3      # both outputs are 0


def test_constant_and_duplicate_columns():
    X = np.ones((10, 3))
    y = np.arange(10) % 2
    model = Head().fit(X[:4], y[:4]).partial_fit(X[4:], y[4:])
    np.testing.assert_allclose(model.coef_, joint_ridge(X, y, 1.0), atol=1e-12)


def test_sparse_input_equals_dense_input():
    (X0, y0), (X1, y1) = phases()[:2]
    dense = Head().fit(X0, y0).partial_fit(X1, y1)
    sparse = Head().fit(sp.csr_array(X0), y0).partial_fit(sp.csr_array(X1), y1)
    np.testing.assert_array_equal(sparse.coef_, dense.coef_)
    np.testing.assert_array_equal(sparse.predict(sp.csr_array(X1)), dense.predict(X1))


def test_fit_forgets_and_clone_is_unfitted():
    (X0, y0), (X1, y1) = phases()[:2]
    model = Head().fit(X0, y0).fit(X1[:, :4], y1)
    np.testing.assert_array_equal(model.classes_, [4])
    np.testing.assert_allclose(model.coef_, joint_ridge(X1[:, :4], y1, 1.0))
    assert not hasattr(clone(model), "coef_")


@pytest.mark.parametrize("n_expanded", [None, 12])
def test_save_load_then_add_a_class(tmp_path, n_expanded):
    (X0, y0), (X1, y1) = phases()[:2]
    model = Head(n_expanded=n_expanded, random_state=0).fit(X0, y0)
    nupyml.save(model, tmp_path / "m.npz")
    loaded = nupyml.load(tmp_path / "m.npz")
    model.partial_fit(X1, y1)
    loaded.partial_fit(X1, y1)
    np.testing.assert_array_equal(loaded.coef_, model.coef_)
    np.testing.assert_array_equal(loaded.predict(X0), model.predict(X0))


@pytest.mark.parametrize("X, y, match", [
    (np.zeros((0, 6)), [], "no samples"),
    ([[np.nan] * 6], [0], "NaN"),
    ([[np.inf] * 6], [0], "infinity"),
    ([[0.0] * 6], [np.nan], "NaN"),
    ([0.0] * 6, [0], "2D"),
    ([[0.0] * 6], [[0, 1]], "1d"),
    ([[0.0] * 6] * 2, [0], "inconsistent"),
    ([[0.0] * 5], [0], "features"),
    ([[0.0] * 6], ["new"], "mixes"),
])
def test_bad_input_raises_and_keeps_the_model(X, y, match):
    model = Head().fit(*phases()[0])
    coef, classes = model.coef_.copy(), model.classes_.copy()
    with pytest.raises(ValueError, match=match):
        model.partial_fit(X, y)
    np.testing.assert_array_equal(model.coef_, coef)
    np.testing.assert_array_equal(model.classes_, classes)


@pytest.mark.parametrize("params", [{"alpha": 0.0}, {"alpha": -1.0}, {"alpha": np.nan},
                                    {"alpha": np.inf}, {"n_expanded": 0}])
def test_bad_parameters(params):
    with pytest.raises(ValueError, match=next(iter(params))):
        Head(**params).fit(*phases()[0])


def test_predict_checks():
    with pytest.raises((RuntimeError, AttributeError, ValueError)):
        Head().predict(np.zeros((1, 6)))
    model = Head().fit(*phases()[0])
    with pytest.raises(ValueError, match="features"):
        model.predict(np.zeros((1, 5)))


def test_conformance():
    check_estimator(Head())
    check_estimator(Head(n_expanded=20))
