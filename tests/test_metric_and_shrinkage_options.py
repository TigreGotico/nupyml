"""``zero_division``, shrinkage in LDA and sparse input to FunctionTransformer."""
import pickle

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn import metrics as sk
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as SkLDA

import nupyml
from nupyml.discriminant import LinearDiscriminantAnalysis
from nupyml.metrics import (classification_report, f1_score, precision_score,
                            recall_score)
from nupyml.preprocessing import FunctionTransformer

SCORES = [(f1_score, sk.f1_score), (precision_score, sk.precision_score),
          (recall_score, sk.recall_score)]
# "a" is right, "b" is never predicted, "c" has no sample, "d" has neither
Y_TRUE, Y_PRED = list("aaabb"), list("aacca")
LABELS = list("abcd")


@pytest.mark.parametrize("zero_division", [0.0, 1.0, np.nan])
@pytest.mark.parametrize("average", [None, "macro", "micro", "weighted"])
@pytest.mark.parametrize("ours,theirs", SCORES, ids=["f1", "precision", "recall"])
def test_zero_division_equals_scikit_learn(ours, theirs, average, zero_division):
    for labels in (LABELS, None):
        arguments = {"labels": labels, "average": average, "zero_division": zero_division}
        np.testing.assert_allclose(ours(Y_TRUE, Y_PRED, **arguments),
                                   theirs(Y_TRUE, Y_PRED, **arguments), err_msg=str(labels))


@pytest.mark.parametrize("zero_division", [0.0, 1.0, np.nan])
@pytest.mark.parametrize("ours,theirs", SCORES, ids=["f1", "precision", "recall"])
def test_zero_division_of_two_classes_equals_scikit_learn(ours, theirs, zero_division):
    for y_true, y_pred in (([0, 0], [0, 0]), ([0, 1], [0, 0]), ([0, 0], [0, 1]),
                           ([0, 1], [1, 0]), ([0, 1, 1], [0, 1, 0])):
        np.testing.assert_allclose(
            ours(y_true, y_pred, labels=[0, 1], zero_division=zero_division),
            theirs(y_true, y_pred, labels=[0, 1], zero_division=zero_division))


@pytest.mark.parametrize("average", ["macro", "micro", "weighted"])
@pytest.mark.parametrize("ours,theirs", SCORES, ids=["f1", "precision", "recall"])
def test_samples_without_weight_give_zero_division(ours, theirs, average):
    arguments = {"average": average, "sample_weight": np.zeros(5)}
    assert ours(Y_TRUE, Y_PRED, **arguments) == 0.0
    assert ours(Y_TRUE, Y_PRED, zero_division=1.0, **arguments) == 1.0


@pytest.mark.parametrize("ours,theirs", SCORES, ids=["f1", "precision", "recall"])
def test_the_default_of_zero_division_is_zero(ours, theirs):
    np.testing.assert_array_equal(ours(Y_TRUE, Y_PRED, average=None, labels=LABELS),
                                  theirs(Y_TRUE, Y_PRED, average=None, labels=LABELS,
                                         zero_division=0))


@pytest.mark.parametrize("zero_division", [0.0, 1.0])
def test_the_report_uses_zero_division(zero_division):
    text = classification_report(Y_TRUE, Y_PRED, digits=6, zero_division=zero_division)
    theirs = sk.classification_report(Y_TRUE, Y_PRED, zero_division=zero_division,
                                      output_dict=True)
    lines = [line.strip() for line in text.splitlines()[2:]]
    for name in ("a", "b", "c", "macro avg", "weighted avg"):
        line = next(line for line in lines if line.startswith(f"{name}  "))
        numbers = [float(v) for v in line.split()[-4:-1]]
        np.testing.assert_allclose(numbers, [theirs[name][key] for key in
                                             ("precision", "recall", "f1-score")], atol=1e-6)


def few_samples(n=45, d=30, seed=0):
    rng = np.random.RandomState(seed)
    y = np.arange(n) % 3
    X = rng.randn(n, d) @ rng.randn(d, d) + 2.0 * y[:, None]
    X[:, 3] = 5.0                           # a constant feature
    return X * np.logspace(-1, 1, d), np.array(["a", "b", "c"])[y]


@pytest.mark.parametrize("shrinkage", ["auto", 0.0, 0.3, 1.0])
def test_shrinkage_equals_scikit_learn(shrinkage):
    X, y = few_samples()
    if shrinkage == 0.0:                    # needs a covariance that has an inverse
        X = X[:, [0, 1, 2, 4]]
    ours = LinearDiscriminantAnalysis(shrinkage=shrinkage, reg=0).fit(X, y)
    theirs = SkLDA(solver="lsqr", shrinkage=shrinkage, store_covariance=True).fit(X, y)
    np.testing.assert_allclose(ours.covariance_, theirs.covariance_, rtol=1e-9, atol=1e-12)
    # lsqr holds coef_ about 0, nupyml about the mean of X
    about_mean = theirs.coef_ - theirs.priors_ @ theirs.coef_
    np.testing.assert_allclose(ours.coef_, about_mean, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(ours.predict_proba(X), theirs.predict_proba(X), atol=1e-6)


def test_automatic_shrinkage_helps_with_few_samples():
    rng = np.random.RandomState(0)
    y, y_new = np.arange(40) % 2, np.arange(2000) % 2
    X, X_new = (rng.randn(len(t), 35) + 0.4 * t[:, None] for t in (y, y_new))
    plain = LinearDiscriminantAnalysis().fit(X, y).score(X_new, y_new)
    shrunk = LinearDiscriminantAnalysis(shrinkage="auto").fit(X, y).score(X_new, y_new)
    assert shrunk > plain + 0.05


@pytest.mark.parametrize("shrinkage", ["ledoit", -0.1, 1.1])
def test_a_wrong_shrinkage_raises(shrinkage):
    with pytest.raises(ValueError, match="shrinkage must be"):
        LinearDiscriminantAnalysis(shrinkage=shrinkage).fit(*few_samples())


def test_a_discriminant_model_of_an_older_version_works(tmp_path):
    X, y = few_samples()
    model = LinearDiscriminantAnalysis().fit(X, y)
    expected, text = model.predict_proba(X), repr(model)
    del vars(model)["shrinkage"]
    nupyml.save(model, tmp_path / "old.npz")
    for loaded in (pickle.loads(pickle.dumps(model)), nupyml.load(tmp_path / "old.npz")):
        np.testing.assert_array_equal(loaded.predict_proba(X), expected)
        assert repr(loaded) == text
        np.testing.assert_array_equal(
            nupyml.base.clone(loaded).fit(X, y).predict_proba(X), expected)


@pytest.mark.parametrize("to_sparse", [sp.csr_matrix, sp.csr_array, sp.coo_array])
def test_function_transformer_gives_the_function_a_csr_matrix(to_sparse):
    X = np.array([[0.0, 1.0], [2.0, 0.0]])
    model = FunctionTransformer(np.log1p, np.expm1).fit(to_sparse(X))
    out = model.transform(to_sparse(X))
    assert out.format == "csr"
    np.testing.assert_array_equal(out.toarray(), np.log1p(X))
    back = model.inverse_transform(out)
    assert sp.issparse(back)
    np.testing.assert_allclose(back.toarray(), X, atol=1e-15)
    plain = FunctionTransformer().fit(to_sparse(X))
    np.testing.assert_array_equal(plain.transform(to_sparse(X)).toarray(), X)
    np.testing.assert_array_equal(plain.inverse_transform(to_sparse(X)).toarray(), X)
