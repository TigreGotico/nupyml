"""Both ``ClassifierChain`` classes give the labels of the caller."""
import numpy as np
import pytest

from nupyml.base import clone
from nupyml.datasets import make_blobs
from nupyml.linear_model import LogisticRegression
from nupyml.multiclass import ClassifierChain as Chain
from nupyml.multilabel import ClassifierChain as MultilabelChain

X = make_blobs(n_samples=90, n_features=4, centers=3, cluster_std=3.0, random_state=0)[0]
Y = (X[:, :3] > X[:, :3].mean(axis=0)).astype(int)
CHAINS = [Chain(LogisticRegression()), MultilabelChain(random_state=0)]
LABELS = [(3, 7), (-1, 1), (0.0, 1.0), (2.5, 7.5), ("no", "yes"), (False, True)]


@pytest.mark.parametrize("labels", LABELS, ids=str)
@pytest.mark.parametrize("chain", CHAINS, ids=["multiclass", "multilabel"])
def test_the_labels_come_back(chain, labels):
    labels = np.array(labels)
    reference = clone(chain).fit(X, Y).predict(X)
    got = clone(chain).fit(X, labels[Y]).predict(X)
    assert got.dtype == labels.dtype
    np.testing.assert_array_equal(got, labels[reference.astype(int)])


@pytest.mark.parametrize("chain", CHAINS, ids=["multiclass", "multilabel"])
def test_a_constant_column_keeps_its_label(chain):
    labels = np.column_stack([Y[:, 0], np.ones(90, int), Y[:, 2]])
    names = np.array(["no", "yes"])
    reference = clone(chain).fit(X, labels).predict(X)
    np.testing.assert_array_equal(reference[:, 1], labels[:, 1])
    got = clone(chain).fit(X, names[labels]).predict(X)
    np.testing.assert_array_equal(got[:, 1], names[labels[:, 1]])


@pytest.mark.parametrize("chain", CHAINS, ids=["multiclass", "multilabel"])
def test_a_chain_saved_without_classes_predicts(chain):
    """``dev`` saved no ``classes_`` and fed the raw values forward."""
    model = clone(chain).fit(X, Y)
    expected = model.predict(X)
    del vars(model)["classes_"]
    np.testing.assert_array_equal(model.predict(X), expected)


@pytest.mark.parametrize("chain", CHAINS, ids=["multiclass", "multilabel"])
def test_each_link_sees_the_labels_before_it_as_0_and_1(chain):
    """Three columns with their own labels, against a chain written out by hand."""
    names = [np.array(["no", "yes"]), np.array(["a", "b"]), np.array(["x", "z"])]
    order = [2, 0, 1]
    noise = np.random.default_rng(0).integers(0, 2, (90, 2))
    truth = np.column_stack([noise[:, 0], noise[:, 1], noise[:, 0]])   # 0 follows 2
    labels = np.column_stack([names[j][truth[:, j]] for j in range(3)])
    model = clone(chain).set_params(order=order).fit(X, labels)
    train, test = X, X
    for j in order:
        link = LogisticRegression().fit(train, truth[:, j])
        position = link.predict(test)
        np.testing.assert_array_equal(model.classes_[j], names[j])
        np.testing.assert_array_equal(model.predict(X)[:, j], names[j][position])
        train, test = np.column_stack([train, truth[:, j]]), np.column_stack([test, position])
