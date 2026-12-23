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
