"""Label propagation on a graph of one neighbour."""
import numpy as np
import pytest

from nupyml.semi_supervised import LabelPropagation, LabelSpreading


@pytest.mark.parametrize("cls", [LabelPropagation, LabelSpreading])
def test_one_neighbour_predicts_the_label_of_the_nearest_row(cls):
    # two pairs, one label in each
    X = np.array([[0.0], [1.0], [10.0], [11.0]])
    model = cls(kernel="knn", n_neighbors=1).fit(X, [0, -1, 1, -1])
    np.testing.assert_allclose(model.predict_proba([[0.4], [10.6]]), [[1, 0], [0, 1]])
    np.testing.assert_array_equal(model.predict([[1.4]]), [0])
