"""``clone`` of estimators in lists, tuples and dicts, as in scikit-learn."""
from collections import namedtuple

import numpy as np
import pytest

import nupyml.linear_model as lm
import nupyml.model_selection as ms
from nupyml import ensemble
from nupyml.base import clone
from nupyml.pipeline import ColumnTransformer, FeatureUnion, make_pipeline
from nupyml.preprocessing import StandardScaler

X = np.random.default_rng(1).standard_normal((36, 3))
Y = np.tile(["a", "b", "c"], 12)


def pipe():
    return make_pipeline(StandardScaler(), lm.LogisticRegression())


MODELS = {
    "pipeline": pipe,
    "nested": lambda: make_pipeline(StandardScaler(), pipe()),
    "union": lambda: FeatureUnion([("s", StandardScaler())]),
    "columns": lambda: ColumnTransformer([("s", StandardScaler(), [0, 1])]),
    "voting": lambda: ensemble.VotingClassifier([("m", pipe())]),
    "stacking": lambda: ensemble.StackingClassifier([("m", pipe())]),
    "search": lambda: ms.GridSearchCV(pipe(), {"logisticregression__C": [1.0]}, cv=3),
}


def fitted_attributes(value):
    """The fitted attributes of every estimator in ``value``."""
    if isinstance(value, (list, tuple)):
        return [a for v in value for a in fitted_attributes(v)]
    if isinstance(value, dict):
        return fitted_attributes(list(value.values()))
    if isinstance(value, type) or not hasattr(value, "get_params"):
        return []
    own = [k for k in vars(value) if k.endswith("_") and not k.startswith("_")]
    return own + fitted_attributes(value.get_params(deep=False))


@pytest.mark.parametrize("name", MODELS)
def test_the_clone_of_a_fitted_model_is_not_fitted(name):
    model = MODELS[name]().fit(X, Y)
    # fitted estimators in the parameters, where fit does not leave them there
    for value in model.get_params(deep=False).values():
        if isinstance(value, list):
            for item in value:
                item[1].fit(X, Y)
        elif hasattr(value, "fit"):
            value.fit(X, Y)
    assert fitted_attributes(model.get_params(deep=False))
    assert not fitted_attributes(clone(model))


def test_clone_goes_into_a_dict_and_keeps_other_values():
    scaler = StandardScaler().fit(X)
    copy = clone({"a": [scaler, "passthrough", lm.Ridge], "b": (scaler, 2)})
    assert not fitted_attributes(copy)
    assert copy["a"][1:] == ["passthrough", lm.Ridge]
    assert copy["b"][1] == 2


def test_clone_copies_a_namedtuple_whole():
    Pair = namedtuple("Pair", "model weight")
    copy = clone(Pair(lm.Ridge(), 2))
    assert type(copy) is Pair and copy.weight == 2
