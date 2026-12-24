"""A classifier refuses a target with a missing value or with two kinds of value.

numpy turns ``["a", 1]`` into the text ``"a", "1"`` and a NaN beside text into
the class ``"nan"``, so the check reads the labels as the caller gave them.
"""
import datetime as dt
import inspect
import pickle
import warnings

import numpy as np
import pytest

from nupyml.base import get_tags
from nupyml.registry import all_estimators
from nupyml.utils import check_labels

from registry_cases import ARGUMENTS
from test_label_values import NO_FIT, UNLABELED_IS_MINUS_ONE, data, make

ROWS = 40
CLASSIFIERS = [(name, cls) for name, cls in all_estimators()
               if getattr(cls, "_estimator_type", None) == "classifier"
               and name not in NO_FIT]
WORDS = ["good day", "bad night", "fine sun", "dark rain"]


def rows(model):
    kind = get_tags(model)["input"]
    if kind == "text":
        return [WORDS[i % 4] for i in range(ROWS)]
    if kind == "panel":
        return np.random.RandomState(0).normal(size=(ROWS, 60))
    if kind == "bags":
        rng = np.random.RandomState(0)
        return [rng.normal(size=(3, 4)) for _ in range(ROWS)]
    if kind == "images":
        return np.random.RandomState(0).normal(size=(ROWS, 16, 16))
    return data(model, 2)[0][:ROWS]


def two(a, b):
    return [a if i % 2 else b for i in range(ROWS)]


def with_one(values, odd):
    values = list(values)
    values[3] = odd
    return values


def objects(values):
    array = np.empty(len(values), dtype=object)
    array[:] = values
    return array


DAYS = [np.datetime64("2026-01-01"), np.datetime64("2026-01-02")]
BAD = {
    "number in a list of text": with_one(two("a", "b"), 1),
    "bytes in a list of text": with_one(two("a", "b"), b"a"),
    "number in an object array of text": objects(with_one(two("a", "b"), 1)),
    "NaN in a list of text": with_one(two("a", "b"), np.nan),
    "NaN in a float array": np.array(with_one(two(0.0, 1.0), np.nan)),
    "NaN in an object array": objects(with_one(two("a", "b"), np.nan)),
    "None in a list": with_one(two(0, 1), None),
    "NaT in a date array": np.array(with_one(two(*DAYS), np.datetime64("NaT"))),
}


def state(model):
    return pickle.dumps(model.__dict__)


@pytest.mark.parametrize("name,cls", CLASSIFIERS, ids=[n for n, _ in CLASSIFIERS])
def test_classifier_refuses_bad_labels_and_stays_as_it_was(name, cls):
    model = make(name, cls)
    X = rows(model)
    online = "x" in inspect.signature(getattr(model, "partial_fit", model.fit)).parameters
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if hasattr(model, "fit"):
            model.fit(X, two(0, 1))
        else:
            for x, label in zip(X, two(0, 1)):
                model.partial_fit(x, label)
        before = state(model)
        for case, y in BAD.items():
            calls = [lambda: model.fit(X, y)] if hasattr(model, "fit") else []
            if hasattr(model, "partial_fit") and not online:
                calls.append(lambda: model.partial_fit(X, y))
                if "classes" in inspect.signature(model.partial_fit).parameters:
                    calls.append(lambda: model.partial_fit(X, two(0, 1), classes=y))
            for call in calls:
                with pytest.raises(ValueError, match="^y (mixes|holds a missing)"):
                    call()
                assert state(model) == before, case


@pytest.mark.parametrize("case,message", [
    ("number in a list of text", "y mixes number and text values"),
    ("number in an object array of text", "y mixes number and text values"),
    ("bytes in a list of text", "y mixes bytes and text values"),
    ("NaN in a list of text", "y holds a missing value: NaN beside text values"),
    ("NaN in a float array", "y holds a missing value: NaN"),
    ("NaN in an object array", "y holds a missing value: NaN beside text values"),
    ("None in a list", "y holds a missing value: None beside number values"),
    ("NaT in a date array", "y holds a missing value: NaT"),
])
def test_the_message_names_what_was_found(case, message):
    with pytest.raises(ValueError) as error:
        check_labels(BAD[case])
    assert str(error.value) == message


GOOD = {
    "numpy text scalars": [np.str_("a"), "b"],
    "numpy byte scalars": [np.bytes_(b"a"), b"b"],
    "int with float": [1, 2.5],
    "int with float in an object array": objects([1, 2.5]),
    "bool with int": [True, 2],
    "numpy scalars": objects([np.int64(1), np.float32(2), np.bool_(True)]),
    "datetime64": DAYS,
    "dates": [dt.date(2026, 1, 1), dt.date(2026, 1, 2)],
    "one class": ["a", "a"],
    "empty text": ["", "a"],
    "a column": [["a"], ["b"]],
    "two columns": [[0, 1], [1, 0]],
    "no rows": [],
}


@pytest.mark.parametrize("y", GOOD.values(), ids=GOOD.keys())
def test_valid_labels_pass(y):
    np.testing.assert_array_equal(check_labels(y), np.asarray(y))


def test_pandas_series_passes():
    pd = pytest.importorskip("pandas")
    for values in (["a", "b"], [1, 2], pd.date_range("2026-01-01", periods=2)):
        series = pd.Series(values)
        np.testing.assert_array_equal(check_labels(series), series.to_numpy())


@pytest.mark.parametrize("name", sorted(UNLABELED_IS_MINUS_ONE))
@pytest.mark.parametrize("form", [list, objects])
def test_minus_one_marks_an_unlabelled_row_beside_text(name, form):
    cls = dict(CLASSIFIERS)[name]
    model = make(name, cls)
    X = rows(model)
    y = two("a", "b")
    y[:6] = [-1] * 6
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, form(y))
    assert list(model.classes_) == ["a", "b"]


ONLINE = [(name, cls) for name, cls in CLASSIFIERS
          if "x" in inspect.signature(getattr(cls, "partial_fit", cls.__init__)).parameters]


@pytest.mark.parametrize("name,cls", ONLINE, ids=[n for n, _ in ONLINE])
def test_one_example_learners_refuse_bad_classes_and_stay_empty(name, cls):
    model = make(name, cls)
    x = rows(model)[0]
    before = state(model)
    for case in ("number in a list of text", "NaN in a list of text"):
        with pytest.raises(ValueError, match="^y (mixes|holds a missing)"):
            model.partial_fit(x, "a", classes=BAD[case])
        assert state(model) == before, case


def test_selectors_and_searches_refuse_two_kinds():
    from nupyml.evolutionary import GAFeatureSelector, GASearchCV
    from nupyml.feature_selection import SequentialFeatureSelector
    from nupyml.tree import DecisionTreeClassifier

    X = np.random.RandomState(0).normal(size=(ROWS, 4))
    tree = DecisionTreeClassifier()
    for model in (SequentialFeatureSelector(tree), GAFeatureSelector(tree),
                  GASearchCV(tree, {"max_depth": [1, 3]})):
        with pytest.raises(ValueError, match="^y mixes number and text values"):
            model.fit(X, BAD["number in a list of text"])


def _searches(estimator, grid, folds=None):
    from nupyml.evolutionary import GAFeatureSelector, GASearchCV
    from nupyml.feature_selection import SequentialFeatureSelector
    from nupyml.model_selection import KFold

    folds = folds or KFold(3)
    return (SequentialFeatureSelector(estimator, n_features_to_select=2, cv=folds),
            GAFeatureSelector(estimator, cv=folds, population_size=4, n_generations=1,
                              random_state=0),
            GASearchCV(estimator, grid, cv=folds, population_size=4, n_generations=1,
                       random_state=0))


def _shuffled():
    from sklearn.model_selection import StratifiedShuffleSplit as Foreign
    from nupyml.model_selection import StratifiedShuffleSplit

    return [Foreign(2, random_state=0), StratifiedShuffleSplit(2, random_state=0)]


@pytest.mark.parametrize("folds", [None, 3, *_shuffled()],
                         ids=["KFold", "stratified", "sklearn", "shuffle"])
@pytest.mark.parametrize("form", [list, objects])
def test_selectors_and_searches_take_unlabelled_rows_beside_text(form, folds):
    from nupyml.semi_supervised import SelfTrainingClassifier
    from nupyml.tree import DecisionTreeClassifier

    X = np.random.RandomState(0).normal(size=(ROWS, 4))
    y = [-1 if i % 4 == 0 else "ab"[int(row[0] > 0)] for i, row in enumerate(X)]
    for model in _searches(SelfTrainingClassifier(DecisionTreeClassifier()),
                           {"max_iter": [1, 3]}, folds):
        model.fit(X, form(y))
    for model in _searches(DecisionTreeClassifier(), {"max_depth": [1, 3]}, folds):
        with pytest.raises(ValueError, match="y mixes number and text values"):
            model.fit(X, form(y))


def test_selectors_and_searches_take_outputs_of_two_kinds():
    from nupyml.multiclass import MultiOutputClassifier
    from nupyml.tree import DecisionTreeClassifier

    X = np.random.RandomState(0).normal(size=(ROWS, 4))
    y = np.array([["ab"[int(a > 0)], int(b > 0)] for a, b in X[:, :2]], dtype=object)
    grid = {"estimator": [DecisionTreeClassifier(), DecisionTreeClassifier(max_depth=1)]}
    for model in _searches(MultiOutputClassifier(DecisionTreeClassifier()), grid):
        model.fit(X, y)
        model.fit(X, y.tolist())
    y[3, 1] = "a"
    for bad in (y, y.tolist()):
        with pytest.raises(ValueError, match="^y mixes number and text values"):
            check_labels(bad)


@pytest.mark.parametrize("name", ["semi_supervised.CoTraining", "semi_supervised.LabelSpreading"])
def test_a_nested_list_of_text_keeps_its_dtype(name):
    model = make(name, dict(CLASSIFIERS)[name])
    y = [[label] for label in two("a", "b")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(rows(model), y)
    assert model.classes_.dtype.kind == "U"


def test_a_regressor_refuses_a_nan_target():
    from nupyml.ensemble import QuantileForest
    with pytest.raises(ValueError, match="y holds a missing value: NaN"):
        QuantileForest().fit(np.eye(3), [0.0, np.nan, 1.0])


def _semi_target():
    X = np.random.RandomState(0).normal(size=(ROWS, 4))
    return X, [-1 if i % 4 == 0 else "ab"[int(row[0] > 0)] for i, row in enumerate(X)]


@pytest.mark.parametrize("name", ["GridSearchCV", "RandomizedSearchCV", "HalvingGridSearchCV",
                                  "HyperbandSearchCV", "TPESearchCV", "BOHBSearchCV"])
def test_the_folds_of_a_search_and_its_refit_get_the_same_labels(name):
    from nupyml import model_selection
    from nupyml.semi_supervised import SelfTrainingClassifier
    from nupyml.tree import DecisionTreeClassifier

    seen = []

    class Recording(SelfTrainingClassifier):
        def fit(self, X, y):
            seen.append(np.asarray(y))
            return super().fit(X, y)

    X, y = _semi_target()
    search = getattr(model_selection, name)
    model = search(Recording(DecisionTreeClassifier()), {"max_iter": [1, 3]})
    model.fit(X, y)
    assert len(seen) > 1
    for labels in seen:
        assert labels.dtype == object and -1 in labels.tolist() and "-1" not in labels.tolist()
    assert list(model.classes_) == ["a", "b"]


def test_cross_validation_and_the_curves_read_a_list_of_labels_as_a_fit_does():
    from nupyml.model_selection import (cross_val_predict, cross_val_score, learning_curve,
                                        validation_curve)
    from nupyml.semi_supervised import SelfTrainingClassifier
    from nupyml.tree import DecisionTreeClassifier

    X, y = _semi_target()
    model = SelfTrainingClassifier(DecisionTreeClassifier(random_state=0))
    assert set(cross_val_predict(model, X, y)) == {"a", "b"}
    assert len(cross_val_score(model, X, y)) == 5
    learning_curve(model, X, y, train_sizes=[1.0])
    validation_curve(model, X, y, "max_iter", [1])
    for call in (lambda t: cross_val_score(DecisionTreeClassifier(), X, t),
                 lambda t: cross_val_predict(DecisionTreeClassifier(), X, t),
                 lambda t: learning_curve(DecisionTreeClassifier(), X, t),
                 lambda t: validation_curve(DecisionTreeClassifier(), X, t, "max_depth", [1])):
        with pytest.raises(ValueError, match="^y mixes number and text values"):
            call(BAD["number in a list of text"])
