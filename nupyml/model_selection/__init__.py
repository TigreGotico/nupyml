"""Model selection: estimating how well a model will do on data it has not seen.

THE ONLY REAL RULE
------------------
Never evaluate on data you fitted on. A model's training error measures memory,
not learning -- a 1-nearest-neighbour classifier scores 100% on its own training
set and may be worthless.

Every tool here is a way of enforcing that rule while wasting as little data as
possible.

WHY CROSS-VALIDATION
--------------------
A single train/test split wastes the test set (never learned from) and gives a
noisy estimate that depends on which rows landed where. K-fold reuses everything:
each fold is held out exactly once, and the k scores both average to a better
estimate and reveal its VARIANCE -- if the folds disagree wildly, no single
number was ever going to be meaningful.

CHOOSING THE SPLITTER IS A MODELLING DECISION
---------------------------------------------
The default assumes rows are independent and interchangeable. When that is
false, plain KFold LEAKS and reports a score you will never reproduce:

* ``StratifiedKFold`` -- keeps class proportions per fold. With a rare class,
  random folds may contain none of it at all.
* ``GroupKFold`` -- keeps a group (patient, user, document) entirely on one
  side. Otherwise two readings from the same patient land on both sides and the
  model is scored on near-copies of what it trained on.
* ``TimeSeriesSplit`` -- always trains on the past and tests on the future.
  Random folds let a model learn from tomorrow to predict today, which no
  deployed model can do.

THE SUBTLER LEAK
----------------
Scaling or selecting features BEFORE splitting leaks the test set's statistics
into training. It is invisible and it inflates scores. Use a ``Pipeline`` and
pass THAT to ``cross_val_score``: every step is then refitted inside each fold,
which is exactly the point of pipelines.

SEARCHING
---------
* ``GridSearchCV`` -- try every combination. Exhaustive, and exponential in the
  number of parameters.
* ``RandomizedSearchCV`` -- sample combinations. Usually better for the same
  budget: most parameters do not matter much, and random sampling tries more
  distinct values of the ones that do.
* ``HalvingGridSearchCV`` -- start every candidate on a little data, keep the
  best, give them more. Spends the budget where it is earning.

Tuning on cross-validation and then reporting that same score is itself
overfitting -- with enough candidates something wins by luck. A held-out set,
untouched until the end, is the only honest final number.
"""
import itertools
import numbers

import numpy as np
import scipy.sparse as sp

from ..base import clone
from ..utils import _index, check_labels, check_random_state, column_or_1d, num_samples


def train_test_split(*arrays, test_size=0.25, train_size=None, random_state=None,
                     shuffle=True, stratify=None):
    n = num_samples(arrays[0])
    for a in arrays:
        if num_samples(a) != n:
            raise ValueError("All arrays must have the same length")
    n_test = int(np.ceil(n * test_size)) if isinstance(test_size, float) else int(test_size)
    if train_size is not None:
        n_train = int(np.floor(n * train_size)) if isinstance(train_size, float) else int(train_size)
    else:
        n_train = n - n_test
    rng = check_random_state(random_state)
    if stratify is not None:
        stratify = column_or_1d(stratify)
        test_idx, train_idx = [], []
        for cls in np.unique(stratify):
            cls_idx = np.where(stratify == cls)[0]
            if shuffle:
                cls_idx = rng.permutation(cls_idx)
            k = int(round(len(cls_idx) * n_test / n))
            test_idx.append(cls_idx[:k])
            train_idx.append(cls_idx[k:k + int(round(len(cls_idx) * n_train / n))])
        test_idx = np.concatenate(test_idx)
        train_idx = np.concatenate(train_idx)
    else:
        idx = rng.permutation(n) if shuffle else np.arange(n)
        test_idx = idx[:n_test]
        train_idx = idx[n_test:n_test + n_train]
    out = []
    for a in arrays:
        a = a.tocsr() if sp.issparse(a) else np.asarray(a)    # CSR can take rows
        out.append(a[train_idx])
        out.append(a[test_idx])
    return out


class KFold:
    def __init__(self, n_splits=5, shuffle=False, random_state=None):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X, y=None):
        n = num_samples(X)
        idx = np.arange(n)
        if self.shuffle:
            check_random_state(self.random_state).shuffle(idx)
        sizes = np.full(self.n_splits, n // self.n_splits, dtype=int)
        sizes[: n % self.n_splits] += 1
        start = 0
        for size in sizes:
            test = idx[start:start + size]
            train = np.concatenate([idx[:start], idx[start + size:]])
            yield train, test
            start += size

    def get_n_splits(self, X=None, y=None):
        return self.n_splits


class StratifiedKFold:
    def __init__(self, n_splits=5, shuffle=False, random_state=None):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X, y):
        y = column_or_1d(y)
        rng = check_random_state(self.random_state)
        # assign each sample a fold, stratified per class
        folds = np.empty(len(y), dtype=int)
        for cls in np.unique(y):
            cls_idx = np.where(y == cls)[0]
            if self.shuffle:
                cls_idx = rng.permutation(cls_idx)
            folds[cls_idx] = np.arange(len(cls_idx)) % self.n_splits
        for k in range(self.n_splits):
            test = np.where(folds == k)[0]
            train = np.where(folds != k)[0]
            yield train, test

    def get_n_splits(self, X=None, y=None):
        return self.n_splits


class LeaveOneOut:
    def split(self, X, y=None):
        n = num_samples(X)
        for i in range(n):
            yield np.r_[np.arange(i), np.arange(i + 1, n)], np.array([i])

    def get_n_splits(self, X, y=None):
        return num_samples(X)


def _rows(index):
    """Row numbers for an index array or a boolean mask."""
    index = np.asarray(index)
    return np.flatnonzero(index) if index.dtype == bool else index


class _Pairs:
    """The splitter of a ``cv`` that was given as (train, test) index pairs."""

    def __init__(self, pairs):
        self.pairs = [(_rows(train), _rows(test)) for train, test in pairs]
        if not self.pairs:
            raise ValueError("cv gave no (train, test) pairs; a generator can be "
                             "read only once")

    def split(self, X=None, y=None):
        return iter(self.pairs)

    def get_n_splits(self, X=None, y=None):
        return len(self.pairs)


def _check_cv(cv, y=None, classifier=False):
    if cv is None:
        cv = 5
    if isinstance(cv, numbers.Integral):
        if classifier and y is not None:
            return StratifiedKFold(n_splits=cv)
        return KFold(n_splits=cv)
    return cv if hasattr(cv, "split") else _Pairs(cv)


def _read_labels(y):
    """A list of labels as one array, so that the folds and a refit get the same labels.

    ``-1`` beside text marks an unlabelled row, and stays a number.
    """
    return check_labels(y, unlabeled=-1) if isinstance(y, (list, tuple)) else y


def _folds_of_mixed(cv, X, y):
    """``cv``, or its folds from numbered labels when the labels of ``y`` do not sort.

    Text beside the -1 of an unlabelled row does not sort, and a splitter that
    stratifies sorts the labels.
    """
    if isinstance(y, np.ndarray) and y.ndim == 1 and y.dtype == object:
        try:
            np.unique(y)
        except TypeError:
            codes = {}
            numbers = np.array([codes.setdefault(v, len(codes)) for v in y.tolist()])
            return _Pairs(list(cv.split(X, numbers)))
    return cv


def _partition_folds(cv, X, y):
    """The folds of ``cv``, whose test parts must hold each row exactly once.

    An out-of-fold prediction for every row needs this. A row that no fold tests
    has no prediction.
    """
    folds = list(cv.split(X, y))
    tested = np.concatenate([_rows(test) for _, test in folds])
    if not np.array_equal(np.sort(tested), np.arange(num_samples(X))):
        raise ValueError("the test folds of cv are not a partition of the rows")
    return folds


def cross_val_score(estimator, X, y=None, cv=None, scoring=None):
    from ._scoring import check_scoring
    scoring = check_scoring(scoring)
    is_clf = getattr(estimator, "_estimator_type", None) == "classifier"
    y = _read_labels(y)
    cv = _folds_of_mixed(_check_cv(cv, y, classifier=is_clf), X, y)
    scores = []
    for train, test in cv.split(X, y):
        est = clone(estimator)
        y_tr = None if y is None else np.asarray(y)[train]
        est.fit(_index(X, train), y_tr)
        if scoring is None:
            scores.append(est.score(_index(X, test), np.asarray(y)[test]))
        else:
            scores.append(scoring(est, _index(X, test), np.asarray(y)[test]))
    return np.array(scores)


def cross_val_predict(estimator, X, y=None, cv=None):
    is_clf = getattr(estimator, "_estimator_type", None) == "classifier"
    y = _read_labels(y)
    cv = _folds_of_mixed(_check_cv(cv, y, classifier=is_clf), X, y)
    n = num_samples(X)
    preds = None
    for train, test in _partition_folds(cv, X, y):
        est = clone(estimator)
        est.fit(_index(X, train), np.asarray(y)[train])
        p = est.predict(_index(X, test))
        if preds is None:
            preds = np.empty((n,) + p.shape[1:], dtype=p.dtype)
        preds[test] = p
    return preds


class ParameterGrid:
    def __init__(self, param_grid):
        if isinstance(param_grid, dict):
            param_grid = [param_grid]
        self.param_grid = param_grid

    def __iter__(self):
        for grid in self.param_grid:
            keys = sorted(grid)
            for values in itertools.product(*(grid[k] for k in keys)):
                yield dict(zip(keys, values))

    def __len__(self):
        return sum(
            int(np.prod([len(v) for v in grid.values()])) if grid else 1
            for grid in self.param_grid
        )


from ._splitters import (  # noqa: E402
    GroupKFold, StratifiedGroupKFold, TimeSeriesSplit, ShuffleSplit,
    StratifiedShuffleSplit, RepeatedKFold, RepeatedStratifiedKFold,
    LeavePOut, PredefinedSplit,
)
from ._search import (  # noqa: E402
    ParameterSampler, GridSearchCV, RandomizedSearchCV, HalvingGridSearchCV,
    learning_curve, validation_curve, permutation_importance,
)
from ._automl import HyperbandSearchCV, TPESearchCV, BOHBSearchCV  # noqa: E402
from ._scoring import get_scorer, get_scorer_names, check_scoring  # noqa: E402

__all__ = [
    "HyperbandSearchCV", "TPESearchCV", "BOHBSearchCV",
    "train_test_split", "KFold", "StratifiedKFold", "LeaveOneOut",
    "cross_val_score", "cross_val_predict", "ParameterGrid", "GridSearchCV",
    "GroupKFold", "StratifiedGroupKFold", "TimeSeriesSplit", "ShuffleSplit",
    "StratifiedShuffleSplit", "RepeatedKFold", "RepeatedStratifiedKFold",
    "LeavePOut", "PredefinedSplit",
    "ParameterSampler", "RandomizedSearchCV", "HalvingGridSearchCV",
    "learning_curve", "validation_curve", "permutation_importance",
    "get_scorer", "get_scorer_names", "check_scoring",
]
