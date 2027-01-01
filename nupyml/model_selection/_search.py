"""Randomized and successive-halving search, curves, permutation importance."""
import numpy as np
import scipy.sparse as sp

from ..base import BaseEstimator, _available_if, check_is_fitted, clone
from ..utils import _check_count, _index, check_random_state, num_samples
from ._scoring import check_scoring


def _scorer_or_default(scoring):
    scorer = check_scoring(scoring)
    return scorer if scorer is not None else (lambda est, X, y: est.score(X, y))


class ParameterSampler:
    """Sample parameter dicts. Values may be lists or scipy frozen dists."""

    def __init__(self, param_distributions, n_iter, random_state=None):
        self.param_distributions = param_distributions
        self.n_iter = n_iter
        self.random_state = random_state

    def __iter__(self):
        rng = check_random_state(self.random_state)
        keys = sorted(self.param_distributions)
        for _ in range(self.n_iter):
            params = {}
            for k in keys:
                v = self.param_distributions[k]
                if hasattr(v, "rvs"):
                    params[k] = v.rvs(random_state=rng)
                else:
                    params[k] = v[rng.randint(len(v))]
            yield params

    def __len__(self):
        return self.n_iter


def _estimator_has(name):
    return _available_if(lambda self: hasattr(
        getattr(self, "best_estimator_", self.estimator), name))


class _BaseSearchCV(BaseEstimator):
    """The shared part of every search: score candidates by cross-validation,
    keep the best, refit it.

    A subclass makes the candidates in ``fit``, scores them with ``_evaluate``
    and ends with ``_finalize``. The results go in ``cv_results_``,
    ``best_score_``, ``best_params_`` and, with ``refit``, ``best_estimator_``.
    A ``nan`` score is never the best, and ``fit`` raises ``ValueError`` if no
    candidate has a score.
    """

    _proba_first = True     # see utils._reads_decision
    refit = True    # for a search that was saved before its class had the parameter

    def __init__(self, estimator, cv=None, scoring=None, refit=True):
        self.estimator = estimator
        self.cv = cv
        self.scoring = scoring
        self.refit = refit

    def _cv(self, y):
        """The splitter of one ``fit``. ``cv`` is read once, so a generator works."""
        from . import _check_cv
        is_clf = getattr(self.estimator, "_estimator_type", None) == "classifier"
        return _check_cv(self.cv, y, classifier=is_clf)

    def _sample_rows(self, X, y, cv, n_rows, rng, fold_seed):
        """The data and splitter of a round on ``n_rows`` rows.

        A splitter splits a random sample of the rows, or all rows. Fixed folds point into all
        of ``X``, so each train and test part keeps the same share of its own rows,
        drawn as in scikit-learn's successive halving.
        """
        from . import PredefinedSplit, _Pairs, _read_labels
        y = _read_labels(y)
        n = num_samples(X)
        if not isinstance(cv, (_Pairs, PredefinedSplit)):
            idx = rng.choice(n, size=n_rows, replace=False)
            if n_rows == n:     # all rows, in their order: the folds of cv itself
                return X, y, cv
            return _index(X, idx), None if y is None else np.asarray(y)[idx], cv

        def sample(part):
            size = int(n_rows / n * len(part))
            if size == 0:
                raise ValueError(
                    f"a round on {n_rows} of {n} rows leaves no row in a part of "
                    f"{len(part)} rows of a cv fold; use a larger minimum resource")
            return part[check_random_state(fold_seed).permutation(len(part))[:size]]

        folds = [(sample(train), sample(test)) for train, test in cv.split(X, y)]
        return X, y, _Pairs(folds)

    def _evaluate(self, candidates, X, y, cv):
        from . import cross_val_score
        scorer = check_scoring(self.scoring)
        results = {"params": [], "mean_test_score": [], "std_test_score": []}
        best_score, best_params = -np.inf, None
        for params in candidates:
            est = clone(self.estimator).set_params(**params)
            scores = cross_val_score(est, X, y, cv=cv, scoring=scorer)
            mean = float(scores.mean())
            results["params"].append(params)
            results["mean_test_score"].append(mean)
            results["std_test_score"].append(float(scores.std()))
            if mean > best_score:
                best_score, best_params = mean, params
        return results, best_score, best_params

    def _finalize(self, results, best_score, best_params, X, y, error=None):
        from . import _read_labels
        y = _read_labels(y)     # as the folds read it
        scored = np.flatnonzero(~np.isnan(results["mean_test_score"]))
        # successive halving gives a nan best score if its last round has none
        if np.isnan(best_score) or not len(scored):
            raise ValueError("every candidate failed; last error: "
                             f"{error or 'the score is nan'}") from error
        if best_params is None:     # no score is above -inf
            best_params = results["params"][scored[0]]
        self.cv_results_ = {k: (np.array(v) if k != "params" else v)
                            for k, v in results.items()}
        self.best_score_ = best_score
        self.best_params_ = best_params
        if self.refit:
            self.best_estimator_ = clone(self.estimator).set_params(**best_params)
            self.best_estimator_.fit(X, y)
        else:
            self.__dict__.pop("best_estimator_", None)  # of an older fit
        return self

    def _refitted(self):
        if not self.refit and hasattr(self, "best_params_"):
            raise RuntimeError(
                f"This {type(self).__name__} instance was fitted with refit=False, "
                "so it has no best_estimator_. Set refit=True and call 'fit' again.")
        check_is_fitted(self, "best_estimator_")
        return self.best_estimator_

    @property
    def classes_(self):
        """The labels of the refitted classifier."""
        if not self.refit:
            raise AttributeError("classes_ needs refit=True")
        return self.best_estimator_.classes_

    @_estimator_has("predict")
    def predict(self, X):
        return self._refitted().predict(X)

    @_estimator_has("predict_proba")
    def predict_proba(self, X):
        return self._refitted().predict_proba(X)

    @_estimator_has("predict_log_proba")
    def predict_log_proba(self, X):
        return self._refitted().predict_log_proba(X)

    @_estimator_has("decision_function")
    def decision_function(self, X):
        return self._refitted().decision_function(X)

    @_estimator_has("score_samples")
    def score_samples(self, X):
        return self._refitted().score_samples(X)

    @_estimator_has("transform")
    def transform(self, X):
        return self._refitted().transform(X)

    @_estimator_has("inverse_transform")
    def inverse_transform(self, Xt):
        return self._refitted().inverse_transform(Xt)

    def score(self, X, y):
        return self._refitted().score(X, y)


class GridSearchCV(_BaseSearchCV):
    """Score every combination of ``param_grid``."""

    def __init__(self, estimator, param_grid, cv=None, scoring=None, refit=True):
        super().__init__(estimator, cv, scoring, refit)
        self.param_grid = param_grid

    def fit(self, X, y=None):
        from . import ParameterGrid
        results = self._evaluate(ParameterGrid(self.param_grid), X, y, self._cv(y))
        return self._finalize(*results, X, y)


class RandomizedSearchCV(_BaseSearchCV):
    def __init__(self, estimator, param_distributions, n_iter=10, cv=None,
                 scoring=None, refit=True, random_state=None):
        super().__init__(estimator, cv, scoring, refit)
        self.param_distributions = param_distributions
        self.n_iter = n_iter
        self.random_state = random_state

    def fit(self, X, y=None):
        _check_count(self.n_iter, "n_iter")
        sampler = ParameterSampler(self.param_distributions, self.n_iter,
                                   self.random_state)
        return self._finalize(*self._evaluate(sampler, X, y, self._cv(y)), X, y)


class HalvingGridSearchCV(_BaseSearchCV):
    """Successive halving over a full grid, growing the sample budget."""

    def __init__(self, estimator, param_grid, factor=3, min_resources=None,
                 cv=None, scoring=None, refit=True, random_state=None):
        super().__init__(estimator, cv, scoring, refit)
        self.param_grid = param_grid
        self.factor = factor
        self.min_resources = min_resources
        self.random_state = random_state

    def fit(self, X, y=None):
        from . import ParameterGrid
        rng = check_random_state(self.random_state)
        candidates = list(ParameterGrid(self.param_grid))
        cv = self._cv(y)
        n = num_samples(X)
        n_resources = self.min_resources or max(20, n // (self.factor **
                                                          max(1, int(np.log(len(candidates)) / np.log(self.factor)))))
        all_results = {"params": [], "mean_test_score": [], "std_test_score": [],
                       "iter": [], "n_resources": []}
        rounds = 0
        while True:
            n_r = min(n_resources * self.factor ** rounds, n)
            sample = self._sample_rows(X, y, cv, n_r, rng, self.random_state)
            results, _, _ = self._evaluate(candidates, *sample)
            order = np.argsort(-np.asarray(results["mean_test_score"]))
            all_results["params"].extend(results["params"])
            all_results["mean_test_score"].extend(results["mean_test_score"])
            all_results["std_test_score"].extend(results["std_test_score"])
            all_results["iter"].extend([rounds] * len(candidates))
            all_results["n_resources"].extend([n_r] * len(candidates))
            if len(candidates) <= 1 or n_r >= n:
                best_i = order[0]
                best_params = results["params"][best_i]
                best_score = results["mean_test_score"][best_i]
                break
            keep = max(1, len(candidates) // self.factor)
            candidates = [results["params"][i] for i in order[:keep]]
            rounds += 1
        return self._finalize(all_results, best_score, best_params, X, y)


def _train_sizes(train_sizes, n_max):
    """Row counts for ``learning_curve``, by the rule of scikit-learn.

    A float is a share of ``n_max``, rounded down. An integer is a count.
    """
    sizes = np.asarray(train_sizes)
    is_share = sizes.dtype.kind == "f"
    top = 1.0 if is_share else n_max
    if not (sizes.min() > 0 and sizes.max() <= top):
        raise ValueError(f"train_sizes must be in (0, {top}], got {train_sizes}")
    if is_share:
        sizes = np.clip((sizes * n_max).astype(int), 1, n_max)
    return np.unique(sizes)


def learning_curve(estimator, X, y, train_sizes=np.linspace(0.1, 1.0, 5),
                   cv=None, scoring=None, random_state=None, shuffle=False):
    """Scores on the first ``train_sizes`` rows of each training fold.

    With ``shuffle``, ``random_state`` orders the rows of each training fold first.
    """
    from . import _check_cv, _folds_of_mixed, _read_labels
    scorer = _scorer_or_default(scoring)
    is_clf = getattr(estimator, "_estimator_type", None) == "classifier"
    y = _read_labels(y)
    cv = _folds_of_mixed(_check_cv(cv, y, classifier=is_clf), X, y)
    y_arr = np.asarray(y)
    rng = check_random_state(random_state)
    folds = list(cv.split(X, y))
    sizes = _train_sizes(train_sizes, len(folds[0][0]))
    train_scores, test_scores = [], []
    for train, test in folds:
        if shuffle:
            train = rng.permutation(train)
        row_tr, row_te = [], []
        for k in sizes:
            sub = train[:k]
            est = clone(estimator).fit(_index(X, sub), y_arr[sub])
            row_tr.append(scorer(est, _index(X, sub), y_arr[sub]))
            row_te.append(scorer(est, _index(X, test), y_arr[test]))
        train_scores.append(row_tr)
        test_scores.append(row_te)
    return sizes, np.array(train_scores).T, np.array(test_scores).T


def validation_curve(estimator, X, y, param_name, param_range, cv=None,
                     scoring=None):
    from . import _check_cv, _folds_of_mixed, _read_labels
    scorer = _scorer_or_default(scoring)
    is_clf = getattr(estimator, "_estimator_type", None) == "classifier"
    y = _read_labels(y)
    cv = _folds_of_mixed(_check_cv(cv, y, classifier=is_clf), X, y)
    y_arr = np.asarray(y)
    train_scores = np.empty((len(param_range), cv.get_n_splits(X, y)))
    test_scores = np.empty_like(train_scores)
    for i, val in enumerate(param_range):
        for j, (train, test) in enumerate(cv.split(X, y)):
            est = clone(estimator).set_params(**{param_name: val})
            est.fit(_index(X, train), y_arr[train])
            train_scores[i, j] = scorer(est, _index(X, train), y_arr[train])
            test_scores[i, j] = scorer(est, _index(X, test), y_arr[test])
    return train_scores, test_scores


def permutation_importance(estimator, X, y, n_repeats=5, scoring=None,
                           random_state=None):
    rng = check_random_state(random_state)
    scorer = _scorer_or_default(scoring)
    if sp.issparse(X):
        raise TypeError("permutation_importance needs a dense array, not a scipy.sparse "
                        "matrix or array. Convert it with X.toarray().")
    X = np.array(X, dtype=np.float64)
    y = np.asarray(y)
    baseline = scorer(estimator, X, y)
    n_features = X.shape[1]
    importances = np.empty((n_features, n_repeats))
    for j in range(n_features):
        Xp = X.copy()
        for r in range(n_repeats):
            Xp[:, j] = X[rng.permutation(len(X)), j]
            importances[j, r] = baseline - scorer(estimator, Xp, y)
    class Result:
        pass
    res = Result()
    res.importances = importances
    res.importances_mean = importances.mean(axis=1)
    res.importances_std = importances.std(axis=1)
    return res


__all__ = ["ParameterSampler", "GridSearchCV", "RandomizedSearchCV", "HalvingGridSearchCV",
           "learning_curve", "validation_curve", "permutation_importance"]
