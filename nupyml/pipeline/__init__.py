"""Chaining steps so that preprocessing is part of the model.

WHY THIS IS NOT MERELY CONVENIENT
---------------------------------
The natural way to write a workflow is::

    X_scaled = StandardScaler().fit_transform(X)      # WRONG
    scores = cross_val_score(model, X_scaled, y)

That scaler saw the whole dataset, including every fold's test rows. Their mean
and variance have leaked into training, the reported score is optimistic, and
nothing warns you.

A ``Pipeline`` is a single estimator. ``cross_val_score(pipe, X, y)`` refits
every step inside each fold, so the scaler only ever sees that fold's training
rows -- as it would in production, where tomorrow's data cannot inform today's
preprocessing.

It also makes the whole workflow one object: one ``fit``, one ``predict``, and
``GridSearchCV`` can tune preprocessing and model TOGETHER (``pca__n_components``
alongside ``clf__C``), which is right, because the best number of components
depends on the classifier that consumes them.

* ``Pipeline`` -- steps in sequence, output feeding input.
* ``FeatureUnion`` -- steps in parallel, outputs concatenated.
* ``ColumnTransformer`` -- different steps for different columns, which is what
  mixed numeric/categorical data needs.
"""
import numpy as np
import scipy.sparse as sp

from ..base import BaseEstimator, _available_if, clone, check_is_fitted
from ..utils import _hstack


SKIPPED = (None, "passthrough")     # a step with one of these values does nothing


def _final_has(name):
    return _available_if(lambda self: self.steps and hasattr(self._final, name))


def _can_transform(self):
    return self.steps and all(est in SKIPPED or hasattr(est, "transform")
                              for _, est in self.steps)


class Pipeline(BaseEstimator):
    def __init__(self, steps):
        self.steps = steps

    @property
    def named_steps(self):
        return dict(self.steps)

    @property
    def _final(self):
        if not self.steps:
            raise AttributeError("an empty pipeline has no last step")
        return self.steps[-1][1]

    @property
    def _proba_first(self):
        """Of the last step, see utils._reads_decision."""
        return getattr(self._final, "_proba_first", False)

    @property
    def _estimator_type(self):
        return getattr(self._final, "_estimator_type", None)

    @property
    def classes_(self):
        """The classes of the last step. An ensemble reads them from its members."""
        return self._final.classes_

    def get_params(self, deep=True):
        params = {"steps": self.steps}
        if deep:
            for name, est in self.steps:
                if hasattr(est, "get_params"):
                    for k, v in est.get_params(deep=True).items():
                        params[f"{name}__{k}"] = v
        return params

    def set_params(self, **params):
        named = dict(self.steps)
        for key, value in params.items():
            if key == "steps":
                self.steps = value
            elif "__" in key:
                head, _, tail = key.partition("__")
                named[head].set_params(**{tail: value})
            else:
                raise ValueError(f"Invalid parameter {key!r}")
        return self

    def _transform_through(self, X, fit=False, y=None):
        for name, est in self.steps[:-1]:
            if est in SKIPPED:
                continue
            if fit:
                X = est.fit_transform(X, y) if hasattr(est, "fit_transform") \
                    else est.fit(X, y).transform(X)
            else:
                X = est.transform(X)
        return X

    def fit(self, X, y=None):
        self.steps = [(name, clone(est)) for name, est in self.steps]
        X = self._transform_through(X, fit=True, y=y)
        if self._final not in SKIPPED:
            self._final.fit(X, y)
        self.fitted_ = True
        return self

    @_final_has("predict")
    def predict(self, X):
        check_is_fitted(self, "fitted_")
        return self._final.predict(self._transform_through(X))

    @_final_has("predict_proba")
    def predict_proba(self, X):
        check_is_fitted(self, "fitted_")
        return self._final.predict_proba(self._transform_through(X))

    @property
    def decision_function(self):
        """A meta-estimator asks ``hasattr``, so only a final step with scores has it."""
        self._final.decision_function
        return self._decision_function

    def _decision_function(self, X):
        check_is_fitted(self, "fitted_")
        return self._final.decision_function(self._transform_through(X))

    @property
    def transform(self):
        """Like ``decision_function``: only steps that all transform have it."""
        self._final     # an empty pipeline raises AttributeError here
        for _, est in self.steps:
            if est not in SKIPPED:
                est.transform
        return self._transform

    def _transform(self, X):
        check_is_fitted(self, "fitted_")
        X = self._transform_through(X)
        return X if self._final in SKIPPED else self._final.transform(X)

    @_available_if(_can_transform)
    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)

    @_final_has("score")
    def score(self, X, y):
        check_is_fitted(self, "fitted_")
        return self._final.score(self._transform_through(X), y)

    def __getitem__(self, name):
        return self.named_steps[name]


def make_pipeline(*steps):
    return Pipeline([(type(s).__name__.lower(), s) for s in steps])


class FeatureUnion(BaseEstimator):
    """Join the outputs of several transformers of the same ``X`` side by side.

    The result is a ``csr_array`` when one of the outputs is sparse, else a dense array.
    """

    def __init__(self, transformer_list):
        self.transformer_list = transformer_list

    def fit(self, X, y=None):
        self.transformer_list = [(n, clone(t).fit(X, y))
                                 for n, t in self.transformer_list]
        return self

    def transform(self, X):
        blocks = [t.transform(X) for _, t in self.transformer_list]
        return _hstack([b if sp.issparse(b) else np.asarray(b) for b in blocks])

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)


class ColumnTransformer(BaseEstimator):
    """Apply transformers to column subsets: [(name, transformer, columns)]."""

    def __init__(self, transformers, remainder="drop"):
        self.transformers = transformers
        self.remainder = remainder

    def fit(self, X, y=None):
        X = np.asarray(X)
        self.transformers_ = []
        used = set()
        for name, t, cols in self.transformers:
            cols = list(cols)
            used.update(cols)
            self.transformers_.append((name, clone(t).fit(X[:, cols], y), cols))
        self._passthrough = [j for j in range(X.shape[1]) if j not in used] \
            if self.remainder == "passthrough" else []
        return self

    def transform(self, X):
        check_is_fitted(self, "transformers_")
        X = np.asarray(X)
        parts = [np.asarray(t.transform(X[:, cols]))
                 for _, t, cols in self.transformers_]
        if self._passthrough:
            parts.append(X[:, self._passthrough].astype(np.float64))
        return np.hstack(parts)

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)


__all__ = ["Pipeline", "make_pipeline", "FeatureUnion", "ColumnTransformer"]
