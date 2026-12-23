"""Meta-estimators: making a binary learner solve a harder problem.

Some algorithms are binary by nature -- an SVM finds ONE hyperplane. These
wrappers decompose a harder problem into binary ones, and the decomposition
matters:

* ``OneVsRestClassifier`` -- K classifiers, each "class k versus everything
  else". Cheap (K fits) and interpretable, but each sub-problem is imbalanced by
  construction, and the K scores are not comparable, so ties are decided by
  fiat.
* ``OneVsOneClassifier`` -- K(K-1)/2 classifiers, one per pair, then vote. Many
  more fits, but each is small (only two classes' data) and balanced, which
  often makes it faster overall for algorithms that scale superlinearly, like a
  kernel SVM.
* ``OutputCodeClassifier`` -- assign each class a random binary codeword, train
  one classifier per bit, decode by nearest codeword. The redundancy is
  error-correcting: with well-separated codewords, some bit classifiers can be
  wrong and the right class still wins.

MULTIOUTPUT IS A DIFFERENT PROBLEM
----------------------------------
Multiclass means one label from many options. Multioutput means several labels
at once, and the question becomes whether they are related.

``MultiOutputClassifier`` fits one model per output, assuming independence.
``ClassifierChain`` instead feeds each model the previous outputs' predictions,
so it can learn that "has wheels" makes "is a vehicle" likelier -- at the cost
of a fixed ordering, and of errors propagating down the chain.
"""
import itertools

import numpy as np

from ..base import (BaseEstimator, ClassifierMixin, RegressorMixin, clone,
                    check_is_fitted)
from ..preprocessing import LabelEncoder
from ..utils import (_as_rows, _as_rows_y, _hstack, _positive_proba, _reads_decision,
                     check_array)


def _score_and_vote(est, X, decision_first):
    """The confidence in the positive class, and whether ``est`` predicts it.

    Both come from one call: the inner estimator can be a long pipeline.
    """
    scores = est.decision_function(X) if _reads_decision(est, decision_first) \
        else est.predict_proba(X)
    if scores.ndim == 1:
        return scores, scores > 0
    return scores[:, 1], scores[:, 1] > scores[:, 0]


def _decision_or_proba(est, X, decision_first):
    return _score_and_vote(est, X, decision_first)[0]


class OneVsRestClassifier(BaseEstimator, ClassifierMixin):
    _decision_first = False     # a saved model can lack it

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        X, y = _as_rows_y(X, y)
        self._le = LabelEncoder().fit(y)
        self.classes_ = self._le.classes_
        y_idx = self._le.transform(y)
        self._decision_first = True
        self.estimators_ = []
        # one class leaves no "rest" to separate it from, so no model to fit
        for c in range(len(self.classes_) if len(self.classes_) > 1 else 0):
            binary = (y_idx == c).astype(int)
            self.estimators_.append(clone(self.estimator).fit(X, binary))
        return self

    def decision_function(self, X):
        check_is_fitted(self, "estimators_")
        X = _as_rows(X)
        if not self.estimators_:
            return np.ones((X.shape[0], 1))
        return np.column_stack([_decision_or_proba(e, X, self._decision_first)
                                for e in self.estimators_])

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]

    def predict_proba(self, X):
        check_is_fitted(self, "estimators_")
        X = _as_rows(X)
        if not self.estimators_:
            return np.ones((X.shape[0], 1))
        proba = np.column_stack([_positive_proba(e, X) for e in self.estimators_])
        total = proba.sum(axis=1, keepdims=True)
        return proba / np.where(total > 0, total, 1.0)


class OneVsOneClassifier(BaseEstimator, ClassifierMixin):
    _decision_first = False     # a saved model can lack it

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        X, y = _as_rows_y(X, y)
        self._le = LabelEncoder().fit(y)
        self.classes_ = self._le.classes_
        y_idx = self._le.transform(y)
        self._decision_first = True
        self.estimators_ = {}
        for a, b in itertools.combinations(range(len(self.classes_)), 2):
            mask = (y_idx == a) | (y_idx == b)
            binary = (y_idx[mask] == b).astype(int)
            self.estimators_[(a, b)] = clone(self.estimator).fit(X[mask], binary)
        return self

    def decision_function(self, X):
        check_is_fitted(self, "estimators_")
        X = _as_rows(X)
        k = len(self.classes_)
        votes = np.zeros((X.shape[0], k))
        confidences = np.zeros((X.shape[0], k))
        for (a, b), est in self.estimators_.items():
            score, pred_b = _score_and_vote(est, X, self._decision_first)
            votes[pred_b, b] += 1
            votes[~pred_b, a] += 1
            confidences[:, b] += score
            confidences[:, a] -= score
        # break vote ties with accumulated confidence
        return votes + confidences / (3 * (np.abs(confidences).max() + 1))

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


class OutputCodeClassifier(BaseEstimator, ClassifierMixin):
    """Error-correcting output codes."""

    _decision_first = False     # a saved model can lack it

    def __init__(self, estimator, code_size=1.5, random_state=None):
        self.estimator = estimator
        self.code_size = code_size
        self.random_state = random_state

    def fit(self, X, y):
        from ..utils import check_random_state
        X, y = _as_rows_y(X, y)
        rng = check_random_state(self.random_state)
        self._le = LabelEncoder().fit(y)
        self.classes_ = self._le.classes_
        y_idx = self._le.transform(y)
        k = len(self.classes_)
        n_bits = max(2, int(k * self.code_size))
        # a decision_function is signed, so its code book must be too, else the
        # decoding distance compares unbounded scores against 0/1 targets
        self._decision_first = True
        self._signed = _reads_decision(self.estimator, True)
        low = -1.0 if self._signed else 0.0
        # the error-correcting property comes from row separation: keep the
        # best-separated candidate, rejecting duplicate rows (two classes made
        # indistinguishable) and constant columns (a one-label subproblem)
        from scipy.spatial.distance import pdist
        best_code, best_sep = None, -1.0
        for _ in range(100):
            code = np.where(rng.uniform(size=(k, n_bits)) > 0.5, 1.0, low)
            if any(len(np.unique(code[:, j])) < 2 for j in range(n_bits)):
                continue
            sep = pdist(code, metric="hamming").min()
            if sep > best_sep:
                best_code, best_sep = code, sep
        if best_code is None or best_sep <= 0:
            raise ValueError(
                f"Could not build a code book with distinct rows for {k} "
                f"classes in {n_bits} bits; increase code_size")
        self.code_book_ = best_code
        self.code_separation_ = float(best_sep)
        self.estimators_ = [clone(self.estimator).fit(X, self.code_book_[y_idx, bit])
                            for bit in range(n_bits)]
        return self

    def predict(self, X):
        check_is_fitted(self, "estimators_")
        X = _as_rows(X)
        # soft per-bit scores retain the confidence that hard 0/1 codes throw
        # away, which is what makes the error-correcting distance meaningful
        codes = np.column_stack([_decision_or_proba(e, X, self._decision_first)
                                 for e in self.estimators_])
        from scipy.spatial.distance import cdist
        dist = cdist(codes, self.code_book_, metric="euclidean")
        return self.classes_[np.argmin(dist, axis=1)]


class MultiOutputClassifier(BaseEstimator, ClassifierMixin):
    """One independent classifier per output column."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, Y):
        X = _as_rows(X)
        Y = np.asarray(Y)
        self.estimators_ = [clone(self.estimator).fit(X, Y[:, j])
                            for j in range(Y.shape[1])]
        self.classes_ = [e.classes_ for e in self.estimators_]
        return self

    def predict(self, X):
        check_is_fitted(self, "estimators_")
        X = _as_rows(X)
        return np.column_stack([e.predict(X) for e in self.estimators_])

    def predict_proba(self, X):
        check_is_fitted(self, "estimators_")
        X = _as_rows(X)
        return [e.predict_proba(X) for e in self.estimators_]

    def score(self, X, Y):
        Y = np.asarray(Y)
        return float(np.mean(self.predict(X) == Y))


class MultiOutputRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, Y):
        X = _as_rows(X)
        Y = np.asarray(Y, dtype=np.float64)
        self.estimators_ = [clone(self.estimator).fit(X, Y[:, j])
                            for j in range(Y.shape[1])]
        return self

    def predict(self, X):
        check_is_fitted(self, "estimators_")
        X = _as_rows(X)
        return np.column_stack([e.predict(X) for e in self.estimators_])

    def score(self, X, Y):
        from ..metrics import r2_score
        Y = np.asarray(Y, dtype=np.float64)
        pred = self.predict(X)
        return float(np.mean([r2_score(Y[:, j], pred[:, j])
                              for j in range(Y.shape[1])]))


def _chain_feature(values, classes):
    """The number that the later links of a chain see for ``values``.

    It is the value for a column of 0 and 1, and else the position in ``classes``.
    """
    if np.isin(classes, [0, 1]).all():
        return values.astype(np.float64)
    return np.searchsorted(classes, values)


class ClassifierChain(BaseEstimator, ClassifierMixin):
    """Chain of binary classifiers; each sees earlier predictions as features.

    The labels of ``Y`` are of any kind, and ``predict`` gives them back.
    """

    def __init__(self, estimator, order=None, random_state=None):
        self.estimator = estimator
        self.order = order
        self.random_state = random_state

    def fit(self, X, Y):
        from ..utils import check_random_state
        X = check_array(X, accept_sparse=True)
        Y = np.asarray(Y)
        n_outputs = Y.shape[1]
        if self.order is None:
            self.order_ = np.arange(n_outputs)
        elif self.order == "random":
            self.order_ = check_random_state(self.random_state).permutation(n_outputs)
        else:
            self.order_ = np.asarray(self.order)
        self.classes_ = [np.unique(column) for column in Y.T]
        self.estimators_ = []
        augmented = X
        for j in self.order_:
            est = clone(self.estimator).fit(augmented, Y[:, j])
            self.estimators_.append(est)
            feature = _chain_feature(Y[:, j], self.classes_[j])
            augmented = _hstack([augmented, feature[:, None]])
        return self

    def predict(self, X):
        check_is_fitted(self, "estimators_")
        X = check_array(X, accept_sparse=True)
        # a model saved without ``classes_`` feeds the labels forward as they are
        classes = vars(self).get("classes_")
        out = np.empty((X.shape[0], len(self.order_)),
                       dtype=np.float64 if classes is None else classes[0].dtype)
        augmented = X
        for est, j in zip(self.estimators_, self.order_):
            pred = est.predict(augmented)
            out[:, j] = pred
            feature = pred if classes is None else _chain_feature(pred, classes[j])
            augmented = _hstack([augmented, feature[:, None]])
        return out

    def score(self, X, Y):
        return float(np.mean(self.predict(X) == np.asarray(Y)))


__all__ = ["OneVsRestClassifier", "OneVsOneClassifier", "OutputCodeClassifier",
           "MultiOutputClassifier", "MultiOutputRegressor", "ClassifierChain"]
