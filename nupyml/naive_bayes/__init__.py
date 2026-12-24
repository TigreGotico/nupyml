"""Naive Bayes: Bayes' rule plus one wildly false assumption.

THE DERIVATION
--------------
We want ``P(class | features)``. Bayes' rule turns it around into things we can
estimate by counting::

    P(c | x) = P(x | c) * P(c) / P(x)

``P(x)`` is the same for every class, so it cannot change which class wins and
is dropped. ``P(c)`` is just how often each class occurs. That leaves
``P(x | c)`` -- the joint distribution of all d features within a class -- which
is hopeless to estimate: with d binary features it has 2^d entries, and no
dataset covers them.

THE "NAIVE" ASSUMPTION
----------------------
Pretend the features are independent GIVEN the class::

    P(x | c) = prod_j P(x_j | c)

Now each feature is estimated on its own, from a single column. The parameter
count drops from exponential to linear, and fitting becomes counting -- one
pass, no iteration, no optimizer.

The assumption is essentially always false. "New" and "York" are not
independent given "the article is about travel". So why does it work?

Because classification only needs the ARGMAX to be right, not the
probabilities. Dependence between features causes the same evidence to be
counted repeatedly, which makes the winning class's probability far too
extreme -- but usually leaves it winning. Naive Bayes is therefore a decent
classifier and a terrible probability estimator: it reports 0.9999 when it
means 0.7. If the probabilities matter, calibrate them
(``nupyml.calibration``).

WHICH VARIANT
-------------
The variants differ only in what ``P(x_j | c)`` is assumed to be:

* ``GaussianNB``    -- continuous features: a Gaussian per feature per class.
* ``MultinomialNB`` -- counts (word frequencies): a multinomial. The text
  workhorse.
* ``BernoulliNB``   -- binary presence/absence. Unlike Multinomial, it
  explicitly penalises features that are ABSENT.
* ``ComplementNB``  -- Multinomial's correction for imbalanced classes.
* ``CategoricalNB`` -- unordered categories, each with its own distribution.

SMOOTHING IS NOT OPTIONAL
-------------------------
A product of probabilities is annihilated by a single zero. If a word never
appeared in class c in training, ``P(word | c) = 0`` and the entire class is
ruled out forever, on one unseen word. ``alpha`` (Laplace/Lidstone smoothing)
adds a pseudo-count so nothing is impossible, merely unlikely. Everything is
also summed in LOG space rather than multiplied, since a product of hundreds of
small probabilities underflows to zero regardless.
"""
import numpy as np
import scipy.sparse as sp

from ..base import BaseEstimator, ClassifierMixin, check_is_fitted
from ..preprocessing import LabelEncoder
from ..utils import check_X_y, check_array, check_labels, softmax


class _BaseNB(BaseEstimator, ClassifierMixin):
    def _joint_log_likelihood(self, X):
        raise NotImplementedError

    def predict_log_proba(self, X):
        jll = self._joint_log_likelihood(X)
        from scipy.special import logsumexp
        return jll - logsumexp(jll, axis=1, keepdims=True)

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        return self.classes_[np.argmax(self._joint_log_likelihood(X), axis=1)]


class GaussianNB(_BaseNB):
    """Naive Bayes for continuous features.

    Each feature within each class is modelled by a 1-D Gaussian, fitted by the
    obvious thing: its mean and variance. Because features are assumed
    independent, only the DIAGONAL of each class's covariance is estimated --
    which is exactly what makes this cheap, and what distinguishes it from
    ``QuadraticDiscriminantAnalysis``, which estimates the full covariance and
    so can see correlations.

    ``var_smoothing`` adds a small share of the overall variance to every
    variance estimate. Without it, a feature that happens to be constant within
    a class has zero variance, giving an infinitely peaked density and a
    division by zero.
    """

    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X, y, sample_weight=None):
        X, y = check_X_y(X, y, accept_sparse="dense")
        w = np.ones(len(X)) if sample_weight is None \
            else np.asarray(sample_weight, dtype=np.float64)
        self._le = LabelEncoder().fit(y)
        self.classes_ = self._le.classes_
        y_idx = self._le.transform(y)
        k = len(self.classes_)
        d = X.shape[1]
        self.theta_ = np.zeros((k, d))
        self.var_ = np.zeros((k, d))
        self.class_prior_ = np.zeros(k)
        for c in range(k):
            mask = y_idx == c
            wc = w[mask]
            self.theta_[c] = np.average(X[mask], axis=0, weights=wc)
            self.var_[c] = np.average((X[mask] - self.theta_[c]) ** 2, axis=0,
                                      weights=wc)
            self.class_prior_[c] = wc.sum() / w.sum()
        self.var_ += self.var_smoothing * X.var(axis=0).max()
        return self

    def partial_fit(self, X, y, classes=None, sample_weight=None):
        """Incremental fit via per-class running sums."""
        X, y = check_X_y(X, y, accept_sparse="dense")
        if classes is not None:
            check_labels(classes)
        w = np.ones(len(X)) if sample_weight is None \
            else np.asarray(sample_weight, dtype=np.float64)
        if not hasattr(self, "_sums"):
            if classes is None:
                raise ValueError("classes must be passed on the first call")
            self.classes_ = np.asarray(classes)
            self._le = LabelEncoder()
            self._le.classes_ = self.classes_
            k, d = len(self.classes_), X.shape[1]
            self._sums = np.zeros((k, d))
            self._sq_sums = np.zeros((k, d))
            self._counts = np.zeros(k)
            self._var_floor = 0.0
        y_idx = self._le.transform(y)
        for c in range(len(self.classes_)):
            mask = y_idx == c
            if mask.any():
                wc = w[mask][:, None]
                self._sums[c] += (X[mask] * wc).sum(axis=0)
                self._sq_sums[c] += (X[mask] ** 2 * wc).sum(axis=0)
                self._counts[c] += w[mask].sum()
        self._var_floor = max(self._var_floor,
                              self.var_smoothing * X.var(axis=0).max())
        seen = self._counts > 0
        counts = np.where(seen, self._counts, 1.0)[:, None]
        self.theta_ = self._sums / counts
        self.var_ = np.maximum(self._sq_sums / counts - self.theta_ ** 2, 0.0) \
            + self._var_floor
        self.class_prior_ = np.where(seen, self._counts, 0.0) / self._counts.sum()
        self.class_prior_ = np.maximum(self.class_prior_, 1e-12)
        return self

    def _joint_log_likelihood(self, X):
        check_is_fitted(self, "theta_")
        X = check_array(X, accept_sparse="dense")
        jll = np.zeros((len(X), len(self.classes_)))
        for c in range(len(self.classes_)):
            log_prob = -0.5 * (np.log(2 * np.pi * self.var_[c])
                               + (X - self.theta_[c]) ** 2 / self.var_[c]).sum(axis=1)
            jll[:, c] = np.log(self.class_prior_[c]) + log_prob
        return jll


class _DiscreteNB(_BaseNB):
    _requires_non_negative = False

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def _count(self, X, Y):
        """Weighted sum of each feature in each class.

        C order, so that a sum along a row of the result is pairwise.
        """
        return np.ascontiguousarray((X.T @ Y).T)

    def _check_non_negative(self, X):
        if not self._requires_non_negative:
            return
        data = X
        if sp.issparse(X):
            if not X.has_canonical_format:
                # entries stored twice for one cell add up to the value of the cell
                X = X.copy()
                X.sum_duplicates()
            data = X.data
        if (data < 0).any():
            raise ValueError(
                f"{type(self).__name__} requires non-negative features; "
                f"the multinomial likelihood is defined over counts")

    def fit(self, X, y, sample_weight=None):
        X, y = check_X_y(X, y, accept_sparse=True)
        self._check_non_negative(X)
        self._le = LabelEncoder().fit(y)
        self.classes_ = self._le.classes_
        y_idx = self._le.transform(y)
        k = len(self.classes_)
        Y = np.eye(k)[y_idx]
        if sample_weight is not None:
            Y = Y * np.asarray(sample_weight, dtype=np.float64)[:, None]
        self.class_count_ = Y.sum(axis=0)
        self.class_log_prior_ = np.log(self.class_count_ / self.class_count_.sum())
        self._fit_counts(X, Y)
        return self

    def partial_fit(self, X, y, classes=None, sample_weight=None):
        X, y = check_X_y(X, y, accept_sparse=True)
        self._check_non_negative(X)
        if classes is not None:
            check_labels(classes)
        if not hasattr(self, "_acc_fc"):
            if classes is None:
                raise ValueError("classes must be passed on the first call")
            self.classes_ = np.asarray(classes)
            self._le = LabelEncoder()
            self._le.classes_ = self.classes_
            self._acc_fc = None
            self._acc_cc = np.zeros(len(self.classes_))
        y_idx = self._le.transform(y)
        k = len(self.classes_)
        Y = np.eye(k)[y_idx]
        if sample_weight is not None:
            Y = Y * np.asarray(sample_weight, dtype=np.float64)[:, None]
        fc = self._count(X, Y)
        self._acc_fc = fc if self._acc_fc is None else self._acc_fc + fc
        self._acc_cc += Y.sum(axis=0)
        self.class_count_ = self._acc_cc
        self.class_log_prior_ = np.log(self._acc_cc / self._acc_cc.sum())
        self._fit_from_accumulated(self._acc_fc, self._acc_cc)
        return self

    def _fit_from_accumulated(self, fc, cc):
        raise NotImplementedError

    @staticmethod
    def _dot(X, W):
        """``X @ W.T`` where a zero of ``X`` cancels an infinite weight.

        With ``alpha=0`` a weight can be infinite. All infinite weights of one
        model have the same sign.
        """
        infinite = np.isinf(W)
        if not infinite.any():
            return X @ W.T
        out = X @ np.where(infinite, 0.0, W).T
        pull = X @ np.where(infinite, np.sign(W), 0.0).T
        out[pull != 0] = np.copysign(np.inf, pull[pull != 0])
        return out


class MultinomialNB(_DiscreteNB):
    """Naive Bayes for count features. The classic text classifier.

    Models a document as draws from a per-class die with one face per word:
    ``P(word | c)`` is that word's share of all the words in class c. A
    document's log-probability is then just its word counts dotted with those
    log-probabilities -- which is why ``_joint_log_likelihood`` is a single
    matrix product, and why this trains in one pass over a sparse matrix.

    It works on tf-idf as well as raw counts, even though tf-idf weights are
    not really counts -- another instance of the model being more useful than
    its assumptions deserve.
    """

    _requires_non_negative = True
    _estimator_tags = {"requires_positive_X": True}

    def _fit_counts(self, X, Y):
        self._fit_from_accumulated(self._count(X, Y), None)

    def _fit_from_accumulated(self, fc, cc):
        fc = fc + self.alpha
        total = fc.sum(axis=1, keepdims=True)
        # a class with no word at all has total 0, and no word is possible in it
        self.feature_log_prob_ = np.where(fc > 0, np.log(fc) - np.log(total), -np.inf)

    def _joint_log_likelihood(self, X):
        check_is_fitted(self, "feature_log_prob_")
        X = check_array(X, accept_sparse=True)
        self._check_non_negative(X)
        return self._dot(X, self.feature_log_prob_) + self.class_log_prior_


class ComplementNB(_DiscreteNB):
    """Multinomial NB corrected for imbalanced classes.

    Under class imbalance, plain Multinomial NB estimates the rare class's word
    distribution from very little text, so those estimates are noisy and the
    common class tends to win by default. Complement NB instead estimates, for
    each class, how often a word appears in every OTHER class -- statistics
    computed from lots of data -- and then picks the class whose complement
    matches the document WORST. Trading a direct estimate from little data for
    an indirect one from plenty is what makes it steadier on skewed corpora.
    """

    _requires_non_negative = True
    _estimator_tags = {"requires_positive_X": True}

    def _fit_counts(self, X, Y):
        self._fit_from_accumulated(self._count(X, Y), Y.sum(axis=0))

    def _fit_from_accumulated(self, fc, cc):
        comp = fc.sum(axis=0, keepdims=True) - fc + self.alpha
        total = comp.sum(axis=1, keepdims=True)
        logw = np.where(comp > 0, np.log(comp) - np.log(total), -np.inf)
        self.feature_log_prob_ = -logw

    def _joint_log_likelihood(self, X):
        check_is_fitted(self, "feature_log_prob_")
        X = check_array(X, accept_sparse=True)
        return self._dot(X, self.feature_log_prob_)


class BernoulliNB(_DiscreteNB):
    """Naive Bayes for binary features: presence/absence, not counts.

    The difference from Multinomial is easy to miss and matters: Bernoulli
    explicitly models ABSENCE. Its likelihood includes a ``(1 - p)`` factor for
    every vocabulary word the document does NOT contain, so a missing word is
    evidence. Multinomial simply never mentions absent words.

    That makes Bernoulli better on short texts, where absence is informative and
    counts carry little signal, and worse on long ones, where the absence terms
    swamp everything.
    """

    def __init__(self, alpha=1.0, binarize=0.0):
        super().__init__(alpha=alpha)
        self.binarize = binarize

    def _binarize(self, X):
        """Features above ``binarize`` become 1, the others 0; None keeps X.

        A CSR matrix stays sparse when ``binarize >= 0``, because then every
        zero stays 0.
        """
        if self.binarize is None:
            return X
        if sp.issparse(X) and self.binarize >= 0:
            X = X.copy()
            # entries stored twice for one cell add up to the value of the cell
            X.sum_duplicates()
            X.data = (X.data > self.binarize).astype(np.float64)
            return X
        X = X.toarray() if sp.issparse(X) else X
        return (X > self.binarize).astype(np.float64)

    def _count(self, X, Y):
        fc = super()._count(X, Y)
        rows = Y != 0
        if (Y != rows).any():
            # A feature that is 1 in each row of a class must give exactly the
            # class weight, but two sums of the same weights can round apart.
            full = super()._count(X, rows.astype(float)) == rows.sum(axis=0)[:, None]
            fc = np.where(full, Y.sum(axis=0)[:, None], fc)
        return fc

    def _fit_counts(self, X, Y):
        self._fit_from_accumulated(self._count(self._binarize(X), Y), Y.sum(axis=0))

    def _fit_from_accumulated(self, fc, cc):
        cc = cc[:, None]
        total = cc + 2 * self.alpha
        # total is 0 only for a class with no row and alpha=0
        self.feature_log_prob_ = np.where(
            total > 0, np.log(fc + self.alpha) - np.log(total), -np.inf)
        self._neg_log_prob = np.where(
            # rounding can put fc above cc, so the difference stops at 0
            total > 0, np.log(np.maximum(cc - fc, 0) + self.alpha) - np.log(total),
            -np.inf)

    def partial_fit(self, X, y, classes=None, sample_weight=None):
        X = self._binarize(check_array(X, accept_sparse=True))
        return super().partial_fit(X, y, classes=classes,
                                   sample_weight=sample_weight)

    def _joint_log_likelihood(self, X):
        check_is_fitted(self, "feature_log_prob_")
        X = self._binarize(check_array(X, accept_sparse=True))
        # x log p + (1 - x) log(1 - p), regrouped so that a zero costs nothing.
        # An infinite term stands for a value that the class never has; it is
        # left out of the sums, because 0 * inf is NaN.
        never_one = np.isneginf(self.feature_log_prob_)
        never_zero = np.isneginf(self._neg_log_prob)
        log_p = np.where(never_one, 0.0, self.feature_log_prob_)
        log_q = np.where(never_zero, 0.0, self._neg_log_prob)
        jll = X @ (log_p - log_q).T + log_q.sum(axis=1) + self.class_log_prior_
        if never_one.any() or never_zero.any():
            broken = (X @ (never_one * 1.0 - never_zero).T
                      + never_zero.sum(axis=1))
            jll[broken > 0] = -np.inf
        return jll


class CategoricalNB(_BaseNB):
    """Naive Bayes for categorical features: each feature has its own
    conditional distribution over its own categories."""

    def __init__(self, alpha=1.0, min_categories=None):
        self.alpha = alpha
        self.min_categories = min_categories

    def fit(self, X, y, sample_weight=None):
        X, y = check_X_y(X, y, accept_sparse="dense")
        Xi = X.astype(np.int64)
        if (Xi < 0).any():
            raise ValueError("CategoricalNB requires non-negative integer features")
        w = np.ones(len(X)) if sample_weight is None \
            else np.asarray(sample_weight, dtype=np.float64)
        self._le = LabelEncoder().fit(y)
        self.classes_ = self._le.classes_
        y_idx = self._le.transform(y)
        k, d = len(self.classes_), X.shape[1]
        self.class_count_ = np.array([w[y_idx == c].sum() for c in range(k)])
        self.class_log_prior_ = np.log(self.class_count_ / w.sum())
        self.n_categories_ = np.array([
            max(int(Xi[:, j].max()) + 1,
                self.min_categories or 0) for j in range(d)])
        self.category_log_prob_ = []
        for j in range(d):
            n_cat = self.n_categories_[j]
            counts = np.zeros((k, n_cat))
            np.add.at(counts, (y_idx, Xi[:, j]), w)
            counts += self.alpha
            self.category_log_prob_.append(
                np.log(counts / counts.sum(axis=1, keepdims=True)))
        return self

    def _joint_log_likelihood(self, X):
        check_is_fitted(self, "category_log_prob_")
        Xi = check_array(X, accept_sparse="dense").astype(np.int64)
        jll = np.tile(self.class_log_prior_, (len(Xi), 1))
        for j, log_prob in enumerate(self.category_log_prob_):
            # unseen categories carry no evidence rather than crashing
            idx = np.clip(Xi[:, j], 0, log_prob.shape[1] - 1)
            jll += log_prob[:, idx].T
        return jll


from ._dependence import TreeAugmentedNB, AODE  # noqa: E402

__all__ = ["GaussianNB", "MultinomialNB", "ComplementNB", "BernoulliNB",
           "CategoricalNB", "TreeAugmentedNB", "AODE"]
