"""Matrix factorization and its relatives, for recommendation.

The training data is a list of ``(user, item, value)`` triples -- only the
OBSERVED cells, because the matrix is far too sparse to store densely and the
missing cells are the very thing to predict.
"""
import numpy as np

from ..base import BaseEstimator
from ..utils import check_random_state
from ._ids import check_id, check_ids


def _check_finite(model, *parameters):
    if not all(np.all(np.isfinite(p)) for p in parameters):
        raise ValueError(f"{type(model).__name__} diverged: its parameters are not finite. "
                         "Scale the data or lower learning_rate.")


class MatrixFactorization(BaseEstimator):
    """Explicit-rating factorization by SGD: rating ~ user_vec . item_vec.

    THE MODEL
    ---------
    Each user ``u`` and item ``i`` gets a latent vector; the predicted rating is::

        r_hat = global_mean + user_bias[u] + item_bias[i] + p[u] . q[i]

    The BIASES matter as much as the dot product, which is the non-obvious part.
    Some users rate everything highly and some critically; some items are broadly
    loved. Those effects have nothing to do with the match between a user and an
    item, and folding them into the dot product would waste factors modelling
    "this user is generous". Separating them out lets the factors capture only the
    genuine INTERACTION -- who likes what -- which is the signal worth having.

    TRAINED ONLY ON OBSERVED CELLS
    ------------------------------
    The loss sums squared error over the ratings that EXIST, not over the full
    matrix. Treating missing as zero would teach the model that unrated means
    disliked, which is false -- unrated overwhelmingly means unseen. Iterating
    over the observed triples is what keeps that distinction; it is the single
    most important line in the fit.

    Regularisation (``reg``) shrinks the factors toward zero, without which a model
    with enough factors simply memorises the observed ratings and predicts noise
    for everything else.

    THE STEP
    --------
    Each rating moves its two biases and its two vectors by
    ``step * (err * J - reg * theta)``. ``J`` is the gradient of the prediction:
    1 for each bias, ``q[i]`` for ``p[u]`` and ``p[u]`` for ``q[i]``. The step is
    ``learning_rate / (1 + learning_rate * (reg + |J|^2))`` and not the constant
    ``learning_rate`` of Koren, Bell and Volinsky (2009); refer to
    ``FactorizationMachine``. Ratings from 0 to 1000 fit without scaling. With
    much larger ratings the fit can be worse than the mean rating, so scale
    them. A rating that is NaN or infinite, and a fit that ends with parameters
    that are not finite, raise ``ValueError``.

    A user or an item with no rating has no factors: the prediction is the global
    mean plus the bias of the known one.
    """

    def __init__(self, n_factors=10, learning_rate=0.01, reg=0.1, n_epochs=50,
                 random_state=None):
        self.n_factors = n_factors
        self.learning_rate = learning_rate
        self.reg = reg
        self.n_epochs = n_epochs
        self.random_state = random_state

    def fit(self, triples):
        rng = check_random_state(self.random_state)
        triples = [(int(u), int(i), float(r)) for u, i, r in triples]
        check_ids([t[:2] for t in triples])
        n_users = max(u for u, _, _ in triples) + 1
        n_items = max(i for _, i, _ in triples) + 1

        ratings = np.array([r for _, _, r in triples])
        if not np.isfinite(ratings).all():
            raise ValueError("a rating is NaN or infinite")
        self.global_mean_ = np.mean(ratings)
        # small random factors; zero would make every gradient identical and the
        # factors could never differentiate from each other
        self.P_ = rng.normal(0, 0.1, size=(n_users, self.n_factors))
        self.Q_ = rng.normal(0, 0.1, size=(n_items, self.n_factors))
        # no factor for an id with no rating: its prediction holds the known parts
        self.P_[np.setdiff1d(np.arange(n_users), [u for u, _, _ in triples])] = 0.0
        self.Q_[np.setdiff1d(np.arange(n_items), [i for _, i, _ in triples])] = 0.0
        self.user_bias_ = np.zeros(n_users)
        self.item_bias_ = np.zeros(n_items)
        self.history_ = []

        lr, reg = self.learning_rate, self.reg
        for _ in range(self.n_epochs):
            rng.shuffle(triples)
            sse = 0.0
            for u, i, r in triples:         # ONLY observed cells
                pu, qi = self.P_[u], self.Q_[i]         # views: the updates write to P_ and Q_
                bu, bi = self.user_bias_[u], self.item_bias_[i]
                err = r - (self.global_mean_ + bu + bi + pu @ qi)
                sse += err ** 2
                # gradient step on this one rating, biases and factors together
                # the implicit step; refer to FactorizationMachine
                step = lr / (1.0 + lr * (reg + 2.0 + pu @ pu + qi @ qi))
                self.user_bias_[u] = bu + step * (err - reg * bu)
                self.item_bias_[i] = bi + step * (err - reg * bi)
                move = step * (err * qi - reg * pu)
                qi += step * (err * pu - reg * qi)
                pu += move
            self.history_.append(np.sqrt(sse / len(triples)))
        _check_finite(self, self.user_bias_, self.item_bias_, self.P_, self.Q_)
        return self

    def predict(self, user, item):
        check_id(user, item)
        pred = (self.global_mean_ + self.user_bias_[user]
                + self.item_bias_[item] + self.P_[user] @ self.Q_[item])
        return float(pred)

    def recommend(self, user, n=10, exclude=None):
        """Top-``n`` items for a user by predicted rating."""
        check_ids(user)
        scores = self.global_mean_ + self.user_bias_[user] + self.item_bias_ \
            + self.Q_ @ self.P_[user]
        if exclude is not None:
            exclude = list(exclude)
            check_ids(exclude)
            scores[exclude] = -np.inf
        return np.argsort(scores)[::-1][:n]


class ALS(BaseEstimator):
    """Alternating least squares: factorization by exact half-steps.

    THE INSIGHT
    -----------
    The objective is not convex in the user and item factors JOINTLY -- but FIX
    one and it becomes an ordinary least-squares problem in the other, which has a
    closed form. So alternate: solve exactly for all user factors with items
    fixed, then all item factors with users fixed, and repeat. Each half-step
    can only lower the loss, so it converges.

    WHY IT IS PREFERRED AT SCALE
    ----------------------------
    Within a half-step every user's factor solve is INDEPENDENT of every other
    user's, so the whole step parallelises trivially across a cluster -- which SGD
    on shuffled ratings does not. ALS is the classic choice for implicit-feedback
    factorization on huge matrices for exactly this reason. The trade is per-step
    cost: it solves a linear system per user/item rather than taking a cheap
    gradient step, so it wins on parallelism, not on single-machine speed.

    This version handles explicit ratings on a dense-ish matrix for clarity; the
    implicit-feedback weighting is the standard extension.

    A user or an item with no rating has no factors: each prediction with it is 0.
    """

    def __init__(self, n_factors=10, reg=0.1, n_iter=20, random_state=None):
        self.n_factors = n_factors
        self.reg = reg
        self.n_iter = n_iter
        self.random_state = random_state

    def fit(self, triples):
        rng = check_random_state(self.random_state)
        triples = [(int(u), int(i), float(r)) for u, i, r in triples]
        check_ids([t[:2] for t in triples])
        n_users = max(u for u, _, _ in triples) + 1
        n_items = max(i for _, i, _ in triples) + 1

        # rating matrix and a mask of which cells are observed
        R = np.zeros((n_users, n_items))
        M = np.zeros((n_users, n_items), dtype=bool)
        for u, i, r in triples:
            R[u, i] = r
            M[u, i] = True

        self.P_ = rng.normal(0, 0.1, size=(n_users, self.n_factors))
        self.Q_ = rng.normal(0, 0.1, size=(n_items, self.n_factors))
        # no factor for an id with no rating: the solves below never visit it
        self.P_[~M.any(axis=1)] = 0.0
        self.Q_[~M.any(axis=0)] = 0.0
        eye = self.reg * np.eye(self.n_factors)
        self.history_ = []

        for _ in range(self.n_iter):
            # fix Q, solve every user's factor by ridge regression on their
            # observed items -- a closed form, and independent across users
            for u in range(n_users):
                items = np.where(M[u])[0]
                if len(items) == 0:
                    continue
                Qi = self.Q_[items]
                self.P_[u] = np.linalg.solve(Qi.T @ Qi + eye, Qi.T @ R[u, items])
            # then fix P and solve every item's factor the same way
            for i in range(n_items):
                users = np.where(M[:, i])[0]
                if len(users) == 0:
                    continue
                Pu = self.P_[users]
                self.Q_[i] = np.linalg.solve(Pu.T @ Pu + eye, Pu.T @ R[users, i])
            pred = self.P_ @ self.Q_.T
            self.history_.append(np.sqrt(np.mean((pred[M] - R[M]) ** 2)))
        return self

    def predict(self, user, item):
        check_id(user, item)
        return float(self.P_[user] @ self.Q_[item])


class BPR(BaseEstimator):
    """Bayesian Personalized Ranking: factorization for IMPLICIT feedback.

    THE SHIFT FROM RATINGS TO RANKING
    ---------------------------------
    Clicks, plays and purchases are POSITIVE-ONLY: you see what a user engaged
    with, never what they rejected. A non-interaction is ambiguous -- unseen, not
    disliked. Fitting it as a "0 rating" (as rating models do) teaches the model
    that everything untouched is bad, which is wrong for most of the catalogue.

    BPR reframes the goal as RANKING: for a user, an item they interacted with
    should score HIGHER than one they did not. It maximises, over sampled triples
    ``(user, positive item, negative item)``::

        P(user prefers positive over negative) = sigmoid(score_pos - score_neg)

    So it never claims the negative is bad in absolute terms -- only that the
    positive is better, which is all the data actually supports. That relative
    objective is exactly right for implicit feedback, and getting it right (rather
    than regressing on clicks-as-ratings) is the difference between a recommender
    that works and one that recommends the already-popular.

    NEGATIVES ARE SAMPLED
    ---------------------
    There are far too many non-interactions to use them all, so each step draws a
    random item the user did NOT touch as the negative. Sampling makes the
    positive-only problem tractable, and is why BPR scales to huge implicit
    datasets.

    A user with no interaction has no factors: each score is 0, and the order
    that ``recommend`` gives does not depend on the seed. An item with no
    interaction starts at zero and only the negative samples move it. With no
    such sample its score stays 0.

    A user that chose every item has no negative, so ``fit`` does not train on
    it and it has no factors. If each user is such a user, ``fit`` raises
    ``ValueError``.

    Rendle et al. (2009).
    """

    def __init__(self, n_factors=10, learning_rate=0.05, reg=0.01, n_epochs=50,
                 random_state=None):
        self.n_factors = n_factors
        self.learning_rate = learning_rate
        self.reg = reg
        self.n_epochs = n_epochs
        self.random_state = random_state

    def fit(self, interactions):
        """``interactions`` is a list of ``(user, item)`` positive pairs."""
        rng = check_random_state(self.random_state)
        pairs = [(int(u), int(i)) for u, i in interactions]
        check_ids(pairs)
        n_users = max(u for u, _ in pairs) + 1
        n_items = max(i for _, i in pairs) + 1

        # which items each user touched -- to sample negatives from the rest
        self.user_items_ = {}
        for u, i in pairs:
            self.user_items_.setdefault(u, set()).add(i)
        # a triple needs an item that the user did not choose (Rendle et al., D_S),
        # so a user with every item gives none
        pairs = [(u, i) for u, i in pairs if len(self.user_items_[u]) < n_items]
        if not pairs:
            raise ValueError("BPR needs a user that did not choose every item")

        self.P_ = rng.normal(0, 0.1, size=(n_users, self.n_factors))
        self.Q_ = rng.normal(0, 0.1, size=(n_items, self.n_factors))
        # a user with no pair is never trained; an item with no pair is trained only
        # when it is drawn as a negative
        self.P_[np.setdiff1d(np.arange(n_users), [u for u, _ in pairs])] = 0.0
        self.Q_[np.setdiff1d(np.arange(n_items), [i for _, i in pairs])] = 0.0
        lr, reg = self.learning_rate, self.reg

        for _ in range(self.n_epochs):
            rng.shuffle(pairs)
            for u, pos in pairs:
                # sample a negative the user has NOT interacted with
                neg = rng.randint(n_items)
                while neg in self.user_items_[u]:
                    neg = rng.randint(n_items)
                # the ranking gradient: push the positive above the negative
                x_uij = self.P_[u] @ (self.Q_[pos] - self.Q_[neg])
                sig = 1.0 / (1.0 + np.exp(x_uij))     # = 1 - sigmoid(x_uij)
                pu = self.P_[u].copy()
                self.P_[u] += lr * (sig * (self.Q_[pos] - self.Q_[neg])
                                    - reg * self.P_[u])
                self.Q_[pos] += lr * (sig * pu - reg * self.Q_[pos])
                self.Q_[neg] += lr * (-sig * pu - reg * self.Q_[neg])
        return self

    def score(self, user, item):
        check_id(user, item)
        return float(self.P_[user] @ self.Q_[item])

    def recommend(self, user, n=10):
        check_ids(user)
        scores = self.Q_ @ self.P_[user]
        # never recommend what the user already has -- the standard filter
        for i in self.user_items_.get(user, ()):
            scores[i] = -np.inf
        return np.argsort(scores)[::-1][:n]


class FactorizationMachine(BaseEstimator):
    """Factorization generalised to ARBITRARY features, with all pairwise terms.

    THE GENERALISATION
    ------------------
    Matrix factorization models one interaction -- user x item. A factorization
    machine models ALL pairwise feature interactions::

        y = w0 + sum_i w_i x_i + sum_{i<j} (v_i . v_j) x_i x_j

    A plain quadratic model would need one parameter per feature PAIR -- ``d^2`` of
    them, unlearnable when the features are sparse (most pairs are never even
    observed together). The FM instead gives each feature a latent VECTOR and
    models a pair's weight as the DOT PRODUCT of the two vectors. Now ``O(d*k)``
    parameters cover all pairs, and a pair never seen in training still gets a
    sensible weight, borrowed from each feature's behaviour in the pairs that WERE
    seen. That factorised interaction weight is the whole idea.

    THE O(n) TRICK
    --------------
    Evaluating all pairwise terms looks like ``O(d^2)``, but the sum has a closed
    form -- ``0.5 * (square of the sum minus sum of the squares)`` of the ``v*x``
    vectors -- computable in ``O(d*k)``. Without that identity FMs would be as slow
    as the explicit quadratic model they replace; with it they are linear in the
    number of features. Encode user-id and item-id as one-hot features and an FM
    reduces exactly to biased matrix factorization -- which is why it is the
    bridge from recommendation to general sparse prediction.

    THE STEP
    --------
    One sample moves the parameters ``theta`` along the gradient ``J`` of the
    prediction, by ``err * J``. The factor terms make ``J`` grow with the square
    of the features, so a fixed step overshoots on data that is not scaled. The
    step is therefore ``learning_rate / (1 + learning_rate * (reg + c * |J|^2))``,
    for the loss and for the L2 term, so that the divisor does not change the
    balance between the two. For the squared error, ``c`` is 1. Without L2 this
    is the implicit step of Toulis and Airoldi (2017, normal linear model) for
    the prediction linearised at the current ``theta``. The logistic loss has no
    closed form of that step. There ``c`` is 1/4, the largest slope of the
    sigmoid, and the step is never longer than the implicit one. A fit that ends
    with parameters that are not finite raises ``ValueError``.

    With ``task="classification"`` the target takes two labels of any kind, or
    numbers from 0 to 1: the probability of class 1. The columns of
    ``predict_proba`` follow ``classes_``.

    A feature that is zero in each training row, such as the one-hot column of an
    id with no rating, has no factors. It does not change a prediction.

    Rendle (2010). Toulis and Airoldi (2017), "Asymptotic and finite-sample
    properties of estimators based on stochastic gradients", Annals of
    Statistics 45(4).
    """

    def __init__(self, n_factors=8, learning_rate=0.01, reg=0.01, n_epochs=50,
                 task="regression", random_state=None):
        self.n_factors = n_factors
        self.learning_rate = learning_rate
        self.reg = reg
        self.n_epochs = n_epochs
        self.task = task
        self.random_state = random_state

    @property
    def _estimator_tags(self):
        return {"binary_only": self.task == "classification"}

    def _predict_raw(self, x):
        linear = self.w0_ + self.w_ @ x
        # the O(d*k) form of the pairwise sum -- see the class docstring
        vx = self.V_.T @ x                       # (k,)
        v2x2 = (self.V_ ** 2).T @ (x ** 2)       # (k,)
        interaction = 0.5 * np.sum(vx ** 2 - v2x2)
        return linear + interaction

    def fit(self, X, y):
        from ..utils import check_X_y, _binary_classes
        X, y = check_X_y(X, y, y_numeric=(self.task == "regression"))
        self.__dict__.pop("classes_", None)
        curvature = 1.0
        if self.task == "classification":
            curvature = 0.25
            found = np.unique(y)
            if found.dtype.kind == "f" and np.isnan(found).any():
                raise ValueError("y holds NaN")
            # numbers from 0 to 1 are the probability of class 1
            if found.dtype.kind in "biuf" and 0 <= found[0] and found[-1] <= 1:
                self.classes_ = found if np.array_equal(found, [0, 1]) else np.array([0, 1])
            else:
                self.classes_ = _binary_classes(found)
                y = y == self.classes_[1]
        rng = check_random_state(self.random_state)
        n, d = X.shape
        self.w0_ = 0.0
        self.w_ = np.zeros(d)
        self.V_ = rng.normal(0, 0.1, size=(d, self.n_factors))
        # no factor for a column with no data: no gradient ever reaches it
        self.V_[~X.any(axis=0)] = 0.0
        lr, reg = self.learning_rate, self.reg
        y = np.asarray(y, float)
        if not np.isfinite(y).all():
            raise ValueError("y holds NaN or infinity")

        for _ in range(self.n_epochs):
            order = rng.permutation(n)
            for idx in order:
                x = X[idx]
                pred = self._predict_raw(x)
                if self.task == "classification":
                    p = 1.0 / (1.0 + np.exp(-np.clip(pred, -30, 30)))
                    err = p - y[idx]
                else:
                    err = pred - y[idx]
                # the gradient of the prediction: 1 for w0, x for w, G for V
                G = x[:, None] * (self.V_.T @ x - self.V_ * x[:, None])
                step = lr / (1.0 + lr * (reg + curvature * (1.0 + x @ x + np.sum(G * G))))
                self.w0_ -= step * err
                self.w_ -= step * (err * x + reg * self.w_)
                self.V_ -= step * (err * G + reg * self.V_)
        _check_finite(self, self.w0_, self.w_, self.V_)
        return self

    def predict(self, X):
        from ..utils import check_array
        X = check_array(X)
        raw = np.array([self._predict_raw(x) for x in X])
        if self.task == "classification":
            # a model saved without ``classes_`` has the labels 0 and 1
            labels = vars(self).get("classes_", np.array([0, 1]))
            return labels[(raw > 0).astype(int)]
        return raw

    @property
    def predict_proba(self):
        """``predict_proba(X)``; only with ``task="classification"``."""
        if self.task != "classification":
            raise AttributeError("predict_proba needs task='classification'")
        return self._class_probabilities

    def _class_probabilities(self, X):
        from ..utils import check_array
        X = check_array(X)
        raw = np.array([self._predict_raw(x) for x in X])
        p = 1.0 / (1.0 + np.exp(-np.clip(raw, -30, 30)))
        return np.column_stack([1 - p, p])


class SVDpp(BaseEstimator):
    """SVD++: factorization that also uses WHICH items a user rated, not just how.

    THE EXTRA SIGNAL
    ----------------
    Plain factorization models a user only through the ratings they GAVE. But the
    mere fact that a user chose to rate a particular set of items is itself
    informative -- it reveals taste before any score is read. SVD++ adds an
    IMPLICIT-feedback term: each item carries a second vector ``y_j``, and the
    user's effective factor becomes their explicit vector plus the (normalised)
    sum of the ``y_j`` over every item they interacted with::

        p_eff(u) = P[u] + |N(u)|^{-1/2} * sum_{j in N(u)} y_j

    That ``|N(u)|^{-1/2}`` normalisation keeps prolific and sparse users on the
    same scale. Feeding the rated-item SET back into the user representation is
    what won SVD++ its edge on the Netflix Prize over plain SVD.

    The step is that of ``MatrixFactorization``, and not the constant step of
    the paper. ``J`` is 1 for each bias, ``q[i]`` for ``p[u]``, ``p_eff(u)`` for
    ``q[i]`` and ``|N(u)|^{-1/2} * q[i]`` for each ``y_j``. The same limits and
    errors apply.

    A user or an item with no rating has no factors: the prediction is the global
    mean plus the bias of the known one.

    Koren (2008).
    """

    def __init__(self, n_factors=10, learning_rate=0.01, reg=0.1, n_epochs=50,
                 random_state=None):
        self.n_factors = n_factors
        self.learning_rate = learning_rate
        self.reg = reg
        self.n_epochs = n_epochs
        self.random_state = random_state

    def fit(self, triples):
        rng = check_random_state(self.random_state)
        triples = [(int(u), int(i), float(r)) for u, i, r in triples]
        check_ids([t[:2] for t in triples])
        n_users = max(u for u, _, _ in triples) + 1
        n_items = max(i for _, i, _ in triples) + 1

        # the set of items each user interacted with -- the implicit feedback
        self.N_ = [[] for _ in range(n_users)]
        for u, i, _ in triples:
            self.N_[u].append(i)
        self.N_ = [np.array(sorted(set(items)), dtype=int) for items in self.N_]

        ratings = np.array([r for _, _, r in triples])
        if not np.isfinite(ratings).all():
            raise ValueError("a rating is NaN or infinite")
        self.global_mean_ = np.mean(ratings)
        self.P_ = rng.normal(0, 0.1, size=(n_users, self.n_factors))
        self.Q_ = rng.normal(0, 0.1, size=(n_items, self.n_factors))
        # no factor for an id with no rating: its prediction holds the known parts
        self.P_[np.setdiff1d(np.arange(n_users), [u for u, _, _ in triples])] = 0.0
        self.Q_[np.setdiff1d(np.arange(n_items), [i for _, i, _ in triples])] = 0.0
        self.Y_ = rng.normal(0, 0.1, size=(n_items, self.n_factors))
        self.user_bias_ = np.zeros(n_users)
        self.item_bias_ = np.zeros(n_items)
        self.history_ = []

        lr, reg = self.learning_rate, self.reg
        for _ in range(self.n_epochs):
            rng.shuffle(triples)
            sse = 0.0
            for u, i, r in triples:
                Nu = self.N_[u]
                sqrt_n = 1.0 / np.sqrt(len(Nu)) if len(Nu) else 0.0
                pu, qi, y = self.P_[u], self.Q_[i], self.Y_[Nu]     # pu and qi are views
                bu, bi = self.user_bias_[u], self.item_bias_[i]
                p_eff = pu + sqrt_n * y.sum(axis=0)
                err = r - (self.global_mean_ + bu + bi + p_eff @ qi)
                sse += err ** 2
                # the implicit step; |gradient for Y|^2 is |qi|^2, as for P
                step = lr / (1.0 + lr * (reg + 2.0 + p_eff @ p_eff + 2.0 * qi @ qi))
                self.user_bias_[u] = bu + step * (err - reg * bu)
                self.item_bias_[i] = bi + step * (err - reg * bi)
                # push the error back onto the implicit item vectors; qi moves last
                self.Y_[Nu] = y + step * (err * sqrt_n * qi - reg * y)
                pu += step * (err * qi - reg * pu)
                qi += step * (err * p_eff - reg * qi)
            self.history_.append(np.sqrt(sse / len(triples)))
        _check_finite(self, self.user_bias_, self.item_bias_, self.P_, self.Q_, self.Y_)
        return self

    def _p_eff(self, user):
        Nu = self.N_[user]
        sqrt_n = 1.0 / np.sqrt(len(Nu)) if len(Nu) else 0.0
        return self.P_[user] + sqrt_n * self.Y_[Nu].sum(axis=0)

    def predict(self, user, item):
        check_id(user, item)
        pred = (self.global_mean_ + self.user_bias_[user]
                + self.item_bias_[item] + self._p_eff(user) @ self.Q_[item])
        return float(pred)


__all__ = ["MatrixFactorization", "ALS", "BPR", "FactorizationMachine", "SVDpp"]
