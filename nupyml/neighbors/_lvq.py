"""Learning vector quantisation: a few labelled prototypes stand for each class."""
import numpy as np
import scipy.optimize
from scipy.spatial.distance import cdist

from ..base import BaseEstimator, ClassifierMixin, check_is_fitted
from ..utils import check_X_y, check_array, check_random_state, sigmoid


class _PrototypeClassifier(BaseEstimator, ClassifierMixin):
    def _start(self, X, y):
        """Set the classes and the first prototypes; return the class of each sample."""
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError(f"{type(self).__name__} needs at least two classes")
        rng = check_random_state(self.random_state)
        prototypes, labels = [], []
        for c in range(len(self.classes_)):
            members = X[y_idx == c]
            count = min(self.prototypes_per_class, len(members))
            if count == 1:
                prototypes.append(members.mean(axis=0, keepdims=True))
            else:
                prototypes.append(members[rng.choice(len(members), count, replace=False)])
            labels += [c] * count
        self.prototypes_ = np.vstack(prototypes)
        self._labels = np.array(labels)
        self.prototype_labels_ = self.classes_[self._labels]
        return y_idx

    def predict(self, X):
        check_is_fitted(self, "prototypes_")
        distance = cdist(check_array(X), self.prototypes_, "sqeuclidean")
        return self.prototype_labels_[distance.argmin(axis=1)]


class LVQClassifier(_PrototypeClassifier):
    """Kohonen's learning vector quantisation (LVQ1, LVQ2.1, LVQ3).

    Kohonen (1990), "The self-organizing map", and the LVQ_PAK program of its
    authors. Each class has a few prototypes, and a new sample gets the class of
    the nearest one. The model is small and fast to apply. One sample at a time:

    * ``variant="lvq1"``: the nearest prototype moves towards the sample when
      their classes agree, and away when they do not.
    * ``"lvq2.1"``: the two nearest prototypes move when one has the right class,
      one does not, and the sample lies in a window around the middle plane
      (``window`` is its relative width).
    * ``"lvq3"``: as LVQ2.1, and when both have the right class they move towards
      the sample by ``epsilon`` times the step. As in LVQ_PAK the window applies
      only to the first case.

    LVQ2.1 and LVQ3 refine a good start: ``fit`` runs ``init_iter`` passes of
    LVQ1 first, as the authors advise. The step falls linearly from
    ``learning_rate`` to 0 in each of the two stages. LVQ2.1 moves the prototypes
    further from the data the longer it runs, and accuracy then falls: keep
    ``max_iter`` small, or use LVQ3, the stable form. One prototype for a class
    starts at the class mean, more start at random samples of the class. Scale
    the features first.
    """

    def __init__(self, variant="lvq1", prototypes_per_class=1, learning_rate=0.05,
                 max_iter=30, window=0.3, epsilon=0.1, init_iter=10, shuffle=True,
                 random_state=None):
        self.variant = variant
        self.prototypes_per_class = prototypes_per_class
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.window = window
        self.epsilon = epsilon
        self.init_iter = init_iter
        self.shuffle = shuffle
        self.random_state = random_state

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        if self.variant not in ("lvq1", "lvq2.1", "lvq3"):
            raise ValueError(f"variant must be 'lvq1', 'lvq2.1' or 'lvq3', not {self.variant!r}")
        y_idx = self._start(X, y)
        rng = check_random_state(self.random_state)
        if self.variant == "lvq1":
            self._train(X, y_idx, self._lvq1, self.max_iter, rng)
        else:
            self._train(X, y_idx, self._lvq1, self.init_iter, rng)
            self._train(X, y_idx, self._window_rule, self.max_iter, rng)
        return self

    def _train(self, X, y_idx, update, epochs, rng):
        n = len(X)
        for epoch in range(epochs):
            order = rng.permutation(n) if self.shuffle else np.arange(n)
            for step, i in enumerate(order, start=epoch * n):
                rate = self.learning_rate * (1.0 - step / (epochs * n))
                diff = X[i] - self.prototypes_
                update(diff, (diff ** 2).sum(axis=1), y_idx[i], rate)

    def _lvq1(self, diff, squared, label, rate):
        m = squared.argmin()
        sign = 1.0 if self._labels[m] == label else -1.0
        self.prototypes_[m] += sign * rate * diff[m]

    def _window_rule(self, diff, squared, label, rate):
        pair = np.argsort(squared, kind="stable")[:2]
        right = self._labels[pair] == label
        if right[0] != right[1]:
            near, far = np.sqrt(squared[pair])
            if far == 0 or near / far > (1 - self.window) / (1 + self.window):
                sign = np.where(right, 1.0, -1.0)
                self.prototypes_[pair] += rate * sign[:, None] * diff[pair]
        elif right[0] and self.variant == "lvq3":
            self.prototypes_[pair] += self.epsilon * rate * diff[pair]


class GLVQClassifier(_PrototypeClassifier):
    """Generalised learning vector quantisation (Sato and Yamada, 1996).

    "Generalized Learning Vector Quantization". LVQ with a cost function. For
    each sample, ``mu = (d1 - d2) / (d1 + d2)``, where ``d1`` is the squared
    distance to the nearest prototype of its class and ``d2`` to the nearest of
    another class. ``mu`` is negative when the sample is classified right. The
    prototypes minimise the mean of ``sigmoid(beta * mu)``, a smooth count of
    the errors. The paper takes one gradient step for each sample and makes the
    sigmoid steeper as training goes on; this keeps ``beta`` fixed and
    minimises the cost over all samples with L-BFGS. Scale the features first.
    """

    def __init__(self, prototypes_per_class=1, beta=2.0, max_iter=200,
                 random_state=None):
        self.prototypes_per_class = prototypes_per_class
        self.beta = beta
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        y_idx = self._start(X, y)
        same = y_idx[:, None] == self._labels[None, :]
        rows = np.arange(len(X))
        shape = self.prototypes_.shape

        def cost_grad(theta):
            W = theta.reshape(shape)
            distance = cdist(X, W, "sqeuclidean")
            right = np.where(same, distance, np.inf).argmin(axis=1)
            wrong = np.where(same, np.inf, distance).argmin(axis=1)
            d1, d2 = distance[rows, right], distance[rows, wrong]
            total = np.where(d1 + d2 > 0, d1 + d2, 1.0)
            loss = sigmoid(self.beta * (d1 - d2) / total)
            slope = self.beta * loss * (1 - loss) / len(X)
            G = np.zeros_like(distance)          # d cost / d distance
            G[rows, right] = slope * 2 * d2 / total ** 2
            G[rows, wrong] = -slope * 2 * d1 / total ** 2
            grad = -2 * (G.T @ X - G.sum(axis=0)[:, None] * W)
            return loss.mean(), grad.ravel()

        res = scipy.optimize.minimize(cost_grad, self.prototypes_.ravel(), jac=True,
                                      method="L-BFGS-B",
                                      options={"maxiter": self.max_iter,
                                               "ftol": 1e-12, "gtol": 1e-7})
        self.prototypes_ = res.x.reshape(shape)
        self.cost_ = float(res.fun)
        self.n_iter_ = res.nit
        return self
