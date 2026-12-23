"""Attention-based multiple instance learning (Ilse, Tomczak and Welling, 2018)."""
import numpy as np

from ..autograd import Tensor, functional as F, no_grad
from ..base import BaseEstimator, ClassifierMixin, check_is_fitted
from ..preprocessing import LabelEncoder
from ..utils import check_random_state
from . import init
from .layers import Linear, ReLU
from .losses import BCEWithLogitsLoss
from .module import Module, Sequential
from .optim import Adam


def _glorot_linear(in_features, out_features, rng, bias=True):
    layer = Linear(in_features, out_features, bias=bias, rng=rng)
    layer.weight.data = init.xavier_uniform((in_features, out_features), rng)
    return layer


class AttentionMILPooling(Module):
    """Weighted mean of the instances of a bag, with learned weights.

    Ilse, Tomczak and Welling (2018), "Attention-based Deep Multiple Instance
    Learning", equations 7 to 9. For the instance vectors ``h_k`` of one bag::

        z   = sum_k a_k h_k
        a_k = softmax_k( w' tanh(V h_k) )                  (equation 8)
        a_k = softmax_k( w' (tanh(V h_k) * sigm(U h_k)) )  (equation 9, gated)

    ``V``, ``U`` and ``w`` have no bias, as in the equations. The result does
    not depend on the order of the instances. Use it when a label belongs to a
    set of vectors and you do not know which vectors cause the label.

    ``forward(h, mask=None)`` takes ``h`` of shape ``(n_bags, n_instances,
    in_features)`` and returns ``(z, a)``: ``z`` is ``(n_bags, in_features)``
    and ``a`` is ``(n_bags, n_instances)``. ``mask`` is a boolean array of
    shape ``(n_bags, n_instances)``; False marks a padding instance, which
    gets the weight 0. A padding instance must hold finite numbers.

    Parameters
    ----------
    in_features : width of one instance vector.
    attention_size : number of rows of ``V`` and ``U``.
    gated : use equation 9 in place of equation 8.
    """

    def __init__(self, in_features, attention_size=128, gated=False, rng=None):
        super().__init__()
        rng = check_random_state(rng)
        self.V = _glorot_linear(in_features, attention_size, rng, bias=False)
        self.U = _glorot_linear(in_features, attention_size, rng, bias=False) if gated else None
        self.w = _glorot_linear(attention_size, 1, rng, bias=False)

    def forward(self, h, mask=None):
        h = Tensor._wrap(h)
        if h.ndim != 3 or h.shape[1] == 0:
            raise ValueError("h must be (n_bags, n_instances, in_features) with at least "
                             f"one instance, not {h.shape}")
        hidden = self.V(h).tanh()
        if self.U is not None:
            hidden = hidden * self.U(h).sigmoid()
        scores = self.w(hidden).reshape(h.shape[0], h.shape[1])
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != scores.shape or not mask.any(axis=1).all():
                raise ValueError(f"mask must be {scores.shape} with a True in each row")
            scores = Tensor.where(mask, scores, np.array(-np.inf, dtype=scores.dtype))
        weights = F.softmax(scores, axis=1)
        pooled = (weights.reshape(h.shape[0], 1, h.shape[1]) @ h).reshape(h.shape[0], h.shape[2])
        return pooled, weights


class _MILNetwork(Module):
    """Instance layers, attention pooling, then one logit for the bag."""

    def __init__(self, in_features, hidden_layer_sizes, attention_size, gated, rng):
        super().__init__()
        layers, width = [], in_features
        for size in hidden_layer_sizes:
            layers += [_glorot_linear(width, size, rng), ReLU()]
            width = size
        self.embed = Sequential(*layers)
        self.pool = AttentionMILPooling(width, attention_size, gated=gated, rng=rng)
        self.head = _glorot_linear(width, 1, rng)

    def forward(self, x, mask):
        pooled, weights = self.pool(self.embed(x), mask)
        return self.head(pooled).reshape(x.shape[0]), weights


def _check_bags(X, n_features=None):
    bags = [np.asarray(bag, dtype=float) for bag in X]
    if not bags:
        raise ValueError("X holds no bag")
    for i, bag in enumerate(bags):
        if bag.ndim != 2 or 0 in bag.shape:
            raise ValueError(f"bag {i} must be (n_instances, n_features) with at least "
                             f"one of each, not {bag.shape}")
        if n_features is None:
            n_features = bag.shape[1]
        if bag.shape[1] != n_features:
            raise ValueError(f"bag {i} has {bag.shape[1]} features, expected {n_features}")
        if not np.isfinite(bag).all():
            raise ValueError(f"bag {i} holds NaN or infinity")
    return bags


def _pad(bags):
    """``(n_bags, longest, n_features)`` with zero padding, and the mask of real rows."""
    sizes = np.array([len(bag) for bag in bags])
    mask = np.arange(sizes.max()) < sizes[:, None]
    x = np.zeros((*mask.shape, bags[0].shape[1]))
    x[mask] = np.concatenate(bags)
    return x, mask


class AttentionMILClassifier(BaseEstimator, ClassifierMixin):
    """Binary classifier for bags of instances, trained from one label per bag.

    Ilse, Tomczak and Welling (2018), "Attention-based Deep Multiple Instance
    Learning", the embedding-level model. A ReLU network maps each instance to
    a vector, ``AttentionMILPooling`` forms one vector for the bag, and one
    linear unit gives the logit of the Bernoulli probability of the bag label.
    Training minimises the negative log-likelihood of the bag labels with Adam.

    Use it when a label belongs to a set of rows, for example the frames of a
    clip, and no row has a label. ``attention_weights`` tells which rows the
    model used. The weights of one bag sum to 1, so they only rank the rows of
    that bag. They are not probabilities of a row label, and in a bag that the
    model finds negative they do not mark an event.

    ``X`` is a list of bags, each one an ``(n_instances, n_features)`` array;
    bags can differ in length. ``classes_[1]`` is the positive class. Scale the
    features first.

    Differences from the paper: the paper trains on one bag per step and stops
    on validation data; this class trains on batches padded to one length and
    stops when the training loss stops improving. The layer sizes, the learning
    rate and the number of epochs have other defaults.

    Parameters
    ----------
    hidden_layer_sizes : widths of the instance layers; ``()`` pools the input.
    attention_size : number of rows of ``V`` and ``U``.
    gated : gated attention (equation 9).
    learning_rate : Adam step size.
    alpha : weight decay.
    batch_size : bags per step.
    max_iter : largest number of epochs.
    tol, n_iter_no_change : stop after ``n_iter_no_change`` epochs in a row
        that do not lower the best loss by more than ``tol``.
    random_state : seed for the initial weights and the order of the bags.

    Attributes
    ----------
    classes_, n_features_in_, loss_curve_, n_iter_
    weights_ : the arrays of the network by name: ``embed.layers.<i>``,
        ``pool.V``, ``pool.U`` (gated), ``pool.w`` and ``head``.
    """

    _estimator_tags = {"input": "bags", "binary_only": True}

    def __init__(self, hidden_layer_sizes=(64,), attention_size=32, gated=False,
                 learning_rate=1e-3, alpha=1e-4, batch_size=16, max_iter=100, tol=1e-4,
                 n_iter_no_change=10, random_state=None):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.attention_size = attention_size
        self.gated = gated
        self.learning_rate = learning_rate
        self.alpha = alpha
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.tol = tol
        self.n_iter_no_change = n_iter_no_change
        self.random_state = random_state

    def fit(self, X, y):
        bags = _check_bags(X)
        y = np.asarray(y)
        if y.shape != (len(bags),):
            raise ValueError(f"y must hold one label for each of the {len(bags)} bags, "
                             f"not {y.shape}")
        if y.dtype.kind == "f" and not np.isfinite(y).all():
            raise ValueError("y holds NaN or infinity")
        if self.batch_size < 1 or self.max_iter < 1:
            raise ValueError("batch_size and max_iter must be 1 or more")
        encoder = LabelEncoder().fit(y)
        if len(encoder.classes_) != 2:
            raise ValueError(f"y must hold 2 classes, not {len(encoder.classes_)}")
        self.classes_ = encoder.classes_
        target = encoder.transform(y).astype(float)
        self.n_features_in_ = bags[0].shape[1]

        rng = check_random_state(self.random_state)
        # the arguments that rebuild the network from weights_
        self._shape = (self.n_features_in_, tuple(self.hidden_layer_sizes),
                       self.attention_size, self.gated)
        network = _MILNetwork(*self._shape, rng)
        optimizer = Adam(network.parameters(), lr=self.learning_rate,
                         weight_decay=self.alpha)
        loss_fn = BCEWithLogitsLoss()
        self.loss_curve_ = []
        best, stall = np.inf, 0
        for _ in range(self.max_iter):
            order = rng.permutation(len(bags))
            total = 0.0
            for start in range(0, len(bags), self.batch_size):
                batch = order[start:start + self.batch_size]
                x, mask = _pad([bags[i] for i in batch])
                optimizer.zero_grad()
                logits, _ = network(Tensor(x), mask)
                loss = loss_fn(logits, target[batch])
                loss.backward()
                optimizer.step()
                total += loss.item() * len(batch)
            self.loss_curve_.append(total / len(bags))
            if self.loss_curve_[-1] < best - self.tol:
                best, stall = self.loss_curve_[-1], 0
            else:
                stall += 1
                if stall >= self.n_iter_no_change:
                    break
        self.n_iter_ = len(self.loss_curve_)
        self.weights_ = network.state_dict()
        return self

    def _forward(self, X):
        """The logit of each bag and the attention weights of its instances."""
        check_is_fitted(self, "weights_")
        bags = _check_bags(X, self.n_features_in_)
        network = _MILNetwork(*self._shape, rng=0)
        network.load_state_dict(self.weights_)
        logits, weights = [], []
        with no_grad():
            for bag in bags:
                logit, a = network(Tensor(bag[None]), None)
                logits.append(logit.data[0])
                weights.append(a.data[0])
        return np.array(logits), weights

    def decision_function(self, X):
        """The logit of ``classes_[1]`` for each bag."""
        return self._forward(X)[0]

    def predict_proba(self, X):
        logits = self.decision_function(X)
        positive = np.exp(-np.logaddexp(0.0, -logits))
        return np.column_stack([1.0 - positive, positive])

    def predict(self, X):
        positive = self.decision_function(X) > 0
        return self.classes_[positive.astype(int)]

    def attention_weights(self, X):
        """One array for each bag: the weight of each instance, with sum 1."""
        return self._forward(X)[1]


__all__ = ["AttentionMILPooling", "AttentionMILClassifier"]
