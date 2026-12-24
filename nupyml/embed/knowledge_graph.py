"""Knowledge-graph embeddings: score a triple (head, relation, tail).

A knowledge graph is a set of true triples. Each entity and relation gets a
vector, and a score function says how plausible a triple is. Training scores
true triples above corrupted ones, in which the head or the tail is replaced by
a random entity. Ranking all entities as the missing end of a test triple then
predicts links.

The models differ only in the score, which decides what rules they can hold.
DistMult scores ``(h, r, t)`` and ``(t, r, h)`` equally; TransE cannot hold a
symmetric relation; ComplEx, RotatE and RESCAL can hold both directions.
"""
import numpy as np

from ..autograd import Tensor, no_grad
from ..base import BaseEstimator, check_is_fitted
from ..nn import Adam
from ..utils import check_random_state


class _KnowledgeGraphEmbedding(BaseEstimator):
    """The shared loop: negative sampling, Adam and filtered ranking.

    ``fit(triples)`` takes an integer array of ``(head, relation, tail)`` rows.
    """

    _estimator_tags = {"input": "triples"}

    def __init__(self, n_components=50, n_epochs=100, learning_rate=0.05, n_negative=5,
                 batch_size=128, loss="margin", margin=1.0, weight_decay=0.0,
                 random_state=None):
        self.n_components = n_components
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.n_negative = n_negative
        self.batch_size = batch_size
        self.loss = loss
        self.margin = margin
        self.weight_decay = weight_decay
        self.random_state = random_state

    def _initial(self, n_entities, n_relations, rng):
        k = self.n_components
        return (rng.normal(0, 1 / np.sqrt(k), (n_entities, k)),
                rng.normal(0, 1 / np.sqrt(k), (n_relations, k)))

    def _constrain(self, entities):
        pass

    def fit(self, triples, y=None, n_entities=None, n_relations=None):
        """Learn from ``triples``; give the counts to hold entities with no triple."""
        T = _triples(triples)
        if self.loss not in ("margin", "logistic"):
            raise ValueError("loss must be 'margin' or 'logistic'")
        rng = check_random_state(self.random_state)
        self.n_entities_ = int(max(T[:, 0].max(), T[:, 2].max()) + 1 if n_entities is None
                               else n_entities)
        self.n_relations_ = int(T[:, 1].max() + 1 if n_relations is None else n_relations)
        _check_range(T, self.n_entities_, self.n_relations_)
        entities, relations = (Tensor(a, requires_grad=True) for a in
                               self._initial(self.n_entities_, self.n_relations_, rng))
        optimizer = Adam([entities, relations], lr=self.learning_rate,
                         weight_decay=self.weight_decay)
        self.train_triples_ = T
        self.loss_curve_ = []
        for _ in range(self.n_epochs):
            total = 0.0
            for batch in np.array_split(T[rng.permutation(len(T))],
                                        -(-len(T) // self.batch_size)):
                self._constrain(entities.data)
                optimizer.zero_grad()
                loss = self._batch_loss(entities, relations, batch, rng)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(batch)
            self.loss_curve_.append(total / len(T))
        self._constrain(entities.data)
        self.entity_embeddings_ = entities.data
        self.relation_embeddings_ = relations.data
        return self

    def _batch_loss(self, entities, relations, batch, rng):
        negatives = np.repeat(batch[:, None], self.n_negative, axis=1)
        end = 2 * rng.randint(2, size=negatives.shape[:2])     # column 0 or 2
        entity = rng.randint(self.n_entities_, size=negatives.shape[:2])
        np.put_along_axis(negatives, end[..., None], entity[..., None], axis=2)

        def score(t):
            return self._score(entities[t[..., 0]], relations[t[..., 1]], entities[t[..., 2]])

        positive, negative = score(batch[:, None]), score(negatives)
        if self.loss == "margin":
            return (negative - positive + self.margin).relu().mean()
        # log(1 + exp(-positive)) and log(1 + exp(negative)), with no overflow
        return _softplus(-positive).mean() + _softplus(negative).mean()

    def score_triples(self, triples):
        """The score of each row; higher means more plausible."""
        check_is_fitted(self, "entity_embeddings_")
        T = _triples(triples)
        _check_range(T, self.n_entities_, self.n_relations_)
        with no_grad():
            E, R = self.entity_embeddings_, self.relation_embeddings_
            return self._score(Tensor(E[T[:, 0]]), Tensor(R[T[:, 1]]), Tensor(E[T[:, 2]])).data

    def ranks(self, triples, known=None):
        """Filtered ranks of the true tail and the true head of each triple.

        Each entity is put in place of one end. Other true triples (those of
        ``fit`` and ``known``) are left out of the ranking. A tie counts half,
        so equal scores for all entities give the middle rank. Returns an array
        ``(n_triples, 2)``, the tail rank first.
        """
        check_is_fitted(self, "entity_embeddings_")
        T = _triples(triples)
        _check_range(T, self.n_entities_, self.n_relations_)
        true = {tuple(row) for row in np.vstack(
            [T, self.train_triples_] + ([] if known is None else [_triples(known)])).tolist()}
        E, R = self.entity_embeddings_, self.relation_embeddings_
        ranks = np.empty((len(T), 2))
        for i, (h, r, t) in enumerate(T.tolist()):
            relation = Tensor(R[r][None])
            with no_grad():
                sides = (self._score(Tensor(E[h][None]), relation, Tensor(E)).data,
                         self._score(Tensor(E), relation, Tensor(E[t][None])).data)
            others = ([(h, r, e) for e in range(self.n_entities_)],
                      [(e, r, t) for e in range(self.n_entities_)])
            for side, (scores, candidates, answer) in enumerate(zip(sides, others, (t, h))):
                keep = np.array([c not in true for c in candidates])
                below = np.sum(scores[keep] < scores[answer])
                ties = np.sum(scores[keep] == scores[answer])
                # counted from below, so a NaN score takes the last rank
                ranks[i, side] = 1 + keep.sum() - below - ties / 2
        return ranks

    def evaluate(self, triples, known=None):
        """Mean reciprocal rank and hits at 1, 3 and 10 over heads and tails."""
        ranks = self.ranks(triples, known).ravel()
        return {"mrr": float(np.mean(1 / ranks)),
                **{f"hits@{k}": float(np.mean(ranks <= k)) for k in (1, 3, 10)}}


def _triples(triples):
    T = np.asarray(triples)
    if T.ndim != 2 or T.shape[1] != 3 or not len(T):
        raise ValueError("triples must be an (n, 3) array with n >= 1")
    if not np.issubdtype(T.dtype, np.integer) or T.min() < 0:
        raise ValueError("triples must hold non-negative integer ids")
    return T.astype(np.int64)


def _check_range(T, n_entities, n_relations):
    if max(T[:, 0].max(), T[:, 2].max()) >= n_entities or T[:, 1].max() >= n_relations:
        raise ValueError("a triple names an unknown entity or relation")


def _softplus(x):
    return x.relu() + ((-x.abs()).exp() + 1.0).log()


class TransE(_KnowledgeGraphEmbedding):
    """A relation is a translation: the score is ``-|h + r - t|``.

    Entities stay on the unit sphere. ``norm`` is 1 or 2. It is small and good
    for hierarchies and one-to-one relations; it cannot hold a symmetric or a
    one-to-many relation exactly.

    Bordes, A., Usunier, N., Garcia-Duran, A., Weston, J. and Yakhnenko, O.
    (2013), "Translating embeddings for modeling multi-relational data". This
    class uses Adam, and ``n_negative`` corrupted triples for each true one.
    """

    def __init__(self, n_components=50, n_epochs=100, learning_rate=0.05, n_negative=5,
                 batch_size=128, loss="margin", margin=1.0, weight_decay=0.0,
                 norm=1, random_state=None):
        super().__init__(n_components, n_epochs, learning_rate, n_negative, batch_size,
                         loss, margin, weight_decay, random_state)
        self.norm = norm

    def _initial(self, n_entities, n_relations, rng):
        bound = 6 / np.sqrt(self.n_components)
        entities, relations = (rng.uniform(-bound, bound, (n, self.n_components))
                               for n in (n_entities, n_relations))
        return entities, relations / np.linalg.norm(relations, axis=1, keepdims=True)

    def _constrain(self, entities):
        entities /= np.maximum(np.linalg.norm(entities, axis=1, keepdims=True), 1e-12)

    def _score(self, h, r, t):
        difference = h + r - t
        if self.norm == 1:
            return -difference.abs().sum(axis=-1)
        if self.norm != 2:
            raise ValueError("norm must be 1 or 2")
        return -(((difference * difference).sum(axis=-1) + 1e-12) ** 0.5)


class DistMult(_KnowledgeGraphEmbedding):
    """The score is ``sum(h * r * t)``: a diagonal bilinear form.

    It is cheap and strong for symmetric relations, and cannot tell the
    direction of a relation.

    Yang, B., Yih, W., He, X., Gao, J. and Deng, L. (2015), "Embedding entities
    and relations for learning and inference in knowledge bases". Entities stay
    at unit norm, as in the paper; the paper trains with AdaGrad and puts the L2
    penalty on relations only, where ``weight_decay`` here acts on both.
    """

    def _constrain(self, entities):
        entities /= np.maximum(np.linalg.norm(entities, axis=1, keepdims=True), 1e-12)

    def _score(self, h, r, t):
        return (h * r * t).sum(axis=-1)


class ComplEx(_KnowledgeGraphEmbedding):
    """DistMult with complex vectors: ``Re(sum(h * r * conj(t)))``.

    The conjugate makes the score depend on the direction, so symmetric and
    antisymmetric relations both fit. Each embedding row holds the
    ``n_components`` real parts, then the imaginary parts.

    Trouillon, T., Welbl, J., Riedel, S., Gaussier, E. and Bouchard, G. (2016),
    "Complex embeddings for simple link prediction". The paper trains with
    AdaGrad; this class uses Adam.
    """

    def __init__(self, n_components=50, n_epochs=100, learning_rate=0.05, n_negative=5,
                 batch_size=128, loss="logistic", margin=1.0, weight_decay=0.0,
                 random_state=None):
        super().__init__(n_components, n_epochs, learning_rate, n_negative, batch_size,
                         loss, margin, weight_decay, random_state)

    def _initial(self, n_entities, n_relations, rng):
        k = self.n_components
        return (rng.normal(0, 1 / np.sqrt(k), (n_entities, 2 * k)),
                rng.normal(0, 1 / np.sqrt(k), (n_relations, 2 * k)))

    def _score(self, h, r, t):
        k = self.n_components
        a, b = h[..., :k], h[..., k:]
        c, d = r[..., :k], r[..., k:]
        e, f = t[..., :k], t[..., k:]
        return ((a * c - b * d) * e + (a * d + b * c) * f).sum(axis=-1)


def _cos(x):
    def backward(g):
        x._accumulate(-g * np.sin(x.data))
    return Tensor._make(np.cos(x.data), (x,), backward, "cos")


def _sin(x):
    def backward(g):
        x._accumulate(g * np.cos(x.data))
    return Tensor._make(np.sin(x.data), (x,), backward, "sin")


class RotatE(_KnowledgeGraphEmbedding):
    """A relation is a rotation in the complex plane: ``-sum |h * e^(i r) - t|``.

    With the default logistic loss the score is ``margin - sum |...|``; with the
    margin loss it is ``-sum |...|``.

    It holds symmetry, antisymmetry, inversion and composition of relations.
    Entity rows hold real parts, then imaginary parts; relation rows hold one
    angle per component.

    Sun, Z., Deng, Z.-H., Nie, J.-Y. and Tang, J. (2019), "RotatE: knowledge
    graph embedding by relational rotation in complex space". This class uses
    uniform negatives, not the self-adversarial sampling of the paper.
    """

    def __init__(self, n_components=50, n_epochs=100, learning_rate=0.05, n_negative=5,
                 batch_size=128, loss="logistic", margin=6.0, weight_decay=0.0,
                 random_state=None):
        super().__init__(n_components, n_epochs, learning_rate, n_negative, batch_size,
                         loss, margin, weight_decay, random_state)

    def _initial(self, n_entities, n_relations, rng):
        k = self.n_components
        return (rng.normal(0, 1 / np.sqrt(k), (n_entities, 2 * k)),
                rng.uniform(-np.pi, np.pi, (n_relations, k)))

    def _score(self, h, r, t):
        k = self.n_components
        a, b = h[..., :k], h[..., k:]
        c, s = _cos(r), _sin(r)
        real = a * c - b * s - t[..., :k]
        imaginary = a * s + b * c - t[..., k:]
        distance = ((real * real + imaginary * imaginary + 1e-12) ** 0.5).sum(axis=-1)
        # the logistic loss needs both signs, so the margin of the paper is the offset
        return (self.margin if self.loss == "logistic" else 0.0) - distance


class RESCAL(_KnowledgeGraphEmbedding):
    """The score is ``h.T @ M_r @ t`` with one full matrix per relation.

    The most expressive of these models and the one with the most parameters,
    ``n_components**2`` for each relation.

    Nickel, M., Tresp, V. and Kriegel, H.-P. (2011), "A three-way model for
    collective learning on multi-relational data". The paper fits a squared
    error by alternating least squares; this class trains on negative samples.
    """

    def _initial(self, n_entities, n_relations, rng):
        k = self.n_components
        return (rng.normal(0, 1 / np.sqrt(k), (n_entities, k)),
                rng.normal(0, 1 / np.sqrt(k), (n_relations, k, k)))

    def _score(self, h, r, t):
        projected = (r @ t.reshape(*t.shape, 1))
        return (h * projected.reshape(*projected.shape[:-1])).sum(axis=-1)


__all__ = ["TransE", "DistMult", "ComplEx", "RotatE", "RESCAL"]
