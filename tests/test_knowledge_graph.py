"""Knowledge-graph embeddings: scores in closed form and rules they can hold."""
import numpy as np
import pytest

from nupyml.autograd import Tensor, gradcheck
from nupyml.embed import RESCAL, ComplEx, DistMult, RotatE, TransE

MODELS = [TransE, DistMult, ComplEx, RotatE, RESCAL]


def closed_form(model, h, r, t):
    k = model.n_components
    z = lambda x: x[:k] + 1j * x[k:]
    if isinstance(model, TransE):
        return -np.abs(h + r - t).sum()
    if isinstance(model, DistMult):
        return np.sum(h * r * t)
    if isinstance(model, ComplEx):
        return np.real(np.sum(z(h) * z(r) * np.conj(z(t))))
    if isinstance(model, RotatE):
        return model.margin - np.abs(z(h) * np.exp(1j * r) - z(t)).sum()
    return h @ r @ t


def fitted(cls, **kwargs):
    triples = np.array([[0, 0, 1], [1, 1, 2], [2, 0, 3]])
    return cls(n_components=4, n_epochs=1, random_state=0, **kwargs).fit(triples)


@pytest.mark.parametrize("cls", MODELS)
def test_score_matches_the_closed_form(cls):
    model = fitted(cls)
    triples = np.array([[0, 0, 1], [3, 1, 0], [2, 0, 2]])
    E, R = model.entity_embeddings_, model.relation_embeddings_
    expected = [closed_form(model, E[h], R[r], E[t]) for h, r, t in triples]
    np.testing.assert_allclose(model.score_triples(triples), expected, atol=1e-5)


@pytest.mark.parametrize("cls", MODELS)
def test_score_gradient(cls):
    model = fitted(cls)
    rng = np.random.RandomState(1)
    E, R = model.entity_embeddings_, model.relation_embeddings_
    tensors = [Tensor(a, requires_grad=True) for a in
               (E[:3], R[rng.randint(2, size=3)], E[1:4])]
    assert gradcheck(model._score, tensors, rtol=1e-3, atol=1e-5)


def test_transe_euclidean_norm():
    model = fitted(TransE, norm=2)
    E, R = model.entity_embeddings_, model.relation_embeddings_
    expected = -np.linalg.norm(E[0] + R[0] - E[1])
    assert model.score_triples([[0, 0, 1]])[0] == pytest.approx(expected, abs=1e-5)
    np.testing.assert_allclose(np.linalg.norm(E, axis=1), 1)
    with pytest.raises(ValueError):
        fitted(TransE, norm=3)


def graph():
    """8 entities on a line. Relation 0 goes to the next entity, 1 goes two on
    (0 twice), 2 goes back (the inverse of 0). No relation is symmetric."""
    i = np.arange(8)
    return np.concatenate([np.column_stack([i[:-1], np.full(7, 0), i[1:]]),
                           np.column_stack([i[:-2], np.full(6, 1), i[2:]]),
                           np.column_stack([i[1:], np.full(7, 2), i[:-1]])])


SETTINGS = {TransE: dict(n_epochs=300, norm=2, learning_rate=0.02),
            DistMult: dict(n_epochs=200),
            ComplEx: dict(n_epochs=200, weight_decay=1e-3),
            RotatE: dict(n_epochs=300, margin=3.0),
            RESCAL: dict(n_epochs=200, weight_decay=1e-3)}


@pytest.mark.parametrize("cls", [TransE, ComplEx, RotatE, RESCAL])
def test_models_that_hold_direction_learn_the_rules(cls):
    T = graph()
    model = cls(n_components=8, n_negative=8, batch_size=8, random_state=0,
                **SETTINGS[cls]).fit(T)
    result = model.evaluate(T)
    # entities on the unit sphere cannot be exactly on a line, so TransE ranks less sharply
    assert result["mrr"] > (0.6 if cls is TransE else 0.95) and result["hits@3"] >= 0.95
    assert model.loss_curve_[-1] < model.loss_curve_[0]
    reverse = T[:7][:, [2, 1, 0]]
    assert np.all(model.score_triples(T[:7]) > model.score_triples(reverse))


def test_distmult_entities_stay_at_unit_norm():
    model = DistMult(n_components=8, n_epochs=5, batch_size=8, random_state=0).fit(graph())
    np.testing.assert_allclose(np.linalg.norm(model.entity_embeddings_, axis=1), 1)


def test_distmult_cannot_hold_direction():
    T = graph()
    model = DistMult(n_components=8, n_epochs=50, batch_size=8, random_state=0).fit(T)
    np.testing.assert_allclose(model.score_triples(T), model.score_triples(T[:, [2, 1, 0]]),
                               atol=1e-6)


def test_complex_and_rotate_can_be_symmetric_where_transe_cannot():
    pairs = np.array([[2 * i, 0, 2 * i + 1] for i in range(6)])
    T = np.vstack([pairs, pairs[:, [2, 1, 0]]])
    for cls in (ComplEx, RotatE, DistMult):
        model = cls(n_components=8, n_epochs=200, batch_size=4, random_state=0,
                    **({"weight_decay": 1e-3} if cls is not RotatE else {})).fit(T)
        assert model.evaluate(T)["hits@1"] > 0.9, cls.__name__
    # h + r = t and t + r = h need r = 0, so TransE cannot rank both directions first
    transe = TransE(n_components=8, n_epochs=200, batch_size=4, random_state=0).fit(T)
    assert transe.evaluate(T)["hits@1"] < 0.9


def test_filtered_ranks_by_hand():
    model = DistMult(n_components=1, n_epochs=0).fit([[0, 0, 1]], n_entities=4)
    model.entity_embeddings_ = np.array([[1.0], [2.0], [3.0], [2.0]])
    model.relation_embeddings_ = np.array([[1.0]])
    # tail of (0, 0, 1): scores 1 2 3 2 -> entity 2 above, entity 3 ties
    # head of (0, 0, 1): scores 2 4 6 4 -> 1, 2 and 3 above
    assert model.ranks([[0, 0, 1]]).tolist() == [[2.5, 4.0]]
    # another true tail and another true head leave the ranking
    assert model.ranks([[0, 0, 1]], known=[[0, 0, 2], [2, 0, 1]]).tolist() == [[1.5, 3.0]]
    result = model.evaluate([[0, 0, 1]])
    assert result["mrr"] == pytest.approx((1 / 2.5 + 1 / 4) / 2)
    assert result["hits@3"] == 0.5 and result["hits@10"] == 1


def test_negative_samples_change_one_end(monkeypatch):
    model = fitted(DistMult, n_negative=50)
    seen = []
    score = DistMult._score
    ids = Tensor(np.arange(4.0)[:, None])
    monkeypatch.setattr(DistMult, "_score",
                        lambda self, h, r, t: seen.append((h.data, t.data)) or score(self, h, r, t))
    batch = np.array([[0, 0, 1]])
    model._batch_loss(ids, ids, batch, np.random.RandomState(0))
    head, tail = (a[..., 0] for a in seen[1])
    assert np.all((head == 0) | (tail == 1))
    assert set(head.ravel()) == set(tail.ravel()) == {0, 1, 2, 3}


@pytest.mark.parametrize("cls", MODELS)
def test_save_and_load(cls, tmp_path):
    import nupyml
    model = fitted(cls)
    nupyml.save(model, tmp_path / "model.npz")
    loaded = nupyml.load(tmp_path / "model.npz")
    triples = [[0, 0, 1], [3, 1, 0]]
    np.testing.assert_array_equal(loaded.score_triples(triples), model.score_triples(triples))
    assert loaded.ranks(triples).tolist() == model.ranks(triples).tolist()


def test_seed_and_bad_input():
    T = graph()
    a, b = (ComplEx(n_components=3, n_epochs=2, random_state=5).fit(T) for _ in range(2))
    np.testing.assert_array_equal(a.entity_embeddings_, b.entity_embeddings_)
    for bad in ([[0, 0]], [[0.5, 0, 1]], [[-1, 0, 1]], np.empty((0, 3), int)):
        with pytest.raises(ValueError):
            TransE().fit(bad)
    with pytest.raises(ValueError):
        a.score_triples([[8, 0, 0]])
    with pytest.raises(ValueError):
        TransE(loss="squared").fit(T)


@pytest.mark.parametrize("cls", MODELS)
def test_clone_and_params(cls):
    from nupyml.base import clone
    model = cls(n_components=3, margin=2.0)
    assert clone(model).get_params() == model.get_params()
    assert model.get_params()["margin"] == 2.0


def test_a_nan_model_ranks_last():
    """One triple and 50 entities: each of the 49 others is above the answer."""
    triples = np.array([[0, 0, 1]])
    model = DistMult(n_components=4, n_epochs=1, random_state=0).fit(triples, n_entities=50)
    model.entity_embeddings_[:] = np.nan
    assert model.evaluate(triples) == {"mrr": pytest.approx(1 / 50), "hits@1": 0.0,
                                       "hits@3": 0.0, "hits@10": 0.0}


def test_batch_size_is_an_upper_limit(monkeypatch):
    sizes = []
    original = TransE._batch_loss
    monkeypatch.setattr(TransE, "_batch_loss", lambda self, e, r, batch, rng: (
        sizes.append(len(batch)), original(self, e, r, batch, rng))[1])
    triples = np.c_[np.arange(255) % 30, np.zeros(255, int), np.arange(255) % 29]
    TransE(n_epochs=1, random_state=0).fit(triples)
    assert sorted(sizes) == [127, 128]


def test_weight_decay_shrinks_the_relations():
    triples = np.array([[i, 0, i + 1] for i in range(10)])
    plain, decayed = (np.linalg.norm(DistMult(n_components=8, n_epochs=30, weight_decay=w,
                                              random_state=0).fit(triples).relation_embeddings_)
                      for w in (0.0, 1.0))
    assert decayed < 0.5 * plain
