"""Ids with no data: the result for them does not use a random start value."""
import numpy as np
import pytest

from nupyml.embed import Item2Vec
from nupyml.recommend import (ALS, BPR, GRU4Rec, SLIM, CoClusteringCF, DeepFM,
                              FactorizationMachine, ItemBasedCF, MatrixFactorization,
                              NeuralCF, SlopeOne, SVDpp, UserBasedCF)

# user 1 and item 1 have no rating
RATINGS = [(0, 0, 5.0), (2, 0, 2.0), (2, 2, 2.0), (0, 2, 4.0), (3, 0, 1.0)]
PAIRS = [(u, i) for u, i, _ in RATINGS]
SEEDS = (0, 1, 2)


@pytest.mark.parametrize("seed", SEEDS)
def test_als_predicts_0_for_an_id_with_no_rating(seed):
    model = ALS(random_state=seed).fit(RATINGS)
    assert [model.predict(1, 0), model.predict(0, 1), model.predict(1, 1)] == [0.0] * 3


def test_bpr_scores_0_and_keeps_one_order_for_a_user_with_no_interaction():
    models = [BPR(random_state=s).fit(PAIRS) for s in SEEDS]
    for model in models:
        assert [model.score(1, i) for i in range(3)] == [0.0] * 3
        assert np.array_equal(model.recommend(1), models[0].recommend(1))


@pytest.mark.parametrize("seed", SEEDS)
def test_bpr_puts_an_item_with_no_interaction_below_the_chosen_items(seed):
    # item 1 is only ever a negative
    model = BPR(random_state=seed).fit(PAIRS)
    for u, i in PAIRS:
        assert model.score(u, 1) < model.score(u, i)


@pytest.mark.parametrize("seed", SEEDS)
def test_bpr_scores_0_for_an_item_that_is_never_drawn(seed):
    # 6 pairs and 1 epoch draw at most 6 negatives of the 997 empty items
    model = BPR(n_epochs=1, random_state=seed).fit([*PAIRS, (0, 999)])
    empty = np.setdiff1d(np.arange(1000), [0, 2, 999])
    assert sum(model.score(0, i) != 0.0 for i in empty) <= 6


@pytest.mark.parametrize("cls", [NeuralCF, DeepFM])
@pytest.mark.parametrize("seed", SEEDS)
def test_neural_models_use_the_known_average_for_an_id_with_no_rating(cls, seed):
    model = cls(epochs=3, random_state=seed).fit(RATINGS)
    for none in (1, 9):             # in the range of the fit, and out of it
        assert model.predict(none, 0) == pytest.approx(8.0 / 3)   # ratings of item 0
        assert model.predict(0, none) == 4.5                      # ratings of user 0
        assert model.predict(none, none) == pytest.approx(2.8)
    assert model.predict(0, 0) != 4.5


@pytest.mark.parametrize("cls", [NeuralCF, DeepFM])
def test_neural_models_take_the_ids_of_a_float_array(cls):
    data = np.array(RATINGS)
    model = cls(epochs=3, random_state=0).fit(data)
    for u, i, _ in data:
        assert model.predict(u, i) == model.predict(int(u), int(i))


@pytest.mark.parametrize("cls", [NeuralCF, DeepFM])
def test_neural_models_saved_without_averages_predict_the_mean_out_of_range(cls):
    model = cls(epochs=3, random_state=0).fit(RATINGS)
    known = model.predict(0, 0)
    del model.user_avg_, model.item_avg_
    assert model.predict(0, 0) == known
    assert model.predict(9, 0) == model.predict(0, 9) == pytest.approx(2.8)


@pytest.mark.parametrize("seed", range(8))
def test_co_clustering_uses_the_known_average_for_an_id_with_no_rating(seed):
    model = CoClusteringCF(n_user_clusters=2, n_item_clusters=2,
                           random_state=seed).fit(RATINGS)
    assert model.predict(1, 0) == pytest.approx(8.0 / 3)   # ratings of item 0
    assert model.predict(0, 1) == 4.5                      # ratings of user 0
    assert model.predict(1, 1) == pytest.approx(2.8)
    # ids out of the range of the fit
    assert model.predict(9, 0) == pytest.approx(8.0 / 3)
    assert model.predict(0, 9) == 4.5
    assert model.predict(9, 9) == model.predict(1, 9) == pytest.approx(2.8)


@pytest.mark.parametrize("seed", range(8))
def test_co_clustering_does_not_give_an_empty_id_the_taste_of_a_cluster(seed):
    # user 0 and user 2 like item 0, users 3 and 4 like item 2
    ratings = [(0, 0, 5.0), (0, 2, 1.0), (2, 0, 5.0), (2, 2, 2.0),
               (3, 0, 1.0), (3, 2, 5.0), (4, 0, 1.0), (4, 2, 4.0)]
    model = CoClusteringCF(n_user_clusters=2, n_item_clusters=2,
                           random_state=seed).fit(ratings)
    assert [model.predict(1, 0), model.predict(1, 2)] == [3.0, 3.0]
    assert [model.predict(0, 1), model.predict(3, 1)] == [3.0, 3.0]


@pytest.mark.parametrize("seed", SEEDS)
def test_fm_ignores_a_column_with_no_data(seed):
    X = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]] * 3)
    model = FactorizationMachine(random_state=seed).fit(X, [1.0, 2.0] * 3)
    known, extra, empty = model.predict([[1, 0, 0], [1, 7, 0], [0, 7, 0]])
    assert extra == known
    assert empty == model.w0_


@pytest.mark.parametrize("seed", SEEDS)
def test_gru4rec_reads_a_zero_vector_for_an_item_that_is_never_an_input(seed):
    # item 2 is only a target, item 3 is in no session
    model = GRU4Rec(4, epochs=3, random_state=seed).fit([[0, 1], [1, 0, 2]])
    weight = model.embed_.weight.data
    assert not weight[[2, 3]].any()
    assert weight[[0, 1]].all()
    # the two items give the same scores after the same prefix
    after_2, after_3 = (model._logits([0, i]).data[-1] for i in (2, 3))
    assert np.array_equal(after_2, after_3)


@pytest.mark.parametrize("seed", SEEDS)
def test_item2vec_gives_a_zero_vector_to_an_item_in_no_pair(seed):
    model = Item2Vec(random_state=seed).fit([["a", "b"], ["b", "c"], ["z"]])
    assert not model.embedding_[model.idx_["z"]].any()
    assert model.embedding_[[model.idx_[k] for k in "abc"]].all()
    assert model.most_similar("z") == Item2Vec(random_state=0).fit(
        [["a", "b"], ["b", "c"], ["z"]]).most_similar("z")


class BoundedDraws(np.random.RandomState):
    """A generator that stops a rejection loop with no exit."""
    draws = 0

    def randint(self, *args, **kwargs):
        self.draws += 1
        assert self.draws <= 1000, "endless search for a negative"
        return super().randint(*args, **kwargs)


def test_bpr_does_not_train_on_a_user_that_chose_every_item():
    # user 0 has both items, so (1, 0) is the only pair with a negative
    model = BPR(n_epochs=5, random_state=BoundedDraws(0)).fit([(0, 0), (0, 1), (1, 0)])
    assert [model.score(0, 0), model.score(0, 1)] == [0.0, 0.0]
    assert model.score(1, 0) > model.score(1, 1)


@pytest.mark.parametrize("pairs", [[(0, 0)], [(0, 0), (0, 1), (1, 1), (1, 0)]])
def test_bpr_raises_when_no_user_has_a_negative(pairs):
    with pytest.raises(ValueError, match="every item"):
        BPR(random_state=BoundedDraws(0)).fit(pairs)


RATED = [MatrixFactorization, SVDpp, ALS, NeuralCF, DeepFM, CoClusteringCF, SlopeOne,
         UserBasedCF, ItemBasedCF, SLIM]


@pytest.mark.parametrize("cls", RATED)
@pytest.mark.parametrize("ids", [(-1, 0), (0, -1)])
def test_a_negative_id_is_refused(cls, ids):
    seed = {"random_state": 0} if "random_state" in cls().get_params() else {}
    with pytest.raises(ValueError, match="negative"):
        cls(**seed).fit([*RATINGS, (*ids, 3.0)])
    model = cls(**seed).fit(RATINGS)
    with pytest.raises(ValueError, match="negative"):
        model.predict(*ids)
    if hasattr(model, "recommend"):
        with pytest.raises(ValueError, match="negative"):
            model.recommend(-1)


@pytest.mark.parametrize("model", [MatrixFactorization(random_state=0), SLIM()])
def test_recommend_refuses_a_negative_id_in_exclude(model):
    model.fit(RATINGS)
    assert set(model.recommend(0, exclude=iter([0, 2]))[:1]) == {1}
    with pytest.raises(ValueError, match="negative"):
        model.recommend(0, exclude=[0, -1])


def test_gru4rec_reads_a_session_from_an_iterator():
    model = GRU4Rec(4, epochs=2, random_state=0).fit([[0, 1, 2], [2, 3]])
    assert model.recommend(iter([0, 1])).tolist() == model.recommend([0, 1]).tolist()
    assert model.predict_next(iter([0, 1])) == model.predict_next([0, 1])


def test_bpr_and_gru4rec_refuse_a_negative_id():
    model = BPR(random_state=0).fit(PAIRS)
    session = GRU4Rec(3, epochs=1, random_state=0).fit([[0, 1, 2]])
    for call in (lambda: BPR(random_state=0).fit([*PAIRS, (-1, 0)]), lambda: BPR(random_state=0).fit([*PAIRS, (0, -1)]),
                 lambda: model.score(-1, 0), lambda: model.score(0, -1),
                 lambda: model.recommend(-1),
                 lambda: GRU4Rec(3, epochs=1, random_state=0).fit([[0, -1]]),
                 lambda: session.recommend([-1])):
        with pytest.raises(ValueError, match="negative"):
            call()
