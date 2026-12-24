"""Ids with no data: the result for them does not use a random start value."""
import numpy as np
import pytest

from nupyml.embed import Item2Vec
from nupyml.recommend import (ALS, BPR, GRU4Rec, CoClusteringCF, DeepFM,
                              FactorizationMachine, NeuralCF)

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
    # item 1 is only ever a negative: its vector is learned, not zero
    model = BPR(random_state=seed).fit(PAIRS)
    for u, i in PAIRS:
        assert model.score(u, 1) < model.score(u, i)


@pytest.mark.parametrize("cls", [NeuralCF, DeepFM])
@pytest.mark.parametrize("seed", SEEDS)
def test_neural_models_predict_the_mean_for_an_id_with_no_rating(cls, seed):
    model = cls(epochs=3, random_state=seed).fit(RATINGS)
    # the mean of the ratings is 2.8
    assert [model.predict(1, 0), model.predict(0, 1), model.predict(1, 1)] == [2.8] * 3
    assert model.predict(0, 0) != 2.8


@pytest.mark.parametrize("seed", range(8))
def test_co_clustering_uses_the_known_average_for_an_id_with_no_rating(seed):
    model = CoClusteringCF(n_user_clusters=2, n_item_clusters=2,
                           random_state=seed).fit(RATINGS)
    assert model.predict(1, 0) == pytest.approx(8.0 / 3)   # ratings of item 0
    assert model.predict(0, 1) == 4.5                      # ratings of user 0
    assert model.predict(1, 1) == pytest.approx(2.8)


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


@pytest.mark.parametrize("seed", SEEDS)
def test_item2vec_gives_a_zero_vector_to_an_item_in_no_pair(seed):
    model = Item2Vec(random_state=seed).fit([["a", "b"], ["b", "c"], ["z"]])
    assert not model.embedding_[model.idx_["z"]].any()
    assert model.embedding_[[model.idx_[k] for k in "abc"]].all()
    assert model.most_similar("z") == Item2Vec(random_state=0).fit(
        [["a", "b"], ["b", "c"], ["z"]]).most_similar("z")
