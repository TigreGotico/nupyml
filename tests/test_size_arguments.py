"""The size of a result that a caller gives."""
import numpy as np
import pytest

from nupyml.embed import GloVe, HNSW, IVFPQIndex, Item2Vec, LSHIndex, Word2Vec
from nupyml.recommend import GRU4Rec
from nupyml.search import IVFIndex, ProductQuantizer, RandomProjectionLSH
from nupyml.text import LexRank, TextRank
from nupyml.topic import Doc2Vec


def _words():
    return [["a", "b", "c", "a"], ["b", "c", "d"], ["a", "d", "d", "b"]]


SENTENCES = ["the cat sat", "the dog sat down", "a cat and a dog"]
ROWS = np.random.RandomState(0).normal(size=(30, 3))


@pytest.mark.parametrize("call", [
    lambda k: Word2Vec(n_epochs=1, random_state=0).fit(_words()).most_similar("a", topn=k),
    lambda k: Word2Vec(n_epochs=1, random_state=0).fit(_words()).analogy("a", "b", "c", topn=k),
    lambda k: GloVe(n_epochs=1, random_state=0).fit(_words()).most_similar("a", topn=k),
    lambda k: Doc2Vec(n_dim=4, n_epochs=1, random_state=0).fit(_words()).most_similar(0, topn=k),
    lambda k: Item2Vec(epochs=1, random_state=0).fit(_words()).most_similar("a", k=k),
    lambda k: GRU4Rec(n_items=4, epochs=1, random_state=0).fit([[0, 1, 2], [1, 3]]).recommend(
        [0], k=k),
    lambda k: LexRank().summary(SENTENCES, k=k),
    lambda k: TextRank().summary(SENTENCES, k=k),
    lambda k: LSHIndex(random_state=0).fit(ROWS).query(ROWS[0], k=k),
    lambda k: HNSW(random_state=0).fit(ROWS).query(ROWS[0], k=k),
    lambda k: IVFPQIndex(n_cells=2, n_subvectors=3, n_codes=4, random_state=0).fit(ROWS).query(
        ROWS[0], k=k),
    lambda k: IVFIndex(n_clusters=2, random_state=0).fit(ROWS).query(ROWS[0], k=k),
    lambda k: ProductQuantizer(n_subvectors=3, n_codes=4, random_state=0).fit(ROWS).query(
        ROWS[0], k=k),
    lambda k: RandomProjectionLSH(random_state=0).fit(ROWS).query(ROWS[0], k=k),
], ids=["Word2Vec", "analogy", "GloVe", "Doc2Vec", "Item2Vec", "GRU4Rec", "LexRank", "TextRank",
        "LSHIndex", "HNSW", "IVFPQIndex", "IVFIndex", "ProductQuantizer", "RandomProjectionLSH"])
def test_a_size_of_none_gives_the_whole_list(call):
    assert len(call(None)) >= len(call(1)) == 1
