"""gzip distance and classifier: the sizes that the gzip module gives."""
import gzip

import numpy as np
import pytest

from nupyml.text import GzipClassifier, normalized_compression_distance

TEXTS = ["turn on the kitchen light", "switch the bedroom lamp on",
         "please turn the lights off", "play some jazz music",
         "play the next song", "put on my rock music playlist"]
LABELS = ["light", "light", "light", "music", "music", "music"]
QUERIES = ["turn the kitchen lights on", "play a jazz song"]


def _ncd(x, y):
    size = [len(gzip.compress(t.encode())) for t in (x, y, x + " " + y)]
    return (size[2] - min(size[:2])) / max(size[:2])


def test_distance_is_the_formula_on_gzip_sizes():
    for x, y in [(TEXTS[0], TEXTS[1]), ("abc" * 50, "abc" * 50), ("", "x"),
                 ("ação não", "uma ação")]:
        assert normalized_compression_distance(x, y) == _ncd(x, y)
        assert normalized_compression_distance(x.encode(), y.encode()) == _ncd(x, y)
    text = " ".join(map(str, range(400)))
    other = "".join(np.random.RandomState(0).choice(list("qwertyuiop"), len(text)))
    assert normalized_compression_distance(text, text) < 0.15
    assert normalized_compression_distance(text, other) > 0.7


@pytest.mark.parametrize("k", [1, 3])
def test_classifier_is_the_vote_of_the_nearest(k):
    model = GzipClassifier(n_neighbors=k).fit(TEXTS, LABELS)
    want = []
    for q in QUERIES:
        d = [_ncd(q, t) for t in TEXTS]
        near = sorted(range(6), key=d.__getitem__)[:k]
        labels = [LABELS[i] for i in near]
        want.append(max(labels, key=labels.count))
    assert model.predict(QUERIES).tolist() == want == ["light", "music"]
    np.testing.assert_allclose(model.distances(QUERIES),
                               [[_ncd(q, t) for t in TEXTS] for q in QUERIES])


def test_a_tie_goes_to_the_nearest():
    model = GzipClassifier(n_neighbors=2).fit(["zzzz qqqq", "hello there friend"], [-1, 1])
    assert model.predict(["hello there friend", "zzzz qqqq"]).tolist() == [1, -1]


def test_edge_input():
    with pytest.raises(TypeError):
        GzipClassifier().fit([1, 2, 3], [0, 1, 0])
    with pytest.raises(ValueError, match="n_neighbors"):
        GzipClassifier(n_neighbors=4).fit(TEXTS[:3], LABELS[:3])
    with pytest.raises(ValueError, match="labels"):
        GzipClassifier().fit(TEXTS, LABELS[:3])
    with pytest.raises(RuntimeError):
        GzipClassifier().predict(QUERIES)
    model = GzipClassifier(n_neighbors=1).fit(TEXTS, LABELS)
    assert model.predict([]).tolist() == []
    assert model.score(TEXTS, LABELS) == 1.0


def test_three_neighbours_outvote_the_nearest():
    texts = ["play the next song", "turn the song off now", "switch the next song off",
             "quite unrelated words"]
    query = "play the next song please"
    d = [_ncd(query, t) for t in texts]
    assert np.argsort(d)[0] == 0 and sorted(np.argsort(d)[:3]) == [0, 1, 2]
    labels = ["music", "light", "light", "other"]
    assert GzipClassifier(1).fit(texts, labels).predict([query]) == ["music"]
    assert GzipClassifier(3).fit(texts, labels).predict([query]) == ["light"]
