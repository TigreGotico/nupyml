"""FastTextClassifier against fastText 0.9.3, finite differences and closed forms.

The numbers of fastText come from the package ``fasttext`` 0.9.3 (PyPI) with
numpy 2.5.5, run once in a scratch environment. It is not a dependency.
"""
import numpy as np
import pytest

from nupyml.persistence import load, save
from nupyml.text import FastTextClassifier
from nupyml.text.fast_text_classifier import _hash
from nupyml.utils.estimator_checks import check_estimator

# train_supervised(dim=3, epoch=4, lr=0.5, thread=1, lrUpdateRate=1,
# loss="softmax"), with pretrainedVectors set to the start of this class:
# RandomState(0).uniform(-1/3, 1/3) for the words in sorted order.
# fastText adds one count for each pretrained word to its token count, here
# 4 * 5 tokens + 10 words = 30. It therefore runs 4 * 30 / 5 = 24 documents and
# its rate falls to zero over them: 6 epochs of this class.
DOCS = ["red red apple", "blue sky cloud", "apple pie tart", "grey rain blue"]
LABELS = ["food", "weather"] * 2
WORDS = [
    '</s>', 'apple', 'blue', 'cloud', 'grey', 'pie',
    'rain', 'red', 'sky', 'tart']
TRAINED_INPUT = [
    [0.029997, 0.131521, 0.057962], [0.091143, -0.170544, 0.128986], [-0.105375, 0.368891, 0.266839],
    [-0.109368, 0.247297, -0.002542], [0.013259, 0.338626, -0.30644], [-0.240418, -0.379142, 0.239709],
    [0.153333, 0.30157, 0.298615], [0.252224, -0.146401, 0.21454], [-0.286146, 0.146095, -0.25957],
    [0.331275, -0.044722, -0.03893]]
TRAINED_OUTPUT = [
    [0.171222, -0.363575, 0.093872], [-0.171222, 0.363575, -0.093872]]

# train_supervised(dim=2, epoch=60, lr=0.5, thread=12, wordNgrams=3, minn=1,
# maxn=4, bucket=23, loss="softmax") on six English and Portuguese phrases.
# The rows of INPUT are the words in sorted order, then the 23 buckets. The rows
# of OUTPUT and the columns of PROBABILITIES are "en", "pt".
NGRAM_WORDS = [
    '</s>', 'amigo', 'bom', 'day', 'dia', 'friend',
    'good', 'hello', 'muito', 'mundo', 'obrigado', 'ola',
    'senhor', 'sir', 'thank', 'world', 'you']
INPUT = [
    [-0.41187, 0.39267], [-0.2186, 0.44149], [-0.55495, 0.23386],
    [-0.19535, 0.09581], [0.00217, 0.3936], [0.33021, -0.06153],
    [0.56105, -0.32635], [-0.168, 0.04915], [0.00371, -0.30709],
    [-0.17236, 0.17438], [-0.11499, -0.2292], [-0.26392, 0.20965],
    [-0.07146, -0.11056], [-0.09537, -0.02945], [-0.23288, 0.14552],
    [-0.21801, -0.22238], [0.40507, -0.12253], [0.12948, 0.27947],
    [0.37519, -0.10704], [0.06199, -0.85801], [-0.27099, 0.26272],
    [0.53144, 0.39411], [0.57866, -0.16962], [-0.43122, 0.06285],
    [0.1118, -0.28654], [-0.1794, -0.3451], [-0.68434, 0.78848],
    [0.39629, -0.47563], [-0.12097, 0.04482], [-0.23717, 0.38805],
    [-0.58889, 0.80835], [-0.36117, 0.83614], [-0.28518, 0.2971],
    [-0.34286, 0.19581], [0.40532, 0.08766], [-0.52911, 0.35948],
    [1.07416, -1.58024], [-0.16695, 0.61424], [0.71367, -1.16369],
    [-0.44551, 0.43157]]
OUTPUT = [
    [1.57888, -2.17257], [-1.53087, 2.15731]]
TEXTS = [
    'bom dia mundo', 'good friend', 'obrigada amiga', 'thanks sir',
    'ação über naïve', '']
PROBABILITIES = [
    [0.20069, 0.79933], [0.87125, 0.12877], [0.21561, 0.78441],
    [0.65721, 0.34281], [0.62736, 0.37266], [0.0483, 0.95172]]
# predict of fastText 0.9.3 after set_matrices(INPUT, OUTPUT), with the rows in
# its own word order. A word of one or two letters fits whole, with both marks,
# into one letter n-gram.
SHORT_TEXTS = ['a', 'é o', 'ab cd', 'o dia é bom', 'sir a sir', '🙂', '日本']
SHORT_PROBABILITIES = [
    [0.411607, 0.588413], [0.619421, 0.380599], [0.583962, 0.416058],
    [0.304216, 0.695804], [0.643169, 0.356851], [0.387136, 0.612884],
    [0.108661, 0.891359]]


def test_hash_matches_published_fnv1a_vectors():
    # FNV-1a 32-bit test vectors of Noll; equal to fastText for ASCII
    assert _hash("") == 0x811C9DC5
    assert _hash("a") == 0xE40C292C
    assert _hash("foobar") == 0xBF9CF968


def test_training_matches_fasttext():
    model = FastTextClassifier(dim=3, epochs=6, lr=0.5, shuffle=False,
                               random_state=0).fit(DOCS, LABELS)
    assert sorted(model.vocabulary_, key=model.vocabulary_.get) == WORDS
    np.testing.assert_allclose(model.input_vectors_, TRAINED_INPUT, atol=2e-6)
    np.testing.assert_allclose(model.output_vectors_, TRAINED_OUTPUT, atol=2e-6)


def test_features_and_probabilities_match_fasttext():
    """The weights of fastText give its probabilities: the same rows for words,
    letter n-grams (also of unknown and non-ASCII words) and word n-grams."""
    model = FastTextClassifier(dim=2, word_ngrams=3, min_n=1, max_n=4, bucket=23)
    model.vocabulary_ = {word: row for row, word in enumerate(NGRAM_WORDS)}
    model.input_vectors_ = np.array(INPUT)
    model.output_vectors_ = np.array(OUTPUT)
    model.classes_ = np.array(["en", "pt"])
    np.testing.assert_allclose(model.predict_proba(TEXTS), PROBABILITIES, atol=1e-4)
    np.testing.assert_allclose(model.predict_proba(SHORT_TEXTS), SHORT_PROBABILITIES,
                               atol=1e-4)


def _loss(A, B, rows, target):
    z = B @ A[rows].mean(axis=0)
    return np.log(np.exp(z).sum()) - z[target]


def _numeric_gradient(f, W, eps=1e-6):
    grad = np.zeros_like(W)
    for index in np.ndindex(W.shape):
        keep = W[index]
        W[index] = keep + eps
        high = f()
        W[index] = keep - eps
        low = f()
        W[index] = keep
        grad[index] = (high - low) / (2 * eps)
    return grad


def test_each_step_follows_the_gradient():
    """SGD by finite differences: repeated words, three classes, falling rate."""
    documents = ["a a b", "c d", "b e e e"]
    target = [0, 1, 2]
    # rows in the sorted vocabulary </s> a b c d e
    rows = [[1, 1, 2, 0], [3, 4, 0], [2, 5, 5, 5, 0]]
    dim, lr, epochs = 4, 0.7, 3
    A = np.random.RandomState(5).uniform(-1 / dim, 1 / dim, (6, dim))
    B = np.zeros((3, dim))
    for step in range(epochs * 3):
        r, t = rows[step % 3], target[step % 3]
        dA = _numeric_gradient(lambda: _loss(A, B, r, t), A)
        dB = _numeric_gradient(lambda: _loss(A, B, r, t), B)
        rate = lr * (1 - step / (epochs * 3))
        A -= rate * dA
        B -= rate * dB
    model = FastTextClassifier(dim=dim, epochs=epochs, lr=lr, shuffle=False,
                               random_state=5).fit(documents, target)
    np.testing.assert_allclose(model.input_vectors_, A, atol=1e-7)
    np.testing.assert_allclose(model.output_vectors_, B, atol=1e-7)


def test_letter_ngrams_classify_an_unknown_word():
    X = ["walking", "talking", "jumping", "walked", "talked", "jumped"]
    y = ["ing"] * 3 + ["ed"] * 3
    model = FastTextClassifier(dim=10, epochs=100, lr=0.5, min_n=2, max_n=4,
                               bucket=500, random_state=0).fit(X, y)
    assert list(model.predict(["singing", "called"])) == ["ing", "ed"]


def test_word_ngrams_learn_word_order():
    """The two classes hold the same words, so only the order tells them apart."""
    X = ["dog bites man", "man bites dog"]
    y = [0, 1]
    bag = FastTextClassifier(dim=10, epochs=100, lr=0.5, random_state=0).fit(X, y)
    assert np.allclose(*bag.predict_proba(X))
    ordered = FastTextClassifier(dim=10, epochs=100, lr=0.5, word_ngrams=2,
                                 bucket=100, random_state=0).fit(X, y)
    assert list(ordered.predict(X)) == y


def test_a_list_of_words_equals_a_string():
    model = FastTextClassifier(dim=3, random_state=0).fit(DOCS, LABELS)
    words = FastTextClassifier(dim=3, random_state=0).fit([d.split() for d in DOCS], LABELS)
    np.testing.assert_array_equal(model.input_vectors_, words.input_vectors_)
    np.testing.assert_array_equal(model.predict_proba(DOCS),
                                  words.predict_proba([d.split() for d in DOCS]))


def test_seed_and_shuffle():
    def fit(seed, shuffle=True):
        return FastTextClassifier(dim=3, random_state=seed,
                                  shuffle=shuffle).fit(DOCS, LABELS).input_vectors_

    np.testing.assert_array_equal(fit(1), fit(1))
    assert not np.array_equal(fit(1), fit(2))
    assert not np.array_equal(fit(1), fit(1, shuffle=False))


def test_each_epoch_has_its_own_order():
    """Two shuffled epochs equal one epoch, in the given order, over the
    documents in the two orders that the generator gives after the start values."""
    X = ["a b", "c d e", "a e", "f", "b c f", "d"]
    y = [0, 1, 2, 0, 1, 2]
    rng = np.random.RandomState(3)
    rng.uniform(size=(7, 4))                    # the start values: 6 words and </s>
    order = np.concatenate([rng.permutation(6), rng.permutation(6)])
    assert not np.array_equal(order[:6], order[6:])
    shuffled = FastTextClassifier(dim=4, epochs=2, lr=0.5, random_state=3).fit(X, y)
    in_order = FastTextClassifier(dim=4, epochs=1, lr=0.5, shuffle=False, random_state=3) \
        .fit([X[i] for i in order], [y[i] for i in order])
    np.testing.assert_allclose(shuffled.input_vectors_, in_order.input_vectors_, atol=1e-12)
    np.testing.assert_allclose(shuffled.output_vectors_, in_order.output_vectors_, atol=1e-12)


def test_large_scores_give_finite_probabilities():
    model = FastTextClassifier(dim=1).fit(["a"], [0])
    model.classes_ = np.array([0, 1])
    model.input_vectors_ = np.array([[1.0], [1.0]])     # the rows of </s> and a
    model.output_vectors_ = np.array([[1000.0], [-1000.0]])
    with np.errstate(over="raise", invalid="raise"):
        np.testing.assert_array_equal(model.predict_proba(["a"]), [[1.0, 0.0]])


def test_one_sample_one_class():
    model = FastTextClassifier(dim=3, random_state=0).fit(["yes"], ["only"])
    assert list(model.predict(["no", ""])) == ["only", "only"]
    np.testing.assert_array_equal(model.predict_proba(["no"]), [[1.0]])


def test_empty_documents_and_no_documents():
    model = FastTextClassifier(dim=3, random_state=0).fit(["", "", "x"], [0, 0, 1])
    assert model.predict([""])[0] == 0
    assert model.predict_proba([]).shape == (0, 2)


def test_min_count_drops_rare_words_but_keeps_the_end_word():
    model = FastTextClassifier(dim=3, min_count=2).fit(["a b", "a c"], [0, 1])
    assert sorted(model.vocabulary_) == ["</s>", "a"]
    assert sorted(FastTextClassifier(dim=3, min_count=9).fit(["a"], [0]).vocabulary_) \
        == ["</s>"]


def test_no_hashed_rows_without_ngrams():
    model = FastTextClassifier(dim=3).fit(["a b"], [0])
    assert model.input_vectors_.shape == (3, 3)


@pytest.mark.parametrize("X, y, message", [
    ("a b", [0], "not one string"),
    ([1.5], [0], "str or a list of str"),
    ([None], [0], "str or a list of str"),
    ([["a", 2]], [0], "str or a list of str"),
    ([float("nan")], [0], "str or a list of str"),
    ([], [], "at least one"),
    (["a", "b"], [0], "2 documents but y has 1"),
    (["a"], [[0]], "1-D"),
    (["a", "b"], [0.0, np.nan], "missing value"),
    (["a", "b"], np.array(["x", None], dtype=object), "missing value"),
    (["a", "b"], ["x", np.nan], "missing value"),
])
def test_bad_data_raises(X, y, message):
    with pytest.raises(ValueError, match=message):
        FastTextClassifier(dim=2).fit(X, y)


@pytest.mark.parametrize("params", [
    {"dim": 0}, {"epochs": 0}, {"lr": 0.0}, {"lr": float("nan")},
    {"word_ngrams": 0}, {"bucket": 0}, {"min_count": 0},
    {"max_n": 3}, {"min_n": 4, "max_n": 3},
])
def test_bad_parameters_raise(params):
    with pytest.raises(ValueError):
        FastTextClassifier(**params).fit(["a"], [0])


def test_divergence_raises():
    # one text with two labels: the second step is wrong by the full amount
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="diverged"):
        FastTextClassifier(dim=3, lr=1e300, epochs=1, shuffle=False).fit(["a", "a"], [0, 1])


def test_save_and_load(tmp_path):
    model = FastTextClassifier(dim=3, max_n=3, min_n=2, word_ngrams=2, bucket=50,
                               random_state=0).fit(DOCS, LABELS)
    save(model, tmp_path / "m.npz")
    np.testing.assert_array_equal(load(tmp_path / "m.npz").predict_proba(DOCS),
                                  model.predict_proba(DOCS))


def test_estimator_contract():
    check_estimator(FastTextClassifier())
