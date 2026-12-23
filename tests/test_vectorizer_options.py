"""``analyzer``, ``ngram_range`` and ``token_pattern`` of the text vectorizers against scikit-learn."""
import hashlib

import numpy as np
import pytest
import sklearn.feature_extraction
import sklearn.feature_extraction.text as sktext

import nupyml
from nupyml.base import BaseEstimator, ClassifierMixin, RegressorMixin, check_is_fitted, clone
from nupyml.feature_extraction import CountVectorizer, DictVectorizer, HashingVectorizer, TfidfVectorizer
from nupyml.linear_model import LogisticRegression, Ridge
from nupyml.utils.estimator_checks import _make_data, check_estimator
from test_sparse_arrays import assert_array32, matrix_warnings_fail

ENGLISH = ["Turn on the kitchen light, please!", "play   some\tmusic  in the kitchen", "it's 7 o'clock"]
PORTUGUESE = ["Liga a luz da cozinha, por favor!", "põe música na sala de estar", "que horas são? São três."]
ARABIC = ["شغّل الضوء في المطبخ", "كم الساعة الآن؟", "أطفئ الضوء، من فضلك"]
EMPTY = ["", " ", " \t\n  ", "a", "a b"]
CORPORA = {"en": ENGLISH, "pt": PORTUGUESE, "ar": ARABIC, "all": ENGLISH + PORTUGUESE + ARABIC + EMPTY}
RANGES = [(1, 1), (1, 2), (2, 2), (2, 4), (3, 5)]
WORDS = r"(?u)\b\w\w+\b"


def comma_or_space(doc):
    return doc.replace(",", " ").split(" ")


def assert_equals_scikit_learn(name, options, docs):
    ours, reference = getattr(nupyml.feature_extraction, name)(**options), getattr(sktext, name)(**options)
    X, R = ours.fit_transform(docs), reference.fit_transform(docs)
    assert ours.vocabulary_ == {str(t): int(i) for t, i in reference.vocabulary_.items()}
    np.testing.assert_allclose(X.toarray(), R.toarray(), rtol=1e-12, atol=1e-15)
    unseen = CORPORA["all"]
    np.testing.assert_allclose(ours.transform(unseen).toarray(),
                               reference.transform(unseen).toarray(), rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("ngram_range", RANGES)
@pytest.mark.parametrize("analyzer", ["word", "char", "char_wb"])
@pytest.mark.parametrize("corpus", CORPORA)
@pytest.mark.parametrize("name", ["CountVectorizer", "TfidfVectorizer"])
def test_vocabulary_and_matrix_equal_scikit_learn(name, corpus, analyzer, ngram_range):
    assert_equals_scikit_learn(name, {"analyzer": analyzer, "ngram_range": ngram_range}, CORPORA[corpus])


@pytest.mark.parametrize("options", [
    {"analyzer": "char_wb", "ngram_range": (2, 3), "min_df": 2, "max_df": 0.6},
    {"analyzer": "char", "ngram_range": (1, 2), "lowercase": False},
    {"token_pattern": r"\w+"},
    {"token_pattern": r"(\w)\w+", "ngram_range": (1, 2)},
    {"analyzer": comma_or_space, "min_df": 2},
], ids=["prune", "case", "pattern", "group", "callable"])
def test_options_combine_as_in_scikit_learn(options):
    assert_equals_scikit_learn("TfidfVectorizer", options, CORPORA["all"])


def test_a_callable_gets_the_document_unchanged():
    seen = []

    def spy(doc):
        seen.append(doc)
        return [doc]

    CountVectorizer(analyzer=spy, ngram_range=(4, 5)).fit(["Aa  B"])
    HashingVectorizer(analyzer=spy).transform(["Aa  B"])
    assert seen == ["Aa  B", "Aa  B"]


@pytest.mark.parametrize("options", [
    {"token_pattern": WORDS}, {"token_pattern": WORDS, "ngram_range": (1, 3)},
    {"analyzer": "char", "ngram_range": (2, 3)}, {"analyzer": "char_wb", "ngram_range": (3, 5)},
    {"analyzer": comma_or_space},
], ids=["word", "word-range", "char", "char_wb", "callable"])
def test_hashing_gives_the_counts_of_scikit_learn(options):
    """The columns have another order, because scikit-learn uses another hash."""
    docs = CORPORA["all"]
    X = HashingVectorizer(n_features=2 ** 30, alternate_sign=False, **options).transform(docs)
    used = np.unique(X.indices)
    R = sktext.CountVectorizer(**options).fit_transform(docs).toarray()
    assert len(used) == R.shape[1]      # no two terms share a column
    compact = np.zeros(R.shape)
    compact[X.nonzero()[0], np.searchsorted(used, X.nonzero()[1])] = X.data
    assert sorted(compact.T.tolist()) == sorted(R.T.tolist())


@pytest.mark.parametrize("norm", ["l1", "l2"])
def test_hashing_norm_equals_scikit_learn(norm):
    """The arguments of the docs page give the defaults of scikit-learn, except the column numbers."""
    docs = CORPORA["all"]
    ours = HashingVectorizer(n_features=2 ** 20, token_pattern=WORDS, norm=norm).transform(docs)
    R = sktext.HashingVectorizer(norm=norm).transform(docs)
    for a, b in zip(ours, R, strict=True):
        np.testing.assert_allclose(np.sort(np.abs(a.data)), np.sort(np.abs(b.data)), rtol=1e-12)
    # two terms of opposite sign in the one column cancel out: the row stays 0
    a, b = next(t for t in ("ab", "ac", "ad", "ae") if blake(t) >> 63), \
        next(t for t in ("ba", "bc", "bd", "be") if not blake(t) >> 63)
    np.testing.assert_array_equal(
        HashingVectorizer(n_features=1, norm=norm).transform([f"{a} {b}", f"{a} {a}"]).toarray(), [[0.0], [1.0]])


RECORDS = [{"city": "Porto", "x": 1.5}, {"city": "Lisboa", "y": -2, "x": 0}, {}, {"y": 3, "city": "Porto"}]


def test_dict_vectorizer_gives_csr():
    new = [*RECORDS, {"city": "Faro", "z": 1, "x": 4}]
    ours = DictVectorizer(sparse=True).fit(RECORDS)
    reference = sklearn.feature_extraction.DictVectorizer().fit(RECORDS)
    order = [ours.vocabulary_[name] for name in reference.get_feature_names_out()]
    X = ours.transform(new)
    assert_array32(X)
    assert X.has_sorted_indices
    np.testing.assert_array_equal(X.toarray()[:, order], reference.transform(new).toarray())
    dense = DictVectorizer().fit(RECORDS)
    del vars(dense)["sparse"]       # an older file does not hold it
    np.testing.assert_array_equal(dense.transform(new), X.toarray())
    assert isinstance(dense.transform(new), np.ndarray)
    assert clone(dense).get_params() == {"sparse": False}


class RecordsRegressor(BaseEstimator, RegressorMixin):
    _estimator_tags = {"input": "records"}
    final = Ridge

    def fit(self, X, y):
        self.vectorizer_ = DictVectorizer().fit(X)
        self.model_ = self.final().fit(self.vectorizer_.transform(X), y)
        return self

    def predict(self, X):
        check_is_fitted(self, "model_")
        return self.model_.predict(self.vectorizer_.transform(X))


class RecordsClassifier(ClassifierMixin, RecordsRegressor):
    final = LogisticRegression

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return super().fit(X, y)


@pytest.mark.parametrize("cls", [RecordsRegressor, RecordsClassifier])
def test_the_registry_check_has_records_for_a_predictor(cls):
    check_estimator(cls())


@pytest.mark.parametrize("cls", [DictVectorizer, RecordsRegressor, RecordsClassifier])
def test_the_records_of_the_registry_check_hold_strings_and_numbers(cls):
    X, y = _make_data(cls())
    assert len(X) == len(y)
    assert sorted(DictVectorizer().fit(X).vocabulary_) == ["group=a", "group=b", "group=c", "x", "y"]


@pytest.mark.parametrize("cls", [CountVectorizer, TfidfVectorizer])
def test_stop_words_are_words(cls):
    with pytest.raises(ValueError, match="stop_words must be a list or a set of words, not the string 'english'"):
        cls(stop_words="english").fit(ENGLISH)
    assert_equals_scikit_learn(cls.__name__, {"stop_words": ["the", "in"], "ngram_range": (1, 2)}, ENGLISH)
    assert cls(stop_words="").fit(ENGLISH).vocabulary_ == cls().fit(ENGLISH).vocabulary_


PARTS = {"english"[i:j] for i in range(7) for j in range(i + 1, 8)}


@pytest.mark.parametrize("ngram_range, stop_words", [((1, 1), None), ((1, 1), ""), ((1, 2), PARTS)])
def test_an_older_model_with_a_string_of_stop_words_works_again(ngram_range, stop_words, tmp_path):
    """An older version removed each word that is a part of the string; docs/13-save-load.md has the steps."""
    docs = ["this is the end", "is li en route", "lis route end"]
    reference = sktext.TfidfVectorizer(stop_words=list(PARTS), ngram_range=ngram_range).fit(docs)
    old = TfidfVectorizer(stop_words=PARTS, ngram_range=ngram_range).fit(docs)
    old.stop_words = "english"
    nupyml.save(old, tmp_path / "model.npz")
    loaded = nupyml.load(tmp_path / "model.npz")
    with pytest.raises(ValueError, match="no built-in list. Give the words, or set stop_words=None, also on a "
                                         "model that is already fitted"):
        loaded.transform(docs)
    loaded.stop_words = stop_words
    new = [*docs, "the is end en route"]
    np.testing.assert_allclose(loaded.transform(new).toarray(), reference.transform(new).toarray(), rtol=1e-12)


@pytest.mark.parametrize("cls", [CountVectorizer, TfidfVectorizer, HashingVectorizer])
def test_one_string_is_not_a_list_of_documents(cls):
    message = "Expected a list of documents, got the string 'turn on'"
    with pytest.raises(ValueError, match=message):
        cls().fit_transform("turn on")
    with pytest.raises(ValueError, match=message):
        cls().fit(ENGLISH).transform("turn on")
    with pytest.raises(ValueError, match=message):
        cls(analyzer=str.split).fit(ENGLISH).transform("turn on")


# counts: b 4, a 3, c 2, d 1; documents: a 3, c 2, b 1, d 1
RANKED = ["bb bb bb bb aa", "aa cc", "aa cc dd"]


@pytest.mark.parametrize("name, options, kept", [
    ("CountVectorizer", {"max_features": 1}, ["bb"]),
    ("CountVectorizer", {"max_features": 3}, ["aa", "bb", "cc"]),
    ("CountVectorizer", {"max_features": 1, "binary": True}, ["aa"]),
    ("CountVectorizer", {"max_features": 2, "binary": True}, ["aa", "cc"]),
    ("CountVectorizer", {"binary": True}, ["aa", "bb", "cc", "dd"]),
    ("TfidfVectorizer", {"max_features": 2, "sublinear_tf": True}, ["aa", "bb"]),
])
def test_max_features_binary_and_sublinear_tf_equal_scikit_learn(name, options, kept):
    ours = getattr(nupyml.feature_extraction, name)(**options)
    reference = getattr(sktext, name)(**options)
    X, R = ours.fit_transform(RANKED), reference.fit_transform(RANKED)
    assert ours.get_feature_names_out().tolist() == reference.get_feature_names_out().tolist() == kept
    np.testing.assert_allclose(X.toarray(), R.toarray(), rtol=1e-12)
    np.testing.assert_allclose(ours.transform(RANKED[::-1]).toarray(), R.toarray()[::-1], rtol=1e-12)


def test_equal_terms_stay_in_alphabetical_order():
    assert list(CountVectorizer(max_features=2).fit(["dd cc", "bb aa"]).vocabulary_) == ["aa", "bb"]


def test_the_columns_of_a_row_are_sorted():
    X = CountVectorizer().fit_transform(["dd cc bb aa", "bb aa dd"])
    assert X.indices.tolist() == [0, 1, 2, 3, 0, 1, 3]


@pytest.mark.parametrize("cls", [CountVectorizer, TfidfVectorizer])
def test_no_term_gives_no_column(cls):
    assert cls().fit_transform(["a", ""]).shape == (2, 0)


@pytest.mark.parametrize("cls", [TfidfVectorizer, HashingVectorizer])
def test_the_new_options_build_no_matrix(cls):
    with matrix_warnings_fail():
        for options in ({}, {"norm": "l1"}, {"norm": "l2", "analyzer": "char_wb", "ngram_range": (2, 3)}):
            assert_array32(cls(**options).fit_transform(CORPORA["all"]))


@pytest.mark.parametrize("cls", [TfidfVectorizer, HashingVectorizer])
def test_an_unknown_norm_raises(cls):
    with pytest.raises(ValueError, match="norm must be 'l1', 'l2' or None, got 'max'"):
        cls(norm="max").fit(ENGLISH).transform(ENGLISH)


def blake(term):
    return int.from_bytes(hashlib.blake2b(term.encode(), digest_size=8, salt=bytes(8)).digest(), "little")


def test_the_hash_of_a_term_is_blake2b_of_its_text():
    X = HashingVectorizer(n_features=1000).transform(["Off! luz off!"]).toarray()[0]
    expected = np.zeros(1000)
    for term, count in (("off!", 2), ("luz", 1)):
        expected[blake(term) % 1000] += count if blake(term) >> 63 else -count
    np.testing.assert_array_equal(X, expected)
    # a literal, so that a hash that depends on the process shows
    assert HashingVectorizer().transform(["light"]).indices.tolist() == [174668]


@pytest.mark.parametrize("cls", [CountVectorizer, TfidfVectorizer, HashingVectorizer])
@pytest.mark.parametrize("options, message", [
    ({"analyzer": "chars"}, "analyzer must be 'word', 'char', 'char_wb' or a callable, got 'chars'"),
    ({"analyzer": None}, "analyzer must be"),
    ({"ngram_range": (3, 2)}, r"ngram_range must be .* got \(3, 2\)"),
    ({"ngram_range": (0, 2), "analyzer": "char"}, "ngram_range must be"),
    ({"token_pattern": r"(\w)(\w)"}, "more than one group"),
])
def test_an_unknown_value_raises(cls, options, message):
    with pytest.raises(ValueError, match=message):
        cls(**options).fit_transform(ENGLISH)


NEW = {CountVectorizer: ("analyzer", "token_pattern"), TfidfVectorizer: ("analyzer", "token_pattern"),
       HashingVectorizer: ("analyzer", "token_pattern", "ngram_range", "norm")}


@pytest.mark.parametrize("cls", NEW)
def test_a_model_from_before_the_options_works(cls, tmp_path):
    old = cls().fit(ENGLISH)
    expected = old.transform(ENGLISH).toarray()
    for name in NEW[cls]:       # an older file does not hold these attributes
        del vars(old)[name]
    np.testing.assert_array_equal(old.transform(ENGLISH).toarray(), expected)
    np.testing.assert_array_equal(clone(old).fit_transform(ENGLISH).toarray(), expected)
    assert "analyzer='word'" in repr(old)
    nupyml.save(old, tmp_path / "model.npz")
    np.testing.assert_array_equal(nupyml.load(tmp_path / "model.npz").transform(ENGLISH).toarray(),
                                  expected)


@pytest.mark.parametrize("cls", NEW)
def test_save_keeps_the_options(cls, tmp_path):
    model = cls(analyzer="char_wb", ngram_range=(2, 4)).fit(ARABIC)
    nupyml.save(model, tmp_path / "model.npz")
    loaded = nupyml.load(tmp_path / "model.npz")
    assert loaded.get_params() == model.get_params()
    assert (loaded.transform(ARABIC) != model.transform(ARABIC)).nnz == 0


class Splitter:
    def __call__(self, doc):
        return doc.split()


@pytest.mark.parametrize("analyzer, message", [
    (comma_or_space, r"TfidfVectorizer\.analyzer: \S+comma_or_space is not a function that a file can name"),
    (Splitter(), r"TfidfVectorizer\.analyzer: Splitter is a callable that a file cannot name, "
                 r"see docs/13-save-load\.md"),
], ids=["function", "object"])
def test_save_says_why_it_refuses_a_callable_analyzer(analyzer, message, tmp_path):
    with pytest.raises(TypeError, match=message):
        nupyml.save(TfidfVectorizer(analyzer=analyzer).fit(ENGLISH), tmp_path / "model.npz")
    assert not list(tmp_path.iterdir())
