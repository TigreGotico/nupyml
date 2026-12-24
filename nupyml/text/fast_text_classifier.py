"""Text classification from averaged, hashed word and letter vectors (Joulin et al., 2016)."""
import numpy as np

from ..base import BaseEstimator, ClassifierMixin, check_is_fitted
from ..utils import check_random_state

_END = "</s>"                       # the end-of-line word of fastText
_WORD_NGRAM_PRIME = 116049371


def _hash(text):
    """The hash of fastText: 32-bit FNV-1a with each byte read as signed."""
    h = 2166136261
    for byte in text.encode("utf-8", "surrogatepass"):
        h ^= byte if byte < 128 else byte | 0xFFFFFF00
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def _softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _split(X):
    """Each document as a list of words."""
    if isinstance(X, str):
        raise ValueError("X must be a sequence of documents, not one string")
    documents = []
    for document in X:
        if isinstance(document, str):
            documents.append(document.split())
        elif isinstance(document, (list, tuple, np.ndarray)) \
                and all(isinstance(word, str) for word in document):
            documents.append(list(document))
        else:
            raise ValueError("a document must be a str or a list of str, "
                             f"got {document!r}")
    return documents


class FastTextClassifier(BaseEstimator, ClassifierMixin):
    """The fastText linear text classifier (Joulin et al., 2016).

    The source is Joulin, Grave, Bojanowski and Mikolov (2016), "Bag of Tricks
    for Efficient Text Classification". The vectors of the words of a document,
    of its word n-grams and of the letter n-grams of its words are averaged, and
    a softmax layer on the average gives the class. Both layers learn by
    stochastic gradient descent with a learning rate that falls linearly to
    zero. Use it for intent, language or topic labels of short texts.

    A document is a string, split at white space, or a list of words. No case is
    folded and no punctuation is removed. Word and letter n-grams have no
    vocabulary: a hash puts each one into one of ``bucket`` rows. A model with
    n-grams holds all ``bucket`` rows of ``dim`` numbers, 80 MB with the
    defaults. The letter n-grams of ``<word>`` give a vector to a part of a word
    that training never saw, which helps with spelling errors and with language
    identification. The paper of the classifier does not have them. They are
    those of Bojanowski, Grave, Joulin and Mikolov (2016), "Enriching Word
    Vectors with Subword Information", which the fastText tool also gives to its
    classifier. They are off when ``max_n`` is 0, as in that tool. As in that
    tool, each document ends with the word ``</s>``, so that an empty document
    has a prediction.

    Differences from the paper: the loss is the full softmax only (no
    hierarchical softmax, so the cost of a step grows with the number of
    classes), and training uses one thread. Differences from the tool: the
    learning rate falls after each document, not after a count of words; the
    documents are shuffled in each epoch unless ``shuffle`` is False; ``bucket``
    is much smaller than the default of the tool, to fit in memory; a string is
    split with ``str.split``, which also splits at Unicode spaces that the tool
    keeps in a word; and ``min_count`` never drops ``</s>``, which the tool
    drops when it has fewer documents than ``min_count``.
    """

    _estimator_tags = {"input": "text"}

    def __init__(self, dim=100, epochs=5, lr=0.1, word_ngrams=1, min_n=0,
                 max_n=0, bucket=100000, min_count=1, shuffle=True,
                 random_state=None):
        self.dim = dim
        self.epochs = epochs
        self.lr = lr
        self.word_ngrams = word_ngrams
        self.min_n = min_n
        self.max_n = max_n
        self.bucket = bucket
        self.min_count = min_count
        self.shuffle = shuffle
        self.random_state = random_state

    def _check_params(self):
        for name in ("dim", "epochs", "word_ngrams", "bucket", "min_count"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)!r}")
        if not self.lr > 0:
            raise ValueError(f"lr must be positive, got {self.lr!r}")
        if self.max_n != 0 and not 1 <= self.min_n <= self.max_n:
            raise ValueError("letter n-grams need 1 <= min_n <= max_n, or max_n=0; "
                             f"got min_n={self.min_n!r}, max_n={self.max_n!r}")

    def _word_rows(self, word):
        """The rows of one word: its own row and those of its letter n-grams."""
        rows = [self.vocabulary_[word]] if word in self.vocabulary_ else []
        if self.max_n == 0 or word == _END:
            return rows
        marked = "<" + word + ">"
        for start in range(len(marked)):
            for n in range(self.min_n, min(self.max_n, len(marked) - start) + 1):
                # a boundary mark alone is not a feature
                if n == 1 and start in (0, len(marked) - 1):
                    continue
                gram = marked[start:start + n]
                rows.append(len(self.vocabulary_) + _hash(gram) % self.bucket)
        return rows

    def _features(self, words, cache):
        """The rows of ``input_vectors_`` that one document averages."""
        words = words + [_END]
        rows = []
        for word in words:
            if word not in cache:
                cache[word] = self._word_rows(word)
            rows.extend(cache[word])
        if self.word_ngrams > 1:
            # fastText mixes the word hashes as signed 32-bit numbers, modulo 2**64
            hashes = [_hash(word) for word in words]
            hashes = [h - (1 << 32) if h >= 1 << 31 else h for h in hashes]
            for i, h in enumerate(hashes):
                for following in hashes[i + 1:i + self.word_ngrams]:
                    h = (h * _WORD_NGRAM_PRIME + following) % (1 << 64)
                    rows.append(len(self.vocabulary_) + h % self.bucket)
        return np.array(rows, dtype=np.intp)

    def fit(self, X, y):
        self._check_params()
        documents = _split(X)
        # numpy would turn a NaN beside text into the label "nan"
        given, y = y, np.asarray(y)
        if y.ndim != 1:
            raise ValueError(f"y must be 1-D, got shape {y.shape}")
        if len(documents) != len(y):
            raise ValueError(f"X has {len(documents)} documents but y has {len(y)} labels")
        if not documents:
            raise ValueError("fit needs at least one document")
        if any(label is None or label != label for label in given):   # None or NaN
            raise ValueError("y holds a missing label")
        self.classes_, target = np.unique(y, return_inverse=True)

        counts = {}
        for words in documents:
            for word in words + [_END]:
                counts[word] = counts.get(word, 0) + 1
        kept = sorted(word for word, c in counts.items()
                      if c >= self.min_count or word == _END)
        self.vocabulary_ = {word: row for row, word in enumerate(kept)}
        hashed = self.bucket if self.word_ngrams > 1 or self.max_n else 0

        rng = check_random_state(self.random_state)
        A = rng.uniform(-1.0 / self.dim, 1.0 / self.dim,
                        (len(kept) + hashed, self.dim))
        B = np.zeros((len(self.classes_), self.dim))

        cache = {}
        bags = []
        for words in documents:
            # a row that occurs r times counts r times in the average
            rows, repeats = np.unique(self._features(words, cache), return_counts=True)
            bags.append((rows, repeats, repeats.sum()))

        n_steps = self.epochs * len(bags)
        step = 0
        for _ in range(self.epochs):
            order = rng.permutation(len(bags)) if self.shuffle else range(len(bags))
            for i in order:
                rows, repeats, length = bags[i]
                lr = self.lr * (1.0 - step / n_steps)
                hidden = repeats @ A[rows] / length
                error = _softmax(B @ hidden)
                error[target[i]] -= 1.0
                grad_hidden = error @ B              # before B changes
                B -= lr * np.outer(error, hidden)
                A[rows] -= np.outer(repeats, lr * grad_hidden / length)
                step += 1
        if not (np.isfinite(A).all() and np.isfinite(B).all()):
            raise ValueError("training diverged; use a smaller lr")
        self.input_vectors_ = A
        self.output_vectors_ = B
        return self

    def predict_proba(self, X):
        """The probability of each class of ``classes_`` for each document."""
        check_is_fitted(self, "input_vectors_")
        documents = _split(X)
        hidden = np.zeros((len(documents), self.input_vectors_.shape[1]))
        cache = {}
        for i, words in enumerate(documents):
            hidden[i] = self.input_vectors_[self._features(words, cache)].mean(axis=0)
        return _softmax(hidden @ self.output_vectors_.T)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]


__all__ = ["FastTextClassifier"]
