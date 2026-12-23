"""CTC prefix beam search, with a language model and phrase boosting.

A CTC network gives the probability of each label at each frame. Many frame paths
collapse to one label sequence, so the decoder keeps label sequences (prefixes)
and adds up the paths of each one. It needs two sums per prefix: the paths that
end in a blank and the paths that end in a label. Only the second kind merges with
a repeat of the last label; only after the first kind is a repeat a new letter.

The score of a prefix is its CTC log-probability plus a bonus that depends on its
text alone, so a beam that holds every prefix gives the exact best sequence.
"""
import math

import numpy as np

from ..autograd import Tensor
from ..base import BaseEstimator


class CTCBeamSearch(BaseEstimator):
    """Decode CTC log-probabilities into the most probable label sequences.

    Graves, 2012, "Supervised Sequence Labelling with Recurrent Neural Networks",
    section 7.5 (prefix search), and Hannun, Maas, Jurafsky and Ng, 2014,
    "First-pass large vocabulary continuous speech recognition using
    bi-directional recurrent DNNs", algorithm 1 (prefix beam search). Use it in
    place of ``ctc_greedy_decode`` when the text must follow a language model or
    hold names that the network rarely heard, such as songs or rooms.

    ``log_probs`` is ``(n_frames, n_labels)``, natural logarithms, one utterance.
    ``alphabet`` holds the text of each label (a string, or a list whose entries
    may be subwords; the entry of ``blank`` is not used). Without it the output is
    a list of label numbers. A word ends at ``separator``.

    ``language_model`` gives the probability of each complete word. It is an
    object with ``prob(previous_word, word)``, such as ``KneserNeyLM``, or a
    function ``f(previous_words, word)`` that returns a natural
    log-probability. It adds ``lm_weight * log p + word_score`` for each word.
    For an object, the word before the first one is "<s>": fit a bigram model on
    lists of words that start with "<s>", or it does not know how a sentence
    starts. A probability below 1e-10 counts as 1e-10.

    ``phrases`` is a list of strings, in the letters of ``alphabet``, to favour.
    Each character of a phrase found as whole words adds ``phrase_score``.
    While a phrase is incomplete it gets the same bonus, which it loses if it
    does not complete (the idea of Zhao et al., 2019, "Shallow-fusion end-to-end
    contextual biasing", without its transducers).

    A phrase of ``n`` characters can replace another word that the network finds
    up to ``n * phrase_score`` more probable (natural logarithm), also when
    nobody said the phrase. A higher score finds more names and invents more of
    them: at 2, a name of six letters wins over a clear word that differs in one
    letter. The default was measured on synthetic frames, not on the output of a
    speech network, so tune it on your own recordings.

    Deviations from Hannun et al.: the word bonus is added per word, not as
    ``|words| ** beta``, which is 0 with no word. The last word counts at the end
    even with no separator. The misprints of algorithm 1 in the update of a
    repeated label are corrected, as the CTC rule requires.

    A beam of width 1 is not ``ctc_greedy_decode``: it adds up paths and the
    greedy decoder takes one path. ``min_log_prob`` skips labels below it in a
    frame, which is faster and no longer exact.

    ``decode`` reads one utterance and ends a running stream. ``partial_decode``
    reads the next frames of a stream and ``reset`` starts a new one.
    ``nupyml.save`` keeps the stream only if it can store the parameters: it
    refuses a language model that is a ``KneserNeyLM`` or a function of your own
    (``pickle`` keeps a ``KneserNeyLM``). ``fit`` learns nothing but the
    number of labels, and starts a new stream.
    """

    def __init__(self, beam_width=100, blank=0, alphabet=None, separator=" ",
                 language_model=None, lm_weight=0.5, word_score=0.0, phrases=None,
                 phrase_score=0.5, min_log_prob=-np.inf):
        self.beam_width = beam_width
        self.blank = blank
        self.alphabet = alphabet
        self.separator = separator
        self.language_model = language_model
        self.lm_weight = lm_weight
        self.word_score = word_score
        self.phrases = phrases
        self.phrase_score = phrase_score
        self.min_log_prob = min_log_prob

    def fit(self, X, y=None):
        """Take the number of labels from ``X``, ``(n_frames, n_labels)``."""
        self.n_features_in_ = self._check(X).shape[1]
        return self.reset()

    def reset(self):
        """Start a new stream."""
        if self.beam_width < 1:
            raise ValueError("beam_width must be at least 1")
        uses_text = self.language_model is not None or self.phrases is not None
        if uses_text and self.alphabet is None:
            raise ValueError("a language model and phrases need an alphabet")
        if isinstance(self.phrases, str):
            raise ValueError("phrases must be a list of strings")
        letters = set() if self.phrases is None else set().union(
            *(label for k, label in enumerate(self.alphabet) if k != self.blank))
        for phrase in self.phrases or ():
            if not set(phrase) <= letters:
                raise ValueError(f"the phrase {phrase!r} has a character that is "
                                 "not in the alphabet")
        self.n_labels_ = None
        self.prefixes_ = [()]
        self.blank_ends_ = np.zeros(1)
        self.label_ends_ = np.full(1, -np.inf)
        # per prefix: word, words, length, bonus of the words, open phrase
        # matches as (start, text), covered character spans
        self.states_ = [("", (), 0, 0.0, ((0, ""),), ())] if uses_text else None
        return self

    def decode(self, log_probs):
        """The best output for one utterance."""
        return self.reset()._advance(log_probs).hypotheses(1)[0][0]

    def partial_decode(self, log_probs):
        """The best output so far, after the next frames of the stream."""
        if not hasattr(self, "prefixes_"):
            self.reset()
        self._advance(log_probs)
        return self._output(self.prefixes_[0])

    def hypotheses(self, n=None):
        """``(output, score)`` pairs of the stream as if it ended here, best first."""
        scores = np.logaddexp(self.blank_ends_, self.label_ends_)
        if self.states_ is not None:
            phrases = frozenset(self.phrases or ())
            scores = scores + [self._final_bonus(s, phrases) for s in self.states_]
        order = np.argsort(-scores, kind="stable")[:n]
        return [(self._output(self.prefixes_[i]), float(scores[i])) for i in order]

    def _output(self, prefix):
        if self.alphabet is None:
            return list(prefix)
        return "".join(self.alphabet[k] for k in prefix)

    def _check(self, log_probs):
        data = log_probs.data if isinstance(log_probs, Tensor) else log_probs
        data = np.asarray(data, dtype=float)
        if data.ndim != 2:
            raise ValueError("log_probs must be (n_frames, n_labels)")
        if np.isnan(data).any():
            raise ValueError("log_probs holds NaN")
        if self.alphabet is not None and len(self.alphabet) != data.shape[1]:
            raise ValueError(f"the alphabet has {len(self.alphabet)} labels, "
                             f"log_probs has {data.shape[1]}")
        if not 0 <= self.blank < data.shape[1]:
            raise ValueError(f"blank must be a label from 0 to {data.shape[1] - 1}")
        return data

    def _advance(self, log_probs):
        data = self._check(log_probs)
        if self.n_labels_ not in (None, data.shape[1]):
            raise ValueError(f"the stream has {self.n_labels_} labels, "
                             f"this block has {data.shape[1]}")
        self.n_labels_ = data.shape[1]
        phrases = frozenset(self.phrases or ())
        starts = frozenset(p[:i] for p in phrases for i in range(len(p) + 1))
        for frame in data:
            self._step(frame, phrases, starts)
        return self

    def _step(self, frame, phrases, starts):
        prefixes, blank_ends, label_ends = (self.prefixes_, self.blank_ends_,
                                            self.label_ends_)
        labels = np.flatnonzero(frame >= self.min_log_prob)
        labels = labels[labels != self.blank]
        n, m = len(prefixes), len(labels)
        total = np.logaddexp(blank_ends, label_ends)
        last = np.array([p[-1] if p else -1 for p in prefixes])

        # the prefix stays: a blank, or a repeat that merges with its last label
        stay_blank = total + frame[self.blank]
        stay_label = np.where(last >= 0, label_ends + frame[last], -np.inf)
        # the prefix grows; a repeat of the last label needs a blank before it
        grow = np.where(last[:, None] == labels, blank_ends[:, None],
                        total[:, None]) + frame[labels]
        # a grown prefix that is in the beam already is one prefix, not two
        row = {p: i for i, p in enumerate(prefixes)}
        column = {int(k): j for j, k in enumerate(labels)}
        for i, p in enumerate(prefixes):
            if p and p[:-1] in row and p[-1] in column:
                parent, j = row[p[:-1]], column[p[-1]]
                stay_label[i] = np.logaddexp(stay_label[i], grow[parent, j])
                grow[parent, j] = -np.inf

        score = np.concatenate((np.logaddexp(stay_blank, stay_label), grow.ravel()))
        grown = {}
        if self.states_ is not None:
            score[:n] += [self._open_bonus(s) for s in self.states_]
            for c in np.flatnonzero(score[n:] > -np.inf) + n:
                parent, j = divmod(int(c) - n, m)
                state = self.states_[parent]
                for char in self.alphabet[labels[j]]:
                    state = self._read(state, char, phrases, starts)
                grown[int(c)] = state
                score[c] += self._open_bonus(state)

        keep = np.argsort(-score, kind="stable")[:self.beam_width]
        keep = keep[(score[keep] > -np.inf) | (keep == keep[0])]
        new_prefixes, new_blank, new_label, new_states = [], [], [], []
        for c in keep.tolist():
            if c < n:
                new_prefixes.append(prefixes[c])
                new_blank.append(stay_blank[c])
                new_label.append(stay_label[c])
                if self.states_ is not None:
                    new_states.append(self.states_[c])
            else:
                parent, j = divmod(c - n, m)
                new_prefixes.append(prefixes[parent] + (int(labels[j]),))
                new_blank.append(-np.inf)
                new_label.append(grow[parent, j])
                if self.states_ is not None:
                    new_states.append(grown[c])
        self.prefixes_ = new_prefixes
        self.blank_ends_ = np.array(new_blank)
        self.label_ends_ = np.array(new_label)
        if self.states_ is not None:
            self.states_ = new_states

    def _word_bonus(self, words, word):
        if self.language_model is None:
            return self.word_score
        if callable(self.language_model):
            log_p = self.language_model(words, word)
        else:
            previous = words[-1] if words else "<s>"
            log_p = math.log(max(self.language_model.prob(previous, word), 1e-10))
        return self.lm_weight * log_p + self.word_score

    def _read(self, state, char, phrases, starts):
        word, words, length, bonus, matches, spans = state
        if char == self.separator:
            if word:
                bonus += self._word_bonus(words, word)
                words += (word,)
            for start, text in matches:
                if text in phrases:
                    spans = _add_span(spans, start, length)
                    break
            word = ""
        else:
            word += char
        matches = tuple((start, text + char) for start, text in matches
                        if text + char in starts)
        length += 1
        if char == self.separator and phrases:
            matches += ((length, ""),)
        return word, words, length, bonus, matches, spans

    def _open_bonus(self, state):
        """Bonus during the stream: an unfinished phrase counts until it fails."""
        _, _, length, bonus, matches, spans = state
        for start, text in matches:         # the first is the longest
            if text:
                spans = _add_span(spans, start, length)
                break
        return bonus + self.phrase_score * sum(b - a for a, b in spans)

    def _final_bonus(self, state, phrases):
        word, words, length, bonus, matches, spans = state
        if word:
            bonus += self._word_bonus(words, word)
        for start, text in matches:
            if text in phrases:
                spans = _add_span(spans, start, length)
                break
        return bonus + self.phrase_score * sum(b - a for a, b in spans)


def _add_span(spans, start, end):
    """Merge ``[start, end)`` into disjoint spans; ``end`` is the newest position."""
    for a, b in spans:
        if b > start:
            start = min(start, a)
    return tuple(s for s in spans if s[1] <= start) + ((start, end),)


__all__ = ["CTCBeamSearch"]
