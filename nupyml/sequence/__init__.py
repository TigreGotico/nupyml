"""Sequence models and sequence distances: structure in ordered symbols.

Two problems that both refuse to treat a sequence as a bag of independent items:

* **Labelling.** Tag every element of a sequence, where the tags depend on each
  other -- ``crf.py``, the structured perceptron, the MEMM and the HMM tagger,
  with ``HashedLinearTagger`` as the baseline without a chain and ``BrillTagger``
  as the tagger of ordered correction rules (``nltk_format.py`` moves it to and
  from NLTK). A word's part of
  speech depends on its neighbours' tags, so the labels must be decided jointly,
  not one at a time. Every tagger takes sentences of hashed feature ids, sparse
  rows or dense rows (see ``_base.py``), and the dynamic programs are in
  ``_chain.py``.
* **Comparing.** Measure how far apart two sequences are when they may be
  stretched, shifted, or edited relative to each other -- ``distance.py``: dynamic
  time warping and the edit distances. A plain element-wise comparison fails the
  moment the sequences are misaligned, which is almost always.

Both rest on DYNAMIC PROGRAMMING: an exponential space of alignments or label
sequences, collapsed to a polynomial table because the optimal solution
decomposes into optimal sub-solutions. It is the same engine as the HMM's
forward-backward and Viterbi, and recognising it recur is most of the point.
"""
from .brill import BrillTagger, default_templates
from .crf import LinearChainCRF
from .hmm_tagger import HMMTagger
from .linear import HashedLinearTagger
from .memm import MEMM
from .nltk_format import NltkVocabulary, from_nltk, to_nltk
from .perceptron import StructuredPerceptron
from .distance import (dtw_distance, dtw_path, levenshtein, damerau_levenshtein,
                       hamming, jaro, jaro_winkler, longest_common_subsequence,
                       needleman_wunsch)

__all__ = [
    "LinearChainCRF", "StructuredPerceptron", "MEMM", "HashedLinearTagger",
    "HMMTagger", "BrillTagger", "default_templates",
    "NltkVocabulary", "from_nltk", "to_nltk",
    "dtw_distance", "dtw_path", "levenshtein", "damerau_levenshtein",
    "hamming", "jaro", "jaro_winkler", "longest_common_subsequence",
    "needleman_wunsch",
]
