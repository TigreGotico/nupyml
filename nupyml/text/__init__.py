"""Text and language: smoothing, extractive summarisation, keywords, tagging.

Classic NLP algorithms that are neither topic models (see ``topic``) nor
embeddings (see ``embed``):

* ``KneserNeyLM`` -- the n-gram smoothing that actually works, built on how many
  DIFFERENT contexts a word completes, not just how often it appears.
* ``ModifiedKneserNeyLM`` -- a model of any order with three discounts at
  each order.
* ``TextRank`` / ``LexRank`` -- summarise by running PageRank over a graph of
  sentences: the central sentences are the summary.
* ``rake_keywords`` -- extract keyphrases with no training, from word co-occurrence
  within phrases.
* ``FastTextClassifier`` -- label short texts from an average of word and letter
  vectors.
"""
from .kneser_ney_lm import KneserNeyLM
from .modified_kneser_ney_lm import ModifiedKneserNeyLM
from .text_rank import TextRank
from .lex_rank import LexRank
from .rake_keywords import rake_keywords
from .unigram_tokenizer import UnigramTokenizer
from .beam_search import beam_search
from .word_movers_distance import word_movers_distance
from .bleu import bleu
from .rouge_n import rouge_n
from .rouge_l import rouge_l
from .text_tiling import text_tiling
from .pmi_collocations import pmi_collocations
from .spell_corrector import SpellCorrector
from .chrf import chrf
from .meteor import meteor
from .translation_edit_rate import translation_edit_rate
from .plsa import PLSA
from .aho_corasick import AhoCorasick
from .phonetic import soundex, metaphone
from .phone_distance import (ipa_segments, phone_distance, phonetic_distance,
                             nearest_names)
from .yake import yake_keywords
from .langid import LanguageDetector
from .good_turing import good_turing_smoothing
from .stemmers import rslp_stem, porter_stem
from .sound_keys import cologne_phonetics, nysiis
from .double_metaphone import double_metaphone
from .term_statistics import log_likelihood_ratio, log_odds_dirichlet, c_value
from .suffix_array import suffix_array, find_ngram
from .lesk import simplified_lesk
from .luhn import luhn_scores, luhn_summary
from .c99 import c99
from .byte_ngram_langid import LangID
from .snowball import snowball_stem
from .heli import HeLI
from .number_words import number_to_words, words_to_number
from .compression import GzipClassifier, normalized_compression_distance
from .levenshtein_automaton import LevenshteinAutomaton, LevenshteinDictionary
from .fast_text_classifier import FastTextClassifier
from .decision_list import YarowskyDecisionList

__all__ = ["KneserNeyLM", "ModifiedKneserNeyLM", "TextRank", "LexRank", "rake_keywords",
           "UnigramTokenizer", "beam_search", "word_movers_distance",
           "bleu", "rouge_n", "rouge_l",
           "text_tiling", "pmi_collocations", "SpellCorrector", "chrf",
           "meteor", "translation_edit_rate",
           "PLSA", "AhoCorasick", "soundex", "metaphone", "yake_keywords",
           "LanguageDetector", "good_turing_smoothing",
           "rslp_stem", "porter_stem",
           "cologne_phonetics", "nysiis", "double_metaphone",
           "log_likelihood_ratio", "log_odds_dirichlet", "c_value",
           "suffix_array", "find_ngram",
           "simplified_lesk", "luhn_scores", "luhn_summary", "c99", "LangID",
           "snowball_stem", "HeLI",
           "number_to_words", "words_to_number",
           "GzipClassifier", "normalized_compression_distance",
           "ipa_segments", "phone_distance", "phonetic_distance", "nearest_names",
           "LevenshteinAutomaton", "LevenshteinDictionary",
           "FastTextClassifier", "YarowskyDecisionList"]
