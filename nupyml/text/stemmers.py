"""Stemmers: cut the endings off a word, so that its forms count as one."""
import unicodedata

from ._rslp_rules import STEPS


def _rslp_step(word, name):
    smallest, endings, whole, rules = STEPS[name]
    if len(word) < smallest or (endings and not word.endswith(endings)):
        return word
    for suffix, shortest_stem, replacement, exceptions in rules:
        cut = len(word) - len(suffix)
        if cut < shortest_stem or not word.endswith(suffix):
            continue
        listed = exceptions.split()
        if (word in listed) if whole else word.endswith(tuple(listed)):
            continue
        return word[:cut] + replacement
    return word


def rslp_stem(word):
    """The RSLP stem of a Portuguese word (Orengo and Huyck, 2001).

    "A Stemming Algorithm for the Portuguese Language". Eight steps remove the
    plural, the adverb ending, the feminine, the augmentative or diminutive, then a
    noun ending, else a verb ending, else the last vowel, and then the accents. Use
    it to match Portuguese words by their root when there is little data to learn
    from. A stem need not be a word. The word is read in lower case, and it must
    have its accents: the rules look for "ões", not "oes".

    RSLP was made for Brazilian Portuguese, and it misses some forms of European
    Portuguese: "cantámos" gives "cantam" while "cantamos" gives "cant", and
    "acção" gives "acc" while "ação" gives "acao".

    The rules (file ``portuguese.rslp``) and their order are those of the
    ``PortugueseStemmer`` of Apache Lucene, under the Apache License 2.0.
    NLTK's ``RSLPStemmer`` applies the steps in another order, keeps the accents
    and differs on some words.
    """
    word = unicodedata.normalize("NFC", word.lower())
    for name in ("plural", "adverb", "feminine", "augmentative"):
        word = _rslp_step(word, name)
    for name in ("noun", "verb", "vowel"):
        stem = _rslp_step(word, name)
        if stem != word:
            word = stem
            break
    return "".join(c for c in unicodedata.normalize("NFD", word)
                   if not unicodedata.combining(c))


def _consonants(word):
    """For each letter, whether it is a consonant: "y" is one unless it follows one."""
    flags = []
    for c in word:
        flags.append(not (c in "aeiou" or (c == "y" and flags and flags[-1])))
    return flags


def _measure(stem):
    """The number m of vowel-consonant sequences in ``[C](VC)^m[V]``."""
    flags = _consonants(stem)
    return sum(b and not a for a, b in zip(flags, flags[1:]))


def _has_vowel(stem):
    return not all(_consonants(stem))


def _double_consonant(stem):
    return len(stem) > 1 and stem[-1] == stem[-2] and _consonants(stem)[-1]


def _short_syllable(stem):
    """Whether the stem ends consonant-vowel-consonant, the last not w, x or y."""
    return (_consonants(stem)[-3:] == [True, False, True]
            and stem[-1] not in "wxy")


def _pairs(table):
    return tuple(tuple(pair.split(":")) for pair in table.split())


# longer endings come first: only the longest ending that matches is tried
_STEP_1A = _pairs("sses:ss ies:i ss:ss s:")
_STEP_2 = _pairs(
    "ational:ate ization:ize iveness:ive fulness:ful ousness:ous biliti:ble "
    "tional:tion ation:ate alism:al aliti:al iviti:ive ousli:ous entli:ent "
    "enci:ence anci:ance izer:ize abli:able alli:al ator:ate eli:e")
_STEP_3 = _pairs("icate:ic ative: alize:al iciti:ic ical:ic ness: ful:")
_STEP_4 = ("ement ance ence able ible ment ant ent ion ism ate iti ous ive ize "
           "al er ic ou").split()


def _replace(word, rules, smallest_measure):
    for suffix, replacement in rules:
        if word.endswith(suffix):
            stem = word[:-len(suffix)]
            return stem + replacement if _measure(stem) >= smallest_measure else word
    return word


def porter_stem(word):
    """The Porter stem of an English word (Porter, 1980).

    "An algorithm for suffix stripping". Five steps of rules remove endings while
    what stays is long enough, counted in vowel-consonant sequences. Use it to
    match English words by their root in search and text classification. A stem
    need not be a word. The word is read in lower case.

    This is the algorithm of the paper. Porter's later programs change some rules
    ("bli", "logi", words of one or two letters), and so does NLTK by default.
    """
    word = word.lower()
    word = _replace(word, _STEP_1A, 0)

    if word.endswith("eed"):
        word = _replace(word, (("eed", "ee"),), 1)
    else:
        for suffix in ("ed", "ing"):
            stem = word[:-len(suffix)]
            if word.endswith(suffix) and _has_vowel(stem):
                word = stem
                if word.endswith(("at", "bl", "iz")):
                    word += "e"
                elif _double_consonant(word) and word[-1] not in "lsz":
                    word = word[:-1]
                elif _measure(word) == 1 and _short_syllable(word):
                    word += "e"
                break

    if word.endswith("y") and _has_vowel(word[:-1]):
        word = word[:-1] + "i"
    word = _replace(word, _STEP_2, 1)
    word = _replace(word, _STEP_3, 1)

    for suffix in _STEP_4:
        if word.endswith(suffix):
            stem = word[:-len(suffix)]
            if _measure(stem) > 1 and (suffix != "ion" or stem.endswith(("s", "t"))):
                word = stem
            break

    if word.endswith("e"):
        stem = word[:-1]
        if _measure(stem) > 1 or (_measure(stem) == 1 and not _short_syllable(stem)):
            word = stem
    if word.endswith("ll") and _measure(word) > 1:
        word = word[:-1]
    return word


__all__ = ["rslp_stem", "porter_stem"]
