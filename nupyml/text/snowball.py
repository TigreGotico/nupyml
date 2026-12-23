"""The Snowball stemmers of six languages, on one engine of regions and tables.

A Snowball rule removes or replaces the longest suffix of a table, when the suffix
starts inside a region of the word. R1 is what follows the first non-vowel that
comes after a vowel, R2 is the R1 of R1, and RV (Romance languages) starts near
the second vowel. The tables are in ``_snowball_rules``.

The algorithms are those of Martin Porter and the Snowball project,
https://snowballstem.org, translated from its ``.sbl`` programs under the
3-clause BSD licence:

Copyright (c) 2001, Dr Martin Porter
Copyright (c) 2004,2005, Richard Boulton
Copyright (c) 2013, Yoshiki Shibukawa
Copyright (c) 2006-2025, Olly Betts
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

  1. Redistributions of source code must retain the above copyright notice,
     this list of conditions and the following disclaimer.
  2. Redistributions in binary form must reproduce the above copyright notice,
     this list of conditions and the following disclaimer in the documentation
     and/or other materials provided with the distribution.
  3. Neither the name of the Snowball project nor the names of its contributors
     may be used to endorse or promote products derived from this software
     without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""
import re
import unicodedata

from . import _snowball_rules as rules


class _Word:
    """A word and the start of each of its regions."""

    def __init__(self, text, vowels):
        self.text = text
        self.vowels = vowels
        self.start = {None: 0, "R1": len(text), "R2": len(text), "RV": len(text)}

    def after(self, position, vowel):
        """The position after the first vowel (or non-vowel) from ``position``."""
        for i in range(position, len(self.text)):
            if (self.text[i] in self.vowels) is vowel:
                return i + 1
        return None

    def mark_r1_r2(self, r1=None):
        """R1 and R2: each starts after the next vowel and non-vowel."""
        position = 0
        for name in ("R1", "R2"):
            if name == "R1" and r1 is not None:
                position = r1
            else:
                position = self.after(position, True)
                if position is not None:
                    position = self.after(position, False)
            if position is None:
                return
            self.start[name] = position

    def mark_rv(self):
        """RV of Spanish, Italian and Portuguese."""
        text = self.text
        if len(text) < 2:
            return
        first, second = text[0] in self.vowels, text[1] in self.vowels
        if not second:
            position = self.after(2, True)
        elif first:
            position = self.after(2, False)
        else:
            position = 3 if len(text) > 2 else None
        if position is not None:
            self.start["RV"] = position

    def ends(self, suffix, region=None):
        """Whether the word ends with ``suffix``, and ``suffix`` is in ``region``."""
        return (self.text.endswith(suffix)
                and len(self.text) - len(suffix) >= self.start[region])

    def cut(self, suffix, replacement=""):
        self.text = self.text[:len(self.text) - len(suffix)] + replacement

    def longest(self, table, limit=None):
        """The longest suffix of ``table`` that the word ends with, inside ``limit``."""
        for n in range(len(self.text) - self.start[limit], 0, -1):
            if self.text[-n:] in table:
                return self.text[-n:]
        return None

    def apply(self, table, limit=None):
        """Apply the rule of the longest suffix; no shorter suffix is tried.

        A rule is ``(alternatives, then, before)``: the first alternative
        ``(region, replacement)`` whose region holds the suffix is used, when
        ``before`` accepts the word without the suffix. ``then`` is a table to
        try on the result.
        """
        suffix = self.longest(table, limit)
        if suffix is None:
            return False
        alternatives, then, before = table[suffix]
        stem = self.text[:-len(suffix)]
        if before is not None and not before(self, stem):
            return False
        for region, replacement in alternatives:
            if self.ends(suffix, region):
                self.cut(suffix, replacement)
                if then is not None:
                    self.apply(then)
                return True
        return False


def _romance(word, vowels):
    w = _Word(word, vowels)
    w.mark_r1_r2()
    w.mark_rv()
    return w


def _portuguese(word):
    w = _romance(word.replace("ã", "a~").replace("õ", "o~"), rules.PT_VOWELS)
    if w.apply(rules.PT_STANDARD) or w.apply(rules.PT_VERB, limit="RV"):
        if w.ends("ci") and w.ends("i", "RV"):
            w.cut("i")
    else:
        w.apply(rules.PT_RESIDUAL)
    final = w.longest(rules.PT_FINAL)
    if final == "ç":
        w.cut("ç", "c")
    elif final and w.ends(final, "RV"):
        w.cut(final)
        for pair in ("gu", "ci"):
            if w.ends(pair) and w.ends(pair[1], "RV"):
                w.cut(pair[1])
    return w.text.replace("a~", "ã").replace("o~", "õ")


def _spanish(word):
    w = _romance(word, rules.ES_VOWELS)
    pronoun = w.longest(rules.ES_PRONOUNS)
    if pronoun:
        stem = _Word(w.text[:-len(pronoun)], rules.ES_VOWELS)
        verb = stem.longest(rules.ES_BEFORE_PRONOUN)
        if (verb and len(stem.text) - len(verb) >= w.start["RV"]
                and (verb != "yendo" or stem.text.endswith("uyendo"))):
            w.text = stem.text[:-len(verb)] + rules.ES_BEFORE_PRONOUN[verb]
    if not w.apply(rules.ES_STANDARD):
        y = w.longest(rules.ES_Y_VERB, limit="RV")
        if y and w.text[:-len(y)].endswith("u"):
            w.cut(y)
        else:
            verb = w.longest(rules.ES_VERB, limit="RV")
            if verb:
                w.cut(verb)
                if rules.ES_VERB[verb] and w.ends("gu"):
                    w.cut("u")
    final = w.longest(rules.ES_RESIDUAL)
    if final and w.ends(final, "RV"):
        w.cut(final)
        if final in ("e", "é") and w.ends("gu") and w.ends("u", "RV"):
            w.cut("u")
    return w.text.translate(rules.ES_ACCENTS)


def _italian(word):
    elision = next((e for e in rules.IT_ELISIONS
                    if word.startswith(e) and len(word) > len(e)), "")
    word = word[len(elision):].translate(rules.IT_ACCENTS).replace("qu", "qU")
    word = re.sub(rules.IT_BETWEEN_VOWELS, lambda m: m[0].upper(), word)
    w = _romance(word, rules.IT_VOWELS)
    if word.startswith("divan"):
        w.start["RV"] = 5
    pronoun = w.longest(rules.IT_PRONOUNS)
    if pronoun:
        stem = w.text[:-len(pronoun)]
        verb = next((v for v in ("ando", "endo", "ar", "er", "ir")
                     if stem.endswith(v)), None)
        if verb and len(stem) - len(verb) >= w.start["RV"]:
            w.text = stem if verb.endswith("o") else stem + "e"
    if not w.apply(rules.IT_STANDARD):
        verb = w.longest(rules.IT_VERB, limit="RV")
        if verb:
            w.cut(verb)
    if w.text and w.text[-1] in rules.IT_FINAL and w.ends(w.text[-1], "RV"):
        w.cut(w.text[-1])
        if w.ends("i", "RV"):
            w.cut("i")
    if w.text.endswith(("ch", "gh")) and w.ends(w.text[-2:], "RV"):
        w.cut("h")
    return w.text.lower()


def _french_marks(word):
    """Write the letters that act as consonants in upper case, left to right."""
    vowels, i = rules.FR_VOWELS, 0
    while i < len(word):
        c, after = word[i], word[i + 1:i + 3]
        if c in vowels and len(after) == 2 and after[0] in "ui" and after[1] in vowels:
            word = word[:i + 1] + after[0].upper() + word[i + 2:]
        elif c in vowels and after[:1] == "y":
            word = word[:i + 1] + "Y" + word[i + 2:]
        elif c in "ëï":
            word = word[:i] + ("He" if c == "ë" else "Hi") + word[i + 1:]
        elif c == "y" and after[:1] and after[0] in vowels:
            word = word[:i] + "Y" + word[i + 1:]
        elif c == "q" and after[:1] == "u":
            word = word[:i + 1] + "U" + word[i + 2:]
        else:
            i += 1
    return word


def _french_verb(w):
    """The verb endings of French, tried when no noun ending was removed."""
    suffix = w.longest(rules.FR_I_VERB, limit="RV")
    if suffix:
        stem = w.text[:-len(suffix)]
        if (len(stem) > w.start["RV"] and stem[-1] not in rules.FR_VOWELS
                and stem[-1] != "H"):
            w.cut(suffix)
            return True
    suffix = w.longest(rules.FR_VERB, limit="RV")
    if suffix is None:
        return False
    kind, stem = rules.FR_VERB[suffix], w.text[:-len(suffix)]
    if kind == "R2" and not w.ends(suffix, "R2"):
        return False
    if kind == "ais" and (stem.endswith(("auv", "épl"))
                          or (len(stem) == 3 and stem.endswith("al"))):
        return False
    w.cut(suffix)
    if kind == "e" and w.ends("e", "RV"):
        w.cut("e")
    return True


def _french(word):
    elision = re.match(r"(?:[cdjlmnstz]|qu)'(?=.)", word)
    if elision:
        word = word[elision.end():]
    w = _Word(_french_marks(word), rules.FR_VOWELS)
    w.mark_r1_r2()
    text = w.text
    if len(text) > 2 and text[0] in w.vowels and text[1] in w.vowels:
        rv = 3
    elif text.startswith(("par", "col", "tap")) or (
            text.startswith("ni") and text[2:3] and text[2] in w.vowels):
        rv = 3
    else:
        rv = w.after(1, True)
    if rv is not None:
        w.start["RV"] = rv

    if w.apply(rules.FR_STANDARD) or _french_special(w) or _french_verb(w):
        if w.text.endswith("Y"):
            w.cut("Y", "i")
        elif w.text.endswith("ç"):
            w.cut("ç", "c")
    else:
        if w.text.endswith("s"):
            stem = w.text[:-1]
            if stem.endswith("Hi") or (stem and stem[-1] not in "aiouès"):
                w.cut("s")
        suffix = w.longest(rules.FR_RESIDUAL, limit="RV")
        if suffix == "ion":
            stem = w.text[:-3]
            if w.ends("ion", "R2") and len(stem) > w.start["RV"] and stem[-1] in "st":
                w.cut(suffix)
        elif suffix:
            w.cut(suffix, rules.FR_RESIDUAL[suffix])

    if w.text.endswith(("enn", "onn", "ett", "ell", "eill")):
        w.cut(w.text[-1])
    text = re.sub(rf"[éè](?=[^{rules.FR_VOWELS}]+$)", "e", w.text)
    return text.replace("He", "ë").replace("Hi", "ï").replace("H", "").lower()


def _french_special(w):
    """Endings that change the word and still let the verb endings be tried."""
    suffix = w.longest(rules.FR_STANDARD_AND_SPECIAL)
    if suffix not in rules.FR_SPECIAL:
        return False
    stem = w.text[:-len(suffix)]
    if suffix in ("amment", "emment"):
        if w.ends(suffix, "RV"):
            w.cut(suffix, "ant" if suffix == "amment" else "ent")
    elif stem and stem[-1] in w.vowels and len(stem) > w.start["RV"]:
        w.cut(suffix)
    return False


def _german(word):
    word = re.sub(r"(?<=[aeiouyäöü])[uy](?=[aeiouyäöü])", lambda m: m[0].upper(), word)
    word = re.sub("ß|ae|oe|ue|qu", lambda m: rules.DE_SPELLINGS[m[0]], word)
    w = _Word(word, rules.DE_VOWELS)
    if len(word) >= 3:
        r1 = w.after(0, True)
        r1 = w.after(r1, False) if r1 is not None else None
        if r1 is not None:
            w.mark_r1_r2(r1)            # R2 starts from the unadjusted R1
            w.start["R1"] = max(r1, 3)

    suffix = w.longest(rules.DE_STEP_1)
    if w.apply(rules.DE_STEP_1) and suffix in ("e", "en", "es") and w.ends("niss"):
        w.cut("s")
    w.apply(rules.DE_STEP_2)
    w.apply(rules.DE_STEP_3)
    for suffix in ("'sch", "'s", "'"):
        if w.text.endswith(suffix):
            if len(w.text) - len(suffix) >= 2:
                w.cut(suffix)
            break
    return w.text.translate(rules.DE_ACCENTS).lower()


def _short_syllable(word):
    if word.endswith("past"):
        return True
    if len(word) == 2:
        return word[0] in "aeiouy" and word[1] not in "aeiouy"
    return (len(word) > 2 and word[-1] not in "aeiouywxY"
            and word[-2] in "aeiouy" and word[-3] not in "aeiouy")


def _english_step_1b(w):
    suffix = w.longest(rules.EN_STEP_1B)
    if suffix is None:
        return
    stem = w.text[:-len(suffix)]
    if suffix in ("eed", "eedly"):
        if w.ends(suffix, "R1") and stem not in ("proc", "exc", "succ"):
            w.cut(suffix, "ee")
        return
    if suffix == "ing":
        if len(stem) == 2 and stem[1] == "y" and stem[0] not in "aeiouy":
            w.text = stem[0] + "ie"
            return
        if stem in ("inn", "out", "cann", "herr", "earr", "even"):
            return
    if not any(c in "aeiouy" for c in stem):
        return
    w.text = stem
    if stem.endswith(("at", "bl", "iz")):
        w.text += "e"
    elif stem.endswith(rules.EN_DOUBLES):
        if not (len(stem) == 3 and stem[0] in "aeo"):
            w.text = stem[:-1]
    elif len(stem) == w.start["R1"] and _short_syllable(stem):
        w.text += "e"


def _english(word):
    if word in rules.EN_EXCEPTIONS:
        return rules.EN_EXCEPTIONS[word]
    if len(word) < 3:
        return word
    word = word.removeprefix("'")
    word = re.sub("^y|(?<=[aeiouy])y", "Y", word)
    w = _Word(word, "aeiouy")
    prefix = next((p for p in rules.EN_PREFIXES if word.startswith(p)), None)
    w.mark_r1_r2(len(prefix) if prefix else None)

    for suffix in ("'s'", "'s", "'"):
        if w.text.endswith(suffix):
            w.cut(suffix)
            break
    if w.text.endswith("sses"):
        w.cut("sses", "ss")
    elif w.text.endswith(("ied", "ies")):
        w.cut(w.text[-3:], "i" if len(w.text) > 4 else "ie")
    elif w.text.endswith("s") and not w.text.endswith(("us", "ss")):
        if any(c in "aeiouy" for c in w.text[:-2]):
            w.cut("s")
    _english_step_1b(w)
    if len(w.text) > 2 and w.text[-1] in "yY" and w.text[-2] not in "aeiouy":
        w.cut(w.text[-1], "i")
    w.apply(rules.EN_STEP_2)
    w.apply(rules.EN_STEP_3)
    w.apply(rules.EN_STEP_4)
    stem = w.text[:-1]
    if w.text.endswith("e"):
        if w.ends("e", "R2") or (w.ends("e", "R1") and not _short_syllable(stem)):
            w.cut("e")
    elif w.ends("l", "R2") and stem.endswith("l"):
        w.cut("l")
    return w.text.replace("Y", "y")


_LANGUAGES = {"english": _english, "french": _french, "german": _german,
              "italian": _italian, "portuguese": _portuguese, "spanish": _spanish}


def snowball_stem(word, language):
    """The Snowball stem of a word (Porter, 2001, "Snowball: a language for
    stemming algorithms").

    ``language`` is "english" (the Porter2 algorithm), "french", "german",
    "italian", "portuguese" or "spanish". Use it to match words by their root
    when there is little data to learn from. A stem need not be a word. The word
    is read in lower case and must have its accents.

    The rules are those of the Snowball programs of 2026. An older release, such
    as the one inside NLTK, differs on some words, above all in English, German
    and French. For English, ``porter_stem`` is the earlier algorithm of 1980.
    """
    stemmer = _LANGUAGES.get(language)
    if stemmer is None:
        raise ValueError(f"language must be one of {', '.join(sorted(_LANGUAGES))}, "
                         f"not {language!r}")
    return stemmer(unicodedata.normalize("NFC", word.lower()).replace("’", "'"))


__all__ = ["snowball_stem"]
