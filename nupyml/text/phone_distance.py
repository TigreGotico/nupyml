"""Distance between words by their sounds, written in IPA.

The features come from the rows and columns of the chart of the International
Phonetic Alphabet (International Phonetic Association, "The International
Phonetic Alphabet", revised to 2020): place, manner and voicing for consonants;
height, backness and rounding for vowels. The numbers on those features are
choices of this module, not of the chart.
"""
import unicodedata
import warnings
from functools import lru_cache

# Places, in the order of the columns of the chart.
(BILABIAL, LABIODENTAL, DENTAL, ALVEOLAR, POSTALVEOLAR, RETROFLEX, PALATAL,
 VELAR, UVULAR, PHARYNGEAL, GLOTTAL) = range(11)

# Manner: how closed the mouth is (0 full closure to 0.75 approximant), and the
# nasal, lateral and vibrant (trill or tap) rows. A pair is voiceless, voiced;
# "-" marks a cell with no symbol here.
_ROWS = {                        # closed, nasal, lateral, vibrant
    (0.0, 0, 0, 0): {BILABIAL: "p b", ALVEOLAR: "t d", RETROFLEX: "ʈ ɖ",
                     PALATAL: "c ɟ", VELAR: "k ɡ", UVULAR: "q ɢ", GLOTTAL: "ʔ -"},
    (0.0, 1, 0, 0): {BILABIAL: "- m", LABIODENTAL: "- ɱ", ALVEOLAR: "- n",
                     RETROFLEX: "- ɳ", PALATAL: "- ɲ", VELAR: "- ŋ", UVULAR: "- ɴ"},
    (0.75, 0, 0, 1): {BILABIAL: "- ʙ", LABIODENTAL: "- ⱱ", ALVEOLAR: "- r",
                      RETROFLEX: "- ɽ", UVULAR: "- ʀ"},
    (0.5, 0, 0, 0): {BILABIAL: "ɸ β", LABIODENTAL: "f v", DENTAL: "θ ð",
                     ALVEOLAR: "s z", POSTALVEOLAR: "ʃ ʒ", RETROFLEX: "ʂ ʐ",
                     PALATAL: "ç ʝ", VELAR: "x ɣ", UVULAR: "χ ʁ",
                     PHARYNGEAL: "ħ ʕ", GLOTTAL: "h ɦ"},
    (0.5, 0, 1, 0): {ALVEOLAR: "ɬ ɮ"},
    (0.75, 0, 0, 0): {LABIODENTAL: "- ʋ", ALVEOLAR: "- ɹ", RETROFLEX: "- ɻ",
                      PALATAL: "- j", VELAR: "- ɰ"},
    (0.75, 0, 1, 0): {ALVEOLAR: "- l", RETROFLEX: "- ɭ", PALATAL: "- ʎ",
                      VELAR: "- ʟ"},
}
# Vowels: (unrounded, rounded) at each height (1 close, 0 open) and backness
# (0 front, 1 back).
_VOWELS = {
    (1, 0): "i y", (1, 0.5): "ɨ ʉ", (1, 1): "ɯ u",
    (5 / 6, 0.25): "ɪ ʏ", (5 / 6, 0.75): "- ʊ",
    (2 / 3, 0): "e ø", (2 / 3, 0.5): "ɘ ɵ", (2 / 3, 1): "ɤ o",
    (0.5, 0.5): "ə -",
    (1 / 3, 0): "ɛ œ", (1 / 3, 0.5): "ɜ ɞ", (1 / 3, 1): "ʌ ɔ",
    (1 / 6, 0): "æ -", (1 / 6, 0.5): "ɐ -",
    (0, 0): "a ɶ", (0, 1): "ɑ ɒ",
}
_CONSONANT_WEIGHTS = {"place": 0.1, "closed": 1.0, "voiced": 0.2, "nasal": 0.25,
                      "lateral": 0.2, "vibrant": 0.2, "round": 0.1, "palatal": 0.1,
                      "velarized": 0.1,
                      "aspirated": 0.1, "ejective": 0.1, "long": 0.1}
_VOWEL_WEIGHTS = {"height": 0.4, "back": 0.3, "round": 0.15, "nasal": 0.25,
                  "vibrant": 0.2, "long": 0.1}


def _consonant(place, closed, voiced, nasal=0, lateral=0, vibrant=0, **extra):
    features = dict.fromkeys(_CONSONANT_WEIGHTS, 0)
    features.update(place=place, closed=closed, voiced=voiced, nasal=nasal,
                    lateral=lateral, vibrant=vibrant, **extra)
    return features


def _table():
    table = {}
    for (closed, nasal, lateral, vibrant), row in _ROWS.items():
        for place, pair in row.items():
            for voiced, symbol in enumerate(pair.split()):
                if symbol != "-":
                    table[symbol] = _consonant(place, closed, voiced, nasal,
                                               lateral, vibrant)
    # symbols that the chart lists apart from the grid
    table["ɾ"] = _consonant(ALVEOLAR, 0.0, 1, vibrant=1)
    table["w"] = _consonant(VELAR, 0.75, 1, round=1)
    table["ʍ"] = _consonant(VELAR, 0.5, 0, round=1)
    table["ɥ"] = _consonant(PALATAL, 0.75, 1, round=1)
    table["ɕ"] = _consonant(RETROFLEX, 0.5, 0, palatal=1)     # alveolo-palatal:
    table["ʑ"] = _consonant(RETROFLEX, 0.5, 1, palatal=1)     # between PA and PAL
    table["ɫ"] = dict(table["l"], velarized=1)
    for (height, back), pair in _VOWELS.items():
        for rounded, symbol in enumerate(pair.split()):
            if symbol != "-":
                table[symbol] = dict.fromkeys(_VOWEL_WEIGHTS, 0)
                table[symbol].update(height=height, back=back, round=rounded)
    return table


_TABLE = _table()
_MARKS = {"ː": ("long", 1), "ˑ": ("long", 0.5), "ʰ": ("aspirated", 1),
          "ʲ": ("palatal", 1), "ˠ": ("velarized", 1),
          "ʷ": ("round", 1), "ʼ": ("ejective", 1),
          "\u0303": ("nasal", 1),       # tilde above
          "\u0325": ("voiced", 0),      # ring below
          "\u030a": ("voiced", 0),      # ring above
          "\u032c": ("voiced", 1),      # caron below
          "\u032a": ("place", DENTAL),  # bridge below
          "˞": ("vibrant", 1)}
_TIES = "\u0361\u035c"
_SKIPPED = set("ˈˌ.‿ /[]-\u0329\u032f\u031a")     # stress, breaks, syllabicity
_SPELLINGS = {"g": "ɡ", "ʧ": "t\u0361ʃ", "ʤ": "d\u0361ʒ", "ʦ": "t\u0361s",
              "ʣ": "d\u0361z", "ɚ": "ə˞", "ɝ": "ɜ˞"}


def ipa_segments(text):
    """Cut an IPA transcription into sounds, each with its diacritics.

    The result is in Unicode NFD, except ``ç``.

    Stress, syllable and tone-group marks are dropped. An affricate is one sound
    only with a tie bar (``t͡ʃ``) or a ligature (``ʧ``). A symbol that this
    module does not know raises ``ValueError``; clicks, implosives, tones and
    double articulations such as ``k͡p`` are not known.
    """
    text = unicodedata.normalize("NFD", text).replace("c\u0327", "ç")
    for spelling, symbols in _SPELLINGS.items():
        text = text.replace(spelling, symbols)
    segments, tied = [], False
    for char in text:
        if char in _SKIPPED:
            continue
        if char in _TABLE:
            if tied:
                segments[-1] += char
                tied = False
            else:
                segments.append(char)
        elif (char in _MARKS or char in _TIES) and segments and not tied:
            segments[-1] += char
            tied = char in _TIES
        else:
            raise ValueError(f"unknown IPA symbol {char!r} (U+{ord(char):04X})")
    if tied:
        raise ValueError("a tie bar joins two sounds")
    for segment in segments:
        _features(segment)                  # raises for a pair that has no place here
    return segments


@lru_cache(maxsize=4096)
def _features(segment):
    bases, marks = [], []
    for char in segment:
        if char in _TABLE:
            bases.append(_TABLE[char])
        elif char in _MARKS:
            marks.append(_MARKS[char])
    if len(bases) == 1:
        features = dict(bases[0])
    else:
        stop, friction = bases[0], bases[-1]
        if not (len(bases) == 2 and stop.get("closed") == 0 and not stop["nasal"]
                and friction.get("closed") == 0.5):
            raise ValueError(f"{segment!r}: only a plosive and a fricative can be tied")
        features = dict(friction, closed=0.25)
    for name, value in marks:
        if name in features:            # a mark that means nothing here is ignored
            features[name] = value
    return features


def _distance(a, b):
    x, y = _features(a), _features(b)
    if x.keys() != y.keys():            # a consonant and a vowel
        return 1.0
    weights = _VOWEL_WEIGHTS if "height" in x else _CONSONANT_WEIGHTS
    return min(1.0, sum(w * abs(x[name] - y[name]) for name, w in weights.items()))


def phone_distance(a, b):
    """Distance in [0, 1] between two sounds, each one IPA segment.

    The weighted sum of the differences of their features, at most 1; a
    consonant and a vowel are at distance 1. Columns of the chart next to each
    other differ by 0.1, voicing by 0.2: the weights are choices of this module. A
    mark that has no feature for the sound (a voiceless vowel) changes nothing.
    """
    parts = ipa_segments(a), ipa_segments(b)
    if len(parts[0]) != 1 or len(parts[1]) != 1:
        raise ValueError("a and b are one sound each")
    return _distance(parts[0][0], parts[1][0])


def _edit(a, b, indel):
    row = [j * indel for j in range(len(b) + 1)]
    for i, x in enumerate(a, 1):
        corner, row[0] = row[0], i * indel
        for j, y in enumerate(b, 1):
            corner, row[j] = row[j], min(row[j] + indel, row[j - 1] + indel,
                                         corner + _distance(x, y))
    return row[-1]


def phonetic_distance(a, b, indel=0.5, normalize=False):
    """Weighted edit distance between two words in IPA.

    Use it to compare what a recogniser heard with what a name sounds like, in
    any language. A substitution costs ``phone_distance``, an inserted or
    deleted sound ``indel``. With ``normalize`` the result is divided by the
    number of sounds of the longer word. The idea of scoring sounds by weighted
    features follows Kondrak (2000, "A new algorithm for the alignment of
    phonetic sequences"); the features, the weights and the plain global
    alignment here are simpler than that algorithm.
    """
    a, b = ipa_segments(a), ipa_segments(b)
    total = _edit(a, b, indel)
    return total / max(len(a), len(b), 1) if normalize else total


def nearest_names(query, names, n=1, indel=0.5, normalize=True):
    """The ``n`` names that sound nearest to ``query``, as ``(name, distance)``.

    ``query`` is IPA. ``names`` is a mapping from each name to its IPA (one
    string, or a list of the ways to say it), or a list of IPA words. The
    distance is ``phonetic_distance``; ties keep the order of ``names``. The
    cost grows with the length of the list.

    A way to say a name that ``ipa_segments`` cannot read is left out, and so is a
    name with no other way. One warning names all such names. An unreadable
    ``query`` raises ``ValueError``.
    """
    ipa_segments(query)
    pairs = names.items() if hasattr(names, "items") else ((w, w) for w in names)
    scored, unread = [], []
    for name, ways in pairs:
        ways = [ways] if isinstance(ways, str) else list(ways)
        distances = []
        for way in ways:
            try:
                distances.append(phonetic_distance(query, way, indel, normalize))
            except ValueError:
                pass
        if len(distances) < max(len(ways), 1):
            unread.append(name)
        if distances:
            scored.append((name, min(distances)))
    if unread:
        warnings.warn(f"missing or unreadable IPA is left out, for {unread}",
                      stacklevel=2)
    return sorted(scored, key=lambda item: item[1])[:n]


__all__ = ["ipa_segments", "phone_distance", "phonetic_distance", "nearest_names"]
