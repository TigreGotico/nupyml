# The letter rules of this file are derived from Apache Commons Codec, Copyright
# 2002-2026 The Apache Software Foundation:
# src/main/java/org/apache/commons/codec/language/DoubleMetaphone.java
#
# Licensed to the Apache Software Foundation (ASF) under one or more contributor
# license agreements. See the NOTICE file distributed with that work for additional
# information regarding copyright ownership. The ASF licenses that file under the
# Apache License, Version 2.0. You may obtain a copy of the License in the LICENSE
# file of this repository or at https://www.apache.org/licenses/LICENSE-2.0
#
# Changes made for nupyml: rewritten from Java in Python; each letter rule returns
# its two codes in place of appending to a result object; both keys come from one
# call; the length limit can be left out; accented letters other than "Ç" and "Ñ"
# count as their base letter; a final J adds nothing to the second key, where the
# Java code adds a space.
"""Double Metaphone (Philips, 2000): two sound keys for a name.

The rules are those of the reference implementation in Apache Commons Codec
(``DoubleMetaphone``, Apache License 2.0), which follows the author's C++ program.
Each letter rule returns (primary code, alternate code, letters read).
"""
import unicodedata

_VOWELS = frozenset("AEIOUY")


def _at(word, i, *options):
    """Whether one of the options starts at position ``i``."""
    return i >= 0 and word.startswith(options, i)


def _letter(word, i):
    return word[i] if 0 <= i < len(word) else ""


def _both(code, step):
    return code, code, step


def _twice(word, i, code, others=""):
    """A letter with one code, read with its double."""
    repeat = others or word[i]
    return _both(code, 2 if _letter(word, i + 1) and word[i + 1] in repeat else 1)


def _c(word, i, slavo_germanic):
    # "ACH" read as K, as in "bacher"
    hard_ach = (i > 1 and word[i - 2] not in _VOWELS and _at(word, i - 1, "ACH")
                and (_letter(word, i + 2) not in ("I", "E")
                     or _at(word, i - 2, "BACHER", "MACHER")))
    if _at(word, i, "CHIA") or hard_ach:
        return _both("K", 2)
    if i == 0 and _at(word, i, "CAESAR"):
        return _both("S", 2)
    if _at(word, i, "CH"):
        return _ch(word, i)
    if _at(word, i, "CZ") and not _at(word, i - 2, "WICZ"):
        return "S", "X", 2
    if _at(word, i + 1, "CIA"):
        return _both("X", 3)
    if _at(word, i, "CC") and not (i == 1 and word[0] == "M"):
        if _at(word, i + 2, "I", "E", "H") and not _at(word, i + 2, "HU"):
            accent = i == 1 and word[0] == "A" or _at(word, i - 1, "UCCEE", "UCCES")
            return _both("KS" if accent else "X", 3)
        return _both("K", 2)
    if _at(word, i, "CK", "CG", "CQ"):
        return _both("K", 2)
    if _at(word, i, "CI", "CE", "CY"):
        return "S", "X" if _at(word, i, "CIO", "CIE", "CIA") else "S", 2
    if _at(word, i + 1, " C", " Q", " G"):
        return _both("K", 3)
    if _at(word, i + 1, "C", "K", "Q") and not _at(word, i + 1, "CE", "CI"):
        return _both("K", 2)
    return _both("K", 1)


def _germanic(word):
    return _at(word, 0, "VAN ", "VON ", "SCH")


def _ch(word, i):
    if i > 0 and _at(word, i, "CHAE"):                          # "Michael"
        return "K", "X", 2
    greek_start = (i == 0 and _at(word, 1, "HARAC", "HARIS", "HOR", "HYM", "HIA", "HEM")
                   and not _at(word, 0, "CHORE"))
    greek = (_germanic(word) or _at(word, i - 2, "ORCHES", "ARCHIT", "ORCHID")
             or _at(word, i + 2, "T", "S")
             or (i == 0 or _at(word, i - 1, "A", "O", "U", "E"))
             and (_at(word, i + 2, "L", "R", "N", "M", "B", "H", "F", "V", "W", " ")
                  or i + 2 == len(word)))
    if greek_start or greek:
        return _both("K", 2)
    if i == 0:
        return _both("X", 2)
    if _at(word, 0, "MC"):
        return _both("K", 2)
    return "X", "K", 2


def _d(word, i, slavo_germanic):
    if _at(word, i, "DG"):
        if _at(word, i + 2, "I", "E", "Y"):
            return _both("J", 3)
        return _both("TK", 2)
    return _both("T", 2 if _at(word, i, "DT", "DD") else 1)


def _g(word, i, slavo_germanic):
    after = _letter(word, i + 1)
    if after == "H":
        return _gh(word, i)
    if after == "N":
        if i == 1 and word[0] in _VOWELS and not slavo_germanic:
            return "KN", "N", 2
        if not _at(word, i + 2, "EY") and not slavo_germanic:
            return "N", "KN", 2
        return _both("KN", 2)
    if _at(word, i + 1, "LI") and not slavo_germanic:
        return "KL", "L", 2
    if i == 0 and _at(word, 1, "Y", "ES", "EP", "EB", "EL", "EY", "IB", "IL", "IN",
                      "IE", "EI", "ER"):
        return "K", "J", 2
    if (_at(word, i + 1, "ER", "Y")
            and not _at(word, 0, "DANGER", "RANGER", "MANGER")
            and not _at(word, i - 1, "E", "I", "RGY", "OGY")):
        return "K", "J", 2
    if _at(word, i + 1, "E", "I", "Y") or _at(word, i - 1, "AGGI", "OGGI"):
        if _germanic(word) or _at(word, i + 1, "ET"):
            return _both("K", 2)
        if _at(word, i + 1, "IER"):
            return _both("J", 2)
        return "J", "K", 2
    return _both("K", 2 if after == "G" else 1)


def _gh(word, i):
    if i > 0 and word[i - 1] not in _VOWELS:
        return _both("K", 2)
    if i == 0:
        return _both("J" if _letter(word, i + 2) == "I" else "K", 2)
    silent = (i > 1 and word[i - 2] in "BHD" or i > 2 and word[i - 3] in "BHD"
              or i > 3 and word[i - 4] in "BH")
    if silent:
        return _both("", 2)
    if i > 2 and word[i - 1] == "U" and word[i - 3] in "CGLRT":   # "laugh"
        return _both("F", 2)
    return _both("K" if word[i - 1] != "I" else "", 2)


def _h(word, i, slavo_germanic):
    if ((i == 0 or word[i - 1] in _VOWELS)
            and _letter(word, i + 1) in _VOWELS):
        return _both("H", 2)
    return _both("", 1)


def _j(word, i, slavo_germanic):
    if _at(word, i, "JOSE") or _at(word, 0, "SAN "):              # Spanish
        if (i == 0 and _letter(word, i + 4) == " " or len(word) == 4
                or _at(word, 0, "SAN ")):
            return _both("H", 1)
        return "J", "H", 1
    step = 2 if _letter(word, i + 1) == "J" else 1
    if i == 0:
        return "J", "A", step
    if (word[i - 1] in _VOWELS and not slavo_germanic
            and _at(word, i + 1, "A", "O")):
        return "J", "H", step
    if i == len(word) - 1:
        return "J", "", step
    if (not _at(word, i + 1, "L", "T", "K", "S", "N", "M", "B", "Z")
            and not _at(word, i - 1, "S", "K", "L")):
        return "J", "J", step
    return "", "", step


def _l(word, i, slavo_germanic):
    if _letter(word, i + 1) != "L":
        return _both("L", 1)
    spanish = (i == len(word) - 3 and _at(word, i - 1, "ILLO", "ILLA", "ALLE")
               or (word.endswith(("AS", "OS", "A", "O")))
               and _at(word, i - 1, "ALLE"))
    return "L", "" if spanish else "L", 2


def _m(word, i, slavo_germanic):
    double = (_letter(word, i + 1) == "M"
              or _at(word, i - 1, "UMB")
              and (i + 2 == len(word) or _at(word, i + 2, "ER")))
    return _both("M", 2 if double else 1)


def _p(word, i, slavo_germanic):
    if _letter(word, i + 1) == "H":
        return _both("F", 2)
    return _twice(word, i, "P", "PB")


def _r(word, i, slavo_germanic):
    step = 2 if _letter(word, i + 1) == "R" else 1
    french = (i == len(word) - 1 and not slavo_germanic and _at(word, i - 2, "IE")
              and not _at(word, i - 4, "ME", "MA"))
    return "" if french else "R", "R", step


def _s(word, i, slavo_germanic):
    if _at(word, i - 1, "ISL", "YSL"):                            # "island"
        return _both("", 1)
    if i == 0 and _at(word, i, "SUGAR"):
        return "X", "S", 1
    if _at(word, i, "SH"):
        return _both("S" if _at(word, i + 1, "HEIM", "HOEK", "HOLM", "HOLZ") else "X", 2)
    if _at(word, i, "SIO", "SIA"):
        return "S", "S" if slavo_germanic else "X", 3
    if i == 0 and _at(word, 1, "M", "N", "L", "W") or _at(word, i + 1, "Z"):
        return "S", "X", 2 if _at(word, i + 1, "Z") else 1
    if _at(word, i, "SC"):
        return _sc(word, i)
    french = i == len(word) - 1 and _at(word, i - 2, "AI", "OI")
    return "" if french else "S", "S", 2 if _at(word, i + 1, "S", "Z") else 1


def _sc(word, i):
    if _letter(word, i + 2) == "H":                               # "school"
        if _at(word, i + 3, "ER", "EN"):
            return "X", "SK", 3
        if _at(word, i + 3, "OO", "UY", "ED", "EM"):
            return _both("SK", 3)
        third = _letter(word, 3)
        if i == 0 and third not in _VOWELS and third != "W":
            return "X", "S", 3
        return _both("X", 3)
    return _both("S" if _at(word, i + 2, "I", "E", "Y") else "SK", 3)


def _t(word, i, slavo_germanic):
    if _at(word, i, "TION", "TIA", "TCH"):
        return _both("X", 3)
    if _at(word, i, "TH", "TTH"):
        if _at(word, i + 2, "OM", "AM") or _germanic(word):
            return _both("T", 2)
        return "0", "T", 2
    return _twice(word, i, "T", "TD")


def _w(word, i, slavo_germanic):
    if _at(word, i, "WR"):
        return _both("R", 2)
    vowel_next = _letter(word, i + 1) in _VOWELS
    if i == 0 and (vowel_next or _at(word, i, "WH")):
        return "A", "F" if vowel_next else "A", 1
    if (i == len(word) - 1 and _letter(word, i - 1) in _VOWELS
            or _at(word, i - 1, "EWSKI", "EWSKY", "OWSKI", "OWSKY")
            or _at(word, 0, "SCH")):
        return "", "F", 1
    if _at(word, i, "WICZ", "WITZ"):
        return "TS", "FX", 4
    return _both("", 1)


def _x(word, i, slavo_germanic):
    if i == 0:
        return _both("S", 1)
    french = i == len(word) - 1 and (_at(word, i - 3, "IAU", "EAU")
                                     or _at(word, i - 2, "AU", "OU"))
    return _both("" if french else "KS", 2 if _at(word, i + 1, "C", "X") else 1)


def _z(word, i, slavo_germanic):
    if _letter(word, i + 1) == "H":
        return _both("J", 2)
    step = 2 if _letter(word, i + 1) == "Z" else 1
    if (_at(word, i + 1, "ZO", "ZI", "ZA")
            or slavo_germanic and i > 0 and word[i - 1] != "T"):
        return "S", "TS", step
    return "S", "S", step


def _vowel(word, i, slavo_germanic):
    return _both("A" if i == 0 else "", 1)


_RULES = {
    **dict.fromkeys("AEIOUY", _vowel),
    "B": lambda word, i, _: _twice(word, i, "P", "B"),
    "Ç": lambda word, i, _: _both("S", 1),
    "C": _c, "D": _d, "G": _g, "H": _h, "J": _j,
    "F": lambda word, i, _: _twice(word, i, "F"),
    "K": lambda word, i, _: _twice(word, i, "K"),
    "L": _l, "M": _m,
    "N": lambda word, i, _: _twice(word, i, "N"),
    "Ñ": lambda word, i, _: _both("N", 1),
    "P": _p,
    "Q": lambda word, i, _: _twice(word, i, "K", "Q"),
    "R": _r, "S": _s, "T": _t,
    "V": lambda word, i, _: _twice(word, i, "F", "V"),
    "W": _w, "X": _x, "Z": _z,
}


def _prepare(word):
    """Upper case, accents removed except those of "Ç" and "Ñ", which have rules."""
    out = []
    for c in unicodedata.normalize("NFC", word.strip().lower().upper()):
        out.append(c if c in "ÇÑ" else unicodedata.normalize("NFD", c)[0])
    return "".join(out)


def double_metaphone(word, max_length=4):
    """Two sound keys of a name, ``(primary, alternate)`` (Philips, 2000).

    "The double metaphone search algorithm". Rules for English and for names of
    Germanic, Slavic, French, Italian, Spanish and Greek origin give a second key
    where a name has two likely readings; the keys are equal when it has one. Use
    it to find a name that was written by ear: two names match when any key of one
    equals a key of the other. "0" stands for the "th" sound.

    Each key has at most ``max_length`` characters (None for no limit). Accented
    letters count as their base letter, except "Ç" and "Ñ"; other characters give
    no code.
    """
    word = _prepare(word)
    slavo_germanic = "W" in word or "K" in word or "CZ" in word or "WITZ" in word
    primary, alternate = "", ""
    i = 1 if word.startswith(("GN", "KN", "PN", "WR", "PS")) else 0
    while i < len(word):
        rule = _RULES.get(word[i])
        if rule is None:
            i += 1
            continue
        first, second, step = rule(word, i, slavo_germanic)
        primary += first
        alternate += second
        i += step
    return primary[:max_length], alternate[:max_length]


__all__ = ["double_metaphone"]
