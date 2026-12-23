"""Phonetic encoders: map words to how they SOUND so spellings collide."""
import re
import unicodedata


def _english_letters(word):
    """The word in A to Z: an accented letter gives its base letter, "ß" gives SS."""
    return re.sub(r"[^A-Z]", "", unicodedata.normalize("NFD", word.upper()))


def soundex(word):
    """Encode a name by how it SOUNDS, so spellings collide (Russell, 1918).

    To match names despite spelling variation ("Robert"/"Rupert"), Soundex keeps the
    first letter and maps the rest to digits by consonant CLASS (labials together,
    gutturals together...), dropping vowels and repeats. Similar-sounding names get the
    same four-character code, which is why it has been the standard for phonetic name
    matching in census and record linkage for a century. Returns the 4-character code.

    The code is defined on the English alphabet only. An accented letter counts as its
    base letter, and a letter that has none (Greek, Cyrillic, "ø") is skipped, so a
    word with no English letter gives "0000".
    """
    word = _english_letters(word)
    if not word:
        return "0000"
    codes = {**dict.fromkeys("BFPV", "1"), **dict.fromkeys("CGJKQSXZ", "2"),
             **dict.fromkeys("DT", "3"), **dict.fromkeys("L", "4"),
             **dict.fromkeys("MN", "5"), **dict.fromkeys("R", "6")}
    first = word[0]
    prev = codes.get(first, "")
    out = ""
    for ch in word[1:]:
        d = codes.get(ch, "")
        if d and d != prev:                                 # skip adjacent duplicates
            out += d
        if ch not in "HW":                                  # H, W don't reset the run
            prev = d
    return (first + out + "000")[:4]


_VOWELS, _FRONT = set("AEIOU"), set("EIY")


def metaphone(word):
    """Phonetic code that handles English spelling rules (Philips, 1990).

    Soundex is crude -- it ignores that "ph" sounds like "f". Metaphone applies
    English pronunciation rules to give a consonant key of variable length, in
    which "0" stands for "th" and "X" for "sh" and "ch"; a vowel stays only at the
    start. So "knight" and "night" both give "NT".

    The rules are the 19 of the Wikipedia table of the original, which says that
    the table is not complete. Two points are decided here: "gh" is silent unless a
    vowel follows it, and the "h" of "ch", "gh", "ph", "sh" and "th" belongs to the
    pair. It is a key and not a pronunciation: "laugh" and "laf" still differ.

    The rules are for English spelling only. An accented letter counts as its base
    letter, and a letter that has none is skipped. Returns the key.
    """
    w = _english_letters(word)
    if not w:
        return ""
    w = re.sub(r"([^C])\1", r"\1", w.replace("GG", "K"))     # "gg" is a hard g
    if w[:2] in ("KN", "GN", "PN", "AE", "WR"):
        w = w[1:]
    elif w[0] == "X":
        w = "S" + w[1:]
    if w.endswith("MB"):
        w = w[:-1]

    key, i = "", 0
    while i < len(w):
        ch, nxt, rest = w[i], w[i + 1:i + 2], w[i + 1:]
        before = w[i - 1:i]                          # empty at the start
        code, used = ch, 1
        if ch in _VOWELS:
            code = "" if i else ch
        elif ch == "W" and nxt == "H" and i == 0:    # "wh" is w before any letter
            used = 2
        elif ch == "C":
            if nxt == "H":
                code, used = "K" if before == "S" else "X", 2
            elif rest[:2] == "IA":
                code = "X"
            elif nxt == "K":
                code = ""
            else:
                code = "S" if nxt in _FRONT else "K"
        elif ch == "D":
            if nxt == "G" and w[i + 2:i + 3] in _FRONT:
                code, used = "J", 2
            else:
                code = "T"
        elif ch == "G":
            if nxt == "H":
                code, used = "K" if w[i + 2:i + 3] in _VOWELS else "", 2
            elif rest in ("N", "NED"):
                code = ""
            else:
                code = "J" if nxt in _FRONT else "K"
        elif ch == "H":
            code = "" if before in _VOWELS and nxt not in _VOWELS else "H"
        elif ch == "P" and nxt == "H":
            code, used = "F", 2
        elif ch == "S":
            if nxt == "H":
                code, used = "X", 2
            elif rest[:2] in ("IO", "IA"):
                code = "X"
        elif ch == "T":
            if nxt == "H":
                code, used = "0", 2
            elif rest[:2] in ("IO", "IA"):
                code = "X"
            elif rest[:2] == "CH":
                code = ""
        elif ch in "WY":
            code = ch if nxt in _VOWELS else ""
        elif ch == "X":
            code = "KS"
        else:
            code = {"Q": "K", "V": "F", "Z": "S"}.get(ch, ch)
        key += code
        i += used
    return key


__all__ = ["soundex", "metaphone"]
