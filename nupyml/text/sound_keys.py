"""Sound keys for German and English names: Cologne phonetics and NYSIIS."""
import re

from .phonetic import _english_letters


def cologne_phonetics(word):
    """The Cologne phonetics key of a German name (Postel, 1969).

    "Die Kölner Phonetik". Each letter becomes a digit by its sound and its
    neighbours; repeated digits become one, and vowels ("0") stay only at the
    start. Use it instead of ``soundex`` to match German names and words. The key
    is a string of digits, as long as the word asks for.

    "Ä", "Ö" and "Ü" count as A, O and U, and "ß" as S.
    """
    word = _english_letters(word)
    codes = []
    for i, c in enumerate(word):
        before = word[i - 1:i] if i else ""
        after = word[i + 1:i + 2] or " "
        if c in "AEIJOUY":
            code = "0"
        elif c == "H":
            continue
        elif c == "B" or c == "P" and after != "H":
            code = "1"
        elif c in "DT":
            code = "8" if after in "CSZ" else "2"
        elif c in "FPVW":
            code = "3"
        elif c in "GKQ":
            code = "4"
        elif c == "C":
            hard = after in ("AHKLOQRUX" if i == 0 else "AHKOQUX")
            code = "4" if hard and before not in ("S", "Z") else "8"
        elif c == "X":
            code = "8" if before in ("C", "K", "Q") else "48"
        else:
            code = {"L": "5", "M": "6", "N": "6", "R": "7", "S": "8", "Z": "8"}[c]
        codes.append(code)
    key = re.sub(r"(.)\1+", r"\1", "".join(codes))
    return key[:1] + key[1:].replace("0", "")


def nysiis(word, max_length=6):
    """The NYSIIS key of a name (Taft, 1970).

    "Name search techniques", New York State Identification and Intelligence
    System. It rewrites groups of letters by their English sound and keeps a
    letter key in which all inner vowels are "A". Use it to match surnames: it
    separates more names than ``soundex`` does. The steps are those of the usual
    published description, as the report is hard to get.

    The system cut the key to 6 characters; ``max_length=None`` keeps all of it.
    Accented letters count as their base letter.
    """
    word = _english_letters(word)
    if not word:
        return ""
    for old, new in (("MAC", "MCC"), ("KN", "NN"), ("K", "C"), ("PH", "FF"),
                     ("PF", "FF"), ("SCH", "SSS")):
        if word.startswith(old):
            word = new + word[len(old):]
            break
    if word.endswith(("EE", "IE")):
        word = word[:-2] + "Y"
    elif word.endswith(("DT", "RT", "RD", "NT", "ND")):
        word = word[:-2] + "D"

    letters = list(word)
    key = letters[0]
    i = 1
    while i < len(letters):
        rest = "".join(letters[i:])
        before = letters[i - 1]
        if rest.startswith("EV"):
            letters[i:i + 2] = "AF"
        elif rest[0] in "AEIOU":
            letters[i] = "A"
        elif rest[0] in "QZM":
            letters[i] = {"Q": "G", "Z": "S", "M": "N"}[rest[0]]
        elif rest.startswith("KN"):
            letters[i:i + 2] = "NN"
        elif rest[0] == "K":
            letters[i] = "C"
        elif rest.startswith("SCH"):
            letters[i:i + 3] = "SSS"
        elif rest.startswith("PH"):
            letters[i:i + 2] = "FF"
        elif (rest[0] == "H"
              and (before not in "AEIOU" or rest[1:2] not in tuple("AEIOU"))):
            letters[i] = before
        elif rest[0] == "W" and before in "AEIOU":
            letters[i] = before
        if letters[i] != key[-1]:
            key += letters[i]
        i += 1

    if len(key) > 1 and key.endswith("S"):
        key = key[:-1]
    if key.endswith("AY"):
        key = key[:-2] + "Y"
    if len(key) > 1 and key.endswith("A"):
        key = key[:-1]
    return key[:max_length]


__all__ = ["cologne_phonetics", "nysiis"]
