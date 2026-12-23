"""One definition of a word for the whole package: letters of any script.

Python's ``\\w`` is close to it, but accepts numerals such as "²" and splits a word
at each combining mark, so "ã" written as two characters would end the word.
"""
import re
import unicodedata

_NOT_ALNUM = [c for c in map(chr, range(0x300, 0x1F000)) if not c.isalnum()]
_MARK = "".join(c for c in _NOT_ALNUM if unicodedata.category(c)[0] == "M")
_MARK += "\U000e0100-\U000e01ef"               # variation selectors of Chinese characters
_JOINERS = "\u200c\u200d"                       # inside words of Persian and Hindi

# numerals that are not decimal digits, which [^\W\d_] takes for letters
_NUMERALS = {i: " " for i in range(0x80, 0x1F200)
             if chr(i).isnumeric() and not chr(i).isalpha()}

_REPLACE = {**_NUMERALS, 0x2019: "'"}           # the typographic apostrophe

# the lookahead spares ASCII text the test against the long class of marks
LETTERS = rf"[^\W\d_]+(?:(?=[^\x00-\x7f])[{_MARK}{_JOINERS}]+)?"
_WORD = re.compile(rf"{LETTERS}(?:'*{LETTERS})*")       # apostrophes only inside
_ASCII_WORD = re.compile(r"[a-z]+(?:'+[a-z]+)*")        # the same in ASCII text, faster


def normalize(text):
    """NFC for accented letters, "'" for the typographic apostrophe, no numerals."""
    return unicodedata.normalize("NFC", text).translate(_REPLACE)


def tokenize(text):
    """The words of ``text`` in lower case: letters, with apostrophes between them.

    "'" and the typographic "’" join letters, as in "don't" and "d’água", and both
    come out as "'". A mark at the start or the end of a word is taken for a
    quotation mark and dropped, so "'tis" gives "tis" and "dogs'" gives "dogs".
    """
    text = text.lower()
    if text.isascii():
        return _ASCII_WORD.findall(text)
    return _WORD.findall(normalize(text))
