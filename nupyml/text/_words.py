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

# the lookahead spares ASCII text the test against the long class of marks
LETTERS = rf"[^\W\d_]+(?:(?=[^\x00-\x7f])[{_MARK}{_JOINERS}]+)?"
_WORD = re.compile(rf"(?:{LETTERS}|')+")
_ASCII_WORD = re.compile(r"[a-z']+")            # the same words in ASCII text, faster


def normalize(text):
    """Give both spellings of an accented letter one form (NFC), and drop numerals."""
    return unicodedata.normalize("NFC", text).translate(_NUMERALS)


def tokenize(text):
    """The words of ``text`` in lower case: runs of letters and apostrophes."""
    text = text.lower()
    if text.isascii():
        return _ASCII_WORD.findall(text)
    return _WORD.findall(normalize(text))
