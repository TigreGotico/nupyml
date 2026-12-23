"""One definition of a word for the whole package: letters of any script.

Python's ``\\w`` is close to it, but accepts numerals such as "²" and splits a word
at each combining mark, so "ã" written as two characters would end the word.
"""
import re
import unicodedata

_NOT_ALNUM = [c for c in map(chr, range(0x300, 0x1F000)) if not c.isalnum()]
_MARK = "".join(c for c in _NOT_ALNUM if unicodedata.category(c)[0] == "M")
_JOINERS = "\u200c\u200d"                       # inside words of Persian and Hindi

# numerals that are not decimal digits, which [^\W\d_] takes for letters
_NUMERALS = {i: " " for i in range(0x80, 0x1F200)
             if chr(i).isnumeric() and not chr(i).isalpha()}

LETTERS = rf"[^\W\d_]+[{_MARK}{_JOINERS}]*"
_WORD = re.compile(rf"(?:{LETTERS}|')+")


def normalize(text):
    """Give both spellings of an accented letter one form (NFC), and drop numerals."""
    return unicodedata.normalize("NFC", text).translate(_NUMERALS)


def tokenize(text):
    """The words of ``text`` in lower case: runs of letters and apostrophes."""
    return _WORD.findall(normalize(text.lower()))
