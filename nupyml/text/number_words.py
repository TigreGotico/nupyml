"""Cardinal numbers: from an integer to words and from words to an integer.

One table for each language and one engine for both directions. The words are
read by their values (a scale word multiplies what stands before it), and the
reading counts only if it is how the number would be written. So "three thirty"
is an error and not 33.

Sources of the grammar:

* Portuguese: Ciberdúvidas, "A obrigatoriedade da conjunção e na escrita dos
  numerais", quotes Cunha and Cintra, "Nova Gramática do Português
  Contemporâneo" (1984, p. 372): "e" stands between hundreds, tens and units,
  and between thousands and hundreds only before a round hundred ("mil e cem",
  "mil cento e um"). Dicio, "Como escrever números por extenso", shows the "e"
  before a number below 100 ("nove mil e trinta"). Dicio, "Catorze ou
  quatorze": Brazil uses both forms, and in Portugal "quatorze" is in disuse.
  "um", "dois" and the hundreds from "duzentos" have a feminine form. In
  Portugal "bilião" is 10**12 (long scale); in Brazil "bilhão" is 10**9 (short
  scale).
* Spanish: Real Academia Española, "Diccionario panhispánico de dudas",
  answer "Veintiuna mil personas o veintiún mil personas": before "mil" and a
  feminine noun both "veintiún mil" and "veintiuna mil" are right. "billón" is
  10**12 (long scale).
* English: "and" after the hundreds and thousands is British; American English
  leaves it out.
"""
import re
import unicodedata

_PT = {
    "units": "zero um dois três quatro cinco seis sete oito nove dez onze doze treze "
             "catorze quinze dezasseis dezassete dezoito dezanove".split(),
    "tens": "vinte trinta quarenta cinquenta sessenta setenta oitenta noventa".split(),
    "tens_join": " e ",
    "hundreds": "cento duzentos trezentos quatrocentos quinhentos seiscentos "
                "setecentos oitocentos novecentos".split(),
    "exact_hundred": "cem",
    "and": "e",
    "minus": "menos",
    # value, singular, plural; the multiplier 1 is not said before "mil"
    "scales": ((10 ** 18, "trilião", "triliões"), (10 ** 12, "bilião", "biliões"),
               (10 ** 6, "milhão", "milhões"), (1000, "mil", "mil")),
    "limit": 10 ** 24,
    "feminine": {"um": "uma", "dois": "duas", "duzentos": "duzentas",
                 "trezentos": "trezentas", "quatrocentos": "quatrocentas",
                 "quinhentos": "quinhentas", "seiscentos": "seiscentas",
                 "setecentos": "setecentas", "oitocentos": "oitocentas",
                 "novecentos": "novecentas"},
    "variants": {"quatorze": "catorze", "dezesseis": "dezasseis",
                 "dezessete": "dezassete", "dezenove": "dezanove",
                 "cinqüenta": "cinquenta", "bilhão": "bilião", "bilhões": "biliões",
                 "trilhão": "trilião", "trilhões": "triliões"},
}

_PT_BR = dict(
    _PT,
    units="zero um dois três quatro cinco seis sete oito nove dez onze doze treze "
          "quatorze quinze dezesseis dezessete dezoito dezenove".split(),
    scales=((10 ** 15, "quatrilhão", "quatrilhões"), (10 ** 12, "trilhão", "trilhões"),
            (10 ** 9, "bilhão", "bilhões"), (10 ** 6, "milhão", "milhões"),
            (1000, "mil", "mil")),
    limit=10 ** 18,
    variants={"catorze": "quatorze", "dezasseis": "dezesseis",
              "dezassete": "dezessete", "dezanove": "dezenove",
              "cinqüenta": "cinquenta", "bilião": "bilhão", "biliões": "bilhões",
              "trilião": "trilhão", "triliões": "trilhões",
              "quatrilião": "quatrilhão", "quatriliões": "quatrilhões"},
)

_ES = {
    "units": "cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce "
             "trece catorce quince dieciséis diecisiete dieciocho diecinueve veinte "
             "veintiuno veintidós veintitrés veinticuatro veinticinco veintiséis "
             "veintisiete veintiocho veintinueve".split(),
    "tens": "treinta cuarenta cincuenta sesenta setenta ochenta noventa".split(),
    "tens_join": " y ",
    "hundreds": "ciento doscientos trescientos cuatrocientos quinientos seiscientos "
                "setecientos ochocientos novecientos".split(),
    "exact_hundred": "cien",
    "and": "y",
    "minus": "menos",
    "scales": ((10 ** 18, "trillón", "trillones"), (10 ** 12, "billón", "billones"),
               (10 ** 6, "millón", "millones"), (1000, "mil", "mil")),
    "limit": 10 ** 24,
    "feminine": {"uno": "una", "veintiuno": "veintiuna",
                 "doscientos": "doscientas", "trescientos": "trescientas",
                 "cuatrocientos": "cuatrocientas", "quinientos": "quinientas",
                 "seiscientos": "seiscientas", "setecientos": "setecientas",
                 "ochocientos": "ochocientas", "novecientos": "novecientas"},
    # the forms of "uno" before "mil", "millón" and the like
    "apocope": {"uno": "un", "veintiuno": "veintiún"},
    "variants": {},
}

_EN = {
    "units": "zero one two three four five six seven eight nine ten eleven twelve "
             "thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(),
    "tens": "twenty thirty forty fifty sixty seventy eighty ninety".split(),
    "tens_join": "-",
    "hundred": "hundred",
    "and": "and",
    "minus": "minus",
    "scales": ((10 ** 15, "quadrillion", "quadrillion"),
               (10 ** 12, "trillion", "trillion"), (10 ** 9, "billion", "billion"),
               (10 ** 6, "million", "million"), (1000, "thousand", "thousand")),
    "limit": 10 ** 18,
    "variants": {},
}

_LANGUAGES = {"en": _EN, "en-US": _EN, "es": _ES, "pt-PT": _PT, "pt-BR": _PT_BR}


def _table(language):
    table = _LANGUAGES.get(language)
    if table is None:
        raise ValueError(f"language must be one of {', '.join(sorted(_LANGUAGES))}, "
                         f"not {language!r}")
    return table


def _below_thousand(n, table, language):
    units = table["units"]
    if n >= 100:
        hundreds, rest = divmod(n, 100)
        if "hundred" in table:
            head = f"{units[hundreds]} {table['hundred']}"
        elif n == 100:
            return table["exact_hundred"]
        else:
            head = table["hundreds"][hundreds - 1]
        if not rest:
            return head
        joint = " " if language in ("es", "en-US") else f" {table['and']} "
        return head + joint + _below_thousand(rest, table, language)
    if n < len(units):
        return units[n]
    ten, unit = divmod(n, 10)
    word = table["tens"][ten - 10 + len(table["tens"])]
    return word + table["tens_join"] + units[unit] if unit else word


def _joint(rest, language):
    """What stands between a scale word and the lower part of the number."""
    if language.startswith("pt"):
        while rest % 1000 == 0:
            rest //= 1000
        if rest < 100 or (rest < 1000 and rest % 100 == 0):
            return " e "
    if language == "en" and rest < 100:
        return " and "
    return " "


def _say(n, table, language, feminine):
    for value, singular, plural in table["scales"]:
        if n < value:
            continue
        count, rest = divmod(n, value)
        if value == 1000:
            # "mil" is not a noun: its multiplier agrees with what is counted
            if count == 1 and "hundred" not in table:
                head = singular
            else:
                head = _say(count, table, language, feminine)
                if language == "es" and not feminine:    # else "veintiuna mil"
                    head = _apocope(head, table)
                head = f"{head} {singular}"
        else:
            head = _say(count, table, language, False)
            if language == "es":
                head = _apocope(head, table)
            head = f"{head} {singular if count == 1 else plural}"
        if rest:
            head += _joint(rest, language) + _say(rest, table, language, feminine)
        return head
    words = _below_thousand(n, table, language)
    if feminine:
        forms = table.get("feminine", {})
        words = " ".join(forms.get(w, w) for w in words.split())
    return words


def _apocope(words, table):
    head, space, last = words.rpartition(" ")
    return head + space + table["apocope"].get(last, last)


def number_to_words(n, language, gender="m"):
    """The cardinal number ``n`` in words.

    ``language`` is "en" (British, with "and"), "en-US", "es", "pt-PT" or
    "pt-BR". ``gender`` "f" gives the forms that agree with a feminine noun
    ("duas", "duzentas"); English has none. Spanish gives the form for counting
    ("uno", "veintiuno"): before a masculine noun, say "un" and "veintiún".
    """
    table = _table(language)
    if n != int(n):
        raise ValueError(f"a cardinal number is an integer, not {n!r}")
    n = int(n)
    if abs(n) >= table["limit"]:
        raise ValueError(f"the largest number in {language} is {table['limit'] - 1}")
    if gender not in ("m", "f"):
        raise ValueError(f"gender must be 'm' or 'f', not {gender!r}")
    if n < 0:
        return f"{table['minus']} {number_to_words(-n, language, gender)}"
    if n == 0:
        return table["units"][0]
    return _say(n, table, language, gender == "f")


def _fold(text):
    """Lower case without accents, as many speech recognisers write."""
    return "".join(c for c in unicodedata.normalize("NFD", text.lower())
                   if not unicodedata.combining(c))


def _words(text):
    return [w for w in re.split(r"[\s,\-]+", _fold(text)) if w]


def _values(table):
    """The value of each word that adds, and of each word that multiplies."""
    add = {word: value for value, word in enumerate(table["units"])}
    tens = table["tens"]
    add.update({word: 10 * (10 - len(tens) + i) for i, word in enumerate(tens)})
    multiply = {}
    for value, singular, plural in table["scales"]:
        multiply[singular] = multiply[plural] = value
    if "hundred" in table:
        multiply[table["hundred"]] = 100
    else:
        add.update({word: 100 * (i + 1) for i, word in enumerate(table["hundreds"])})
        add[table["exact_hundred"]] = 100
    return ({_fold(w): v for w, v in add.items()},
            {_fold(w): v for w, v in multiply.items()})


def _value(words, add, multiply):
    parts = []
    for word in words:
        if word in add:
            parts.append(add[word])
            continue
        scale = multiply[word]
        lower = 0
        while parts and parts[-1] < scale:
            lower += parts.pop()
        parts.append((lower or 1) * scale)
    return sum(parts)


def words_to_number(text, language):
    """The integer that ``text`` says, or ``ValueError`` if it says none.

    ``language`` is as for ``number_to_words``. Case, accents, hyphens and
    commas are free, and "and", "e" or "y" can be left out where it is written.
    Both genders are read, and both the European and the Brazilian spellings, in the scale of
    ``language``. Also read: "a hundred", "a thousand", "twelve hundred",
    "um mil", and in Spanish "un" and "veintiún".
    """
    table = _table(language)
    if re.match(r"\s*[-\u2212]", text):
        raise ValueError(f"not a number in {language}: {text!r}")
    words = _words(text)
    sign = 1
    if words[:1] == [table["minus"]]:
        sign, words = -1, words[1:]
    add, multiply = _values(table)

    male = {_fold(female): _fold(word) for word, female in table.get("feminine", {}).items()}
    male.update({_fold(short): _fold(word)
                 for word, short in table.get("apocope", {}).items()})
    variants = {_fold(a): _fold(b) for a, b in table["variants"].items()}
    plain = []
    for i, word in enumerate(words):
        if word == table["and"] and 0 < i < len(words) - 1:
            before, after = (variants.get(w, w) for w in (words[i - 1], words[i + 1]))
            # "two hundred and ten", but not "ten and two hundred"; "vinte e tres",
            # but not "vinte e mil"
            if before in multiply or ("hundred" not in table and before in {*add, *male}
                                      and after not in multiply):
                continue
        word = variants.get(word, word)
        word = male.get(word, word)
        if (i == 0 and word == "a" and "hundred" in table and len(words) > 1
                and words[1] in multiply):
            word = "one"
        plain.append(word)
    # "um mil" for "mil"
    if plain[1:2] == ["mil"] and plain[0] in ("um", "uno"):
        plain = plain[1:]

    if not plain or any(w not in add and w not in multiply for w in plain):
        raise ValueError(f"not a number in {language}: {text!r}")
    n = _value(plain, add, multiply)
    if n < table["limit"]:
        forms = [_plain(number_to_words(n, language), table, male)]
        if "hundred" in table and 1100 <= n < 10000 and n // 100 % 10:
            rest = number_to_words(n % 100, language) if n % 100 else ""
            hundreds = number_to_words(n // 100, language)
            forms.append(_plain(f"{hundreds} hundred {rest}", table, male))
        if plain in forms:
            return sign * n
    raise ValueError(f"not a number in {language}: {text!r}")


def _plain(said, table, male):
    """The words of a written number without "and" and with no gender or apocope."""
    return [male.get(w, w) for w in _words(said) if w != table["and"]]


__all__ = ["number_to_words", "words_to_number"]
