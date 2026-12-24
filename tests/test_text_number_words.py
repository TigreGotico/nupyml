"""Cardinal numbers: forms from the grammars, and round trips.

The expected words follow the sources named in ``nupyml/text/number_words.py``.
"""
import pytest

from nupyml.text import number_to_words, words_to_number

FORMS = {
    "pt-PT": [
        (0, "zero"), (14, "catorze"), (16, "dezasseis"), (23, "vinte e três"),
        (100, "cem"), (101, "cento e um"), (200, "duzentos"), (1000, "mil"),
        (1001, "mil e um"), (1100, "mil e cem"), (1101, "mil cento e um"),
        (1800, "mil e oitocentos"), (1892, "mil oitocentos e noventa e dois"),
        (2023, "dois mil e vinte e três"), (21000, "vinte e um mil"),
        (100000, "cem mil"), (1000000, "um milhão"),
        (1025000, "um milhão e vinte e cinco mil"),
        (1100000, "um milhão e cem mil"), (1101000, "um milhão cento e um mil"),
        (2002003, "dois milhões dois mil e três"), (10**9, "mil milhões"),
        (2500000000, "dois mil e quinhentos milhões"), (10**12, "um bilião"),
        (10**18, "um trilião"), (-7, "menos sete")],
    "pt-BR": [
        (14, "quatorze"), (17, "dezessete"), (19, "dezenove"), (10**9, "um bilhão"),
        (2 * 10**9, "dois bilhões"), (10**12, "um trilhão"),
        (2500000000, "dois bilhões e quinhentos milhões")],
    "es": [
        (16, "dieciséis"), (21, "veintiuno"), (31, "treinta y uno"), (100, "cien"),
        (101, "ciento uno"), (500, "quinientos"), (1000, "mil"), (1001, "mil uno"),
        (21000, "veintiún mil"), (31000, "treinta y un mil"), (100000, "cien mil"),
        (1000000, "un millón"), (21000000, "veintiún millones"),
        (10**9, "mil millones"), (10**12, "un billón"), (-1, "menos uno")],
    "en": [
        (0, "zero"), (21, "twenty-one"), (105, "one hundred and five"),
        (1000, "one thousand"), (1005, "one thousand and five"),
        (1200, "one thousand two hundred"),
        (1000001, "one million and one"), (10**9, "one billion")],
    "en-US": [(105, "one hundred five"), (1005, "one thousand five")],
}
FEMININE = {
    "pt-PT": [(1, "uma"), (2, "duas"), (22, "vinte e duas"), (100, "cem"),
              (201, "duzentas e uma"), (2000, "duas mil"), (200000, "duzentas mil"),
              (2000002, "dois milhões e duas"), (2 * 10**9, "dois mil milhões")],
    "es": [(1, "una"), (21, "veintiuna"), (200, "doscientas"), (1001, "mil una"),
           (21000, "veintiuna mil"), (31000, "treinta y una mil"),
           (200000, "doscientas mil"), (21000000, "veintiún millones")],
    "en": [(1, "one"), (200, "two hundred")],
}


def cases(table):
    return [(language, n, words) for language, rows in table.items() for n, words in rows]


@pytest.mark.parametrize("language, n, words", cases(FORMS))
def test_forms(language, n, words):
    assert number_to_words(n, language) == words
    assert words_to_number(words, language) == n


@pytest.mark.parametrize("language, n, words", cases(FEMININE))
def test_feminine_forms(language, n, words):
    assert number_to_words(n, language, gender="f") == words
    assert words_to_number(words, language) == n


@pytest.mark.parametrize("language", ["en", "en-US", "es", "pt-PT", "pt-BR"])
def test_round_trip(language):
    limit = 10**24 if language in ("es", "pt-PT") else 10**18
    large = [(10**k * m + r) for k in range(6, 24) for m in (1, 2, 101, 1100)
             for r in (-1, 0, 1, 100, 1000, 21000)]
    for n in [*range(2500), *range(2500, 1000000, 997), *large]:
        if n < limit:
            for gender in "mf":
                assert words_to_number(number_to_words(n, language, gender), language) == n
    assert words_to_number(number_to_words(limit - 1, language), language) == limit - 1
    with pytest.raises(ValueError, match="largest"):
        number_to_words(limit, language)


@pytest.mark.parametrize("language, text, n", [
    ("pt-PT", "Vinte três", 23), ("pt-PT", "dezesseis", 16), ("pt-BR", "catorze", 14),
    ("pt-PT", "um mil e duzentos", 1200), ("pt-PT", "dois bilhões", 2 * 10**12),
    ("pt-BR", "dois biliões", 2 * 10**9), ("es", "veintiuna mil", 21000),
    ("es", "veintiún", 21), ("es", "un mil", 1000),
    ("en", "a hundred and one", 101), ("en", "a thousand", 1000),
    ("en", "twelve hundred", 1200), ("en", "twelve hundred and fifty-one", 1251),
    ("en-US", "Three hundred and five", 305), ("en", "one thousand, two hundred", 1200),
])
def test_other_forms_that_are_read(language, text, n):
    assert words_to_number(text, language) == n


@pytest.mark.parametrize("language, text", [
    ("en", ""), ("en", "three thirty"), ("en", "twenty hundred"), ("en", "and five"),
    ("en", "five and"), ("en", "one hundred and and five"), ("en", "hundred"),
    ("en", "a"), ("en", "a hundred a thousand"), ("en", "thousand thousand"),
    ("pt-PT", "vinte e e três"), ("pt-PT", "cento"), ("pt-PT", "cem e um"),
    ("pt-PT", "três vinte"), ("pt-PT", "milhão"), ("es", "cien uno"),
    ("es", "veinte y uno"), ("pt-PT", "twenty"),
])
def test_what_is_not_a_number(language, text):
    with pytest.raises(ValueError, match="not a number"):
        words_to_number(text, language)


def test_bad_arguments():
    with pytest.raises(ValueError, match="language"):
        number_to_words(1, "pt")
    with pytest.raises(ValueError, match="integer"):
        number_to_words(1.5, "en")
    with pytest.raises(ValueError, match="gender"):
        number_to_words(1, "es", gender="n")


@pytest.mark.parametrize("language, n, words", [
    ("pt-PT", 1234500, "um milhão duzentos e trinta e quatro mil e quinhentos"),
    ("pt-PT", 9030, "nove mil e trinta"),
    ("pt-BR", 378027312, "trezentos e setenta e oito milhões vinte e sete mil "
                         "trezentos e doze"),
    ("en", 1100, "one thousand one hundred")])
def test_the_joint_of_large_numbers(language, n, words):
    assert number_to_words(n, language) == words


@pytest.mark.parametrize("language, text, n", [
    ("pt-PT", "tres", 3), ("pt-PT", "dois milhoes", 2000000), ("es", "dieciseis", 16),
    ("es", "un millon", 1000000), ("pt-PT", "um milhão e mil", 1001000)])
def test_reads_words_without_accents(language, text, n):
    assert words_to_number(text, language) == n


@pytest.mark.parametrize("language, text", [
    ("pt-PT", "vinte e mil"), ("pt-PT", "dois e mil"), ("es", "veinte y mil"),
    ("en", "twenty and two hundred"), ("en", "two and thousand"), ("en", "-twenty")])
def test_two_numbers_or_a_lost_sign_are_not_one_number(language, text):
    with pytest.raises(ValueError, match="not a number"):
        words_to_number(text, language)
