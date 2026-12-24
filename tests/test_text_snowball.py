"""Snowball stemmers against a sample of the Snowball vocabularies.

The pairs are words of ``voc.txt`` with their stems of ``output.txt``, from
https://github.com/snowballstem/snowball-data (commit 349520d), which carries the
3-clause BSD licence: Copyright (c) 2001, Dr Martin Porter, and (c) 2004-2005,
Richard Boulton; the licence text is in ``nupyml/text/snowball.py``. The French
and Italian lists also hold words from Wikipedia. The words were chosen to reach
each branch of the stemmers.
"""
import unicodedata

import pytest

from nupyml.text import snowball_stem

VOCABULARY = {
    "english": """
        ''':' agreed:agre asses:ass ated:ate dying:die eagerness:eager eau:eau
        emergencies:emergenc emotional:emot f:f fancy:fanci feareth:feareth fogy:fogi
        fully:fulli givings:give infallibly:infal inning:inning intestine:intestin
        lawlessly:lawless logically:logic lustful:lust med:med mezzotinto:mezzotinto
        nation:nation needly:need outweigh:outweigh paste:paste pernicious:pernici
        postmen:postmen potently:potent privity:priviti prizer:prizer rful:rful
        rously:rousli sipped:sip sky:sky tably:tabli tremendous:tremend
        unadorned:unadorn
    """,
    "french": """
        abaissement:abaissement adroits:adroit aisément:ais amabilité:amabl
        ambassadeurs:ambassadeur apparemment:apparent aumônes:aumôn aux:aux
        caché:cach caution:caution corea:cor deuils:deuil doux:doux eaux:eau
        ennuyeusement:ennui fièrement:fier força:forc gibier:gibi intense:intens
        joui:jou l'de:de l'invention:invent l'yonne:yon l'équation:équat
        laïcité:laïqu laïques:laïqu malais:malais normandie:normand parlions:parlion
        pence:penc puissamment:puiss soins:soin théologie:théolog
    """,
    "german": """
        annäherungsweise:annaherungsweis arglosen:arglos auges:aug
        blumengeschmückte:blumengeschmuckt fussball:fussball gespickten:gespickt
        ln:ln maikäferherz:maikaferherz marx'sche:marx mäßigung:massig
        niedliche:niedlich paddeln:paddel s:s sauget:saug vermindern:vermind
        zeugnisse:zeugnis zochar:zochar
    """,
    "italian": """
        aizzargli:aizz antichità:antic c:c confinarie:confinar cosi:cos
        diminuiti:diminu divani:divan ecologia:ecolog fusioni:fusion haiti:hait
        l'obbligo:obblig lamento:lament madigan:madigan meramente:mer
        riformatore:riform rispolverano:rispolver scalzacane:scalzacan senza:senz
        sneh:sneh tutelano:tutel ulteriore:ulterior unanimismo:unanim
    """,
    "portuguese": """
        admirador:admir aferir:afer ambivalência:ambivalent caução:cauçã
        ciência:ciênc complicada:complic deduraram:dedur delgar:delg desejada:desej
        ditada:dit dórea:dór elogia:elog ftc:ftc ginásio:ginási gradativamente:gradat
        indomada:indom n:n ouço:ouc raciais:rac rúgbi:rúgb vogue:vog wanira:wan
    """,
    "spanish": """
        aislarla:aisl arábiga:arabig castillo:castill cenizas:ceniz cyrus:cyrus
        ecología:ecolog emotivamente:emot erraban:errab escenario:escenari
        esencia:esenci factibles:factibl firmarse:firm fluye:flu hable:habl
        impulso:impuls mague:mag marcadas:marc nubla:nubl pulcro:pulcr siguen:sig
        solución:solucion u:u
    """,
}
CASES = [(language, *pair.split(":")) for language, table in VOCABULARY.items()
         for pair in table.split()]


@pytest.mark.parametrize("language, word, stem", CASES)
def test_matches_the_snowball_vocabulary(language, word, stem):
    assert snowball_stem(word, language) == stem


def test_reads_case_and_decomposed_accents():
    decomposed = unicodedata.normalize("NFD", "CORAÇÕES")
    assert snowball_stem(decomposed, "portuguese") == snowball_stem("corações", "portuguese")


@pytest.mark.parametrize("language", sorted(VOCABULARY))
def test_short_and_empty_words(language):
    assert snowball_stem("", language) == ""
    assert snowball_stem("x", language) == "x"


def test_unknown_language():
    with pytest.raises(ValueError, match="language"):
        snowball_stem("word", "galician")


@pytest.mark.parametrize("language, word", [
    ("english", "dog's"), ("french", "l'équation"), ("italian", "dell'arte")])
def test_a_typographic_apostrophe_is_an_apostrophe(language, word):
    assert snowball_stem(word.replace("'", "’"), language) == snowball_stem(word, language)
    assert snowball_stem(word, language) in ("dog", "équat", "arte")
