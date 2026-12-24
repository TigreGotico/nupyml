"""RSLP and Porter stemmers against stored vocabularies of other implementations."""
import unicodedata

import pytest

from nupyml.text import porter_stem, rslp_stem

# from ptrslp.txt, the test vocabulary of Apache Lucene's PortugueseStemmer
RSLP = """
meninos:menin meninas:menin menino:menin balões:bal normais:norm papéis:papel
lençóis:lencol barris:barril males:mal mares:mar casas:cas lápis:lapis mães:mae
felizmente:feliz experimente:experim vilã:vil professora:profes americana:americ
sozinha:so inglesa:ingl famosa:fam prática:pratic cansada:cans mantida:mant
prima:prim passiva:passiv primeira:prim carrinho:carr caminho:caminh coração:coracao
existencialista:exist contagem:cont coragem:corag gerenciamento:gerenc
nascimento:nasc profissional:profiss referência:refer brasileiro:brasil gostoso:gost
beleza:bel rigidez:rigid produtividade:produt cantando:cant bebendo:beb
partindo:part cheguei:cheg chegou:cheg partiu:part barbear:barb cantar:cant
beber:beb partir:part grande:grand gangue:gangu bebê:bebe árvores:arvor países:pais
anéis:anel canções:cancao
"""

# NLTK 3.10.4, PorterStemmer(mode="ORIGINAL_ALGORITHM"), mostly on words of the paper
PORTER = """
caresses:caress ponies:poni ties:ti caress:caress cats:cat feed:feed agreed:agre
plastered:plaster bled:bled motoring:motor sing:sing conflated:conflat
troubled:troubl sized:size hopping:hop tanned:tan falling:fall hissing:hiss
fizzed:fizz failing:fail filing:file happy:happi sky:sky relational:relat
conditional:condit rational:ration valenci:valenc hesitanci:hesit digitizer:digit
conformabli:conform radicalli:radic differentli:differ vileli:vile
analogousli:analog vietnamization:vietnam predication:predic operator:oper
feudalism:feudal decisiveness:decis hopefulness:hope callousness:callous
formaliti:formal sensitiviti:sensit sensibiliti:sensibl triplicate:triplic
formative:form formalize:formal electriciti:electr electrical:electr hopeful:hope
goodness:good revival:reviv allowance:allow inference:infer airliner:airlin
gyroscopic:gyroscop adjustable:adjust defensible:defens irritant:irrit
replacement:replac adjustment:adjust dependent:depend adoption:adopt
homologou:homolog communism:commun activate:activ angulariti:angular
homologous:homolog effective:effect bowdlerize:bowdler probate:probat rate:rate
cease:ceas controll:control roll:roll as:a is:i ay:ai yes:ye generalizations:gener
oscillators:oscil
"""


def pairs(table):
    return [pair.split(":") for pair in table.split()]


@pytest.mark.parametrize("word, stem", pairs(RSLP))
def test_rslp_matches_the_reference_vocabulary(word, stem):
    assert rslp_stem(word) == stem


@pytest.mark.parametrize("word, stem", pairs(PORTER))
def test_porter_matches_the_original_algorithm(word, stem):
    assert porter_stem(word) == stem


def test_rslp_reads_case_and_decomposed_accents():
    assert rslp_stem("BALÕES") == rslp_stem("balões") == "bal"
    assert rslp_stem(unicodedata.normalize("NFD", "balões")) == "bal"


@pytest.mark.parametrize("stem", [rslp_stem, porter_stem])
def test_short_and_empty_words(stem):
    assert stem("") == ""
    assert stem("a") == "a"


def test_rslp_removes_the_adverb_ending_before_the_feminine_one():
    assert rslp_stem("rapidamente") == "rap"                    # Apache Lucene


# NLTK 3.10.4, original mode: "y" ends no short syllable, a final "kk" is cut
@pytest.mark.parametrize("word, stem", [("gaye", "gay"), ("trekking", "trek")])
def test_porter_short_syllable_and_double_consonant(word, stem):
    assert porter_stem(word) == stem
