"""Cologne phonetics, NYSIIS and Double Metaphone against other implementations."""
import unicodedata

import pytest

from nupyml.text import cologne_phonetics, double_metaphone, nysiis, soundex

# abydos 0.5.0, Koelner
COLOGNE = """
Müller:657 Meyer:67 Maier:67 Mayr:67 Schmidt:862 Schmitt:862 Schneider:8627
Fischer:387 Weber:317 Becker:147 Schulz:858 Hoffmann:0366 Koch:44 Bauer:17
Richter:7427 Klein:456 Wolf:353 Schröder:8727 Neumann:666 Schwarz:8378
Zimmermann:86766 Braun:176 Krüger:4747 Hofmann:0366 Hartmann:07266 Lange:564
Schmitz:868 Krause:478 Lehmann:566 Köhler:457 Herrmann:0766 König:464 Walter:3527
Mayer:67 Huber:017 Kaiser:487 Fuchs:348 Peters:1278 Lang:564 Scholz:858 Möller:657
Weiß:38 Jung:064 Hahn:06 Vogel:345 Friedrich:37274 Keller:457 Günther:4627
Frank:3764 Berger:1747 Winkler:36457 Roth:72 Beck:14 Lorenz:5768 Baumann:166
Franke:3764 Albrecht:051742 Schuster:8827 Simon:866 Ludwig:5234 Böhm:16 Winter:3627
Kraus:478 Martin:6726 Schumacher:8647 Christoph:47823 Alexander:0548627 Xaver:4837
Marx:6748 Hexe:048 Dachs:248 Cäcilie:485 Clemens:45668 Sczepan:816 Zacharias:8478
Quast:482 Pfeiffer:1337 Thyssen:286 Breschnew:17863 Wikipedia:3412 Ahorn:076 Aha:0
Hubert:0172
"""

# abydos 0.5.0, NYSIIS(max_length=-1)
NYSIIS = """
Christopher:CRASTAFAR Niall:NAL Smith:SNAT Schmidt:SNAD Macdonald:MCDANALD Knuth:NAT
Knight:NAGT Kelly:CALY Phillips:FALAP Pfister:FASTAR Schwartz:SWART Brown:BRAN
Browne:BRAN Watkins:WATCAN Robertson:RABARTSAN Sanchez:SANC Lynch:LYNC Willis:WAL
Evans:EVAN Stevens:STAFAN Lee:LY Mackie:MCY Bert:BAD Howard:HAD Grant:GRAD Bond:BAD
Hay:HY Ray:RY Shaw:S Ashby:ASBY Bowman:BANAN Hughes:HAG Iekneel:IANAL Dunn:DAN
Quinn:QAN Zacharias:ZACAR Larson:LARSAN Larsen:LARSAN Devane:DAFAN Eve:EV Sue:S
Jimenez:JANAN Rudolph:RADALF McKee:MCY Mack:MC Ross:R Sass:S Ace:AC
"""

# Apache Commons Codec DoubleMetaphone without a length limit; "_" is a space
DOUBLE = """
Smith:SM0:XMT Schmidt:XMT:SMT Thomas:TMS:TMS Thompson:TMPSN:TMPSN Jose:HS:HS
Jorge:JRJ:ARK San_Jose:SNHS:SNHS Caesar:SSR:SSR Chianti:KNT:KNT Michael:MKL:MXL
Character:KRKTR:KRKTR Chore:XR:XR Orchestra:ARKSTR:ARKSTR Architect:ARKTKT:ARKTKT
Bacher:PKR:PKR Macher:MKR:MKR Focaccia:FKX:FKX McClellan:MKLLN:MKLLN
Accident:AKSTNT:AKSTNT Accede:AKST:AKST Succeed:SKST:SKST Bellocchio:PLX:PLX
Bacci:PX:PX Edge:AJ:AJ Edgar:ATKR:ATKR Width:AT:FT Ghislane:JLN:JLN
Ghiradelli:JRTL:JRTL Hugh:H:H Bough:P:P Broughton:PRTN:PRTN Laugh:LF:LF
McLaughlin:MKLFLN:MKLFLN Rough:RF:RF Cough:KF:KF Gnome:NM:NM Cagney:KKN:KKN
Tagliaro:TKLR:TLR Gelman:KLMN:JLMN Danger:TNJR:TNKR Ranger:RNJR:RNKR
Manger:MNJR:MNKR Biaggi:PJ:PK Rogier:RJ:RJR Van_Gogh:FNKK:FNKK Hajj:HJ:HJ
Bajador:PJTR:PHTR Cabrillo:KPRL:KPR Gallegos:KLKS:KKS Dumb:TM:TM Thumb:0M:TM
Island:ALNT:ALNT Carlisle:KRLL:KRLL Sugar:XKR:SKR Holzman:HLSMN:HLSMN
Snider:SNTR:XNTR Schneider:XNTR:SNTR School:SKL:SKL Schooner:SKNR:SKNR
Schermerhorn:XRMRRN:SKRMRRN Schenker:XNKR:SKNKR Resnais:RSN:RSNS Artois:ART:ARTS
Zhao:J:J Zza:S:TS Arnow:ARN:ARNF Arnoff:ARNF:ARNF Wasserman:ASRMN:FSRMN Uomo:AM:AM
Womo:AM:FM Filipowicz:FLPTS:FLPFX Horowitz:HRTS:HRFX Breaux:PR:PR Xavier:SF:SFR
Knight:NT:NT Psalm:SLM:SLM Wright:RT:RT Pneumonia:NMN:NMN Rogers:RKRS:RJRS
Jankowski:JNKSK:ANKFSK Szabo:SP:XP Czerny:SRN:XRN Wicz:AKS:FKTS Hochmeier:HKMR:HKMR
Campbell:KMPL:KMPL Raspberry:RSPR:RSPR Francois:FRNK:FRNKS Peña:PN:PN Façade:FST:FST
Müller:MLR:MLR
"""


def rows(table):
    return [row.split(":") for row in table.split()]


@pytest.mark.parametrize("word, key", rows(COLOGNE))
def test_cologne(word, key):
    assert cologne_phonetics(word) == key


def test_cologne_examples_of_the_published_table():
    # https://en.wikipedia.org/wiki/Cologne_phonetics
    assert cologne_phonetics("Müller-Lüdenscheidt") == "65752682"
    assert cologne_phonetics("Breschnew") == "17863"
    assert cologne_phonetics("Wikipedia") == "3412"


@pytest.mark.parametrize("word, key", rows(NYSIIS))
def test_nysiis(word, key):
    assert nysiis(word, max_length=None) == key
    assert nysiis(word) == key[:6]


@pytest.mark.parametrize("word, primary, alternate", rows(DOUBLE))
def test_double_metaphone(word, primary, alternate):
    word = word.replace("_", " ")
    assert double_metaphone(word, max_length=None) == (primary, alternate)
    assert double_metaphone(word) == (primary[:4], alternate[:4])


def test_keys_of_accented_and_empty_words():
    assert double_metaphone(unicodedata.normalize("NFD", "Peña")) == ("PN", "PN")
    assert double_metaphone("José") == double_metaphone("Jose")
    assert cologne_phonetics("Weiß") == cologne_phonetics("Weiss")
    assert double_metaphone("") == ("", "")
    assert double_metaphone("123") == ("", "")
    assert cologne_phonetics("") == nysiis("") == ""


def test_capital_sharp_s_counts_as_s():
    assert cologne_phonetics("STRA\u1e9eE") == cologne_phonetics("Stra\u00dfe") == "8278"
    assert double_metaphone("STRA\u1e9eE") == double_metaphone("Stra\u00dfe")
    assert nysiis("STRA\u1e9eE") == nysiis("Strasse")
    assert soundex("\u1e9e") == soundex("ss")


def test_cologne_d_before_c():
    assert cologne_phonetics("ADC") == "08"                     # abydos 0.5.0


# Apache Commons Codec DoubleMetaphone
@pytest.mark.parametrize("word, keys", [
    ("Poggi", ("PJ", "PK")), ("Matthaus", ("M0S", "MTS")),
    ("Chisholm", ("XSLM", "XSLM")), ("Brasia", ("PRS", "PRX"))])
def test_double_metaphone_rare_rules(word, keys):
    assert double_metaphone(word) == keys
