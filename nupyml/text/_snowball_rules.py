"""Suffix tables of the Snowball stemmers; see ``snowball`` for the licence.

A table maps a suffix to ``(alternatives, then, before)``, see ``_Word.apply``.
"""


def _rules(suffixes, region=None, to="", then=None, before=None, otherwise=None):
    alternatives = ((region, to),) if otherwise is None else ((region, to), otherwise)
    return dict.fromkeys(suffixes.split(), (alternatives, then, before))


def _table(*groups):
    return {suffix: rule for group in groups for suffix, rule in group.items()}


def _preceded(*endings):
    return lambda word, stem: stem.endswith(endings)


def _not_preceded(*endings):
    return lambda word, stem: not stem.endswith(endings)


# --- Portuguese; "a~" and "o~" stand for the letters with a tilde ---------

PT_VOWELS = "aeiouáéíóúâêô"

_PT_AT = _rules("at", "R2")
PT_STANDARD = _table(
    _rules("eza ezas ico ica icos icas ismo ismos ável ível ista istas oso osa "
           "osos osas amento amentos imento imentos adora ador aça~o adoras "
           "adores aço~es ante antes ância", "R2"),
    _rules("logia logias", "R2", "log"),
    _rules("uça~o uço~es", "R2", "u"),
    _rules("ência ências", "R2", "ente"),
    _rules("amente", "R1", then=_table(_rules("iv", "R2", then=_PT_AT),
                                       _rules("os ic ad", "R2"))),
    _rules("mente", "R2", then=_rules("ante avel ível", "R2")),
    _rules("idade idades", "R2", then=_rules("abil ic iv", "R2")),
    _rules("iva ivo ivas ivos", "R2", then=_PT_AT),
    _rules("ira iras", "RV", "ir", before=_preceded("e")))

PT_VERB = _rules(
    "ada ida ia aria eria iria ará ara erá era irá ava asse esse isse aste este "
    "iste ei arei erei irei am iam ariam eriam iriam aram eram iram avam em arem "
    "erem irem assem essem issem ado ido ando endo indo ara~o era~o ira~o ar er "
    "ir as adas idas ias arias erias irias arás aras erás eras irás avas es ardes "
    "erdes irdes ares eres ires asses esses isses astes estes istes is ais eis "
    "íeis aríeis eríeis iríeis áreis areis éreis ereis íreis ireis ásseis ésseis "
    "ísseis áveis ados idos ámos amos íamos aríamos eríamos iríamos áramos éramos "
    "íramos ávamos emos aremos eremos iremos ássemos êssemos íssemos imos armos "
    "ermos irmos eu iu ou ira iras")

PT_RESIDUAL = _rules("os a i o á í ó", "RV")
PT_FINAL = frozenset("eéêç")

# --- Spanish ---------------------------------------------------------------

ES_VOWELS = "aeiouáéíóúü"
ES_ACCENTS = str.maketrans("áéíóú", "aeiou")
ES_PRONOUNS = frozenset("me se sela selo selas selos la le lo las les los nos".split())
ES_BEFORE_PRONOUN = {"iéndo": "iendo", "ándo": "ando", "ár": "ar", "ér": "er",
                     "ír": "ir", "ando": "ando", "iendo": "iendo", "ar": "ar",
                     "er": "er", "ir": "ir", "yendo": "yendo"}

ES_STANDARD = _table(
    _rules("anza anzas ico ica icos icas ismo ismos able ables ible ibles ista "
           "istas oso osa osos osas amiento amientos imiento imientos", "R2"),
    _rules("adora ador ación adoras adores aciones ante antes ancia ancias acion",
           "R2", then=_rules("ic", "R2")),
    _rules("logía logías", "R2", "log"),
    _rules("ución uciones ucion", "R2", "u"),
    _rules("encia encias", "R2", "ente"),
    _rules("amente", "R1", then=_table(_rules("iv", "R2", then=_rules("at", "R2")),
                                       _rules("os ic ad", "R2"))),
    _rules("mente", "R2", then=_rules("ante able ible", "R2")),
    _rules("idad idades", "R2", then=_rules("abil ic iv", "R2")),
    _rules("iva ivo ivas ivos", "R2", then=_rules("at", "R2")))

ES_Y_VERB = frozenset(
    "ya ye yan yen yeron yendo yo yó yas yes yais yamos".split())
# True: after "gu", the "u" goes too
ES_VERB = _table(
    dict.fromkeys("en es éis emos".split(), True),
    dict.fromkeys(
        "arían arías arán arás aríais aría aréis aríamos aremos ará aré erían "
        "erías erán erás eríais ería eréis eríamos eremos erá eré irían irías "
        "irán irás iríais iría iréis iríamos iremos irá iré aba ada ida ía ara "
        "iera ad ed id ase iese aste iste an aban ían aran ieran asen iesen aron "
        "ieron ado ido ando iendo ió ar er ir as abas adas idas ías aras ieras "
        "ases ieses ís áis abais íais arais ierais aseis ieseis asteis isteis "
        "ados idos amos ábamos íamos imos áramos iéramos iésemos ásemos".split(), False))
ES_RESIDUAL = frozenset("os a o á í ó e é".split())

# --- Italian ---------------------------------------------------------------

IT_VOWELS = "aeiouàèìòù"
IT_ACCENTS = str.maketrans("áéíóú", "àèìòù")
IT_BETWEEN_VOWELS = f"(?<=[{IT_VOWELS}])[ui](?=[{IT_VOWELS}])"
IT_FINAL = "aeioàèìò"
# longest first
IT_ELISIONS = ("quell' quest' dall' dell' nell' sull' tutt' all' gl' un' d' l' "
               "m' s' t' v'").split()
IT_PRONOUNS = frozenset(
    "ci gli la le li lo mi ne si ti vi sene gliela gliele glieli glielo gliene "
    "mela mele meli melo mene tela tele teli telo tene cela cele celi celo cene "
    "vela vele veli velo vene".split())

IT_STANDARD = _table(
    _rules("anza anze ico ici ica ice iche ichi ismo ismi abile abili ibile ibili "
           "ista iste isti istà istè istì oso osi osa ose mente atrice atrici "
           "ante anti", "R2"),
    _rules("azione azioni atore atori", "R2", then=_rules("ic", "R2")),
    _rules("logia logie", "R2", "log"),
    _rules("uzione uzioni usione usioni", "R2", "u"),
    _rules("enza enze", "R2", "ente"),
    _rules("amento amenti imento imenti", "RV"),
    _rules("amente", "R1", then=_table(_rules("iv", "R2", then=_rules("at", "R2")),
                                       _rules("os ic abil", "R2"))),
    _rules("ità", "R2", then=_rules("abil ic iv", "R2")),
    _rules("ivo ivi iva ive", "R2",
           then=_rules("at", "R2", then=_rules("ic", "R2"))))

IT_VERB = frozenset(
    "ammo ando ano are arono asse assero assi assimo ata ate ati ato ava avamo "
    "avano avate avi avo emmo enda ende endi endo erà erai eranno ere erebbe "
    "erebbero erei eremmo eremo ereste eresti erete erò erono essero ete eva "
    "evamo evano evate evi evo Yamo iamo immo irà irai iranno ire irebbe "
    "irebbero irei iremmo iremo ireste iresti irete irò irono isca iscano isce "
    "isci isco iscono issero ita ite iti ito iva ivamo ivano ivate ivi ivo ono "
    "uta ute uti uto ar ir".split())

# --- French; upper case letters and "H" are the marks of the prelude -------

FR_VOWELS = "aeiouyâàëéêèïîôûù"


def _non_vowel(word, stem):
    return stem != "" and stem[-1] not in FR_VOWELS


FR_STANDARD = _table(
    _rules("ance iqUe isme able iste eux ances iqUes ismes ables istes", "R2"),
    _rules("atrice ateur ation atrices ateurs ations", "R2",
           then=_rules("ic", "R2", otherwise=(None, "iqU"))),
    _rules("logie logies", "R2", "log"),
    _rules("usion ution usions utions", "R2", "u"),
    _rules("ence ences", "R2", "ent"),
    _rules("ement ements", "RV", then=_table(
        _rules("iv", "R2", then=_rules("at", "R2")),
        _rules("eus", "R2", otherwise=("R1", "eux")),
        _rules("abl iqU", "R2"),
        _rules("ièr Ièr", "RV", "i"))),
    _rules("ité ités", "R2", then=_table(
        _rules("abil", "R2", otherwise=(None, "abl")),
        _rules("ic", "R2", otherwise=(None, "iqU")),
        _rules("iv", "R2"))),
    _rules("if ive ifs ives", "R2", then=_rules(
        "at", "R2", then=_rules("ic", "R2", otherwise=(None, "iqU")))),
    _rules("eaux", to="eau"),
    _rules("aux", "R1", "al"),
    _rules("oux", to="ou", before=_preceded(*"bhjlnp")),
    _rules("euse euses", "R2", otherwise=("R1", "eux")),
    _rules("issement issements", "R1", before=_non_vowel))

FR_SPECIAL = frozenset(("amment", "emment", "ment", "ments"))
FR_STANDARD_AND_SPECIAL = FR_SPECIAL | FR_STANDARD.keys()

FR_I_VERB = frozenset(
    "îmes ît îtes i ie ies ir ira irai iraIent irais irait iras irent irez iriez "
    "irions irons iront is issaIent issais issait issant issante issantes "
    "issants isse issent isses issez issiez issions issons it".split())
# "R2": only there; "e": a preceding "e" goes too; "ais": with its exceptions
FR_VERB = _table(
    {"ions": "R2"},
    dict.fromkeys("é ée ées és èrent er era erai eraIent erais erait eras erez "
                  "eriez erions erons eront ez iez eais".split(), ""),
    dict.fromkeys("âmes ât âtes a ai aIent ait ant ante antes ants as asse assent "
                  "asses assiez assions".split(), "e"),
    dict.fromkeys("ais aise aises".split(), "ais"))
FR_RESIDUAL = {"ion": "", "ier": "i", "ière": "i", "Ier": "i", "Ière": "i", "e": ""}

# --- German ----------------------------------------------------------------

DE_VOWELS = "aeiouyäöü"
DE_ACCENTS = str.maketrans("äöü", "aou")
DE_SPELLINGS = {"ß": "ss", "ae": "ä", "oe": "ö", "ue": "ü", "qu": "qu"}

DE_STEP_1 = _table(
    _rules("em", "R1", before=_not_preceded("syst")),
    _rules("ern er erin erinnen e en es", "R1"),
    _rules("s", "R1", before=_preceded(*"bdfghklmnrt")),
    _rules("ln lns", "R1", "l"))
DE_STEP_2 = _table(
    _rules("en er est", "R1"),
    # "st": a valid letter before it, and at least three letters before that one
    _rules("st", "R1", before=lambda word, stem:
           len(stem) > 3 and stem[-1] in "bdfghklmnt"),
    _rules("et", "R1", before=lambda word, stem:
           stem.endswith(tuple("dfgklmnrstUzä"))
           and not stem.endswith(("geordn", "intern", "plan", "tick", "tr"))))
DE_STEP_3 = _table(
    _rules("end ung", "R2", then=_rules("ig", "R2", before=_not_preceded("e"))),
    _rules("ig ik isch", "R2", before=_not_preceded("e")),
    _rules("lich heit", "R2", then=_rules("er en", "R1")),
    _rules("keit", "R2", then=_rules("lich ig", "R2")))

# --- English (Porter2) -----------------------------------------------------

EN_EXCEPTIONS = {
    "skis": "ski", "skies": "sky", "idly": "idl", "gently": "gentl",
    "ugly": "ugli", "early": "earli", "only": "onli", "singly": "singl",
    "sky": "sky", "news": "news", "howe": "howe", "atlas": "atlas",
    "cosmos": "cosmos", "bias": "bias", "andes": "andes"}
EN_PREFIXES = ("gener", "commun", "arsen", "past", "univers", "later", "emerg",
               "organ", "inter")
EN_DOUBLES = ("bb", "dd", "ff", "gg", "mm", "nn", "pp", "rr", "tt")
EN_STEP_1B = frozenset("eed eedly ed edly ingly ing".split())
EN_STEP_2 = _table(
    _rules("tional", "R1", "tion"), _rules("enci", "R1", "ence"),
    _rules("anci", "R1", "ance"), _rules("abli", "R1", "able"),
    _rules("entli", "R1", "ent"), _rules("izer ization", "R1", "ize"),
    _rules("ational ation ator", "R1", "ate"), _rules("alism aliti alli", "R1", "al"),
    _rules("fulness", "R1", "ful"), _rules("ousli ousness", "R1", "ous"),
    _rules("iveness iviti", "R1", "ive"), _rules("biliti bli", "R1", "ble"),
    _rules("ogist", "R1", "og"), _rules("ogi", "R1", "og", before=_preceded("l")),
    _rules("fulli", "R1", "ful"), _rules("lessli", "R1", "less"),
    _rules("li", "R1", before=_preceded(*"cdeghkmnrt")))
EN_STEP_3 = _table(
    _rules("tional", "R1", "tion"), _rules("ational", "R1", "ate"),
    _rules("alize", "R1", "al"), _rules("icate iciti ical", "R1", "ic"),
    _rules("ful ness", "R1"),
    # "ative" must be in R1 and in R2, and R2 is inside R1
    _rules("ative", "R2"))
EN_STEP_4 = _table(
    _rules("al ance ence er ic able ible ant ement ment ent ism ate iti ous ive "
           "ize", "R2"),
    _rules("ion", "R2", before=_preceded("s", "t")))
