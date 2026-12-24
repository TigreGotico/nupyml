"""Pick the sense of a word by the words that its definition shares with the text."""
from ._words import tokenize


def simplified_lesk(context, senses, stop_words=()):
    """The sense whose definition shares the most words with the context.

    Lesk, "Automatic sense disambiguation using machine readable dictionaries"
    (1986), counted the words that the definitions of neighbouring words share.
    This is the simplified form (Kilgarriff and Rosenzweig, 2000), which compares
    each definition with the text round the word. Use it when a dictionary gives
    the senses and there is no labelled text to learn from.

    ``context`` is the sentence, as text or as a list of words. ``senses`` is
    ``{sense: gloss}``, a gloss being a text or a list of texts (definition and
    examples). Put the most frequent sense first: it wins a tie, also when no
    sense shares a word. Each word counts once. Give ``stop_words`` for the
    language; without them, words such as "the" decide.
    """
    def words(text):
        if not isinstance(text, str):
            text = " ".join(text)
        return set(tokenize(text))

    near = words(context) - {w.lower() for w in stop_words}
    return max(senses, key=lambda sense: len(near & words(senses[sense])), default=None)


__all__ = ["simplified_lesk"]
