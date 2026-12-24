"""Levenshtein automata: list the dictionary words within k edits of a word."""
from numbers import Integral

_DEAD = frozenset()


class LevenshteinAutomaton:
    """Accept every word within ``max_edits`` edits of ``pattern`` (Schulz & Mihov, 2002).

    Source: K. U. Schulz and S. Mihov, "Fast string correction with Levenshtein
    automata" (2002). The automaton reads a word one character at a time and tells
    after each one whether the word can still end within the limit. Use it to prune a
    search over many words. ``LevenshteinDictionary`` does that over a word list.
    An edit is one insertion, deletion or substitution of a character, so two
    swapped characters are two edits.

    A state is a set of positions ``(i, e)``: ``i`` characters of the pattern are
    used with ``e`` edits. A position is dropped when another one subsumes it, which
    means that the other one accepts each continuation that it accepts (Definition 9).
    The moves of one position are Table 2 of the paper. They read at most
    ``max_edits + 1`` characters of the pattern, so for a fixed ``max_edits`` the
    number of states grows linearly with the pattern, not exponentially.

    Deviation from the source: the paper builds the whole deterministic automaton
    from precompiled tables before the search. Here a move is computed when a word
    first needs it, and is then kept in the object. The variants of the paper for
    transpositions, merges and splits are not implemented.

    Parameters
    ----------
    pattern : str
        The word to match. Characters are compared as they are: fold case and
        normalise Unicode before, when that is needed.
    max_edits : int
        The largest accepted distance, 0 or more.

    Examples
    --------
    >>> automaton = LevenshteinAutomaton("kitten", max_edits=2)
    >>> automaton.match("mitten"), automaton.match("sitting")
    (1, None)
    """

    def __init__(self, pattern, max_edits=1):
        if not isinstance(pattern, str):
            raise ValueError(f"pattern must be a string, got {type(pattern).__name__}")
        if isinstance(max_edits, bool) or not isinstance(max_edits, Integral) or max_edits < 0:
            raise ValueError(f"max_edits must be an integer of 0 or more, got {max_edits!r}")
        self.pattern = pattern
        self.max_edits = int(max_edits)
        self.start = frozenset({(0, 0)})
        self._letters = frozenset(pattern)
        self._moves = {}

    def step(self, state, char):
        """The state after ``char``. An empty state is dead: no continuation matches."""
        # All characters that the pattern does not hold give the same move.
        key = state, char if char in self._letters else None
        target = self._moves.get(key)
        if target is None:
            images = set()
            for i, e in state:
                images.update(self._move(i, e, char))
            kept = []
            for j, f in sorted(images, key=lambda position: position[1]):
                if not any(e < f and abs(j - i) <= f - e for i, e in kept):
                    kept.append((j, f))
            target = self._moves[key] = frozenset(kept) if kept else _DEAD
        return target

    def _move(self, i, e, char):
        """The positions that one position reaches on ``char``."""
        pattern, n = self.pattern, self.max_edits
        rest = len(pattern) - i
        if rest and pattern[i] == char:
            return [(i + 1, e)]
        if e == n:
            return []
        reached = [(i, e + 1)]                                  # insert char
        if rest:
            reached.append((i + 1, e + 1))                      # substitute
        for j in range(2, min(n - e + 1, rest) + 1):
            if pattern[i + j - 1] == char:                      # delete j-1, then match
                reached.append((i + j, e + j - 1))
                break
        return reached

    def distance(self, state):
        """Distance of the word read so far, or ``None`` when it is above the limit."""
        # The pattern characters that a position has not used are deletions.
        best = min((e + len(self.pattern) - i for i, e in state), default=self.max_edits + 1)
        return best if best <= self.max_edits else None

    def match(self, word):
        """The Levenshtein distance to ``word``, or ``None`` when it is above the limit."""
        state = self.start
        for char in word:
            state = self.step(state, char)
            if not state:
                return None
        return self.distance(state)


class LevenshteinDictionary:
    """Find each word of a list within ``k`` edits of a query (Schulz & Mihov, 2002).

    The words are stored in a trie. A search walks the trie and the
    ``LevenshteinAutomaton`` of the query together, and leaves a branch as soon as the
    automaton is dead (Fig. 2 of the paper). The answer is exact: the same words as an
    edit distance to each entry, without the visit of each entry. The work grows with
    ``max_edits``. Use it to match a misheard name, song or place to a known one.

    Parameters
    ----------
    words : iterable of str
        The dictionary. A word that occurs twice is stored once.

    Examples
    --------
    >>> places = LevenshteinDictionary(["lisbon", "lisburn", "london", "leiden"])
    >>> places.search("lisbn", max_edits=2)
    [('lisbon', 1), ('lisburn', 2)]
    """

    def __init__(self, words):
        if isinstance(words, str):
            raise ValueError("words must be a collection of strings, not one string")
        self._trie = {}
        for word in words:
            if not isinstance(word, str):
                raise ValueError(f"each word must be a string, got {type(word).__name__}")
            node = self._trie
            for char in word:
                node = node.setdefault(char, {})
            node[""] = word                 # "" is no character, so it marks a word end

    def search(self, word, max_edits=1):
        """List ``(entry, distance)`` for each entry within ``max_edits`` of ``word``.

        The nearest entries come first. Entries at one distance are in code point order.
        """
        automaton = LevenshteinAutomaton(word, max_edits)
        found = []
        stack = [(self._trie, automaton.start)]
        while stack:
            node, state = stack.pop()
            for char, child in node.items():
                if char:
                    target = automaton.step(state, char)
                    if target:
                        stack.append((child, target))
                else:
                    distance = automaton.distance(state)
                    if distance is not None:
                        found.append((child, distance))
        return sorted(found, key=lambda hit: (hit[1], hit[0]))


__all__ = ["LevenshteinAutomaton", "LevenshteinDictionary"]
