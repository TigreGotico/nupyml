"""Levenshtein automaton and dictionary against brute-force edit distance."""
import itertools
import pickle

import numpy as np
import pytest

from nupyml.text import LevenshteinAutomaton, LevenshteinDictionary


def edit_distance(a, b):
    """Wagner-Fischer table, written here so the expected values are independent."""
    D = np.zeros((len(a) + 1, len(b) + 1), int)
    D[:, 0] = np.arange(len(a) + 1)
    D[0, :] = np.arange(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1,
                          D[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    return int(D[-1, -1])


def strings(alphabet, longest):
    return ["".join(p) for n in range(longest + 1)
            for p in itertools.product(alphabet, repeat=n)]


def brute_force(words, query, k):
    hits = [(w, edit_distance(query, w)) for w in set(words)]
    return sorted([h for h in hits if h[1] <= k], key=lambda h: (h[1], h[0]))


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_automaton_matches_every_short_pattern_and_word(k):
    words = strings("abc", 5)                       # "c" is absent from the patterns
    for pattern in strings("ab", 5):
        automaton = LevenshteinAutomaton(pattern, k)
        for word in words:
            d = edit_distance(pattern, word)
            assert automaton.match(word) == (d if d <= k else None), (pattern, word)


@pytest.mark.parametrize("k", [0, 1, 2, 4, 7])
def test_dictionary_matches_brute_force_on_random_words(k):
    rng = np.random.default_rng(k)

    def word(longest):
        return "".join(rng.choice(list("abcd"), rng.integers(0, longest + 1)))

    words = [word(12) for _ in range(400)]
    dictionary = LevenshteinDictionary(words)
    found = 0
    for query in [word(12) for _ in range(30)] + words[:10]:
        expected = brute_force(words, query, k)
        assert dictionary.search(query, k) == expected
        found += len(expected)
    assert found > 0


def test_paper_elementary_transitions():
    # Table 2 of Schulz and Mihov (2002), degree 2, position 0 with no edit.
    automaton = LevenshteinAutomaton("abc", 2)
    assert automaton.step(automaton.start, "a") == {(1, 0)}                  # <1, b2, b3>
    assert automaton.step(automaton.start, "b") == {(0, 1), (1, 1), (2, 1)}  # j = 2
    assert automaton.step(automaton.start, "c") == {(0, 1), (1, 1), (3, 2)}  # j = 3
    assert automaton.step(automaton.start, "z") == {(0, 1), (1, 1)}          # all zero


def reachable_states(automaton, alphabet):
    states, queue = {automaton.start}, [automaton.start]
    while queue:
        state = queue.pop()
        for char in alphabet:
            target = automaton.step(state, char)
            if target not in states:
                states.add(target)
                queue.append(target)
    return states


@pytest.mark.parametrize("k", [1, 2, 3])
def test_no_state_holds_a_subsumed_position(k):
    # Definition 9: i#e subsumes j#f when e < f and |j - i| <= f - e.
    for pattern in strings("ab", 5):
        for state in reachable_states(LevenshteinAutomaton(pattern, k), "abz"):
            assert not any(e < f and abs(j - i) <= f - e
                           for i, e in state for j, f in state), (pattern, state)


def test_paper_states_of_degree_one():
    # Example 5 of the paper lists all states for n = 1 and a pattern of length 2.
    listed = [set(), {(0, 0)}, {(1, 0)}, {(2, 0)}, {(0, 1)}, {(1, 1)}, {(2, 1)},
              {(0, 1), (1, 1)}, {(0, 1), (2, 1)}, {(1, 1), (2, 1)},
              {(0, 1), (1, 1), (2, 1)}]
    for pattern in ["ab", "aa"]:
        states = reachable_states(LevenshteinAutomaton(pattern, 1), "abz")
        assert len(states) > 5
        assert all(set(state) in listed for state in states)


def test_dead_state_stays_dead():
    automaton = LevenshteinAutomaton("ab", 0)
    dead = automaton.step(automaton.start, "z")
    assert not dead
    assert not automaton.step(dead, "a")
    assert automaton.distance(dead) is None


def test_distance_is_read_after_each_character():
    automaton = LevenshteinAutomaton("abc", 3)
    state = automaton.start
    seen = [automaton.distance(state)]
    for char in "abcd":
        state = automaton.step(state, char)
        seen.append(automaton.distance(state))
    assert seen == [3, 2, 1, 0, 1]


def test_textbook_pairs():
    # The usual worked examples of the Levenshtein distance.
    for a, b, d in [("kitten", "sitting", 3), ("flaw", "lawn", 2), ("ab", "ba", 2)]:
        assert LevenshteinAutomaton(a, d).match(b) == d
        assert LevenshteinAutomaton(a, d - 1).match(b) is None


def test_empty_cases_duplicates_and_ties():
    assert LevenshteinDictionary([]).search("a", 2) == []
    assert LevenshteinDictionary([""]).search("", 0) == [("", 0)]
    assert LevenshteinDictionary(["", "a", "ab"]).search("", 1) == [("", 0), ("a", 1)]
    dictionary = LevenshteinDictionary(["cat", "bat", "cat", "at"])
    assert dictionary.search("cat", 1) == [("cat", 0), ("at", 1), ("bat", 1)]
    assert LevenshteinDictionary(iter(["one"])).search("on") == [("one", 1)]


def test_search_leaves_a_branch_when_the_automaton_is_dead(monkeypatch):
    read = []
    step = LevenshteinAutomaton.step
    monkeypatch.setattr(LevenshteinAutomaton, "step",
                        lambda self, state, char: read.append(char) or step(self, state, char))
    dictionary = LevenshteinDictionary(["abc"] + ["z" + "y" * n for n in range(1, 200)])
    assert dictionary.search("abc", 1) == [("abc", 0)]
    assert sorted(read) == ["a", "b", "c", "y", "z"]    # not the 199 nodes under "zy"


def test_characters_outside_ascii_and_a_long_word():
    dictionary = LevenshteinDictionary(["são joão", "évora", "x" * 5000])
    assert dictionary.search("sao joao", 2) == [("são joão", 2)]
    assert dictionary.search("evora", 1) == [("évora", 1)]
    assert dictionary.search("x" * 4999, 1) == [("x" * 5000, 1)]


def test_one_object_answers_many_times_and_survives_pickle():
    dictionary = LevenshteinDictionary(["porto", "porta", "ponto"])
    first = dictionary.search("porto", 1)
    assert dictionary.search("porto", 1) == first
    assert pickle.loads(pickle.dumps(dictionary)).search("porto", 1) == first
    automaton = LevenshteinAutomaton("porto", 1)
    assert automaton.match("ponto") == 1
    copy = pickle.loads(pickle.dumps(automaton))
    assert copy.match("ponto") == 1 and copy.match("zzzzz") is None


@pytest.mark.parametrize("max_edits", [-1, 1.5, float("nan"), None, True])
def test_bad_max_edits(max_edits):
    with pytest.raises(ValueError, match="max_edits"):
        LevenshteinAutomaton("a", max_edits)
    with pytest.raises(ValueError, match="max_edits"):
        LevenshteinDictionary(["a"]).search("a", max_edits)


def test_bad_words():
    assert LevenshteinAutomaton("a", np.int64(1)).match("b") == 1
    with pytest.raises(ValueError, match="pattern"):
        LevenshteinAutomaton(["a"], 1)
    with pytest.raises(ValueError, match="one string"):
        LevenshteinDictionary("abc")
    with pytest.raises(ValueError, match="each word"):
        LevenshteinDictionary(["a", 3])
