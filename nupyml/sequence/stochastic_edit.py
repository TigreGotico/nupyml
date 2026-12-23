"""Edit costs learned from pairs of sequences (Ristad and Yianilos, 1998).

The model is a memoryless stochastic transducer. At each step it emits one edit
operation: a substitution ``(a, b)``, a deletion ``(a, nothing)``, an insertion
``(nothing, b)``, or the end mark. A pair of sequences has the probability of
all the edit sequences that produce it, summed. EM learns the probability of
each operation.

Symbol ids: 0 is "nothing", ``1 .. n`` are the training symbols, ``n + 1`` is
any other symbol, which has probability zero.
"""
import numpy as np

from ..base import BaseEstimator, check_is_fitted


def _symbols(sequence):
    """One side of a pair as a tuple of symbols."""
    if isinstance(sequence, np.ndarray) and sequence.ndim == 1:
        sequence = sequence.tolist()
    if not isinstance(sequence, (str, list, tuple)):
        raise ValueError("a sequence must be a string, a list, a tuple or a 1-D "
                         f"array, got {type(sequence).__name__}")
    symbols = tuple(sequence)
    # None stands for "nothing", and NaN is not equal to itself
    if any(s is None or s != s for s in symbols):
        raise ValueError("None and NaN cannot be symbols")
    return symbols


def _pairs(X):
    pairs = []
    for pair in X:
        if not isinstance(pair, (list, tuple, np.ndarray)) or len(pair) != 2:
            raise ValueError(f"each item must be a (source, target) pair, got {pair!r}")
        pairs.append((_symbols(pair[0]), _symbols(pair[1])))
    if not pairs:
        raise ValueError("X holds no pairs")
    return pairs


def _by_shape(pairs, source_index, target_index):
    """Yield ``(rows, source ids, target ids)`` for the pairs of equal lengths,
    so that one pass of the dynamic program serves all of them."""
    groups = {}
    for row, (x, y) in enumerate(pairs):
        groups.setdefault((len(x), len(y)), []).append(row)
    unknown_x, unknown_y = len(source_index) + 1, len(target_index) + 1
    for (t, v), rows in groups.items():
        xs = [[source_index.get(s, unknown_x) for s in pairs[r][0]] for r in rows]
        ys = [[target_index.get(s, unknown_y) for s in pairs[r][1]] for r in rows]
        yield (rows, np.array(xs, dtype=np.intp).reshape(len(rows), t),
               np.array(ys, dtype=np.intp).reshape(len(rows), v))


def _lattice(delete, insert, substitute, combine):
    """The prefix table of ``n`` pairs, shape ``(n, T + 1, V + 1)``, in logs.

    ``delete (n, T)``, ``insert (n, V)`` and ``substitute (n, T, V)`` are the log
    probabilities of the operations. ``combine`` joins the three ways into a
    cell: ``np.logaddexp`` sums all paths, ``np.maximum`` keeps the best one.
    """
    n, t_max, v_max = substitute.shape
    table = np.full((n, t_max + 1, v_max + 1), -np.inf)
    table[:, 0, 0] = 0.0
    for t in range(t_max + 1):
        for v in range(v_max + 1):
            if t:
                table[:, t, v] = table[:, t - 1, v] + delete[:, t - 1]
            if v:
                table[:, t, v] = combine(table[:, t, v],
                                         table[:, t, v - 1] + insert[:, v - 1])
            if t and v:
                table[:, t, v] = combine(table[:, t, v],
                                         table[:, t - 1, v - 1] + substitute[:, t - 1, v - 1])
    return table


def _operations(log_probs, xs, ys):
    """The log probabilities that ``_lattice`` takes, for one group of pairs."""
    return log_probs[xs, 0], log_probs[0, ys], log_probs[xs[:, :, None], ys[:, None, :]]


class StochasticEditDistance(BaseEstimator):
    """Edit distance whose costs are learned from pairs (Ristad and Yianilos, 1998).

    Eric Sven Ristad and Peter N. Yianilos, "Learning String-Edit Distance",
    IEEE Transactions on Pattern Analysis and Machine Intelligence 20(5), 1998.
    The equation and section numbers below are those of the report version,
    arXiv:cmp-lg/9610005.

    Give it pairs that mean the same thing, such as (spelling, pronunciation) or
    (typed word, correct word). It learns how probable each substitution,
    insertion and deletion is. Use it when some edits are much more usual than
    others, so that the unit costs of ``levenshtein`` rank pairs badly.

    ``fit`` takes a list of ``(source, target)`` pairs. A side is a string (the
    symbols are its characters) or a list of symbols, such as phone names. The
    two sides have separate alphabets, and the distance is not symmetric.

    * ``distance(x, y)`` is the stochastic edit distance ``-log p(x, y)``, over
      all edit sequences (equation 4 of the paper).
    * ``viterbi_distance(x, y)`` takes only the most probable edit sequence,
      without the end mark (equation 3). It is the usual edit distance with the
      cost ``cost(a, b)`` for each operation; ``align`` gives the sequence.
    * A distance is above zero for two equal sequences too. A pair with a symbol
      that training did not show has the distance ``inf``.

    EM starts from a uniform table and finds a local maximum.

    Deviations from the paper: ``pseudocount`` is added to the expected count of
    each operation and of the end mark, so that no operation of the alphabets
    gets probability zero (section 3.3 of the paper advises this for the EM of
    its string classification model; 0 gives its plain algorithm). The tables
    hold logarithms, so long sequences do not underflow. The tied, mixture and
    string classification models of the paper are not here.

    Parameters
    ----------
    max_iter : the largest number of EM steps.
    tol : EM stops when a step raises its objective by less than ``tol`` per
        pair. The objective is the log likelihood plus ``pseudocount`` times the
        sum of the log probabilities.
    pseudocount : count added to each operation in each EM step.

    Attributes
    ----------
    source_symbols_, target_symbols_ : the alphabets, in order of first use.
    probs_ : ``(len(source) + 1, len(target) + 1)``. Row 0 holds the insertions,
        column 0 the deletions, the rest the substitutions. ``probs_[0, 0]`` is 0.
    end_prob_ : probability of the end mark.
    log_likelihood_ : ``log p`` of the training pairs, one value for each table
        that EM read; the first is the uniform table.
    n_iter_ : number of EM steps.
    """

    _estimator_tags = {"input": "pairs"}

    def __init__(self, max_iter=100, tol=1e-6, pseudocount=0.1):
        self.max_iter = max_iter
        self.tol = tol
        self.pseudocount = pseudocount

    def fit(self, X, y=None):
        if not self.max_iter >= 1:
            raise ValueError(f"max_iter must be at least 1, got {self.max_iter}")
        if not 0 <= self.pseudocount < np.inf:
            raise ValueError(f"pseudocount must be >= 0, got {self.pseudocount}")
        pairs = _pairs(X)
        source = dict.fromkeys(s for x, _ in pairs for s in x)
        target = dict.fromkeys(s for _, z in pairs for s in z)
        self.source_symbols_, self.target_symbols_ = list(source), list(target)
        self._source_index = {s: i for i, s in enumerate(source, 1)}
        self._target_index = {s: i for i, s in enumerate(target, 1)}
        shape = len(source) + 1, len(target) + 1
        groups = list(_by_shape(pairs, self._source_index, self._target_index))

        # uniform over the operations and the end mark
        probs = np.full(shape, 1.0 / (shape[0] * shape[1]))
        probs[0, 0] = 0.0
        end = 1.0 / (shape[0] * shape[1])
        self.log_likelihood_, self.n_iter_ = [], 0
        previous = -np.inf
        while self.n_iter_ < self.max_iter:
            counts, likelihood, penalty = self._expected_counts(probs, end, groups)
            self.log_likelihood_.append(likelihood)
            if likelihood + penalty - previous < self.tol * len(pairs):
                break
            previous = likelihood + penalty
            counts += self.pseudocount
            counts[0, 0] = 0.0
            end_count = len(pairs) + self.pseudocount
            total = counts.sum() + end_count
            probs, end = counts / total, end_count / total
            self.n_iter_ += 1
        self.probs_, self.end_prob_ = probs, float(end)
        return self

    def _expected_counts(self, probs, end, groups):
        """The E step: how often each operation is used, the log likelihood and
        the pseudocount penalty of the current table."""
        with np.errstate(divide="ignore"):
            log_probs, log_end = np.log(probs), np.log(end)
        counts = np.zeros(probs.size)
        likelihood = 0.0
        for _, xs, ys in groups:
            delete, insert, substitute = _operations(log_probs, xs, ys)
            forward = _lattice(delete, insert, substitute, np.logaddexp)
            # the backward table is the forward table of the reversed pair
            backward = _lattice(delete[:, ::-1], insert[:, ::-1],
                                substitute[:, ::-1, ::-1], np.logaddexp)[:, ::-1, ::-1]
            total = forward[:, -1, -1]
            likelihood += float(np.sum(total + log_end))
            total = total[:, None, None]
            width = probs.shape[1]
            deletions = forward[:, :-1, :] + delete[:, :, None] + backward[:, 1:, :]
            insertions = forward[:, :, :-1] + insert[:, None, :] + backward[:, :, 1:]
            substitutions = forward[:, :-1, :-1] + substitute + backward[:, 1:, 1:]
            # each use of an operation: its cell in the flat table, its log weight
            for ids, log_use in (
                    (np.broadcast_to(xs[:, :, None] * width, deletions.shape), deletions),
                    (np.broadcast_to(ys[:, None, :], insertions.shape), insertions),
                    (xs[:, :, None] * width + ys[:, None, :], substitutions)):
                counts += np.bincount(ids.ravel(), np.exp(log_use - total).ravel(),
                                      minlength=probs.size)
        penalty = 0.0
        if self.pseudocount:
            used = log_probs.ravel()[1:]                  # all but (nothing, nothing)
            penalty = float(self.pseudocount * (used.sum() + log_end))
        return counts.reshape(probs.shape), likelihood, penalty

    def _log_table(self):
        """``log probs_`` with a row and a column of ``-inf`` for unknown symbols."""
        check_is_fitted(self, "probs_")
        with np.errstate(divide="ignore"):
            return np.pad(np.log(self.probs_), ((0, 1), (0, 1)),
                          constant_values=-np.inf)

    def _totals(self, pairs, combine):
        """The last cell of the prefix table of each pair."""
        log_probs = self._log_table()
        out = np.empty(len(pairs))
        for rows, xs, ys in _by_shape(pairs, self._source_index, self._target_index):
            out[rows] = _lattice(*_operations(log_probs, xs, ys), combine)[:, -1, -1]
        return out

    def score_samples(self, X):
        """``log p(source, target)`` of each pair."""
        totals = self._totals(_pairs(X), np.logaddexp)
        return totals + np.log(self.end_prob_)

    def score(self, X, y=None):
        """Mean ``log p(source, target)`` of the pairs."""
        return float(np.mean(self.score_samples(X)))

    def distance(self, x, y):
        """Stochastic edit distance, ``-log p(x, y)``."""
        return -float(self.score_samples([(x, y)])[0])

    def viterbi_distance(self, x, y):
        """``-log`` of the probability of the most probable edit sequence."""
        return -float(self._totals(_pairs([(x, y)]), np.maximum)[0])

    def cost(self, a, b):
        """``-log`` probability of one operation. ``None`` means "nothing":
        ``cost(a, None)`` deletes ``a`` and ``cost(None, b)`` inserts ``b``."""
        if a is None and b is None:
            raise ValueError("(None, None) is not an edit operation")
        table = self._log_table()
        i = 0 if a is None else self._source_index.get(a, table.shape[0] - 1)
        j = 0 if b is None else self._target_index.get(b, table.shape[1] - 1)
        return -float(table[i, j])

    def align(self, x, y):
        """The most probable edit sequence, as a list of ``(a, b)`` operations."""
        log_probs = self._log_table()
        pairs = _pairs([(x, y)])
        x, y = pairs[0]
        _, xs, ys = next(_by_shape(pairs, self._source_index, self._target_index))
        delete, insert, substitute = _operations(log_probs, xs, ys)
        best = _lattice(delete, insert, substitute, np.maximum)[0]
        t, v = len(x), len(y)
        if best[t, v] == -np.inf:
            raise ValueError("no edit sequence has a probability above zero")
        path = []
        while t or v:
            # the same sums that filled the cell, so the equality is exact
            if t and v and best[t, v] == best[t - 1, v - 1] + substitute[0, t - 1, v - 1]:
                t, v = t - 1, v - 1
                path.append((x[t], y[v]))
            elif t and best[t, v] == best[t - 1, v] + delete[0, t - 1]:
                t -= 1
                path.append((x[t], None))
            else:
                v -= 1
                path.append((None, y[v]))
        return path[::-1]


__all__ = ["StochasticEditDistance"]
