"""Dynamic programs over label chains, shared by every sequence tagger.

Sentences are sorted by length and processed in batches. A batch is padded to
its longest sentence, and one numpy step per time position handles the whole
batch, so the Python loop runs over positions, never over sentences or tokens.

A chain scores a path as ``start[y_0] + sum(emissions) + sum(transitions) +
end[y_last]``. With ``local=True`` each step is normalised over the next label
instead (a locally normalised chain, McCallum 2000), which gives the MEMM.

Viterbi decoding and forward-backward: Lafferty, McCallum and Pereira (2001).
"""
import numpy as np

MAX_BATCH = 1024


def logsumexp(values, axis):
    # Faster than scipy.special.logsumexp on these small trailing axes.
    peak = values.max(axis=axis, keepdims=True)
    peak = np.where(np.isfinite(peak), peak, 0.0)
    with np.errstate(divide="ignore"):
        total = np.log(np.exp(values - peak).sum(axis=axis, keepdims=True)) + peak
    return np.squeeze(total, axis=axis)


def _batches(lengths):
    """Yield ``(sentence ids, token index (B, T), mask (B, T))`` by length."""
    lengths = np.asarray(lengths)
    offsets = np.cumsum(lengths) - lengths
    order = np.argsort(lengths, kind="stable")
    last_token = int(lengths.sum()) - 1
    for lo in range(0, len(order), MAX_BATCH):
        ids = order[lo:lo + MAX_BATCH]
        steps = np.arange(lengths[ids].max())
        mask = steps[None, :] < lengths[ids][:, None]
        index = np.minimum(offsets[ids][:, None] + steps[None, :], last_token)
        yield ids, index, mask


def _first(emit, start, local):
    """Scores of the first label, ``(B, K)``."""
    scores = emit + start
    if local:
        scores = scores - logsumexp(scores, axis=1)[:, None]
    return scores


def _step(emit, transitions, local):
    """Scores of moving to a token, ``(B, previous label, next label)``."""
    scores = transitions[None, :, :] + emit[:, None, :]
    if local:
        scores = scores - logsumexp(scores, axis=2)[:, :, None]
    return scores


def _forward(emit, mask, transitions, start, local):
    alpha = np.empty_like(emit)
    alpha[:, 0] = _first(emit[:, 0], start, local)
    for t in range(1, emit.shape[1]):
        step = alpha[:, t - 1, :, None] + _step(emit[:, t], transitions, local)
        alpha[:, t] = np.where(mask[:, t, None], logsumexp(step, axis=1),
                               alpha[:, t - 1])
    return alpha


def viterbi(emissions, lengths, transitions, start, end, local=False):
    """Best label path of every sentence; returns a list of int arrays."""
    paths = [None] * len(lengths)
    identity = np.arange(emissions.shape[1])
    for ids, index, mask in _batches(lengths):
        emit = emissions[index]
        n_sent, n_steps, _ = emit.shape
        score = _first(emit[:, 0], start, local)
        back = np.empty((n_steps, n_sent, emit.shape[2]), dtype=np.intp)
        for t in range(1, n_steps):
            cand = score[:, :, None] + _step(emit[:, t], transitions, local)
            live = mask[:, t, None]
            back[t] = np.where(live, cand.argmax(axis=1), identity)
            score = np.where(live, cand.max(axis=1), score)
        label = (score + end).argmax(axis=1)
        path = np.empty((n_sent, n_steps), dtype=np.intp)
        rows = np.arange(n_sent)
        for t in range(n_steps - 1, 0, -1):
            path[:, t] = label
            label = back[t][rows, label]
        path[:, 0] = label
        for row, sentence in enumerate(ids):
            paths[sentence] = path[row, :lengths[sentence]].copy()
    return paths


def log_partition(emissions, lengths, transitions, start, end, local=False):
    """Log of the sum over all label paths, one value per sentence."""
    log_z = np.empty(len(lengths))
    for ids, index, mask in _batches(lengths):
        alpha = _forward(emissions[index], mask, transitions, start, local)
        log_z[ids] = logsumexp(alpha[:, -1] + end, axis=1)
    return log_z


def forward_backward(emissions, lengths, transitions, start, end,
                     sentence_weights=None, local=False):
    """Log partitions, log node marginals and summed edge marginals.

    Returns ``(log_z (S,), log_node (N, K), edge (K, K))``. ``edge`` is the
    expected count of each label pair over all sentences, each sentence scaled
    by its weight (1 when ``sentence_weights`` is None).
    """
    n_tokens, n_labels = emissions.shape
    log_z = np.empty(len(lengths))
    log_node = np.empty((n_tokens, n_labels))
    edge = np.zeros((n_labels, n_labels))
    for ids, index, mask in _batches(lengths):
        emit = emissions[index]
        n_steps = emit.shape[1]
        alpha = _forward(emit, mask, transitions, start, local)
        batch_log_z = logsumexp(alpha[:, -1] + end, axis=1)
        beta = np.empty_like(alpha)
        beta[:, -1] = end
        for t in range(n_steps - 2, -1, -1):
            step = _step(emit[:, t + 1], transitions, local)
            beta[:, t] = np.where(
                mask[:, t + 1, None],
                logsumexp(step + beta[:, t + 1, None, :], axis=2), end)
        log_z[ids] = batch_log_z
        batch_node = alpha + beta - batch_log_z[:, None, None]
        log_node[index[mask]] = batch_node[mask]
        weight = np.ones(len(ids)) if sentence_weights is None \
            else sentence_weights[ids]
        for t in range(1, n_steps):
            log_edge = (alpha[:, t - 1, :, None]
                        + _step(emit[:, t], transitions, local)
                        + beta[:, t, None, :] - batch_log_z[:, None, None])
            # A padded position holds scores of another sentence, which can overflow.
            log_edge[~mask[:, t]] = -np.inf
            edge += np.einsum("b,bij->ij", weight, np.exp(log_edge))
    return log_z, log_node, edge
