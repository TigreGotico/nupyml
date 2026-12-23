"""Community detection: finding groups of densely-connected nodes."""
import numpy as np

from ..utils import check_random_state


def modularity(A, labels):
    """How much better-than-random the given partition is.

    Modularity compares the fraction of edges INSIDE communities to what you would
    expect if the same-degree nodes were wired up at random::

        Q = (1/2m) sum_ij [A_ij - k_i k_j / 2m] * [same community?]

    A high Q means the partition captures real density -- many more within-group
    edges than chance. It is the objective community detection maximises, and the
    yardstick for comparing partitions. Values above ~0.3 usually indicate genuine
    community structure.

    ``A`` is a symmetric matrix of edge weights. The degree of a node is its row
    sum, so a self loop of weight ``w`` is ``2 w`` on the diagonal: both of its ends
    are at the node.
    """
    A = np.asarray(A, float)
    labels = np.asarray(labels)
    m = A.sum() / 2
    if m == 0:
        return 0.0
    k = A.sum(axis=1)
    same = labels[:, None] == labels[None, :]
    # observed minus expected edge fraction, summed within communities
    Q = np.sum((A - np.outer(k, k) / (2 * m)) * same) / (2 * m)
    return float(Q)


def louvain(A, max_iter=100, random_state=None):
    """Greedy modularity maximisation -- the standard community detector.

    THE ALGORITHM
    -------------
    Two phases repeated, until the first one moves nothing. LOCAL MOVING: with every node its own community, visit
    nodes in turn and move each into the neighbouring community that most raises
    modularity, until no move helps. AGGREGATION: collapse each community into a
    single super-node and start again on the smaller graph. The weights between two
    communities add up to one edge, and the weights inside one become a self loop,
    so each partition of the small graph has the modularity of the partition of
    the full graph that it stands for.
    Each pass builds coarser communities, and the number of communities is
    DISCOVERED, not specified -- unlike k-means, you do not say how many.

    It is greedy and fast (near-linear in practice), which is why Louvain scales
    to graphs with millions of nodes where exact modularity maximisation (NP-hard)
    is hopeless. The trade is the usual greedy caveat: it finds a strong local
    optimum, not necessarily the global one, and can occasionally produce slightly
    disconnected communities -- which is what the Leiden refinement later fixed.

    ``A`` holds finite edge weights of at least 0. The graph is undirected: a matrix that is
    not symmetric is read as ``(A + A.T) / 2``. A diagonal entry is a self loop, with
    the convention of ``modularity``. A node with no edge to another node keeps a
    community of its own. ``max_iter`` limits the passes over the nodes on each level.
    Returns one label for each node, numbered from 0.

    Blondel, Guillaume, Lambiotte & Lefebvre (2008), arXiv:0803.0476.
    """
    A = np.asarray(A, float)
    if not np.all((A >= 0) & np.isfinite(A)):
        raise ValueError("louvain needs finite edge weights of at least 0")
    A = (A + A.T) / 2
    rng = check_random_state(random_state)
    labels = np.arange(len(A))
    if A.sum() == 0:
        return labels

    while True:
        groups = _local_moving(A, max_iter, rng)
        labels = groups[labels]
        k = groups.max() + 1
        if k == len(A):                 # nothing merged
            return labels
        member = np.eye(k)[groups]
        A = member.T @ A @ member       # one super-node for each group


def _local_moving(A, max_iter, rng):
    """Move single nodes between groups while modularity rises.

    For a node ``i`` taken out of its group, the gain of a group C is, up to the
    factor ``1/m``, the weight from ``i`` to C minus ``k_i * degree(C) / 2m``. The
    group that ``i`` came from competes on the same terms.
    """
    n = len(A)
    two_m = A.sum()
    degree = A.sum(axis=1)
    labels = np.arange(n)
    total = degree.copy()               # summed degree of each group
    for _ in range(max_iter):
        moved = False
        for i in rng.permutation(n):
            row = A[i].copy()
            row[i] = 0                  # a self loop moves along with the node
            old = labels[i]
            total[old] -= degree[i]
            weight = np.bincount(labels, weights=row, minlength=n)
            gain = weight - degree[i] * total / two_m
            gain[weight == 0] = -np.inf     # only groups of neighbours
            best = np.argmax(gain)
            stay = weight[old] - degree[i] * total[old] / two_m
            # the margin keeps rounding errors from moving a node back and forth
            if gain[best] > stay + 1e-12 * two_m:
                labels[i] = best
                moved = True
            total[labels[i]] += degree[i]
        if not moved:
            break
    return np.unique(labels, return_inverse=True)[1]


def label_propagation(A, max_iter=100, random_state=None):
    """Let each node take the majority label of its neighbours, until stable.

    THE IDEA
    --------
    Start with every node uniquely labelled. Repeatedly, in random order, set each
    node's label to whichever label is most common among its neighbours, where each
    neighbour counts with the weight of its edge. Densely connected groups quickly
    converge to a shared label. The method stops when each node has a label that is
    the most common one around it; a tie counts, because ties are broken at random and
    a label can change forever between two equal ones. It uses NO objective
    function and NO parameters -- communities emerge purely from local majority
    voting.

    Near-linear time and dead simple, which makes it a favourite for huge graphs.
    The cost of that simplicity: it is stochastic (the random visiting order
    changes the result) and can be unstable -- it can collapse everything into one
    community. Run it a few times and take the best by modularity.

    ``A`` holds finite edge weights of at least 0. Row ``i`` holds the neighbours of
    node ``i``, so a directed graph is read by row. A self loop is not a neighbour.
    ``max_iter`` limits the passes over the nodes.

    Raghavan, Albert & Kumara (2007), arXiv:0709.2938. The weights are an extension;
    with equal weights it is the method of the paper.
    """
    A = np.asarray(A, float)
    if not np.all((A >= 0) & np.isfinite(A)):
        raise ValueError("label_propagation needs finite edge weights of at least 0")
    rng = check_random_state(random_state)
    n = len(A)
    labels = np.arange(n)
    adj = [np.flatnonzero((A[i] > 0) & (np.arange(n) != i)) for i in range(n)]

    def most_common(i):
        """The labels with the largest summed weight around node ``i``."""
        votes = np.bincount(labels[adj[i]], weights=A[i, adj[i]])
        return np.flatnonzero(votes >= votes.max() * (1 - 1e-12))

    linked = [i for i in range(n) if len(adj[i])]
    for _ in range(max_iter):
        for i in rng.permutation(n):
            if len(adj[i]):
                labels[i] = rng.choice(most_common(i))
        if all(labels[i] in most_common(i) for i in linked):
            break
    _, labels = np.unique(labels, return_inverse=True)
    return labels


__all__ = ["louvain", "label_propagation", "modularity"]
