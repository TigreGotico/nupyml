"""Graph algorithms: importance, community detection, embeddings, kernels.

Most tests build a two-community graph (dense within, sparse between) and check
each method recovers the structure it should: importance ranks the hub, community
detection recovers the two groups, embeddings cluster by community, and the WL
kernel scores identical graphs above different ones.
"""
import numpy as np
import pytest

from nupyml.metrics import adjusted_rand_score
from nupyml.graph import (pagerank, hits, centrality, louvain,
                         label_propagation, modularity, DeepWalk, Node2Vec,
                         weisfeiler_lehman_kernel)


@pytest.fixture
def two_communities():
    rng = np.random.RandomState(0)
    n = 24
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            same = (i < 12) == (j < 12)
            if rng.uniform() < (0.6 if same else 0.04):
                A[i, j] = A[j, i] = 1
    truth = np.array([0] * 12 + [1] * 12)
    return A, truth


# --- importance -----------------------------------------------------------

def test_pagerank_is_a_distribution(two_communities):
    A, _ = two_communities
    pr = pagerank(A)
    assert pr.sum() == pytest.approx(1.0)
    assert np.all(pr >= 0)


def test_pagerank_ranks_a_hub_highest():
    """A star: the centre should get the most PageRank."""
    n = 10
    A = np.zeros((n, n))
    A[0, 1:] = 1                                # node 0 points to all others
    A[1:, 0] = 1
    pr = pagerank(A)
    assert np.argmax(pr) == 0


def test_pagerank_handles_dangling_nodes():
    """A node with no out-links must not absorb all the rank (the teleport fix)."""
    A = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]], float)   # node 2 dangles
    pr = pagerank(A)
    assert np.all(np.isfinite(pr))
    assert pr.sum() == pytest.approx(1.0)


def test_hits_returns_hub_and_authority_scores(two_communities):
    A, _ = two_communities
    hubs, auth = hits(A)
    assert hubs.shape == (len(A),) and auth.shape == (len(A),)


def test_centralities_disagree_meaningfully():
    """A bridge node joining two clusters has high betweenness but low degree --
    the measures capture different notions of 'central'."""
    # two triangles joined by a single bridge node (index 3)
    A = np.zeros((7, 7))
    for i, j in [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (4, 5), (5, 6), (4, 6)]:
        A[i, j] = A[j, i] = 1
    deg = centrality(A, "degree")
    btw = centrality(A, "betweenness")
    # node 3 (the bridge) has modest degree but the highest betweenness
    assert np.argmax(btw) == 3
    assert np.argmax(deg) != 3


def test_eigenvector_centrality_is_a_distribution(two_communities):
    A, _ = two_communities
    c = centrality(A, "eigenvector")
    assert c.sum() == pytest.approx(1.0, abs=1e-6)
    assert np.all(c >= 0)


# --- community detection --------------------------------------------------

def test_louvain_recovers_communities(two_communities):
    A, truth = two_communities
    labels = louvain(A, random_state=0)
    assert adjusted_rand_score(truth, labels) > 0.8


def test_louvain_discovers_the_number_of_communities(two_communities):
    """Unlike k-means, the count is found, not specified -- and here it should be
    the true two."""
    A, _ = two_communities
    labels = louvain(A, random_state=0)
    assert len(set(labels)) == 2


def test_label_propagation_recovers_communities(two_communities):
    A, truth = two_communities
    labels = label_propagation(A, random_state=0)
    assert adjusted_rand_score(truth, labels) > 0.8


def test_modularity_prefers_the_true_partition(two_communities):
    """The true community split should score higher modularity than a random one."""
    A, truth = two_communities
    rng = np.random.RandomState(0)
    random_partition = rng.randint(0, 2, len(A))
    assert modularity(A, truth) > modularity(A, random_partition)


def test_modularity_of_no_edges_is_zero():
    assert modularity(np.zeros((5, 5)), np.arange(5)) == 0.0


# --- node embeddings ------------------------------------------------------

def test_deepwalk_clusters_by_community(two_communities):
    """Nodes in the same community should have more similar embeddings than nodes
    across communities."""
    A, _ = two_communities
    dw = DeepWalk(n_dim=32, walk_length=20, n_walks=10, n_epochs=5,
                  random_state=0).fit(A)
    same = np.mean([dw.similarity(i, j) for i in range(12) for j in range(i + 1, 12)])
    cross = np.mean([dw.similarity(i, j) for i in range(12) for j in range(12, 24)])
    assert same > cross


def test_deepwalk_embedding_shape(two_communities):
    A, _ = two_communities
    dw = DeepWalk(n_dim=16, n_walks=5, walk_length=10, n_epochs=3,
                  random_state=0).fit(A)
    assert dw.embeddings_.shape == (len(A), 16)


def test_node2vec_biased_walks_run(two_communities):
    """node2vec with p/q != 1 uses biased walks; it should still embed and
    cluster."""
    A, _ = two_communities
    nv = Node2Vec(n_dim=32, walk_length=20, n_walks=10, n_epochs=5,
                  p=0.5, q=2.0, random_state=0).fit(A)
    same = np.mean([nv.similarity(i, j) for i in range(12) for j in range(i + 1, 12)])
    cross = np.mean([nv.similarity(i, j) for i in range(12) for j in range(12, 24)])
    assert same > cross


# --- graph kernel ---------------------------------------------------------

def test_wl_kernel_scores_identical_graphs_highest():
    """Two copies of a graph must be more similar than either is to a different
    graph -- and a graph is most similar to itself."""
    rng = np.random.RandomState(0)
    g1 = (rng.uniform(size=(10, 10)) < 0.3).astype(float)
    g1 = np.triu(g1, 1); g1 = g1 + g1.T
    g2 = g1.copy()
    g3 = np.zeros((10, 10)); g3[:4, :4] = 1 - np.eye(4)     # a small clique
    K = weisfeiler_lehman_kernel([g1, g2, g3])
    assert K[0, 1] > K[0, 2]                    # identical > different
    assert K[0, 0] >= K[0, 2]


def test_wl_kernel_is_symmetric_and_positive():
    rng = np.random.RandomState(1)
    graphs = []
    for _ in range(4):
        g = (rng.uniform(size=(8, 8)) < 0.4).astype(float)
        g = np.triu(g, 1); graphs.append(g + g.T)
    K = weisfeiler_lehman_kernel(graphs)
    assert np.allclose(K, K.T)                  # a kernel matrix is symmetric
    assert np.all(K >= 0)                       # count dot-products are nonnegative


def test_wl_kernel_is_permutation_invariant():
    """Relabelling a graph's nodes must not change its similarity to another --
    the invariance the sorted-neighbour trick provides."""
    rng = np.random.RandomState(0)
    g = (rng.uniform(size=(8, 8)) < 0.4).astype(float)
    g = np.triu(g, 1); g = g + g.T
    perm = rng.permutation(8)
    g_permuted = g[np.ix_(perm, perm)]          # same graph, renumbered
    K = weisfeiler_lehman_kernel([g, g_permuted])
    assert K[0, 1] == pytest.approx(K[0, 0])    # identical up to relabelling


def _ring_of_cliques(count, size):
    A = np.kron(np.eye(count), np.ones((size, size)) - np.eye(size))
    for c in range(count):
        i, j = c * size, ((c + 1) % count) * size + 1
        A[i, j] = A[j, i] = 1
    return A


@pytest.mark.parametrize("seed", range(5))
def test_louvain_finds_each_clique_of_a_ring(seed):
    """One group for each clique has Q = 10/11 - 1/20, more than pairs of cliques."""
    A = _ring_of_cliques(20, 5)
    labels = louvain(A, random_state=seed)
    assert adjusted_rand_score(np.repeat(np.arange(20), 5), labels) == 1.0
    assert modularity(A, labels) == pytest.approx(10 / 11 - 1 / 20)


def _weighted_graph():
    """Four loose groups with gamma weights, self loops and four nodes without edges."""
    rng = np.random.RandomState(5)
    group = np.repeat(np.arange(4), 20)
    edges = rng.rand(80, 80) < np.where(group[:, None] == group, 0.4, 0.05)
    upper = np.triu(edges * rng.gamma(2.0, size=(80, 80)), 1)
    A = np.zeros((84, 84))
    A[:80, :80] = upper + upper.T
    A[np.arange(0, 84, 7), np.arange(0, 84, 7)] = 2 * rng.gamma(3.0, size=12)
    return A


def test_louvain_is_as_good_as_networkx_on_weights_loops_and_lone_nodes():
    """louvain_communities of NetworkX 3.7 gives a mean of 0.438 over 50 seeds, and
    values from 0.407 to 0.464. NetworkX reads half of a diagonal entry as the loop."""
    A = _weighted_graph()
    Q = [modularity(A, louvain(A, random_state=seed)) for seed in range(20)]
    assert np.mean(Q) > 0.42 and max(Q) > 0.45
    labels = louvain(A, random_state=0)
    alone = np.flatnonzero((A - np.diag(np.diag(A))).sum(axis=1) == 0)
    assert len(alone) == 4
    assert all((labels == labels[i]).sum() == 1 for i in alone)
    assert sorted(set(labels)) == list(range(labels.max() + 1))


def _best_modularity(A):
    """The maximum over all partitions."""
    best = -1.0
    stack = [[0]]
    while stack:
        labels = stack.pop()
        if len(labels) == len(A):
            best = max(best, modularity(A, labels))
        else:
            stack.extend(labels + [k] for k in range(max(labels) + 2))
    return best


def test_louvain_reaches_the_exact_maximum_on_small_graphs():
    rng = np.random.RandomState(0)
    for _ in range(12):
        upper = np.triu(rng.randint(1, 5, (7, 7)) * (rng.rand(7, 7) < 0.45))
        A = (upper + upper.T).astype(float)          # the diagonal holds self loops
        found = max(modularity(A, louvain(A, random_state=seed)) for seed in range(10))
        assert found == pytest.approx(_best_modularity(A))


def test_louvain_reads_a_one_sided_matrix_as_undirected():
    A = _weighted_graph()
    one_sided = 2 * np.triu(A, 1) + np.diag(np.diag(A))
    assert np.array_equal(louvain(one_sided, random_state=0), louvain(A, random_state=0))


@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf])
def test_louvain_rejects_negative_and_non_finite_weights(bad):
    with pytest.raises(ValueError, match="at least 0"):
        louvain([[0.0, bad], [bad, 0.0]])


def test_louvain_without_edges_leaves_each_node_alone():
    assert louvain(np.zeros((3, 3))).tolist() == [0, 1, 2]


class _CountPasses(np.random.RandomState):
    passes = 0

    def permutation(self, n):
        self.passes += 1
        return super().permutation(n)


def test_label_propagation_stops_when_each_node_has_a_majority_label():
    """A random tie-break can change a label for ever. The stop rule of the paper
    (step 5) lets a tie count as settled."""
    data = np.random.RandomState(0)
    passes = []
    for seed in range(20):
        upper = np.triu(data.rand(100, 100) < 0.04, 1).astype(float)
        A = upper + upper.T
        rng = _CountPasses(seed)
        labels = label_propagation(A, random_state=rng)
        votes = A @ np.eye(labels.max() + 1)[labels]
        assert np.all(votes[np.arange(100), labels] == votes.max(axis=1))
        passes.append(rng.passes)
    assert max(passes) < 40


@pytest.mark.parametrize("loop", [0.0, 50.0])
def test_label_propagation_reads_the_weights(loop):
    """All 30 nodes are linked, and only the weights hold the two groups. A self loop
    of any weight changes nothing."""
    group = np.repeat([0, 1], 15)
    A = np.where(group[:, None] == group, 1.0, 0.01)
    np.fill_diagonal(A, loop)
    for seed in range(5):
        assert adjusted_rand_score(group, label_propagation(A, random_state=seed)) == 1.0


@pytest.mark.parametrize("left, right", [([1.0], [1.0]), ([0.1, 0.2], [0.3])])
def test_label_propagation_breaks_ties_at_random(left, right):
    """Node 5 has equal weight to two cliques, also where 0.1 + 0.2 is not 0.3 in
    floating point, so it joins each of them for about half of the seeds."""
    A = np.zeros((11, 11))
    A[:5, :5] = A[6:, 6:] = 1.0
    np.fill_diagonal(A, 0.0)
    A[5, :len(left)] = A[:len(left), 5] = left
    A[5, 6:6 + len(right)] = A[6:6 + len(right), 5] = right
    joined = [labels[5] == labels[4] for labels in
              (label_propagation(A, random_state=seed) for seed in range(60))]
    assert 15 <= sum(joined) <= 45


@pytest.mark.parametrize("weight", [-1.0, np.nan, np.inf])
def test_label_propagation_rejects_a_weight_that_is_no_weight(weight):
    A = np.array([[0.0, weight], [weight, 0.0]])
    with pytest.raises(ValueError, match="edge weights"):
        label_propagation(A)


def test_label_propagation_reads_a_directed_graph_by_row():
    """Node 2 follows node 0 with weight 2 and node 1 with weight 1. They follow nobody."""
    A = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 1.0, 0.0]])
    for seed in range(10):
        labels = label_propagation(A, random_state=seed)
        assert labels[2] == labels[0] != labels[1]
