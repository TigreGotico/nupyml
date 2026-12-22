"""Fitted trees as tables, for a graph that walks all trees at once."""
from dataclasses import dataclass

import numpy as np


@dataclass
class _TreeTables:
    """The nodes of all trees, numbered from 0 across the trees.

    A leaf is its own ``left`` and ``right``, so one more step keeps the walk
    in place. ``depth`` is the number of steps that bring every walk to a leaf.
    """

    roots: np.ndarray       # int64 [n_trees]
    feature: np.ndarray     # int64 [n_nodes]; 0 at a leaf
    threshold: np.ndarray   # float64 [n_nodes]
    missing_left: np.ndarray  # bool [n_nodes]
    left: np.ndarray        # int64 [n_nodes]
    right: np.ndarray       # int64 [n_nodes]
    value: np.ndarray       # float64 [n_nodes, n_outputs]
    depth: int


def tree_tables(trees):
    """The ``_TreeTables`` of fitted ``tree_`` roots."""
    rows, roots, depth = [], [], 0
    for root in trees:
        first = len(rows)
        roots.append(first)
        level = [root]
        rows.extend(level)
        steps = 0
        while any(not node.is_leaf for node in level):
            level = [child for node in level if not node.is_leaf
                     for child in (node.left, node.right)]
            rows.extend(level)
            steps += 1
        depth = max(depth, steps)
    number = {id(node): i for i, node in enumerate(rows)}
    leaf = np.array([node.is_leaf for node in rows])
    own = np.arange(len(rows))
    return _TreeTables(
        roots=np.array(roots, dtype=np.int64),
        feature=np.array([0 if node.is_leaf else node.feature for node in rows], dtype=np.int64),
        threshold=np.array([node.threshold for node in rows], dtype=np.float64),
        missing_left=np.array([node.missing_left for node in rows], dtype=bool),
        left=np.where(leaf, own, [number[id(n.left)] if not n.is_leaf else 0 for n in rows]),
        right=np.where(leaf, own, [number[id(n.right)] if not n.is_leaf else 0 for n in rows]),
        value=np.array([np.atleast_1d(node.value) for node in rows], dtype=np.float64),
        depth=depth)
