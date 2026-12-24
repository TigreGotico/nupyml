"""Border following against hand-worked outlines, OpenCV values and brute force.

The brute force takes the topology from ``scipy.ndimage.label``: one outer
border for each 8-connected part, one hole border for each 4-connected
background region that does not reach the frame.
"""
import numpy as np
import pytest
from scipy import ndimage

from nupyml.image import border_following

CROSS = ndimage.generate_binary_structure(2, 1)     # 4-neighbourhood
SQUARE = ndimage.generate_binary_structure(2, 2)    # 8-neighbourhood


def _mask(*rows):
    return np.array([[c == "#" for c in row] for row in rows])


def _expected_tree(image):
    """{(is_hole, pixels): (is_hole, pixels) of the parent, or None}."""
    padded = np.pad(image, 1)
    parts, n_parts = ndimage.label(padded, structure=SQUARE)
    ground, n_ground = ndimage.label(~padded, structure=CROSS)
    near = [ndimage.binary_dilation(ground == r, CROSS) for r in range(n_ground + 1)]

    def pixels(part, region):
        found = np.argwhere((parts == part) & near[region]) - 1
        return frozenset(map(tuple, found.tolist()))

    def left_of_first(labels, value):
        row, column = np.argwhere(labels == value)[0]
        return row, column - 1

    outside = ground[0, 0]
    surround = {p: ground[left_of_first(parts, p)] for p in range(1, n_parts + 1)}
    owner = {r: parts[left_of_first(ground, r)]
             for r in range(1, n_ground + 1) if r != outside}

    def outer_key(p):
        return False, pixels(p, surround[p])

    def hole_key(r):
        return True, pixels(owner[r], r)

    tree = {outer_key(p): None if r == outside else hole_key(r)
            for p, r in surround.items()}
    tree.update({hole_key(r): outer_key(p) for r, p in owner.items()})
    return tree


def _check(image):
    borders, parent, is_hole = border_following(image)
    keys = [(bool(h), frozenset(map(tuple, b.tolist())))
            for b, h in zip(borders, is_hole)]
    found = {k: None if p < 0 else keys[p] for k, p in zip(keys, parent)}
    assert len(found) == len(keys), image.astype(int)
    assert found == _expected_tree(image), image.astype(int)
    for border in borders:      # a closed walk of single steps
        steps = np.abs(np.roll(border, -1, axis=0) - border).max(axis=1)
        assert np.all(steps == (len(border) > 1)), image.astype(int)


@pytest.mark.parametrize("shape", [(1, 1), (1, 6), (6, 1), (3, 4), (4, 4), (3, 5)])
def test_every_small_image(shape):
    size = shape[0] * shape[1]
    for code in range(2 ** size):
        _check((code >> np.arange(size) & 1).astype(bool).reshape(shape))


def test_random_images():
    rng = np.random.default_rng(0)
    for _ in range(600):
        shape = rng.integers(5, 16, size=2)
        _check(rng.random(shape) < rng.uniform(0.2, 0.85))


def test_nested_shapes_match_opencv():
    """cv2.findContours(RETR_TREE, CHAIN_APPROX_NONE), opencv 5.1.0, as (row, column)."""
    image = _mask("#######.",
                  "#.....#.",
                  "#.##..#.",
                  "#.#...##",
                  "#.....#.",
                  "#######.")
    borders, parent, is_hole = border_following(image)
    assert [list(map(tuple, b.tolist())) for b in borders] == [
        [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (5, 1), (5, 2), (5, 3),
         (5, 4), (5, 5), (5, 6), (4, 6), (3, 7), (2, 6), (1, 6), (0, 6), (0, 5),
         (0, 4), (0, 3), (0, 2), (0, 1)],
        [(1, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (1, 6), (2, 6), (3, 6),
         (4, 6), (5, 5), (5, 4), (5, 3), (5, 2), (5, 1), (4, 0), (3, 0), (2, 0)],
        [(2, 2), (3, 2), (2, 3)],
    ]
    assert parent.tolist() == [-1, 0, 1]
    assert is_hole.tolist() == [False, True, False]


def test_a_thin_line_is_walked_on_both_sides():
    borders, parent, is_hole = border_following(_mask("###"))
    assert borders[0].tolist() == [[0, 0], [0, 1], [0, 2], [0, 1]]
    assert parent.tolist() == [-1] and is_hole.tolist() == [False]


def test_single_pixel():
    borders, parent, is_hole = border_following([[1]])
    assert [b.tolist() for b in borders] == [[[0, 0]]]
    assert parent.tolist() == [-1] and is_hole.tolist() == [False]


@pytest.mark.parametrize("image", [np.zeros((3, 4)), np.zeros((0, 4)), np.zeros((0, 0))])
def test_no_foreground_gives_no_border(image):
    borders, parent, is_hole = border_following(image)
    assert borders == []
    assert parent.shape == is_hole.shape == (0,)
    assert parent.dtype.kind == "i" and is_hole.dtype == bool


def test_any_nonzero_value_is_foreground_and_input_is_not_changed():
    image = np.array([[0, 7, -2], [0, 0.5, 0]])
    original = image.copy()
    first = border_following(image)
    second = border_following(image != 0)
    assert [b.tolist() for b in first[0]] == [b.tolist() for b in second[0]]
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("image", [
    [1, 0, 1], np.ones((2, 2, 3)), 1, [[np.nan, 0]], [[np.inf, 0]],
    [["a", "b"]], [[1j, 0]],
])
def test_bad_input_raises(image):
    with pytest.raises(ValueError, match="binary must"):
        border_following(image)
