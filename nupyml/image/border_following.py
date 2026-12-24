"""Border following: the outlines of a binary image and how they nest."""
import numpy as np

# Offsets (row, column) of the 8 neighbours, clockwise on the screen from north.
_STEPS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))
_EAST, _WEST = 2, 6


def border_following(binary):
    """Outlines of a binary image and their nesting (Suzuki and Abe, 1985).

    S. Suzuki and K. Abe, "Topological structural analysis of digitized binary
    images by border following", Computer Vision, Graphics, and Image
    Processing 30(1), 32-46. A raster scan finds a pixel where a border not yet
    followed starts, walks once round it, and marks its pixels with its number.
    The last border number met on the row gives the parent of the next one.
    Use it to get the outline of each part of a mask and to know which outline
    lies inside which; ``label`` gives only the parts.

    This is Algorithm 1 of the paper: foreground is 8-connected, background is
    4-connected. The paper assumes a zero frame; here the image is padded, so a
    shape may touch the edge. The frame is not returned as a border.

    Parameters
    ----------
    binary : array of shape (height, width)
        Nonzero pixels are foreground.

    Returns
    -------
    borders : list of int arrays of shape (n_points, 2)
        The (row, column) pixels of each closed border, in walking order, in
        the order in which the scan meets the borders. All are foreground
        pixels. The last point is next to the first. A line one pixel wide is
        walked on both sides, so the pixels between its two ends occur
        twice.
    parent : int array of shape (n_borders,)
        Index of the border that directly surrounds each one, or -1.
    is_hole : bool array of shape (n_borders,)
        True for the border round a hole, False for the outer border of a part.
    """
    image = np.asarray(binary)
    if image.ndim != 2:
        raise ValueError(f"binary must be 2-dimensional, got shape {image.shape}")
    if image.dtype.kind not in "biuf" or not np.isfinite(image).all():
        raise ValueError("binary must hold finite booleans or numbers")

    padded = np.pad(image != 0, 1).astype(int)
    width = padded.shape[1]
    f = padded.ravel().tolist()     # 0, 1, or +/- the number of a border
    steps = [dr * width + dc for dr, dc in _STEPS]

    borders, parent, is_hole = [], [], []
    row, last = 0, 1                # number 1 is the frame, which is a hole
    for start in np.flatnonzero(padded).tolist():
        if start // width != row:
            row, last = start // width, 1
        outer = f[start] == 1 and f[start - 1] == 0
        if outer or (f[start] >= 1 and f[start + 1] == 0):
            if not outer and f[start] > 1:
                last = f[start]
            # Table 1: a border of the other kind than the last one is its
            # child; one of the same kind is its sibling.
            met = last - 2          # index of that border, -1 for the frame
            met_is_hole = met < 0 or is_hole[met]
            is_hole.append(not outer)
            parent.append(met if met_is_hole == outer else parent[met])
            points = _follow(f, steps, start, _WEST if outer else _EAST,
                             len(borders) + 2)
            borders.append(np.stack(np.divmod(points, width), axis=1) - 1)
        if f[start] != 1:
            last = abs(f[start])
    return borders, np.array(parent, dtype=int), np.array(is_hole, dtype=bool)


def _follow(f, steps, start, direction, number):
    """Walk one border from ``start``, mark it in ``f``, return its pixels.

    ``direction`` points from ``start`` to the background pixel that made it a
    starting point.
    """
    for turn in range(8):           # clockwise: the pixel that ends the walk
        first = (direction + turn) % 8
        if f[start + steps[first]]:
            break
    else:                           # a single pixel
        f[start] = -number
        return [start]

    end = start + steps[first]
    here, back = start, first       # ``back`` points to the previous pixel
    points = []
    while True:
        east_is_background = False
        for turn in range(1, 9):    # counterclockwise from the previous pixel
            ahead = (back - turn) % 8
            if f[here + steps[ahead]]:
                break
            east_is_background |= ahead == _EAST
        # -number stops a later scan from starting a hole border here.
        if east_is_background:
            f[here] = -number
        elif f[here] == 1:
            f[here] = number
        points.append(here)
        there = here + steps[ahead]
        if there == start and here == end:
            return points
        here, back = there, (ahead + 4) % 8


__all__ = ["border_following"]
