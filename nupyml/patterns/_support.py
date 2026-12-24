"""The smallest number of rows that reaches a support given as a fraction."""
import math


def min_count(min_support, n):
    if not 0 <= min_support <= 1:
        raise ValueError(
            f"min_support is a fraction of the rows, in [0, 1], got {min_support!r}; "
            "for a count of rows, give count / number_of_rows")
    # round first: 0.55 * 100 is 55.00000000000001
    # at least 1: a pattern that is in no row is never frequent
    return max(1, math.ceil(round(min_support * n, 9)))
