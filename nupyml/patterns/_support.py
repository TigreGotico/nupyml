"""The smallest number of rows that reaches a support given as a fraction."""
import math

SLACK = 1e-9                        # np.arange(0.2, 1.05, 0.1) ends at 1.0000000000000002


def min_count(min_support, n):
    if not -SLACK <= min_support <= 1 + SLACK:
        raise ValueError(
            f"min_support is a fraction of the rows, in [0, 1], got {min_support!r}; "
            "for a count of rows, give count / number_of_rows")
    # round first: 0.55 * 100 is 55.00000000000001
    # at least 1: a pattern that is in no row is never frequent
    return max(1, min(n, math.ceil(round(min_support * n, 9))))
