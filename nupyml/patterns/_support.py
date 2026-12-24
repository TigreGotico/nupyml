"""The smallest number of rows that reaches a support given as a fraction."""
import math


def min_count(min_support, n):
    # round first: 0.55 * 100 is 55.00000000000001
    # at least 1: a pattern that is in no row is never frequent
    return max(1, math.ceil(round(min_support * n, 9)))
