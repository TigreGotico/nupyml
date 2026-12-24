"""The check of the user and item ids of the recommenders."""
import numpy as np


def check_ids(*ids):
    """Refuse a negative id: as an index it reads a row from the end."""
    if any(np.min(x, initial=0) < 0 for x in ids):
        raise ValueError("a user or item id is negative")
