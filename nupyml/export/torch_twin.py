"""The PyTorch twin of a nupyml model: ``torch.nn`` layers with equal weights."""


def to_torch(obj, *, exact=False):
    """Return a ``torch.nn.Module`` in eval mode that computes what ``obj`` computes.

    The weights of the twin are a float32 copy. ``obj`` is one of these:

    * A fitted linear tagger of ``nupyml.sequence``. ``forward(ids)`` takes
      hashed feature ids ``(..., n_slots)`` and returns the label scores
      ``(..., n_labels)``. An id of ``-1`` or outside the table adds nothing.
    * A ``nupyml.nn.SequenceTagger``. ``forward(words, chars=None,
      lengths=None)`` returns the emissions ``(N, T, num_labels)``.
    * A feed-forward ``nupyml.nn.Sequential``, or one of its layers.

    A tagger with a chain has ``transitions`` (row = previous label), ``start``
    and ``end``. ``forward`` does not decode: the host does.

    ``exact=True`` is for a linear tagger only. The weights are the integers of
    ``to_linear_table`` with no scale, so the argmax of a tagger with no chain
    equals ``predict_linear_table``. A float32 sum of integers is exact while
    it stays below 2^24.

    The twin is for these exact classes. A subclass can compute something
    else, so it has no twin.

    Raises ``TypeError`` that names the object or the layer with no twin, and
    ``ImportError`` with no ``torch``: install ``nupyml[loom]``.
    """
    try:
        import torch  # noqa: F401
    except ImportError as error:
        raise ImportError("to_torch needs torch: install nupyml[loom]") from error
    from ._torch_layers import build
    return build(obj, exact).eval()
