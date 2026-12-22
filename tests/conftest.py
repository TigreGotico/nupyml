"""onnxruntime ignores OMP_NUM_THREADS, so the sessions of the suite get one thread here."""
from pathlib import Path
import pytest
import importlib.util

if importlib.util.find_spec("onnxruntime"):
    import onnxruntime

    class OneThreadSession(onnxruntime.InferenceSession):
        def __init__(self, path_or_bytes, sess_options=None, *args, **kwargs):
            options = sess_options or onnxruntime.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            super().__init__(path_or_bytes, options, *args, **kwargs)

    onnxruntime.InferenceSession = OneThreadSession


def pytest_collection_modifyitems(items):
    """Strict xfail for the tests of #38, #39, #44 and of the sparse helpers, until the fix."""
    ids = set((Path(__file__).parent / "xfail_before_fix.txt").read_text().split("\n"))
    for item in items:
        if item.nodeid in ids:
            item.add_marker(pytest.mark.xfail(reason="#38 #39 #44", strict=True))
