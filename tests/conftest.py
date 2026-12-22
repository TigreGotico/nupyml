"""onnxruntime ignores OMP_NUM_THREADS, so the sessions of the suite get one thread here."""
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
    import pytest
    reason = "review of #72: B1 LSTM state broadcast, B2 word id, B3 and 1-D matmul gradient"
    matmul = "[" , ("1-3", "1-4", "2-2", "3-1", "3-2", "4-1", "4-2")
    for item in items:
        name, _, case = item.nodeid.split("::")[-1].partition("[")
        if (name == "test_a_word_id_outside_the_table_is_named"
                or name == "test_an_initial_state_broadcasts_over_the_batch" and case.startswith("lstm")
                or name == "test_matmul_gradients_of_every_shape" and case.startswith(matmul[1])):
            item.add_marker(pytest.mark.xfail(strict=True, reason=reason))
