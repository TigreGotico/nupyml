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
