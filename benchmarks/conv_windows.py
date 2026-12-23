"""Time of convolution, max pooling and embedding against the same with fancy indices.

The ``indexed_*`` functions gather patches with index arrays, multiply them with
``np.einsum`` and scatter gradients with ``np.add.at``. ``nupyml`` uses strided views,
``np.tensordot``, sliced additions and a sparse product. The script checks that values
and gradients are equal. A speedup is the ratio of the median CPU times of one forward
and one backward pass on one BLAS thread, over ``ROUNDS`` alternating rounds. The script
measures in ``RUNS`` separate processes and writes the lowest and the highest speedup to
``benchmarks/results/conv_windows.json``.

    python benchmarks/conv_windows.py
"""
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np  # noqa: E402

from nupyml.autograd import Tensor  # noqa: E402
from nupyml.autograd import functional as F  # noqa: E402

RESULT = Path(__file__).parent / "results" / "conv_windows.json"
ROUNDS, RUNS = 15, 3
# image, weight, stride, padding
CONVOLUTIONS = [((8, 16, 32, 32), (16, 16, 3, 3), 1, 1), ((8, 64, 16, 16), (64, 64, 3, 3), 1, 1),
                ((8, 64, 16, 16), (64, 64, 1, 1), 1, 0), ((4, 3, 96, 96), (32, 3, 7, 7), 2, 3)]
POOLS = [(2, 2), (3, 2)]
EMBEDDINGS = [(1000, 64), (20000, 128)]
TOKENS = (32, 64)


def patch_index(shape, kh, kw, stride, padding):
    _, c, h, w = shape
    out_h, out_w = ((side + 2 * padding - k) // stride + 1 for side, k in ((h, kh), (w, kw)))
    k, i, j = (a.reshape(-1, 1) for a in np.indices((c, kh, kw)))
    a, b = (stride * a.reshape(1, -1) for a in np.indices((out_h, out_w)))
    return (slice(None), k, i + a, j + b), out_h, out_w


def indexed_conv2d(x, weight, stride, padding):
    (n, c, h, w), (f, _, kh, kw), p = x.shape, weight.shape, padding
    index, out_h, out_w = patch_index(x.shape, kh, kw, stride, p)
    cols = np.pad(x.data, ((0, 0), (0, 0), (p, p), (p, p)))[index]
    flat = weight.data.reshape(f, -1)
    out = np.einsum("fk,nkl->nfl", flat, cols).reshape(n, f, out_h, out_w)

    def backward(g):
        g = g.reshape(n, f, -1)
        weight._accumulate(np.einsum("nfl,nkl->fk", g, cols).reshape(weight.shape))
        padded = np.zeros((n, c, h + 2 * p, w + 2 * p))
        np.add.at(padded, index, np.einsum("fk,nfl->nkl", flat, g))
        x._accumulate(padded[:, :, p:p + h, p:p + w])

    return Tensor._make(out, (x, weight), backward, "conv2d")


def indexed_max_pool2d(x, k, s):
    windows = np.lib.stride_tricks.sliding_window_view(x.data, (k, k), (2, 3))[:, :, ::s, ::s]
    flat = windows.reshape(*windows.shape[:4], k * k)
    argmax = flat.argmax(axis=-1)
    out = np.take_along_axis(flat, argmax[..., None], axis=-1)[..., 0]

    def backward(g):
        full = np.zeros_like(x.data)
        ii, jj = np.unravel_index(argmax, (k, k))
        n, c, a, b = np.indices(argmax.shape)
        np.add.at(full, (n, c, a * s + ii, b * s + jj), g)
        x._accumulate(full)

    return Tensor._make(out, (x,), backward, "max_pool2d")


def indexed_embedding(tokens, weight):
    def backward(g):
        full = np.zeros_like(weight.data)
        np.add.at(full, tokens.ravel(), g.reshape(-1, weight.shape[1]))
        weight._accumulate(full)

    return Tensor._make(weight.data[tokens], (weight,), backward, "embedding")


def one_pass(function, arrays, g):
    """CPU seconds of a forward and a backward pass, the output and the gradients."""
    leaves = [Tensor(a, requires_grad=True) for a in arrays]
    start = time.process_time()
    out = function(*leaves)
    out.backward(g)
    seconds = time.process_time() - start
    return seconds, [out.data] + [leaf.grad for leaf in leaves]


def compare(name, dtype, functions, arrays, rng):
    arrays = [a.astype(dtype) for a in arrays]
    g = rng.normal(size=functions["windows"](*map(Tensor, arrays)).shape).astype(dtype)
    times, results = {side: [] for side in functions}, {}
    for _ in range(ROUNDS):
        for side, function in functions.items():
            seconds, results[side] = one_pass(function, arrays, g)
            times[side].append(seconds)
    error = max(float(np.abs(a - b).max() / np.abs(a).max()) for a, b in zip(*results.values()))
    assert error < (1e-5 if dtype == "float32" else 1e-13), error
    return {"case": name, "dtype": dtype, "largest_relative_difference": float(f"{error:.1e}"),
            "speedup": round(np.median(times["indexed"]) / np.median(times["windows"]), 1)}


def one_run():
    rng = np.random.default_rng(0)
    cases = []
    for dtype in ("float32", "float64"):
        for shape, kernel, stride, padding in CONVOLUTIONS:
            cases.append(compare(
                f"conv2d image {shape} weight {kernel} stride {stride} padding {padding}", dtype,
                {"indexed": lambda x, w: indexed_conv2d(x, w, stride, padding),
                 "windows": lambda x, w: F.conv2d(x, w, stride=stride, padding=padding)},
                [rng.normal(size=shape), rng.normal(size=kernel)], rng))
        for size, stride in POOLS:
            shape = (8, 16, 32, 32)
            cases.append(compare(
                f"max_pool2d image {shape} window {size} stride {stride}", dtype,
                {"indexed": lambda x: indexed_max_pool2d(x, size, stride),
                 "windows": lambda x: F.max_pool2d(x, size, stride)},
                [rng.normal(size=shape)], rng))
        for shape in EMBEDDINGS:
            tokens = rng.integers(0, shape[0], TOKENS)
            cases.append(compare(
                f"embedding table {shape} tokens {TOKENS}", dtype,
                {"indexed": lambda w: indexed_embedding(tokens, w),
                 "windows": lambda w: F.embedding(tokens, w)},
                [rng.normal(size=shape)], rng))
    return cases


def main():
    runs = [json.loads(subprocess.run([sys.executable, __file__, "--one-run"], check=True,
                                      stdout=subprocess.PIPE).stdout) for _ in range(RUNS)]
    cases = []
    for same_case in zip(*runs):
        speedups = [case.pop("speedup") for case in same_case]
        cases.append(same_case[0] | {"speedup": [min(speedups), max(speedups)]})
        print(cases[-1], flush=True)
    RESULT.write_text(json.dumps(
        {"runs": RUNS, "rounds": ROUNDS, "blas_threads": 1,
         "environment": {"python": platform.python_version(), "numpy": np.__version__},
         "cases": cases}, indent=2) + "\n", encoding="utf-8")
    expected = 2 * (len(CONVOLUTIONS) + len(POOLS) + len(EMBEDDINGS))
    print(f"cases in: {expected}, cases out: {len(cases)}; wrote {RESULT}")


if __name__ == "__main__":
    if "--one-run" in sys.argv:
        print(json.dumps(one_run()))
    else:
        main()
