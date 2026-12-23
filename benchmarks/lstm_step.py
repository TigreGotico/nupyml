"""Time of one training pass of ``nn.LSTM`` against the same LSTM made of tape operations.

``TapeLSTM`` writes each gate with ``Tensor`` operations, so one time step is
about 20 nodes on the tape. ``nn.LSTM`` puts one node on the tape for each time
step. Both use equal weights, and the script checks that their gradients are
equal. The times are CPU times on one BLAS thread, the best of ``RUNS``
alternating runs, so that other load on the machine counts less. The script
writes ``benchmarks/results/lstm_step.json``.

    python benchmarks/lstm_step.py
"""
import json
import os
import platform
import time
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np  # noqa: E402

from nupyml import nn  # noqa: E402
from nupyml.autograd import Tensor  # noqa: E402

RESULT = Path(__file__).parent / "results" / "lstm_step.json"
BATCH, INPUT = 32, 96
CASES = [(steps, hidden) for hidden in (64, 128) for steps in (10, 40, 160)]
RUNS = 25


class TapeLSTM(nn.LSTM):
    def forward(self, x):
        H = self.hidden_size
        h, c = Tensor.batch_zeros(x, H), Tensor.batch_zeros(x, H)
        outs = []
        for t in range(x.shape[1]):
            gates = x[:, t, :] @ self.W_ih + h @ self.W_hh + self.b
            i, f, o = (gates[:, k * H:(k + 1) * H].sigmoid() for k in (0, 1, 3))
            g = gates[:, 2 * H:3 * H].tanh()
            c = f * c + i * g
            h = o * c.tanh()
            outs.append(h)
        return Tensor.stack(outs, axis=1), (h, c)


def one_pass(layer, data, weight):
    """CPU seconds of a forward and a backward pass, and the gradients."""
    layer.zero_grad()
    x = Tensor(data, requires_grad=True)
    start = time.process_time()
    out, _ = layer(x)
    (out * weight).sum().backward()
    seconds = time.process_time() - start
    return seconds, [x.grad] + [p.grad for p in layer.parameters()]


def main():
    rng = np.random.default_rng(0)
    cases = []
    for steps, hidden in CASES:
        data = rng.normal(size=(BATCH, steps, INPUT))
        weight = rng.normal(size=(BATCH, steps, hidden))
        layers = {"tape_ops": TapeLSTM(INPUT, hidden, rng=0), "fused": nn.LSTM(INPUT, hidden, rng=0)}
        best, gradients = {}, {}
        for _ in range(RUNS):
            for name, layer in layers.items():
                seconds, gradients[name] = one_pass(layer, data, weight)
                best[name] = min(best.get(name, np.inf), seconds)
        difference = max(float(np.abs(a - b).max()) for a, b in zip(*gradients.values()))
        assert difference < 1e-9, difference
        cases.append({"steps": steps, "hidden_size": hidden,
                      "tape_ops_cpu_ms": round(1e3 * best["tape_ops"], 2),
                      "fused_cpu_ms": round(1e3 * best["fused"], 2),
                      "speedup": round(best["tape_ops"] / best["fused"], 2),
                      "max_gradient_difference": difference})
        print(cases[-1], flush=True)
    RESULT.write_text(json.dumps(
        {"batch": BATCH, "input_size": INPUT, "runs": RUNS, "blas_threads": 1,
         "environment": {"python": platform.python_version(), "numpy": np.__version__},
         "cases": cases}, indent=2) + "\n", encoding="utf-8")
    print(f"cases in: {len(CASES)}, cases out: {len(cases)}; wrote {RESULT}")


if __name__ == "__main__":
    main()
