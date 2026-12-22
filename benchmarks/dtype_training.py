"""Compare float32 and float64 training for an MLP and an LSTM.

Each run starts in a fresh process, so its peak memory belongs to that run.
The data and the initial weights come from fixed seeds. The script writes
``benchmarks/results/dtype_training.json``.

    python benchmarks/dtype_training.py
"""
import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from nupyml import nn
from nupyml.autograd import Tensor

ROOT = Path(__file__).resolve().parent.parent
RESULT = Path(__file__).parent / "results" / "dtype_training.json"
MODELS = ("mlp", "lstm")
DTYPES = ("float64", "float32")
EPOCHS = {"mlp": 20, "lstm": 10}
TOLERANCE = 1e-3


class LSTMNet(nn.Module):
    def __init__(self, rng):
        super().__init__()
        self.lstm = nn.LSTM(3, 8, rng=rng)
        self.head = nn.Linear(8, 1, rng=rng)

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        return self.head(hidden)


def make_model(kind):
    rng = np.random.RandomState(7)
    if kind == "mlp":
        return nn.Sequential(
            nn.Linear(3, 16, rng=rng),
            nn.ReLU(),
            nn.Linear(16, 1, rng=rng),
        )
    if kind == "lstm":
        return LSTMNet(rng)
    raise ValueError(f"unknown model: {kind}")


def make_data(kind):
    rng = np.random.RandomState(123)
    if kind == "mlp":
        return rng.normal(size=(256, 3)), rng.normal(size=(256, 1))
    if kind == "lstm":
        return rng.normal(size=(64, 8, 3)), rng.normal(size=(64, 1))
    raise ValueError(f"unknown model: {kind}")


def run(kind, dtype_name):
    if kind not in MODELS:
        raise ValueError(f"unknown model: {kind}")
    if dtype_name not in DTYPES:
        raise ValueError(f"unknown dtype: {dtype_name}")
    dtype = getattr(np, dtype_name)
    model = make_model(kind)
    X, y = make_data(kind)
    model.astype(dtype)
    X = X.astype(dtype)
    y = y.astype(dtype)
    optimizer = nn.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()
    losses = []
    start = time.perf_counter()
    for _ in range(EPOCHS[kind]):
        optimizer.zero_grad()
        prediction = model(Tensor(X))
        loss = loss_fn(prediction, Tensor(y))
        loss.backward()
        optimizer.step()
        losses.append(float(loss.data))
    seconds = time.perf_counter() - start
    parameters = model.parameters()
    return {
        "model": kind,
        "dtype": dtype_name,
        "epochs": len(losses),
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "losses": losses,
        "seconds": seconds,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "parameter_bytes": sum(p.data.nbytes for p in parameters),
        "prediction_dtype": str(prediction.dtype),
        "loss_dtype": str(loss.dtype),
        "parameter_dtypes": sorted({str(p.dtype) for p in parameters}),
        "gradient_dtypes": sorted({str(p.grad.dtype) for p in parameters
                                   if p.grad is not None}),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", nargs=2, metavar=("MODEL", "DTYPE"))
    args = parser.parse_args()
    if args.run:
        print(json.dumps(run(args.run[0], args.run[1])))
        return

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    runs = []
    for kind in MODELS:
        for dtype_name in DTYPES:
            completed = subprocess.run(
                [sys.executable, __file__, "--run", kind, dtype_name],
                cwd=ROOT, env=env, capture_output=True, text=True, check=True)
            result = json.loads(completed.stdout.splitlines()[-1])
            runs.append(result)
            print(kind, dtype_name, json.dumps(result), flush=True)

    comparisons = {}
    for kind in MODELS:
        by_dtype = {r["dtype"]: r for r in runs if r["model"] == kind}
        float64 = by_dtype["float64"]
        float32 = by_dtype["float32"]
        difference = abs(float32["final_loss"] - float64["final_loss"])
        dtypes_preserved = (
            float32["prediction_dtype"] == "float32"
            and float32["loss_dtype"] == "float32"
            and float32["parameter_dtypes"] == ["float32"]
            and float32["gradient_dtypes"] == ["float32"]
        )
        comparisons[kind] = {
            "float64_final_loss": float64["final_loss"],
            "float32_final_loss": float32["final_loss"],
            "absolute_difference": difference,
            "within_tolerance": difference <= TOLERANCE,
            "float32_dtypes_preserved": dtypes_preserved,
            "float64_seconds": float64["seconds"],
            "float32_seconds": float32["seconds"],
            "float64_peak_rss_mb": float64["peak_rss_mb"],
            "float32_peak_rss_mb": float32["peak_rss_mb"],
        }

    payload = {
        "tolerance": TOLERANCE,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "runs": runs,
        "comparison": comparisons,
        "acceptance_passed": all(
            c["within_tolerance"] and c["float32_dtypes_preserved"]
            for c in comparisons.values()
        ),
    }
    RESULT.parent.mkdir(exist_ok=True)
    RESULT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {RESULT}")
    if not payload["acceptance_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
