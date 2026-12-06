"""Time of 200 training steps of a 3-layer MLP (batch 64, width 128).

Run it once with ``PYTHONPATH`` on a checkout without the ``_attrs`` slot and
once on a checkout with it; compare the medians. Run it on an idle machine.
"""
import statistics
import time

import numpy as np

from nupyml import nn
from nupyml.autograd import Tensor

model = nn.Sequential(nn.Linear(128, 128, rng=0), nn.ReLU(),
                      nn.Linear(128, 128, rng=1), nn.ReLU(),
                      nn.Linear(128, 128, rng=2))
x = Tensor(np.random.RandomState(0).normal(size=(64, 128)))


def run():
    start = time.process_time()
    for _ in range(200):
        model.zero_grad()
        loss = (model(x) ** 2).mean()
        loss.backward()
        for p in model.parameters():
            p.data -= 1e-4 * p.grad
    return time.process_time() - start


run()
times = [run() for _ in range(5)]
print(f"median {statistics.median(times):.4f} s, min {min(times):.4f} s")
