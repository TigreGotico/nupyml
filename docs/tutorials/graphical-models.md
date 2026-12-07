# Probabilistic graphical models and hidden Markov models
<!-- agent-hint
covers: the pgm and hmm packages: Bayesian networks, exact and loopy inference, structure learning and HMMs
source: nupyml/pgm/, nupyml/hmm/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: anomaly-and-drift.md
-->

`pgm` holds discrete Bayesian networks built on an explicit `Factor` algebra with multiply, marginalise and reduce. The count matrices are the model, and the code shows that.

## Example

```python
import numpy as np
from nupyml.hmm import GaussianHMM

rng = np.random.RandomState(0)
X = np.concatenate([rng.normal(0, 0.5, (100, 1)), rng.normal(4, 0.5, (100, 1))])
model = GaussianHMM(n_components=2, random_state=0).fit(X)
print(model.predict(X)[[0, 99, 100, 199]])
# [1 1 0 0]
```

## What it holds

- Exact inference by `variable_elimination` and `belief_propagation`. Variable elimination pushes sums inside products so that exact inference stays tractable.
- Approximate inference on graphs with cycles by `loopy_belief_propagation`.
- Structure learning by `chow_liu` (a maximum-mutual-information spanning tree) and BIC-scored `hill_climb_structure`.
- Ancestral sampling from `BayesianNetwork`.
- `GaussianBayesianNetwork` for continuous linear-Gaussian nodes, with exact closed-form conditioning.
- `MarkovRandomField`, `MarkovChain`, `DiscreteCPD` and `Factor`.

## Hidden Markov models

| Class | Notes |
| :--- | :--- |
| `GaussianHMM` | Forward-backward, Viterbi and Baum-Welch |
| `MultinomialHMM` | The same algorithms for discrete observations |
| `HiddenSemiMarkovModel` | Explicit state durations instead of geometric ones |

---
[← Losses, optimizers and schedulers](losses-and-optimizers.md) · [Home](../index.md) · [Anomaly detection and drift →](anomaly-and-drift.md)
