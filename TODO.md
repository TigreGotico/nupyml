# TODO

Public surface is ~1292 names across ~74 subpackages (audit run in
`docs/_audit.py`). Docs currently mention ~488 — **38% coverage**. The matrix
below is the gap; the docs restructure and examples expansion are tracked in
`docs/_audit.py` (the audit), this file (human-readable list), and the wiki
roadmaps `nupyml-roadmap-N` for prior build phases.

## Priority order

The plan borrows the library's own discipline: hold every algorithm to the
property it advertises, not to whether it runs. For docs+examples, that
property is "a reader can find every public name in the docs, with a working
example that exercises it on a small real task". Every example is also a
pytest test.

Tiers reflect how critical the surface is to a reader first exploring the
library, not how impressive the algorithm is.

### Tier 1 — core surfaces a reader meets first (target: 100%)

- `autograd` (`Tensor`, `no_grad`, `gradcheck`) — currently 3 names missing
- `nn` architecture zoo and layers — currently 125 / 235 documented (~47%)
- `linear_model`, `tree`, `ensemble`, `svm`, `naive_bayes`, `neighbors`,
  `cluster`, `decomposition`, `discriminant`, `preprocessing`,
  `pipeline`, `metrics`, `model_selection` — the scikit-learn parity surface
- `datasets` — toys a reader plugs in first
- `onnx` — export/import bridge

### Tier 2 — important families with their own conceptual pages

- `gaussian_process`, `hmm`, `manifold`, `mixture`, `topic`, `text`,
  `timeseries`, `tsclass`, `sequence`, `signal`
- `inference`, `stats`, `survival`, `causal`, `rng` for completeness
- `embed`, `encoders`, `feature_extraction`, `feature_selection`
- `sobag-of-visual-words`, `image`, `vision` (transformers covers ViT)

### Tier 3 — advanced / specialised

- `anomaly`, `drift`, `outlier`, `changepoint`
- `copula`, `covariance`, `cross_decomposition`, `matrix`, `tensor`,
  `random_projection`, `kernel_approximation`
- `evolutionary`, `optimize`, `optimal_transport`
- `explain`, `fairness`, `imbalance`, `metric_learning`, `ordinal`, `ranking`
- `graph`, `gnn`, `recommend`, `patterns`, `pgm`, `semi_supervised`,
  `streaming`, `active`, `multiclass`, `multilabel`, `calibration`,
  `isotonic`, `meta`, `nonparametric`
- `rl`, `sequence`, `text` deep-NLP pieces
- `search`, `tensor`
- `utils`

## Hard rule for this expansion

Every example:

1. **Trains on a small real task** (not just constructs and runs a forward).
2. **Asserts something non-trivial** (loss went down, accuracy > random,
   round-trip preserves a property, the graph validates, …) — assertions
   double as smoke tests.
3. **Is pytest-discoverable** under `examples/tests/` so the test suite
   actually runs them; a broken example fails CI just like a broken test.

## Doc restructure

Current docs/ is 9 pages, 837 LOC, organised by major theme. The expanded
shape: one page per **major area** (~25 pages), each enumerates every public
class in its subpackages with a one-liner and a pointer to the example that
exercises it. The `getting-started` and `reading-guide` pages stay; an
`index.md` becomes a master matrix.

## Examples restructure

Current examples/ is 3 scripts. The expanded shape: one example per
**algorithm family** (not one per class — that would be ~250 scripts). Each
example trains a representative model on a small task; cross-references in the
docs page link into the example. Approximate count: ~60–80 examples.

## Wiki

The roadmap pages `nupyml-roadmap-1..9` document the *algorithm* build phases.
This expansion is the **docs+examples build phase**; it gets its own wiki page
`nupyml-roadmap-10` once `TODO.md` stabilises, and a `log.md` entry per
sub-pass as docs land.