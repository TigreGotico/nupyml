# nupyml.search
<!-- agent-hint
covers: public classes and functions of nupyml.search, with signatures
source: nupyml/search/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

11 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `BloomFilter` | class | `(capacity=1000, error_rate=0.01)` | Set membership with NO false negatives, in a bit array. |
| `CountMinSketch` | class | `(width=1000, depth=5)` | Approximate frequency counts, always an OVER-estimate. |
| `HyperLogLog` | class | `(p=14)` | Count DISTINCT items in kilobytes, however many billions there are. |
| `IVFIndex` | class | `(n_clusters=100, n_probe=8, random_state=None)` | Inverted file index: cluster once, then search only nearby clusters. |
| `LSHForest` | class | `(n_bits=12, n_tables=8, random_state=None)` | A convenience alias: an LSH index over random projections. |
| `MinHash` | class | `(n_perm=128)` | Estimate the Jaccard similarity of two SETS from tiny signatures. |
| `MinHashLSH` | class | `(n_bands=16, rows_per_band=8, random_state=None)` | LSH for SETS: banded MinHash signatures for near-duplicate detection. |
| `ProductQuantizer` | class | `(n_subvectors=8, n_codes=256, random_state=None)` | Compress vectors to a few bytes, so distances fit in cache. |
| `RandomProjectionLSH` | class | `(n_bits=12, n_tables=8, random_state=None)` | LSH for Euclidean/cosine space: random hyperplanes as the hash. |
| `ReservoirSampler` | class | `(k, random_state=None)` | A uniform sample of ``k`` items from a stream of unknown length. |
| `TDigest` | class | `(compression=100)` | Streaming quantiles, accurate at the TAILS where it matters most. |

---
[← nupyml.rl](rl.md) · [Home](../index.md) · [nupyml.semi_supervised →](semi_supervised.md)
