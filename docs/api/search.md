# nupyml.search
<!-- agent-hint
covers: public classes and functions of nupyml.search, with signatures
source: nupyml/search/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

21 classes and 0 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `AMSSketch` | class | `(width=64, depth=5, seed=0)` | Estimate the second frequency moment ``F2`` (the self-join size). |
| `BloomFilter` | class | `(capacity=1000, error_rate=0.01)` | Set membership with NO false negatives, in a bit array. |
| `CountMinSketch` | class | `(width=1000, depth=5)` | Approximate frequency counts, always an OVER-estimate. |
| `CountSketch` | class | `(width=1000, depth=5, seed=0)` | Signed frequency sketch: an estimate with no bias, unlike Count-Min. |
| `CuckooFilter` | class | `(capacity=1000, fingerprint_bits=12, bucket_size=4, max_kicks=500, random_state=None)` | Set membership with deletion, in buckets of short fingerprints. |
| `FrequentDirections` | class | `(ell, n_features)` | A sketch ``B`` of ``ell`` rows with ``B.T @ B`` close to ``A.T @ A``. |
| `GKQuantiles` | class | `(eps=0.01)` | Quantiles of a stream with a guaranteed rank error of ``eps * n``. |
| `HyperLogLog` | class | `(p=14)` | Count DISTINCT items in kilobytes, however many billions there are. |
| `IVFIndex` | class | `(n_clusters=100, n_probe=8, random_state=None)` | Inverted file index: cluster once, then search only nearby clusters. |
| `KLLSketch` | class | `(k=200, c=0.6666666666666666, random_state=None)` | Mergeable quantile sketch with compactors of geometrically growing size. |
| `LSHForest` | class | `(n_bits=12, n_tables=8, random_state=None)` | A convenience alias: an LSH index over random projections. |
| `MinHash` | class | `(n_perm=128)` | Estimate the Jaccard similarity of two SETS from tiny signatures. |
| `MinHashLSH` | class | `(n_bands=16, rows_per_band=8, random_state=None)` | LSH for SETS: banded MinHash signatures for near-duplicate detection. |
| `MisraGries` | class | `(k=100)` | Find the frequent items of a stream with at most ``k - 1`` counters. |
| `MorrisCounter` | class | `(base=2.0, random_state=None)` | Count to ``n`` with a register of about ``log(log(n))`` bits. |
| `ProductQuantizer` | class | `(n_subvectors=8, n_codes=256, random_state=None)` | Compress vectors to a few bytes, so distances fit in cache. |
| `RandomProjectionLSH` | class | `(n_bits=12, n_tables=8, random_state=None)` | LSH for Euclidean/cosine space: random hyperplanes as the hash. |
| `ReservoirSampler` | class | `(k, random_state=None)` | A uniform sample of ``k`` items from a stream of unknown length. |
| `SpaceSaving` | class | `(k=100)` | Frequent items with exactly ``k`` counters; a new item takes the smallest. |
| `TDigest` | class | `(compression=100)` | Streaming quantiles, accurate at the TAILS where it matters most. |
| `WeightedReservoirSampler` | class | `(k, random_state=None)` | A sample of ``k`` items without replacement, in proportion to weights. |

---
[← nupyml.rl](rl.md) · [Home](../index.md) · [nupyml.semi_supervised →](semi_supervised.md)
