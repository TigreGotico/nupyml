# nupyml.pipeline
<!-- agent-hint
covers: public classes and functions of nupyml.pipeline, with signatures
source: nupyml/pipeline/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

3 classes and 1 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `ColumnTransformer` | class | `(transformers, remainder='drop')` | Apply transformers to column subsets: [(name, transformer, columns)]. |
| `FeatureUnion` | class | `(transformer_list)` | Join the outputs of several transformers of the same ``X`` side by side. |
| `Pipeline` | class | `(steps)` |  |
| `make_pipeline` | function | `(*steps)` |  |

---
[← nupyml.pgm](pgm.md) · [Home](../index.md) · [nupyml.preprocessing →](preprocessing.md)
