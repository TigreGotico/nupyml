# nupyml.export
<!-- agent-hint
covers: public classes and functions of nupyml.export, with signatures
source: nupyml/export/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `Graph` | class | `(inputs: list, outputs: list, nodes: list = <factory>, initializers: dict = <factory>, constants: list = None) -> None` | The input of an ONNX writer. |
| `GraphBuilder` | class | `(prefix='')` | Collects nodes and constants of one graph. |
| `NltkVocabulary` | class | `(words: dict, affixes: dict = None, affix_length: int = -3, min_word_length: int = 5) -> None` | The ids of the strings of a converted NLTK tagger. |
| `OnnxModule` | class | `(graph_proto, constants=None, opset=17)` | The graph of an ONNX file, run with ``Tensor`` operations so that it trains. |
| `estimator_graph` | function | `(estimator)` | The ``Graph`` of a fitted estimator of one of the classes in this module. |
| `from_nltk` | function | `(source)` | ``(tagger, vocabulary, labels)`` of an NLTK ``BrillTagger``. |
| `graph_to_onnx` | function | `(graph, path=None, *, dtype=<class 'numpy.float32'>, opset=17, metadata=None)` | Build a checked ``ModelProto`` from a ``Graph``, and write it when ``path`` is given. |
| `load_onnx` | function | `(path_or_model)` | Load an ONNX file or ``ModelProto`` of a ``Module`` export as a trainable ``Module``. |
| `predict_linear_table` | function | `(weights, row, X)` | Labels of each sentence of id rows, with integer sums only. |
| `read_linear_table` | function | `(path)` | Return ``(W, row)``: ``W`` is an int16 array ``(n_features, n_labels)``. |
| `to_linear_table` | function | `(tagger)` | Return ``(blob, row)`` of a fitted linear tagger. |
| `to_nltk` | function | `(tagger, vocabulary, labels)` | The JSON text of the NLTK ``BrillTagger`` that gives the same tags. |
| `to_onnx` | function | `(obj, example_inputs=None, path=None, *, input_names=None, output_names=None, dynamic_axes=None, dtype=<class 'numpy.float32'>, opset=17, **options)` | Export a module, a fitted sequence tagger or a fitted estimator to ONNX. |
| `to_torch` | function | `(obj, *, exact=False)` | Return a ``torch.nn.Module`` in eval mode that computes what ``obj`` computes. |
| `trace` | function | `(module, example_inputs, input_names=None, output_names=None, dynamic_axes=None, dtype=<class 'numpy.float32'>)` | Trace ``module`` on ``example_inputs`` and return a ``Graph``. |
| `write_linear_table` | function | `(tagger, path)` | Write the byte string to ``path`` and the row to ``path`` + ``.json``. |

---
[← nupyml.explain](explain.md) · [Home](../index.md) · [nupyml.fairness →](fairness.md)
