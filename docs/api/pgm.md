# nupyml.pgm
<!-- agent-hint
covers: public classes and functions of nupyml.pgm, with signatures
source: nupyml/pgm/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

6 classes and 5 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `BayesianNetwork` | class | `(edges=None)` | A directed graphical model over discrete variables. |
| `DiscreteCPD` | class | `(variable, cardinality, values, parents=None, parent_cardinalities=None)` | A conditional probability table ``P(variable \| parents)``. |
| `Factor` | class | `(variables, cardinalities, values)` | A non-negative function over a set of discrete variables. |
| `GaussianBayesianNetwork` | class | `(structure)` | A Bayes net of linear-Gaussian variables -- inference in closed form. |
| `MarkovChain` | class | `(alpha=1.0)` | A first-order Markov chain over discrete states. |
| `MarkovRandomField` | class | `(potentials=None)` | An undirected graphical model: a product of clique POTENTIALS. |
| `belief_propagation` | function | `(factors, query, evidence=None)` | Sum-product message passing -- marginals on a tree, in one sweep each way. |
| `chow_liu` | function | `(X, cardinalities=None)` | The optimal tree-structured model, in closed form. |
| `hill_climb_structure` | function | `(X, cardinalities=None, max_parents=3, max_iter=100)` | Greedy DAG search by a penalised-likelihood score (BIC). |
| `loopy_belief_propagation` | function | `(factors, query, evidence=None, max_iter=50, tol=0.0001, damping=0.0)` | Approximate marginals by passing messages until they stop changing. |
| `variable_elimination` | function | `(factors, query, evidence=None, elimination_order=None)` | Marginal ``P(query \| evidence)`` by summing out the other variables. |

---
[← nupyml.persistence](persistence.md) · [Home](../index.md) · [nupyml.pipeline →](pipeline.md)
