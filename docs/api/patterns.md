# nupyml.patterns
<!-- agent-hint
covers: public classes and functions of nupyml.patterns, with signatures
source: nupyml/patterns/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

0 classes and 9 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `apriori` | function | `(transactions, min_support=0.1)` | Level-wise frequent-itemset mining. |
| `association_rules` | function | `(frequent_itemsets, min_confidence=0.5, min_lift=1.0)` | Turn frequent itemsets into rules A => B, scored by confidence AND lift. |
| `eclat` | function | `(transactions, min_support=0.1)` | ECLAT: mine by intersecting TRANSACTION-ID sets. |
| `fpgrowth` | function | `(transactions, min_support=0.1)` | FP-Growth: mine frequent itemsets WITHOUT generating candidates. |
| `frequent_subgraphs` | function | `(graphs, min_support=0.5, max_edges=3)` | Find connected subgraphs recurring across many graphs (Yan & Han's gSpan, 2002). |
| `gsp` | function | `(sequences, min_support=0.5, max_length=None)` | Mine frequent SUBSEQUENCES level by level (Srikant & Agrawal, 1996). |
| `high_utility_itemsets` | function | `(transactions, external_utility, min_utility)` | Mine itemsets by total UTILITY, where frequency misses the point (Yao et al., 2004). |
| `prefixspan` | function | `(sequences, min_support=0.5, max_length=None)` | Mine frequent SUBSEQUENCES by growing prefixes (Pei et al., 2001). |
| `rulegrowth` | function | `(sequences, min_support=0.5, min_confidence=0.5, max_antecedent=None, max_consequent=None)` | Mine sequential rules "after all of A comes all of B". |

---
[← nupyml.outlier](outlier.md) · [Home](../index.md) · [nupyml.persistence →](persistence.md)
