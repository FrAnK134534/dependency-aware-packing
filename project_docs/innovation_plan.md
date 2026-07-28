# Current Innovation Plan

Last aligned with the implementation: 2026-07-16.

## 1. Thesis Position

The project studies training-time data organization rather than model architecture:

```text
same model + same tokenizer + same context length + same active-token budget
different packing strategy
-> different long-context learning signal
```

The current claim is:

> Repository documents should not be packed only because they are close in length,
> belong to the same repository, or have similar words. A training window should
> preserve typed, directed dependency evidence and place useful context before the
> document that may benefit from it.

The active main method is:

```text
dependency_aware_hard_gate_soft_fill
```

The stricter implemented variant is:

```text
dependency_aware_selective_hard_gate_soft_fill
```

## 2. What Is Already Implemented

### 2.1 Directed hard dependency graph

`implementation/src/dapacking/graph/dependency.py` and `edges.py` construct
directed edges with explicit relation labels. Current rules include imports,
test-source links, config-script links, documentation/code references, and the
optional non-code relations supported by the collector metadata.

Each edge stores:

```text
source_docid
target_docid
relation / labels
weight
evidence metadata
```

This is a typed rule graph, but it is not yet an AST-resolved dataflow graph.

### 2.2 Structure-gated soft dependency

`implementation/src/dapacking/graph/soft_dependency.py` combines:

```text
BM25
TF-IDF
shared symbols
path/module overlap
source-type transition prior
section/file proximity
redundancy penalty
```

The default configuration requires at least two positive channels and at least
one structure-gate hit. A base model and `loss(B)-loss(A+B)` are not used to
construct these edges.

This separates the soft graph from a plain semantic baseline, although the
current proximity gate still needs tightening before formal training.

### 2.3 Staged graph-guided packing

`dependency_aware_hard_gate_soft_fill` builds a window as follows:

```text
1. choose an anchor from the remaining dependency graph
2. add high-precision hard neighbors
3. add structure-gated soft neighbors
4. token-fit the remaining capacity
5. order selected documents using dependency direction
```

This is anchor-based weighted greedy expansion. It is not BFS, DFS, exact
subgraph optimization, or a full topological sort.

### 2.4 Selective and order controls

The code already provides controls that isolate different explanations:

```text
dependency_aware_high_precision_hard_only
dependency_aware_soft_structure_only
dependency_aware_hard_gate_semantic_fill
dependency_aware_hard_gate_soft_fill_no_redundancy
dependency_aware_selective_hard_gate_soft_fill
dependency_aware_selective_hard_gate_soft_fill_no_redundancy
dependency_aware_hard_plus_soft_same_docs_random_order
dependency_aware_hard_plus_soft_same_docs_reverse_order
```

These names are registered in `packers.py` and can be passed directly to
`run_packing_matrix.py`. Do not introduce conceptual method names in experiment
tables before they exist in that registry.

## 3. Current Research Contributions

### Contribution 1: training-time dependency graph use

Repository graph ideas are moved from inference-time context retrieval to
training-window construction. The output is reusable packed causal-LM training
data rather than a one-time retrieval result.

### Contribution 2: hard evidence and soft candidates remain separable

Hard and soft evidence are merged into one edge file without losing their
individual labels, weights, and feature breakdown. Packing can use both, while
metrics report hard and soft coverage separately.

### Contribution 3: selection and ordering are evaluated separately

Same-document random/reverse-order ablations distinguish gains from choosing
related documents from gains caused by placing dependency sources before their
targets.

### Contribution 4: anti-bias experimental controls

The experiment includes same-repo, BM25, semantic, DataSculpt,
matched-utilization checks, same-group non-edge controls, and random cross-group
controls. Dependency metrics are construction diagnostics, not final proof.

The `datasculpt_original` method uses the fixed official DataSculpt snapshot
and a controlled implementation of paper Algorithms 1 and 2. Formal runs use
the training tokenizer, BAAI/bge-m3, semantic-density initialization,
FAISS-HNSW ISODATA clustering, and additive semantic-driven largest-fit;
packed records preserve algorithm parameters and provenance.

## 4. Difference From Semantic Packing

Semantic packing asks:

```text
Do A and B use similar words or embeddings?
```

Dependency-aware packing asks:

```text
Is there explicit or structure-gated evidence that A can support B?
Should A appear before B in a causal training sequence?
```

The key controlled comparison is:

```text
dependency_aware_hard_gate_semantic_fill
vs
dependency_aware_hard_gate_soft_fill
vs
dependency_aware_soft_structure_only
```

If the rule-based soft graph has no advantage over semantic fill after training,
the thesis claim must be narrowed to high-precision hard dependency packing.

## 5. What Is Not Implemented

The following are research directions, not current capabilities:

```text
AST-resolved import and symbol graph
function/class-level nodes
dataflow or control-flow edges
learned relation weights
saturated marginal-gain subgraph optimization
exact position-aware/topological linearization
automatic no-context decisions learned from model feedback
completed multi-seed server training and RepoBench results
```

They must not be described as implemented results in reports or papers.

## 6. Highest-Value Next Improvements

### P0: tighten the current soft graph

Current repository documents expose `collection == repo` through the Document
fallback. `_section_or_file_proximity` therefore gives both same-repo and
same-collection credit, so ordinary same-repo pairs receive `0.4` proximity.
Because the gate threshold is `0.35`, proximity can become the structure gate
for almost every same-repo pair.

Before formal training:

```text
make repo and collection proximity mutually exclusive
do not let repo-level proximity alone satisfy the structure gate
replace value > 0 positive-channel counting with feature-specific thresholds
rerun soft-edge statistics and the packing matrix
```

### P1: strengthen hard relations

Add high-precision, testable rules in this order:

```text
AST-resolved Python imports
definition -> usage
pytest fixture -> test
config key -> script read
API definition -> example call
```

### P2: improve subgraph selection

After the graph is trustworthy, replace staged local choice with saturated
marginal-gain selection. A candidate should add new target coverage, relation
diversity, and useful position coverage rather than repeatedly serving the same
already-covered hub.

## 7. Evidence Required for the Thesis

Before-training evidence:

```text
target-tokenizer utilization and truncation
hard/soft/weak edge coverage
relation-wise edge distribution
order score for dependency/random/reverse order
redundancy and same-repo controls
```

After-training evidence:

```text
held-out validation loss
dependency-sensitive context gain
same-group non-edge context gain
random cross-group context gain
RepoBench or another cross-file task
```

The contribution is supported only if structural gains survive fixed training
controls and transfer to at least one model-based evaluation.

## 8. Code Map

```text
Document construction:
  implementation/src/dapacking/data/repository_documents.py

Hard relations and graph materialization:
  implementation/src/dapacking/graph/dependency.py
  implementation/src/dapacking/graph/edges.py

Soft dependency:
  implementation/src/dapacking/graph/soft_dependency.py
  dependency_graph/configs/relations/soft_rule_default.yaml

Packing:
  implementation/src/dapacking/packing/packers.py
  packing_strategies/scripts/run_packing_matrix.py

Metrics and evaluation:
  implementation/src/dapacking/metrics/stats.py
  implementation/src/dapacking/metrics/validation.py
  evaluation/scripts/
```
