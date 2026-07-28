# Method Improvement Roadmap

Last aligned with the implementation: 2026-07-16.

This document separates completed engineering work from remaining method work.
It is not an execution runbook; use `training_server/server_step_by_step.md` for
server commands.

## 1. Current Status

| Area | Status | Current implementation |
| --- | --- | --- |
| Repository documents | Implemented | File-level `Document`, path-based source type, repo-group split |
| Hard dependency | Implemented baseline | Directed rule edges; no full AST/dataflow analysis |
| Soft dependency | Implemented baseline | BM25/TF-IDF plus structural features and redundancy penalty |
| Structure gate | Implemented, needs tightening | At least one configured structural feature must pass |
| Parallel graph construction | Implemented | Repo/collection groups use `ProcessPoolExecutor` via `--workers` |
| Hard-soft merge | Implemented | Separate hard/soft evidence retained in metadata |
| Main packing | Implemented | Hard fill, soft fill, token-fit, dependency ordering |
| Selective packing | Implemented | Dependency thresholds and redundancy filtering |
| Order ablations | Implemented | Same selected documents with random/reverse order |
| DataSculpt paper-faithful baseline | Implemented, 8-GPU validation pending | Algorithms 1/2, Equations (6)(7), BGE-M3, FAISS HNSW, deterministic provenance, caching, and packed JSONL export are implemented; unpublished paper parameters are fixed and disclosed, while the formal server run remains pending |
| Target-tokenizer formal freeze | Not completed | Must rerun with `Qwen/Qwen2.5-Coder-7B` |
| 8-GPU training and downstream results | Not completed | Requires server execution |

## 2. P0 Before Formal Training

### 2.1 Freeze repository revisions

Record the checked-out commit for every repository and preserve hashes for:

```text
repository commit lock
documents.jsonl
split_groups.json
train/validation/test docs
```

The current source list selects repositories but does not pin immutable commits.

### 2.2 Decide and record the dataset cap

The formal server build combines all entries from the 232-repository base list
and the 585-repository extension list with `max_docs_per_repo=1000`. Record both
source-list hashes, repository revisions, exact Qwen token count, and generated
dataset hash. Do not compare methods built from different caps or source lists.

### 2.3 Correct repository proximity leakage into the soft gate

Current `Document.collection` falls back to `repo`. The proximity calculation
then adds both same-repo and same-collection credit. This makes ordinary
same-repo pairs receive enough proximity to satisfy the default structure gate.

Required change:

```text
repo data: count same-repo, not fallback same-collection again
external data: count same-collection when repo is absent
same-repo alone: candidate recall signal, not sufficient gate evidence
```

### 2.4 Use feature-specific positive thresholds

The current positive-channel count treats every value greater than zero as a
positive signal. Replace it with explicit thresholds, aligned with the gate
configuration, so tiny numerical overlaps do not count as meaningful evidence.

### 2.5 Rerun graph and packing diagnostics

After changing soft rules:

```text
rebuild train and validation soft edges
merge split-level graphs
run report_graph_quality.py
run the formal packing matrix with the target tokenizer
run check_packing_fairness.py
```

Acceptance criteria:

```text
soft edges are not dominated by generic same-repo proximity
hard/soft relation distributions are reported separately
main-method utilization is within 0.05 of strong baselines
dependency order beats same-docs random/reverse order offline
```

## 3. P1 Hard-Graph Improvements

Implement one relation at a time with relation-specific tests.

### AST-resolved imports

Resolve Python relative imports and package modules instead of relying mainly on
text/path matching. Preserve the imported module or symbol as evidence.

### Definition-usage edges

Extract class/function definitions and explicit uses. Avoid generic names such
as `main`, `base`, `config`, and `utils` unless module/path evidence exists.

### Fixture-test edges

Connect pytest fixture definitions to tests that request those fixture names.

### Config-key usage edges

Connect YAML/TOML/JSON keys to scripts that explicitly read the same key or
load the exact config path.

### Example-API edges

Connect library definitions to example code only when the example imports or
calls the API symbol.

## 4. P1 Packing and Metric Improvements

### Relation-specific reporting

In addition to aggregate hard coverage, report coverage and order utility for
each important relation. This prevents a large easy relation from hiding poor
performance on other relations.

### Within-repo edge lift

Compare the dependency-edge co-location rate with a matched same-repo non-edge
rate. This is more informative than `same_repo_pair_ratio`, which is naturally
high when every window is constructed inside one repository.

### Position-weighted utility

Measure whether support appears before the target and whether the token distance
is reasonable. Current order utility does not distinguish a nearby predecessor
from one placed at the very beginning of an 8K window.

### Relation diversity

Report how many relation types each window preserves. A window containing many
copies of one relation should not automatically be considered structurally rich.

## 5. P2 Method Extensions

These are not implemented and should start only after P0/P1 evidence is stable.

### Saturated marginal-gain subgraph packing

Score each candidate by the new dependency targets and relation types it adds to
the current window. Contributions saturate after a target is already well
supported, reducing repeated hub selection.

### Position-aware linearization

Order the selected subgraph using dependency direction, relation priority, token
distance, and causal position. Compare against the existing greedy order using
the same selected documents.

### Function/class-level nodes

Split large files by definitions and retain parent-file metadata. This can
improve graph precision but increases node count and construction cost.

### Learned or calibrated relation weights

Only consider learned weights after enough reliable downstream supervision
exists. The first formal version should keep rule weights transparent.

## 6. Formal Experiment Matrix

Minimum training methods:

```text
random
same_repo
semantic
datasculpt_original
dependency_aware_hard_gate_semantic_fill
dependency_aware_hard_gate_soft_fill
dependency_aware_selective_hard_gate_soft_fill
```

Essential ablations:

```text
dependency_aware_high_precision_hard_only
dependency_aware_soft_structure_only
dependency_aware_hard_gate_soft_fill_no_redundancy
dependency_aware_selective_hard_gate_soft_fill_no_redundancy
dependency_aware_hard_plus_soft_same_docs_random_order
dependency_aware_hard_plus_soft_same_docs_reverse_order
```

All methods must use the same split, target tokenizer, context length, active
token budget, model, QLoRA settings, seed, and evaluation records.

## 7. Code Locations

```text
Dataset freeze:
  dataset_preparation/scripts/

Hard relations:
  implementation/src/dapacking/graph/dependency.py
  implementation/src/dapacking/graph/edges.py

Soft rules:
  implementation/src/dapacking/graph/soft_dependency.py
  dependency_graph/configs/relations/soft_rule_default.yaml

Packing:
  implementation/src/dapacking/packing/packers.py

Metrics:
  implementation/src/dapacking/metrics/stats.py
  evaluation/scripts/

Tests:
  tests/test_repository_documents.py
  tests/test_dependency.py
  tests/test_edges.py
  tests/test_soft_dependency.py
  tests/test_packers.py
  tests/test_stats.py
```
