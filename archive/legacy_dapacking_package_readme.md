# dapacking Package

`dapacking` contains reusable research logic for dependency-aware packing.
Command-line scripts should call these modules rather than duplicating their
behavior.

## Module Responsibilities

```text
data/
  documents.py          Document and PackedSample data classes.
  corpus.py             Repository document extraction helpers.
  dataset_card.py       Dataset-card summaries.
  collectors/           Manifest-driven text/HTML/PDF collectors.

graph/
  dependency.py         Hard dependency relation detection rules.
  soft_dependency.py    Rule-based soft dependency candidate construction.
  edges.py              DependencyEdge construction and IO.
  relation_config.py    Relation allowlists for high-precision settings.
  edge_filter.py        Filter edges for high-precision settings.

packing/
  packers.py            Packing algorithms and ablations.
  bm25.py               Lexical retrieval baseline.
  semantic.py           TF-IDF semantic/coherence baseline.

metrics/
  stats.py              Packing construction metrics.
  validation.py         Dependency-sensitive validation records.

utils/
  io.py                 JSONL readers and writers.
  tokenization.py       Simple and HuggingFace tokenizer counting.
```

## Current Main Method

The current main thesis method family is implemented in `packing/packers.py` as:

```text
dependency_aware_hard_gate_soft_fill
dependency_aware_selective_hard_gate_soft_fill
```

`dependency_aware_hard_gate_soft_fill` is the base hard-skeleton + structure-gated
soft-fill method. `dependency_aware_selective_hard_gate_soft_fill` adds low-cost
selective gates: candidates need enough dependency gain and are filtered when
they are too redundant.

Redundancy ablations:

```text
dependency_aware_hard_gate_soft_fill_no_redundancy
dependency_aware_selective_hard_gate_soft_fill_no_redundancy
```

Its relation set is configured by:

```text
dependency_graph/configs/relations/main_high_precision.yaml
```

Order ablations:

```text
dependency_aware_hard_plus_soft_same_docs_random_order
dependency_aware_hard_plus_soft_same_docs_reverse_order
```

These ablations reuse selected document sets and only change within-window
document order.

## Development Rule

Keep paper-critical behavior deterministic under a fixed seed. Add tests when
changing relation scoring, edge filtering, packing order, tokenizer counting, or
metric calculation.
