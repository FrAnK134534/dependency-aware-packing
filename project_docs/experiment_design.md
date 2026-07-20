# Hard-Soft Dependency-Aware Packing Experiment Design

## Research Question

Under the same model, tokenizer, context length, and training token budget, can
different packing strategies change how well a model learns cross-document
dependencies?

The current method focuses on repository data. Technical-document and web data
remain useful extensions, but the active server workflow is the repository main
experiment.

## Core Representation

The pipeline converts raw repositories into `Document` records:

```text
Document = {
  docid,
  content,
  metadata: repo, path, source_type, collection, document_id, license
}
```

Dependencies are typed directed edges:

```text
DependencyEdge(A -> B) = {
  source_docid,
  target_docid,
  relation,
  weight,
  metadata
}
```

The direction means document `A` is expected to help the model understand or
predict document `B`.

## Hard and Soft Dependency

Hard dependency is explicit structural evidence, such as imports, test-source
links, config-script links, docs-code references, hyperlinks, API usage, or
definition usage.

Soft dependency is a rule-based candidate relation. It does not use a base
model. It combines:

```text
BM25 / TF-IDF evidence
shared symbol evidence
path and module evidence
role transition prior
section or file proximity
redundancy penalty
```

Hard and soft edges are merged but not collapsed into an opaque score. The
merged metadata keeps hard and soft labels, weights, and feature evidence
separate.

## Packing Objective

The high-level objective is:

```text
maximize J(S)
  = alpha * D_hard(S)
  + beta  * D_soft(S)
  + gamma * U(S)
  - lambda * R(S)
  - mu     * T(S)
```

Where:

```text
D_hard(S)   order-aware hard dependency utility
D_soft(S)   order-aware soft dependency utility
U(S)        token utilization
R(S)        redundancy penalty
T(S)        truncation penalty
```

The implemented order-aware score checks whether a later document has useful
dependency predecessors earlier in the same window. This matters because a
causal language model can only use previous tokens to predict later tokens.
The current packer is a staged greedy approximation of this objective; it does
not directly optimize the full formula or marginal gain at every insertion.

## Main Method

The primary method is:

```text
dependency_aware_hard_gate_soft_fill
```

Window construction:

```text
1. choose an anchor document
2. add high-confidence hard dependency neighbors
3. add structure-gated soft candidates
4. token-fit remaining space
5. order documents so support tends to appear before target
```

This method is intentionally compared against both lexical and semantic
baselines, because the claim is not merely that similar documents should be
packed together. The claim is that typed dependency structure can create more
useful training windows.

An implemented stricter variant is:

```text
dependency_aware_selective_hard_gate_soft_fill
```

It adds minimum dependency thresholds and rejects highly redundant candidates.
It is an experimental variant until target-tokenizer packing and server results
show whether the stricter selection improves model behavior.

## Main Baselines

The current active matrix should stay small:

```text
same_repo
bm25
semantic
datasculpt_original
dependency_aware_hard_gate_soft_fill
```

`datasculpt_original` 使用 `baseline_methods/DataSculpt/` 中保存的方法设计和
本项目的单节点执行端口。它直接从 split documents 执行 BGE-M3 embedding、
语义聚类和 semantic-driven largest-fit 窗口分配，不使用 dependency edges。

Recommended ablations:

```text
dependency_aware_high_precision_hard_only
dependency_aware_hard_gate_semantic_fill
dependency_aware_soft_structure_only
dependency_aware_hard_gate_soft_fill_no_redundancy
dependency_aware_selective_hard_gate_soft_fill_no_redundancy
dependency_aware_hard_plus_soft_same_docs_random_order
dependency_aware_hard_plus_soft_same_docs_reverse_order
```

The order ablations use the same selected document sets as the dependency-aware
method but change within-window order. They test whether ordering itself matters
rather than only co-locating related files.

## Metrics Before Training

Packing construction metrics:

```text
token utilization
truncation rate
average docs per window
hard edge coverage
soft edge coverage
weighted hard/soft coverage
order-aware dependency score
semantic similarity
redundancy rate
same-repo pair ratio
```

Fairness check:

```text
dependency-aware utilization should be close to BM25, semantic, and DataSculpt
dependency-aware structural gains should not come from simply using more tokens
```

These metrics do not prove final model improvement. They decide whether the
packed data is reasonable enough to train.

## Metrics After Training

All training runs must keep fixed:

```text
base model
tokenizer
context length
LoRA/QLoRA config
optimizer
training token budget
validation set
evaluation prompts and records
```

Post-training evaluation:

```text
validation loss
dependency-sensitive context gain
same-group non-edge control
random cross-group control
RepoBench or cross-file completion if available
```

Context gain measures whether adding dependency source context reduces the
model loss on the target document. It is used after training, not for building
the first version of soft dependency edges.

## Active Execution Flow

The active server workflow is documented in:

```text
training_server/server_step_by_step.md
```

The flow is:

```text
download fixed repository revisions
build Document JSONL
split by repo
build hard edges by split
build soft edges by split
merge hard/soft edges by split
run packing matrix
check fairness
train packed JSONL
score context gain
```

Older one-click wrappers, mixed/web dataset wrappers, cap-sensitivity scripts,
and previous server runbooks are archived. They are not part of the current
minimal execution path.

The current local `repo_main` contains 191 repository groups and 8,595
documents, with an effective cap of 50 documents per repository. A server build
using cap 500 is a different dataset version and must be frozen separately.
The current dataset card also records all license metadata as `unknown`, so
license/provenance completion remains a data-freeze requirement.
