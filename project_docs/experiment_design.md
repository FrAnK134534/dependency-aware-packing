# Hard-Soft Dependency-Aware Packing Experiment Design

## Research Question

Under the same model, tokenizer, context length, and training token budget, can
different packing strategies change how well a model learns cross-document
dependencies?

The current method focuses on repository data. Technical-document and web data
remain useful extensions, but the active server workflow is the repository main
experiment.

The active length study uses 8K and 16K windows. Packing methods are compared
within each fixed context length under the same active-token budget. The 8K and
16K outputs are separate experiment blocks rather than records pooled into one
score.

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
random
same_repo
bm25
semantic
datasculpt_original
dependency_aware_hard_gate_soft_fill
```

`datasculpt_original` 使用固定官方源码快照，并严格实现论文 Algorithms 1、2：
训练 tokenizer 分段、BGE-M3、Equations (6)(7) 密度初始化、FAISS-HNSW
ISODATA variant 和 additive semantic-driven largest-fit。它不使用 dependency
edges。论文未公布的 `alpha/beta/lambda` 使用等权受控值并写入 run report；
这一点必须作为复现边界披露。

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
dependency-source retrieval
code needle retrieval by insertion depth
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

The formal `repo_main` server build starts from the 232-repository base list and
all 585 repositories in the extension list. The downloader merges and
deduplicates both lists, then Document filtering keeps at most 1000 eligible
documents per repository. Repository revisions, both source-list hashes,
generated Document JSONL hash, split hash, and exact Qwen token count must be
frozen before comparing packing methods.

Repository size is treated as an analysis stratum, not a method-specific
selection criterion. The main result uses the full frozen all-repository
Document dataset, and repository-size strata are reported separately to test
whether dependency-aware packing benefits more from richer cross-file
structure.
