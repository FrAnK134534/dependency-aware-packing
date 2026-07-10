# Pre-Server Experiments

This folder contains everything needed before launching 8-GPU training.

The goal of this stage is to prove that the data, dependency graph, packing
methods, metrics, and frozen artifacts are ready for a controlled server run.
It does not contain formal training results.

## Entry Points

```text
pretraining_freeze_protocol.md       Dataset, edge, packing, and validation freeze.
pre_server_optimization_runbook.md   Extra checks and optimizations before server.
PACKING_METRICS.md                   Packing metrics and validation metric definitions.
tech_web_generalization_plan.md      Optional non-code generalization notes.
logs/                                Small local reports and pilot summaries.
```

The formal DataSculpt baseline is expected at:

```text
baseline_methods/DataSculpt
```

Use `datasculpt_original` for the formal comparison when the DataSculpt
environment is available. Keep `datasculpt_lite` for fast local smoke checks.

## Typical Flow

```text
repo manifest
  -> Document JSONL
  -> hard dependency edges
  -> future rule-based soft dependency edges
  -> split by repo / collection
  -> packing matrix
  -> summary.csv and fairness checks
  -> dependency-sensitive validation records
  -> target-tokenizer freeze
```

The handoff boundary is: target-tokenizer packed data, dataset card, summary
metrics, and validation records all exist and are ready to move to the server.
