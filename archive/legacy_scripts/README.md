# Legacy Scripts

This folder stores older wrappers, advanced experiment launchers, and superseded
server runbooks. It also contains unused reference YAML files and duplicate
module documentation that are not read by the active command-line workflow.

They are kept for reference only. Active workflows should use the simple
step-by-step scripts in the module folders:

```text
dataset_preparation/scripts/
dependency_graph/scripts/
packing_strategies/scripts/
training_server/scripts/
evaluation/scripts/
```

Do not use files in this folder as current project entry points unless a
specific archived experiment is being restored intentionally.
