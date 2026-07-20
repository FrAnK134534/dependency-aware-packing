# Training Scripts

This directory intentionally keeps only the active training scripts.

```text
run_7b_8k_qlora.sh
  Thin shell launcher for single-node multi-GPU QLoRA training.

train_causal_lm_qlora.py
  Python training loop that reads packed JSONL windows.
```

All dataset construction, graph construction, packing, and evaluation steps are
run explicitly from their own module folders. Older one-click wrappers are kept
under `archive/legacy_scripts/` for reference only.
