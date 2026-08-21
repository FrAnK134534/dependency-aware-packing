#!/usr/bin/env python
from __future__ import annotations

import argparse

from dapacking.training.budget import resolve_gradient_accumulation_steps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-size", required=True, type=int)
    parser.add_argument("--micro-batch-size", required=True, type=int)
    parser.add_argument("--target-global-sequences-per-step", required=True, type=int)
    parser.add_argument("--explicit-gradient-accumulation-steps", type=int)
    args = parser.parse_args()
    print(
        resolve_gradient_accumulation_steps(
            world_size=args.world_size,
            micro_batch_size=args.micro_batch_size,
            target_global_sequences_per_step=args.target_global_sequences_per_step,
            explicit_gradient_accumulation_steps=(
                args.explicit_gradient_accumulation_steps
            ),
        )
    )


if __name__ == "__main__":
    main()
