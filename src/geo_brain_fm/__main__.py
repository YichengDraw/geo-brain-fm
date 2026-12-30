"""Print a regime policy or apply recording-wise alignment to a NumPy archive."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import get_args

import numpy as np

from .alignment import BiophysicsRegime, get_regime_policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("regime", choices=get_args(BiophysicsRegime))
    parser.add_argument("--depth", type=int, help="Number of transformer blocks")
    parser.add_argument("--width", type=int, help="Transformer embedding width")
    parser.add_argument(
        "--input",
        type=Path,
        help="NPZ with X (windows) or Z (features), subjects, and optional sessions",
    )
    parser.add_argument("--output", type=Path, help="Output .npy path")
    parser.add_argument(
        "--prefix", type=int, help="Fit using only the first K windows of each recording"
    )
    args = parser.parse_args()
    policy = get_regime_policy(args.regime, depth=args.depth, width=args.width)
    if args.input is None and args.output is None:
        print(
            json.dumps(
                {**asdict(policy), "apply_register_ortho": policy.apply_register_ortho},
                indent=2,
            )
        )
        return
    if args.input is None or args.output is None or args.output.suffix != ".npy":
        parser.error("Provide both --input and --output (ending in .npy)")
    with np.load(args.input, allow_pickle=False) as data:
        if ("X" in data) == ("Z" in data) or "subjects" not in data:
            parser.error("Provide subjects and exactly one of X or Z")
        transform = policy.align_sensors if "X" in data else policy.align_latents
        out = transform(
            data["X" if "X" in data else "Z"],
            data["subjects"],
            data.get("sessions"),
            causal_n_windows=args.prefix,
        )
    np.save(args.output, out, allow_pickle=False)


if __name__ == "__main__":
    main()
