"""Run a self-contained synthetic-model smoke test of the vendor TIA runner.

The included behavioural amplifier is deliberately synthetic. It validates the
software flow only; replace it with a verified device macromodel for device work.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/synthetic-vendor-tia-demo"),
        help="directory for generated inputs, SPICE deck and simulation outputs",
    )
    args = parser.parse_args()

    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    weights_path = output / "synthetic_weights.npy"
    input_path = output / "synthetic_input.npy"
    model_path = output / "synthetic_opamp.lib"

    weights = np.asarray(
        [
            [1.0, -0.5, 0.25, 0.0],
            [-0.25, 0.75, 0.0, -1.0],
            [0.5, 0.125, -0.75, 0.25],
            [0.0, -0.5, 1.0, -0.25],
        ],
        dtype=np.float64,
    )
    inputs = np.asarray([0.5, -0.25, 0.75, 1.0], dtype=np.float64)
    np.save(weights_path, weights)
    np.save(input_path, inputs)
    model_path.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n"
        "E1 out 0 inp inn 1e5\n"
        ".ends TESTAMP\n",
        encoding="utf-8",
    )

    runner = Path(__file__).with_name("run_vendor_tia.py")
    command = [
        sys.executable,
        str(runner),
        "--weights",
        str(weights_path),
        "--input",
        str(input_path),
        "--model",
        str(model_path),
        "--subcircuit",
        "TESTAMP",
        "--output",
        str(output / "simulation"),
    ]
    print("Running self-contained synthetic op-amp simulation...")
    subprocess.run(command, check=True)
    print(f"Synthetic demo complete: {output / 'simulation' / 'simulation_summary.json'}")
    print("IMPORTANT: TESTAMP is a behavioural test fixture, not a real op-amp model.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
