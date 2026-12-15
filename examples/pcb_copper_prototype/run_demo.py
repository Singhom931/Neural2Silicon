"""Run a reproducible end-to-end PCB copper analog simulation smoke test."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np


def _load_report(path: Path) -> dict:
    if not path.is_file():
        raise RuntimeError(f"Expected simulation report was not generated: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="output/pcb-copper-demo",
        help="directory for generated inputs, PCB files, SPICE decks and reports",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    output = Path(args.output).expanduser()
    if not output.is_absolute():
        output = repo_root / output
    output.mkdir(parents=True, exist_ok=True)

    weights = np.asarray(
        [
            [1.0, -0.5, 0.25, 0.0],
            [-0.25, 0.75, 0.0, -1.0],
            [0.5, 0.125, -0.75, 0.25],
            [0.0, -0.5, 1.0, -0.25],
        ],
        dtype=np.float64,
    )
    inputs = np.asarray([0.25, -0.5, 0.75, 1.0], dtype=np.float64)
    weights_path = output / "weights.npy"
    input_path = output / "input.npy"
    np.save(weights_path, weights)
    np.save(input_path, inputs)

    command = [
        sys.executable,
        "-m",
        "n2s.cli",
        "pcb-copper-prototype",
        str(weights_path),
        "--input",
        str(input_path),
        "--output",
        str(output / "generated"),
        "--simulate",
    ]
    print("Running:", " ".join(command))
    subprocess.run(command, cwd=repo_root, check=True)

    generated = output / "generated"
    ideal = _load_report(generated / "ngspice_report.json")
    frontend = _load_report(generated / "frontend_simulation_report.json")
    distributed = _load_report(
        generated / "distributed_copper_simulation" / "simulation_report.json"
    )
    combined = _load_report(
        generated
        / "distributed_copper_with_frontend_simulation"
        / "simulation_report.json"
    )

    if not ideal.get("numerical_validation", {}).get("passed"):
        raise RuntimeError("Ideal matrix SPICE result did not pass numerical validation.")

    cases = {
        "ideal_matrix": ideal,
        "standalone_finite_gain_frontend": frontend,
        "distributed_copper_bus": distributed,
        "distributed_copper_with_frontend": combined,
    }
    for name, report in cases.items():
        if not report.get("simulation_performed"):
            raise RuntimeError(f"{name} report does not confirm a completed simulation.")
        if not report.get("all_output_voltages_parsed"):
            raise RuntimeError(f"{name} report is missing one or more output voltages.")
        voltages = report.get("output_voltages", {})
        if not voltages or not all(math.isfinite(float(value)) for value in voltages.values()):
            raise RuntimeError(f"{name} contains missing or non-finite output voltages.")

    def compare_to_ideal(name: str, report: dict) -> dict:
        reference = [float(ideal["output_voltages"][node]) for node in ideal["output_nodes"]]
        actual = [float(report["output_voltages"][node]) for node in report["output_nodes"]]
        if len(reference) != len(actual):
            raise RuntimeError(f"{name} output count differs from ideal matrix result.")
        differences = [value - expected for value, expected in zip(actual, reference)]
        return {
            "reference_case": "ideal_matrix",
            "compared_case": name,
            "ideal_output_volts": reference,
            "simulated_output_volts": actual,
            "simulated_minus_ideal_volts": differences,
            "max_absolute_difference_volts": max(abs(value) for value in differences),
            "interpretation": (
                "Diagnostic deviation only. Non-ideal source, bus, finite-gain "
                "and loading effects are expected; this is not a vendor-device accuracy limit."
            ),
        }

    comparisons = {
        "standalone_frontend_vs_ideal": compare_to_ideal(
            "standalone_finite_gain_frontend", frontend
        ),
        "distributed_bus_vs_ideal": compare_to_ideal(
            "distributed_copper_bus", distributed
        ),
        "distributed_bus_and_frontend_vs_ideal": compare_to_ideal(
            "distributed_copper_with_frontend", combined
        ),
    }
    summary = {
        "schema": "n2s.pcb-copper-demo-summary/v1",
        "matrix_shape": list(weights.shape),
        "input_vector": inputs.tolist(),
        "weights_file": str(weights_path),
        "input_file": str(input_path),
        "simulation_cases": {
            name: {
                "output_voltages": report["output_voltages"],
                "output_nodes": report["output_nodes"],
            }
            for name, report in cases.items()
        },
        "ideal_matrix_numerical_validation": ideal["numerical_validation"],
        "comparisons_to_ideal_matrix": comparisons,
        "qualification": (
            "Exploratory behavioural SPICE simulation only. The finite-gain "
            "frontend is generic, not vendor-qualified; no physical board "
            "measurement, loop-stability signoff or fabrication approval is implied."
        ),
    }
    summary_path = output / "demo_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"All four SPICE simulation cases completed. Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
