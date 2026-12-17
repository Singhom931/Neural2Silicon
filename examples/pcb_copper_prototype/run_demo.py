"""Run a reproducible PCB copper simulation and compare it with NumPy."""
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


def _comparison(reference: np.ndarray, actual: np.ndarray, *, volts_per_unit: float) -> dict:
    if reference.shape != actual.shape:
        raise RuntimeError(
            f"Output shape mismatch: Python {reference.shape}, SPICE {actual.shape}."
        )
    error = actual - reference
    denominator_floor = max(
        float(np.max(np.abs(reference))) * 1e-12 if reference.size else 0.0,
        np.finfo(np.float64).tiny,
    )
    relative = np.abs(error) / np.maximum(np.abs(reference), denominator_floor)
    return {
        "python_reference_output": reference.tolist(),
        "spice_output_normalized_to_python_units": actual.tolist(),
        "spice_minus_python": error.tolist(),
        "max_absolute_error": float(np.max(np.abs(error))) if error.size else 0.0,
        "mean_absolute_error": float(np.mean(np.abs(error))) if error.size else 0.0,
        "rmse": float(np.sqrt(np.mean(np.square(error)))) if error.size else 0.0,
        "max_relative_error": float(np.max(relative)) if relative.size else 0.0,
        "max_absolute_error_volts": (
            float(np.max(np.abs(error))) * volts_per_unit if error.size else 0.0
        ),
    }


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
    geometry = _load_report(generated / "geometry_report.json")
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

    # The reference is the ordinary software matrix operation, before copper
    # length quantization. The second reference isolates quantization error.
    python_output = weights @ inputs
    quantized_weights = np.asarray(
        geometry["reconstructed_weights_after_length_quantization"],
        dtype=np.float64,
    )
    quantized_python_output = quantized_weights @ inputs
    # These are the same explicit defaults used by the generated PCB demo decks.
    input_voltage_scale_v = 1e-3
    transimpedance_ohm = 10.0
    volts_per_unit = (
        input_voltage_scale_v
        * transimpedance_ohm
        * float(geometry["conductance_scale_siemens_per_weight"])
    )
    if not math.isfinite(volts_per_unit) or volts_per_unit <= 0:
        raise RuntimeError("Generated Python-to-SPICE output scale is invalid.")

    comparisons_to_ideal = {}
    comparisons_to_python = {}
    for name, report in cases.items():
        nodes = report["output_nodes"]
        actual_volts = np.asarray(
            [float(report["output_voltages"][node]) for node in nodes],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(actual_volts)):
            raise RuntimeError(f"{name} contains non-finite output values.")
        normalized = actual_volts / volts_per_unit
        comparisons_to_python[name] = {
            "vs_original_python_weights": _comparison(
                python_output, normalized, volts_per_unit=volts_per_unit
            ),
            "vs_quantized_python_weights": _comparison(
                quantized_python_output, normalized, volts_per_unit=volts_per_unit
            ),
            "interpretation": (
                "The original Python matrix result is the software reference. "
                "The quantized reference isolates copper-length encoding error. "
                "Remaining deviation includes the simulated circuit's bus, "
                "driver, finite-gain and loading effects as applicable."
            ),
        }
        ideal_volts = np.asarray(
            [float(ideal["output_voltages"][node]) for node in ideal["output_nodes"]],
            dtype=np.float64,
        )
        comparisons_to_ideal[name] = {
            "reference_case": "ideal_matrix",
            "compared_case": name,
            "ideal_output_volts": ideal_volts.tolist(),
            "simulated_output_volts": actual_volts.tolist(),
            "simulated_minus_ideal_volts": (actual_volts - ideal_volts).tolist(),
            "max_absolute_difference_volts": float(
                np.max(np.abs(actual_volts - ideal_volts))
            ),
            "interpretation": (
                "Diagnostic deviation only. Non-ideal source, bus, finite-gain "
                "and loading effects are expected; this is not a vendor-device accuracy limit."
            ),
        }

    summary = {
        "schema": "n2s.pcb-copper-demo-summary/v2",
        "matrix_shape": list(weights.shape),
        "input_vector": inputs.tolist(),
        "weights_file": str(weights_path),
        "input_file": str(input_path),
        "python_reference": {
            "implementation": "NumPy float64 matrix multiplication",
            "operation": "weights @ input_vector",
            "target_weights": weights.tolist(),
            "output": python_output.tolist(),
            "output_units": "model output units before analogue voltage scaling",
        },
        "quantized_python_reference": {
            "weights_after_copper_length_quantization": quantized_weights.tolist(),
            "output": quantized_python_output.tolist(),
            "max_abs_weight_quantization_error": float(
                geometry["max_abs_weight_error"]
            ),
        },
        "python_to_spice_voltage_scale_volts_per_model_unit": volts_per_unit,
        "simulation_cases": {
            name: {
                "output_voltages": report["output_voltages"],
                "output_nodes": report["output_nodes"],
            }
            for name, report in cases.items()
        },
        "ideal_matrix_numerical_validation": ideal["numerical_validation"],
        "comparisons_to_ideal_matrix": comparisons_to_ideal,
        "comparisons_to_python": comparisons_to_python,
        "qualification": (
            "Exploratory behavioural SPICE simulation compared with a NumPy "
            "software reference. The finite-gain frontend is generic, not "
            "vendor-qualified; no physical board measurement, loop-stability "
            "signoff or fabrication approval is implied."
        ),
    }
    summary_path = output / "demo_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"All four SPICE simulation cases completed. Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
