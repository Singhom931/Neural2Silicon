"""Run a deterministic multi-vector accuracy characterization of the PCB copper prototype.

The ideal matrix case is checked against the quantized Python reference. The
non-ideal cases are characterized, not judged against an arbitrary accuracy
threshold: their deviations include modeled bus, driver, amplifier and load
effects and need a system-level error budget.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np


WEIGHTS = np.asarray(
    [
        [1.0, -0.5, 0.25, 0.0],
        [-0.25, 0.75, 0.0, -1.0],
        [0.5, 0.125, -0.75, 0.25],
        [0.0, -0.5, 1.0, -0.25],
    ],
    dtype=np.float64,
)

INPUT_CASES = {
    "basis_0": np.asarray([1.0, 0.0, 0.0, 0.0]),
    "basis_1": np.asarray([0.0, 1.0, 0.0, 0.0]),
    "basis_2": np.asarray([0.0, 0.0, 1.0, 0.0]),
    "basis_3": np.asarray([0.0, 0.0, 0.0, 1.0]),
    "mixed_signed": np.asarray([0.25, -0.5, 0.75, 1.0]),
}

CASE_REPORTS = {
    "ideal_matrix": "ngspice_report.json",
    "standalone_finite_gain_frontend": "frontend_simulation_report.json",
    "distributed_copper_bus": "distributed_copper_simulation/simulation_report.json",
    "distributed_copper_with_frontend": (
        "distributed_copper_with_frontend_simulation/simulation_report.json"
    ),
}


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise RuntimeError(f"Missing expected report: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _metrics(reference: np.ndarray, actual: np.ndarray) -> dict:
    if reference.shape != actual.shape:
        raise RuntimeError(
            f"Output shape mismatch: reference {reference.shape}, actual {actual.shape}"
        )
    error = actual - reference
    floor = max(
        float(np.max(np.abs(reference))) * 1e-12,
        np.finfo(np.float64).tiny,
    )
    return {
        "max_absolute_error": float(np.max(np.abs(error))),
        "mean_absolute_error": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "max_relative_error": float(
            np.max(np.abs(error) / np.maximum(np.abs(reference), floor))
        ),
        "reference": reference.tolist(),
        "actual": actual.tolist(),
        "error": error.tolist(),
    }


def run_sweep(output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    weights_path = output / "weights.npy"
    np.save(weights_path, WEIGHTS)
    vectors: dict[str, dict] = {}
    quantized_weights: np.ndarray | None = None
    per_case_errors: dict[str, list[dict[str, float]]] = {
        name: [] for name in CASE_REPORTS
    }

    for label, vector in INPUT_CASES.items():
        case_dir = output / label
        case_dir.mkdir(parents=True, exist_ok=True)
        input_path = case_dir / "input.npy"
        np.save(input_path, vector)
        generated = case_dir / "generated"
        command = [
            sys.executable, "-m", "n2s.cli", "pcb-copper-prototype",
            str(weights_path), "--input", str(input_path),
            "--output", str(generated), "--simulate",
        ]
        subprocess.run(
            command,
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )

        geometry = _read_json(generated / "geometry_report.json")
        quantized = np.asarray(
            geometry["reconstructed_weights_after_length_quantization"],
            dtype=np.float64,
        )
        if quantized_weights is None:
            quantized_weights = quantized
        elif not np.array_equal(quantized_weights, quantized):
            raise RuntimeError("Geometry quantization changed between input vectors.")
        python_output = quantized @ vector
        volts_per_unit = (
            1e-3 * 10.0
            * float(geometry["conductance_scale_siemens_per_weight"])
        )
        if not math.isfinite(volts_per_unit) or volts_per_unit <= 0:
            raise RuntimeError("Invalid Python-to-SPICE voltage scale.")

        case_results = {}
        for case_name, relative_report in CASE_REPORTS.items():
            report = _read_json(generated / relative_report)
            if report.get("exit_code") != 0 or not report.get("all_output_voltages_parsed"):
                raise RuntimeError(f"{label}/{case_name}: ngspice did not complete cleanly.")
            nodes = report["output_nodes"]
            actual_volts = np.asarray(
                [report["output_voltages"][node] for node in nodes],
                dtype=np.float64,
            )
            if not np.all(np.isfinite(actual_volts)):
                raise RuntimeError(f"{label}/{case_name}: non-finite output.")
            measured = actual_volts / volts_per_unit
            result = _metrics(python_output, measured)
            case_results[case_name] = result
            per_case_errors[case_name].append({
                "max_absolute_error": result["max_absolute_error"],
                "rmse": result["rmse"],
                "max_relative_error": result["max_relative_error"],
            })

        ideal_error = case_results["ideal_matrix"]["max_absolute_error"]
        if ideal_error >= 1e-5:
            raise RuntimeError(
                f"{label}: ideal SPICE vs quantized Python error {ideal_error:g} "
                "exceeds 1e-5 model units."
            )
        vectors[label] = {
            "input": vector.tolist(),
            "quantized_python_output": python_output.tolist(),
            "comparisons": case_results,
            "ideal_matrix_check": {
                "passed": True,
                "max_absolute_error": ideal_error,
                "tolerance": 1e-5,
            },
        }

    aggregate = {}
    for case_name, samples in per_case_errors.items():
        aggregate[case_name] = {
            "sample_count": len(samples),
            "worst_max_absolute_error": max(
                sample["max_absolute_error"] for sample in samples
            ),
            "worst_rmse": max(sample["rmse"] for sample in samples),
            "worst_max_relative_error": max(
                sample["max_relative_error"] for sample in samples
            ),
        }

    summary = {
        "schema": "n2s.pcb-copper-accuracy-sweep/v1",
        "matrix_shape": list(WEIGHTS.shape),
        "weights": WEIGHTS.tolist(),
        "quantized_weights": quantized_weights.tolist(),
        "vector_count": len(INPUT_CASES),
        "vector_labels": list(INPUT_CASES),
        "vectors": vectors,
        "aggregate_errors": aggregate,
        "qualification": {
            "ideal_matrix": "Passed against quantized Python reference at 1e-5 model-unit absolute tolerance for every vector.",
            "nonideal_cases": (
                "Characterization only. No pass/fail accuracy threshold is assigned "
                "until a system-level error budget and real component models are selected."
            ),
            "scope": (
                "Deterministic 4x4 matrix and five input vectors. Does not establish "
                "scaling, vendor-device accuracy, physical-board accuracy or stability."
            ),
        },
    }
    report_path = output / "accuracy_sweep.json"
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "schema": summary["schema"],
        "matrix_shape": summary["matrix_shape"],
        "vector_count": summary["vector_count"],
        "aggregate_errors": aggregate,
        "report": str(report_path),
    }, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="output/pcb-copper-accuracy-sweep")
    args = parser.parse_args()
    output = Path(args.output).expanduser()
    if not output.is_absolute():
        output = Path(__file__).resolve().parents[2] / output
    run_sweep(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
