"""Run the distributed-copper TIA with a user-supplied op-amp SPICE model.

This is a simulation runner, not a vendor-model or stability qualification.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

from n2s.backend.pcb_bus import build_bus_routes
from n2s.backend.pcb_copper import encode_fixed_weight_matrix
from n2s.backend.pcb_network import build_bus_resistance_network
from n2s.backend.pcb_route import build_resistor_routes
from n2s.backend.pcb_vendor_network import (
    generate_vendor_opamp_distributed_copper_tia_deck,
)
from n2s.backend.spice import run_ngspice


def _load_vector(path: Path, name: str) -> np.ndarray:
    value = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
    if value.ndim != 1 or value.size == 0 or not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must be a finite one-dimensional NumPy array.")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path, help="2-D weights .npy file")
    parser.add_argument("--input", required=True, type=Path, help="1-D input vector .npy file")
    parser.add_argument("--model", required=True, type=Path, help="vendor/model SPICE library file")
    parser.add_argument("--subcircuit", required=True, help="exact .SUBCKT name in --model")
    parser.add_argument("--output", type=Path, default=Path("output/vendor-tia-simulation"))
    parser.add_argument(
        "--pin-order",
        default="inp,inn,vplus,vminus,out",
        help="five model pin roles in the order expected by the subcircuit",
    )
    parser.add_argument("--positive-rail", type=float, default=2.5)
    parser.add_argument("--negative-rail", type=float, default=-2.5)
    parser.add_argument("--feedback-resistance", type=float, default=100.0)
    parser.add_argument("--feedback-capacitance", type=float, default=1e-12)
    parser.add_argument("--temperature-c", type=float)
    args = parser.parse_args()

    weights = np.asarray(np.load(args.weights, allow_pickle=False), dtype=np.float64)
    if weights.ndim != 2 or not weights.size or not np.all(np.isfinite(weights)):
        raise ValueError("--weights must contain a finite, non-empty 2-D matrix.")
    vector = _load_vector(args.input, "--input")
    if vector.size != weights.shape[1]:
        raise ValueError(
            f"Input has {vector.size} values; matrix requires {weights.shape[1]}."
        )
    pin_order = tuple(part.strip() for part in args.pin_order.split(","))
    expected_roles = {"inp", "inn", "vplus", "vminus", "out"}
    if len(pin_order) != 5 or set(pin_order) != expected_roles:
        raise ValueError("--pin-order must list inp,inn,vplus,vminus,out exactly once.")

    destination = args.output.expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    design = encode_fixed_weight_matrix(weights)
    routes = build_resistor_routes(design)
    buses = build_bus_routes(routes)
    network = build_bus_resistance_network(buses)
    deck, deck_report = generate_vendor_opamp_distributed_copper_tia_deck(
        design,
        network,
        routes,
        vector,
        str(args.model.expanduser().resolve()),
        args.subcircuit,
        instance_pin_order=pin_order,
        supply_positive_v=args.positive_rail,
        supply_negative_v=args.negative_rail,
        feedback_resistance_ohm=args.feedback_resistance,
        feedback_capacitance_f=args.feedback_capacitance,
        temperature_c=args.temperature_c,
    )
    deck_path = destination / "vendor_distributed_tia.cir"
    deck_path.write_text(deck, encoding="utf-8")
    execution = run_ngspice(deck_path, destination)
    expected_nodes = deck_report["output_nodes"]
    if not execution["all_output_voltages_parsed"] or set(execution["output_voltages"]) != set(expected_nodes):
        raise RuntimeError("ngspice completed but did not report every differential output operating point.")
    if not all(math.isfinite(float(value)) for value in execution["output_voltages"].values()):
        raise RuntimeError("One or more operating-point voltages are non-finite.")

    artifact_summary = {"ac": [], "transient": []}
    for kind in ("ac", "transient"):
        for filename in deck_report["outputs"][kind]:
            path = destination / filename
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"ngspice did not create expected {kind} output: {filename}")
            data = np.loadtxt(path)
            if data.ndim != 2 or data.shape[0] < 2 or not np.all(np.isfinite(data)):
                raise RuntimeError(f"Invalid or non-finite {kind} data in {filename}")
            artifact_summary[kind].append({
                "file": filename,
                "samples": int(data.shape[0]),
                "columns": int(data.shape[1]),
                "first_independent_value": float(data[0, 0]),
                "last_independent_value": float(data[-1, 0]),
            })

    report = {
        "schema": "n2s.vendor-tia-user-simulation/v1",
        "simulation_performed": True,
        "validation": {
            "ngspice_exit_code": execution["exit_code"],
            "all_operating_points_parsed": True,
            "all_ac_and_transient_files_finite": True,
        },
        "input": {"weights_shape": list(weights.shape), "vector": vector.tolist()},
        "model": {
            "file": deck_report["model_file"],
            "sha256": deck_report["model_sha256"],
            "subcircuit": deck_report["subcircuit_name"],
            "model_pin_order": deck_report["model_pin_order"],
            "instance_pin_order": deck_report["instance_pin_order"],
        },
        "parameters": deck_report["parameters"],
        "operating_point_volts": execution["output_voltages"],
        "artifacts": artifact_summary,
        "deck_report": deck_report,
        "execution_report": execution,
        "qualification": (
            "User-supplied-model closed-loop operating-point, AC and transient simulation only. "
            "Verify model provenance, pin mapping and operating limits against the datasheet. "
            "No loop-gain, phase-margin, stability, noise, thermal or fabrication signoff is implied."
        ),
    }
    report_path = destination / "simulation_summary.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Simulation complete. Summary: {report_path}")
    print("Differential operating points (V):", execution["output_voltages"])
    print("AC CSVs:", len(artifact_summary["ac"]), "| transient CSVs:", len(artifact_summary["transient"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
