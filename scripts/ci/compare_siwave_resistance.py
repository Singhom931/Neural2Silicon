"""Compare Ansys SIwave DC path-resistance exports with N2S analytical references.

The script accepts a normalized CSV with columns:
  path_id, terminal_a, terminal_b, resistance_ohm

Each path_id must match a route_id in copper_routes.csv (weight trace paths)
or an element reference in bus_resistance_network.json (bus/via elements).
The SIwave export must be reduced to two-terminal path resistances with the
same terminal definitions before comparison. Raw RL matrices are not silently
interpreted because terminal ordering and matrix conventions vary by export.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


def compare_siwave_resistance_export(
    generated_dir: str | Path,
    siwave_csv: str | Path,
    *,
    temperature_c: float = 20.0,
    absolute_tolerance_ohm: float = 1e-6,
    relative_tolerance: float = 0.05,
) -> dict[str, Any]:
    if not math.isfinite(temperature_c):
        raise ValueError("temperature_c must be finite.")
    if not math.isfinite(absolute_tolerance_ohm) or absolute_tolerance_ohm < 0:
        raise ValueError("absolute_tolerance_ohm must be finite and non-negative.")
    if not math.isfinite(relative_tolerance) or relative_tolerance < 0:
        raise ValueError("relative_tolerance must be finite and non-negative.")

    root = Path(generated_dir)
    handoff = json.loads((root / "siwave_validation" / "siwave_handoff.json").read_text(encoding="utf-8"))
    routes = json.loads((root / "resistor_routes.json").read_text(encoding="utf-8"))
    topology = json.loads((root / "electrical_topology.json").read_text(encoding="utf-8"))
    bus = json.loads((root / "bus_resistance_network.json").read_text(encoding="utf-8"))

    if handoff.get("schema") != "n2s.siwave-validation-handoff/v1":
        raise ValueError("Unsupported SIwave handoff manifest.")
    reference: dict[str, dict[str, Any]] = {}
    for route in routes["routes"]:
        rid = route["route_id"]
        resistor = next((e for e in topology["resistors"] if e.get("reference") == rid), None)
        if resistor is None:
            # The topology schema may use a different stable reference naming
            # scheme; fail rather than silently assume a route's nominal target.
            raise ValueError(f"No electrical topology reference found for route {rid}.")
        reference[rid] = {
            "resistance_ohm": float(resistor["resistance_ohm"]),
            "terminal_a": route["terminals"][0]["pad_id"],
            "terminal_b": route["terminals"][1]["pad_id"],
            "kind": "weight_trace",
        }
    for element in bus["elements"]:
        reference[element["reference"]] = {
            "resistance_ohm": float(element["resistance_ohm"]),
            "terminal_a": element["node_a"],
            "terminal_b": element["node_b"],
            "kind": element["kind"],
        }

    observed: dict[str, dict[str, Any]] = {}
    with Path(siwave_csv).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"path_id", "terminal_a", "terminal_b", "resistance_ohm"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"SIwave CSV must contain columns: {sorted(required)}")
        for line, row in enumerate(reader, start=2):
            path_id = (row.get("path_id") or "").strip()
            if not path_id or path_id in observed:
                raise ValueError(f"Missing or duplicate path_id on CSV line {line}.")
            try:
                resistance = float(row["resistance_ohm"])
            except (TypeError, ValueError):
                raise ValueError(f"Invalid resistance on CSV line {line}.") from None
            if not math.isfinite(resistance) or resistance <= 0:
                raise ValueError(f"Resistance must be finite and positive on CSV line {line}.")
            observed[path_id] = {
                "terminal_a": (row.get("terminal_a") or "").strip(),
                "terminal_b": (row.get("terminal_b") or "").strip(),
                "resistance_ohm": resistance,
            }

    if not observed:
        raise ValueError("SIwave CSV contains no path-resistance rows.")
    unknown = sorted(set(observed) - set(reference))
    missing = sorted(set(reference) - set(observed))
    if unknown:
        raise ValueError(f"SIwave CSV contains unknown path IDs: {unknown[:8]}")
    if missing:
        raise ValueError(f"SIwave CSV is missing {len(missing)} reference paths: {missing[:8]}")

    comparisons = []
    failures = []
    for path_id, ref in reference.items():
        got = observed[path_id]
        expected_terminals = (ref["terminal_a"], ref["terminal_b"])
        actual_terminals = (got["terminal_a"], got["terminal_b"])
        if actual_terminals not in (expected_terminals, expected_terminals[::-1]):
            raise ValueError(
                f"Terminal mismatch for {path_id}: expected {expected_terminals}, got {actual_terminals}"
            )
        expected = ref["resistance_ohm"]
        actual = got["resistance_ohm"]
        # Temperature correction is explicit. The analytical references were
        # generated at the board network's recorded temperature.
        reference_temp = float(bus["stackup_assumption"]["temperature_c"])
        alpha = 0.00393
        expected_at_temp = expected * (1.0 + alpha * (temperature_c - reference_temp))
        absolute_error = abs(actual - expected_at_temp)
        relative_error = absolute_error / max(abs(expected_at_temp), 1e-30)
        allowed = max(absolute_tolerance_ohm, relative_tolerance * abs(expected_at_temp))
        passed = absolute_error <= allowed
        comparisons.append({
            "path_id": path_id,
            "kind": ref["kind"],
            "expected_resistance_ohm_at_temperature": expected_at_temp,
            "siwave_resistance_ohm": actual,
            "absolute_error_ohm": absolute_error,
            "relative_error": relative_error,
            "allowed_error_ohm": allowed,
            "passed": passed,
        })
        if not passed:
            failures.append(path_id)

    return {
        "schema": "n2s.siwave-resistance-comparison/v1",
        "status": "passed" if not failures else "failed",
        "solver_source": "user-supplied Ansys SIwave DC path-resistance export",
        "temperature_c": temperature_c,
        "reference_temperature_c": float(bus["stackup_assumption"]["temperature_c"]),
        "absolute_tolerance_ohm": absolute_tolerance_ohm,
        "relative_tolerance": relative_tolerance,
        "comparison_count": len(comparisons),
        "weight_trace_count": sum(row["kind"] == "weight_trace" for row in comparisons),
        "bus_and_via_element_count": sum(row["kind"] != "weight_trace" for row in comparisons),
        "failed_path_ids": failures,
        "max_absolute_error_ohm": max(row["absolute_error_ohm"] for row in comparisons),
        "max_relative_error": max(row["relative_error"] for row in comparisons),
        "comparisons": comparisons,
        "interpretation": (
            "Pass means the supplied SIwave two-terminal path values fall within the configured tolerance of the analytical DC references. "
            "It does not qualify the full matrix multiplication, analog front end, AC response or thermal behaviour."
        ),
        "input_manifest": handoff,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", type=Path, default=Path("artifacts/pcb-copper/generated"))
    parser.add_argument("--siwave-csv", type=Path, required=True)
    parser.add_argument("--temperature-c", type=float, default=20.0)
    parser.add_argument("--absolute-tolerance-ohm", type=float, default=1e-6)
    parser.add_argument("--relative-tolerance", type=float, default=0.05)
    parser.add_argument("--output", type=Path, default=Path("artifacts/pcb-copper/generated/siwave_validation/comparison_report.json"))
    args = parser.parse_args()
    report = compare_siwave_resistance_export(
        args.generated, args.siwave_csv, temperature_c=args.temperature_c,
        absolute_tolerance_ohm=args.absolute_tolerance_ohm,
        relative_tolerance=args.relative_tolerance,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"SIwave resistance comparison: {report['status']} ({report['comparison_count']} paths)")
    print(f"Max relative error: {report['max_relative_error']:.6%}")
    if report["failed_path_ids"]:
        raise SystemExit(f"Resistance comparison failed for {len(report['failed_path_ids'])} paths.")


if __name__ == "__main__":
    main()
