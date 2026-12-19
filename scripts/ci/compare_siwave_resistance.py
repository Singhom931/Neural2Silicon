"""Compare measured SIwave path resistances with analytical copper references.

Input CSV columns: path_id, terminal_a, terminal_b, resistance_ohm.
Weight trace path IDs are route IDs (Rr_Cc_P/N); bus/via IDs are element
references from bus_resistance_network.json. Values must be two-terminal DC
path resistances for the exact terminal pairs named in the CSV.
"""
from __future__ import annotations

import argparse
import csv
import json
import hashlib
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
    require_provenance: bool = False,
) -> dict[str, Any]:
    for name, value in {
        "temperature_c": temperature_c,
        "absolute_tolerance_ohm": absolute_tolerance_ohm,
        "relative_tolerance": relative_tolerance,
    }.items():
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")
    if absolute_tolerance_ohm < 0 or relative_tolerance < 0:
        raise ValueError("Comparison tolerances must be non-negative.")

    root = Path(generated_dir)
    handoff_path = root / "siwave_validation" / "siwave_handoff.json"
    handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
    routes = json.loads((root / "resistor_routes.json").read_text(encoding="utf-8"))
    topology = json.loads((root / "electrical_topology.json").read_text(encoding="utf-8"))
    bus = json.loads((root / "bus_resistance_network.json").read_text(encoding="utf-8"))
    if handoff.get("schema") != "n2s.siwave-validation-handoff/v1":
        raise ValueError("Unsupported SIwave handoff manifest.")
    if topology.get("schema") != "n2s.pcb-copper-electrical-topology/v1":
        raise ValueError("Unsupported copper topology schema.")
    if bus.get("schema") != "n2s.pcb-copper-bus-resistance-network/v1":
        raise ValueError("Unsupported bus resistance schema.")

    # Recompute the source bundle fingerprint before trusting any export.
    # This catches a stale handoff manifest or changed board/model files even
    # when the CSV sidecar repeats an old bundle digest.
    reference_hashes = handoff.get("reference_file_sha256")
    if not isinstance(reference_hashes, dict) or not reference_hashes:
        raise ValueError("SIwave handoff is missing reference-file fingerprints.")
    recomputed_hashes: dict[str, str] = {}
    for relative_name, expected_digest in reference_hashes.items():
        source_path = root / relative_name
        if not source_path.is_file():
            raise ValueError(f"SIwave reference file is missing: {relative_name}")
        actual_digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
        if actual_digest != expected_digest:
            raise ValueError(f"SIwave reference file fingerprint mismatch: {relative_name}")
        recomputed_hashes[relative_name] = actual_digest
    computed_bundle_digest = hashlib.sha256(
        json.dumps(
            recomputed_hashes, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    if computed_bundle_digest != handoff.get("reference_bundle_sha256"):
        raise ValueError("SIwave handoff reference-bundle fingerprint is inconsistent.")

    # Bind solver measurements to the exact generated handoff bundle.  The
    # sidecar is supplied alongside the exported CSV as <csv>.provenance.json.
    provenance_path = Path(f"{siwave_csv}.provenance.json")
    provenance = None
    if provenance_path.is_file():
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        if provenance.get("schema") != "n2s.siwave-resistance-export-provenance/v1":
            raise ValueError("Unsupported SIwave export provenance schema.")
        expected_bundle = handoff.get("reference_bundle_sha256")
        if not expected_bundle or provenance.get("reference_bundle_sha256") != expected_bundle:
            raise ValueError("SIwave export provenance does not match the current reference bundle.")
        solver_name = provenance.get("solver", {}).get("name")
        solver_version = provenance.get("solver", {}).get("version")
        if not isinstance(solver_name, str) or not solver_name.strip():
            raise ValueError("SIwave provenance must identify the solver name.")
        if not isinstance(solver_version, str) or not solver_version.strip():
            raise ValueError("SIwave provenance must identify the solver version.")
        measurement = provenance.get("measurement")
        if not isinstance(measurement, dict):
            raise ValueError("SIwave provenance must identify the measurement group and boundary conditions.")
        measurement_group = measurement.get("group")
        if measurement_group != "isolated_element_resistance":
            raise ValueError(
                "Resistance comparator accepts only isolated_element_resistance exports; "
                "assembled-network measurements require a separate reference matrix."
            )
        boundary_conditions = measurement.get("boundary_conditions")
        if not isinstance(boundary_conditions, str) or not boundary_conditions.strip():
            raise ValueError("SIwave provenance must describe the measurement boundary conditions.")
        export_sha256 = hashlib.sha256(Path(siwave_csv).read_bytes()).hexdigest()
        if provenance.get("export_sha256") != export_sha256:
            raise ValueError("SIwave export provenance CSV digest does not match the supplied file.")
    elif require_provenance:
        raise ValueError(f"SIwave export provenance sidecar is required: {provenance_path}")

    # Match every physical element exactly once. Reject ambiguous source IDs
    # before building dictionaries, where duplicate keys would otherwise
    # silently overwrite earlier reference elements.
    route_ids = [route["route_id"] for route in routes["routes"]]
    if len(route_ids) != len(set(route_ids)):
        raise ValueError("Resistor route data contains duplicate route IDs.")
    route_by_id = {route["route_id"]: route for route in routes["routes"]}
    topology_route_ids = [element["route_id"] for element in topology["elements"]]
    if len(topology_route_ids) != len(set(topology_route_ids)):
        raise ValueError("Electrical topology contains duplicate weight-trace elements.")
    if set(topology_route_ids) != set(route_ids):
        raise ValueError("Electrical topology does not cover every physical resistor route exactly once.")
    bus_ids = [element["reference"] for element in bus["elements"]]
    if len(bus_ids) != len(set(bus_ids)):
        raise ValueError("Distributed bus network contains duplicate element references.")
    if set(bus_ids) & set(route_ids):
        raise ValueError("Weight-trace and bus/via element identifiers collide.")

    reference: dict[str, dict[str, Any]] = {}
    for element in topology["elements"]:
        route_id = element["route_id"]
        route = route_by_id[route_id]
        reference[route_id] = {
            "resistance_ohm": float(element["resistance_ohm"]),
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
        if not reader.fieldnames:
            raise ValueError(f"CSV must contain columns: {sorted(required)}")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("CSV contains duplicate column names.")
        if not required.issubset(reader.fieldnames):
            raise ValueError(f"CSV must contain columns: {sorted(required)}")
        for line_number, row in enumerate(reader, start=2):
            path_id = (row.get("path_id") or "").strip()
            if not path_id or path_id in observed:
                raise ValueError(f"Missing or duplicate path_id on line {line_number}.")
            try:
                resistance = float(row["resistance_ohm"])
            except (TypeError, ValueError):
                raise ValueError(f"Invalid resistance on line {line_number}.") from None
            if not math.isfinite(resistance) or resistance <= 0:
                raise ValueError(f"Resistance must be finite and positive on line {line_number}.")
            observed[path_id] = {
                "terminal_a": (row.get("terminal_a") or "").strip(),
                "terminal_b": (row.get("terminal_b") or "").strip(),
                "resistance_ohm": resistance,
            }

    if not observed:
        raise ValueError("SIwave CSV contains no resistance rows.")
    unknown = sorted(set(observed) - set(reference))
    missing = sorted(set(reference) - set(observed))
    if unknown:
        raise ValueError(f"Unknown path IDs in SIwave export: {unknown[:10]}")
    if missing:
        raise ValueError(f"SIwave export omits {len(missing)} reference paths: {missing[:10]}")

    try:
        ref_temp = float(bus["stackup_assumption"]["temperature_c"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("Reference stackup temperature must be finite.") from None
    if not math.isfinite(ref_temp):
        raise ValueError("Reference stackup temperature must be finite.")
    for path_id, data in reference.items():
        value = data["resistance_ohm"]
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Reference resistance for {path_id} must be finite and positive.")

    alpha = 0.00393
    comparisons = []
    failures = []
    for path_id, expected_data in reference.items():
        actual_data = observed[path_id]
        terminals = (expected_data["terminal_a"], expected_data["terminal_b"])
        supplied = (actual_data["terminal_a"], actual_data["terminal_b"])
        if supplied not in (terminals, terminals[::-1]):
            raise ValueError(f"Terminal mismatch for {path_id}: expected {terminals}, got {supplied}.")
        expected = expected_data["resistance_ohm"] * (1 + alpha * (temperature_c - ref_temp))
        actual = actual_data["resistance_ohm"]
        absolute_error = abs(actual - expected)
        relative_error = absolute_error / max(abs(expected), 1e-30)
        allowed = max(absolute_tolerance_ohm, relative_tolerance * abs(expected))
        passed = absolute_error <= allowed
        comparisons.append({
            "path_id": path_id, "kind": expected_data["kind"],
            "expected_resistance_ohm": expected,
            "siwave_resistance_ohm": actual,
            "absolute_error_ohm": absolute_error,
            "relative_error": relative_error,
            "allowed_error_ohm": allowed, "passed": passed,
        })
        if not passed:
            failures.append(path_id)

    return {
        "schema": "n2s.siwave-resistance-comparison/v1",
        "status": "passed" if not failures else "failed",
        "temperature_c": temperature_c, "reference_temperature_c": ref_temp,
        "absolute_tolerance_ohm": absolute_tolerance_ohm,
        "relative_tolerance": relative_tolerance,
        "provenance": {
            "status": "verified" if provenance is not None else "not_supplied",
            "sidecar": str(provenance_path) if provenance is not None else None,
            "reference_bundle_sha256": provenance.get("reference_bundle_sha256") if provenance else None,
            "solver": provenance.get("solver") if provenance else None,
            "measurement": provenance.get("measurement") if provenance else None,
            "export_sha256": provenance.get("export_sha256") if provenance else None,
        },
        "comparison_count": len(comparisons),
        "weight_trace_count": sum(x["kind"] == "weight_trace" for x in comparisons),
        "bus_and_via_count": sum(x["kind"] != "weight_trace" for x in comparisons),
        "failed_path_ids": failures,
        "max_absolute_error_ohm": max(x["absolute_error_ohm"] for x in comparisons),
        "max_relative_error": max(x["relative_error"] for x in comparisons),
        "comparisons": comparisons,
        "interpretation": (
            "This compares supplied per-element/two-terminal DC resistance values. "
            "It does not compare full shared-trunk equivalent resistance unless the "
            "SIwave export defines the same two-terminal boundary conditions."
        ),
    }



def compare_siwave_admittance_export(
    generated_dir: str | Path,
    siwave_json: str | Path,
    *,
    absolute_tolerance_siemens: float = 1e-6,
    relative_tolerance: float = 0.05,
    require_provenance: bool = True,
) -> dict[str, Any]:
    """Compare a solver-exported passive 12-port Y matrix with the CI reference.

    Input JSON must contain frequency_hz, ports, admittance_siemens,
    reference_bundle_sha256, solver {name, version}, and extraction metadata:
    reference_ground, excitation, termination, stackup_confirmed and
    mesh_converged. The exact export bytes are bound by a sidecar provenance
    file named <export.json>.provenance.json.
    """
    for name, value in {
        "absolute_tolerance_siemens": absolute_tolerance_siemens,
        "relative_tolerance": relative_tolerance,
    }.items():
        if not math.isfinite(float(value)) or float(value) < 0:
            raise ValueError(f"{name} must be finite and non-negative.")

    import numpy as np

    root = Path(generated_dir)
    reference_path = root / "boundary_admittance" / "pcb_boundary_admittance_report.json"
    if not reference_path.is_file():
        raise FileNotFoundError(f"CI passive admittance reference is missing: {reference_path}")
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    export_path = Path(siwave_json)
    if not export_path.is_file():
        raise FileNotFoundError(f"SIwave admittance export is missing: {export_path}")
    export_bytes = export_path.read_bytes()
    export = json.loads(export_bytes.decode("utf-8"))
    handoff_path = root / "siwave_validation" / "siwave_handoff.json"
    handoff = json.loads(handoff_path.read_text(encoding="utf-8"))

    if reference.get("schema") != "n2s.pcb-boundary-admittance-results/v1":
        raise ValueError("Unsupported CI passive admittance reference schema.")
    if export.get("schema") != "n2s.siwave-admittance-export/v1":
        raise ValueError("Unsupported SIwave admittance export schema.")
    if handoff.get("schema") != "n2s.siwave-validation-handoff/v1":
        raise ValueError("Unsupported SIwave handoff schema.")
    expected_bundle = handoff.get("reference_bundle_sha256")
    if not isinstance(expected_bundle, str) or not expected_bundle:
        raise ValueError("SIwave handoff reference bundle fingerprint is missing.")

    # Verify the manifest against the current generated source files before
    # accepting an AC export. A matching stale manifest and sidecar must not
    # permit solver data from a different board/model revision.
    import hashlib
    reference_hashes = handoff.get("reference_file_sha256")
    if not isinstance(reference_hashes, dict) or not reference_hashes:
        raise ValueError("SIwave handoff is missing reference-file fingerprints.")
    recomputed_hashes: dict[str, str] = {}
    for relative_name, expected_digest in reference_hashes.items():
        source_path = root / relative_name
        if not source_path.is_file():
            raise ValueError(f"SIwave reference file is missing: {relative_name}")
        actual_digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
        if actual_digest != expected_digest:
            raise ValueError(
                f"SIwave reference file fingerprint mismatch: {relative_name}"
            )
        recomputed_hashes[relative_name] = actual_digest
    computed_bundle_digest = hashlib.sha256(
        json.dumps(
            recomputed_hashes, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    if computed_bundle_digest != expected_bundle:
        raise ValueError("SIwave handoff reference-bundle fingerprint is inconsistent.")

    if export.get("reference_bundle_sha256") != expected_bundle:
        raise ValueError("SIwave admittance export does not match the current reference bundle.")

    ref_ports = reference.get("ports")
    ports = export.get("ports")
    if ports != ref_ports:
        raise ValueError("SIwave port ordering does not exactly match the CI reference.")
    ref_frequency = np.asarray(reference.get("frequency_hz"), dtype=np.float64)
    frequency = np.asarray(export.get("frequency_hz"), dtype=np.float64)
    if (
        ref_frequency.ndim != 1 or frequency.ndim != 1
        or frequency.shape != ref_frequency.shape
        or not np.all(np.isfinite(frequency))
        or not np.allclose(frequency, ref_frequency, rtol=1e-12, atol=0.0)
    ):
        raise ValueError("SIwave frequency grid does not exactly match the CI reference.")

    def decode_matrices(value: Any, label: str) -> np.ndarray:
        rows = np.asarray(value, dtype=object)
        if rows.shape != (len(frequency), len(ports), len(ports)):
            raise ValueError(f"{label} admittance matrix must have shape [frequency, port, port].")
        decoded = np.empty(rows.shape, dtype=np.complex128)
        for index in np.ndindex(rows.shape):
            element = rows[index]
            if not isinstance(element, dict) or set(element) != {"real", "imag"}:
                raise ValueError(f"{label} matrix entry {index} must contain real and imag values.")
            decoded[index] = complex(float(element["real"]), float(element["imag"]))
        if not np.all(np.isfinite(decoded.real)) or not np.all(np.isfinite(decoded.imag)):
            raise ValueError(f"{label} admittance matrix contains non-finite values.")
        return decoded

    expected_matrix = decode_matrices(reference.get("admittance_siemens"), "CI reference")
    actual_matrix = decode_matrices(export.get("admittance_siemens"), "SIwave")
    if not ref_ports or len(set(ref_ports)) != len(ref_ports):
        raise ValueError("CI reference port list must contain unique port names.")
    if (
        not np.all(np.isfinite(ref_frequency))
        or np.any(ref_frequency <= 0)
        or np.any(np.diff(ref_frequency) <= 0)
    ):
        raise ValueError("CI reference frequency grid must be positive and strictly increasing.")
    solver = export.get("solver")
    if not isinstance(solver, dict) or not all(
        isinstance(solver.get(key), str) and solver[key].strip()
        for key in ("name", "version")
    ):
        raise ValueError("SIwave export must identify solver name and version.")
    extraction = export.get("extraction")
    required_extraction = (
        "reference_ground", "excitation", "termination",
        "stackup_confirmed", "mesh_converged",
    )
    if not isinstance(extraction, dict):
        raise ValueError("SIwave extraction metadata is required.")
    for field in required_extraction:
        if field not in extraction:
            raise ValueError(f"SIwave extraction metadata is missing {field}.")
    if extraction["reference_ground"] != "common_node_0":
        raise ValueError("SIwave reference ground must be common_node_0.")
    if extraction["excitation"] != "one_hot_1v_ac":
        raise ValueError("SIwave excitation must be one_hot_1v_ac.")
    if extraction["termination"] != "all_other_ports_held_at_0v_ac":
        raise ValueError("SIwave termination must hold all non-driven ports at 0 V AC.")
    if extraction["stackup_confirmed"] is not True:
        raise ValueError("SIwave extraction requires confirmed physical stackup metadata.")
    if extraction["mesh_converged"] is not True:
        raise ValueError("SIwave extraction requires mesh-convergence evidence.")
    # A Boolean is only an assertion. Require numerical evidence from at
    # least two refinement runs and an explicitly approved acceptance policy.
    mesh = extraction.get("mesh_convergence")
    if not isinstance(mesh, dict):
        raise ValueError("SIwave extraction requires mesh_convergence evidence.")
    required_mesh_fields = (
        "refinement_runs", "metric", "maximum_relative_change",
        "approved_relative_threshold", "maximum_absolute_change_siemens",
        "approved_absolute_threshold_siemens",
    )
    for field in required_mesh_fields:
        if field not in mesh:
            raise ValueError(f"SIwave mesh-convergence evidence is missing {field}.")
    if (
        isinstance(mesh["refinement_runs"], bool)
        or not isinstance(mesh["refinement_runs"], int)
        or mesh["refinement_runs"] < 2
    ):
        raise ValueError("SIwave mesh convergence requires at least two refinement runs.")
    if mesh["metric"] != "maximum_elementwise_relative_change_in_12_port_admittance":
        raise ValueError("SIwave mesh-convergence metric must be the maximum elementwise relative 12-port admittance change.")
    for field in (
        "maximum_relative_change", "approved_relative_threshold",
        "maximum_absolute_change_siemens", "approved_absolute_threshold_siemens",
    ):
        value = mesh[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"SIwave mesh-convergence field {field} must be finite numeric data.")
        if value < 0:
            raise ValueError(f"SIwave mesh-convergence field {field} must be non-negative.")
    if mesh["approved_relative_threshold"] <= 0 or mesh["approved_absolute_threshold_siemens"] <= 0:
        raise ValueError("Approved SIwave mesh-convergence thresholds must be positive.")
    if mesh["maximum_relative_change"] > mesh["approved_relative_threshold"]:
        raise ValueError("SIwave relative mesh-convergence change exceeds the approved threshold.")
    if mesh["maximum_absolute_change_siemens"] > mesh["approved_absolute_threshold_siemens"]:
        raise ValueError("SIwave absolute mesh-convergence change exceeds the approved threshold.")

    provenance_path = Path(f"{export_path}.provenance.json")
    provenance = None
    if provenance_path.is_file():
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        import hashlib
        actual_hash = hashlib.sha256(export_bytes).hexdigest()
        if provenance.get("schema") != "n2s.siwave-admittance-export-provenance/v1":
            raise ValueError("Unsupported SIwave admittance provenance schema.")
        if provenance.get("export_sha256") != actual_hash:
            raise ValueError("SIwave admittance export digest does not match provenance.")
        if provenance.get("reference_bundle_sha256") != expected_bundle:
            raise ValueError("SIwave provenance does not match the current reference bundle.")
        if provenance.get("solver") != solver:
            raise ValueError("SIwave provenance solver does not match export solver metadata.")
    elif require_provenance:
        raise ValueError(f"SIwave admittance provenance sidecar is required: {provenance_path}")

    difference = actual_matrix - expected_matrix
    absolute_error = np.abs(difference)
    allowed = np.maximum(
        float(absolute_tolerance_siemens),
        float(relative_tolerance) * np.abs(expected_matrix),
    )
    passed = absolute_error <= allowed
    comparison = {
        "schema": "n2s.siwave-admittance-comparison/v1",
        "status": "passed" if bool(np.all(passed)) else "failed",
        "solver": solver,
        "frequency_count": int(len(frequency)),
        "port_count": int(len(ports)),
        "matrix_shape": list(expected_matrix.shape),
        "absolute_tolerance_siemens": float(absolute_tolerance_siemens),
        "relative_tolerance": float(relative_tolerance),
        "maximum_absolute_error_siemens": float(np.max(absolute_error)),
        "maximum_relative_error": float(np.max(
            absolute_error / np.maximum(np.abs(expected_matrix), np.finfo(float).tiny)
        )),
        "failed_entry_count": int(np.count_nonzero(~passed)),
        "failed_entries": [
            {
                "frequency_hz": float(frequency[k]),
                "row_port": ports[i],
                "column_port": ports[j],
                "reference_real_siemens": float(expected_matrix[k, i, j].real),
                "reference_imag_siemens": float(expected_matrix[k, i, j].imag),
                "siwave_real_siemens": float(actual_matrix[k, i, j].real),
                "siwave_imag_siemens": float(actual_matrix[k, i, j].imag),
                "absolute_error_siemens": float(absolute_error[k, i, j]),
                "allowed_error_siemens": float(allowed[k, i, j]),
            }
            for k, i, j in zip(*np.where(~passed))
        ],
        "provenance_status": "verified" if provenance is not None else "not_supplied",
        "reference_bundle_sha256": expected_bundle,
        "extraction": extraction,
        "interpretation": (
            "Full 12-port passive boundary admittance comparison at matched "
            "ports, ground, one-hot excitation, termination and frequency grid. "
            "This comparison is solver-to-lumped-model correlation only; it is "
            "not a physical measurement or TIA stability assessment."
        ),
    }
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", type=Path, default=Path("artifacts/pcb-copper/generated"))
    parser.add_argument("--siwave-csv", type=Path, required=True)
    parser.add_argument("--temperature-c", type=float, default=20.0)
    parser.add_argument("--absolute-tolerance-ohm", type=float, default=1e-6)
    parser.add_argument("--relative-tolerance", type=float, default=0.05)
    parser.add_argument(
        "--require-provenance", action="store_true",
        help="Require a matching <siwave-csv>.provenance.json sidecar.",
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts/pcb-copper/generated/siwave_validation/comparison_report.json"))
    args = parser.parse_args()
    report = compare_siwave_resistance_export(
        args.generated, args.siwave_csv, temperature_c=args.temperature_c,
        absolute_tolerance_ohm=args.absolute_tolerance_ohm,
        relative_tolerance=args.relative_tolerance,
        require_provenance=args.require_provenance,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"SIwave resistance comparison: {report['status']} ({report['comparison_count']} elements)")
    print(f"Maximum relative error: {report['max_relative_error']:.6%}")
    if report["failed_path_ids"]:
        raise SystemExit(f"{len(report['failed_path_ids'])} resistance comparisons failed.")




def compare_siwave_admittance_main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare an Ansys SIwave passive 12-port admittance export with the CI reference."
    )
    parser.add_argument("--generated", type=Path, default=Path("artifacts/pcb-copper/generated"))
    parser.add_argument("--siwave-json", type=Path, required=True)
    parser.add_argument("--absolute-tolerance-siemens", type=float, default=1e-6)
    parser.add_argument("--relative-tolerance", type=float, default=0.05)
    parser.add_argument(
        "--allow-unverified-provenance", action="store_true",
        help="Permit missing provenance sidecar (not recommended for solver correlation).",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = compare_siwave_admittance_export(
        args.generated,
        args.siwave_json,
        absolute_tolerance_siemens=args.absolute_tolerance_siemens,
        relative_tolerance=args.relative_tolerance,
        require_provenance=not args.allow_unverified_provenance,
    )
    output = args.output or (
        args.generated / "siwave_validation" / "admittance_comparison_report.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        "SIwave passive admittance comparison: "
        f"{report['status']} ({report['frequency_count']} frequencies, "
        f"{report['port_count']} ports, {report['failed_entry_count']} failed entries)"
    )
    print(f"Maximum absolute error: {report['maximum_absolute_error_siemens']:.9g} S")
    if report["failed_entry_count"]:
        raise SystemExit("SIwave passive admittance comparison exceeded tolerance.")


if __name__ == "__main__":
    main()
