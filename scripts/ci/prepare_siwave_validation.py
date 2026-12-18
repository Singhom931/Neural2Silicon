"""Prepare a reproducible SIwave handoff package from generated PCB geometry."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required generated PCB artifact is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def prepare_siwave_validation_package(generated_dir: str | Path) -> Path:
    """Write route geometry, terminal coordinates and an SIwave handoff manifest."""
    root = Path(generated_dir)
    geometry = _read_json(root / "geometry_report.json")
    routes = _read_json(root / "resistor_routes.json")
    buses = _read_json(root / "bus_routes.json")
    topology = _read_json(root / "electrical_topology.json")
    bus_network = _read_json(root / "bus_resistance_network.json")
    board = _read_json(root / "kicad_board_report.json")
    if routes.get("schema") != "n2s.pcb-copper-centerline-routes/v2":
        raise ValueError("Unsupported resistor route schema.")
    if buses.get("schema") != "n2s.pcb-copper-bus-routes/v1":
        raise ValueError("Unsupported bus route schema.")
    if topology.get("schema") != "n2s.pcb-copper-electrical-topology/v1":
        raise ValueError("Unsupported electrical topology schema.")
    if bus_network.get("schema") != "n2s.pcb-copper-bus-resistance-network/v1":
        raise ValueError("Unsupported distributed bus network schema.")
    if board.get("schema") != "n2s.kicad-copper-board/v1" or board.get("electrical_net_ties"):
        raise ValueError("SIwave handoff requires the geometry-only KiCad board.")
    if not (root / "crossbar.kicad_pcb").is_file():
        raise FileNotFoundError("Geometry-only KiCad board is missing.")

    route_rows: list[dict[str, Any]] = []
    terminal_rows: list[dict[str, Any]] = []
    route_ids: set[str] = set()
    pad_ids: set[str] = set()
    vias_by_pad = {via["pad_id"]: via for via in buses["vias"]}
    for route in routes.get("routes", []):
        route_id = route["route_id"]
        if route_id in route_ids:
            raise ValueError(f"Duplicate route ID: {route_id}")
        route_ids.add(route_id)
        points = route["points_mm"]
        if len(points) < 2:
            raise ValueError(f"Route {route_id} has fewer than two points.")
        length = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
        width = float(route["trace_width_mm"])
        if not math.isfinite(length) or length <= 0 or not math.isfinite(width) or width <= 0:
            raise ValueError(f"Route {route_id} has invalid physical dimensions.")
        first, last = route["terminals"]
        expected_input = f"VIN_{int(route['input_index'])}"
        expected_output = f"SUM_{'P' if route['polarity'] == 'positive' else 'N'}_{int(route['output_index'])}"
        if first["net"] != expected_input or last["net"] != expected_output:
            raise ValueError(f"Route {route_id} terminal labels do not match its indices/polarity.")
        route_rows.append({
            "route_id": route_id, "output_index": route["output_index"],
            "input_index": route["input_index"], "polarity": route["polarity"],
            "copper_layer": route["layer"], "trace_width_mm": width,
            "centerline_length_mm": length,
            "start_x_mm": points[0][0], "start_y_mm": points[0][1],
            "end_x_mm": points[-1][0], "end_y_mm": points[-1][1],
            "input_terminal": first["net"], "output_terminal": last["net"],
            "input_pad_id": first["pad_id"], "output_pad_id": last["pad_id"],
        })
        for terminal in (first, last):
            pad_id = terminal["pad_id"]
            if pad_id in pad_ids:
                raise ValueError(f"Duplicate terminal pad ID: {pad_id}")
            pad_ids.add(pad_id)
            via = vias_by_pad.get(pad_id)
            if via is None:
                raise ValueError(f"Missing plated via for terminal {pad_id}.")
            x, y = map(float, terminal["center_mm"])
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError(f"Non-finite terminal coordinate for {pad_id}.")
            terminal_rows.append({
                "pad_id": pad_id, "electrical_node_label": terminal["net"],
                "role": terminal["role"], "route_id": route_id,
                "x_mm": x, "y_mm": y,
                "pad_diameter_mm": terminal["diameter_mm"],
                "plated_through_hole": True,
                "target_bus_layer": via["target_bus_layer"],
            })

    if len(route_rows) != int(geometry["physical_trace_count"]):
        raise ValueError("Route count disagrees with geometry report.")
    if len(terminal_rows) != int(buses["endpoint_via_count"]):
        raise ValueError("Terminal count disagrees with endpoint via count.")
    labels = sorted({row["electrical_node_label"] for row in terminal_rows})
    if len(labels) != int(topology["logical_node_count"]):
        raise ValueError("Terminal coordinates do not cover all logical nodes.")

    output = root / "siwave_validation"
    output.mkdir(parents=True, exist_ok=True)

    def write_csv(filename: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            raise ValueError(f"Refusing to write empty table: {filename}")
        with (output / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv("copper_routes.csv", route_rows)
    write_csv("terminal_coordinates.csv", terminal_rows)

    # Export the analytical two-terminal reference for every copper element.
    # This is a comparison target, not an Ansys result or a claim of extraction.
    route_by_id = {route["route_id"]: route for route in routes.get("routes", [])}
    expected_resistance_rows: list[dict[str, Any]] = []
    for element in topology.get("elements", []):
        route = route_by_id.get(element["route_id"])
        if route is None:
            raise ValueError(f"Topology references unknown route {element['route_id']}.")
        expected_resistance_rows.append({
            "path_id": element["route_id"],
            "terminal_a": route["terminals"][0]["pad_id"],
            "terminal_b": route["terminals"][1]["pad_id"],
            "resistance_ohm": element["resistance_ohm"],
            "kind": "weight_trace",
        })
    for element in bus_network.get("elements", []):
        expected_resistance_rows.append({
            "path_id": element["reference"],
            "terminal_a": element["node_a"],
            "terminal_b": element["node_b"],
            "resistance_ohm": element["resistance_ohm"],
            "kind": element["kind"],
        })
    topology_route_ids = [element["route_id"] for element in topology.get("elements", [])]
    bus_element_ids = [element["reference"] for element in bus_network.get("elements", [])]
    if len(topology_route_ids) != len(set(topology_route_ids)):
        raise ValueError("Electrical topology contains duplicate weight-trace elements.")
    if set(topology_route_ids) != route_ids:
        raise ValueError("Electrical topology does not cover every physical resistor route exactly once.")
    if len(bus_element_ids) != len(set(bus_element_ids)):
        raise ValueError("Distributed bus network contains duplicate element references.")
    if set(bus_element_ids) & route_ids:
        raise ValueError("Weight-trace and bus/via element identifiers collide.")
    expected_path_ids = [row["path_id"] for row in expected_resistance_rows]
    if len(expected_path_ids) != len(set(expected_path_ids)):
        raise ValueError("Expected-resistance export contains duplicate copper element IDs.")
    if set(expected_path_ids) != route_ids | set(bus_element_ids):
        raise ValueError("Expected-resistance export does not cover the complete copper network.")
    write_csv("expected_resistances.csv", expected_resistance_rows)

    # Content-address the generated files so external solver results can
    # identify the exact reference board/model bundle that was validated.
    import hashlib
    reference_files = [
        "crossbar.kicad_pcb",
        "geometry_report.json",
        "resistor_routes.json",
        "bus_routes.json",
        "electrical_topology.json",
        "bus_resistance_network.json",
        "kicad_board_report.json",
        "siwave_validation/copper_routes.csv",
        "siwave_validation/terminal_coordinates.csv",
        "siwave_validation/expected_resistances.csv",
    ]
    reference_hashes = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in reference_files
    }
    bundle_digest = hashlib.sha256(
        json.dumps(reference_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest = {
        "schema": "n2s.siwave-validation-handoff/v1",
        "status": "prepared_not_solved",
        "reference_bundle_sha256": bundle_digest,
        "reference_file_sha256": reference_hashes,
        "solver_intent": "Ansys SIwave DC IR",
        "primary_import_board": "../crossbar.kicad_pcb",
        "gerber_fallback": {"copper_directory": "../gerbers/", "drill_directory": "../drill/"},
        "board": {
            "size_mm": board["board_size_mm"],
            "thickness_mm": board["board_thickness_mm"],
            "copper_layers": board["copper_layers"],
            "kicad_net_count": board["net_count"],
            "physical_weight_trace_count": len(route_rows),
            "endpoint_pad_count": len(terminal_rows),
            "endpoint_via_count": len(buses["vias"]),
        },
        "stackup_assumptions": {
            **board["stackup"],
            "copper_material": "copper",
            "reference_resistivity_ohm_m_at_20c": 1.724e-8,
            "reference_temperature_c": 20.0,
            "via_plating_thickness_um": bus_network["stackup_assumption"]["via_plating_thickness_um"],
            "warning": "Provisional only; confirm copper weight, dielectric construction, finished drill and plating with the fabricator."
        },
        "terminal_assignment": {
            "file": "terminal_coordinates.csv",
            "method": "coordinate-based plated-through-hole pad assignment",
            "logical_node_count": len(labels),
            "logical_node_labels": labels,
            "required_import_checks": [
                "Map each coordinate to exactly one imported pad.",
                "Confirm all 12 nodes can be assigned as distinct terminals.",
                "Confirm net metadata has not collapsed the physical copper into an ideal zero-ohm short.",
                "Confirm all 32 resistor paths and bus/via transitions are geometrically continuous.",
                "Refine the mesh and demonstrate resistance convergence."
            ]
        },
        "reference_models": {
            "resistor_topology": "../electrical_topology.json",
            "distributed_bus_network": "../bus_resistance_network.json",
            "comparison_policy": "Compare identical terminal pairs and boundary conditions; distinguish isolated-trace resistance from full-network path resistance."
        },
        "limitations": [
            "This package does not invoke Ansys SIwave and contains no solver results.",
            "The geometry-only KiCad board assigns one logical net code to the copper geometry; verify SIwave uses physical geometry rather than treating that net as an ideal short.",
            "Gerber fallback loses named-net metadata; use terminal coordinates to assign ports.",
            "Stackup and via plating are provisional.",
            "No mesh-convergence, thermal, field-solver or physical-measurement evidence is included."
        ],
        "ac_multiport_test_plan": {
            "group": "passive_boundary_admittance",
            "status": "reference_generated_in_ci",
            "reference_artifact": "../boundary_admittance/pcb_boundary_admittance_report.json",
            "ci_summary_artifact": "../boundary_admittance/ci_validation_summary.json",
            "port_order": [
                "VIN_0", "VIN_1", "VIN_2", "VIN_3",
                "SUM_P_0", "SUM_N_0", "SUM_P_1", "SUM_N_1",
                "SUM_P_2", "SUM_N_2", "SUM_P_3", "SUM_N_3"
            ],
            "terminal_map_file": "terminal_coordinates.csv",
            "terminal_binding_policy": (
                "Bind each named boundary port to the exact corresponding pad/via "
                "coordinate in terminal_coordinates.csv; do not infer ports from the "
                "single logical KiCad net code."
            ),
            "import_acceptance_checks": [
                "Imported copper must retain finite sheet resistance and layer thickness; reject ideal-net or zero-ohm collapse.",
                "All four copper layers must match the confirmed stackup and layer order.",
                "All 64 plated terminal pads and via barrels must remain distinct physical objects at the listed coordinates.",
                "Each of the 12 logical node labels must bind to its complete listed pad set, with no pad assigned to multiple node labels.",
                "Verify electrical continuity of every routed weight trace, bus segment and via transition before solving.",
                "Run at least two successively refined meshes and retain the per-port matrix change; do not mark mesh_converged without a documented convergence threshold.",
                "Preserve the SIwave project, material/stackup settings, mesh settings, solver log and raw matrix export with the provenance sidecar."
            ],
            "mesh_convergence_policy": {
                "minimum_refinement_runs": 2,
                "required_metric": "maximum_elementwise_relative_change_in_12_port_admittance",
                "suggested_acceptance_threshold": 0.02,
                "threshold_status": "proposed_not_yet_approved",
                "note": "Use absolute tolerance for near-zero matrix entries and approve the threshold against project requirements before claiming convergence."
            },
            "frequency_range_hz": [10.0, 1000000.0],
            "points_per_decade": 30,
            "excitation": "One 1 V AC boundary-port source per basis run; all remaining boundary ports held at 0 V AC.",
            "reference_convention": "Y[row,column] = -I(VPORT_row) for the basis run exciting port column.",
            "reference_ground": "Common SPICE node 0.",
            "model_scope": "Passive geometry-derived lumped resistor network including matrix traces, routed bus segments and via-barrel segments.",
            "required_solver_export_fields": [
                "frequency_hz", "ports", "admittance_siemens",
                "reference_bundle_sha256", "solver", "extraction"
            ],
            "required_boundary_conditions": [
                "Same twelve terminal locations and port ordering.",
                "Same common reference/ground definition.",
                "Same one-port-at-a-time 1 V AC basis excitations.",
                "All non-driven ports held at 0 V AC.",
                "Same frequency grid and confirmed physical stackup/material assumptions."
            ],
            "comparison_status": "not_yet_performed"
        },
        "dc_ir_test_plan": {
            "required_measurement_groups": [
                {
                    "group": "isolated_weight_trace",
                    "purpose": "Validate all 32 individual matrix copper weights.",
                    "terminal_pairs_source": "copper_routes.csv input_pad_id/output_pad_id",
                    "expected_paths": 32,
                    "boundary_conditions": "Isolate one copper route between its two endpoint pads; exclude bus branches and shared trunks."
                },
                {
                    "group": "distributed_bus_element",
                    "purpose": "Validate 113 bus-trace elements and 64 partial via-barrel elements.",
                    "terminal_pairs_source": "bus_resistance_network.json elements node_a/node_b",
                    "expected_paths": 177,
                    "boundary_conditions": "Use exact element endpoints and isolate other branches where required so current division does not change an individual element resistance."
                },
                {
                    "group": "assembled_network",
                    "purpose": "Validate assembled-network effective behavior and current distribution.",
                    "terminal_pairs_source": "12 named matrix nodes in terminal_coordinates.csv",
                    "expected_paths": "Not generated by this handoff; requires a separately defined 12-node excitation matrix.",
                    "boundary_conditions": "Define one-source-at-a-time excitations, all source impedances and measurement terminations explicitly. Compare node voltages and currents only after an equivalent reference matrix has been generated under identical conditions.",
                    "reference_status": "planned_not_generated",
                    "reference_artifacts": [],
                    "required_reference_fields": ["excitation_id", "active_source_node", "source_voltage_v", "source_resistance_ohm", "terminated_nodes", "measured_node_voltages_v", "source_currents_a", "termination_currents_a"]
                }
            ],
            "warning": "Never compare an assembled-network equivalent resistance with an isolated copper-element resistance; they are different measurements."
        }
    }
    (output / "siwave_handoff.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    readme = """# SIwave validation handoff

This package prepares a reproducible PCB geometry handoff and an AC
multiport comparison contract. It is not an Ansys SIwave simulation result.

1. Import ../crossbar.kicad_pcb if supported by the installed SIwave version.
   Otherwise import the Gerber and Excellon files from the sibling folders.
2. Do not treat the KiCad logical net as the electrical port map: the geometry
   carrier intentionally has one logical net. Bind the 12 named SIwave ports
   by the pad/via coordinates and node labels in terminal_coordinates.csv.
3. Confirm the four-layer stackup against the actual fabricator construction.
   The 35 um copper and generic FR-4 dielectric construction are provisional.
4. Before solving, verify that the importer retained finite copper thickness,
   conductivity and sheet resistance, and did not merge the geometry into an
   ideal zero-ohm net. Confirm all 64 terminal pads/vias remain separate
   physical terminals and each of the 12 labels maps to its complete pad set.
   Check continuity of every weight trace, bus segment and via transition.
5. Run at least two successively refined meshes. Save each raw 12-port matrix
   and compare the maximum elementwise relative change; use an absolute error
   floor for entries near zero. The manifest's 2% value is a proposed
   starting threshold, not an approved product requirement. Do not set
   mesh_converged=true without recording the actual criterion and results.
6. Run DC IR with mesh refinement, and record exact isolated-element terminal
   definitions and solver mesh-convergence evidence.
7. For AC multiport extraction, use the exact port ordering and basis
   excitation defined in siwave_handoff.json. Compare only against the
   matching generated CI reference report. Preserve the solver project,
   stackup/material setup, mesh setup, logs, raw export and provenance sidecar.

The manifest fingerprints the exact geometry/model reference bundle. Preserve
that file, the SIwave project, extraction setup and solver exports together.

## Isolated resistance export

The existing compare_siwave_resistance.py accepts isolated two-terminal
resistance values only. Its sidecar format is documented in this file. It
intentionally rejects assembled-network measurements.

## Passive AC admittance export

The CI reference is:
`../boundary_admittance/pcb_boundary_admittance_report.json`.

Export a JSON file with this schema:

```json
{
  "schema": "n2s.siwave-admittance-export/v1",
  "reference_bundle_sha256": "<copy from siwave_handoff.json>",
  "ports": ["VIN_0", "VIN_1", "VIN_2", "VIN_3",
            "SUM_P_0", "SUM_N_0", "SUM_P_1", "SUM_N_1",
            "SUM_P_2", "SUM_N_2", "SUM_P_3", "SUM_N_3"],
  "frequency_hz": [10.0, "... exact CI frequency grid ..."],
  "admittance_siemens": [
    [[{"real": 0.0, "imag": 0.0}, "... 12 by 12 complex matrix ..."]]
  ],
  "solver": {"name": "Ansys SIwave", "version": "<exact version>"},
  "extraction": {
    "reference_ground": "common_node_0",
    "excitation": "one_hot_1v_ac",
    "termination": "all_other_ports_held_at_0v_ac",
    "stackup_confirmed": true,
    "mesh_converged": true,
    "mesh_convergence": {
      "refinement_runs": 2,
      "metric": "maximum_elementwise_relative_change_in_12_port_admittance",
      "maximum_relative_change": 0.005,
      "approved_relative_threshold": 0.01,
      "maximum_absolute_change_siemens": 2e-8,
      "approved_absolute_threshold_siemens": 1e-7
    }
  }
}
```

The `mesh_convergence` object must report at least two successively refined
runs, the exact metric shown, measured maximum relative and absolute element
changes, and explicit approved thresholds for both. The comparator rejects
missing evidence and either measured value exceeding its approved threshold.
The example values are illustrative only; set thresholds only after project
requirements have been approved. The handoff's suggested 2% relative value
remains unapproved and is not copied into this export contract.

The `admittance_siemens` array must have shape [frequency, port, port].
Every matrix entry is represented by real and imaginary Siemens values.
The 12 ports must be ordered exactly as listed in the manifest; each frequency
must exactly match the CI report. The excitation convention is one 1 V AC port
per basis solve, with all other ports held at 0 V AC, and a common node-0
reference. These conditions must be configured equivalently in SIwave.

Create the adjacent `<export.json>.provenance.json` sidecar:

```json
{
  "schema": "n2s.siwave-admittance-export-provenance/v1",
  "reference_bundle_sha256": "<same reference bundle digest>",
  "solver": {"name": "Ansys SIwave", "version": "<exact version>"},
  "export_sha256": "<SHA-256 of the exact export JSON bytes>"
}
```

Generate the digest after the export is finalized and do not re-save or edit
the export after writing the sidecar. Run:

```bash
python scripts/ci/compare_siwave_admittance.py \
  --generated artifacts/pcb-copper/generated \
  --siwave-json path/to/siwave_admittance.json
```

The comparator rejects mismatched bundle fingerprints, port ordering,
frequency grids, reference ground, excitation/termination, unconfirmed
stackup, unconverged mesh, missing solver identity, missing/tampered
provenance and malformed/non-finite matrices. It reports per-entry errors,
worst-case absolute/relative error and a pass/fail status using configured
absolute and relative tolerances.

A successful comparison means only that the supplied SIwave passive
boundary-admittance export agrees with this lumped-network reference under
matching boundary conditions. It does not prove physical measurement
agreement, fabrication signoff, active TIA stability or amplifier
qualification. The DC resistance comparator remains separate and must not
be used for an assembled 12-port Y matrix.
"""
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", type=Path, default=Path("artifacts/pcb-copper/generated"))
    args = parser.parse_args()
    output = prepare_siwave_validation_package(args.generated)
    manifest = json.loads((output / "siwave_handoff.json").read_text(encoding="utf-8"))
    print(f"SIwave handoff prepared: {output}")
    print(f"Terminals: {manifest['board']['endpoint_pad_count']}; weight traces: {manifest['board']['physical_weight_trace_count']}")
    print("No Ansys SIwave solver was run.")


if __name__ == "__main__":
    main()
