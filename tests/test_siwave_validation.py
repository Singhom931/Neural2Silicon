import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from n2s.backend.pcb_copper import (
    build_copper_electrical_topology,
    encode_fixed_weight_matrix,
)
from n2s.backend.pcb_route import build_resistor_routes
from n2s.backend.pcb_bus import build_bus_routes
from n2s.backend.pcb_network import build_bus_resistance_network


def _load_ci_script(module_name, filename):
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "ci" / filename
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load CI helper script: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare_siwave_validation_package = _load_ci_script(
    "prepare_siwave_validation", "prepare_siwave_validation.py"
).prepare_siwave_validation_package
compare_siwave_resistance_export = _load_ci_script(
    "compare_siwave_resistance", "compare_siwave_resistance.py"
).compare_siwave_resistance_export



def _refresh_siwave_reference_fingerprints(generated):
    """Re-fingerprint intentionally malformed fixtures for comparator tests."""
    manifest_path = generated / "siwave_validation" / "siwave_handoff.json"
    manifest = json.loads(manifest_path.read_text())
    hashes = {
        name: hashlib.sha256((generated / name).read_bytes()).hexdigest()
        for name in manifest["reference_file_sha256"]
    }
    manifest["reference_file_sha256"] = hashes
    manifest["reference_bundle_sha256"] = hashlib.sha256(
        json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


WEIGHTS = [
    [1.0, -0.5, 0.25, 0.0],
    [-0.25, 0.75, 0.0, -1.0],
    [0.5, 0.125, -0.75, 0.25],
    [0.0, -0.5, 1.0, -0.25],
]


def _write_fixture(root):
    import numpy as np

    design = encode_fixed_weight_matrix(np.asarray(WEIGHTS, dtype=np.float64))
    routes = build_resistor_routes(design)
    buses = build_bus_routes(routes)
    bus_network = build_bus_resistance_network(buses)
    topology = build_copper_electrical_topology(design)
    root.mkdir(parents=True, exist_ok=True)
    (root / "crossbar.kicad_pcb").write_text("(kicad_pcb fixture)\n", encoding="utf-8")
    (root / "geometry_report.json").write_text(json.dumps({
        "physical_trace_count": len(routes["routes"]),
        "matrix_shape": [4, 4],
    }), encoding="utf-8")
    (root / "resistor_routes.json").write_text(json.dumps(routes), encoding="utf-8")
    (root / "bus_routes.json").write_text(json.dumps(buses), encoding="utf-8")
    (root / "electrical_topology.json").write_text(json.dumps(topology), encoding="utf-8")
    (root / "bus_resistance_network.json").write_text(json.dumps(bus_network), encoding="utf-8")
    (root / "kicad_board_report.json").write_text(json.dumps({
        "schema": "n2s.kicad-copper-board/v1",
        "electrical_net_ties": False,
        "board_size_mm": [100.0, 100.0],
        "board_thickness_mm": 1.6,
        "copper_layers": ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        "net_count": 1,
        "stackup": {
            "material": "FR-4",
            "copper_thickness_um": 35.0,
            "dielectric_layers_mm": [0.2, 1.06, 0.2],
            "dielectric_total_mm": 1.46,
        },
    }), encoding="utf-8")
    return routes, topology, bus_network


def test_prepare_siwave_package_maps_all_weight_paths_and_terminals(tmp_path):
    generated = tmp_path / "generated"
    routes, _, bus_network = _write_fixture(generated)
    output = prepare_siwave_validation_package(generated)

    with (output / "copper_routes.csv").open(newline="") as stream:
        route_rows = list(csv.DictReader(stream))
    with (output / "terminal_coordinates.csv").open(newline="") as stream:
        terminal_rows = list(csv.DictReader(stream))
    manifest = json.loads((output / "siwave_handoff.json").read_text())

    assert len(route_rows) == len(routes["routes"]) == 32
    assert len(terminal_rows) == 64
    assert len({row["pad_id"] for row in terminal_rows}) == 64
    with (output / "expected_resistances.csv").open(newline="") as stream:
        expected_rows = list(csv.DictReader(stream))
    assert len(expected_rows) == 209
    assert sum(row["kind"] == "weight_trace" for row in expected_rows) == 32
    assert sum(row["kind"] != "weight_trace" for row in expected_rows) == 177
    assert manifest["terminal_assignment"]["logical_node_count"] == 12
    ac_plan = manifest["ac_multiport_test_plan"]
    assert ac_plan["port_order"] == [
        "VIN_0", "VIN_1", "VIN_2", "VIN_3",
        "SUM_P_0", "SUM_N_0", "SUM_P_1", "SUM_N_1",
        "SUM_P_2", "SUM_N_2", "SUM_P_3", "SUM_N_3",
    ]
    assert ac_plan["terminal_map_file"] == "terminal_coordinates.csv"
    assert len(ac_plan["import_acceptance_checks"]) >= 6
    assert ac_plan["mesh_convergence_policy"]["minimum_refinement_runs"] == 2
    assert ac_plan["mesh_convergence_policy"]["threshold_status"] == "proposed_not_yet_approved"
    assert manifest["status"] == "prepared_not_solved"
    assembled = next(group for group in manifest["dc_ir_test_plan"]["required_measurement_groups"] if group["group"] == "assembled_network")
    assert assembled["reference_status"] == "planned_not_generated"
    assert assembled["reference_artifacts"] == []
    assert "source_currents_a" in assembled["required_reference_fields"]
    assert manifest["stackup_assumptions"]["via_plating_thickness_um"] == bus_network["stackup_assumption"]["via_plating_thickness_um"] == 25.0
    assert len(manifest["reference_bundle_sha256"]) == 64
    assert set(manifest["reference_file_sha256"]) == {
        "crossbar.kicad_pcb", "geometry_report.json", "resistor_routes.json",
        "bus_routes.json", "electrical_topology.json",
        "bus_resistance_network.json", "kicad_board_report.json",
        "siwave_validation/copper_routes.csv",
        "siwave_validation/terminal_coordinates.csv",
        "siwave_validation/expected_resistances.csv",
    }
    import hashlib

    recomputed_hashes = {
        name: hashlib.sha256((generated / name).read_bytes()).hexdigest()
        for name in manifest["reference_file_sha256"]
    }
    assert recomputed_hashes == manifest["reference_file_sha256"]
    expected_bundle_digest = hashlib.sha256(
        json.dumps(
            recomputed_hashes, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    assert manifest["reference_bundle_sha256"] == expected_bundle_digest


def test_prepare_siwave_rejects_duplicate_bus_element_ids(tmp_path):
    generated = tmp_path / "generated"
    _write_fixture(generated)
    network_path = generated / "bus_resistance_network.json"
    network = json.loads(network_path.read_text())
    network["elements"].append(dict(network["elements"][0]))
    network_path.write_text(json.dumps(network))
    with pytest.raises(ValueError, match="duplicate element references"):
        prepare_siwave_validation_package(generated)


def test_prepare_siwave_rejects_missing_topology_weight_element(tmp_path):
    generated = tmp_path / "generated"
    _write_fixture(generated)
    topology_path = generated / "electrical_topology.json"
    topology = json.loads(topology_path.read_text())
    topology["elements"].pop()
    topology_path.write_text(json.dumps(topology))
    with pytest.raises(ValueError, match="does not cover every physical resistor route"):
        prepare_siwave_validation_package(generated)


def test_prepare_siwave_rejects_net_tie_board_as_primary_import(tmp_path):
    generated = tmp_path / "generated"
    _write_fixture(generated)
    report_path = generated / "kicad_board_report.json"
    report = json.loads(report_path.read_text())
    report["schema"] = "n2s.kicad-copper-board/v2"
    report["electrical_net_ties"] = True
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="geometry-only"):
        prepare_siwave_validation_package(generated)


def test_compare_siwave_rejects_duplicate_route_source_ids(tmp_path):
    generated = tmp_path / "generated"
    _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    route_path = generated / "resistor_routes.json"
    routes = json.loads(route_path.read_text())
    routes["routes"].append(dict(routes["routes"][0]))
    route_path.write_text(json.dumps(routes))
    # Keep the bundle valid so the comparator reaches the duplicate-ID guard.
    _refresh_siwave_reference_fingerprints(generated)
    csv_path = tmp_path / "measurements.csv"
    csv_path.write_text("path_id,terminal_a,terminal_b,resistance_ohm\\n")
    with pytest.raises(ValueError, match="duplicate route IDs"):
        compare_siwave_resistance_export(generated, csv_path)


def test_compare_siwave_rejects_bus_and_weight_id_collision(tmp_path):
    generated = tmp_path / "generated"
    _, topology, bus = _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    network_path = generated / "bus_resistance_network.json"
    network = json.loads(network_path.read_text())
    network["elements"][0]["reference"] = topology["elements"][0]["route_id"]
    network_path.write_text(json.dumps(network))
    # Keep the bundle valid so the comparator reaches the cross-category guard.
    _refresh_siwave_reference_fingerprints(generated)
    csv_path = tmp_path / "measurements.csv"
    csv_path.write_text("path_id,terminal_a,terminal_b,resistance_ohm\\n")
    with pytest.raises(ValueError, match="identifiers collide"):
        compare_siwave_resistance_export(generated, csv_path)


def test_compare_siwave_export_accepts_matching_dc_resistances(tmp_path):
    generated = tmp_path / "generated"
    _, topology, bus = _write_fixture(generated)
    handoff_dir = generated / "siwave_validation"
    prepare_siwave_validation_package(generated)
    rows = []
    route_lookup = {
        route["route_id"]: route for route in json.loads(
            (generated / "resistor_routes.json").read_text()
        )["routes"]
    }
    for element in topology["elements"]:
        route = route_lookup[element["route_id"]]
        rows.append({
            "path_id": element["route_id"],
            "terminal_a": route["terminals"][0]["pad_id"],
            "terminal_b": route["terminals"][1]["pad_id"],
            "resistance_ohm": element["resistance_ohm"],
        })
    for element in bus["elements"]:
        rows.append({
            "path_id": element["reference"],
            "terminal_a": element["node_a"],
            "terminal_b": element["node_b"],
            "resistance_ohm": element["resistance_ohm"],
        })
    csv_path = tmp_path / "siwave.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "path_id", "terminal_a", "terminal_b", "resistance_ohm"
        ])
        writer.writeheader()
        writer.writerows(rows)

    handoff = json.loads((handoff_dir / "siwave_handoff.json").read_text())
    import hashlib
    sidecar = {
        "schema": "n2s.siwave-resistance-export-provenance/v1",
        "reference_bundle_sha256": handoff.get("reference_bundle_sha256"),
        "solver": {"name": "Ansys SIwave", "version": "fixture-version"},
        "measurement": {"group": "isolated_element_resistance", "boundary_conditions": "Each element measured between its named terminals with all other branches isolated."},
        "export_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }
    Path(f"{csv_path}.provenance.json").write_text(json.dumps(sidecar))
    report = compare_siwave_resistance_export(
        generated, csv_path, require_provenance=True
    )
    assert report["status"] == "passed"
    assert report["provenance"]["status"] == "verified"
    assert report["comparison_count"] == 209
    assert report["weight_trace_count"] == 32
    assert report["bus_and_via_count"] == 177
    assert report["max_relative_error"] == pytest.approx(0.0)


compare_siwave_admittance_export = _load_ci_script(
    "compare_siwave_resistance", "compare_siwave_resistance.py"
).compare_siwave_admittance_export


def _write_admittance_reference(generated):
    import numpy as np

    reference_dir = generated / "boundary_admittance"
    reference_dir.mkdir(parents=True, exist_ok=True)
    ports = [
        "VIN_0", "VIN_1", "VIN_2", "VIN_3",
        "SUM_P_0", "SUM_N_0", "SUM_P_1", "SUM_N_1",
        "SUM_P_2", "SUM_N_2", "SUM_P_3", "SUM_N_3",
    ]
    frequency = [10.0, 100.0]
    matrix = np.zeros((2, 12, 12), dtype=np.complex128)
    for k in range(2):
        for i in range(12):
            matrix[k, i, i] = 2.0 + k + i * 0.01
        for i in range(12):
            for j in range(i + 1, 12):
                matrix[k, i, j] = matrix[k, j, i] = -0.01 * (i + j + 1)
    encoded = [
        [[{"real": float(x.real), "imag": float(x.imag)} for x in row] for row in mat]
        for mat in matrix
    ]
    (reference_dir / "pcb_boundary_admittance_report.json").write_text(json.dumps({
        "schema": "n2s.pcb-boundary-admittance-results/v1",
        "ports": ports, "frequency_hz": frequency,
        "admittance_siemens": encoded,
    }), encoding="utf-8")
    handoff_path = generated / "siwave_validation" / "siwave_handoff.json"
    handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
    return {
        "schema": "n2s.siwave-admittance-export/v1",
        "reference_bundle_sha256": handoff["reference_bundle_sha256"],
        "ports": ports, "frequency_hz": frequency,
        "admittance_siemens": encoded,
        "solver": {"name": "Ansys SIwave", "version": "fixture-1.0"},
        "extraction": {
            "reference_ground": "common_node_0",
            "excitation": "one_hot_1v_ac",
            "termination": "all_other_ports_held_at_0v_ac",
            "stackup_confirmed": True,
            "mesh_converged": True,
            "mesh_convergence": {
                "refinement_runs": 2,
                "metric": "maximum_elementwise_relative_change_in_12_port_admittance",
                "maximum_relative_change": 0.005,
                "approved_relative_threshold": 0.01,
                "maximum_absolute_change_siemens": 2e-8,
                "approved_absolute_threshold_siemens": 1e-7,
            },
        },
    }, matrix


def _write_admittance_export(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    export_bytes = path.read_bytes()
    sidecar = {
        "schema": "n2s.siwave-admittance-export-provenance/v1",
        "reference_bundle_sha256": payload["reference_bundle_sha256"],
        "solver": payload["solver"],
        "export_sha256": hashlib.sha256(export_bytes).hexdigest(),
    }
    Path(f"{path}.provenance.json").write_text(json.dumps(sidecar), encoding="utf-8")



def test_siwave_admittance_cli_has_working_help():
    import subprocess
    import sys

    script = (
        Path(__file__).resolve().parents[1]
        / "scripts" / "ci" / "compare_siwave_admittance.py"
    )
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "--siwave-json" in result.stdout
    assert "--absolute-tolerance-siemens" in result.stdout

def test_compare_siwave_admittance_accepts_matching_12_port_matrix(tmp_path):
    generated = tmp_path / "generated"
    _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    payload, _ = _write_admittance_reference(generated)
    export_path = tmp_path / "siwave_y.json"
    _write_admittance_export(export_path, payload)

    report = compare_siwave_admittance_export(generated, export_path)
    assert report["status"] == "passed"
    assert report["provenance_status"] == "verified"
    assert report["failed_entry_count"] == 0
    assert report["matrix_shape"] == [2, 12, 12]




def test_compare_siwave_admittance_rejects_changed_reference_after_handoff(tmp_path):
    generated = tmp_path / "generated"
    _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    payload, _ = _write_admittance_reference(generated)
    export_path = tmp_path / "siwave_y.json"
    _write_admittance_export(export_path, payload)

    # Tamper with the board after handoff and sidecar generation.  Repeating
    # the old bundle hash in both export files must not hide changed geometry.
    (generated / "crossbar.kicad_pcb").write_text(
        "(kicad_pcb changed after handoff)\n", encoding="utf-8"
    )
    with pytest.raises(
        ValueError, match="fingerprint mismatch: crossbar.kicad_pcb"
    ):
        compare_siwave_admittance_export(generated, export_path)

def test_compare_siwave_admittance_rejects_port_order_mismatch(tmp_path):
    generated = tmp_path / "generated"
    _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    payload, _ = _write_admittance_reference(generated)
    payload["ports"] = list(reversed(payload["ports"]))
    export_path = tmp_path / "siwave_y.json"
    _write_admittance_export(export_path, payload)
    with pytest.raises(ValueError, match="port ordering"):
        compare_siwave_admittance_export(generated, export_path)


def test_compare_siwave_admittance_rejects_frequency_grid_mismatch(tmp_path):
    generated = tmp_path / "generated"
    _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    payload, _ = _write_admittance_reference(generated)
    payload["frequency_hz"][1] = 101.0
    export_path = tmp_path / "siwave_y.json"
    _write_admittance_export(export_path, payload)
    with pytest.raises(ValueError, match="frequency grid"):
        compare_siwave_admittance_export(generated, export_path)


def test_compare_siwave_admittance_rejects_reference_bundle_mismatch(tmp_path):
    generated = tmp_path / "generated"
    _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    payload, _ = _write_admittance_reference(generated)
    payload["reference_bundle_sha256"] = "b" * 64
    export_path = tmp_path / "siwave_y.json"
    _write_admittance_export(export_path, payload)
    with pytest.raises(ValueError, match="reference bundle"):
        compare_siwave_admittance_export(generated, export_path)


def test_compare_siwave_admittance_rejects_unconfirmed_mesh(tmp_path):
    generated = tmp_path / "generated"
    _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    payload, _ = _write_admittance_reference(generated)
    payload["extraction"]["mesh_converged"] = False
    export_path = tmp_path / "siwave_y.json"
    _write_admittance_export(export_path, payload)
    with pytest.raises(ValueError, match="mesh-convergence"):
        compare_siwave_admittance_export(generated, export_path)





def test_compare_siwave_admittance_rejects_boolean_only_mesh_convergence(tmp_path):
    generated = tmp_path / "generated"
    _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    payload, _ = _write_admittance_reference(generated)
    del payload["extraction"]["mesh_convergence"]
    export_path = tmp_path / "siwave_y.json"
    _write_admittance_export(export_path, payload)
    with pytest.raises(ValueError, match="mesh_convergence evidence"):
        compare_siwave_admittance_export(generated, export_path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("refinement_runs", 1, "at least two refinement runs"),
        ("refinement_runs", True, "at least two refinement runs"),
        ("maximum_relative_change", 0.02, "relative mesh-convergence change exceeds"),
        ("maximum_absolute_change_siemens", 2e-7, "absolute mesh-convergence change exceeds"),
        ("approved_relative_threshold", float("nan"), "must be finite numeric data"),
        ("approved_absolute_threshold_siemens", 0.0, "thresholds must be positive"),
    ],
)
def test_compare_siwave_admittance_rejects_invalid_mesh_convergence(
    tmp_path, field, value, message
):
    generated = tmp_path / "generated"
    _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    payload, _ = _write_admittance_reference(generated)
    payload["extraction"]["mesh_convergence"][field] = value
    export_path = tmp_path / "siwave_y.json"
    _write_admittance_export(export_path, payload)
    with pytest.raises(ValueError, match=message):
        compare_siwave_admittance_export(generated, export_path)


def test_compare_siwave_admittance_rejects_tampered_export(tmp_path):
    generated = tmp_path / "generated"
    _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    payload, _ = _write_admittance_reference(generated)
    export_path = tmp_path / "siwave_y.json"
    _write_admittance_export(export_path, payload)
    export_path.write_text(export_path.read_text() + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="digest"):
        compare_siwave_admittance_export(generated, export_path)


def test_compare_siwave_admittance_reports_material_matrix_mismatch(tmp_path):
    generated = tmp_path / "generated"
    _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    payload, reference_matrix = _write_admittance_reference(generated)
    payload["admittance_siemens"][1][0][1]["real"] = -0.40
    export_path = tmp_path / "siwave_y.json"
    _write_admittance_export(export_path, payload)

    report = compare_siwave_admittance_export(
        generated, export_path,
        absolute_tolerance_siemens=1e-8,
        relative_tolerance=1e-4,
    )
    assert report["status"] == "failed"
    assert report["failed_entry_count"] == 1
    assert report["maximum_absolute_error_siemens"] == pytest.approx(0.38)


def test_compare_siwave_admittance_rejects_missing_provenance(tmp_path):
    generated = tmp_path / "generated"
    _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    payload, _ = _write_admittance_reference(generated)
    export_path = tmp_path / "siwave_y.json"
    export_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="sidecar is required"):
        compare_siwave_admittance_export(generated, export_path)


def test_compare_siwave_admittance_rejects_missing_extraction_field(tmp_path):
    generated = tmp_path / "generated"
    _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    payload, _ = _write_admittance_reference(generated)
    del payload["extraction"]["reference_ground"]
    export_path = tmp_path / "siwave_y.json"
    _write_admittance_export(export_path, payload)

    with pytest.raises(ValueError, match="reference_ground"):
        compare_siwave_admittance_export(generated, export_path)


def test_compare_siwave_export_rejects_duplicate_csv_headers(tmp_path):
    generated = tmp_path / "generated"
    _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    csv_path = tmp_path / "duplicate_headers.csv"
    csv_path.write_text("path_id,terminal_a,terminal_b,resistance_ohm,path_id\n")
    with pytest.raises(ValueError, match="duplicate column names"):
        compare_siwave_resistance_export(generated, csv_path)


def test_compare_siwave_export_rejects_nonfinite_reference_resistance(tmp_path):
    generated = tmp_path / "generated"
    _, topology, bus = _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    topology_path = generated / "electrical_topology.json"
    topology_data = json.loads(topology_path.read_text())
    topology_data["elements"][0]["resistance_ohm"] = float("nan")
    topology_path.write_text(json.dumps(topology_data))
    _refresh_siwave_reference_fingerprints(generated)

    routes = json.loads((generated / "resistor_routes.json").read_text())["routes"]
    route_lookup = {route["route_id"]: route for route in routes}
    rows = []
    for element in topology["elements"]:
        route = route_lookup[element["route_id"]]
        rows.append({
            "path_id": element["route_id"],
            "terminal_a": route["terminals"][0]["pad_id"],
            "terminal_b": route["terminals"][1]["pad_id"],
            "resistance_ohm": element["resistance_ohm"],
        })
    for element in bus["elements"]:
        rows.append({
            "path_id": element["reference"],
            "terminal_a": element["node_a"],
            "terminal_b": element["node_b"],
            "resistance_ohm": element["resistance_ohm"],
        })
    csv_path = tmp_path / "measurements.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "path_id", "terminal_a", "terminal_b", "resistance_ohm"
        ])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="finite and positive"):
        compare_siwave_resistance_export(generated, csv_path)


def test_compare_siwave_export_rejects_nonfinite_reference_temperature(tmp_path):
    generated = tmp_path / "generated"
    _, topology, bus = _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    network_path = generated / "bus_resistance_network.json"
    network_data = json.loads(network_path.read_text())
    network_data["stackup_assumption"]["temperature_c"] = float("nan")
    network_path.write_text(json.dumps(network_data))
    _refresh_siwave_reference_fingerprints(generated)

    routes = json.loads((generated / "resistor_routes.json").read_text())["routes"]
    route_lookup = {route["route_id"]: route for route in routes}
    rows = []
    for element in topology["elements"]:
        route = route_lookup[element["route_id"]]
        rows.append({
            "path_id": element["route_id"],
            "terminal_a": route["terminals"][0]["pad_id"],
            "terminal_b": route["terminals"][1]["pad_id"],
            "resistance_ohm": element["resistance_ohm"],
        })
    for element in bus["elements"]:
        rows.append({
            "path_id": element["reference"],
            "terminal_a": element["node_a"],
            "terminal_b": element["node_b"],
            "resistance_ohm": element["resistance_ohm"],
        })
    csv_path = tmp_path / "measurements.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "path_id", "terminal_a", "terminal_b", "resistance_ohm"
        ])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="Reference stackup temperature"):
        compare_siwave_resistance_export(generated, csv_path)


def test_compare_siwave_export_rejects_wrong_terminal_mapping(tmp_path):
    generated = tmp_path / "generated"
    _, topology, bus = _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    route_lookup = {
        route["route_id"]: route for route in json.loads(
            (generated / "resistor_routes.json").read_text()
        )["routes"]
    }
    rows = []
    for element in topology["elements"]:
        route = route_lookup[element["route_id"]]
        terminal_a = route["terminals"][0]["pad_id"]
        terminal_b = route["terminals"][1]["pad_id"]
        if not rows:
            terminal_a = "WRONG"
        rows.append({
            "path_id": element["route_id"],
            "terminal_a": terminal_a,
            "terminal_b": terminal_b,
            "resistance_ohm": element["resistance_ohm"],
        })
    for element in bus["elements"]:
        rows.append({
            "path_id": element["reference"],
            "terminal_a": element["node_a"],
            "terminal_b": element["node_b"],
            "resistance_ohm": element["resistance_ohm"],
        })
    csv_path = tmp_path / "bad.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "path_id", "terminal_a", "terminal_b", "resistance_ohm"
        ])
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="Terminal mismatch"):
        compare_siwave_resistance_export(generated, csv_path)


def test_compare_siwave_export_rejects_missing_and_duplicate_rows(tmp_path):
    generated = tmp_path / "generated"
    _, topology, _ = _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    element = topology["elements"][0]
    route = json.loads((generated / "resistor_routes.json").read_text())["routes"][0]
    row = (
        f"{element['route_id']},{route['terminals'][0]['pad_id']},"
        f"{route['terminals'][1]['pad_id']},{element['resistance_ohm']}\n"
    )
    missing = tmp_path / "missing.csv"
    missing.write_text("path_id,terminal_a,terminal_b,resistance_ohm\n" + row)
    with pytest.raises(ValueError, match="omits"):
        compare_siwave_resistance_export(generated, missing)
    duplicate = tmp_path / "duplicate.csv"
    duplicate.write_text("path_id,terminal_a,terminal_b,resistance_ohm\n" + row + row)
    with pytest.raises(ValueError, match="duplicate"):
        compare_siwave_resistance_export(generated, duplicate)


def test_compare_siwave_export_requires_matching_provenance_in_strict_mode(tmp_path):
    generated = tmp_path / "generated"
    _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text("path_id,terminal_a,terminal_b,resistance_ohm\n")
    with pytest.raises(ValueError, match="sidecar is required"):
        compare_siwave_resistance_export(
            generated, csv_path, require_provenance=True
        )

    sidecar = {
        "schema": "n2s.siwave-resistance-export-provenance/v1",
        "reference_bundle_sha256": "b" * 64,
        "solver": {"name": "Ansys SIwave", "version": "fixture-version"},
        "measurement": {"group": "isolated_element_resistance", "boundary_conditions": "Each element measured between its named terminals with all other branches isolated."},
        "export_sha256": __import__("hashlib").sha256(csv_path.read_bytes()).hexdigest(),
    }
    Path(f"{csv_path}.provenance.json").write_text(json.dumps(sidecar))
    with pytest.raises(ValueError, match="current reference bundle"):
        compare_siwave_resistance_export(
            generated, csv_path, require_provenance=True
        )


def test_compare_siwave_export_rejects_tampered_csv_provenance(tmp_path):
    generated = tmp_path / "generated"
    _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    handoff = json.loads(
        (generated / "siwave_validation" / "siwave_handoff.json").read_text()
    )
    csv_path = tmp_path / "siwave.csv"
    csv_path.write_text(
        "path_id,terminal_a,terminal_b,resistance_ohm\n"
    )
    import hashlib
    sidecar = {
        "schema": "n2s.siwave-resistance-export-provenance/v1",
        "reference_bundle_sha256": handoff["reference_bundle_sha256"],
        "solver": {"name": "Ansys SIwave", "version": "fixture-version"},
        "measurement": {"group": "isolated_element_resistance", "boundary_conditions": "Each element measured between its named terminals with all other branches isolated."},
        "export_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }
    Path(f"{csv_path}.provenance.json").write_text(json.dumps(sidecar))
    csv_path.write_text(csv_path.read_text() + "# modified after export\n")
    with pytest.raises(ValueError, match="CSV digest"):
        compare_siwave_resistance_export(
            generated, csv_path, require_provenance=True
        )


def test_compare_siwave_export_rejects_incomplete_solver_provenance(tmp_path):
    generated = tmp_path / "generated"
    _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    handoff = json.loads(
        (generated / "siwave_validation" / "siwave_handoff.json").read_text()
    )
    csv_path = tmp_path / "siwave.csv"
    csv_path.write_text(
        "path_id,terminal_a,terminal_b,resistance_ohm\n"
    )
    import hashlib
    sidecar = {
        "schema": "n2s.siwave-resistance-export-provenance/v1",
        "reference_bundle_sha256": handoff["reference_bundle_sha256"],
        "solver": {"name": "Ansys SIwave", "version": ""},
        "measurement": {"group": "isolated_element_resistance", "boundary_conditions": "Each element measured between its named terminals with all other branches isolated."},
        "export_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }
    Path(f"{csv_path}.provenance.json").write_text(json.dumps(sidecar))
    with pytest.raises(ValueError, match="solver version"):
        compare_siwave_resistance_export(
            generated, csv_path, require_provenance=True
        )


def test_compare_siwave_export_rejects_changed_reference_file_after_handoff(tmp_path):
    generated = tmp_path / "generated"
    _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    handoff_dir = generated / "siwave_validation"
    handoff = json.loads((handoff_dir / "siwave_handoff.json").read_text())
    csv_path = tmp_path / "siwave.csv"
    csv_path.write_text(
        "path_id,terminal_a,terminal_b,resistance_ohm\n"
    )
    import hashlib
    sidecar = {
        "schema": "n2s.siwave-resistance-export-provenance/v1",
        "reference_bundle_sha256": handoff["reference_bundle_sha256"],
        "solver": {"name": "Ansys SIwave", "version": "fixture-version"},
        "measurement": {"group": "isolated_element_resistance", "boundary_conditions": "Each element measured between its named terminals with all other branches isolated."},
        "export_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }
    Path(f"{csv_path}.provenance.json").write_text(json.dumps(sidecar))
    # A stale manifest and a sidecar that agree with one another are not
    # sufficient if the actual source geometry/model file has since changed.
    (generated / "crossbar.kicad_pcb").write_text("(kicad_pcb changed)\n")
    with pytest.raises(ValueError, match="fingerprint mismatch: crossbar.kicad_pcb"):
        compare_siwave_resistance_export(
            generated, csv_path, require_provenance=True
        )


def test_compare_siwave_export_rejects_inconsistent_bundle_fingerprint(tmp_path):
    generated = tmp_path / "generated"
    _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    handoff_dir = generated / "siwave_validation"
    handoff_path = handoff_dir / "siwave_handoff.json"
    handoff = json.loads(handoff_path.read_text())
    handoff["reference_bundle_sha256"] = "0" * 64
    handoff_path.write_text(json.dumps(handoff))
    csv_path = tmp_path / "siwave.csv"
    csv_path.write_text(
        "path_id,terminal_a,terminal_b,resistance_ohm\n"
    )
    with pytest.raises(ValueError, match="bundle fingerprint is inconsistent"):
        compare_siwave_resistance_export(generated, csv_path)


@pytest.mark.parametrize(
    ("measurement", "message"),
    [
        (None, "measurement group and boundary conditions"),
        (
            {"group": "assembled_network", "boundary_conditions": "All 12 nodes retained."},
            "only isolated_element_resistance",
        ),
        (
            {"group": "isolated_element_resistance", "boundary_conditions": ""},
            "boundary conditions",
        ),
    ],
)
def test_compare_siwave_export_rejects_invalid_measurement_provenance(
    tmp_path, measurement, message
):
    generated = tmp_path / "generated"
    _write_fixture(generated)
    prepare_siwave_validation_package(generated)
    handoff = json.loads(
        (generated / "siwave_validation" / "siwave_handoff.json").read_text()
    )
    csv_path = tmp_path / "siwave.csv"
    csv_path.write_text("path_id,terminal_a,terminal_b,resistance_ohm\\n")
    sidecar = {
        "schema": "n2s.siwave-resistance-export-provenance/v1",
        "reference_bundle_sha256": handoff["reference_bundle_sha256"],
        "solver": {"name": "Ansys SIwave", "version": "fixture-version"},
        "measurement": measurement,
        "export_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }
    Path(f"{csv_path}.provenance.json").write_text(json.dumps(sidecar))
    with pytest.raises(ValueError, match=message):
        compare_siwave_resistance_export(
            generated, csv_path, require_provenance=True
        )
