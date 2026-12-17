from pathlib import Path
import math

import numpy as np
import pytest

from n2s.backend.pcb_copper import encode_fixed_weight_matrix
from n2s.backend.pcb_route import build_resistor_routes
from n2s.backend.pcb_bus import build_bus_routes
from n2s.backend.pcb_network import build_bus_resistance_network


@pytest.fixture
def bus_report():
    weights = np.array([
        [1.0, -0.5, 0.25, 0.0],
        [-0.25, 0.75, 0.0, -1.0],
        [0.5, 0.125, -0.75, 0.25],
        [0.0, -0.5, 1.0, -0.25],
    ], dtype=np.float64)
    return build_bus_routes(build_resistor_routes(encode_fixed_weight_matrix(weights)))


def test_bus_network_splits_shared_trunks_at_branch_junctions(bus_report):
    network = build_bus_resistance_network(bus_report)
    assert network["schema"] == "n2s.pcb-copper-bus-resistance-network/v1"
    assert network["bus_trace_element_count"] == 113
    assert network["via_element_count"] == 64
    assert network["element_count"] == 177
    assert network["validation"]["shared_trunks_split_at_every_branch_junction"]
    assert network["validation"]["shared_trunks_not_duplicated_per_branch"]
    trunk_elements = [item for item in network["elements"] if item.get("role") == "trunk"]
    assert len(trunk_elements) == 49
    assert all(item["length_mm"] > 0 and item["resistance_ohm"] > 0 for item in trunk_elements)


def test_bus_network_models_partial_via_barrels_to_target_layer(bus_report):
    network = build_bus_resistance_network(bus_report)
    by_layer = {}
    for element in network["elements"]:
        if element["kind"] == "via_barrel_segment":
            by_layer.setdefault(element["to_layer"], []).append(element)
    assert set(by_layer) == {"B.Cu", "In1.Cu", "In2.Cu"}
    lengths = {layer: items[0]["barrel_length_mm"] for layer, items in by_layer.items()}
    assert lengths["In1.Cu"] < lengths["In2.Cu"] < lengths["B.Cu"]
    assert all(math.isfinite(item["resistance_ohm"]) for items in by_layer.values() for item in items)


def test_bus_network_rejects_unsupported_route_report():
    with pytest.raises(ValueError, match="Unsupported bus route"):
        build_bus_resistance_network({"schema": "wrong"})


def test_bus_network_rejects_diagonal_trunk(bus_report):
    malformed = {**bus_report, "segments": [dict(item) for item in bus_report["segments"]]}
    trunk = next(item for item in malformed["segments"] if item["role"] == "trunk")
    trunk["end_mm"] = [trunk["end_mm"][0] + 1.0, trunk["end_mm"][1] + 1.0]
    with pytest.raises(ValueError, match="nonzero axis-aligned"):
        build_bus_resistance_network(malformed)


def test_bus_network_rejects_branch_on_different_layer(bus_report):
    malformed = {**bus_report, "segments": [dict(item) for item in bus_report["segments"]]}
    branch = next(item for item in malformed["segments"] if item["role"] == "branch")
    branch["layer"] = "In1.Cu" if branch["layer"] != "In1.Cu" else "B.Cu"
    with pytest.raises(ValueError, match="not on its trunk layer|target layer does not match"):
        build_bus_resistance_network(malformed)


def test_bus_network_rejects_branch_with_wrong_orientation(bus_report):
    malformed = {**bus_report, "segments": [dict(item) for item in bus_report["segments"]]}
    branch = next(item for item in malformed["segments"] if item["role"] == "branch")
    trunk = next(item for item in malformed["segments"] if item["role"] == "trunk")
    tx1, ty1 = trunk["start_mm"]
    tx2, ty2 = trunk["end_mm"]
    trunk_vertical = abs(tx1 - tx2) <= 1e-9
    bx, by = branch["start_mm"]
    if trunk_vertical:
        branch["end_mm"] = [bx, by + 0.5]
    else:
        branch["end_mm"] = [bx + 0.5, by]
    with pytest.raises(ValueError, match="perpendicularly"):
        build_bus_resistance_network(malformed)


@pytest.mark.parametrize("mutation", ["offset", "layer", "duplicate_pad"])
def test_bus_network_rejects_via_not_matching_endpoint_branch(bus_report, mutation):
    malformed = {
        **bus_report,
        "segments": [dict(item) for item in bus_report["segments"]],
        "vias": [dict(item) for item in bus_report["vias"]],
    }
    via = malformed["vias"][0]
    if mutation == "offset":
        via["center_mm"] = [via["center_mm"][0] + 0.25, via["center_mm"][1]]
    elif mutation == "layer":
        via["target_bus_layer"] = "In1.Cu" if via["target_bus_layer"] != "In1.Cu" else "B.Cu"
    else:
        malformed["vias"][1]["pad_id"] = via["pad_id"]
    with pytest.raises(ValueError, match="Via|pad identifiers"):
        build_bus_resistance_network(malformed)



def test_bus_network_rejects_invalid_stackup(bus_report):
    with pytest.raises(ValueError, match="stackup"):
        build_bus_resistance_network(bus_report, board_thickness_mm=0.5)


@pytest.mark.parametrize("drill_mm", [0.0, -0.3, float("nan"), float("inf")])
def test_bus_network_rejects_invalid_via_drill_geometry(bus_report, drill_mm):
    malformed = {
        **bus_report,
        "vias": [dict(via) for via in bus_report["vias"]],
    }
    malformed["vias"][0]["drill_mm"] = drill_mm
    with pytest.raises(ValueError, match=r"finished[_ ]hole[_ ]diameter"):
        build_bus_resistance_network(malformed)


def test_bus_aware_spice_connects_matrix_pads_to_physical_bus_network():
    from n2s.backend.pcb_network import generate_bus_aware_spice_deck

    weights = np.array([
        [1.0, -0.5, 0.25, 0.0],
        [-0.25, 0.75, 0.0, -1.0],
        [0.5, 0.125, -0.75, 0.25],
        [0.0, -0.5, 1.0, -0.25],
    ], dtype=np.float64)
    design = encode_fixed_weight_matrix(weights)
    routes = build_resistor_routes(design)
    buses = build_bus_routes(routes)
    network = build_bus_resistance_network(buses)
    deck, report = generate_bus_aware_spice_deck(
        design, network, routes, [0.5, -0.25, 0.75, 1.0]
    )

    assert report["schema"] == "n2s.pcb-bus-aware-spice/v1"
    assert report["matrix_resistor_count"] == 32
    assert report["bus_trace_resistor_count"] == 113
    assert report["via_barrel_resistor_count"] == 64
    assert report["total_resistor_count"] == 209
    assert report["input_source_count"] == 4
    assert report["output_virtual_ground_clamp_count"] == 8
    assert report["input_and_output_sources_connected_at_bus_trunks"]
    assert report["all_matrix_endpoint_pads_connected_through_vias"]
    assert "R_P_0_0 N_PAD_R0_C0_P_IN N_PAD_R0_C0_P_OUT" in deck
    assert "R_N_3_3 N_PAD_R3_C3_N_IN N_PAD_R3_C3_N_OUT" in deck
    assert "V_IN_0 " in deck and "V_SUM_P_0 " in deck
    assert "RBUS_" in deck and "RVIA_" in deck
    assert sum(line.startswith("B_OUT_") for line in deck.splitlines()) == 4
    assert "in_0" not in deck
    assert "sum_p_0" not in deck
    assert "\n" in deck
    assert "\\n" not in deck


def test_bus_aware_spice_rejects_missing_endpoint_via(bus_report):
    from n2s.backend.pcb_network import generate_bus_aware_spice_deck

    weights = np.array([
        [1.0, -0.5, 0.25, 0.0],
        [-0.25, 0.75, 0.0, -1.0],
        [0.5, 0.125, -0.75, 0.25],
        [0.0, -0.5, 1.0, -0.25],
    ], dtype=np.float64)
    design = encode_fixed_weight_matrix(weights)
    routes = build_resistor_routes(design)
    network = build_bus_resistance_network(bus_report)
    network["elements"] = [
        item for item in network["elements"]
        if not (item["kind"] == "via_barrel_segment" and item["node_a"] == "PAD:R0_C0_P_IN")
    ]
    with pytest.raises(ValueError, match="every matrix endpoint pad"):
        generate_bus_aware_spice_deck(design, network, routes, [0.0] * 4)



def test_bus_aware_spice_rejects_duplicate_endpoint_via(bus_report):
    from n2s.backend.pcb_network import generate_bus_aware_spice_deck

    weights = np.array([
        [1.0, -0.5, 0.25, 0.0],
        [-0.25, 0.75, 0.0, -1.0],
        [0.5, 0.125, -0.75, 0.25],
        [0.0, -0.5, 1.0, -0.25],
    ], dtype=np.float64)
    design = encode_fixed_weight_matrix(weights)
    routes = build_resistor_routes(design)
    network = build_bus_resistance_network(bus_report)
    via = next(item for item in network["elements"] if item["kind"] == "via_barrel_segment")
    network["elements"].append(dict(via))

    with pytest.raises(ValueError, match="every matrix endpoint pad exactly once"):
        generate_bus_aware_spice_deck(design, network, routes, [0.0] * 4)


def test_combined_bus_finite_gain_frontend_deck_connects_real_bus_nodes():
    from n2s.backend.pcb_network import (
        build_bus_resistance_network,
        generate_bus_aware_finite_gain_frontend_spice_deck,
    )

    weights = np.array([
        [1.0, -0.5, 0.25, 0.0],
        [-0.25, 0.75, 0.0, -1.0],
        [0.5, 0.125, -0.75, 0.25],
        [0.0, -0.5, 1.0, -0.25],
    ], dtype=np.float64)
    design = encode_fixed_weight_matrix(weights)
    routes = build_resistor_routes(design)
    buses = build_bus_routes(routes)
    network = build_bus_resistance_network(buses)
    deck, report = generate_bus_aware_finite_gain_frontend_spice_deck(
        design, network, routes, [0.5, -0.25, 0.75, 1.0]
    )

    assert report["schema"] == "n2s.pcb-bus-finite-gain-frontend/v1"
    assert report["matrix_resistor_count"] == 32
    assert report["bus_trace_resistor_count"] == 113
    assert report["via_barrel_resistor_count"] == 64
    assert report["bus_network_resistor_count"] == 177
    assert report["input_driver_resistor_count"] == 4
    assert report["tia_channel_count"] == 8
    assert report["output_nodes"] == [f"out_diff_{row}" for row in range(4)]
    assert "R_DRV_0 src_0 " in deck
    assert "G_AMP_P_0 " in deck and "G_AMP_N_3 " in deck
    assert "R_FB_P_0 " in deck and "R_FB_N_3 " in deck
    assert "B_DIFF_0 out_diff_0 0" in deck
    assert "V_SUM_P_" not in deck and "V_SUM_N_" not in deck
    assert sum(line.startswith("B_DIFF_") for line in deck.splitlines()) == 4
    assert "\\n" not in deck


@pytest.mark.parametrize(
    ("field", "low", "high"),
    [
        ("copper_thickness_um", 25.0, 50.0),
        ("via_plating_thickness_um", 15.0, 35.0),
    ],
)
def test_bus_network_resistance_decreases_with_copper_cross_section(bus_report, field, low, high):
    low_network = build_bus_resistance_network(bus_report, **{field: low})
    high_network = build_bus_resistance_network(bus_report, **{field: high})
    if field == "copper_thickness_um":
        low_total = sum(e["resistance_ohm"] for e in low_network["elements"] if e["kind"] == "bus_trace")
        high_total = sum(e["resistance_ohm"] for e in high_network["elements"] if e["kind"] == "bus_trace")
    else:
        low_total = sum(e["resistance_ohm"] for e in low_network["elements"] if e["kind"] == "via_barrel_segment")
        high_total = sum(e["resistance_ohm"] for e in high_network["elements"] if e["kind"] == "via_barrel_segment")
    assert high_total < low_total


def test_bus_network_resistance_increases_with_temperature(bus_report):
    cold = build_bus_resistance_network(bus_report, temperature_c=0.0)
    hot = build_bus_resistance_network(bus_report, temperature_c=60.0)
    cold_total = sum(e["resistance_ohm"] for e in cold["elements"])
    hot_total = sum(e["resistance_ohm"] for e in hot["elements"])
    assert hot_total > cold_total


def test_bus_network_partial_via_length_tracks_board_thickness(bus_report):
    thin = build_bus_resistance_network(bus_report, board_thickness_mm=1.2)
    thick = build_bus_resistance_network(bus_report, board_thickness_mm=2.0)
    thin_length = sum(e["barrel_length_mm"] for e in thin["elements"] if e["kind"] == "via_barrel_segment")
    thick_length = sum(e["barrel_length_mm"] for e in thick["elements"] if e["kind"] == "via_barrel_segment")
    assert thick_length > thin_length


def test_sixteen_by_sixteen_distributed_bus_deck_scales_without_board_export():
    """Generate the 16x16 bus network and SPICE deck without expensive KiCad export."""
    import numpy as np
    from n2s.backend.pcb_copper import encode_fixed_weight_matrix
    from n2s.backend.pcb_route import build_resistor_routes
    from n2s.backend.pcb_bus import build_bus_routes
    from n2s.backend.pcb_network import (
        build_bus_resistance_network,
        generate_bus_aware_spice_deck,
    )

    seed = np.asarray([
        [1.0, -0.5, 0.25, 0.0],
        [-0.25, 0.75, 0.0, -1.0],
        [0.5, 0.125, -0.75, 0.25],
        [0.0, -0.5, 1.0, -0.25],
    ], dtype=np.float64)
    weights = np.resize(seed, (16, 16))
    vector = np.resize(np.asarray([1.0, -0.5, 0.25, 0.0]), 16)

    design = encode_fixed_weight_matrix(weights)
    routes = build_resistor_routes(design)
    buses = build_bus_routes(routes)
    network = build_bus_resistance_network(buses)
    deck, report = generate_bus_aware_spice_deck(
        design, network, routes, vector.tolist()
    )

    assert report["schema"] == "n2s.pcb-bus-aware-spice/v1"
    assert report["matrix_resistor_count"] == 512
    assert report["bus_trace_resistor_count"] == network["bus_trace_element_count"]
    assert report["via_barrel_resistor_count"] == 1024
    assert report["total_resistor_count"] == 512 + network["element_count"]
    assert report["input_source_count"] == 16
    assert report["output_virtual_ground_clamp_count"] == 32
    assert report["input_and_output_sources_connected_at_bus_trunks"]
    assert report["all_matrix_endpoint_pads_connected_through_vias"]
    assert sum(line.startswith("B_OUT_") for line in deck.splitlines()) == 16
    assert sum(line.startswith("R_P_") for line in deck.splitlines()) == 256
    assert sum(line.startswith("R_N_") for line in deck.splitlines()) == 256
    assert len(deck) > 100_000


@pytest.mark.skipif(__import__("shutil").which("ngspice") is None, reason="ngspice is not installed")
def test_sixteen_by_sixteen_distributed_bus_spice_runs_and_is_finite(tmp_path):
    """Bounded 16x16 distributed-bus operating-point solve."""
    import json
    import shutil
    import subprocess
    import sys

    script = r"""
import json
import sys
from pathlib import Path
import numpy as np
from n2s.backend.pcb_copper import encode_fixed_weight_matrix, generate_matrix_spice_deck
from n2s.backend.pcb_route import build_resistor_routes
from n2s.backend.pcb_bus import build_bus_routes
from n2s.backend.pcb_network import build_bus_resistance_network, generate_bus_aware_spice_deck
from n2s.backend.spice import run_ngspice

seed = np.asarray([
    [1.0, -0.5, 0.25, 0.0],
    [-0.25, 0.75, 0.0, -1.0],
    [0.5, 0.125, -0.75, 0.25],
    [0.0, -0.5, 1.0, -0.25],
], dtype=np.float64)
weights = np.resize(seed, (16, 16))
vector = np.resize(np.asarray([1.0, -0.5, 0.25, 0.0]), 16)
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
design = encode_fixed_weight_matrix(weights)
routes = build_resistor_routes(design)
buses = build_bus_routes(routes)
network = build_bus_resistance_network(buses)
deck, report = generate_bus_aware_spice_deck(design, network, routes, vector.tolist())
deck_path = out / "matrix_with_bus_parasitics.spice"
deck_path.write_text(deck, encoding="utf-8")
simulation = run_ngspice(deck_path, out / "simulation")
if not simulation.get("all_output_voltages_parsed"):
    raise RuntimeError("Not all distributed-bus output voltages were parsed.")
nodes = simulation["output_nodes"]
values = np.asarray([simulation["output_voltages"][node] for node in nodes], dtype=np.float64)
if values.shape != (16,) or not np.all(np.isfinite(values)):
    raise AssertionError(f"Expected 16 finite output voltages; received {values!r}")
ideal_deck, _ = generate_matrix_spice_deck(design, vector)
ideal_path = out / "ideal_matrix.spice"
ideal_path.write_text(ideal_deck, encoding="utf-8")
ideal = run_ngspice(ideal_path, out / "ideal")
ideal_values = np.asarray([ideal["output_voltages"][node] for node in ideal["output_nodes"]], dtype=np.float64)
print(json.dumps({
    "matrix_shape": design["matrix_shape"],
    "bus_network_resistors": network["element_count"],
    "bus_trace_resistors": network["bus_trace_element_count"],
    "via_barrel_resistors": network["via_element_count"],
    "total_resistors": report["total_resistor_count"],
    "output_count": int(values.size),
    "distributed_finite": bool(np.all(np.isfinite(values))),
    "max_deviation_from_ideal_v": float(np.max(np.abs(values - ideal_values))),
    "distributed_exit_code": simulation["exit_code"],
    "ideal_exit_code": ideal["exit_code"],
}))
"""
    try:
        completed = subprocess.run(
            [sys.executable, "-c", script, str(tmp_path / "distributed16")],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("16x16 distributed-bus ngspice solve exceeded the 300-second budget.")
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    assert report["matrix_shape"] == [16, 16]
    assert report["output_count"] == 16
    assert report["distributed_finite"]
    assert report["distributed_exit_code"] == 0
    assert report["ideal_exit_code"] == 0
    assert report["total_resistors"] > 512
    assert report["max_deviation_from_ideal_v"] >= 0

def test_generate_bus_aware_multiport_admittance_decks_builds_all_boundary_basis_runs():
    from n2s.backend.pcb_network import generate_bus_aware_multiport_admittance_decks

    weights = np.array([
        [1.0, -0.5, 0.25, 0.0],
        [-0.25, 0.75, 0.0, -1.0],
        [0.5, 0.125, -0.75, 0.25],
        [0.0, -0.5, 1.0, -0.25],
    ], dtype=np.float64)
    design = encode_fixed_weight_matrix(weights)
    routes = build_resistor_routes(design)
    buses = build_bus_routes(routes)
    network = build_bus_resistance_network(buses)
    reference = generate_bus_aware_multiport_admittance_decks(
        design, network, routes
    )

    assert reference["schema"] == "n2s.pcb-boundary-admittance-decks/v1"
    assert reference["port_count"] == 12
    assert reference["basis_excitation_count"] == 12
    assert len(reference["decks"]) == 12
    assert reference["measurement_kind"] == "passive_boundary_port_admittance_matrix"
    assert reference["feedback_return_ratio_extracted"] is False
    assert reference["tia_stability_assessed"] is False
    for column, deck in enumerate(reference["decks"]):
        sources = [
            line for line in deck.splitlines()
            if line.startswith("VPORT_")
        ]
        assert len(sources) == 12
        for row, source in enumerate(sources):
            assert source.endswith(f"AC {1 if row == column else 0}")
        assert "wrdata pcb_boundary_y.dat" in deck
        assert "R_P_0_0 " in deck
        assert "R_N_3_3 " in deck
        assert "RBUS_" in deck and "RVIA_" in deck



def test_run_bus_aware_multiport_admittance_reconstructs_matrix_and_reports_reciprocity(
    tmp_path, monkeypatch
):
    import numpy as np
    from n2s.backend import pcb_boundary_admittance as pcb_multiport

    ports = ["P0", "P1"]
    reference = {
        "schema": "n2s.pcb-boundary-admittance-decks/v1",
        "ports": ports,
        "port_count": 2,
        "basis_excitation_count": 2,
        "decks": [".endc\n.end\n", ".endc\n.end\n"],
    }
    frequency = [10.0, 100.0]
    # Matrix is symmetric at both frequencies. Parser vectors are source
    # currents, so the runner must negate them into network-entering currents.
    expected = np.asarray([
        [[2.0, -0.5], [-0.5, 1.0]],
        [[3.0, -0.25], [-0.25, 1.5]],
    ], dtype=np.complex128)
    calls = []

    def fake_run(deck_path, output_dir):
        calls.append(str(deck_path))
        (Path(output_dir) / "pcb_boundary_y.dat").write_text("synthetic", encoding="utf-8")
        return {"exit_code": 0, "simulation_performed": True}

    def fake_parse(path, *, vector_names):
        column = int(Path(path).parent.name.split("_")[-1])
        return {
            "frequency_hz": frequency,
            "phasors": {
                name: (-expected[:, row, column]).tolist()
                for row, name in enumerate(vector_names)
            },
        }

    monkeypatch.setattr(pcb_multiport, "run_ngspice", fake_run)
    monkeypatch.setattr(pcb_multiport, "parse_ngspice_complex_ac_wrdata", fake_parse)
    report = pcb_multiport.run_bus_aware_multiport_admittance(reference, tmp_path)

    assert len(calls) == 2
    assert report["basis_run_count"] == 2
    assert report["simulation_performed"] is True
    assert report["reciprocity"]["within_tolerance"] is True
    assert report["reciprocity"]["absolute_error_siemens"] == pytest.approx([0.0, 0.0])
    matrix = report["admittance_siemens"]
    assert len(matrix) == 2  # one [port, port] matrix per AC frequency
    assert matrix[0] == [
        [{"real": 2.0, "imag": 0.0}, {"real": -0.5, "imag": 0.0}],
        [{"real": -0.5, "imag": 0.0}, {"real": 1.0, "imag": 0.0}],
    ]
    assert matrix[1] == [
        [{"real": 3.0, "imag": 0.0}, {"real": -0.25, "imag": 0.0}],
        [{"real": -0.25, "imag": 0.0}, {"real": 1.5, "imag": 0.0}],
    ]
    assert report["feedback_return_ratio_extracted"] is False
    assert report["tia_stability_assessed"] is False
    assert (tmp_path / "pcb_boundary_admittance_report.json").is_file()


def test_passive_boundary_report_checks_resistive_network_structure(tmp_path, monkeypatch):
    from n2s.backend import pcb_boundary_admittance as pcb_multiport

    reference = {
        "schema": "n2s.pcb-boundary-admittance-decks/v1",
        "ports": ["P0", "P1"],
        "port_count": 2,
        "basis_excitation_count": 2,
        "decks": [".endc\\n.end\\n", ".endc\\n.end\\n"],
    }
    expected = np.asarray([
        [[2.0, -0.5], [-0.5, 1.0]],
        [[3.0, -0.25], [-0.25, 1.5]],
    ], dtype=np.complex128)

    def fake_run(deck_path, output_dir):
        (Path(output_dir) / "pcb_boundary_y.dat").write_text("synthetic", encoding="utf-8")
        return {"exit_code": 0, "simulation_performed": True}

    def fake_parse(path, *, vector_names):
        column = int(Path(path).parent.name.split("_")[-1])
        return {
            "frequency_hz": [10.0, 100.0],
            "phasors": {
                name: (-expected[:, row, column]).tolist()
                for row, name in enumerate(vector_names)
            },
        }

    monkeypatch.setattr(pcb_multiport, "run_ngspice", fake_run)
    monkeypatch.setattr(pcb_multiport, "parse_ngspice_complex_ac_wrdata", fake_parse)
    report = pcb_multiport.run_bus_aware_multiport_admittance(reference, tmp_path)
    checks = report["passivity_structure"]
    assert checks["all_passed"] is True
    assert checks["real_diagonal_nonnegative"] is True
    assert checks["real_offdiagonal_nonpositive"] is True
    assert checks["imaginary_component_negligible"] is True
    assert checks["real_matrix_symmetric"] is True
    assert checks["conductance_positive_semidefinite"] is True


def test_passive_boundary_report_flags_negative_conductance_eigenvalue(tmp_path, monkeypatch):
    from n2s.backend import pcb_boundary_admittance as pcb_multiport

    reference = {
        "schema": "n2s.pcb-boundary-admittance-decks/v1",
        "ports": ["P0", "P1"],
        "port_count": 2,
        "basis_excitation_count": 2,
        "decks": [".endc\\n.end\\n", ".endc\\n.end\\n"],
    }
    # Symmetric and with non-positive off-diagonal terms, but indefinite.
    expected = np.asarray([
        [[1.0, -2.0], [-2.0, 1.0]],
        [[1.0, -2.0], [-2.0, 1.0]],
    ], dtype=np.complex128)

    def fake_run(deck_path, output_dir):
        (Path(output_dir) / "pcb_boundary_y.dat").write_text("synthetic", encoding="utf-8")
        return {"exit_code": 0, "simulation_performed": True}

    def fake_parse(path, *, vector_names):
        column = int(Path(path).parent.name.split("_")[-1])
        return {
            "frequency_hz": [10.0, 100.0],
            "phasors": {
                name: (-expected[:, row, column]).tolist()
                for row, name in enumerate(vector_names)
            },
        }

    monkeypatch.setattr(pcb_multiport, "run_ngspice", fake_run)
    monkeypatch.setattr(pcb_multiport, "parse_ngspice_complex_ac_wrdata", fake_parse)
    report = pcb_multiport.run_bus_aware_multiport_admittance(reference, tmp_path)
    assert report["passivity_structure"]["real_matrix_symmetric"] is True
    assert report["passivity_structure"]["conductance_positive_semidefinite"] is False
    assert report["passivity_structure"]["all_passed"] is False


def test_passive_boundary_report_scales_psd_tolerance_to_matrix_conditioning(tmp_path, monkeypatch):
    from n2s.backend import pcb_boundary_admittance as pcb_multiport

    reference = {
        "schema": "n2s.pcb-boundary-admittance-decks/v1",
        "ports": ["P0", "P1"],
        "port_count": 2,
        "basis_excitation_count": 2,
        "decks": [".endc\\n.end\\n", ".endc\\n.end\\n"],
    }
    # This is PSD in exact arithmetic; floating-point extraction noise creates
    # a -1e-9 S eigenvalue, small relative to the matrix's largest element.
    # Small negative eigenvalue remains within the scale-relative numerical allowance.
    expected = np.asarray([
        [[1.0, -1.0 - 5e-10], [-1.0 - 5e-10, 1.0]],
        [[1.0, -1.0 - 5e-10], [-1.0 - 5e-10, 1.0]],
    ], dtype=np.complex128)

    def fake_run(deck_path, output_dir):
        (Path(output_dir) / "pcb_boundary_y.dat").write_text("synthetic", encoding="utf-8")
        return {"exit_code": 0, "simulation_performed": True}

    def fake_parse(path, *, vector_names):
        column = int(Path(path).parent.name.split("_")[-1])
        return {
            "frequency_hz": [10.0, 100.0],
            "phasors": {
                name: (-expected[:, row, column]).tolist()
                for row, name in enumerate(vector_names)
            },
        }

    monkeypatch.setattr(pcb_multiport, "run_ngspice", fake_run)
    monkeypatch.setattr(pcb_multiport, "parse_ngspice_complex_ac_wrdata", fake_parse)
    report = pcb_multiport.run_bus_aware_multiport_admittance(reference, tmp_path)
    checks = report["passivity_structure"]
    assert checks["conductance_positive_semidefinite"] is True
    assert checks["minimum_conductance_eigenvalue_siemens"][0] == pytest.approx(-5e-10)
    assert checks["eigenvalue_tolerance_siemens"][0] >= 1e-9


def test_passive_boundary_report_rejects_materially_indefinite_conductance(tmp_path, monkeypatch):
    from n2s.backend import pcb_boundary_admittance as pcb_multiport

    reference = {
        "schema": "n2s.pcb-boundary-admittance-decks/v1",
        "ports": ["P0", "P1"],
        "port_count": 2,
        "basis_excitation_count": 2,
        "decks": [".endc\\n.end\\n", ".endc\\n.end\\n"],
    }
    expected = np.asarray([
        [[1.0, -1.1], [-1.1, 1.0]],
        [[1.0, -1.1], [-1.1, 1.0]],
    ], dtype=np.complex128)

    def fake_run(deck_path, output_dir):
        (Path(output_dir) / "pcb_boundary_y.dat").write_text("synthetic", encoding="utf-8")
        return {"exit_code": 0, "simulation_performed": True}

    def fake_parse(path, *, vector_names):
        column = int(Path(path).parent.name.split("_")[-1])
        return {
            "frequency_hz": [10.0, 100.0],
            "phasors": {
                name: (-expected[:, row, column]).tolist()
                for row, name in enumerate(vector_names)
            },
        }

    monkeypatch.setattr(pcb_multiport, "run_ngspice", fake_run)
    monkeypatch.setattr(pcb_multiport, "parse_ngspice_complex_ac_wrdata", fake_parse)
    report = pcb_multiport.run_bus_aware_multiport_admittance(reference, tmp_path)
    assert report["passivity_structure"]["conductance_positive_semidefinite"] is False
    assert report["passivity_structure"]["all_passed"] is False


def test_run_bus_aware_multiport_admittance_rejects_frequency_grid_mismatch(
    tmp_path, monkeypatch
):
    from n2s.backend import pcb_boundary_admittance as pcb_multiport

    reference = {
        "schema": "n2s.pcb-boundary-admittance-decks/v1",
        "ports": ["P0", "P1"],
        "port_count": 2,
        "basis_excitation_count": 2,
        "decks": [".endc\n.end\n", ".endc\n.end\n"],
    }
    monkeypatch.setattr(
        pcb_multiport,
        "run_ngspice",
        lambda deck_path, output_dir: (
            (Path(output_dir) / "pcb_boundary_y.dat").write_text("synthetic", encoding="utf-8"),
            {"exit_code": 0, "simulation_performed": True},
        )[1],
    )
    count = {"value": 0}

    def parse(path, *, vector_names):
        count["value"] += 1
        return {
            "frequency_hz": [10.0, 100.0] if count["value"] == 1 else [10.0, 101.0],
            "phasors": {name: [0j, 0j] for name in vector_names},
        }

    monkeypatch.setattr(pcb_multiport, "parse_ngspice_complex_ac_wrdata", parse)
    with pytest.raises(ValueError, match="different AC frequency grid"):
        pcb_multiport.run_bus_aware_multiport_admittance(reference, tmp_path)


def test_run_bus_aware_multiport_admittance_rejects_invalid_basis_count(tmp_path):
    from n2s.backend.pcb_boundary_admittance import run_bus_aware_multiport_admittance

    with pytest.raises(ValueError, match="one uniquely named basis deck per port"):
        run_bus_aware_multiport_admittance({
            "schema": "n2s.pcb-boundary-admittance-decks/v1",
            "ports": ["P0", "P1"],
            "port_count": 2,
            "basis_excitation_count": 1,
            "decks": [".endc\n.end\n"],
        }, tmp_path)
