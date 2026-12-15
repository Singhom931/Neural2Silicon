import math
import re
import shutil
import subprocess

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


def test_bus_network_rejects_invalid_stackup(bus_report):
    with pytest.raises(ValueError, match="stackup"):
        build_bus_resistance_network(bus_report, board_thickness_mm=0.5)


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



@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is required for integrated frontend simulation")
def test_integrated_bus_driver_and_finite_gain_tia_converge_to_matrix_reference(tmp_path):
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
    inputs = np.array([0.5, -0.25, 0.75, 1.0], dtype=np.float64)
    design = encode_fixed_weight_matrix(weights)
    routes = build_resistor_routes(design)
    buses = build_bus_routes(routes)
    network = build_bus_resistance_network(buses)
    # Collapse only the bus/via parasitics to create a numerical reference
    # fixture. The matrix resistors and finite-gain TIA remain in the circuit.
    for element in network["elements"]:
        element["resistance_ohm"] *= 1e-9

    deck, report = generate_bus_aware_finite_gain_frontend_spice_deck(
        design,
        network,
        routes,
        inputs,
        input_voltage_scale_v=1e-3,
        input_driver_resistance_ohm=0.0,
        transimpedance_ohm=10.0,
        opamp_open_loop_gain=1e9,
        opamp_gain_bandwidth_hz=10e6,
        opamp_output_resistance_ohm=1e-9,
        output_load_resistance_ohm=1e12,
        feedback_capacitance_f=0.0,
    )
    assert report["input_driver_resistor_count"] == 0
    assert "V_LINK_0 " in deck
    assert "R_DRV_0 " not in deck
    deck_path = tmp_path / "integrated_frontend.cir"
    deck_path.write_text(deck, encoding="utf-8")
    run = subprocess.run(
        ["ngspice", "-b", deck_path.name],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    log = run.stdout + "\n" + run.stderr
    assert run.returncode == 0, log
    matches = re.findall(
        r"v\(out_diff_(\d+)\)\s*=\s*([-+0-9.eE]+)",
        log,
        flags=re.IGNORECASE,
    )
    simulated = {int(row): float(value) for row, value in matches}
    assert set(simulated) == set(range(weights.shape[0])), log
    actual = np.array([simulated[row] for row in range(weights.shape[0])])
    assert np.all(np.isfinite(actual))

    reconstructed = np.asarray(
        design["reconstructed_weights_after_length_quantization"],
        dtype=np.float64,
    )
    expected = (
        10.0
        * 1e-3
        * float(design["conductance_scale_siemens_per_weight"])
        * (reconstructed @ inputs)
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-7)



@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is required for integrated frontend simulation")
def test_realistic_bus_parasitics_change_integrated_frontend_outputs(tmp_path):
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
    inputs = np.array([0.5, -0.25, 0.75, 1.0], dtype=np.float64)
    design = encode_fixed_weight_matrix(weights)
    routes = build_resistor_routes(design)
    buses = build_bus_routes(routes)
    realistic_network = build_bus_resistance_network(buses)
    near_ideal_network = build_bus_resistance_network(buses)
    # Keep the same matrix, source and amplifier model in both simulations;
    # only collapse bus/via resistance in the reference fixture.
    for element in near_ideal_network["elements"]:
        element["resistance_ohm"] *= 1e-9

    common = {
        "input_voltage_scale_v": 1e-3,
        "input_driver_resistance_ohm": 0.01,
        "transimpedance_ohm": 10.0,
        "opamp_open_loop_gain": 1e5,
        "opamp_gain_bandwidth_hz": 10e6,
        "opamp_output_resistance_ohm": 20.0,
        "output_load_resistance_ohm": 10e3,
        "feedback_capacitance_f": 1e-12,
    }

    def simulate(network, filename):
        deck, report = generate_bus_aware_finite_gain_frontend_spice_deck(
            design, network, routes, inputs, **common
        )
        assert report["bus_network_resistor_count"] == 177
        path = tmp_path / filename
        path.write_text(deck, encoding="utf-8")
        result = subprocess.run(
            ["ngspice", "-b", path.name],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        log = result.stdout + "\\n" + result.stderr
        assert result.returncode == 0, log
        matches = re.findall(
            r"v\\(out_diff_(\\d+)\\)\\s*=\\s*([-+0-9.eE]+)",
            log,
            flags=re.IGNORECASE,
        )
        values = {int(row): float(value) for row, value in matches}
        assert set(values) == set(range(weights.shape[0])), log
        output = np.array([values[row] for row in range(weights.shape[0])])
        assert np.all(np.isfinite(output))
        return output

    actual = simulate(realistic_network, "realistic_bus.cir")
    reference = simulate(near_ideal_network, "near_ideal_bus.cir")
    # A nonzero delta confirms the distributed copper/via network is active
    # in the end-to-end model, rather than merely present in the netlist.
    assert float(np.max(np.abs(actual - reference))) > 1e-12
