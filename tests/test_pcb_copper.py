import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from n2s.backend.pcb_frontend import generate_nonideal_frontend_spice_deck

from n2s.backend.pcb_copper import (
    build_copper_electrical_topology,
    calculate_electrical_budget,
    copper_trace_resistance_ohm,
    copper_via_barrel_resistance_ohm,
    encode_fixed_weight_matrix,
    generate_matrix_spice_deck,
    max_serpentine_length_mm,
    required_copper_length_mm,
    solve_copper_trace_geometry,
    sweep_analog_operating_points,
    write_pcb_copper_prototype,
)


def test_copper_via_barrel_resistance_matches_annular_shell_model():
    import math

    board = 1.6
    hole = 0.30
    plating = 25.0
    inner_radius_m = hole * 0.5e-3
    outer_radius_m = inner_radius_m + plating * 1e-6
    area_m2 = math.pi * (outer_radius_m**2 - inner_radius_m**2)
    expected = 1.724e-8 * (board * 1e-3) / area_m2
    assert copper_via_barrel_resistance_ohm(board, hole, plating) == pytest.approx(expected)


def test_copper_via_barrel_resistance_tracks_temperature_coefficient():
    cold = copper_via_barrel_resistance_ohm(1.6, 0.30, 25.0, temperature_c=20.0)
    hot = copper_via_barrel_resistance_ohm(1.6, 0.30, 25.0, temperature_c=60.0)
    assert hot == pytest.approx(cold * (1.0 + 0.00393 * 40.0))


@pytest.mark.parametrize(
    "args",
    [
        (0.0, 0.30, 25.0),
        (1.6, 0.0, 25.0),
        (1.6, 0.30, 0.0),
        (float("nan"), 0.30, 25.0),
    ],
)
def test_copper_via_barrel_resistance_rejects_invalid_geometry(args):
    with pytest.raises(ValueError):
        copper_via_barrel_resistance_ohm(*args)


def test_copper_via_barrel_resistance_rejects_nonphysical_temperature():
    with pytest.raises(ValueError, match="outside the supported linear copper model"):
        copper_via_barrel_resistance_ohm(1.6, 0.30, 25.0, temperature_c=-300.0)


def test_copper_trace_resistance_scales_with_geometry():
    base = copper_trace_resistance_ohm(100.0, 0.2, 35.0)
    assert base == pytest.approx(0.2462857, rel=1e-5)
    assert copper_trace_resistance_ohm(100.0, 0.4, 35.0) == pytest.approx(base / 2)
    assert copper_trace_resistance_ohm(100.0, 0.2, 70.0) == pytest.approx(base / 2)
    assert copper_trace_resistance_ohm(200.0, 0.2, 35.0) == pytest.approx(base * 2)


def test_required_length_inverts_resistance_equation():
    length = required_copper_length_mm(0.5, 0.25, 35.0)
    assert copper_trace_resistance_ohm(length, 0.25, 35.0) == pytest.approx(0.5)


def test_serpentine_capacity_decreases_for_wider_trace():
    narrow = max_serpentine_length_mm(0.15)
    wide = max_serpentine_length_mm(0.5)
    assert narrow > wide > 0


def test_geometry_solver_chooses_widest_feasible_width_and_quantizes_length():
    geometry = solve_copper_trace_geometry(0.15)
    assert geometry["shape"] == "serpentine"
    assert geometry["width_mm"] == 0.5
    assert geometry["fabricated_length_mm"] / 0.1 == pytest.approx(round(geometry["fabricated_length_mm"] / 0.1))
    assert geometry["estimated_capacity_mm"] >= geometry["fabricated_length_mm"]
    assert geometry["actual_resistance_ohm"] == pytest.approx(
        copper_trace_resistance_ohm(
            geometry["fabricated_length_mm"],
            geometry["width_mm"],
            geometry["copper_thickness_um"],
        )
    )


def test_geometry_solver_rejects_unrealizable_high_resistance():
    with pytest.raises(ValueError, match="cannot fit"):
        solve_copper_trace_geometry(
            100.0,
            cell_width_mm=10.0,
            cell_height_mm=10.0,
        )


def test_differential_matrix_encodes_signed_weights_with_copper_geometry():
    weights = np.array(
        [[0.0, 1.0, -1.0, 0.5],
         [-0.25, 0.75, -0.5, 0.125],
         [1.0, -1.0, 0.0, 0.25],
         [-0.75, 0.5, -0.125, 0.0]],
        dtype=np.float64,
    )
    report = encode_fixed_weight_matrix(weights)
    assert report["schema"] == "n2s.pcb-copper-weight-encoding/v1"
    assert report["matrix_shape"] == [4, 4]
    assert report["physical_trace_count"] == 32
    assert report["copper_thickness_scope"] == "uniform_per_copper_layer_not_per_trace"
    assert report["differential_trace_lane_width_mm"] == pytest.approx((25.0 - 0.15) / 2)
    np.testing.assert_allclose(
        report["reconstructed_weights_after_length_quantization"],
        weights,
        atol=0.01,
        rtol=0.01,
    )
    assert report["max_abs_weight_error"] < 0.01
    for cell in report["cells"]:
        assert cell["positive"]["width_mm"] >= 0.15
        assert cell["negative"]["width_mm"] >= 0.15


def test_matrix_spice_deck_and_electrical_reference():
    weights = np.eye(4, dtype=np.float64)
    design = encode_fixed_weight_matrix(weights)
    vector = np.array([0.25, -0.5, 0.75, 1.0])
    deck, report = generate_matrix_spice_deck(design, vector)
    assert "R_P_0_0" in deck
    assert "R_N_0_0" in deck
    assert "B_OUT_0" in deck
    assert ".control" in deck and ".endc" in deck
    expected = (
        report["transimpedance_ohm"]
        * report["input_voltage_scale_v"]
        * design["conductance_scale_siemens_per_weight"]
        * vector
    )
    np.testing.assert_allclose(
        report["ideal_output_volts_from_target_weights"], expected
    )
    assert report["simulation_performed"] is False


def test_nonideal_frontend_deck_models_finite_driver_and_opamp():
    design = encode_fixed_weight_matrix(np.array([[1.0, -0.5], [0.25, -1.0]]))
    deck, report = generate_nonideal_frontend_spice_deck(design, np.array([0.5, -0.25]))
    assert "R_DRV_0" in deck and "G_AMP_P_0" in deck
    assert "R_OUT_P_0" in deck and "R_FB_P_0" in deck and "C_DOM_P_0" in deck
    assert "B_DIFF_0" in deck
    assert report["model"] == "single_pole_finite_gain_voltage_controlled_opamp"
    assert report["parameters"]["dominant_pole_hz"] == pytest.approx(100.0)


def test_nonideal_frontend_rejects_invalid_opamp_parameters():
    design = encode_fixed_weight_matrix(np.eye(2))
    with pytest.raises(ValueError, match="exceed unity"):
        generate_nonideal_frontend_spice_deck(design, np.ones(2), opamp_open_loop_gain=1.0)


def test_nonideal_frontend_optional_ac_mode_is_explicit_and_validated():
    design = encode_fixed_weight_matrix(np.eye(2))
    deck, report = generate_nonideal_frontend_spice_deck(
        design, np.array([1.0, 0.0]), ac_input_voltage_scale_v=1e-3
    )
    assert "V_IN_0 src_0 0 DC 0.001 AC 0.001" in deck
    assert "ac dec 100 1 100Meg" in deck
    assert "wrdata tia_ac_response_0.csv frequency tia_mag_0 tia_db_0" in deck
    assert report["ac_characterization"]["enabled"]
    assert report["ac_characterization"]["output_files"] == [
        "tia_ac_response_0.csv", "tia_ac_response_1.csv"
    ]
    with pytest.raises(ValueError, match="finite and positive"):
        generate_nonideal_frontend_spice_deck(
            design, np.ones(2), ac_input_voltage_scale_v=0.0
        )


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_ngspice_nonideal_frontend_ac_characterization_writes_frequency_responses(tmp_path):
    from n2s.backend.spice import run_ngspice

    design = encode_fixed_weight_matrix(np.array([[1.0, -0.5], [0.25, -1.0]]))
    deck, report = generate_nonideal_frontend_spice_deck(
        design, np.array([1.0, 0.0]), ac_input_voltage_scale_v=1e-3
    )
    path = tmp_path / "frontend_ac.spice"
    path.write_text(deck, encoding="utf-8")
    result = run_ngspice(path, tmp_path / "ac_run")
    assert result["exit_code"] == 0, result
    assert result["all_output_voltages_parsed"]

    # AC excitation must not change the independent DC operating point.
    dc_deck, _ = generate_nonideal_frontend_spice_deck(
        design, np.array([1.0, 0.0])
    )
    dc_path = tmp_path / "frontend_dc.spice"
    dc_path.write_text(dc_deck, encoding="utf-8")
    dc_result = run_ngspice(dc_path, tmp_path / "dc_run")
    assert dc_result["exit_code"] == 0, dc_result
    assert dc_result["all_output_voltages_parsed"]
    assert result["output_voltages"].keys() == dc_result["output_voltages"].keys()
    for node, voltage in dc_result["output_voltages"].items():
        assert result["output_voltages"][node] == pytest.approx(
            voltage, rel=1e-9, abs=1e-12
        )

    for filename in report["ac_characterization"]["output_files"]:
        response = tmp_path / "ac_run" / filename
        assert response.is_file() and response.stat().st_size > 0
        rows = np.loadtxt(response)
        assert rows.ndim == 2 and rows.shape[0] > 100
        # ngspice wrdata column layout differs between real and complex
        # vectors/builds. Validate the scale and locate the magnitude/dB
        # pair by their mathematical relationship instead of fixed offsets.
        assert rows.shape[1] >= 5
        assert np.all(np.isfinite(rows))
        frequency = rows[:, 0]
        assert np.all(np.diff(frequency) > 0)
        assert frequency[0] == pytest.approx(1.0, rel=1e-6)
        assert frequency[-1] == pytest.approx(100e6, rel=1e-6)
        assert rows.shape[0] >= 700

        response_pair_found = False
        for magnitude_column in range(1, rows.shape[1]):
            magnitude = rows[:, magnitude_column]
            if np.any(magnitude <= 0):
                continue
            expected_db = 20.0 * np.log10(magnitude)
            for db_column in range(1, rows.shape[1]):
                if db_column == magnitude_column:
                    continue
                if np.allclose(
                    rows[:, db_column], expected_db, rtol=1e-5, atol=1e-5
                ):
                    response_pair_found = True
                    break
            if response_pair_found:
                break
        assert response_pair_found, (
            "wrdata output must contain a positive magnitude column and "
            "a corresponding 20*log10(magnitude) column"
        )


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_ngspice_nonideal_frontend_has_finite_outputs(tmp_path):
    from n2s.backend.spice import run_ngspice
    design = encode_fixed_weight_matrix(np.array([[1.0, -0.5], [0.25, -1.0]]))
    deck, _ = generate_nonideal_frontend_spice_deck(design, np.array([0.5, -0.25]))
    path = tmp_path / "frontend.spice"
    path.write_text(deck, encoding="utf-8")
    result = run_ngspice(path, tmp_path / "simulation")
    assert result["exit_code"] == 0 and result["all_output_voltages_parsed"]
    values = np.asarray([result["output_voltages"][n] for n in result["output_nodes"]])
    assert values.shape == (2,) and np.all(np.isfinite(values))
    assert np.max(np.abs(values)) < 1.0


def test_matrix_spice_rejects_wrong_input_shape():
    design = encode_fixed_weight_matrix(np.eye(4))
    with pytest.raises(ValueError, match="expected 4"):
        generate_matrix_spice_deck(design, np.zeros(3))


def test_copper_electrical_topology_preserves_resistor_separated_crossbar():
    design = encode_fixed_weight_matrix(np.eye(4, dtype=np.float64))
    topology = build_copper_electrical_topology(design)

    assert topology["schema"] == "n2s.pcb-copper-electrical-topology/v1"
    assert topology["matrix_shape"] == [4, 4]
    assert topology["logical_node_count"] == 12
    assert topology["resistor_element_count"] == 32
    assert topology["input_node_count"] == 4
    assert topology["differential_output_node_count"] == 8
    assert topology["validation"]["all_matrix_cells_have_positive_and_negative_elements"]
    assert topology["validation"]["all_resistor_references_are_unique"]
    assert not topology["kicad_board_relationship"]["equivalent_to_this_resistor_separated_netlist"]

    elements = {element["reference"]: element for element in topology["elements"]}
    assert len(elements) == 32
    for row in range(4):
        for col in range(4):
            positive = elements[f"R_P_{row}_{col}"]
            negative = elements[f"R_N_{row}_{col}"]
            assert positive["terminal_a"] == negative["terminal_a"] == f"VIN_{col}"
            assert positive["terminal_b"] == f"SUM_P_{row}"
            assert negative["terminal_b"] == f"SUM_N_{row}"
            cell = next(c for c in design["cells"] if c["output_index"] == row and c["input_index"] == col)
            assert positive["resistance_ohm"] == pytest.approx(cell["positive"]["actual_resistance_ohm"])
            assert negative["resistance_ohm"] == pytest.approx(cell["negative"]["actual_resistance_ohm"])


def test_write_prototype_creates_reproducible_artifacts(tmp_path):
    weights = np.eye(4, dtype=np.float64)
    report = write_pcb_copper_prototype(
        weights, np.ones(4), tmp_path / "prototype"
    )
    output = tmp_path / "prototype"
    assert (output / "geometry_report.json").is_file()
    assert (output / "matrix.spice").is_file()
    assert (output / "frontend.spice").is_file()
    assert (output / "frontend_report.json").is_file()
    assert (output / "geometry_preview.svg").is_file()
    assert (output / "resistor_routes.json").is_file()
    assert (output / "resistor_routes.svg").is_file()
    assert (output / "bus_routes.json").is_file()
    assert (output / "electrical_topology.json").is_file()
    loaded = json.loads((output / "geometry_report.json").read_text())
    buses = json.loads((output / "bus_routes.json").read_text())
    topology = json.loads((output / "electrical_topology.json").read_text())
    assert topology["resistor_element_count"] == 32
    assert topology["logical_node_count"] == 12
    assert loaded["electrical_topology_reference"]["resistor_element_count"] == 32
    assert buses["net_count"] == 12
    assert buses["endpoint_via_count"] == 64
    assert loaded["physical_bus_reference"]["net_count"] == 12
    assert loaded["schema"] == report["schema"]
    assert loaded["physical_route_reference"]["trace_count"] == 32


def test_electrical_budget_reports_driver_current_trace_current_and_power():
    design = encode_fixed_weight_matrix(np.eye(4, dtype=np.float64))
    budget = calculate_electrical_budget(
        design, np.ones(4), input_voltage_scale_v=1e-3
    )
    assert budget["max_abs_input_driver_current_a"] > 0
    assert budget["max_abs_trace_current_a"] > 0
    assert budget["total_copper_trace_dissipation_w"] > 0
    assert len(budget["input_driver_current_a"]) == 4
    assert len(budget["output_voltage_v"]) == 4


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_ngspice_simulation_matches_quantized_matrix_reference(tmp_path):
    from n2s.backend.spice import run_ngspice

    weights = np.array(
        [[1.0, -0.5, 0.25, 0.0],
         [-0.25, 0.75, 0.0, -1.0],
         [0.5, 0.125, -0.75, 0.25],
         [0.0, -0.5, 1.0, -0.25]],
        dtype=np.float64,
    )
    vector = np.array([0.25, -0.5, 0.75, 1.0], dtype=np.float64)
    design = encode_fixed_weight_matrix(weights)
    deck, reference = generate_matrix_spice_deck(design, vector)
    deck_path = tmp_path / "matrix.spice"
    deck_path.write_text(deck, encoding="utf-8")

    result = run_ngspice(deck_path, tmp_path)
    assert result["exit_code"] == 0
    assert result["all_output_voltages_parsed"]
    actual = np.asarray(
        [result["output_voltages"][node] for node in result["output_nodes"]]
    )
    expected = np.asarray(
        reference["expected_output_volts_from_quantized_geometry"]
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def test_vendor_opamp_tia_characterization_deck_has_explicit_pin_and_supply_contract(tmp_path):
    from n2s.backend.pcb_frontend import generate_vendor_opamp_tia_characterization_deck

    model = tmp_path / "vendor_opamp.lib"
    model.write_text(
        ".subckt TEST_OPAMP inp inn vplus vminus out\n"
        "EGAIN nint 0 inp inn 100000\n"
        "RDOM nint 0 1Meg\n"
        "CDOM nint 0 15.9p\n"
        "EBUF nbuf 0 nint 0 1\n"
        "ROUT nbuf out 20\n"
        ".ends TEST_OPAMP\n",
        encoding="utf-8",
    )
    deck, report = generate_vendor_opamp_tia_characterization_deck(
        str(model), "TEST_OPAMP",
        supply_positive_v=2.5,
        supply_negative_v=-2.5,
        feedback_resistance_ohm=10_000,
        feedback_capacitance_f=10e-12,
    )
    assert f'.include "{model.resolve().as_posix()}"' in deck
    assert "XU1 0 sum vcc vee out TEST_OPAMP" in deck
    assert "VCC vcc 0 DC 2.5" in deck and "VEE vee 0 DC -2.5" in deck
    assert "RF out sum 10000" in deck and "CF out sum 1e-11" in deck
    assert "ac dec 100 1 100Meg" in deck
    assert "tran 1e-08 5e-05" in deck
    assert report["schema"] == "n2s.vendor-opamp-tia-characterization/v1"
    assert report["analyses"] == ["operating_point", "ac_1hz_to_100mhz", "transient_pulse"]


def test_vendor_opamp_tia_characterization_rejects_invalid_pin_contract(tmp_path):
    from n2s.backend.pcb_frontend import generate_vendor_opamp_tia_characterization_deck

    model = tmp_path / "vendor_opamp.lib"
    model.write_text(".end\n", encoding="utf-8")
    with pytest.raises(ValueError, match="five unique pin labels"):
        generate_vendor_opamp_tia_characterization_deck(
            str(model), "TEST_OPAMP", instance_pin_order=("inp", "inn")
        )


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_vendor_opamp_tia_characterization_runs_ac_and_transient(tmp_path):
    from n2s.backend.pcb_frontend import generate_vendor_opamp_tia_characterization_deck
    from n2s.backend.spice import run_ngspice

    model = tmp_path / "test_opamp.lib"
    model.write_text(
        ".subckt TEST_OPAMP inp inn vplus vminus out\n"
        "EGAIN nint 0 inp inn 100000\n"
        "RDOM nint 0 1Meg\n"
        "CDOM nint 0 15.9p\n"
        "EBUF nbuf 0 nint 0 1\n"
        "ROUT nbuf out 20\n"
        ".ends TEST_OPAMP\n",
        encoding="utf-8",
    )
    deck, _ = generate_vendor_opamp_tia_characterization_deck(
        str(model), "TEST_OPAMP"
    )
    deck_path = tmp_path / "vendor_tia.spice"
    deck_path.write_text(deck, encoding="utf-8")
    result = run_ngspice(deck_path, tmp_path / "run")
    assert result["exit_code"] == 0
    assert result["simulation_performed"]
    assert result["all_output_voltages_parsed"]
    assert (tmp_path / "run" / "tia_ac_response.csv").is_file()
    assert (tmp_path / "run" / "tia_transient_response.csv").is_file()



def test_analog_operating_point_sweep_exposes_current_noise_and_output_tradeoffs():
    design = encode_fixed_weight_matrix(np.array([
        [1.0, -0.5, 0.25, 0.0],
        [-0.25, 0.75, 0.0, -1.0],
        [0.5, 0.125, -0.75, 0.25],
        [0.0, -0.5, 1.0, -0.25],
    ], dtype=np.float64))
    report = sweep_analog_operating_points(
        design,
        input_voltage_scales_v=(1e-3, 1e-4),
        feedback_resistances_ohm=(10.0, 100.0),
        feedback_capacitance_f=1e-12,
    )
    assert report["schema"] == "n2s.pcb-copper-analog-operating-envelope/v1"
    points = report["operating_points"]
    baseline = next(
        p for p in points
        if p["input_voltage_scale_v_per_unit"] == 1e-3
        and p["feedback_resistance_ohm"] == 10.0
    )
    scaled = next(
        p for p in points
        if p["input_voltage_scale_v_per_unit"] == 1e-4
        and p["feedback_resistance_ohm"] == 100.0
    )
    assert baseline["max_input_driver_current_a"] == pytest.approx(
        0.017331217, rel=2e-4
    )
    assert scaled["max_input_driver_current_a"] == pytest.approx(
        baseline["max_input_driver_current_a"] / 10.0
    )
    assert scaled["max_tia_branch_current_a"] == pytest.approx(
        baseline["max_tia_branch_current_a"] / 10.0
    )
    assert scaled["total_copper_dissipation_w"] == pytest.approx(
        baseline["total_copper_dissipation_w"] / 100.0
    )
    assert scaled["max_differential_output_voltage_bound_v"] == pytest.approx(
        baseline["max_differential_output_voltage_bound_v"]
    )
    assert scaled["feedback_resistor_thermal_noise_v_per_sqrt_hz"] == pytest.approx(
        baseline["feedback_resistor_thermal_noise_v_per_sqrt_hz"] * np.sqrt(10.0)
    )
    assert scaled["feedback_rf_cf_corner_hz"] == pytest.approx(
        baseline["feedback_rf_cf_corner_hz"] / 10.0
    )


def test_analog_operating_point_sweep_rejects_invalid_ranges():
    design = encode_fixed_weight_matrix(np.zeros((4, 4), dtype=np.float64))
    with pytest.raises(ValueError, match="voltage scales"):
        sweep_analog_operating_points(design, input_voltage_scales_v=(0.0,))
    with pytest.raises(ValueError, match="feedback resistances"):
        sweep_analog_operating_points(design, feedback_resistances_ohm=(-1.0,))

def test_copper_trace_resistance_tracks_linear_temperature_coefficient():
    resistance_20c = copper_trace_resistance_ohm(100.0, 0.2, 35.0, temperature_c=20.0)
    resistance_60c = copper_trace_resistance_ohm(100.0, 0.2, 35.0, temperature_c=60.0)
    assert resistance_60c == pytest.approx(
        resistance_20c * (1.0 + 0.00393 * 40.0)
    )


def test_geometry_solver_preserves_target_resistance_at_configured_temperature():
    geometry = solve_copper_trace_geometry(0.5, temperature_c=60.0)
    measured = copper_trace_resistance_ohm(
        geometry["fabricated_length_mm"],
        geometry["width_mm"],
        geometry["copper_thickness_um"],
        temperature_c=60.0,
    )
    assert geometry["temperature_c"] == 60.0
    assert geometry["actual_resistance_ohm"] == pytest.approx(measured)
    quantization_bound = copper_trace_resistance_ohm(
        geometry["length_grid_mm"] / 2.0,
        geometry["width_mm"],
        geometry["copper_thickness_um"],
        temperature_c=60.0,
    )
    assert abs(measured - geometry["target_resistance_ohm"]) <= quantization_bound + 1e-12


def test_copper_temperature_model_rejects_nonphysical_linear_extrapolation():
    with pytest.raises(ValueError, match="outside the supported linear copper model"):
        copper_trace_resistance_ohm(10.0, 0.2, 35.0, temperature_c=-300.0)


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
@pytest.mark.parametrize("open_loop_gain", [10.0, -10.0])
def test_real_ngspice_tian_reference_recovers_known_two_pole_return_ratio(
    tmp_path, open_loop_gain
):
    from n2s.backend.pcb_frontend import (
        generate_tian_reference_decks,
        run_tian_dual_injection_analysis,
    )

    reference = generate_tian_reference_decks(
        open_loop_gain=open_loop_gain,
        first_pole_hz=1e3,
        second_pole_hz=1e4,
        start_frequency_hz=10.0,
        stop_frequency_hz=1e6,
        points_per_decade=30,
    )
    voltage_dir = tmp_path / "voltage-deck"
    current_dir = tmp_path / "current-deck"
    voltage_dir.mkdir()
    current_dir.mkdir()
    voltage_deck = voltage_dir / "tian_reference.cir"
    current_deck = current_dir / "tian_reference.cir"
    voltage_deck.write_text(reference["voltage_injection_deck"], encoding="utf-8")
    current_deck.write_text(reference["current_injection_deck"], encoding="utf-8")

    report = run_tian_dual_injection_analysis(
        voltage_deck,
        current_deck,
        tmp_path / "analysis",
        voltage_data_filename="voltage_injection_ac.dat",
        current_data_filename="current_injection_ac.dat",
        voltage_vector_names=("i_vinj", "v_nfb"),
        current_vector_names=("i_vinj", "v_nfb"),
    )

    frequency = np.asarray(report["frequency_hz"], dtype=np.float64)
    measured = (
        np.asarray(report["return_ratio_real"], dtype=np.float64)
        + 1j * np.asarray(report["return_ratio_imag"], dtype=np.float64)
    )
    s = 1j * 2.0 * np.pi * frequency
    expected = open_loop_gain / (
        (1.0 + s / (2.0 * np.pi * 1e3))
        * (1.0 + s / (2.0 * np.pi * 1e4))
    )
    assert frequency.size >= 150
    assert np.allclose(measured, expected, rtol=2e-4, atol=2e-7)
    persisted = json.loads(
        (tmp_path / "analysis" / "tian_loop_gain_report.json").read_text()
    )
    assert persisted["schema"] == "n2s.tian-dual-injection-analysis/v1"
    for run_key in ("voltage_injection_run", "current_injection_run"):
        run = persisted[run_key]
        assert run["schema"] == "n2s.ngspice-run-report/v1"
        assert run["tool"] == "ngspice"
        assert run["exit_code"] == 0
        assert run["simulation_performed"] is True
        assert (Path(run["log"])).is_file()


def test_serpentine_capacity_matches_transition_inclusive_router_geometry():
    capacity = max_serpentine_length_mm(
        0.4, cell_width_mm=12.425, cell_height_mm=25.0,
        spacing_mm=0.15, edge_clearance_mm=1.0,
    )
    assert capacity == pytest.approx(42 * 10.025 + 41 * 0.55)
    assert max_serpentine_length_mm(
        0.275, cell_width_mm=12.425, cell_height_mm=25.0,
        spacing_mm=0.15, edge_clearance_mm=1.0,
    ) == pytest.approx(
        (int(math.floor((25.0 - 2.0 - 0.275) / (0.275 + 0.15))) + 1)
        * (12.425 - 2.0 - 0.275)
        + int(math.floor((25.0 - 2.0 - 0.275) / (0.275 + 0.15)))
        * (0.275 + 0.15)
    )


def test_geometry_solver_uses_differential_half_lane_capacity():
    from n2s.backend.pcb_copper import max_serpentine_length_mm

    half_lane = (25.0 - 0.15) / 2.0
    lane_capacity = max_serpentine_length_mm(
        0.4, cell_width_mm=half_lane, cell_height_mm=25.0,
        spacing_mm=0.15, edge_clearance_mm=1.0,
    )
    full_cell_capacity = max_serpentine_length_mm(
        0.4, cell_width_mm=25.0, cell_height_mm=25.0,
        spacing_mm=0.15, edge_clearance_mm=1.0,
    )
    assert lane_capacity < full_cell_capacity
    # Solver may select a narrower width to fit a required resistance, but it
    # must never use the full cell width as if both polarities shared a lane.



def test_vendor_tia_pulse_summary_uses_pre_pulse_baseline_and_reports_recovery():
    from n2s.backend.pcb_frontend import summarize_vendor_tia_pulse_response

    time_s = np.linspace(0.0, 10.0, 101)
    voltage_v = np.zeros_like(time_s)
    voltage_v[(time_s >= 2.0) & (time_s <= 4.0)] = 1.0
    voltage_v[time_s > 4.0] = np.exp(-(time_s[time_s > 4.0] - 4.0) / 0.8)
    result = summarize_vendor_tia_pulse_response(
        time_s,
        voltage_v,
        pulse_start_s=2.0,
        pulse_end_s=4.0,
        settling_tolerance_fraction=0.05,
    )
    assert result["schema"] == "n2s.vendor-tia-pulse-summary/v1"
    assert result["baseline_voltage_v"] == pytest.approx(0.0)
    assert result["peak_excursion_v"] == pytest.approx(1.0)
    assert result["peak_time_s"] == pytest.approx(2.0)
    assert result["recovery_time_s"] is not None
    assert result["recovery_time_after_pulse_end_s"] == pytest.approx(
        result["recovery_time_s"] - 4.0
    )
    assert result["recovery_time_after_pulse_end_s"] > 0
    assert "not step overshoot" in result["measurement_scope"]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"pulse_start_s": -1.0, "pulse_end_s": 4.0}, "within the sampled time range"),
        ({"pulse_start_s": 4.0, "pulse_end_s": 2.0}, "ordered"),
        ({"pulse_start_s": 0.0, "pulse_end_s": 4.0}, "pre-pulse baseline samples"),
    ],
)
def test_vendor_tia_pulse_summary_rejects_invalid_windows(kwargs, message):
    from n2s.backend.pcb_frontend import summarize_vendor_tia_pulse_response

    time_s = np.linspace(0.0, 10.0, 101)
    voltage_v = np.zeros_like(time_s)
    voltage_v[(time_s >= 2.0) & (time_s <= 4.0)] = 1.0
    with pytest.raises(ValueError, match=message):
        summarize_vendor_tia_pulse_response(
            time_s, voltage_v, pulse_start_s=kwargs["pulse_start_s"],
            pulse_end_s=kwargs["pulse_end_s"],
        )



@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_ngspice_coupled_multi_loop_reference_recovers_three_port_matrix(tmp_path):
    from n2s.backend.pcb_frontend import (
        generate_coupled_multi_loop_reference_decks,
        run_coupled_multi_loop_reference_analysis,
    )

    gains = (
        (1.8, 0.25, -0.12),
        (-0.18, 1.35, 0.22),
        (0.14, -0.16, 1.1),
    )
    poles = (
        (1e3, 3e3, 7e3),
        (5e3, 1.5e4, 9e3),
        (2e4, 8e3, 4e4),
    )
    reference = generate_coupled_multi_loop_reference_decks(
        matrix_gains=gains,
        pole_frequencies_hz=poles,
        start_frequency_hz=10.0,
        stop_frequency_hz=1e6,
        points_per_decade=30,
    )
    assert reference["dimension"] == 3
    assert len(reference["decks"]) == 3
    assert len(reference["excitation_columns"]) == 3
    assert all(
        len([line for line in deck.splitlines() if line.startswith("VTEST_")]) == 3
        for deck in reference["decks"]
    )
    result = run_coupled_multi_loop_reference_analysis(
        reference,
        tmp_path / "coupled-three-port",
        elimination_order=("loop_3", "loop_1", "loop_2"),
    )
    assert result["measurement_kind"] == "controlled_transfer_matrix"
    assert result["reference_match"] is True
    assert result["simulation_performed"] is True
    assert result["tia_loop_gain_extracted"] is False
    assert result["matrix_shape"][1:] == [3, 3]
    assert len(result["excitation_runs"]) == 3
    assert result["schur_decomposition"]["loop_elimination_order"] == [
        "loop_3", "loop_1", "loop_2"
    ]
    assert result["schur_decomposition"]["maximum_determinant_identity_error"] < 1e-9
    # The order-specific sequential ratios must still produce the same
    # determinant for a different valid elimination order.
    from n2s.backend.pcb_frontend import decompose_multi_loop_return_ratio_matrix
    frequency = np.asarray(result["frequency_hz"], dtype=np.float64)
    measured = (
        np.asarray(result["measured_matrix_real"], dtype=np.float64)
        + 1j * np.asarray(result["measured_matrix_imag"], dtype=np.float64)
    )
    alternate = decompose_multi_loop_return_ratio_matrix(
        frequency,
        measured,
        loop_names=("loop_1", "loop_2", "loop_3"),
        elimination_order=("loop_1", "loop_2", "loop_3"),
    )
    original_ndf = (
        np.asarray(result["schur_decomposition"]["normalized_determinant_real"])
        + 1j * np.asarray(result["schur_decomposition"]["normalized_determinant_imag"])
    )
    alternate_ndf = (
        np.asarray(alternate["normalized_determinant_real"])
        + 1j * np.asarray(alternate["normalized_determinant_imag"])
    )
    assert np.allclose(original_ndf, alternate_ndf, rtol=1e-10, atol=1e-10)
    assert alternate["maximum_determinant_identity_error"] < 1e-9
    assert result["maximum_absolute_matrix_error"] < 2e-7
    persisted = json.loads(
        (tmp_path / "coupled-three-port" / "coupled_multi_loop_reference_report.json").read_text()
    )
    assert persisted["schema"] == "n2s.coupled-multi-loop-reference-analysis/v1"
    assert persisted["dimension"] == 3
    assert persisted["all_loops_nulled_base_stability"] == "not_verified"


@pytest.mark.parametrize(
    "gains,poles,message",
    [
        (((1.0, 0.1), (0.2, 1.0)), ((1e3,),), "positive finite matrix matching"),
        (((1.0, 0.1),), ((1e3, 2e3),), "finite square matrix"),
        (((1.0, 0.1), (0.2, 1.0)), ((1e3, 2e3), (3e3, float("nan"))), "positive finite matrix"),
    ],
)
def test_generate_coupled_multi_loop_reference_rejects_invalid_matrices(
    gains, poles, message
):
    from n2s.backend.pcb_frontend import generate_coupled_multi_loop_reference_decks

    with pytest.raises(ValueError, match=message):
        generate_coupled_multi_loop_reference_decks(
            matrix_gains=gains, pole_frequencies_hz=poles
        )



def test_coupled_multi_loop_runner_rejects_wrong_basis_excitation_before_simulation(
    tmp_path, monkeypatch
):
    from n2s.backend import pcb_frontend

    reference = pcb_frontend.generate_coupled_multi_loop_reference_decks(
        matrix_gains=((1.2, 0.2), (-0.1, 0.9)),
        pole_frequencies_hz=((1e3, 2e3), (3e3, 4e3)),
    )
    altered = dict(reference)
    altered["decks"] = list(reference["decks"])
    altered["decks"][0] = altered["decks"][0].replace(
        "VTEST_2 inj_2 0 DC 0 AC 0",
        "VTEST_2 inj_2 0 DC 0 AC 1",
        1,
    )

    def unexpected_simulation(*args, **kwargs):
        raise AssertionError("ngspice must not run for an invalid basis-excitation deck")

    monkeypatch.setattr(pcb_frontend, "run_ngspice", unexpected_simulation, raising=False)
    with pytest.raises(ValueError, match="unit-basis source state"):
        pcb_frontend.run_coupled_multi_loop_reference_analysis(
            altered, tmp_path / "should-not-run"
        )


def test_coupled_multi_loop_runner_rejects_missing_return_port_before_simulation(
    tmp_path, monkeypatch
):
    from n2s.backend import pcb_frontend

    reference = pcb_frontend.generate_coupled_multi_loop_reference_decks(
        matrix_gains=((1.2, 0.2), (-0.1, 0.9)),
        pole_frequencies_hz=((1e3, 2e3), (3e3, 4e3)),
    )
    altered = dict(reference)
    altered["decks"] = list(reference["decks"])
    altered["decks"][0] = "\n".join(
        line for line in altered["decks"][0].splitlines()
        if not line.casefold().startswith("b_return_2 ")
    )

    def unexpected_simulation(*args, **kwargs):
        raise AssertionError("ngspice must not run for an incomplete return-port deck")

    monkeypatch.setattr(pcb_frontend, "run_ngspice", unexpected_simulation, raising=False)
    with pytest.raises(ValueError, match="missing returned port 2"):
        pcb_frontend.run_coupled_multi_loop_reference_analysis(
            altered, tmp_path / "should-not-run"
        )


def test_coupled_multi_loop_runner_rejects_tampered_matrix_branch_before_simulation(
    tmp_path, monkeypatch
):
    from n2s.backend import pcb_frontend

    reference = pcb_frontend.generate_coupled_multi_loop_reference_decks(
        matrix_gains=((1.2, 0.2), (-0.1, 0.9)),
        pole_frequencies_hz=((1e3, 2e3), (3e3, 4e3)),
    )
    altered = dict(reference)
    altered["decks"] = list(reference["decks"])
    altered["decks"][0] = altered["decks"][0].replace(
        "EGAIN_1_1 pre_1_1 0 inj_1 0 1.2",
        "EGAIN_1_1 pre_1_1 0 inj_1 0 1.3",
        1,
    )

    def unexpected_simulation(*args, **kwargs):
        raise AssertionError("ngspice must not run for a matrix branch inconsistent with metadata")

    monkeypatch.setattr(pcb_frontend, "run_ngspice", unexpected_simulation, raising=False)
    with pytest.raises(ValueError, match="matrix branch/output topology"):
        pcb_frontend.run_coupled_multi_loop_reference_analysis(
            altered, tmp_path / "should-not-run"
        )


def test_coupled_multi_loop_runner_rejects_tampered_return_equation_before_simulation(
    tmp_path, monkeypatch
):
    from n2s.backend import pcb_frontend

    reference = pcb_frontend.generate_coupled_multi_loop_reference_decks(
        matrix_gains=((1.2, 0.2), (-0.1, 0.9)),
        pole_frequencies_hz=((1e3, 2e3), (3e3, 4e3)),
    )
    altered = dict(reference)
    altered["decks"] = list(reference["decks"])
    altered["decks"][0] = altered["decks"][0].replace(
        "B_RETURN_1 ret_1 0 V = {V(branch_1_1)+V(branch_1_2)}",
        "B_RETURN_1 ret_1 0 V = {V(branch_1_1)-V(branch_1_2)}",
        1,
    )

    def unexpected_simulation(*args, **kwargs):
        raise AssertionError("ngspice must not run for a changed return equation")

    monkeypatch.setattr(pcb_frontend, "run_ngspice", unexpected_simulation, raising=False)
    with pytest.raises(ValueError, match="matrix branch/output topology"):
        pcb_frontend.run_coupled_multi_loop_reference_analysis(
            altered, tmp_path / "should-not-run"
        )


def test_coupled_multi_loop_runner_rejects_tampered_analysis_commands_before_simulation(
    tmp_path, monkeypatch
):
    from n2s.backend import pcb_frontend

    reference = pcb_frontend.generate_coupled_multi_loop_reference_decks(
        matrix_gains=((1.2, 0.2), (-0.1, 0.9)),
        pole_frequencies_hz=((1e3, 2e3), (3e3, 4e3)),
    )
    altered = dict(reference)
    altered["decks"] = list(reference["decks"])
    original_analysis = "ac dec 50 10.0 1000000.0"
    altered_analysis = "ac dec 10 10.0 1000000.0"
    assert original_analysis in altered["decks"][0]
    altered["decks"][0] = altered["decks"][0].replace(
        original_analysis, altered_analysis, 1
    )
    assert altered["decks"][0] != reference["decks"][0]

    def unexpected_simulation(*args, **kwargs):
        raise AssertionError("ngspice must not run for a changed analysis setup")

    monkeypatch.setattr(pcb_frontend, "run_ngspice", unexpected_simulation, raising=False)
    with pytest.raises(ValueError, match="analysis command contract"):
        pcb_frontend.run_coupled_multi_loop_reference_analysis(
            altered, tmp_path / "should-not-run"
        )
