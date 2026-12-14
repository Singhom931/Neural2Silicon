import json

import numpy as np
import pytest

from n2s.backend.pcb_copper import (
    copper_trace_resistance_ohm,
    encode_fixed_weight_matrix,
    generate_matrix_spice_deck,
    max_serpentine_length_mm,
    required_copper_length_mm,
    solve_copper_trace_geometry,
    write_pcb_copper_prototype,
)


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


def test_matrix_spice_rejects_wrong_input_shape():
    design = encode_fixed_weight_matrix(np.eye(4))
    with pytest.raises(ValueError, match="expected 4"):
        generate_matrix_spice_deck(design, np.zeros(3))


def test_write_prototype_creates_reproducible_artifacts(tmp_path):
    weights = np.eye(4, dtype=np.float64)
    report = write_pcb_copper_prototype(
        weights, np.ones(4), tmp_path / "prototype"
    )
    output = tmp_path / "prototype"
    assert (output / "geometry_report.json").is_file()
    assert (output / "matrix.spice").is_file()
    assert (output / "geometry_preview.svg").is_file()
    loaded = json.loads((output / "geometry_report.json").read_text())
    assert loaded["schema"] == report["schema"]
