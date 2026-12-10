import shutil

import numpy as np
import pytest
import torch
from torch import nn

from n2s.backend.spice import (
    calibrate_conductance_device,
    generate_spice,
    map_weight_to_conductances,
    run_ngspice,
)
from n2s.frontend.pytorch import from_pytorch


def make_model():
    torch.manual_seed(143)
    return nn.Sequential(
        nn.Linear(3, 4),
        nn.ReLU(),
        nn.Linear(4, 2),
    ).eval()


def test_differential_conductance_mapping_preserves_signed_weight():
    for weight in (-4.0, -1.0, 0.0, 1.0, 4.0):
        g_positive, g_negative, scale = map_weight_to_conductances(
            weight, g_min=1e-6, g_max=101e-6, max_abs_weight=4.0
        )
        assert g_positive >= 1e-6
        assert g_negative >= 1e-6
        assert g_positive <= 101e-6 + 1e-12
        assert g_negative <= 101e-6 + 1e-12
        assert (g_positive - g_negative) == pytest.approx(weight * scale)
    with pytest.raises(ValueError, match="0 < g_min < g_max"):
        map_weight_to_conductances(1.0, g_min=0, g_max=1e-4, max_abs_weight=1.0)


def test_generate_spice_builds_end_to_end_differential_crossbar():
    model = make_model()
    graph = from_pytorch(model, torch.randn(1, 3))
    sample = np.array([0.25, -0.5, 1.25], dtype=np.float64)
    deck, report = generate_spice(
        graph, sample, g_min=1e-6, g_max=100e-6, v_ref=0.1
    )
    assert "V_N2S_INPUT_0" in deck
    assert "V_N2S_L0_N0_SUM_P" in deck
    assert "R_N2S_L0_N0_I0_P" in deck
    assert "I_N2S_L0_N0_BIAS_P" in deck or "I_N2S_L0_N0_BIAS_N" in deck
    assert "B_N2S_L1_RELU_0" in deck
    assert "B_N2S_L2_N0_TIA" in deck
    assert ".control" in deck and ".end" in deck
    assert report["schema"] == "n2s.analog-crossbar-report/v1"
    assert report["backend"] == "ideal_differential_conductance_crossbar"
    assert report["simulation_performed"] is False
    expected = model(torch.tensor(sample, dtype=torch.float32).reshape(1, -1)).detach().numpy()
    np.testing.assert_allclose(report["reference_output"], expected.reshape(-1), atol=1e-6)
    assert len(report["layers"]) == 3


def test_generate_spice_rejects_unsupported_operator():
    graph = from_pytorch(make_model(), torch.randn(1, 3))
    graph.nodes[1].op_type = "Sigmoid"
    with pytest.raises(NotImplementedError, match="Sigmoid"):
        generate_spice(graph, np.zeros(3))


def test_generate_spice_rejects_invalid_input_and_parameters():
    graph = from_pytorch(make_model(), torch.randn(1, 3))
    with pytest.raises(ValueError, match="exactly one sample"):
        generate_spice(graph, np.zeros((2, 3)))
    with pytest.raises(ValueError, match="expected 3"):
        generate_spice(graph, np.zeros(4))
    with pytest.raises(ValueError, match="v_ref"):
        generate_spice(graph, np.zeros(3), v_ref=0)


def test_run_ngspice_requires_installed_tool(tmp_path, monkeypatch):
    deck = tmp_path / "model.cir"
    deck.write_text(".end\n", encoding="utf-8")
    monkeypatch.setattr("n2s.backend.spice.shutil.which", lambda name: None)
    with pytest.raises(RuntimeError, match="ngspice was not found"):
        run_ngspice(deck)


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_generated_spice_deck_executes_with_ngspice(tmp_path):
    graph = from_pytorch(make_model(), torch.randn(1, 3))
    deck, report = generate_spice(graph, np.array([0.25, -0.5, 0.75]))
    deck_path = tmp_path / "model.cir"
    deck_path.write_text(deck, encoding="utf-8")
    simulation = run_ngspice(deck_path, tmp_path)
    assert simulation["simulation_performed"] is True
    assert simulation["all_output_voltages_parsed"] is True
    simulated_output = [
        simulation["output_voltages"][node] for node in report["output_nodes"]
    ]
    expected_output_volts = (
        np.asarray(report["reference_output"], dtype=np.float64)
        * report["output_voltage_scale"]
    )
    np.testing.assert_allclose(
        simulated_output, expected_output_volts, rtol=1e-5, atol=1e-7
    )
    log = (tmp_path / "ngspice.log").read_text(encoding="utf-8")
    assert "No. of Data Rows" in log or "v(n2s_" in log.lower()



@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is required for device calibration")
def test_calibrate_conductance_device_measures_supplied_spice_subcircuit(tmp_path):
    model_file = tmp_path / "test_device.spice"
    model_file.write_text(
        ".subckt n2s_test_res p n params: r=1000\n"
        "RDEV p n {r}\n"
        ".ends n2s_test_res\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "calibration"
    report = calibrate_conductance_device(
        model_file,
        output_dir,
        subcircuit="n2s_test_res",
        parameter="r",
        parameter_values=[1000, 2000, 4000, 8000],
        read_voltage=0.1,
    )

    assert report["schema"] == "n2s.analog-device-calibration/v1"
    assert report["simulation_performed"] is True
    assert report["subcircuit"] == "n2s_test_res"
    assert report["parameter"] == "r"
    assert (output_dir / "device_calibration.cir").is_file()
    assert (output_dir / "device_calibration.log").is_file()
    assert (output_dir / "device_calibration.json").is_file()
    conductances = [point["conductance_siemens"] for point in report["conductance_points"]]
    assert conductances == sorted(conductances)
    np.testing.assert_allclose(conductances, [1 / 8000, 1 / 4000, 1 / 2000, 1 / 1000], rtol=1e-5)


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is required for device calibration")
def test_generate_spice_uses_calibrated_subcircuit_instead_of_ideal_resistors(tmp_path):
    model_file = tmp_path / "test_device.spice"
    model_file.write_text(
        ".subckt n2s_test_res p n params: r=1000\n"
        "RDEV p n {r}\n"
        ".ends n2s_test_res\n",
        encoding="utf-8",
    )
    calibration = calibrate_conductance_device(
        model_file,
        tmp_path / "calibration",
        subcircuit="n2s_test_res",
        parameter="r",
        parameter_values=[1000, 2000, 4000, 8000],
        read_voltage=0.1,
    )
    graph = from_pytorch(make_model(), torch.randn(1, 3))
    deck, report = generate_spice(
        graph,
        np.array([0.25, -0.5, 0.75]),
        device_calibration=calibration,
    )

    assert report["backend"] == "pdk_calibrated_device_crossbar"
    assert report["device_calibration"]["subcircuit"] == "n2s_test_res"
    assert "pdk_calibrated_device_crossbar" == report["backend"]
    assert ".include" in deck
    assert "X_N2S_L0_N0_I0_P" in deck
    assert "X_N2S_L0_N0_I0_N" in deck
    assert "R_N2S_L0_N0_I0_P" not in deck
    assert sum(layer.get("device_cell_count", 0) or 0 for layer in report["layers"]) > 0


def test_generate_spice_rejects_invalid_device_calibration(tmp_path):
    model_file = tmp_path / "stub.spice"
    model_file.write_text(".end\n", encoding="utf-8")
    graph = from_pytorch(make_model(), torch.randn(1, 3))
    calibration = {
        "schema": "n2s.analog-device-calibration/v1",
        "model_file": str(model_file),
        "subcircuit": "n2s_test_res",
        "parameter": "r",
        "fixed_parameters": {},
        "tie_nodes": [],
        "library_section": None,
        "conductance_points": [
            {"parameter_value": 1, "conductance_siemens": 1e-4},
            {"parameter_value": 2, "conductance_siemens": 1e-4},
        ],
    }
    with pytest.raises(ValueError, match="distinct"):
        generate_spice(graph, np.zeros(3), device_calibration=calibration)
