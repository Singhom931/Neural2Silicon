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



def test_sky130_high_poly_resistor_geometry_matches_nominal_model():
    from n2s.backend.sky130_analog import sky130_res_high_po_geometry

    geometry = sky130_res_high_po_geometry(10_000.0)
    assert geometry["width_um"] == 0.69
    assert geometry["length_um"] > 0
    assert geometry["length_um"] < 300
    assert abs(geometry["nominal_zero_bias_resistance_ohm"] - 10_000.0) < 1e-6


def test_sky130_high_poly_resistor_geometry_rejects_unrealizable_targets():
    from n2s.backend.sky130_analog import sky130_res_high_po_geometry

    with pytest.raises(ValueError, match="below the minimum"):
        sky130_res_high_po_geometry(100.0)
    with pytest.raises(ValueError, match="above the configured"):
        sky130_res_high_po_geometry(1_000_000.0, max_length_um=100.0)
    with pytest.raises(ValueError, match="documented values"):
        sky130_res_high_po_geometry(10_000.0, width_um=0.5)


def test_generate_sky130_resistor_crossbar_uses_pdk_model(tmp_path):
    from n2s.backend.sky130_analog import generate_sky130_resistor_crossbar

    model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2)).eval()
    graph = from_pytorch(model, torch.randn(1, 3))
    ngspice_dir = tmp_path / "sky130A" / "libs.tech" / "ngspice"
    ngspice_dir.mkdir(parents=True)
    primitive_dir = (
        tmp_path / "sky130A" / "libs.ref" / "sky130_fd_pr" / "spice"
    )
    primitive_dir.mkdir(parents=True)
    library = ngspice_dir / "sky130.lib.spice"
    library.write_text(".lib tt\n.endl tt\n", encoding="utf-8")

    deck, report = generate_sky130_resistor_crossbar(
        graph,
        np.asarray([[0.1, -0.2, 0.3]], dtype=np.float64),
        pdk_root=tmp_path,
    )
    assert f'.lib "{library.resolve()}" tt' in deck
    assert "sky130_fd_pr__res_high_po" in deck
    assert "w=0.6900 l=" in deck
    assert "n2s_input_0 n2s_l0_n0_sum_p 0 sky130_fd_pr__res_high_po" in deck
    assert report["resistor_model"] == "sky130_fd_pr__res_high_po"
    assert report["resistor_count"] == 2 * (3 * 4 + 4 * 2)
    assert report["simulation_performed"] is False
    assert "behavioral transimpedance amplifiers" in report["idealized_components"]


def test_generate_sky130_resistor_crossbar_rejects_missing_pdk(tmp_path):
    from n2s.backend.sky130_analog import generate_sky130_resistor_crossbar

    model = nn.Sequential(nn.Linear(3, 2)).eval()
    graph = from_pytorch(model, torch.randn(1, 3))
    with pytest.raises(FileNotFoundError, match="complete SKY130 ngspice model tree"):
        generate_sky130_resistor_crossbar(
            graph, np.zeros((1, 3)), pdk_root=tmp_path
        )



def _make_fake_sky130_tree(root):
    ngspice_dir = root / "sky130A" / "libs.tech" / "ngspice"
    ngspice_dir.mkdir(parents=True)
    primitive_dir = root / "sky130A" / "libs.ref" / "sky130_fd_pr" / "spice"
    primitive_dir.mkdir(parents=True)
    library = ngspice_dir / "sky130.lib.spice"
    library.write_text(".lib tt\n.endl tt\n", encoding="utf-8")
    return library


def _make_deterministic_single_linear_graph():
    model = nn.Sequential(nn.Linear(3, 2, bias=False)).eval()
    with torch.no_grad():
        model[0].weight.zero_()
        model[0].weight[0, 0] = 1.0
    return from_pytorch(model, torch.zeros(1, 3))


def test_sky130_crossbar_rejects_resistor_current_density_above_absolute_limit(tmp_path):
    from n2s.backend.sky130_analog import generate_sky130_resistor_crossbar

    _make_fake_sky130_tree(tmp_path)
    graph = _make_deterministic_single_linear_graph()
    with pytest.raises(ValueError, match="exceeds the documented 500 uA/um"):
        generate_sky130_resistor_crossbar(
            graph,
            np.asarray([[50.0, 0.0, 0.0]]),
            pdk_root=tmp_path,
        )


def test_sky130_crossbar_reports_when_preferred_current_density_is_exceeded(tmp_path):
    from n2s.backend.sky130_analog import generate_sky130_resistor_crossbar

    _make_fake_sky130_tree(tmp_path)
    graph = _make_deterministic_single_linear_graph()
    _deck, report = generate_sky130_resistor_crossbar(
        graph,
        np.asarray([[10.0, 0.0, 0.0]]),
        pdk_root=tmp_path,
    )
    assert report["v_ref"] == pytest.approx(0.1)
    assert report["max_resistor_current_density_ua_per_um"] > 100.0
    assert report["max_resistor_current_density_ua_per_um"] < 500.0
    assert report["preferred_current_density_exceeded"] is True


def test_sky130_crossbar_rejects_layer_voltage_above_device_model_range(tmp_path):
    from n2s.backend.sky130_analog import generate_sky130_resistor_crossbar

    _make_fake_sky130_tree(tmp_path)
    graph = _make_deterministic_single_linear_graph()
    with pytest.raises(ValueError, match="exceeds the 5 V P\\+ poly model range"):
        generate_sky130_resistor_crossbar(
            graph,
            np.asarray([[51.0, 0.0, 0.0]]),
            pdk_root=tmp_path,
            v_ref=0.1,
        )


def test_vendor_tia_ac_summary_reports_transimpedance_and_minus_3db_bandwidth():
    from n2s.backend.pcb_frontend import summarize_vendor_tia_ac_response

    frequency = np.array([1.0, 10.0, 100.0, 1_000.0, 10_000.0])
    magnitude = np.array([1.0, 1.0, 1.0, 1 / np.sqrt(2), 0.1])
    report = summarize_vendor_tia_ac_response(
        frequency, magnitude, input_current_a=1e-6
    )

    assert report["schema"] == "n2s.vendor-tia-ac-summary/v1"
    assert report["low_frequency_transimpedance_ohm"] == pytest.approx(1e6)
    assert report["minus_3db_bandwidth_hz"] == pytest.approx(1_000.0)
    assert report["peak_transimpedance_ohm"] == pytest.approx(1e6)
    assert report["peaking_db"] == pytest.approx(0.0, abs=1e-9)
    assert "not loop gain" in report["measurement_scope"]


def test_vendor_tia_ac_summary_reports_missing_bandwidth_crossing():
    from n2s.backend.pcb_frontend import summarize_vendor_tia_ac_response

    report = summarize_vendor_tia_ac_response(
        np.array([1.0, 10.0, 100.0]),
        np.array([1.0, 0.95, 0.9]),
        input_current_a=1e-6,
    )
    assert report["minus_3db_bandwidth_hz"] is None


def test_vendor_tia_ac_summary_rejects_invalid_sweeps():
    from n2s.backend.pcb_frontend import summarize_vendor_tia_ac_response

    with pytest.raises(ValueError, match="strictly increasing"):
        summarize_vendor_tia_ac_response(
            np.array([1.0, 10.0, 10.0]),
            np.array([1.0, 0.8, 0.5]),
            input_current_a=1e-6,
        )
    with pytest.raises(ValueError, match="positive"):
        summarize_vendor_tia_ac_response(
            np.array([1.0, 10.0, 100.0]),
            np.array([1.0, 0.8, 0.5]),
            input_current_a=0,
        )


def test_vendor_tia_transient_summary_reports_overshoot_and_settling():
    from n2s.backend.pcb_frontend import summarize_vendor_tia_transient_response

    time = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.float64) * 1e-6
    voltage = np.array([0.0, -0.5, -1.1, -1.04, -1.01, -1.0, -1.0, -1.0, -1.0, -1.0])
    report = summarize_vendor_tia_transient_response(time, voltage)

    assert report["schema"] == "n2s.vendor-tia-transient-summary/v1"
    assert report["final_output_voltage_v"] == pytest.approx(-1.0)
    assert report["peak_absolute_output_voltage_v"] == pytest.approx(1.1)
    assert report["overshoot_percent"] == pytest.approx(10.0)
    assert report["settling_time_s"] == pytest.approx(4e-6)


def test_vendor_tia_transient_summary_rejects_nonsettling_or_invalid_data():
    from n2s.backend.pcb_frontend import summarize_vendor_tia_transient_response

    with pytest.raises(ValueError, match="strictly increasing"):
        summarize_vendor_tia_transient_response(
            np.array([0.0, 1.0, 1.0]),
            np.array([0.0, -0.5, -1.0]),
        )
    with pytest.raises(ValueError, match="non-zero"):
        summarize_vendor_tia_transient_response(
            np.array([0.0, 1.0, 2.0]),
            np.zeros(3),
        )



def test_feedback_resistor_thermal_noise_estimate_and_scaling():
    from n2s.backend.pcb_frontend import estimate_feedback_resistor_thermal_noise

    result = estimate_feedback_resistor_thermal_noise(10_000.0, 20_000.0)
    assert result["schema"] == "n2s.feedback-resistor-thermal-noise/v1"
    assert result["output_voltage_noise_density_v_per_sqrt_hz"] == pytest.approx(
        (4 * 1.380649e-23 * 300.0 * 10_000.0) ** 0.5
    )
    assert result["integrated_output_voltage_noise_rms_v"] == pytest.approx(
        result["output_voltage_noise_density_v_per_sqrt_hz"] * 20_000.0**0.5
    )
    doubled_r = estimate_feedback_resistor_thermal_noise(40_000.0, 20_000.0)
    assert doubled_r["output_voltage_noise_density_v_per_sqrt_hz"] == pytest.approx(
        2 * result["output_voltage_noise_density_v_per_sqrt_hz"]
    )
    assert doubled_r["equivalent_input_current_noise_density_a_per_sqrt_hz"] == pytest.approx(
        result["equivalent_input_current_noise_density_a_per_sqrt_hz"] / 2
    )
    assert "not total TIA noise" in result["scope"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"resistance_ohm": 0.0, "bandwidth_hz": 1.0},
        {"resistance_ohm": 1.0, "bandwidth_hz": 0.0},
        {"resistance_ohm": float("nan"), "bandwidth_hz": 1.0},
        {"resistance_ohm": 1.0, "bandwidth_hz": 1.0, "temperature_k": -1.0},
    ],
)
def test_feedback_resistor_thermal_noise_rejects_invalid_inputs(kwargs):
    from n2s.backend.pcb_frontend import estimate_feedback_resistor_thermal_noise

    with pytest.raises(ValueError, match="finite and positive"):
        estimate_feedback_resistor_thermal_noise(**kwargs)


def test_standalone_vendor_tia_report_records_exact_model_provenance(tmp_path):
    import hashlib
    from n2s.backend.pcb_frontend import generate_vendor_opamp_tia_characterization_deck

    model = tmp_path / "vendor.lib"
    model.write_bytes(b".subckt TESTAMP inp inn vplus vminus out\n.ends TESTAMP\n")
    _deck, report = generate_vendor_opamp_tia_characterization_deck(
        str(model), "TESTAMP"
    )
    assert report["model_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
    assert report["model_size_bytes"] == model.stat().st_size
    assert report["model_provenance"].startswith("SHA-256")

def test_loop_gain_summary_reports_stable_single_pole_margins():
    from n2s.backend.pcb_frontend import summarize_loop_gain_response

    frequency = np.logspace(-2, 4, 601)
    return_ratio = 10.0 / (1.0 + 1j * frequency / 10.0)
    report = summarize_loop_gain_response(frequency, return_ratio)

    assert report["schema"] == "n2s.loop-gain-margin-summary/v1"
    assert len(report["gain_crossovers"]) == 1
    assert report["worst_phase_margin_deg"] == pytest.approx(95.7, abs=1.0)
    assert report["phase_crossovers"] == []
    assert report["gain_crossover_in_measured_range"] is True
    assert "does not perform" in report["limitations"][0]


def test_loop_gain_summary_detects_negative_phase_margin():
    from n2s.backend.pcb_frontend import summarize_loop_gain_response

    frequency = np.logspace(-2, 5, 1401)
    s1 = 1.0 + 1j * frequency / 1.0
    s2 = 1.0 + 1j * frequency / 10.0
    s3 = 1.0 + 1j * frequency / 100.0
    return_ratio = 1e6 / (s1 * s2 * s3)
    report = summarize_loop_gain_response(frequency, return_ratio)

    assert report["gain_crossovers"]
    assert report["worst_phase_margin_deg"] < 0.0
    assert report["phase_crossovers"]
    assert report["worst_gain_margin_db"] < 0.0


def test_loop_gain_summary_does_not_duplicate_exact_sample_crossovers():
    from n2s.backend.pcb_frontend import summarize_loop_gain_response

    frequency = np.array([1.0, 10.0, 100.0])
    # Both 0 dB and -180 degrees occur exactly at the middle sample.
    return_ratio = np.array([
        2.0 * np.exp(1j * np.deg2rad(-90.0)),
        1.0 * np.exp(1j * np.deg2rad(-180.0)),
        0.5 * np.exp(1j * np.deg2rad(-270.0)),
    ])
    report = summarize_loop_gain_response(frequency, return_ratio)

    assert len(report["gain_crossovers"]) == 1
    assert report["gain_crossovers"][0]["frequency_hz"] == pytest.approx(10.0)
    assert report["gain_crossovers"][0]["phase_margin_deg"] == pytest.approx(0.0)
    assert len(report["phase_crossovers"]) == 1
    assert report["phase_crossovers"][0]["frequency_hz"] == pytest.approx(10.0)
    assert report["phase_crossovers"][0]["gain_margin_db"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("frequency", "return_ratio", "message"),
    [
        ([1.0, 2.0], [1 + 0j, 0.5 + 0j], "at least three"),
        ([1.0, 2.0, 3.0], [1 + 0j, complex(float("nan"), 0), 0.2 + 0j], "finite"),
        ([1.0, 2.0, 2.0], [2 + 0j, 1 + 0j, 0.5 + 0j], "strictly increasing"),
        ([1.0, 2.0, 3.0], [1 + 0j, 0j, 0.2 + 0j], "non-zero"),
    ],
)
def test_loop_gain_summary_rejects_invalid_samples(frequency, return_ratio, message):
    from n2s.backend.pcb_frontend import summarize_loop_gain_response

    with pytest.raises(ValueError, match=message):
        summarize_loop_gain_response(np.asarray(frequency), np.asarray(return_ratio))

