import json
import math

import numpy as np
import pytest
import torch
from torch import nn

from n2s.cli import (
    _analog_spice, _demo, _fixedpoint_ir, _inspect_openlane, _sky130_analog_spice,
    _quantize_ir, _verilog_ir, main,
)
from n2s.export import export_json
from n2s.frontend.pytorch import from_pytorch


def test_pcb_model_cli_generates_per_linear_layer_boards(tmp_path):
    from n2s.cli import _pcb_model_compile

    model = nn.Sequential(nn.Linear(3, 2), nn.ReLU(), nn.Linear(2, 1)).eval()
    graph = from_pytorch(model, torch.randn(1, 3))
    source = export_json(graph, tmp_path / "model.json")
    output = tmp_path / "pcb-model"

    assert _pcb_model_compile(str(source), str(output)) == 0

    report = json.loads(
        (output / "pcb_model_compile_report.json").read_text(encoding="utf-8")
    )
    assert report["linear_layer_count"] == 2
    assert report["unmapped_operator_count"] == 1
    assert report["complete_hardware_model"] is False
    assert len(list(output.glob("layer_*/*.kicad_pcb"))) == 2


def test_quantize_ir_cli_writes_model_and_report(tmp_path):
    model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2)).eval()
    graph = from_pytorch(model, torch.randn(1, 3))
    source = export_json(graph, tmp_path / "model.json")
    output = tmp_path / "quantized"
    assert _quantize_ir(str(source), str(output), 8, True) == 0
    artifact = json.loads((output / "quantized_model.json").read_text())
    report = json.loads((output / "quantization_report.json").read_text())
    assert artifact["schema"] == "n2s.quantized-model/v1"
    assert report["bits"] == 8
    assert report["quantized_parameter_count"] == 2


def test_verilog_ir_cli_writes_rtl_and_reports(tmp_path):
    model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2)).eval()
    graph = from_pytorch(model, torch.randn(1, 3))
    source = export_json(graph, tmp_path / "model.json")
    calibration_path = tmp_path / "calibration.npy"
    np.save(calibration_path, torch.randn(64, 3).numpy())
    output = tmp_path / "rtl"
    assert _verilog_ir(str(source), str(calibration_path), str(output), "demo_top") == 0
    assert "module demo_top (" in (output / "model.sv").read_text()
    fixed = json.loads((output / "fixedpoint_model.json").read_text())
    report = json.loads((output / "verilog_report.json").read_text())
    assert fixed["schema"] == "n2s.fixedpoint-model/v1"
    assert report["module"] == "demo_top"
    assert report["weight_rom_or_ram_inference"] is False
    assert report["simulated"] is False
    sky130 = json.loads((output / "sky130_openlane" / "config.json").read_text())
    assert sky130["DESIGN_NAME"] == "n2s_sky130_top"
    assert (output / "sky130_openlane" / "src" / "n2s_sky130_top.sv").exists()



def test_compact_demo_cli_writes_validated_four_feature_model(tmp_path):
    output = tmp_path / "compact-demo"
    assert _demo(str(output), compact=True) == 0
    model = json.loads((output / "model.json").read_text(encoding="utf-8"))
    validation = json.loads((output / "validation.json").read_text(encoding="utf-8"))
    assert model["inputs"][0]["shape"] == [None, 4]
    assert model["outputs"][0]["shape"] == [None, 2]
    assert validation["passed"] is True



def test_fixedpoint_ir_cli_writes_per_layer_validation_report(tmp_path):
    torch.manual_seed(121)
    model = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 2)).eval()
    graph = from_pytorch(model, torch.randn(1, 4))
    source = export_json(graph, tmp_path / "model.json")
    calibration_path = tmp_path / "calibration.npy"
    validation_path = tmp_path / "validation.npy"
    calibration = np.random.default_rng(17).uniform(-6.0, 6.0, size=(2048, 4)).astype(np.float32)
    np.save(calibration_path, calibration)
    np.save(validation_path, torch.randn(128, 4).numpy())

    output = tmp_path / "fixedpoint"
    assert _fixedpoint_ir(
        str(source), str(calibration_path), str(output),
        str(validation_path), 0.1, 0.1,
    ) == 0

    validation = json.loads(
        (output / "validation_report.json").read_text(encoding="utf-8")
    )
    assert validation["dataset"] == "independent_validation"
    assert validation["samples"] == 128
    assert validation["layers"][0]["op_type"] == "Input"
    assert validation["layers"][-1]["op_type"] == "Linear"



def test_analog_spice_cli_writes_deck_and_mapping_report(tmp_path):
    model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2)).eval()
    graph = from_pytorch(model, torch.randn(1, 3))
    source = export_json(graph, tmp_path / "model.json")
    input_path = tmp_path / "input.npy"
    np.save(input_path, np.array([0.25, -0.5, 0.75], dtype=np.float32))
    output = tmp_path / "analog"

    assert _analog_spice(
        str(source), str(input_path), str(output),
        1e-6, 1e-4, 0.1, False,
    ) == 0
    assert (output / "analog_model.cir").exists()
    report = json.loads(
        (output / "analog_report.json").read_text(encoding="utf-8")
    )
    assert report["backend"] == "ideal_differential_conductance_crossbar"
    assert report["simulation_performed"] is False
    assert len(report["layers"]) == 3



def test_inspect_openlane_cli_writes_json_report(tmp_path):
    design_dir = tmp_path / "design"
    run_dir = design_dir / "runs" / "RUN_CLI"
    final_dir = run_dir / "final"
    (final_dir / "gds").mkdir(parents=True)
    (final_dir / "gds" / "chip.gds").write_bytes(b"GDS")
    (final_dir / "metrics.json").write_text(
        json.dumps({"timing__setup__ws": -0.1}), encoding="utf-8"
    )
    output = tmp_path / "reports" / "inspection.json"

    assert _inspect_openlane(str(design_dir), None, str(output)) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["run_tag"] == "RUN_CLI"
    assert report["gds_generated"] is True
    assert report["signoff_verified"] is False



def test_calibrate_analog_device_cli_parses_fixed_instance_parameters(tmp_path, monkeypatch, capsys):
    from n2s.cli import _calibrate_analog_device

    observed = {}

    def fake_calibrate(model_file, output_dir, **kwargs):
        observed["model_file"] = model_file
        observed["output_dir"] = output_dir
        observed.update(kwargs)
        return {"schema": "n2s.analog-device-calibration/v1", "simulation_performed": True}

    monkeypatch.setattr(
        "n2s.backend.spice.calibrate_conductance_device", fake_calibrate
    )
    result = _calibrate_analog_device(
        "device.spice",
        str(tmp_path / "calibration"),
        "test_device",
        "length",
        [5.0, 10.0, 20.0],
        0.1,
        ["0"],
        ["width=0.35", "temp=27"],
        "tt",
    )
    assert result == 0
    assert observed["fixed_parameters"] == {"width": 0.35, "temp": 27.0}
    assert observed["subcircuit"] == "test_device"
    assert observed["parameter_values"] == [5.0, 10.0, 20.0]
    assert "analog-device-calibration/v1" in capsys.readouterr().out


def test_calibrate_analog_device_cli_rejects_malformed_fixed_parameter(tmp_path):
    from n2s.cli import _calibrate_analog_device

    with pytest.raises(ValueError, match="key=value"):
        _calibrate_analog_device(
            "device.spice",
            str(tmp_path),
            "test_device",
            "length",
            [5.0, 10.0],
            0.1,
            [],
            ["not-an-assignment"],
            None,
        )



def _make_fake_sky130_pdk(root):
    pdk = root / "sky130A"
    library_dir = pdk / "libs.tech" / "ngspice"
    primitive_dir = pdk / "libs.ref" / "sky130_fd_pr" / "spice"
    library_dir.mkdir(parents=True)
    primitive_dir.mkdir(parents=True)
    (library_dir / "sky130.lib.spice").write_text(
        ".lib tt\n.endl tt\n", encoding="utf-8"
    )
    return pdk


def test_sky130_analog_spice_cli_writes_deck_and_report(tmp_path):
    model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2)).eval()
    graph = from_pytorch(model, torch.randn(1, 3))
    source = export_json(graph, tmp_path / "model.json")
    input_path = tmp_path / "input.npy"
    np.save(input_path, np.asarray([0.1, -0.2, 0.3], dtype=np.float32))
    _make_fake_sky130_pdk(tmp_path)
    output = tmp_path / "sky130-analog"

    assert _sky130_analog_spice(
        str(source), str(input_path), str(tmp_path), str(output),
        "tt", 10e-6, 100e-6, 0.1, 0.69, 300.0, False,
    ) == 0
    assert (output / "sky130_analog_model.cir").is_file()
    report = json.loads(
        (output / "sky130_analog_report.json").read_text(encoding="utf-8")
    )
    assert report["resistor_model"] == "sky130_fd_pr__res_high_po"
    assert report["simulation_performed"] is False
    assert report["resistor_count"] == 40
    assert report["max_resistor_current_density_ua_per_um"] < 100


def test_sky130_analog_spice_cli_simulates_and_compares_output(tmp_path, monkeypatch):
    model = nn.Sequential(nn.Linear(3, 2)).eval()
    graph = from_pytorch(model, torch.randn(1, 3))
    source = export_json(graph, tmp_path / "model.json")
    input_path = tmp_path / "input.npy"
    np.save(input_path, np.asarray([[0.1, -0.2, 0.3]], dtype=np.float32))
    _make_fake_sky130_pdk(tmp_path)
    output = tmp_path / "sky130-analog"

    def fake_run_ngspice(deck_path, output_dir):
        report = json.loads(
            (output_dir / "sky130_analog_report.json").read_text(encoding="utf-8")
        )
        voltages = {
            name: float(value) * 0.1
            for name, value in zip(
                report["output_nodes"], report["reference_output"]
            )
        }
        return {
            "schema": "n2s.ngspice-run-report/v1",
            "simulation_performed": True,
            "all_output_voltages_parsed": True,
            "output_nodes": report["output_nodes"],
            "output_voltages": voltages,
        }

    monkeypatch.setattr("n2s.backend.spice.run_ngspice", fake_run_ngspice)
    assert _sky130_analog_spice(
        str(source), str(input_path), str(tmp_path), str(output),
        "tt", 10e-6, 100e-6, 0.1, 0.69, 300.0, True,
    ) == 0
    simulation = json.loads(
        (output / "sky130_ngspice_report.json").read_text(encoding="utf-8")
    )
    assert simulation["numerical_validation"]["passed"] is True



def test_sky130_analog_spice_parser_accepts_output_directory(tmp_path, monkeypatch):
    observed = {}

    def fake_sky130_command(*args):
        observed["args"] = args
        return 0

    monkeypatch.setattr("n2s.cli._sky130_analog_spice", fake_sky130_command)
    monkeypatch.setattr(
        "sys.argv",
        [
            "n2s",
            "sky130-analog-spice",
            "model.json",
            "input.npy",
            "--pdk-root",
            str(tmp_path / "pdk"),
            "--corner",
            "tt",
            "--simulate",
            "--output",
            str(tmp_path / "analog-output"),
        ],
    )
    with pytest.raises(SystemExit) as raised:
        main()
    assert raised.value.code == 0
    assert observed["args"][0:3] == (
        "model.json",
        "input.npy",
        str(tmp_path / "pdk"),
    )
    assert observed["args"][3] == str(tmp_path / "analog-output")
    assert observed["args"][-1] is True



def test_pcb_copper_cli_simulates_distributed_bus_and_integrated_frontend(tmp_path, monkeypatch):
    from pathlib import Path
    from n2s.cli import _pcb_copper_prototype

    output = tmp_path / "pcb-copper"
    reference = [0.012, -0.008]

    def fake_write(weights, input_vector, output_dir, **options):
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        for name in (
            "matrix.spice", "frontend.spice",
            "matrix_with_bus_parasitics.spice",
            "matrix_with_bus_and_frontend.spice",
        ):
            (destination / name).write_text(".end\\n", encoding="utf-8")
        (destination / "bus_aware_simulation_report.json").write_text(
            json.dumps({"schema": "n2s.pcb-bus-aware-spice/v1"}), encoding="utf-8"
        )
        (destination / "bus_frontend_report.json").write_text(
            json.dumps({
                "schema": "n2s.pcb-bus-finite-gain-frontend/v1",
                "output_nodes": ["out_diff_0", "out_diff_1"],
            }), encoding="utf-8"
        )
        return {
            "schema": "n2s.pcb-copper-prototype/v1",
            "matrix_shape": [2, 2],
            "physical_trace_count": 8,
            "max_abs_weight_error": 0.0,
            "rmse_weight_error": 0.0,
            "electrical_reference": {
                "expected_output_volts_from_quantized_geometry": reference,
            },
            "frontend_reference": {
                "ideal_quantized_geometry_reference_output_v": reference,
            },
        }

    calls = []

    def fake_run(deck_path, output_dir):
        name = Path(deck_path).name
        calls.append(name)
        nodes = (
            ["out_0", "out_1"]
            if name in ("matrix.spice", "matrix_with_bus_parasitics.spice")
            else ["out_diff_0", "out_diff_1"]
        )
        return {
            "schema": "n2s.ngspice-run-report/v1",
            "simulation_performed": True,
            "all_output_voltages_parsed": True,
            "output_nodes": nodes,
            "output_voltages": dict(zip(nodes, reference)),
        }

    monkeypatch.setattr("n2s.backend.pcb_copper.write_pcb_copper_prototype", fake_write)
    monkeypatch.setattr("n2s.backend.spice.run_ngspice", fake_run)

    weights_path = tmp_path / "weights.npy"
    input_path = tmp_path / "input.npy"
    np.save(weights_path, np.eye(2, dtype=np.float64))
    np.save(input_path, np.asarray([0.5, -0.5], dtype=np.float64))

    assert _pcb_copper_prototype(
        str(weights_path), str(input_path), str(output),
        35.0, 25.0, 25.0, 0.15, 1.5, True,
    ) == 0

    assert calls == [
        "matrix.spice", "frontend.spice",
        "matrix_with_bus_parasitics.spice",
        "matrix_with_bus_and_frontend.spice",
    ]
    for case in ("distributed_copper_simulation", "distributed_copper_with_frontend_simulation"):
        result = json.loads((output / case / "simulation_report.json").read_text())
        assert result["simulation_performed"] is True
        assert result["qualification_status"].startswith("Exploratory")


def test_serpentine_run_count_uses_actual_path_length_feasibility():
    from n2s.backend.pcb_route import _make_serpentine

    points = _make_serpentine(
        target_length_mm=443.6,
        trace_width_mm=0.4,
        lane_x_mm=25.0,
        lane_width_mm=12.425,
        cell_y_mm=0.0,
        cell_height_mm=25.0,
        spacing_mm=0.15,
        edge_clearance_mm=1.0,
    )
    measured = sum(
        math.hypot(b[0] - a[0], b[1] - a[1])
        for a, b in zip(points, points[1:])
    )
    assert measured == pytest.approx(443.6, abs=1e-7)
    y_values = [point[1] for point in points]
    assert min(y_values) >= 1.0 + 0.2 - 1e-8
    assert max(y_values) <= 25.0 - 1.0 - 0.2 + 1e-8
    assert len([point for point in points if point[0] == points[0][0]]) >= 1
