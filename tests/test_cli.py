import json

import numpy as np
import torch
from torch import nn

from n2s.cli import _demo, _quantize_ir, _verilog_ir
from n2s.export import export_json
from n2s.frontend.pytorch import from_pytorch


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
