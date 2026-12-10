import json

import torch
from torch import nn

from n2s.cli import _quantize_ir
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
