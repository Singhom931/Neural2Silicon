import json

import numpy as np
import torch
from torch import nn

from n2s.backend.pcb_model import compile_linear_layers_to_pcb
from n2s.frontend.pytorch import from_pytorch


def test_compile_linear_layers_to_copper_boards_with_explicit_bias_and_activation_gaps(tmp_path):
    torch.manual_seed(31)
    model = nn.Sequential(
        nn.Linear(3, 2, bias=True),
        nn.ReLU(),
        nn.Linear(2, 1, bias=True),
    ).eval()
    graph = from_pytorch(model, torch.randn(1, 3))

    report = compile_linear_layers_to_pcb(graph, tmp_path)

    assert report["schema"] == "n2s.pcb-linear-model-compile/v1"
    assert report["linear_layer_count"] == 2
    assert report["unmapped_operator_count"] == 1
    assert report["complete_hardware_model"] is False
    assert report["unmapped_operators"][0]["op_type"] == "ReLU"

    first, second = report["layers"]
    assert first["weight_shape_out_in"] == [2, 3]
    assert first["physical_matrix_shape_out_in_plus_bias"] == [2, 4]
    assert first["bias_encoding"] == "appended constant-one input column"
    assert second["weight_shape_out_in"] == [1, 2]
    assert second["physical_matrix_shape_out_in_plus_bias"] == [1, 3]
    assert first["bus_validation_passed"]
    assert second["bus_validation_passed"]

    for layer in report["layers"]:
        board = tmp_path / layer["board_file"]
        assert board.is_file()
        assert board.stat().st_size > 0
        layer_dir = board.parent
        design = json.loads((layer_dir / "copper_design.json").read_text())
        routes = json.loads((layer_dir / "resistor_routes.json").read_text())
        buses = json.loads((layer_dir / "bus_routes.json").read_text())
        board_report = json.loads((layer_dir / "kicad_board_report.json").read_text())
        assert design["matrix_shape"] == layer["physical_matrix_shape_out_in_plus_bias"]
        assert routes["trace_count"] == 2 * design["weight_count"]
        assert buses["endpoint_via_count"] == 4 * design["weight_count"]
        assert board_report["validation"]["all_resistor_paths_are_copper_shapes_inside_net_tie_footprints"]
        assert (layer_dir / "N2S.pretty").is_dir()

    persisted = json.loads((tmp_path / "pcb_model_compile_report.json").read_text())
    assert persisted["linear_layer_count"] == 2


def test_compile_linear_layer_without_bias_does_not_add_constant_channel(tmp_path):
    model = nn.Sequential(nn.Linear(3, 2, bias=False)).eval()
    graph = from_pytorch(model, torch.randn(1, 3))

    report = compile_linear_layers_to_pcb(graph, tmp_path)

    layer = report["layers"][0]
    assert layer["bias_parameter"] is None
    assert layer["physical_matrix_shape_out_in_plus_bias"] == [2, 3]
    assert layer["bias_encoding"] == "no bias column"
    assert report["all_graph_operators_mapped"] is True
    assert report["complete_hardware_model"] is False
