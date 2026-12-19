"""Compile affine Linear layers into per-layer differential copper PCB prototypes.

This backend emits physical copper-matrix artifacts for each Linear node.
Biases are represented by an additional constant-one input column. Nonlinear
operators are explicitly reported as unmapped; this is not a complete network
hardware compiler or a replacement for activation circuits.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from n2s.ir import ModelGraph, validate_graph
from .pcb_copper import encode_fixed_weight_matrix
from .pcb_route import build_resistor_routes, write_resistor_route_artifacts
from .pcb_bus import build_bus_routes
from .pcb_kicad import write_kicad_pcb


def compile_linear_layers_to_pcb(
    graph: ModelGraph,
    output_dir: str | Path,
    *,
    copper_thickness_um: float = 35.0,
    cell_width_mm: float = 25.0,
    cell_height_mm: float = 25.0,
    electrical_net_ties: bool = True,
) -> dict[str, Any]:
    """Generate one copper-matrix PCB prototype for each affine Linear node.

    The input to each board is the layer input plus a constant-one channel when
    the layer has a bias. Layer-to-layer wiring, activation functions, input
    drivers, TIAs, ADCs and inter-board connectors are not generated.
    """
    validate_graph(graph)
    if not graph.nodes:
        raise ValueError("Graph contains no nodes to compile.")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    layers: list[dict[str, Any]] = []
    unmapped_ops: list[dict[str, Any]] = []
    linear_index = 0
    for node_index, node in enumerate(graph.nodes):
        if node.op_type != "Linear":
            unmapped_ops.append({
                "node_index": node_index,
                "node_name": node.name,
                "op_type": node.op_type,
                "reason": "No physical implementation is generated for this operator.",
            })
            continue
        if len(node.parameters) not in (1, 2):
            raise ValueError(
                f"Linear node {node.name!r} must reference weight and optional bias parameters."
            )
        weight_name = node.parameters[0]
        if weight_name not in graph.parameters:
            raise ValueError(f"Linear node {node.name!r} references missing weight {weight_name!r}.")
        weights = np.asarray(graph.parameters[weight_name].values, dtype=np.float64)
        if weights.ndim != 2:
            raise ValueError(f"Linear weight {weight_name!r} must be a rank-2 [out,in] matrix.")
        bias_name = node.parameters[1] if len(node.parameters) == 2 else None
        bias = None
        if bias_name is not None:
            if bias_name not in graph.parameters:
                raise ValueError(f"Linear node {node.name!r} references missing bias {bias_name!r}.")
            bias = np.asarray(graph.parameters[bias_name].values, dtype=np.float64)
            if bias.ndim != 1 or bias.shape[0] != weights.shape[0]:
                raise ValueError(
                    f"Linear bias {bias_name!r} must have shape ({weights.shape[0]},)."
                )
            if not np.all(np.isfinite(bias)):
                raise ValueError(f"Linear bias {bias_name!r} contains NaN or infinity.")

        if bias is not None:
            matrix = np.concatenate((weights, bias[:, np.newaxis]), axis=1)
        else:
            matrix = weights
        if not np.all(np.isfinite(matrix)):
            raise ValueError(f"Linear weights for {node.name!r} contain NaN or infinity.")

        linear_index += 1
        layer_dir = destination / f"layer_{linear_index:03d}_{node.name}"
        layer_dir.mkdir(parents=True, exist_ok=True)
        design = encode_fixed_weight_matrix(
            matrix,
            copper_thickness_um=copper_thickness_um,
            cell_width_mm=cell_width_mm,
            cell_height_mm=cell_height_mm,
        )
        (layer_dir / "copper_design.json").write_text(
            json.dumps(design, indent=2) + "\n", encoding="utf-8"
        )
        routes = write_resistor_route_artifacts(design, layer_dir)
        buses = build_bus_routes(routes)
        (layer_dir / "bus_routes.json").write_text(
            json.dumps(buses, indent=2) + "\n", encoding="utf-8"
        )
        board_path = layer_dir / f"{node.name}.kicad_pcb"
        board_report = write_kicad_pcb(
            routes,
            buses,
            board_path,
            copper_thickness_um=copper_thickness_um,
            electrical_net_ties=electrical_net_ties,
        )
        layer_report = {
            "node_index": node_index,
            "node_name": node.name,
            "input_tensor": node.inputs[0] if node.inputs else None,
            "output_tensor": node.outputs[0] if node.outputs else None,
            "weight_parameter": weight_name,
            "bias_parameter": bias_name,
            "weight_shape_out_in": list(weights.shape),
            "physical_matrix_shape_out_in_plus_bias": list(matrix.shape),
            "bias_encoding": (
                "appended constant-one input column" if bias is not None
                else "no bias column"
            ),
            "input_channels": int(matrix.shape[1]),
            "output_channels": int(matrix.shape[0]),
            "board_directory": layer_dir.name,
            "board_file": str(board_path.relative_to(destination)),
            "physical_trace_count": design["physical_trace_count"],
            "max_abs_weight_error": design["max_abs_weight_error"],
            "rmse_weight_error": design["rmse_weight_error"],
            "bus_validation_passed": all(bool(value) for key, value in buses["validation"].items() if key.startswith(("all_", "different_", "through_"))),
            "kicad_board_validation": board_report["validation"],
            "kicad_geometry_validation_passed": bool(
                board_report["validation"]["all_route_and_bus_geometry_checks_passed"]
                and board_report["validation"]["inter_route_resistor_track_clearance_passed"]
                and board_report["validation"]["resistor_track_to_foreign_endpoint_pad_clearance_passed"]
                and board_report["validation"]["all_endpoint_pads_have_matching_plated_through_hole_geometry"]
            ),
            "limitations": [
                "The appended bias channel requires a physical constant-one voltage input.",
                "The board is one affine matrix stage, not a complete connected multilayer neural network.",
                "Layer output scaling and activation functions must be implemented by external circuitry or another backend.",
                "Copper conductance accuracy is based on the analytical quantized trace model, not field-solver extraction or measurement.",
            ],
        }
        layers.append(layer_report)

    if not layers:
        raise ValueError("Graph contains no Linear nodes to compile into copper matrices.")

    report = {
        "schema": "n2s.pcb-linear-model-compile/v1",
        "model": graph.name,
        "framework": graph.framework,
        "source_ir_version": graph.ir_version,
        "compiler_backend": "differential_copper_matrix_per_linear_layer",
        "linear_layer_count": len(layers),
        "unmapped_operator_count": len(unmapped_ops),
        "all_graph_operators_mapped": len(unmapped_ops) == 0,
        "complete_hardware_model": False,
        "bias_encoding": "constant-one input column",
        "layers": layers,
        "unmapped_operators": unmapped_ops,
        "system_level_limitations": [
            "No inter-board or inter-layer wiring is generated.",
            "No ReLU or other nonlinear activation hardware is generated.",
            "No input DAC/driver, output TIA, ADC, clocking, power or protection circuitry is generated.",
            "No complete inference execution or end-to-end electrical equivalence is claimed.",
        ],
    }
    (destination / "pcb_model_compile_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report
