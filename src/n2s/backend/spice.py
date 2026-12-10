"""Ideal differential-conductance crossbar and ngspice deck generation.

This backend is an architectural/reference model. It uses ideal resistors,
ideal voltage clamps at crossbar summing nodes, and behavioral sources for
ReLU and transimpedance conversion. It is not a foundry device model.
"""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from n2s.ir import ModelGraph, validate_graph
from n2s.validation import evaluate_numpy


def _identifier(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_]", "_", value) or "n2s"
    if result[0].isdigit():
        result = "n2s_" + result
    return result


def _number(value: float) -> str:
    if not math.isfinite(float(value)):
        raise ValueError("SPICE values must be finite.")
    return f"{float(value):.12g}"


def map_weight_to_conductances(
    weight: float,
    *,
    g_min: float,
    g_max: float,
    max_abs_weight: float,
) -> tuple[float, float, float]:
    """Map a signed weight to a differential conductance pair.

    The effective weight is encoded as G_positive - G_negative. Each side
    retains a common-mode G_min baseline; the largest-magnitude weight in a
    layer reaches G_max on one side.
    """
    for name, value in (("g_min", g_min), ("g_max", g_max), ("max_abs_weight", max_abs_weight)):
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")
    if g_min <= 0 or g_max <= g_min:
        raise ValueError("Conductances must satisfy 0 < g_min < g_max.")
    if max_abs_weight < 0:
        raise ValueError("max_abs_weight must be non-negative.")
    value = float(weight)
    if not math.isfinite(value):
        raise ValueError("Weights must be finite.")
    if abs(value) > max_abs_weight + max(max_abs_weight, 1.0) * 1e-12:
        raise ValueError("Weight magnitude exceeds max_abs_weight.")
    scale = (g_max - g_min) / max_abs_weight if max_abs_weight else (g_max - g_min)
    positive = g_min + max(value, 0.0) * scale
    negative = g_min + max(-value, 0.0) * scale
    tolerance = max(g_max, 1.0) * 1e-12
    if positive > g_max + tolerance or negative > g_max + tolerance:
        raise ValueError("Weight magnitude exceeds the configured layer conductance range.")
    return float(positive), float(negative), float(scale)


def generate_spice(
    graph: ModelGraph,
    input_data: np.ndarray,
    *,
    g_min: float = 1e-6,
    g_max: float = 1e-4,
    v_ref: float = 0.1,
) -> tuple[str, dict[str, Any]]:
    """Generate an ideal end-to-end SPICE deck for a sequential dense graph.

    One real-valued input sample is encoded as input voltage V_ref*x. Each
    Linear layer is implemented as a differential resistive crossbar with an
    ideal virtual-ground summing node, bias current injection, and a behavioral
    transimpedance source. ReLU uses an ideal behavioral source.
    """
    validate_graph(graph)
    if len(graph.inputs) != 1 or len(graph.outputs) != 1:
        raise NotImplementedError("SPICE crossbar generation requires one graph input and one output.")
    input_spec = graph.inputs[0]
    output_spec = graph.outputs[0]
    if len(input_spec.shape) != 2 or len(output_spec.shape) != 2:
        raise NotImplementedError("SPICE crossbar generation requires rank-2 [batch, features] tensors.")
    if not isinstance(input_spec.shape[1], int) or input_spec.shape[1] <= 0:
        raise ValueError("Input feature dimension must be known and positive.")
    if input_spec.shape[0] not in (None, 1):
        raise NotImplementedError("SPICE deck generation supports a single sample.")
    if not math.isfinite(v_ref) or v_ref <= 0:
        raise ValueError("v_ref must be finite and positive.")
    if not math.isfinite(g_min) or not math.isfinite(g_max) or g_min <= 0 or g_max <= g_min:
        raise ValueError("Conductances must satisfy 0 < g_min < g_max.")

    samples = np.asarray(input_data, dtype=np.float64)
    if samples.ndim == 1:
        samples = samples.reshape(1, -1)
    if samples.ndim != 2 or samples.shape[0] != 1:
        raise ValueError("input_data must be one feature vector or a batch containing exactly one sample.")
    if samples.shape[1] != input_spec.shape[1]:
        raise ValueError(
            f"Input has {samples.shape[1]} features; expected {input_spec.shape[1]}."
        )
    if not np.all(np.isfinite(samples)):
        raise ValueError("input_data contains NaN or infinity.")

    graph_input_name = input_spec.name
    tensor_nodes: dict[str, list[str]] = {
        graph_input_name: [f"n2s_input_{index}" for index in range(samples.shape[1])]
    }
    lines = [
        "* Neural2Silicon ideal differential-conductance crossbar.",
        "* Architecture-level SPICE deck; not a foundry PDK/device model.",
        "* Positive and negative conductance arrays encode signed weights.",
        "* Summing nodes are ideal virtual grounds; B sources implement ideal TIAs/ReLU.",
        ".option numdgt=12",
        ".temp 27",
        "",
    ]
    for index, value in enumerate(samples[0]):
        node_name = tensor_nodes[graph_input_name][index]
        lines.append(f"V_N2S_INPUT_{index} {node_name} 0 DC {_number(v_ref * value)}")
    lines.append("")

    current_tensor = graph_input_name
    layer_reports: list[dict[str, Any]] = []

    for layer_index, node in enumerate(graph.nodes):
        if len(node.inputs) != 1 or node.inputs[0] != current_tensor or len(node.outputs) != 1:
            raise NotImplementedError(
                "SPICE crossbar generation requires a strictly sequential single-input graph."
            )
        input_nodes = tensor_nodes[current_tensor]
        output_nodes: list[str] = []

        if node.op_type == "Linear":
            if not node.parameters:
                raise ValueError(f"Linear node {node.name!r} has no weight parameter.")
            weight_parameter = graph.parameters[node.parameters[0]]
            weights = np.asarray(weight_parameter.values, dtype=np.float64)
            if weights.ndim != 2 or weights.shape[1] != len(input_nodes):
                raise ValueError(f"Weight matrix shape is invalid for Linear node {node.name!r}.")
            output_features, input_features = weights.shape
            if not np.all(np.isfinite(weights)):
                raise ValueError(f"Weight matrix for {node.name!r} contains NaN or infinity.")

            bias = np.zeros(output_features, dtype=np.float64)
            if node.attributes.get("has_bias", False):
                if len(node.parameters) < 2:
                    raise ValueError(f"Linear node {node.name!r} declares bias but has none.")
                bias_parameter = graph.parameters[node.parameters[1]]
                bias = np.asarray(bias_parameter.values, dtype=np.float64).reshape(-1)
                if bias.size != output_features or not np.all(np.isfinite(bias)):
                    raise ValueError(f"Bias vector is invalid for Linear node {node.name!r}.")

            max_abs_weight = float(np.max(np.abs(weights))) if weights.size else 0.0
            conductance_scale = (
                (g_max - g_min) / max_abs_weight
                if max_abs_weight > 0
                else (g_max - g_min)
            )
            tia_resistance = 1.0 / conductance_scale
            node_id = _identifier(node.name)
            for output_index in range(output_features):
                sum_positive = f"n2s_l{layer_index}_n{output_index}_sum_p"
                sum_negative = f"n2s_l{layer_index}_n{output_index}_sum_n"
                v_sum_positive = f"V_N2S_L{layer_index}_N{output_index}_SUM_P"
                v_sum_negative = f"V_N2S_L{layer_index}_N{output_index}_SUM_N"
                lines.append(f"{v_sum_positive} {sum_positive} 0 DC 0")
                lines.append(f"{v_sum_negative} {sum_negative} 0 DC 0")

                for input_index in range(input_features):
                    weight = float(weights[output_index, input_index])
                    g_positive, g_negative, _ = map_weight_to_conductances(
                        weight,
                        g_min=g_min,
                        g_max=g_max,
                        max_abs_weight=max_abs_weight,
                    )
                    positive_resistance = 1.0 / g_positive
                    negative_resistance = 1.0 / g_negative
                    input_node = input_nodes[input_index]
                    lines.append(
                        f"R_N2S_L{layer_index}_N{output_index}_I{input_index}_P "
                        f"{input_node} {sum_positive} {_number(positive_resistance)}"
                    )
                    lines.append(
                        f"R_N2S_L{layer_index}_N{output_index}_I{input_index}_N "
                        f"{input_node} {sum_negative} {_number(negative_resistance)}"
                    )

                bias_current = float(v_ref * conductance_scale * bias[output_index])
                if bias_current > 0:
                    lines.append(
                        f"I_N2S_L{layer_index}_N{output_index}_BIAS_P "
                        f"0 {sum_positive} DC {_number(bias_current)}"
                    )
                elif bias_current < 0:
                    lines.append(
                        f"I_N2S_L{layer_index}_N{output_index}_BIAS_N "
                        f"0 {sum_negative} DC {_number(-bias_current)}"
                    )

                output_node = f"n2s_{node_id}_out_{output_index}"
                lines.append(
                    f"B_N2S_L{layer_index}_N{output_index}_TIA {output_node} 0 "
                    f"V = {{{_number(tia_resistance)} * "
                    f"(I({v_sum_positive}) - I({v_sum_negative}))}}"
                )
                output_nodes.append(output_node)

            layer_reports.append(
                {
                    "node_name": node.name,
                    "op_type": node.op_type,
                    "input_features": input_features,
                    "output_features": output_features,
                    "max_abs_weight": max_abs_weight,
                    "conductance_scale_siemens_per_weight": float(conductance_scale),
                    "g_min_siemens": float(g_min),
                    "g_max_siemens": float(g_max),
                    "transimpedance_resistance_ohm": float(tia_resistance),
                    "bias_current_source_count": int(np.count_nonzero(bias)),
                    "weight_count": int(weights.size),
                }
            )

        elif node.op_type == "ReLU":
            for feature_index, input_node in enumerate(input_nodes):
                output_node = f"n2s_{_identifier(node.name)}_relu_{feature_index}"
                lines.append(
                    f"B_N2S_L{layer_index}_RELU_{feature_index} {output_node} 0 "
                    f"V = {{max(V({input_node}), 0)}}"
                )
                output_nodes.append(output_node)
            layer_reports.append(
                {
                    "node_name": node.name,
                    "op_type": node.op_type,
                    "features": len(input_nodes),
                    "implementation": "ideal_behavioral_max",
                }
            )

        elif node.op_type == "Identity":
            for feature_index, input_node in enumerate(input_nodes):
                output_node = f"n2s_{_identifier(node.name)}_identity_{feature_index}"
                lines.append(
                    f"E_N2S_L{layer_index}_IDENTITY_{feature_index} "
                    f"{output_node} 0 {input_node} 0 1"
                )
                output_nodes.append(output_node)
            layer_reports.append(
                {
                    "node_name": node.name,
                    "op_type": node.op_type,
                    "features": len(input_nodes),
                    "implementation": "ideal_voltage_follower",
                }
            )

        elif node.op_type == "Flatten":
            attributes = node.attributes or {}
            start = int(attributes.get("start_dim", 1))
            end = int(attributes.get("end_dim", -1))
            if end < 0:
                end += 2
            if (start, end) != (1, 1):
                raise NotImplementedError("SPICE backend supports only shape-preserving rank-2 Flatten.")
            output_nodes = list(input_nodes)
            layer_reports.append(
                {
                    "node_name": node.name,
                    "op_type": node.op_type,
                    "features": len(input_nodes),
                    "implementation": "wiring_alias",
                }
            )

        else:
            raise NotImplementedError(
                f"SPICE crossbar backend does not support operation {node.op_type!r}."
            )

        tensor_nodes[node.outputs[0]] = output_nodes
        current_tensor = node.outputs[0]

    if output_spec.name != current_tensor:
        raise NotImplementedError("SPICE backend requires the graph output to be the final sequential tensor.")
    output_nodes = tensor_nodes[output_spec.name]
    if not isinstance(output_spec.shape[1], int) or len(output_nodes) != output_spec.shape[1]:
        raise ValueError("Final SPICE output width does not match graph output shape.")

    lines.extend(["", ".control", "set noaskquit", "op"])
    for node in output_nodes:
        lines.append(f"print v({node})")
    lines.extend(["quit", ".endc", ".end", ""])

    reference_output = np.asarray(evaluate_numpy(graph, samples), dtype=np.float64)
    report = {
        "schema": "n2s.analog-crossbar-report/v1",
        "model": graph.name,
        "framework": graph.framework,
        "backend": "ideal_differential_conductance_crossbar",
        "input": samples[0].tolist(),
        "input_reference_voltage": float(v_ref),
        "input_voltage_vector": (samples[0] * v_ref).tolist(),
        "reference_output": reference_output.reshape(-1).tolist(),
        "output_voltage_scale": float(v_ref),
        "output_nodes": output_nodes,
        "g_min_siemens": float(g_min),
        "g_max_siemens": float(g_max),
        "layers": layer_reports,
        "simulation_performed": False,
        "limitations": [
            "Ideal resistor/conductance model; no foundry device, variability, parasitic, noise, thermal or endurance model.",
            "Ideal virtual-ground summing nodes and behavioral transimpedance sources are architectural abstractions.",
            "ReLU uses an ideal behavioral max source, not a transistor-level activation circuit.",
            "This is a one-sample operating-point deck, not a transient, corner, Monte Carlo or tapeout signoff flow.",
            "A suitable PDK and calibrated compact device models are required for meaningful silicon predictions.",
        ],
    }
    return "\n".join(lines), report


def run_ngspice(
    deck_path: str | Path,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run ngspice in batch mode and preserve its console output."""
    executable = shutil.which("ngspice")
    if executable is None:
        raise RuntimeError("ngspice was not found. Install ngspice or run deck generation without --simulate.")
    deck = Path(deck_path).expanduser().resolve()
    if not deck.is_file():
        raise FileNotFoundError(f"SPICE deck does not exist: {deck}")
    destination = Path(output_dir).expanduser().resolve() if output_dir is not None else deck.parent
    destination.mkdir(parents=True, exist_ok=True)
    log_path = destination / "ngspice.log"
    completed = subprocess.run(
        [executable, "-b", str(deck)],
        cwd=destination,
        capture_output=True,
        text=True,
        check=False,
    )
    log_path.write_text(
        completed.stdout + ("\nSTDERR:\n" + completed.stderr if completed.stderr else ""),
        encoding="utf-8",
    )
    deck_text = deck.read_text(encoding="utf-8")
    output_nodes = re.findall(
        r"(?im)^\s*print\s+v\(\s*([^)]+?)\s*\)\s*$", deck_text
    )
    console_text = completed.stdout + "\n" + completed.stderr
    output_voltages: dict[str, float] = {}
    for node in output_nodes:
        match = re.search(
            rf"(?im)^\s*v\(\s*{re.escape(node)}\s*\)\s*=\s*"
            rf"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
            console_text,
        )
        if match:
            output_voltages[node] = float(match.group(1))
    report = {
        "schema": "n2s.ngspice-run-report/v1",
        "tool": "ngspice",
        "command": [executable, "-b", str(deck)],
        "deck": str(deck),
        "log": str(log_path),
        "exit_code": int(completed.returncode),
        "simulation_performed": completed.returncode == 0,
        "output_nodes": output_nodes,
        "output_voltages": output_voltages,
        "all_output_voltages_parsed": len(output_voltages) == len(output_nodes),
    }
    (destination / "ngspice_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    if completed.returncode != 0:
        tail = (completed.stdout + "\n" + completed.stderr)[-6000:]
        raise RuntimeError(
            f"ngspice returned exit code {completed.returncode}. See {log_path}.\n{tail}"
        )
    return report
