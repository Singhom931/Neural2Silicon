"""Ideal differential-conductance crossbar and ngspice deck generation.

This backend is an architectural/reference model. It uses ideal resistors,
ideal voltage clamps at crossbar summing nodes, and behavioral sources for
ReLU and transimpedance conversion. It is not a foundry device model.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from n2s.ir import ModelGraph, validate_graph
from n2s.validation import evaluate_numpy


def _find_ngspice_executable(*, windows: bool | None = None) -> str | None:
    """Find the ngspice CLI executable, preferring the console build on Windows.

    The Windows GUI executable can exit without producing batch-mode output.
    ngspice_con.exe is the console build intended for command-line use.
    """
    if windows is None:
        windows = os.name == "nt"
    candidates = ("ngspice_con", "ngspice") if windows else ("ngspice",)
    for candidate in candidates:
        executable = shutil.which(candidate)
        if executable is not None:
            return executable
    return None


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
    g_min: float | None = None,
    g_max: float | None = None,
    v_ref: float = 0.1,
    device_calibration: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Generate an ideal end-to-end SPICE deck for a sequential dense graph.

    One real-valued input sample is encoded as input voltage V_ref*x. Each
    Linear layer is implemented as a differential resistive crossbar with an
    ideal virtual-ground summing node, bias current injection, and a behavioral
    transimpedance source. ReLU uses an ideal behavioral source. When
    device_calibration is supplied, conductance cells are emitted as instances
    of the calibrated compact subcircuit rather than ideal resistors.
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
    device_spec: dict[str, Any] | None = None
    calibration_conductances: list[float] = []
    calibration_parameters: list[float] = []
    if device_calibration is not None:
        device_spec, calibration_conductances, calibration_parameters = (
            _validate_device_calibration(device_calibration)
        )
        if g_min is None:
            g_min = calibration_conductances[0]
        if g_max is None:
            g_max = calibration_conductances[-1]
        if g_min < calibration_conductances[0] or g_max > calibration_conductances[-1]:
            raise ValueError("Requested conductance range exceeds measured device calibration.")
    else:
        if g_min is None:
            g_min = 1e-6
        if g_max is None:
            g_max = 1e-4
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
        "* Neural2Silicon differential-conductance crossbar.",
        (
            "* Cells instantiated from an externally calibrated compact device model."
            if device_spec is not None
            else "* Architecture-level ideal-resistor reference; not a foundry device model."
        ),
        "* Positive and negative conductance arrays encode signed weights.",
        "* Summing nodes are ideal virtual grounds; B sources implement ideal TIAs/ReLU.",
        ".option numdgt=12",
        ".temp 27",
        "",
    ]
    if device_spec is not None:
        lines.insert(4, _model_include(device_spec["model_file"], device_spec["library_section"]))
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
                    input_node = input_nodes[input_index]
                    if device_spec is None:
                        positive_resistance = 1.0 / g_positive
                        negative_resistance = 1.0 / g_negative
                        lines.append(
                            f"R_N2S_L{layer_index}_N{output_index}_I{input_index}_P "
                            f"{input_node} {sum_positive} {_number(positive_resistance)}"
                        )
                        lines.append(
                            f"R_N2S_L{layer_index}_N{output_index}_I{input_index}_N "
                            f"{input_node} {sum_negative} {_number(negative_resistance)}"
                        )
                    else:
                        for polarity, target_g, sum_node in (
                            ("P", g_positive, sum_positive),
                            ("N", g_negative, sum_negative),
                        ):
                            device_value = float(
                                np.interp(
                                    target_g,
                                    calibration_conductances,
                                    calibration_parameters,
                                )
                            )
                            instance = (
                                f"X_N2S_L{layer_index}_N{output_index}_I{input_index}_{polarity}"
                            )
                            pins = [input_node, sum_node, *device_spec["tie_nodes"]]
                            parameters = [
                                f"{key}={_number(float(value))}"
                                for key, value in sorted(device_spec["fixed_parameters"].items())
                            ]
                            parameters.append(
                                f"{device_spec['parameter']}={_number(device_value)}"
                            )
                            lines.append(
                                f"{instance} {' '.join(pins)} {device_spec['subcircuit']} "
                                f"{' '.join(parameters)}"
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
                    "device_cell_count": int(weights.size * 2) if device_spec is not None else None,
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
        "backend": (
            "pdk_calibrated_device_crossbar"
            if device_spec is not None
            else "ideal_differential_conductance_crossbar"
        ),
        "device_calibration": (
            {
                "model_file": device_spec["model_file"],
                "subcircuit": device_spec["subcircuit"],
                "parameter": device_spec["parameter"],
                "fixed_parameters": device_spec["fixed_parameters"],
                "tie_nodes": device_spec["tie_nodes"],
                "library_section": device_spec["library_section"],
                "calibration_report": device_calibration.get("report"),
                "conductance_min_siemens": calibration_conductances[0],
                "conductance_max_siemens": calibration_conductances[-1],
            }
            if device_spec is not None
            else None
        ),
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
        "limitations": (
            [
                "The conductance cells use the supplied compact subcircuit at one read voltage and one process corner.",
                "Ideal virtual-ground summing nodes and behavioral transimpedance sources remain architectural abstractions.",
                "ReLU uses an ideal behavioral max source, not a transistor-level activation circuit.",
                "This is a one-sample operating-point deck, not a transient, corner, Monte Carlo or tapeout signoff flow.",
                "Extracted interconnect parasitics and device mismatch are not included unless represented in the supplied model.",
            ]
            if device_spec is not None
            else [
                "Ideal resistor/conductance model; no foundry device, variability, parasitic, noise, thermal or endurance model.",
                "Ideal virtual-ground summing nodes and behavioral transimpedance sources are architectural abstractions.",
                "ReLU uses an ideal behavioral max source, not a transistor-level activation circuit.",
                "This is a one-sample operating-point deck, not a transient, corner, Monte Carlo or tapeout signoff flow.",
                "A suitable PDK and calibrated compact device models are required for meaningful silicon predictions.",
            ]
        ),
    }
    return "\n".join(lines), report


def run_ngspice(
    deck_path: str | Path,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run ngspice in batch mode and preserve its console output."""
    executable = _find_ngspice_executable()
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


def _spice_identifier(value: str, name: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError(f"{name} must be a valid SPICE identifier.")
    return value


def _spice_quote(path: str | Path) -> str:
    return '"' + str(Path(path).expanduser().resolve()).replace('"', r'\"') + '"'


def _model_include(model_file: str | Path, library_section: str | None) -> str:
    quoted = _spice_quote(model_file)
    if library_section:
        section = _spice_identifier(library_section, "library_section")
        return f".lib {quoted} {section}"
    return f".include {quoted}"


def calibrate_conductance_device(
    model_file: str | Path,
    output_dir: str | Path,
    *,
    subcircuit: str,
    parameter: str,
    parameter_values: list[float],
    read_voltage: float = 0.1,
    tie_nodes: list[str] | None = None,
    fixed_parameters: dict[str, float] | None = None,
    library_section: str | None = None,
) -> dict[str, Any]:
    """Measure a two-terminal device subcircuit's conductance versus one parameter.

    The external subcircuit must expose its two measurement terminals first,
    followed by any extra pins listed in tie_nodes. The swept parameter must
    alter its effective DC conductance.
    """
    executable = _find_ngspice_executable()
    if executable is None:
        raise RuntimeError("ngspice was not found. Install ngspice to calibrate an analog device.")

    model = Path(model_file).expanduser().resolve()
    if not model.is_file():
        raise FileNotFoundError(f"SPICE device model file does not exist: {model}")
    subckt = _spice_identifier(subcircuit, "subcircuit")
    swept_parameter = _spice_identifier(parameter, "parameter")
    if len(parameter_values) < 2:
        raise ValueError("At least two parameter_values are required for conductance calibration.")
    values = [float(value) for value in parameter_values]
    if not all(math.isfinite(value) for value in values) or len(set(values)) != len(values):
        raise ValueError("parameter_values must be finite and unique.")
    if not math.isfinite(read_voltage) or read_voltage <= 0:
        raise ValueError("read_voltage must be finite and positive.")

    extra_nodes = list(tie_nodes or [])
    for node in extra_nodes:
        if not re.fullmatch(r"[A-Za-z0-9_.$-]+", str(node)):
            raise ValueError(f"Invalid SPICE tie node: {node!r}")
    fixed = dict(fixed_parameters or {})
    for key, value in fixed.items():
        _spice_identifier(str(key), "fixed parameter")
        if str(key).lower() == swept_parameter.lower():
            raise ValueError("The swept parameter cannot also be a fixed parameter.")
        if not math.isfinite(float(value)):
            raise ValueError(f"Fixed parameter {key!r} must be finite.")
    if library_section is not None:
        _spice_identifier(library_section, "library_section")

    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    deck_path = destination / "device_calibration.cir"
    log_path = destination / "device_calibration.log"
    lines = [
        "* Neural2Silicon measured device conductance calibration.",
        "* One DC operating-point branch per swept parameter value.",
        _model_include(model, library_section),
        ".option numdgt=12",
        ".temp 27",
        "",
    ]
    voltage_sources: list[str] = []
    for index, value in enumerate(values):
        positive_node = f"n2s_cal_{index}"
        source_name = f"VREAD{index}"
        voltage_sources.append(source_name)
        lines.append(f"{source_name} {positive_node} 0 DC {_number(read_voltage)}")
        pins = [positive_node, "0", *extra_nodes]
        parameters = [f"{key}={_number(float(fixed[key]))}" for key in sorted(fixed)]
        parameters.append(f"{swept_parameter}={_number(value)}")
        lines.append(
            f"XN2S_CAL_{index} {' '.join(pins)} {subckt} {' '.join(parameters)}"
        )
    lines.extend(["", ".control", "set noaskquit", "op"])
    lines.extend(f"print i({name})" for name in voltage_sources)
    lines.extend(["quit", ".endc", ".end", ""])
    deck_path.write_text("\n".join(lines), encoding="utf-8")

    completed = subprocess.run(
        [executable, "-b", str(deck_path)],
        cwd=destination,
        capture_output=True,
        text=True,
        check=False,
    )
    console = completed.stdout + ("\nSTDERR:\n" + completed.stderr if completed.stderr else "")
    log_path.write_text(console, encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(
            f"ngspice device calibration failed (exit {completed.returncode}). "
            f"See {log_path}.\n{console[-6000:]}"
        )

    points: list[dict[str, float]] = []
    for value, source_name in zip(values, voltage_sources):
        match = re.search(
            rf"(?im)^\s*i\(\s*{re.escape(source_name)}\s*\)\s*=\s*"
            rf"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
            console,
        )
        if match is None:
            raise RuntimeError(
                f"Could not parse ngspice current for {source_name}. "
                f"See {log_path}.\n{console[-6000:]}"
            )
        current = abs(float(match.group(1)))
        conductance = current / abs(float(read_voltage))
        if not math.isfinite(conductance) or conductance <= 0:
            raise ValueError(f"Device model produced invalid conductance at {swept_parameter}={value}.")
        points.append(
            {
                "parameter_value": float(value),
                "current_ampere": float(current),
                "conductance_siemens": float(conductance),
            }
        )

    points.sort(key=lambda point: point["conductance_siemens"])
    conductances = [point["conductance_siemens"] for point in points]
    if any(right <= left for left, right in zip(conductances, conductances[1:])):
        raise ValueError("Device calibration must produce distinct conductance values.")

    report = {
        "schema": "n2s.analog-device-calibration/v1",
        "tool": "ngspice",
        "model_file": str(model),
        "subcircuit": subckt,
        "parameter": swept_parameter,
        "fixed_parameters": {str(key): float(value) for key, value in sorted(fixed.items())},
        "tie_nodes": extra_nodes,
        "library_section": library_section,
        "temperature_c": 27.0,
        "read_voltage_v": float(read_voltage),
        "parameter_values_tested": values,
        "conductance_min_siemens": float(conductances[0]),
        "conductance_max_siemens": float(conductances[-1]),
        "conductance_points": points,
        "model_include": _model_include(model, library_section),
        "calibration_deck": str(deck_path),
        "log": str(log_path),
        "simulation_performed": True,
        "limitations": [
            "Calibration applies only to the supplied compact subcircuit, selected library corner and 27 C.",
            "Conductance is measured at the selected read voltage; nonlinear devices may be voltage-dependent.",
            "This DC sweep does not characterize variability, endurance, noise, programming or interconnect parasitics.",
            "The subcircuit's first two pins must be crossbar terminals; extra pins are tied as listed.",
        ],
    }
    report_path = destination / "device_calibration.json"
    report["report"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _validate_device_calibration(
    calibration: dict[str, Any],
) -> tuple[dict[str, Any], list[float], list[float]]:
    if calibration.get("schema") != "n2s.analog-device-calibration/v1":
        raise ValueError("Unsupported analog device calibration schema.")
    model_file = Path(str(calibration.get("model_file", ""))).expanduser().resolve()
    if not model_file.is_file():
        raise FileNotFoundError(f"Calibrated device model file does not exist: {model_file}")
    subckt = _spice_identifier(str(calibration.get("subcircuit", "")), "subcircuit")
    parameter = _spice_identifier(str(calibration.get("parameter", "")), "parameter")
    points = calibration.get("conductance_points")
    if not isinstance(points, list) or len(points) < 2:
        raise ValueError("Device calibration must contain at least two conductance_points.")
    ordered = sorted(
        (float(point["conductance_siemens"]), float(point["parameter_value"]))
        for point in points
    )
    conductances = [item[0] for item in ordered]
    parameters = [item[1] for item in ordered]
    if not all(math.isfinite(value) and value > 0 for value in conductances):
        raise ValueError("Calibrated conductances must be finite and positive.")
    if not all(math.isfinite(value) for value in parameters):
        raise ValueError("Calibrated parameter values must be finite.")
    if any(right <= left for left, right in zip(conductances, conductances[1:])):
        raise ValueError("Calibrated conductances must be distinct.")
    tie_nodes = calibration.get("tie_nodes", [])
    if not isinstance(tie_nodes, list) or any(
        not re.fullmatch(r"[A-Za-z0-9_.$-]+", str(node)) for node in tie_nodes
    ):
        raise ValueError("Calibrated tie_nodes are invalid.")
    fixed = calibration.get("fixed_parameters", {})
    if not isinstance(fixed, dict):
        raise ValueError("Calibrated fixed_parameters must be an object.")
    for key, value in fixed.items():
        _spice_identifier(str(key), "fixed parameter")
        if not math.isfinite(float(value)):
            raise ValueError(f"Calibrated fixed parameter {key!r} must be finite.")
    library_section = calibration.get("library_section")
    if library_section is not None:
        _spice_identifier(str(library_section), "library_section")
    normalized = {
        "model_file": str(model_file),
        "subcircuit": subckt,
        "parameter": parameter,
        "fixed_parameters": fixed,
        "tie_nodes": tie_nodes,
        "library_section": library_section,
    }
    return normalized, conductances, parameters

