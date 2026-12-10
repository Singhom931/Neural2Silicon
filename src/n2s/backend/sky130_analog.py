"""SKY130 P+ poly resistor crossbar deck generation.

This backend replaces ideal synapse resistors with the SKY130 res_high_po
PDK subcircuit. The virtual-ground clamps, transimpedance amplifiers, bias
current sources and ReLU blocks remain ideal behavioral abstractions.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from n2s.backend.spice import _identifier, _number, map_weight_to_conductances
from n2s.ir import ModelGraph, validate_graph
from n2s.validation import evaluate_numpy


_RESISTOR_MODEL = "sky130_fd_pr__res_high_po"
_SUPPORTED_CORNERS = {"tt", "ss", "ff", "sf", "fs"}


def sky130_res_high_po_geometry(
    resistance_ohm: float,
    *,
    width_um: float = 0.69,
    max_length_um: float = 300.0,
    sheet_resistance_ohm_sq: float = 317.3885,
    head_resistance_parameter: float = 345.8312,
) -> dict[str, float]:
    """Solve nominal P+ poly resistor geometry using the SKY130 model equation.

    At zero bias the model is:
      R = Rhead + Rsheet * (L + 0.247) / Weff
      Rhead = 345.8312 / (Weff + 0.1558)
      Weff = W - 0.001 - 0.0672 * max(0.69 - W, 0)

    The included PDK subcircuit adds voltage dependence, capacitance,
    temperature coefficients and matching behavior. This helper solves only
    nominal zero-bias geometry; the PDK model remains authoritative.
    """
    for name, value in (
        ("resistance_ohm", resistance_ohm),
        ("width_um", width_um),
        ("max_length_um", max_length_um),
        ("sheet_resistance_ohm_sq", sheet_resistance_ohm_sq),
        ("head_resistance_parameter", head_resistance_parameter),
    ):
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")
    if resistance_ohm <= 0 or width_um <= 0 or max_length_um <= 0:
        raise ValueError("Resistance, width and maximum length must be positive.")
    if sheet_resistance_ohm_sq <= 0 or head_resistance_parameter <= 0:
        raise ValueError("P+ poly resistor model parameters must be positive.")
    supported_widths = (0.35, 0.69, 1.41, 2.85, 5.73)
    if not any(math.isclose(width_um, item, rel_tol=0.0, abs_tol=1e-9) for item in supported_widths):
        raise ValueError(
            "P+ poly resistor width must be one of the documented values: "
            "0.35, 0.69, 1.41, 2.85 or 5.73 um."
        )

    effective_width = width_um - 0.001 - 0.0672 * max(0.69 - width_um, 0.0)
    if effective_width <= 0:
        raise ValueError("Resistor effective width is not positive.")
    head_resistance = head_resistance_parameter / (effective_width + 0.1558)
    body_resistance = resistance_ohm - head_resistance
    length_um = body_resistance * effective_width / sheet_resistance_ohm_sq - 0.247
    if length_um <= 0:
        raise ValueError(
            f"Requested resistance {resistance_ohm:g} ohm is below the minimum "
            f"modelled value {head_resistance:g} ohm for width {width_um:g} um."
        )
    if length_um > max_length_um:
        raise ValueError(
            f"Requested resistance {resistance_ohm:g} ohm needs "
            f"{length_um:.3f} um length, above the configured "
            f"{max_length_um:.3f} um limit."
        )
    estimated = head_resistance + sheet_resistance_ohm_sq * (
        length_um + 0.247
    ) / effective_width
    return {
        "width_um": float(width_um),
        "length_um": float(length_um),
        "effective_width_um": float(effective_width),
        "head_resistance_ohm": float(head_resistance),
        "sheet_resistance_ohm_sq": float(sheet_resistance_ohm_sq),
        "nominal_zero_bias_resistance_ohm": float(estimated),
    }


def _resolve_sky130_spice_library(pdk_root: str | Path) -> tuple[Path, Path]:
    root = Path(pdk_root).expanduser().resolve()
    candidates = [root, root / "sky130A"]
    for candidate in candidates:
        library = candidate / "libs.tech" / "ngspice" / "sky130.lib.spice"
        primitive_models = candidate / "libs.ref" / "sky130_fd_pr" / "spice"
        if library.is_file() and primitive_models.is_dir():
            return candidate, library.resolve()
    expected = root / "sky130A"
    raise FileNotFoundError(
        "Could not find a complete SKY130 ngspice model tree. Expected "
        f"{expected / 'libs.tech' / 'ngspice' / 'sky130.lib.spice'} and "
        f"{expected / 'libs.ref' / 'sky130_fd_pr' / 'spice'} (or the "
        "corresponding paths directly under <pdk-root>)."
    )


def generate_sky130_resistor_crossbar(
    graph: ModelGraph,
    input_data: np.ndarray,
    *,
    pdk_root: str | Path,
    corner: str = "tt",
    g_min: float = 10e-6,
    g_max: float = 100e-6,
    v_ref: float = 0.1,
    resistor_width_um: float = 0.69,
    max_resistor_length_um: float = 300.0,
) -> tuple[str, dict[str, Any]]:
    """Generate a one-sample SKY130 P+ poly-resistor crossbar SPICE deck.

    Learned weights use the foundry sky130_fd_pr__res_high_po subcircuit.
    The summing-node clamps, TIA behavioral voltage sources, bias current
    sources and ReLU remain ideal and are explicitly listed in the report.
    """
    validate_graph(graph)
    if corner not in _SUPPORTED_CORNERS:
        raise ValueError(f"corner must be one of {sorted(_SUPPORTED_CORNERS)}.")
    if not math.isfinite(float(v_ref)) or v_ref <= 0:
        raise ValueError("v_ref must be finite and positive.")
    if not math.isfinite(float(g_min)) or not math.isfinite(float(g_max)) or g_min <= 0 or g_max <= g_min:
        raise ValueError("Conductances must satisfy 0 < g_min < g_max.")
    if not math.isfinite(float(max_resistor_length_um)) or max_resistor_length_um <= 0:
        raise ValueError("max_resistor_length_um must be finite and positive.")

    pdk_dir, library_path = _resolve_sky130_spice_library(pdk_root)
    input_spec = graph.inputs[0]
    output_spec = graph.outputs[0]
    if len(graph.inputs) != 1 or len(graph.outputs) != 1:
        raise NotImplementedError("SKY130 crossbar generation requires one graph input and one output.")
    if len(input_spec.shape) != 2 or len(output_spec.shape) != 2:
        raise NotImplementedError("SKY130 crossbar generation requires rank-2 [batch, features] tensors.")
    if not isinstance(input_spec.shape[1], int) or input_spec.shape[1] <= 0:
        raise ValueError("Input feature dimension must be known and positive.")
    if input_spec.shape[0] not in (None, 1):
        raise NotImplementedError("SKY130 crossbar generation supports a single sample.")

    samples = np.asarray(input_data, dtype=np.float64)
    if samples.ndim == 1:
        samples = samples.reshape(1, -1)
    if samples.ndim != 2 or samples.shape[0] != 1:
        raise ValueError("input_data must contain exactly one sample.")
    if samples.shape[1] != input_spec.shape[1]:
        raise ValueError(
            f"Input has {samples.shape[1]} features; expected {input_spec.shape[1]}."
        )
    if not np.all(np.isfinite(samples)):
        raise ValueError("Input contains NaN or infinity.")
    max_input_voltage = 0.0
    tensor_values: dict[str, np.ndarray] = {input_spec.name: samples[0].copy()}
    tensor_nodes: dict[str, list[str]] = {
        input_spec.name: [f"n2s_input_{index}" for index in range(samples.shape[1])]
    }
    lines = [
        "* Neural2Silicon SKY130 P+ poly resistor differential crossbar.",
        "* Weights use the foundry sky130_fd_pr__res_high_po subcircuit.",
        "* Virtual-ground clamps, TIA, bias current sources and ReLU remain ideal.",
        "* The PDK model adds voltage dependence, parasitics and process-corner behavior.",
        f'.lib "{library_path}" {corner}',
        ".option numdgt=12",
        ".temp 27",
        "",
    ]
    for index, value in enumerate(samples[0]):
        lines.append(
            f"V_N2S_INPUT_{index} {tensor_nodes[input_spec.name][index]} "
            f"0 DC {_number(v_ref * value)}"
        )
    lines.append("")

    current_tensor = input_spec.name
    layer_reports: list[dict[str, Any]] = []
    resistor_geometries: list[dict[str, float]] = []
    resistor_index = 0
    max_current_density_ua_per_um = 0.0

    def add_pdk_resistor(
        label: str, node_a: str, node_b: str, target: float, input_voltage: float
    ) -> None:
        nonlocal max_current_density_ua_per_um
        nonlocal resistor_index
        geometry = sky130_res_high_po_geometry(
            target,
            width_um=resistor_width_um,
            max_length_um=max_resistor_length_um,
        )
        current_density = (
            abs(float(input_voltage)) / float(target) * 1e6 / float(resistor_width_um)
        )
        max_current_density_ua_per_um = max(
            max_current_density_ua_per_um, current_density
        )
        if current_density > 500.0:
            raise ValueError(
                f"Resistor current density {current_density:.3f} uA/um exceeds "
                "the documented 500 uA/um P+ poly device limit."
            )
        lines.append(
            f"X_N2S_R{resistor_index}_{label} {node_a} {node_b} 0 "
            f"{_RESISTOR_MODEL} w={geometry['width_um']:.4f} "
            f"l={geometry['length_um']:.6f}"
        )
        resistor_geometries.append(
            {
                "instance": f"X_N2S_R{resistor_index}_{label}",
                "target_resistance_ohm": float(target),
                **geometry,
            }
        )
        resistor_index += 1

    for layer_index, node in enumerate(graph.nodes):
        if (
            len(node.inputs) != 1
            or node.inputs[0] != current_tensor
            or len(node.outputs) != 1
        ):
            raise NotImplementedError(
                "SKY130 crossbar generation requires a strictly sequential single-input graph."
            )
        input_nodes = tensor_nodes[current_tensor]
        input_values = np.asarray(tensor_values[current_tensor], dtype=np.float64).reshape(-1)
        output_nodes: list[str] = []
        layer_output_values: np.ndarray

        if node.op_type == "Linear":
            if not node.parameters:
                raise ValueError(f"Linear node {node.name!r} has no weight parameter.")
            weight_parameter = graph.parameters[node.parameters[0]]
            weights = np.asarray(weight_parameter.values, dtype=np.float64)
            if weights.ndim != 2 or weights.shape[1] != len(input_nodes):
                raise ValueError(f"Weight matrix shape is invalid for Linear node {node.name!r}.")
            if not np.all(np.isfinite(weights)):
                raise ValueError(f"Weight matrix for {node.name!r} contains NaN or infinity.")
            output_features, input_features = weights.shape
            bias = np.zeros(output_features, dtype=np.float64)
            if node.attributes.get("has_bias", False):
                if len(node.parameters) < 2:
                    raise ValueError(f"Linear node {node.name!r} declares bias but has none.")
                bias_parameter = graph.parameters[node.parameters[1]]
                bias = np.asarray(bias_parameter.values, dtype=np.float64).reshape(-1)
                if bias.size != output_features or not np.all(np.isfinite(bias)):
                    raise ValueError(f"Bias vector is invalid for Linear node {node.name!r}.")

            max_abs_weight = float(np.max(np.abs(weights))) if weights.size else 0.0
            scale = (
                (g_max - g_min) / max_abs_weight
                if max_abs_weight > 0
                else (g_max - g_min)
            )
            tia_resistance = 1.0 / scale
            layer_output_values = np.matmul(input_values, weights.T) + bias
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
                    device_voltage = float(input_values[input_index] * v_ref)
                    max_input_voltage = max(max_input_voltage, abs(device_voltage))
                    if abs(device_voltage) > 5.0:
                        raise ValueError(
                            f"Layer {node.name!r} input voltage {device_voltage:.4g} V "
                            "exceeds the 5 V P+ poly model range."
                        )
                    add_pdk_resistor(
                        f"L{layer_index}_N{output_index}_I{input_index}_P",
                        input_node,
                        sum_positive,
                        1.0 / g_positive,
                        device_voltage,
                    )
                    add_pdk_resistor(
                        f"L{layer_index}_N{output_index}_I{input_index}_N",
                        input_node,
                        sum_negative,
                        1.0 / g_negative,
                        device_voltage,
                    )

                bias_current = float(v_ref * scale * bias[output_index])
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

                output_node = f"n2s_{_identifier(node.name)}_out_{output_index}"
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
                    "conductance_scale_siemens_per_weight": float(scale),
                    "g_min_siemens": float(g_min),
                    "g_max_siemens": float(g_max),
                    "transimpedance_resistance_ohm": float(tia_resistance),
                    "bias_current_source_count": int(np.count_nonzero(bias)),
                    "weight_count": int(weights.size),
                }
            )
        elif node.op_type == "ReLU":
            layer_output_values = np.maximum(input_values, 0.0)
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
            layer_output_values = input_values.copy()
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
                raise NotImplementedError("SKY130 crossbar supports only shape-preserving rank-2 Flatten.")
            output_nodes = list(input_nodes)
            layer_output_values = input_values.copy()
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
                f"SKY130 resistor crossbar does not support operation {node.op_type!r}."
            )

        tensor_nodes[node.outputs[0]] = output_nodes
        tensor_values[node.outputs[0]] = np.asarray(layer_output_values, dtype=np.float64)
        current_tensor = node.outputs[0]

    if current_tensor != output_spec.name:
        raise NotImplementedError(
            "SKY130 crossbar requires the graph output to be the final sequential tensor."
        )
    output_nodes = tensor_nodes[output_spec.name]
    if not isinstance(output_spec.shape[1], int) or len(output_nodes) != output_spec.shape[1]:
        raise ValueError("Final SKY130 crossbar output width does not match graph output shape.")

    lines.extend(["", ".control", "set noaskquit", "op"])
    for output_node in output_nodes:
        lines.append(f"print v({output_node})")
    lines.extend(["quit", ".endc", ".end", ""])

    reference_output = np.asarray(evaluate_numpy(graph, samples), dtype=np.float64)
    report = {
        "schema": "n2s.sky130-resistor-crossbar/v1",
        "model": graph.name,
        "framework": graph.framework,
        "backend": "sky130_pplus_poly_precision_resistor_crossbar",
        "pdk": "sky130A",
        "standard_cell_library": "sky130_fd_sc_hd",
        "pdk_directory": str(pdk_dir),
        "model_library": str(library_path),
        "model_library_corner": corner,
        "resistor_model": _RESISTOR_MODEL,
        "resistor_width_um": float(resistor_width_um),
        "resistor_count": resistor_index,
        "resistor_geometry": resistor_geometries,
        "max_input_voltage_v": max_input_voltage,
        "max_resistor_current_density_ua_per_um": float(max_current_density_ua_per_um),
        "preferred_current_density_limit_ua_per_um": 100.0,
        "documented_absolute_current_density_limit_ua_per_um": 500.0,
        "preferred_current_density_exceeded": bool(max_current_density_ua_per_um > 100.0),
        "max_resistor_length_um": float(max_resistor_length_um),
        "g_min_siemens": float(g_min),
        "g_max_siemens": float(g_max),
        "v_ref": float(v_ref),
        "input": samples[0].tolist(),
        "reference_output": reference_output.reshape(-1).tolist(),
        "output_nodes": output_nodes,
        "layers": layer_reports,
        "simulation_performed": False,
        "idealized_components": [
            "virtual-ground voltage sources at crossbar summing nodes",
            "behavioral transimpedance amplifiers",
            "ideal bias current sources",
            "behavioral max() ReLU sources",
        ],
        "limitations": [
            "The P+ poly resistor devices use the SKY130 PDK model; all TIA, bias and activation circuitry remains ideal.",
            "Resistor geometry is solved from the model's zero-bias nominal equation; the included PDK subcircuit adds voltage dependence, capacitance and corner/matching behavior.",
            "This is not a transistor-level operational amplifier, a complete analog neuron, or a PDK signoff layout.",
            "The PDK model's voltage and current validity ranges must be respected by the operating point.",
            "No extracted interconnect parasitics, mismatch Monte Carlo, thermal, noise, endurance or silicon measurements are included.",
        ],
    }
    return "\n".join(lines), report
