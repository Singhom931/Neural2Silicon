"""First-order architecture cost estimates for sequential dense fixed-point models.

These are scheduling/resource estimates, not synthesis, STA, or silicon predictions.
"""
from __future__ import annotations

from typing import Any


def estimate_one_multiplier_per_neuron(
    fixedpoint_model: dict[str, Any],
    *,
    clock_mhz: float = 250.0,
) -> dict[str, Any]:
    """Compare fully-unrolled and one-multiplier-per-neuron dense datapaths.

    One variable-coefficient INT8 multiplier is instantiated per output neuron
    in every Linear layer. Neurons in the active layer execute concurrently;
    each neuron's input features are processed serially. Layers execute in
    graph order. Weights are compile-time constants selected by an input-index
    mux, rather than separately unrolled CSD multipliers.
    """
    if clock_mhz <= 0:
        raise ValueError("clock_mhz must be positive.")
    layers = fixedpoint_model.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError("fixed-point model must contain a non-empty layers list.")

    dense: list[dict[str, Any]] = []
    for index, layer in enumerate(layers):
        if layer.get("op_type") != "Linear":
            continue
        weight = layer.get("weight")
        if not isinstance(weight, dict):
            raise ValueError(f"Linear layer {layer.get('node_name', index)!r} has no weight tensor.")
        shape = weight.get("shape")
        if not isinstance(shape, list) or len(shape) != 2:
            raise ValueError(f"Linear layer {layer.get('node_name', index)!r} has invalid weight shape.")
        out_features, in_features = (int(shape[0]), int(shape[1]))
        if in_features <= 0 or out_features <= 0:
            raise ValueError("Linear layer dimensions must be positive.")
        dense.append({
            "layer": layer.get("node_name", f"linear_{index}"),
            "input_features": in_features,
            "output_neurons": out_features,
            "weight_multiplications": in_features * out_features,
        })

    if not dense:
        raise ValueError("Model contains no Linear layers.")

    full_multipliers = sum(x["weight_multiplications"] for x in dense)
    neuron_multipliers = sum(x["output_neurons"] for x in dense)
    full_cycles = 1
    neuron_cycles = sum(x["input_features"] + 1 for x in dense)
    period_ns = 1000.0 / clock_mhz

    def timing(cycles: int) -> dict[str, float | int]:
        return {
            "ideal_cycles": cycles,
            "clock_period_ns": period_ns,
            "ideal_compute_latency_ns": cycles * period_ns,
            "ideal_compute_latency_ms": cycles * period_ns / 1_000_000.0,
        }

    return {
        "schema": "n2s.architecture-estimate/v1",
        "model": fixedpoint_model.get("model", {}).get("name", "unknown"),
        "clock_mhz": clock_mhz,
        "assumptions": [
            "Batch size 1; sequential dense Linear layers.",
            "One signed INT8 variable-coefficient multiplier per output neuron.",
            "All neurons in the active layer compute concurrently.",
            "Each neuron's input features are accumulated one per cycle.",
            "Weights are constants selected by an input-index mux; no weight RAM is assumed.",
            "Bias initialization is folded into layer start; each layer gets one finalization/requantization cycle.",
            "Mux, accumulator, activation, routing, clock, memory and I/O delays are excluded.",
            "Fully parallel is assumed to complete the entire combinational network in one clock; this requires the full critical path to meet the selected period.",
            "Latency is an ideal scheduling estimate, not measured RTL or silicon timing.",
        ],
        "layers": dense,
        "fully_parallel": {
            "multiplier_count": full_multipliers,
            **timing(full_cycles),
        },
        "one_multiplier_per_neuron": {
            "multiplier_count": neuron_multipliers,
            "multiplier_count_reduction_percent": (
                1.0 - neuron_multipliers / full_multipliers
            ) * 100.0,
            "latency_increase_percent": (
                (neuron_cycles / full_cycles) - 1.0
            ) * 100.0,
            **timing(neuron_cycles),
        },
    }
