"""Explicit symmetric integer quantization for model weights.

This first pass quantizes weights only. Biases and runtime activations remain in
their original representation until activation calibration and accumulator-scale
handling are implemented in a later pass.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Any
import numpy as np
from n2s.ir import ModelGraph, Parameter, validate_graph

@dataclass
class QuantizedTensor:
    name: str
    shape: list[int]
    bits: int
    signed: bool
    axis: int | None
    scales: list[float]
    zero_point: int
    values: list[Any]
    original_dtype: str
    role: str

    def dequantize(self) -> np.ndarray:
        qvalues = np.asarray(self.values, dtype=np.float64)
        if self.axis is None:
            restored = qvalues * self.scales[0]
        else:
            axis = self.axis % len(self.shape)
            scale_shape = [1] * len(self.shape)
            scale_shape[axis] = len(self.scales)
            restored = qvalues * np.asarray(self.scales).reshape(scale_shape)
        return restored.reshape(self.shape)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

@dataclass
class QuantizedModel:
    graph: ModelGraph
    quantized_parameters: dict[str, QuantizedTensor]
    bits: int
    per_channel: bool

    def dequantized_graph(self) -> ModelGraph:
        """Return a copy of the graph with quantized weights dequantized."""
        parameters: dict[str, Parameter] = {}
        for name, parameter in self.graph.parameters.items():
            if name in self.quantized_parameters:
                values = self.quantized_parameters[name].dequantize()
                values = values.astype(np.dtype(parameter.dtype), copy=False)
                parameters[name] = Parameter.from_array(name, values, parameter.role)
            else:
                parameters[name] = Parameter(
                    name=parameter.name, shape=list(parameter.shape),
                    dtype=parameter.dtype, values=parameter.values, role=parameter.role,
                )
        result = ModelGraph(
            name=self.graph.name, framework=self.graph.framework,
            inputs=self.graph.inputs, outputs=self.graph.outputs, nodes=self.graph.nodes,
            parameters=parameters, metadata=dict(self.graph.metadata),
            ir_version=self.graph.ir_version,
        )
        validate_graph(result)
        return result

    def report(self) -> dict[str, Any]:
        parameter_reports: dict[str, Any] = {}
        squared_error_sum = 0.0
        original_squared_sum = 0.0
        total_values = 0
        global_max_error = 0.0
        for name, quantized in self.quantized_parameters.items():
            original = np.asarray(self.graph.parameters[name].values, dtype=np.float64)
            restored = quantized.dequantize()
            error = restored - original
            count = int(original.size)
            mse = float(np.mean(np.square(error))) if count else 0.0
            max_error = float(np.max(np.abs(error))) if count else 0.0
            relative_l2 = float(
                np.linalg.norm(error) / max(np.linalg.norm(original), np.finfo(float).eps)
            )
            parameter_reports[name] = {
                "shape": list(original.shape), "bits": quantized.bits,
                "axis": quantized.axis, "scales": quantized.scales,
                "mse": mse, "rmse": float(np.sqrt(mse)),
                "max_absolute_error": max_error, "relative_l2_error": relative_l2,
            }
            squared_error_sum += float(np.sum(np.square(error)))
            original_squared_sum += float(np.sum(np.square(original)))
            total_values += count
            global_max_error = max(global_max_error, max_error)

        overall_mse = squared_error_sum / total_values if total_values else 0.0
        return {
            "schema": "n2s.quantization-report/v1",
            "model": self.graph.name,
            "method": "symmetric_signed_uniform",
            "bits": self.bits,
            "per_channel": self.per_channel,
            "quantized_parameter_count": len(self.quantized_parameters),
            "quantized_value_count": total_values,
            "estimated_weight_storage_bits": total_values * self.bits,
            "unquantized_parameters": [
                name for name in self.graph.parameters if name not in self.quantized_parameters
            ],
            "overall_mse": overall_mse,
            "overall_rmse": float(np.sqrt(overall_mse)),
            "max_absolute_error": global_max_error,
            "relative_l2_error": float(
                np.sqrt(squared_error_sum) /
                max(np.sqrt(original_squared_sum), np.finfo(float).eps)
            ),
            "parameters": parameter_reports,
            "limitations": [
                "This pass quantizes weights only.",
                "Biases and runtime activations are not quantized.",
                "No integer-only inference or hardware circuit is generated.",
                "Storage estimate excludes scales, metadata, alignment and packing overhead.",
            ],
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize a self-describing quantized model artifact."""
        parameters: dict[str, Any] = {}
        for name, parameter in self.graph.parameters.items():
            if name in self.quantized_parameters:
                parameters[name] = {"kind": "quantized", **self.quantized_parameters[name].to_dict()}
            else:
                parameters[name] = {"kind": "floating", **asdict(parameter)}
        return {
            "schema": "n2s.quantized-model/v1",
            "model": {
                "name": self.graph.name, "framework": self.graph.framework,
                "ir_version": self.graph.ir_version,
                "inputs": [asdict(item) for item in self.graph.inputs],
                "outputs": [asdict(item) for item in self.graph.outputs],
                "nodes": [asdict(item) for item in self.graph.nodes],
                "metadata": self.graph.metadata,
            },
            "quantization": {
                "method": "symmetric_signed_uniform", "bits": self.bits,
                "per_channel": self.per_channel, "zero_point": 0,
                "rounding": "nearest_even", "quantized_roles": ["weight"],
            },
            "parameters": parameters,
        }

def quantize_array(
    name: str, values: np.ndarray, *, bits: int = 8,
    axis: int | None = None, role: str = "weight",
) -> QuantizedTensor:
    """Quantize a numeric array using signed symmetric uniform quantization."""
    if not isinstance(bits, int) or isinstance(bits, bool) or not 2 <= bits <= 16:
        raise ValueError("bits must be an integer between 2 and 16.")
    original = np.asarray(values)
    if not np.issubdtype(original.dtype, np.number):
        raise TypeError(f"{name}: only numeric arrays can be quantized.")
    array = original.astype(np.float64, copy=False)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name}: values contain NaN or infinity.")
    if axis is not None:
        if array.ndim == 0:
            raise ValueError(f"{name}: per-channel quantization requires an array dimension.")
        if not -array.ndim <= axis < array.ndim:
            raise ValueError(f"{name}: axis {axis} is invalid for rank {array.ndim}.")
        axis %= array.ndim

    qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    if axis is None:
        max_abs = float(np.max(np.abs(array))) if array.size else 0.0
        scale = max_abs / qmax if max_abs else 1.0
        scales = [float(scale)]
        scaled = array / scale
    else:
        reduction_axes = tuple(i for i in range(array.ndim) if i != axis)
        max_abs = np.max(np.abs(array), axis=reduction_axes) if reduction_axes else np.abs(array)
        max_abs = np.asarray(max_abs, dtype=np.float64)
        scale_array = np.where(max_abs == 0, 1.0, max_abs / qmax)
        scales = [float(item) for item in scale_array.reshape(-1)]
        scale_shape = [1] * array.ndim
        scale_shape[axis] = len(scales)
        scaled = array / scale_array.reshape(scale_shape)

    qvalues = np.clip(np.rint(scaled), qmin, qmax).astype(np.int16)
    return QuantizedTensor(
        name=name, shape=list(array.shape), bits=bits, signed=True,
        axis=axis, scales=scales, zero_point=0, values=qvalues.tolist(),
        original_dtype=str(original.dtype), role=role,
    )

def quantize_graph_weights(
    graph: ModelGraph, *, bits: int = 8, per_channel: bool = True,
) -> QuantizedModel:
    """Quantize role='weight' parameters, preserving all other parameters."""
    validate_graph(graph)
    axis_hints = graph.metadata.get("parameter_axes", {})
    quantized: dict[str, QuantizedTensor] = {}
    for name, parameter in graph.parameters.items():
        if parameter.role != "weight":
            continue
        axis = int(axis_hints.get(name, 0)) if per_channel and parameter.shape else None
        quantized[name] = quantize_array(
            name, np.asarray(parameter.values), bits=bits, axis=axis, role=parameter.role,
        )
    if not quantized:
        raise ValueError("The graph contains no parameters marked with role='weight'.")
    return QuantizedModel(graph, quantized, bits, per_channel)
