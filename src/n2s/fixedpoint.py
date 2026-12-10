"""Calibrated INT8/INT32 inference for sequential dense N2S graphs.

Calibration and scale selection use floating-point data offline. The returned
FixedPointModel executes its inference datapath using integer tensors and
integer requantization multipliers; scale values are metadata, not runtime
floating-point multipliers.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable

import numpy as np

from n2s.ir import ModelGraph, validate_graph
from n2s.quantization import QuantizedTensor, quantize_array


_INT8_MIN = -127
_INT8_MAX = 127
_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1


@dataclass
class ActivationRange:
    name: str
    minimum: float
    maximum: float
    scale: float
    samples: int


@dataclass
class FixedPointLayer:
    node_name: str
    op_type: str
    input_name: str
    output_name: str
    input_scale: float
    output_scale: float
    weight: QuantizedTensor | None = None
    bias_int32: list[int] | None = None
    bias_scale: list[float] | None = None
    weight_parameter: str | None = None
    bias_parameter: str | None = None
    requant_multipliers: list[int] | None = None
    requant_shifts: list[int] | None = None
    attributes: dict[str, Any] | None = None


@dataclass
class FixedPointModel:
    graph: ModelGraph
    activation_ranges: dict[str, ActivationRange]
    layers: list[FixedPointLayer]
    weight_bits: int = 8
    activation_bits: int = 8
    accumulator_bits: int = 32

    @property
    def input_name(self) -> str:
        return self.graph.inputs[0].name

    @property
    def output_name(self) -> str:
        return self.graph.outputs[0].name

    def quantize_input(self, input_data: np.ndarray) -> np.ndarray:
        """Convert real-valued input features to the model's signed INT8 input format."""
        x = np.asarray(input_data)
        if not np.issubdtype(x.dtype, np.number):
            raise TypeError("Input must be a numeric array.")
        if not np.all(np.isfinite(x)):
            raise ValueError("Input contains NaN or infinity.")
        input_spec = self.graph.inputs[0]
        if x.ndim != len(input_spec.shape):
            raise ValueError(
                f"Input rank {x.ndim} does not match expected rank {len(input_spec.shape)}."
            )
        for axis, (expected, actual) in enumerate(zip(input_spec.shape, x.shape)):
            if isinstance(expected, int) and expected != actual:
                raise ValueError(f"Input dimension {axis} is {actual}; expected {expected}.")
        scale = self.activation_ranges[self.input_name].scale
        return np.clip(
            np.rint(x.astype(np.float64) / scale), _INT8_MIN, _INT8_MAX
        ).astype(np.int8)

    def run_quantized_trace(self, input_data: np.ndarray) -> dict[str, np.ndarray]:
        """Execute the integer datapath and retain each quantized activation.

        This method keeps the complete network datapath integer-only. Input
        encoding and output decoding happen at the model boundary.
        """
        if len(self.graph.inputs) != 1 or len(self.graph.outputs) != 1:
            raise NotImplementedError("Fixed-point inference currently requires one input and one output.")
        if not self.layers:
            raise ValueError("Fixed-point model has no executable layers.")

        qx = np.asarray(input_data)
        if not np.issubdtype(qx.dtype, np.integer):
            raise TypeError("run_quantized expects an integer input tensor.")
        if np.any(qx < _INT8_MIN) or np.any(qx > _INT8_MAX):
            raise ValueError("Quantized input values must be in the symmetric INT8 range [-127, 127].")
        input_spec = self.graph.inputs[0]
        if qx.ndim != len(input_spec.shape):
            raise ValueError(
                f"Input rank {qx.ndim} does not match expected rank {len(input_spec.shape)}."
            )
        for axis, (expected, actual) in enumerate(zip(input_spec.shape, qx.shape)):
            if isinstance(expected, int) and expected != actual:
                raise ValueError(f"Input dimension {axis} is {actual}; expected {expected}.")
        qx = qx.astype(np.int8, copy=False)
        trace: dict[str, np.ndarray] = {self.input_name: qx.copy()}

        for layer in self.layers:
            if layer.op_type == "Linear":
                if layer.weight is None:
                    raise ValueError(f"Linear layer {layer.node_name!r} has no quantized weights.")
                weight = np.asarray(layer.weight.values, dtype=np.int64)
                accum = np.matmul(qx.astype(np.int64), weight.T)
                if layer.bias_int32 is not None:
                    accum = accum + np.asarray(layer.bias_int32, dtype=np.int64)
                if np.any(accum < _INT32_MIN) or np.any(accum > _INT32_MAX):
                    raise OverflowError(f"INT32 accumulator overflow in layer {layer.node_name!r}.")
                qx = _requantize_per_last_channel_encoded(
                    accum, layer.requant_multipliers or [], layer.requant_shifts or []
                )
            else:
                if layer.op_type == "ReLU":
                    source = np.maximum(qx.astype(np.int16), 0).astype(np.int64)
                elif layer.op_type in ("Identity", "Flatten"):
                    source = qx.astype(np.int64)
                    if layer.op_type == "Flatten":
                        attributes = layer.attributes or {}
                        start = int(attributes.get("start_dim", 1))
                        end = int(attributes.get("end_dim", -1))
                        if start < 0:
                            start += source.ndim
                        if end < 0:
                            end += source.ndim
                        if start < 0 or end >= source.ndim or start > end:
                            raise ValueError(
                                f"Invalid Flatten dimensions {start}:{end} for rank {source.ndim}."
                            )
                        middle = int(np.prod(source.shape[start:end + 1]))
                        new_shape = source.shape[:start] + (middle,) + source.shape[end + 1:]
                        source = source.reshape(new_shape)
                else:
                    raise NotImplementedError(
                        f"Fixed-point backend does not support {layer.op_type!r}."
                    )
                multipliers = layer.requant_multipliers or []
                shifts = layer.requant_shifts or []
                if len(multipliers) != 1 or len(shifts) != 1:
                    raise ValueError(f"Invalid requantization constants for {layer.node_name!r}.")
                qx = _requantize_scalar_encoded(source, multipliers[0], shifts[0])
            trace[layer.output_name] = np.asarray(qx, dtype=np.int8).copy()

        return trace

    def run_quantized(self, input_data: np.ndarray) -> np.ndarray:
        """Execute the integer network and return only its final INT8 output."""
        return self.run_quantized_trace(input_data)[self.output_name]

    def run_integer(self, input_data: np.ndarray) -> np.ndarray:
        """Quantize real input at the boundary, then run the integer datapath."""
        return self.run_quantized(self.quantize_input(input_data))

    def predict(self, input_data: np.ndarray) -> np.ndarray:
        """Return dequantized floating-point outputs for comparison and convenience."""
        quantized = self.run_integer(input_data)
        scale = self.activation_ranges[self.output_name].scale
        return quantized.astype(np.float32) * np.float32(scale)

    def report(self) -> dict[str, Any]:
        return {
            "schema": "n2s.fixedpoint-report/v1",
            "model": self.graph.name,
            "weight_bits": self.weight_bits,
            "activation_bits": self.activation_bits,
            "accumulator_bits": self.accumulator_bits,
            "activation_ranges": {name: asdict(item) for name, item in self.activation_ranges.items()},
            "layers": [
                {
                    "node_name": item.node_name,
                    "op_type": item.op_type,
                    "input_scale": item.input_scale,
                    "output_scale": item.output_scale,
                    "weight_scales": item.weight.scales if item.weight else None,
                    "bias_int32": item.bias_int32,
                    "weight_parameter": item.weight_parameter,
                    "bias_parameter": item.bias_parameter,
                    "requant_multipliers": item.requant_multipliers,
                    "requant_shifts": item.requant_shifts,
                }
                for item in self.layers
            ],
            "limitations": [
                "Initial fixed-point backend supports sequential Linear, ReLU, Identity and Flatten graphs.",
                "Calibration uses symmetric min/max activation ranges.",
                "Weights and activations are signed INT8; biases and accumulators are INT32.",
                "Inference uses integer accumulation and Q31 integer requantization.",
                "This is a software reference simulator, not generated RTL or measured silicon performance.",
            ],
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize integer parameters and the scale metadata required for execution."""
        return {
            "schema": "n2s.fixedpoint-model/v1",
            "model": {
                "name": self.graph.name,
                "framework": self.graph.framework,
                "inputs": [asdict(item) for item in self.graph.inputs],
                "outputs": [asdict(item) for item in self.graph.outputs],
                "nodes": [asdict(item) for item in self.graph.nodes],
            },
            "configuration": {
                "weight_bits": self.weight_bits,
                "activation_bits": self.activation_bits,
                "accumulator_bits": self.accumulator_bits,
                "activation_quantization": "symmetric_signed_minmax",
                "weight_quantization": "symmetric_signed_per_output_channel",
                "requantization": "Q31_integer_multiplier_nearest_even",
            },
            "activation_ranges": {
                name: asdict(item) for name, item in self.activation_ranges.items()
            },
            "layers": [
                {
                    "node_name": layer.node_name,
                    "op_type": layer.op_type,
                    "input_name": layer.input_name,
                    "output_name": layer.output_name,
                    "input_scale": layer.input_scale,
                    "output_scale": layer.output_scale,
                    "weight": layer.weight.to_dict() if layer.weight else None,
                    "bias_int32": layer.bias_int32,
                    "bias_scale": layer.bias_scale,
                    "weight_parameter": layer.weight_parameter,
                    "bias_parameter": layer.bias_parameter,
                    "requant_multipliers": layer.requant_multipliers,
                    "requant_shifts": layer.requant_shifts,
                    "attributes": layer.attributes,
                }
                for layer in self.layers
            ],
        }


def layer_attributes(graph: ModelGraph, node_name: str) -> dict[str, Any]:
    for node in graph.nodes:
        if node.name == node_name:
            return node.attributes
    raise KeyError(node_name)


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _float_trace(graph: ModelGraph, input_batch: np.ndarray) -> dict[str, np.ndarray]:
    """Execute the supported sequential float graph and retain every activation."""
    if len(graph.inputs) != 1:
        raise NotImplementedError("Calibration currently requires exactly one graph input.")
    values: dict[str, np.ndarray] = {graph.inputs[0].name: np.asarray(input_batch)}
    current_name = graph.inputs[0].name

    for node in graph.nodes:
        if len(node.inputs) != 1 or node.inputs[0] != current_name or len(node.outputs) != 1:
            raise NotImplementedError(
                "Fixed-point calibration currently requires a strictly sequential, single-input graph."
            )
        x = values[current_name]
        if node.op_type == "Linear":
            if not node.parameters:
                raise ValueError(f"Linear node {node.name!r} has no weight parameter.")
            weight_param = graph.parameters[node.parameters[0]]
            weight = np.asarray(weight_param.values, dtype=np.dtype(weight_param.dtype))
            result = np.matmul(x, weight.T)
            if node.attributes.get("has_bias", False):
                if len(node.parameters) < 2:
                    raise ValueError(f"Linear node {node.name!r} declares bias but has none.")
                bias_param = graph.parameters[node.parameters[1]]
                result = result + np.asarray(
                    bias_param.values, dtype=np.dtype(bias_param.dtype)
                )
        elif node.op_type == "ReLU":
            result = np.maximum(x, 0)
        elif node.op_type == "Identity":
            result = x
        elif node.op_type == "Flatten":
            start = int(node.attributes["start_dim"])
            end = int(node.attributes.get("end_dim", -1))
            if start < 0:
                start += x.ndim
            if end < 0:
                end += x.ndim
            if start < 0 or end >= x.ndim or start > end:
                raise ValueError(
                    f"Flatten node {node.name!r} has invalid dimensions {start}:{end}."
                )
            middle = int(np.prod(x.shape[start:end + 1]))
            shape = x.shape[:start] + (middle,) + x.shape[end + 1:]
            result = x.reshape(shape)
        else:
            raise NotImplementedError(
                f"Fixed-point backend does not support operation {node.op_type!r}."
            )
        current_name = node.outputs[0]
        values[current_name] = np.asarray(result)

    return values


def _activation_range(name: str, values: list[np.ndarray]) -> ActivationRange:
    if not values:
        raise ValueError(f"No calibration values were collected for {name!r}.")
    non_empty = [np.asarray(item) for item in values if np.asarray(item).size]
    if not non_empty:
        raise ValueError(f"Calibration values for {name!r} are all empty.")
    minimum = min(float(np.min(item)) for item in non_empty)
    maximum = max(float(np.max(item)) for item in non_empty)
    if not math.isfinite(minimum) or not math.isfinite(maximum):
        raise ValueError(f"Calibration values for {name!r} contain NaN or infinity.")
    max_abs = max(abs(minimum), abs(maximum))
    scale = max_abs / _INT8_MAX if max_abs else 1.0
    return ActivationRange(
        name=name, minimum=minimum, maximum=maximum,
        scale=float(scale), samples=sum(int(item.size) for item in values),
    )


def _round_divide_by_power_of_two(value: int, shift: int) -> int:
    """Signed round-to-nearest-even division by 2**shift."""
    if shift <= 0:
        return value << (-shift)
    sign = -1 if value < 0 else 1
    quotient, remainder = divmod(abs(value), 1 << shift)
    halfway = 1 << (shift - 1)
    if remainder > halfway or (remainder == halfway and quotient & 1):
        quotient += 1
    return sign * quotient


def _quantize_multiplier(real_multiplier: float) -> tuple[int, int]:
    """Represent a positive real multiplier using a Q31 significand and exponent."""
    if not math.isfinite(real_multiplier) or real_multiplier <= 0:
        raise ValueError("Requantization multipliers must be finite and positive.")
    significand, exponent = math.frexp(real_multiplier)
    multiplier = int(round(significand * (1 << 31)))
    if multiplier == (1 << 31):
        multiplier //= 2
        exponent += 1
    return multiplier, exponent


def _multiply_by_quantized_multiplier(value: int, multiplier: int, exponent: int) -> int:
    product = int(value) * int(multiplier)
    return _round_divide_by_power_of_two(product, 31 - exponent)

def _requantize_scalar_encoded(
    values: np.ndarray, multiplier: int, exponent: int
) -> np.ndarray:
    source = np.asarray(values, dtype=np.int64)
    result = np.empty(source.shape, dtype=np.int64)
    source_flat = source.reshape(-1)
    result_flat = result.reshape(-1)
    for index, value in enumerate(source_flat):
        result_flat[index] = _multiply_by_quantized_multiplier(
            int(value), multiplier, exponent
        )
    return np.clip(result, _INT8_MIN, _INT8_MAX).astype(np.int8)


def _requantize_per_last_channel_encoded(
    values: np.ndarray, multipliers: list[int], exponents: list[int]
) -> np.ndarray:
    source = np.asarray(values, dtype=np.int64)
    if source.ndim == 0 or source.shape[-1] != len(multipliers) or len(multipliers) != len(exponents):
        raise ValueError("Per-channel requantization constants do not match the last dimension.")
    result = np.empty(source.shape, dtype=np.int64)
    source_flat = source.reshape(-1)
    result_flat = result.reshape(-1)
    channels = source.shape[-1]
    for index, value in enumerate(source_flat):
        channel = index % channels
        result_flat[index] = _multiply_by_quantized_multiplier(
            int(value), multipliers[channel], exponents[channel]
        )
    return np.clip(result, _INT8_MIN, _INT8_MAX).astype(np.int8)



def _requantize_scalar(values: np.ndarray, real_multiplier: float) -> np.ndarray:
    multiplier, exponent = _quantize_multiplier(real_multiplier)
    source = np.asarray(values, dtype=np.int64)
    result = np.empty(source.shape, dtype=np.int64)
    source_flat = source.reshape(-1)
    result_flat = result.reshape(-1)
    for index, value in enumerate(source_flat):
        result_flat[index] = _multiply_by_quantized_multiplier(
            int(value), multiplier, exponent
        )
    return np.clip(result, _INT8_MIN, _INT8_MAX).astype(np.int8)


def _requantize_per_last_channel(
    values: np.ndarray, real_multipliers: list[float]
) -> np.ndarray:
    source = np.asarray(values, dtype=np.int64)
    if source.ndim == 0 or source.shape[-1] != len(real_multipliers):
        raise ValueError("Per-channel requantization expects channels on the last dimension.")
    encoded = [_quantize_multiplier(item) for item in real_multipliers]
    result = np.empty(source.shape, dtype=np.int64)
    source_flat = source.reshape(-1)
    result_flat = result.reshape(-1)
    channels = source.shape[-1]
    for index, value in enumerate(source_flat):
        multiplier, exponent = encoded[index % channels]
        result_flat[index] = _multiply_by_quantized_multiplier(
            int(value), multiplier, exponent
        )
    return np.clip(result, _INT8_MIN, _INT8_MAX).astype(np.int8)


def compile_fixed_point(
    graph: ModelGraph,
    calibration_data: Iterable[Any] | np.ndarray,
    *,
    weight_bits: int = 8,
    activation_bits: int = 8,
) -> FixedPointModel:
    """Calibrate and compile a sequential dense graph into INT8/INT32 inference.

    Calibration batches must include the batch dimension. Input and every node
    output are calibrated using symmetric min/max ranges. Linear weights use
    per-output-channel scales; their biases are quantized to INT32 using the
    corresponding input_scale * weight_scale.
    """
    if weight_bits != 8 or activation_bits != 8:
        raise ValueError("The initial fixed-point inference backend currently requires 8-bit weights and activations.")
    validate_graph(graph)
    if len(graph.inputs) != 1 or len(graph.outputs) != 1:
        raise NotImplementedError("Fixed-point backend currently requires one input and one output.")
    if isinstance(calibration_data, np.ndarray) or hasattr(calibration_data, "detach"):
        batches = [calibration_data]
    else:
        batches = list(calibration_data)
    if not batches:
        raise ValueError("At least one calibration batch is required.")

    collected: dict[str, list[np.ndarray]] = {
        graph.inputs[0].name: []
    }
    for node in graph.nodes:
        if len(node.outputs) != 1:
            raise NotImplementedError("Fixed-point backend requires one output per node.")
        collected[node.outputs[0]] = []

    for batch in batches:
        array = _as_numpy(batch)
        trace = _float_trace(graph, array)
        for name in collected:
            if name not in trace:
                raise ValueError(f"Calibration did not produce activation {name!r}.")
            values = np.asarray(trace[name])
            if not np.all(np.isfinite(values)):
                raise ValueError(f"Calibration activation {name!r} contains NaN or infinity.")
            collected[name].append(values.copy())

    ranges = {
        name: _activation_range(name, samples)
        for name, samples in collected.items()
    }
    layers: list[FixedPointLayer] = []

    for node in graph.nodes:
        input_name, output_name = node.inputs[0], node.outputs[0]
        input_scale = ranges[input_name].scale
        output_scale = ranges[output_name].scale
        if node.op_type == "Linear":
            if not node.parameters:
                raise ValueError(f"Linear node {node.name!r} has no weight parameter.")
            weight_name = node.parameters[0]
            weight_parameter = graph.parameters[weight_name]
            weights = np.asarray(
                weight_parameter.values, dtype=np.dtype(weight_parameter.dtype)
            )
            if weights.ndim != 2:
                raise NotImplementedError("Fixed-point Linear currently requires a 2D weight matrix.")
            weight = quantize_array(
                weight_name, weights, bits=8, axis=0, role="weight"
            )
            bias_int32: list[int] | None = None
            bias_scale: list[float] | None = None
            if node.attributes.get("has_bias", False):
                if len(node.parameters) < 2:
                    raise ValueError(f"Linear node {node.name!r} declares bias but has none.")
                bias_parameter = graph.parameters[node.parameters[1]]
                bias = np.asarray(
                    bias_parameter.values, dtype=np.float64
                ).reshape(-1)
                if bias.size != len(weight.scales):
                    raise ValueError(f"Bias width mismatch in node {node.name!r}.")
                bias_scale = [input_scale * scale for scale in weight.scales]
                qbias = np.rint(bias / np.asarray(bias_scale))
                if np.any(qbias < _INT32_MIN) or np.any(qbias > _INT32_MAX):
                    raise OverflowError(f"INT32 bias overflow in node {node.name!r}.")
                bias_int32 = qbias.astype(np.int32).tolist()
            else:
                bias_int32 = [0] * len(weight.scales)
                bias_scale = [input_scale * scale for scale in weight.scales]
            ratios = [input_scale * scale / output_scale for scale in weight.scales]
            encoded = [_quantize_multiplier(item) for item in ratios]
            bias_name = node.parameters[1] if node.attributes.get("has_bias", False) else None
            layers.append(
                FixedPointLayer(
                    node_name=node.name, op_type=node.op_type,
                    input_name=input_name, output_name=output_name,
                    input_scale=input_scale, output_scale=output_scale,
                    weight=weight, bias_int32=bias_int32, bias_scale=bias_scale,
                    weight_parameter=weight_name, bias_parameter=bias_name,
                    requant_multipliers=[item[0] for item in encoded],
                    requant_shifts=[item[1] for item in encoded],
                    attributes=dict(node.attributes),
                )
            )
        elif node.op_type in ("ReLU", "Identity", "Flatten"):
            if node.op_type == "Flatten":
                start = int(node.attributes.get("start_dim", 1))
                end = int(node.attributes.get("end_dim", -1))
                if start == 0:
                    raise NotImplementedError("Fixed-point Flatten cannot flatten the batch axis.")
            multiplier, exponent = _quantize_multiplier(input_scale / output_scale)
            layers.append(
                FixedPointLayer(
                    node_name=node.name, op_type=node.op_type,
                    input_name=input_name, output_name=output_name,
                    input_scale=input_scale, output_scale=output_scale,
                    requant_multipliers=[multiplier],
                    requant_shifts=[exponent],
                    attributes=dict(node.attributes),
                )
            )
        else:
            raise NotImplementedError(
                f"Fixed-point backend does not support operation {node.op_type!r}."
            )

    return FixedPointModel(
        graph=graph, activation_ranges=ranges, layers=layers,
        weight_bits=weight_bits, activation_bits=activation_bits,
    )



def validate_fixed_point(
    model: FixedPointModel,
    validation_data: Iterable[Any] | np.ndarray,
    *,
    atol: float = 0.05,
    rtol: float = 0.05,
) -> dict[str, Any]:
    """Compare every dequantized INT8 activation with the floating-point IR.

    The report is diagnostic: it records layer-wise numerical error and
    quantized boundary occupancy. The overall pass flag uses NumPy's
    allclose criterion with the caller-supplied absolute and relative tolerances.
    """
    if not math.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and non-negative.")
    if not math.isfinite(rtol) or rtol < 0:
        raise ValueError("rtol must be finite and non-negative.")

    if isinstance(validation_data, np.ndarray) or hasattr(validation_data, "detach"):
        batches = [_as_numpy(validation_data)]
    else:
        batches = [_as_numpy(item) for item in validation_data]
    if not batches:
        raise ValueError("At least one validation batch is required.")
    if any(batch.ndim < 1 or batch.shape[0] == 0 for batch in batches):
        raise ValueError("Validation batches must have a non-empty batch dimension.")
    try:
        inputs = np.concatenate(batches, axis=0)
    except ValueError as exc:
        raise ValueError("Validation batches must have matching non-batch dimensions.") from exc
    if not np.issubdtype(inputs.dtype, np.number):
        raise TypeError("Validation data must be numeric.")
    if not np.all(np.isfinite(inputs)):
        raise ValueError("Validation data contains NaN or infinity.")

    floating_trace = _float_trace(model.graph, inputs)
    quantized_trace = model.run_quantized_trace(model.quantize_input(inputs))
    names = [model.input_name, *[layer.output_name for layer in model.layers]]
    diagnostics: list[dict[str, Any]] = []
    all_passed = True

    for index, name in enumerate(names):
        if name not in floating_trace or name not in quantized_trace:
            raise ValueError(f"Validation trace is missing activation {name!r}.")
        reference = np.asarray(floating_trace[name], dtype=np.float64)
        quantized = np.asarray(quantized_trace[name], dtype=np.int8)
        if reference.shape != quantized.shape:
            raise ValueError(
                f"Activation shape mismatch for {name!r}: "
                f"float {reference.shape}, quantized {quantized.shape}."
            )
        scale = model.activation_ranges[name].scale
        actual = quantized.astype(np.float64) * scale
        error = actual - reference
        absolute_error = np.abs(error)
        reference_rms = float(np.sqrt(np.mean(np.square(reference))))
        rmse = float(np.sqrt(np.mean(np.square(error))))
        reference_norm = float(np.linalg.norm(reference.reshape(-1)))
        actual_norm = float(np.linalg.norm(actual.reshape(-1)))
        if reference_norm == 0.0 and actual_norm == 0.0:
            cosine_similarity = 1.0
        elif reference_norm == 0.0 or actual_norm == 0.0:
            cosine_similarity = 0.0
        else:
            cosine_similarity = float(
                np.dot(reference.reshape(-1), actual.reshape(-1))
                / (reference_norm * actual_norm)
            )
        passed = bool(np.allclose(actual, reference, atol=atol, rtol=rtol))
        all_passed = all_passed and passed
        boundary_count = int(np.count_nonzero(np.abs(quantized.astype(np.int16)) == 127))
        total = int(quantized.size)
        diagnostics.append(
            {
                "index": index,
                "tensor": name,
                "node_name": None if index == 0 else model.layers[index - 1].node_name,
                "op_type": "Input" if index == 0 else model.layers[index - 1].op_type,
                "elements": total,
                "scale": float(scale),
                "max_absolute_error": float(np.max(absolute_error)),
                "mean_absolute_error": float(np.mean(absolute_error)),
                "rmse": rmse,
                "relative_rmse": (
                    float(rmse / reference_rms)
                    if reference_rms
                    else (0.0 if rmse == 0.0 else None)
                ),
                "mean_signed_error": float(np.mean(error)),
                "cosine_similarity": cosine_similarity,
                "quantized_zero_fraction": float(np.count_nonzero(quantized == 0) / total),
                "quantized_int8_boundary_fraction": float(boundary_count / total),
                "quantized_int8_boundary_count": boundary_count,
                "passed": passed,
            }
        )

    input_scale = model.activation_ranges[model.input_name].scale
    clipped_input_count = int(
        np.count_nonzero(np.abs(inputs.astype(np.float64) / input_scale) > 127.0)
    )
    return {
        "schema": "n2s.fixedpoint-validation/v1",
        "model": model.graph.name,
        "samples": int(inputs.shape[0]),
        "input_shape": list(inputs.shape),
        "atol": float(atol),
        "rtol": float(rtol),
        "passed": bool(all_passed),
        "input_clipped_element_count": clipped_input_count,
        "input_element_count": int(inputs.size),
        "layers": diagnostics,
        "notes": [
            "Validation compares the fixed-point simulator with the floating-point N2S IR, not directly with fabricated hardware.",
            "The pass flag applies NumPy allclose independently to every activation tensor.",
            "INT8 boundary fraction measures values equal to -127 or 127; it is not a direct count of clipping events.",
            "Use an independent holdout dataset for an unbiased validation estimate.",
        ],
    }
