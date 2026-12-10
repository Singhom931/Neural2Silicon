"""Numerical evaluation and validation utilities for imported graphs."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from n2s.ir import ModelGraph, validate_graph


def evaluate_numpy(
    graph: ModelGraph, input_data: np.ndarray | Mapping[str, np.ndarray]
) -> np.ndarray | dict[str, np.ndarray]:
    """Evaluate supported N2S ops with NumPy."""
    validate_graph(graph)
    if isinstance(input_data, Mapping):
        supplied = {name: np.asarray(value) for name, value in input_data.items()}
    else:
        if len(graph.inputs) != 1:
            raise ValueError("Pass a mapping of input names to arrays for multi-input graphs.")
        supplied = {graph.inputs[0].name: np.asarray(input_data)}

    required = {spec.name for spec in graph.inputs}
    for spec in graph.inputs:
        actual = supplied.get(spec.name)
        if actual is None:
            continue
        if actual.ndim != len(spec.shape):
            raise ValueError(
                f"Input {spec.name!r} has rank {actual.ndim}; expected rank {len(spec.shape)}."
            )
        for axis, (expected_dim, actual_dim) in enumerate(zip(spec.shape, actual.shape)):
            if isinstance(expected_dim, int) and expected_dim != actual_dim:
                raise ValueError(
                    f"Input {spec.name!r} dimension {axis} is {actual_dim}; expected {expected_dim}."
                )
    missing = required - supplied.keys()
    if missing:
        raise ValueError(f"Missing graph inputs: {', '.join(sorted(missing))}.")
    extra = supplied.keys() - required
    if extra:
        raise ValueError(f"Unexpected graph inputs: {', '.join(sorted(extra))}.")

    values: dict[str, np.ndarray] = supplied

    def resolve(name: str) -> np.ndarray:
        if name in values:
            return values[name]
        if name in graph.parameters:
            parameter = graph.parameters[name]
            return np.asarray(parameter.values, dtype=np.dtype(parameter.dtype))
        raise KeyError(f"No runtime value or parameter found for {name!r}.")

    for node in graph.nodes:
        args = [resolve(name) for name in node.inputs]
        op = node.op_type
        if op == "Linear":
            if not node.parameters:
                raise ValueError(f"Linear node {node.name!r} has no weight parameter.")
            x = args[0]
            weight_parameter = graph.parameters[node.parameters[0]]
            weight = np.asarray(
                weight_parameter.values, dtype=np.dtype(weight_parameter.dtype)
            )
            result = np.matmul(x, weight.T)
            if node.attributes.get("has_bias", False):
                bias_parameter = graph.parameters[node.parameters[1]]
                bias = np.asarray(
                    bias_parameter.values, dtype=np.dtype(bias_parameter.dtype)
                )
                result = result + bias
        elif op == "Gemm":
            if len(args) < 2:
                raise ValueError(f"Gemm node {node.name!r} requires A and B operands.")
            a, b = args[0], args[1]
            if int(node.attributes.get("transA", 0)):
                a = np.swapaxes(a, -1, -2)
            if int(node.attributes.get("transB", 0)):
                b = np.swapaxes(b, -1, -2)
            result = float(node.attributes.get("alpha", 1.0)) * np.matmul(a, b)
            if len(args) >= 3:
                result = result + float(node.attributes.get("beta", 1.0)) * args[2]
        elif op == "MatMul":
            result = np.matmul(args[0], args[1])
        elif op == "Add":
            result = np.add(args[0], args[1])
        elif op in ("ReLU", "Relu"):
            result = np.maximum(args[0], 0)
        elif op == "Sigmoid":
            x = args[0]
            result = np.empty_like(x, dtype=np.result_type(x, np.float32))
            positive = x >= 0
            result[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
            exp_x = np.exp(x[~positive])
            result[~positive] = exp_x / (1.0 + exp_x)
        elif op == "Tanh":
            result = np.tanh(args[0])
        elif op == "Identity":
            result = args[0]
        elif op == "Flatten":
            x = args[0]
            if "start_dim" in node.attributes:
                start = int(node.attributes["start_dim"])
                end = int(node.attributes.get("end_dim", -1))
                if start < 0:
                    start += x.ndim
                if end < 0:
                    end += x.ndim
                if start < 0 or end >= x.ndim or start > end:
                    raise ValueError(
                        f"Flatten node {node.name!r} has invalid dimensions {start}:{end} "
                        f"for rank {x.ndim}."
                    )
                middle = int(np.prod(x.shape[start : end + 1]))
                new_shape = x.shape[:start] + (middle,) + x.shape[end + 1 :]
                result = x.reshape(new_shape)
            else:
                axis = int(node.attributes.get("axis", 1))
                if axis < 0:
                    axis += x.ndim
                if axis < 0 or axis > x.ndim:
                    raise ValueError(
                        f"Flatten node {node.name!r} has invalid axis {axis} for rank {x.ndim}."
                    )
                result = x.reshape(int(np.prod(x.shape[:axis])), int(np.prod(x.shape[axis:])))
        else:
            raise NotImplementedError(f"NumPy evaluator does not support {op!r}.")

        if len(node.outputs) != 1:
            raise NotImplementedError(
                f"Evaluator expects one output per node; {node.name!r} has {len(node.outputs)}."
            )
        values[node.outputs[0]] = np.asarray(result)

    outputs = {spec.name: resolve(spec.name) for spec in graph.outputs}
    if len(outputs) == 1:
        return next(iter(outputs.values()))
    return outputs


def compare_outputs(
    source_model: Any,
    graph: ModelGraph,
    test_input: Any,
    *,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> dict[str, float | bool]:
    """Compare source PyTorch output against the NumPy IR evaluator."""
    import torch

    was_training = source_model.training
    source_model.eval()
    try:
        with torch.no_grad():
            expected = source_model(test_input).detach().cpu().numpy()
    finally:
        source_model.train(was_training)
    actual = evaluate_numpy(graph, test_input.detach().cpu().numpy())
    if isinstance(actual, dict):
        raise ValueError("compare_outputs currently expects a single-output PyTorch model.")
    error = float(np.max(np.abs(expected - actual))) if expected.size else 0.0
    return {
        "passed": bool(np.allclose(expected, actual, atol=atol, rtol=rtol)),
        "max_absolute_error": error,
        "atol": atol,
        "rtol": rtol,
    }
