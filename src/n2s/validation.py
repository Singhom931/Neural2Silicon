"""Numerical validation for imported graphs."""
from __future__ import annotations
from typing import Any
import numpy as np
from n2s.ir import ModelGraph

def evaluate_numpy(graph: ModelGraph, input_array: np.ndarray) -> np.ndarray:
    values = {"input_0": np.asarray(input_array)}
    for node in graph.nodes:
        x = values[node.inputs[0]]
        if node.op_type == "Linear":
            w = np.asarray(graph.parameters[node.parameters[0]].values)
            y = np.matmul(x, w.T)
            if node.attributes["has_bias"]:
                y = y + np.asarray(graph.parameters[node.parameters[1]].values)
        elif node.op_type == "ReLU":
            y = np.maximum(x, 0)
        elif node.op_type == "Identity":
            y = x
        elif node.op_type == "Flatten":
            start, end = node.attributes["start_dim"], node.attributes["end_dim"]
            shape = list(x.shape)
            size = int(np.prod(shape[start:end + 1]))
            y = x.reshape(shape[:start] + [size] + shape[end + 1:])
        else:
            raise NotImplementedError(f"IR evaluator does not support {node.op_type}")
        values[node.outputs[0]] = y
    return values[graph.outputs[0].name]

def compare_outputs(source_model: Any, graph: ModelGraph, test_input: Any,
                    *, atol: float = 1e-6, rtol: float = 1e-5) -> dict[str, float | bool]:
    """Compare the source model and IR evaluator without changing the model's mode."""
    import torch
    was_training = source_model.training
    source_model.eval()
    try:
        with torch.no_grad():
            expected = source_model(test_input).detach().cpu().numpy()
    finally:
        source_model.train(was_training)
    actual = evaluate_numpy(graph, test_input.detach().cpu().numpy())
    error = float(np.max(np.abs(expected - actual))) if expected.size else 0.0
    return {"passed": bool(np.allclose(expected, actual, atol=atol, rtol=rtol)),
            "max_absolute_error": error, "atol": atol, "rtol": rtol}
