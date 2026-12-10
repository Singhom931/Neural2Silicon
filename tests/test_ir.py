import numpy as np
import pytest

from n2s.ir import IRValidationError, ModelGraph, Node, Parameter, TensorSpec, validate_graph
from n2s.validation import evaluate_numpy


def test_parameter_count_and_summary():
    weight = Parameter.from_array("dense.weight", np.zeros((3, 2), dtype=np.float32))
    graph = ModelGraph(
        "test", "test", [TensorSpec("input_0", [1, 2])], [TensorSpec("out", [1, 3])],
        [Node("dense", "Linear", ["input_0"], ["out"], parameters=["dense.weight"])],
        {"dense.weight": weight},
    )
    assert graph.parameter_count() == 6
    assert "Parameters: 6" in graph.summary()
    validate_graph(graph)


def test_validator_rejects_undefined_input():
    graph = ModelGraph(
        "bad", "test", [TensorSpec("x", [1])], [TensorSpec("y", [1])],
        [Node("n", "Identity", ["missing"], ["y"])], {},
    )
    with pytest.raises(IRValidationError, match="before it is defined"):
        validate_graph(graph)


def test_numpy_evaluator_handles_multiple_inputs_and_broadcast_add():
    graph = ModelGraph(
        "add", "test", [TensorSpec("x", [2, 3]), TensorSpec("bias", [3])],
        [TensorSpec("y", [2, 3])], [Node("add", "Add", ["x", "bias"], ["y"])], {},
    )
    result = evaluate_numpy(graph, {"x": np.ones((2, 3)), "bias": np.array([1, 2, 3])})
    np.testing.assert_array_equal(result, [[2, 3, 4], [2, 3, 4]])
