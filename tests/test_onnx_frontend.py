import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from n2s.frontend.onnx import UnsupportedONNXOperator, from_onnx
from n2s.validation import evaluate_numpy


def make_gemm_model():
    x_info = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["batch", 4])
    y_info = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["batch", 2])
    w1 = np.arange(12, dtype=np.float32).reshape(3, 4) / 20
    b1 = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    w2 = np.arange(6, dtype=np.float32).reshape(2, 3) / 15
    b2 = np.array([0.05, -0.1], dtype=np.float32)
    initializers = [
        numpy_helper.from_array(w1, "W1"), numpy_helper.from_array(b1, "B1"),
        numpy_helper.from_array(w2, "W2"), numpy_helper.from_array(b2, "B2"),
    ]
    nodes = [
        helper.make_node("Gemm", ["X", "W1", "B1"], ["H0"], name="dense1", transB=1),
        helper.make_node("Relu", ["H0"], ["H1"], name="relu1"),
        helper.make_node("Gemm", ["H1", "W2", "B2"], ["Y"], name="dense2", transB=1),
    ]
    graph = helper.make_graph(nodes, "mlp", [x_info], [y_info], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    return model


def test_import_onnx_gemm_relu_and_match_reference_evaluator():
    model = make_gemm_model()
    graph = from_onnx(model)
    x = np.arange(20, dtype=np.float32).reshape(5, 4) / 10
    expected = ReferenceEvaluator(model).run(None, {"X": x})[0]
    actual = evaluate_numpy(graph, x)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    assert graph.parameter_count() == 3 * 4 + 3 + 2 * 3 + 2
    assert graph.inputs[0].shape == ["batch", 4]
    assert graph.parameters["W1"].role == "weight"
    assert graph.parameters["B1"].role == "bias"
    assert graph.metadata["parameter_axes"] == {"W1": 0, "W2": 0}


def test_unsupported_onnx_operator_fails_explicitly():
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])
    node = helper.make_node("Softmax", ["X"], ["Y"])
    model = helper.make_model(helper.make_graph([node], "unsupported", [x], [y]))
    with pytest.raises(UnsupportedONNXOperator, match="Softmax"):
        from_onnx(model)
