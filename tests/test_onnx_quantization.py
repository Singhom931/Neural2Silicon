import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper

from n2s.frontend.onnx import from_onnx
from n2s.quantization import quantize_graph_weights


def test_onnx_gemm_weights_are_quantizable_and_biases_stay_float():
    x_info = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["batch", 3])
    y_info = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["batch", 2])
    weight = np.array([[0.2, -0.3, 0.5], [0.7, 0.1, -0.2]], dtype=np.float32)
    bias = np.array([0.1, -0.1], dtype=np.float32)
    node = helper.make_node("Gemm", ["X", "W", "B"], ["Y"], transB=1)
    graph_proto = helper.make_graph(
        [node], "gemm", [x_info], [y_info],
        [numpy_helper.from_array(weight, "W"), numpy_helper.from_array(bias, "B")],
    )
    model = helper.make_model(graph_proto, opset_imports=[helper.make_opsetid("", 13)])
    graph = from_onnx(model)
    quantized = quantize_graph_weights(graph, bits=8)
    assert list(quantized.quantized_parameters) == ["W"]
    assert quantized.quantized_parameters["W"].axis == 0
