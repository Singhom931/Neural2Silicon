import numpy as np
from n2s.ir import ModelGraph, Node, Parameter, TensorSpec

def test_parameter_count_and_summary():
    weight = Parameter.from_array("dense.weight", np.zeros((3, 2), dtype=np.float32))
    graph = ModelGraph("test", "test", [TensorSpec("input_0", [1,2])],
        [TensorSpec("out", [1,3])],
        [Node("dense", "Linear", ["input_0"], ["out"], parameters=["dense.weight"])],
        {"dense.weight": weight})
    assert graph.parameter_count() == 6
    assert "Parameters: 6" in graph.summary()
