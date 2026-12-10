import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn

from n2s.fixedpoint import compile_fixed_point
from n2s.frontend.pytorch import from_pytorch


def make_model():
    torch.manual_seed(23)
    return nn.Sequential(
        nn.Linear(4, 7), nn.ReLU(), nn.Linear(7, 3)
    ).eval()


def test_fixedpoint_int8_inference_matches_float_model():
    model = make_model()
    graph = from_pytorch(model, torch.randn(1, 4))
    calibration = torch.randn(512, 4)
    fixed = compile_fixed_point(graph, calibration)

    test_input = torch.randn(128, 4)
    expected = model(test_input).detach().numpy()
    actual = fixed.predict(test_input.numpy())

    assert fixed.run_integer(test_input.numpy()).dtype == np.int8
    assert np.max(np.abs(expected - actual)) < 0.06
    assert fixed.report()["accumulator_bits"] == 32


def test_fixedpoint_supports_dynamic_batch_and_reports_scales():
    model = make_model()
    graph = from_pytorch(model, torch.randn(1, 4))
    fixed = compile_fixed_point(graph, [torch.randn(32, 4), torch.randn(64, 4)])

    result = fixed.run_integer(np.random.default_rng(4).normal(size=(19, 4)).astype(np.float32))
    assert result.shape == (19, 3)
    report = fixed.report()
    assert report["weight_bits"] == 8
    assert report["activation_bits"] == 8
    assert set(report["activation_ranges"]) == {
        "input_0", "tensor_0", "tensor_1", "tensor_2"
    }


def test_fixedpoint_rejects_unsupported_operator():
    model = make_model()
    graph = from_pytorch(model, torch.randn(1, 4))
    graph.nodes[1].op_type = "Sigmoid"
    with pytest.raises(NotImplementedError, match="Sigmoid"):
        compile_fixed_point(graph, torch.randn(32, 4))


def test_integer_input_path_uses_serialized_q31_constants():
    model = make_model()
    graph = from_pytorch(model, torch.randn(1, 4))
    fixed = compile_fixed_point(graph, torch.randn(64, 4))
    sample = torch.randn(11, 4).numpy()
    quantized_input = fixed.quantize_input(sample)
    assert quantized_input.dtype == np.int8
    assert np.array_equal(fixed.run_integer(sample), fixed.run_quantized(quantized_input))
    artifact = fixed.to_dict()
    assert all(layer["requant_multipliers"] for layer in artifact["layers"])
    assert all(layer["requant_shifts"] for layer in artifact["layers"])


def test_fixedpoint_rejects_empty_calibration_data():
    model = make_model()
    graph = from_pytorch(model, torch.randn(1, 4))
    with pytest.raises(ValueError, match="calibration batch"):
        compile_fixed_point(graph, [])
