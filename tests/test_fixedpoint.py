import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn

from n2s.fixedpoint import compile_fixed_point, validate_fixed_point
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



def test_fixedpoint_trace_matches_final_integer_output_and_reports_each_layer():
    model = make_model()
    graph = from_pytorch(model, torch.randn(1, 4))
    calibration = torch.randn(512, 4)
    fixed = compile_fixed_point(graph, calibration)
    validation = torch.randn(96, 4).numpy()

    quantized_input = fixed.quantize_input(validation)
    trace = fixed.run_quantized_trace(quantized_input)
    assert trace[fixed.input_name].shape == quantized_input.shape
    assert np.array_equal(trace[fixed.output_name], fixed.run_quantized(quantized_input))

    report = validate_fixed_point(fixed, validation, atol=0.1, rtol=0.1)
    assert report["schema"] == "n2s.fixedpoint-validation/v1"
    assert report["samples"] == len(validation)
    assert report["passed"] is True
    assert [layer["op_type"] for layer in report["layers"]] == [
        "Input", "Linear", "ReLU", "Linear"
    ]
    for layer in report["layers"]:
        assert layer["elements"] > 0
        assert layer["max_absolute_error"] >= 0
        assert 0.0 <= layer["quantized_zero_fraction"] <= 1.0
        assert 0.0 <= layer["quantized_int8_boundary_fraction"] <= 1.0
        assert -1.000001 <= layer["cosine_similarity"] <= 1.000001


def test_fixedpoint_validation_accepts_multiple_batches_and_rejects_bad_data():
    model = make_model()
    graph = from_pytorch(model, torch.randn(1, 4))
    fixed = compile_fixed_point(graph, torch.randn(256, 4))
    report = validate_fixed_point(
        fixed, [torch.randn(16, 4), torch.randn(24, 4)], atol=0.1, rtol=0.1
    )
    assert report["samples"] == 40

    with pytest.raises(ValueError, match="At least one validation batch"):
        validate_fixed_point(fixed, [])
    with pytest.raises(ValueError, match="NaN or infinity"):
        validate_fixed_point(fixed, np.array([[np.nan, 0, 0, 0]], dtype=np.float32))
    with pytest.raises(ValueError, match="atol"):
        validate_fixed_point(fixed, np.zeros((1, 4)), atol=-1)
