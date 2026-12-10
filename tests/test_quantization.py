import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn

from n2s.frontend.pytorch import from_pytorch
from n2s.quantization import quantize_array, quantize_graph_weights
from n2s.validation import evaluate_numpy


def test_symmetric_int8_quantization_and_bounds():
    values = np.array([-1.0, -0.5, 0.0, 0.25, 1.0], dtype=np.float32)
    result = quantize_array("weights", values, bits=8)
    qvalues = np.asarray(result.values)
    assert qvalues.min() >= -128 and qvalues.max() <= 127
    assert result.zero_point == 0
    np.testing.assert_allclose(result.dequantize(), values, atol=result.scales[0] / 2)


def test_per_channel_scales_and_zero_channel():
    values = np.array([[1.0, -1.0], [0.0, 0.0]], dtype=np.float32)
    result = quantize_array("w", values, bits=8, axis=0)
    assert len(result.scales) == 2
    assert result.scales[1] == 1.0
    np.testing.assert_array_equal(result.values[1], [0, 0])
    np.testing.assert_allclose(result.dequantize(), values, atol=result.scales[0] / 2)


def test_quantized_model_preserves_bias_and_reports_error():
    torch.manual_seed(17)
    model = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 2)).eval()
    graph = from_pytorch(model, torch.randn(1, 4))
    quantized = quantize_graph_weights(graph, bits=8, per_channel=True)
    assert len(quantized.quantized_parameters) == 2
    assert all(item.bits == 8 for item in quantized.quantized_parameters.values())
    assert len(quantized.report()["unquantized_parameters"]) == 2
    qgraph = quantized.dequantized_graph()
    sample = torch.randn(8, 4).numpy()
    expected = evaluate_numpy(graph, sample)
    actual = evaluate_numpy(qgraph, sample)
    assert np.max(np.abs(expected - actual)) < 0.02
    artifact = quantized.to_dict()
    assert artifact["schema"] == "n2s.quantized-model/v1"
    assert all(p["kind"] == "quantized" for p in artifact["parameters"].values() if p["role"] == "weight")
    assert all(p["kind"] == "floating" for p in artifact["parameters"].values() if p["role"] == "bias")


def test_invalid_bits_and_non_finite_values_rejected():
    with pytest.raises(ValueError, match="bits"):
        quantize_array("w", np.ones(3), bits=1)
    with pytest.raises(ValueError, match="NaN or infinity"):
        quantize_array("w", np.array([1.0, np.nan]))
