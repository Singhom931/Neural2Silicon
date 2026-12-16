import pytest

from n2s.backend.architecture import estimate_one_multiplier_per_neuron


def fixture_model():
    return {
        "model": {"name": "test-mlp"},
        "layers": [
            {"node_name": "fc1", "op_type": "Linear", "weight": {"shape": [5, 4]}},
            {"node_name": "relu", "op_type": "ReLU"},
            {"node_name": "fc2", "op_type": "Linear", "weight": {"shape": [2, 5]}},
        ],
    }


def test_one_multiplier_per_neuron_resource_and_cycle_estimate():
    report = estimate_one_multiplier_per_neuron(fixture_model(), clock_mhz=250)
    assert report["fully_parallel"]["multiplier_count"] == 30
    assert report["one_multiplier_per_neuron"]["multiplier_count"] == 7
    assert report["one_multiplier_per_neuron"]["multiplier_count_reduction_percent"] == pytest.approx(76.6666667)
    assert report["fully_parallel"]["ideal_cycles"] == 1
    assert report["one_multiplier_per_neuron"]["ideal_cycles"] == 11
    assert report["fully_parallel"]["ideal_compute_latency_ns"] == 4
    assert report["one_multiplier_per_neuron"]["ideal_compute_latency_ns"] == 44
    assert report["one_multiplier_per_neuron"]["latency_increase_percent"] == 1000


def test_estimator_rejects_invalid_clock():
    with pytest.raises(ValueError, match="clock_mhz"):
        estimate_one_multiplier_per_neuron(fixture_model(), clock_mhz=0)


def test_estimator_rejects_model_without_dense_layers():
    with pytest.raises(ValueError, match="no Linear layers"):
        estimate_one_multiplier_per_neuron({"layers": [{"op_type": "ReLU"}]})
