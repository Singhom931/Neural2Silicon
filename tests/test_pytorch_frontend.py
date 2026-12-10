import pytest

torch = pytest.importorskip("torch")
from torch import nn

from n2s.frontend.pytorch import UnsupportedModelError, from_pytorch
from n2s.validation import compare_outputs, evaluate_numpy


def test_sequential_import_and_equivalence():
    torch.manual_seed(3)
    model = nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 2)).eval()
    graph = from_pytorch(model, torch.randn(1, 4))
    assert graph.parameter_count() == sum(p.numel() for p in model.parameters())
    result = compare_outputs(model, graph, torch.randn(7, 4))
    assert result["passed"]
    assert result["max_absolute_error"] < 1e-5


def test_dynamic_batch_dimension_and_model_mode_are_preserved():
    torch.manual_seed(5)
    model = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 2))
    model.train()
    graph = from_pytorch(model, torch.randn(1, 4))
    assert model.training is True
    assert graph.inputs[0].shape == [None, 4]
    assert graph.outputs[0].shape == [None, 2]
    batch = torch.randn(9, 4)
    result = compare_outputs(model, graph, batch)
    assert result["passed"]
    assert model.training is True
    assert evaluate_numpy(graph, batch.numpy()).shape == (9, 2)


def test_flatten_identity_and_bias_free_linear():
    torch.manual_seed(11)
    model = nn.Sequential(
        nn.Flatten(), nn.Linear(3 * 4 * 4, 5, bias=False), nn.Identity(),
        nn.ReLU(), nn.Linear(5, 2),
    ).eval()
    graph = from_pytorch(model, torch.randn(1, 3, 4, 4))
    assert graph.parameter_count() == sum(p.numel() for p in model.parameters())
    result = compare_outputs(model, graph, torch.randn(3, 3, 4, 4))
    assert result["passed"]
    assert result["max_absolute_error"] < 1e-5


def test_unsupported_module_fails_explicitly():
    model = nn.Sequential(nn.Linear(4, 4), nn.Sigmoid())
    with pytest.raises(UnsupportedModelError):
        from_pytorch(model, torch.randn(1, 4))


def test_partial_flatten_dimensions_are_preserved():
    model = nn.Sequential(nn.Flatten(start_dim=1, end_dim=2), nn.Linear(5, 3)).eval()
    graph = from_pytorch(model, torch.randn(2, 3, 4, 5))
    values = torch.randn(2, 3, 4, 5)
    assert compare_outputs(model, graph, values)["passed"]
    assert evaluate_numpy(graph, values.numpy()).shape == (2, 12, 3)
