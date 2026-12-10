import pytest
torch = pytest.importorskip("torch")
from torch import nn
from n2s.frontend.pytorch import UnsupportedModelError, from_pytorch
from n2s.validation import compare_outputs

def test_sequential_import_and_equivalence():
    torch.manual_seed(3)
    model = nn.Sequential(nn.Linear(4,5), nn.ReLU(), nn.Linear(5,2)).eval()
    graph = from_pytorch(model, torch.randn(1,4))
    assert graph.parameter_count() == sum(p.numel() for p in model.parameters())
    result = compare_outputs(model, graph, torch.randn(7,4))
    assert result["passed"]
    assert result["max_absolute_error"] < 1e-5

def test_unsupported_module_fails_explicitly():
    model = nn.Sequential(nn.Linear(4,4), nn.Sigmoid())
    with pytest.raises(UnsupportedModelError):
        from_pytorch(model, torch.randn(1,4))
