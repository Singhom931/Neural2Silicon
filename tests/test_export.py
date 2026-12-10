import numpy as np
import torch
from torch import nn

from n2s.export import export_json, load_json
from n2s.frontend.pytorch import from_pytorch
from n2s.validation import evaluate_numpy


def test_json_round_trip(tmp_path):
    model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2)).eval()
    graph = from_pytorch(model, torch.randn(1, 3))
    path = export_json(graph, tmp_path / "model.json")
    loaded = load_json(path)
    assert loaded.parameter_count() == graph.parameter_count()
    sample = torch.randn(5, 3).numpy()
    actual = evaluate_numpy(loaded, sample)
    expected = model(torch.from_numpy(sample)).detach().numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    assert actual.dtype == np.float32
