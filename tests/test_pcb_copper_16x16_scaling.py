"""Bounded 16x16 geometry and bus-routing scalability smoke test."""
import subprocess
import sys

import pytest


def test_sixteen_by_sixteen_geometry_and_bus_routing_complete_within_budget():
    script = r"""
import json
import numpy as np
from n2s.backend.pcb_copper import encode_fixed_weight_matrix
from n2s.backend.pcb_route import build_resistor_routes
from n2s.backend.pcb_bus import build_bus_routes

seed = np.asarray([
    [1.0, -0.5, 0.25, 0.0],
    [-0.25, 0.75, 0.0, -1.0],
    [0.5, 0.125, -0.75, 0.25],
    [0.0, -0.5, 1.0, -0.25],
], dtype=np.float64)
weights = np.resize(seed, (16, 16))
design = encode_fixed_weight_matrix(weights)
routes = build_resistor_routes(design)
buses = build_bus_routes(routes)
print(json.dumps({
    "matrix_shape": design["matrix_shape"],
    "weight_count": design["weight_count"],
    "trace_count": routes["trace_count"],
    "pad_count": routes["pad_count"],
    "net_count": buses["net_count"],
    "endpoint_via_count": buses["endpoint_via_count"],
    "segment_count": buses["segment_count"],
    "connectivity_status": buses["connectivity_status"],
    "manufacturing_status": buses["manufacturing_status"],
}))
"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("16x16 geometry and bus routing exceeded the 300-second smoke-test budget.")

    import json

    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["matrix_shape"] == [16, 16]
    assert report["weight_count"] == 256
    assert report["trace_count"] == 512
    assert report["pad_count"] == 1024
    assert report["net_count"] == 48
    assert report["endpoint_via_count"] == 1024
    assert report["segment_count"] > 0
    assert report["connectivity_status"].startswith("logical_bus_centerlines_connect")
    assert report["manufacturing_status"] == "routing_centerlines_and_through_vias_only_not_kicad_drc"
