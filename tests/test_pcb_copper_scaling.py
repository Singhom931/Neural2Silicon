"""Smoke-test the copper geometry and logical bus planner above the 4x4 demo."""
import numpy as np

from n2s.backend.pcb_copper import encode_fixed_weight_matrix
from n2s.backend.pcb_route import build_resistor_routes
from n2s.backend.pcb_bus import build_bus_routes


def test_eight_by_eight_matrix_generates_geometry_and_bus_topology():
    weights = np.resize(
        np.asarray(
            [
                [1.0, -0.5, 0.25, 0.0],
                [-0.25, 0.75, 0.0, -1.0],
                [0.5, 0.125, -0.75, 0.25],
                [0.0, -0.5, 1.0, -0.25],
            ],
            dtype=np.float64,
        ),
        (8, 8),
    )
    design = encode_fixed_weight_matrix(weights)
    routes = build_resistor_routes(design)
    buses = build_bus_routes(routes)

    assert design["matrix_shape"] == [8, 8]
    assert design["weight_count"] == 64
    assert routes["trace_count"] == 128
    assert routes["pad_count"] == 256
    assert buses["net_count"] == 24
    assert buses["endpoint_via_count"] == 256
    assert buses["segment_count"] > 0
    assert buses["connectivity_status"].startswith("logical_bus_centerlines_connect")
    # This is a scaling smoke test, not DRC or fabrication qualification.
    assert buses["manufacturing_status"] == "routing_centerlines_and_through_vias_only_not_kicad_drc"
