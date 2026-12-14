import math

import numpy as np

from n2s.backend.pcb_copper import encode_fixed_weight_matrix
from n2s.backend.pcb_route import build_resistor_routes


def test_route_builder_emits_two_real_centerlines_per_weight():
    weights = np.array(
        [[1.0, -0.5, 0.25, 0.0],
         [-0.25, 0.75, 0.0, -1.0],
         [0.5, 0.125, -0.75, 0.25],
         [0.0, -0.5, 1.0, -0.25]],
        dtype=np.float64,
    )
    design = encode_fixed_weight_matrix(weights)
    report = build_resistor_routes(design)

    assert report["trace_count"] == weights.size * 2
    assert report["board_size_mm"] == [100.0, 100.0]
    assert report["validation"]["all_centerlines_within_assigned_lanes"]
    assert report["validation"]["lengths_match_requested_quantized_lengths"]
    assert report["connectivity_status"] == "isolated_resistor_segments_no_buses_or_terminal_pads"

    for route in report["routes"]:
        points = route["points_mm"]
        measured = sum(
            math.hypot(b[0] - a[0], b[1] - a[1])
            for a, b in zip(points, points[1:])
        )
        assert measured == pytest.approx(route["target_centerline_length_mm"], abs=1e-7)
        assert route["length_error_mm"] == pytest.approx(0.0, abs=1e-7)
        assert all(
            math.isclose(a[0], b[0]) or math.isclose(a[1], b[1])
            for a, b in zip(points, points[1:])
        )
        assert all(0.0 <= x <= 100.0 and 0.0 <= y <= 100.0 for x, y in points)


def test_route_builder_rejects_missing_or_infeasible_geometry():
    design = encode_fixed_weight_matrix(np.eye(2, dtype=np.float64))
    design["cells"][0]["positive"]["fabricated_length_mm"] = 1e6
    with pytest.raises(ValueError, match="supports only"):
        build_resistor_routes(design)


import pytest
