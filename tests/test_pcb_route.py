import math

import numpy as np
import pytest

from n2s.backend.pcb_copper import encode_fixed_weight_matrix
from n2s.backend.pcb_route import build_resistor_routes
from n2s.backend.pcb_bus import build_bus_routes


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
    assert report["schema"] == "n2s.pcb-copper-centerline-routes/v2"
    assert report["pad_count"] == weights.size * 4
    assert report["connectivity_status"] == "resistor_endpoints_have_net_labels_and_local_pads_buses_unrouted"
    assert report["validation"]["all_terminal_pads_inside_board_edge_clearance"]
    assert report["validation"]["all_terminal_pads_have_minimum_0_20mm_clearance"]

    for route in report["routes"]:
        assert len(route["terminals"]) == 2
        input_pad, output_pad = route["terminals"]
        assert input_pad["net"] == f"VIN_{route['input_index']}"
        expected_output_net = f"SUM_{'P' if route['polarity'] == 'positive' else 'N'}_{route['output_index']}"
        assert output_pad["net"] == expected_output_net
        assert input_pad["center_mm"] == route["start_mm"]
        assert output_pad["center_mm"] == route["end_mm"]
        assert input_pad["connected_to_route_endpoint"]
        assert output_pad["connected_to_route_endpoint"]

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





@pytest.mark.parametrize(
    "weights",
    [
        np.array([[1.0, -0.5, 0.25], [-0.25, 0.75, -1.0]], dtype=np.float64),
        np.array([[1.0, -0.5], [0.25, -0.25], [0.75, -1.0]], dtype=np.float64),
    ],
)
def test_rectangular_matrix_routes_and_buses_scale_with_matrix_dimensions(weights):
    design = encode_fixed_weight_matrix(weights)
    routes = build_resistor_routes(design)
    buses = build_bus_routes(routes)

    rows, columns = weights.shape
    assert routes["matrix_shape"] == [rows, columns]
    assert routes["trace_count"] == 2 * rows * columns
    assert routes["pad_count"] == 4 * rows * columns
    assert routes["validation"]["all_centerlines_within_assigned_lanes"]
    assert routes["validation"]["lengths_match_requested_quantized_lengths"]
    assert buses["net_count"] == columns + 2 * rows
    assert buses["endpoint_via_count"] == 4 * rows * columns
    assert buses["validation"]["all_bus_segments_inside_board_clearance"]
    assert buses["validation"]["all_bus_vias_inside_board_copper_edge_clearance"]
    assert buses["validation"]["different_nets_clear_on_same_copper_layer"]
    assert buses["validation"]["through_via_clearance_to_other_net_tracks"]



def test_small_rectangular_bus_routes_omit_zero_length_segments():
    # This shape can align an endpoint exactly with its input trunk. The
    # resulting bus report must contain only physical, nonzero track segments.
    weights = np.array(
        [[0.25, -0.5, 0.75], [-0.125, 0.375, -1.0]],
        dtype=np.float64,
    )
    routes = build_resistor_routes(encode_fixed_weight_matrix(weights))
    buses = build_bus_routes(routes)

    assert buses["segment_count"] == len(buses["segments"])
    assert all(
        math.dist(segment["start_mm"], segment["end_mm"]) > 1e-9
        for segment in buses["segments"]
    )
    assert buses["validation"]["all_bus_segments_inside_board_clearance"]



def test_route_builder_rejects_missing_or_infeasible_geometry():
    design = encode_fixed_weight_matrix(np.eye(2, dtype=np.float64))
    design["cells"][0]["positive"]["fabricated_length_mm"] = 1e6
    with pytest.raises(ValueError, match="Required more than|supports only"):
        build_resistor_routes(design)




def test_layered_bus_router_connects_every_pad_with_vias_and_checks_clearance():
    weights = np.array(
        [[1.0, -0.5, 0.25, 0.0],
         [-0.25, 0.75, 0.0, -1.0],
         [0.5, 0.125, -0.75, 0.25],
         [0.0, -0.5, 1.0, -0.25]],
        dtype=np.float64,
    )
    resistor_routes = build_resistor_routes(encode_fixed_weight_matrix(weights))
    buses = build_bus_routes(resistor_routes)

    assert buses["schema"] == "n2s.pcb-copper-bus-routes/v1"
    assert buses["net_count"] == 12
    assert buses["endpoint_via_count"] == 64
    assert buses["segment_count"] == 76
    assert buses["stackup"] == ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
    assert buses["validation"]["all_bus_segments_inside_board_clearance"]
    assert buses["validation"]["all_bus_vias_inside_board_copper_edge_clearance"]
    assert buses["validation"]["all_bus_drills_inside_board_edge_clearance"]
    assert buses["validation"]["minimum_bus_via_copper_edge_to_board_mm"] >= buses["clearance_mm"] - 1e-8
    assert buses["validation"]["minimum_bus_drill_edge_to_board_mm"] >= buses["drill_clearance_mm"] - 1e-8
    assert buses["validation"]["different_nets_clear_on_same_copper_layer"]
    assert buses["validation"]["different_net_vias_have_minimum_clearance"]
    assert buses["validation"]["minimum_different_net_via_edge_clearance_mm"] >= 0.20 - 1e-8
    assert buses["validation"]["closest_different_net_via_pair"] is not None
    assert buses["validation"]["different_net_drills_have_minimum_clearance"]
    assert buses["validation"]["minimum_different_net_drill_edge_clearance_mm"] >= 0.25 - 1e-8
    assert buses["validation"]["closest_different_net_drill_pair"] is not None
    def point_segment_distance(point, start, end):
        px, py = point
        ax, ay = start
        bx, by = end
        dx, dy = bx - ax, by - ay
        length2 = dx * dx + dy * dy
        if length2 == 0:
            return math.hypot(px - ax, py - ay)
        t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length2))
        return math.hypot(px - (ax + t * dx), py - (ay + t * dy))

    via_track_pairs = []
    for segment in buses["segments"]:
        for via in buses["vias"]:
            if segment["net"] == via["net"]:
                continue
            distance = point_segment_distance(
                via["center_mm"], segment["start_mm"], segment["end_mm"]
            )
            edge_gap = distance - via["diameter_mm"] / 2 - segment["width_mm"] / 2
            via_track_pairs.append((
                edge_gap, segment["segment_id"], via["via_id"],
                segment["net"], via["net"], segment["layer"],
                segment["start_mm"], segment["end_mm"], via["center_mm"],
            ))
    closest_via_track = min(via_track_pairs, key=lambda pair: pair[0])
    assert buses["validation"]["through_via_clearance_to_other_net_tracks"], (
        f"closest foreign via/track pair = {closest_via_track!r}; "
        f"validation = {buses['validation']!r}"
    )
    assert buses["validation"]["minimum_via_to_other_net_track_edge_clearance_mm"] >= 0.20 - 1e-8

    assert {net["layer"] for net in buses["nets"] if net["net"].startswith("VIN_")} == {"B.Cu"}
    assert {net["layer"] for net in buses["nets"] if net["net"].startswith("SUM_P_")} == {"In1.Cu"}
    assert {net["layer"] for net in buses["nets"] if net["net"].startswith("SUM_N_")} == {"In2.Cu"}
    assert all(via["span"] == ["F.Cu", "B.Cu"] for via in buses["vias"])

    # Every pair of through-vias on different nets must preserve copper-edge
    # clearance, not merely center-to-center spacing.
    for index, first in enumerate(buses["vias"]):
        for second in buses["vias"][index + 1:]:
            if first["net"] == second["net"]:
                continue
            center_distance = math.dist(first["center_mm"], second["center_mm"])
            copper_gap = center_distance - (
                first["diameter_mm"] + second["diameter_mm"]
            ) / 2.0
            assert copper_gap >= buses["clearance_mm"] - 1e-8
            drill_gap = center_distance - (
                first["drill_mm"] + second["drill_mm"]
            ) / 2.0
            assert drill_gap >= buses["drill_clearance_mm"] - 1e-8

    for via in buses["vias"]:
        assert via["diameter_mm"] > via["drill_mm"] > 0
        assert via["target_bus_layer"] in {"B.Cu", "In1.Cu", "In2.Cu"}
    for segment in buses["segments"]:
        assert segment["start_mm"] != segment["end_mm"]
        assert segment["layer"] in {"B.Cu", "In1.Cu", "In2.Cu"}



def test_layered_bus_router_rejects_overlapping_foreign_net_vias_and_drills():
    weights = np.array(
        [[1.0, -0.5, 0.25, 0.0],
         [-0.25, 0.75, 0.0, -1.0],
         [0.5, 0.125, -0.75, 0.25],
         [0.0, -0.5, 1.0, -0.25]],
        dtype=np.float64,
    )
    resistor_routes = build_resistor_routes(encode_fixed_weight_matrix(weights))

    # Deliberately collapse one VIN_1 endpoint onto a VIN_0 endpoint. This
    # creates a foreign-net via overlap and a drill overlap in an otherwise
    # valid route report, proving the pairwise validators reject bad geometry.
    input_pads = {}
    for route in resistor_routes["routes"]:
        for pad in route["terminals"]:
            if pad["net"] in {"VIN_0", "VIN_1"}:
                input_pads.setdefault(pad["net"], pad)
    assert set(input_pads) == {"VIN_0", "VIN_1"}
    input_pads["VIN_1"]["center_mm"] = list(input_pads["VIN_0"]["center_mm"])

    buses = build_bus_routes(resistor_routes)
    validation = buses["validation"]

    assert not validation["different_net_vias_have_minimum_clearance"]
    assert not validation["different_net_drills_have_minimum_clearance"]
    assert validation["minimum_different_net_via_edge_clearance_mm"] < 0
    assert validation["minimum_different_net_drill_edge_clearance_mm"] < 0
    assert validation["closest_different_net_via_pair"] is not None
    assert validation["closest_different_net_drill_pair"] is not None



def test_layered_bus_router_rejects_via_and_drill_outside_board_edge_clearance():
    weights = np.array(
        [[1.0, -0.5, 0.25, 0.0],
         [-0.25, 0.75, 0.0, -1.0],
         [0.5, 0.125, -0.75, 0.25],
         [0.0, -0.5, 1.0, -0.25]],
        dtype=np.float64,
    )
    resistor_routes = build_resistor_routes(encode_fixed_weight_matrix(weights))
    # Force a terminal interconnect close to the board boundary. The via's
    # copper annulus and drill must both retain their independent edge gaps.
    pad = next(
        pad for route in resistor_routes["routes"]
        for pad in route["terminals"] if pad["net"] == "VIN_0"
    )
    pad["center_mm"] = [0.1, 0.1]

    buses = build_bus_routes(resistor_routes)
    validation = buses["validation"]

    assert not validation["all_bus_vias_inside_board_copper_edge_clearance"]
    assert not validation["all_bus_drills_inside_board_edge_clearance"]
    assert validation["minimum_bus_via_copper_edge_to_board_mm"] < buses["clearance_mm"]
    assert validation["minimum_bus_drill_edge_to_board_mm"] < buses["drill_clearance_mm"]
