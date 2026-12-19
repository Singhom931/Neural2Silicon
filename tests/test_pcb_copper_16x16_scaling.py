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
from n2s.backend.pcb_network import build_bus_resistance_network, generate_bus_aware_spice_deck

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
network = build_bus_resistance_network(buses)
vector = np.resize(np.asarray([1.0, -0.5, 0.25, 0.0]), 16)
bus_deck, bus_report = generate_bus_aware_spice_deck(design, network, routes, vector.tolist())
print(json.dumps({
    "matrix_shape": design["matrix_shape"],
    "weight_count": design["weight_count"],
    "trace_count": routes["trace_count"],
    "pad_count": routes["pad_count"],
    "net_count": buses["net_count"],
    "endpoint_via_count": buses["endpoint_via_count"],
    "segment_count": buses["segment_count"],
    "bus_network_node_count": network["node_count"],
    "bus_network_element_count": network["element_count"],
    "bus_trace_resistor_count": bus_report["bus_trace_resistor_count"],
    "via_barrel_resistor_count": bus_report["via_barrel_resistor_count"],
    "total_resistor_count": bus_report["total_resistor_count"],
    "bus_spice_deck_bytes": len(bus_deck.encode("utf-8")),
    "bus_output_count": sum(line.startswith("B_OUT_") for line in bus_deck.splitlines()),
    "connectivity_status": buses["connectivity_status"],
    "manufacturing_status": buses["manufacturing_status"],
}))
"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("16x16 geometry and bus routing exceeded the 300-second smoke-test budget.")

    if result.returncode != 0:
        pytest.fail(
            "16x16 geometry/bus subprocess failed "
            f"(exit {result.returncode}).\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )

    import json

    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["matrix_shape"] == [16, 16]
    assert report["weight_count"] == 256
    assert report["trace_count"] == 512
    assert report["pad_count"] == 1024
    assert report["net_count"] == 48
    assert report["endpoint_via_count"] == 1024
    assert report["segment_count"] > 0
    assert report["bus_network_node_count"] > 0
    assert report["bus_network_element_count"] > 0
    assert report["bus_trace_resistor_count"] > 0
    assert report["via_barrel_resistor_count"] == 1024
    assert report["total_resistor_count"] == 512 + report["bus_network_element_count"]
    assert report["bus_spice_deck_bytes"] > 0
    assert report["bus_output_count"] == 16
    assert report["connectivity_status"].startswith("logical_bus_centerlines_connect")
    assert report["manufacturing_status"] == "routing_centerlines_and_through_vias_only_not_kicad_drc"
