import math

import numpy as np
import pytest

from n2s.backend.pcb_copper import encode_fixed_weight_matrix
from n2s.backend.pcb_route import build_resistor_routes
from n2s.backend.pcb_bus import build_bus_routes
from n2s.backend.pcb_network import build_bus_resistance_network


@pytest.fixture
def bus_report():
    weights = np.array([
        [1.0, -0.5, 0.25, 0.0],
        [-0.25, 0.75, 0.0, -1.0],
        [0.5, 0.125, -0.75, 0.25],
        [0.0, -0.5, 1.0, -0.25],
    ], dtype=np.float64)
    return build_bus_routes(build_resistor_routes(encode_fixed_weight_matrix(weights)))


def test_bus_network_splits_shared_trunks_at_branch_junctions(bus_report):
    network = build_bus_resistance_network(bus_report)
    assert network["schema"] == "n2s.pcb-copper-bus-resistance-network/v1"
    assert network["bus_trace_element_count"] == 116
    assert network["via_element_count"] == 64
    assert network["element_count"] == 180
    assert network["validation"]["shared_trunks_split_at_every_branch_junction"]
    assert network["validation"]["shared_trunks_not_duplicated_per_branch"]
    trunk_elements = [item for item in network["elements"] if item["role"] == "trunk"]
    assert len(trunk_elements) == 52
    assert all(item["length_mm"] > 0 and item["resistance_ohm"] > 0 for item in trunk_elements)


def test_bus_network_models_partial_via_barrels_to_target_layer(bus_report):
    network = build_bus_resistance_network(bus_report)
    by_layer = {}
    for element in network["elements"]:
        if element["kind"] == "via_barrel_segment":
            by_layer.setdefault(element["to_layer"], []).append(element)
    assert set(by_layer) == {"B.Cu", "In1.Cu", "In2.Cu"}
    lengths = {layer: items[0]["barrel_length_mm"] for layer, items in by_layer.items()}
    assert lengths["In1.Cu"] < lengths["In2.Cu"] < lengths["B.Cu"]
    assert all(math.isfinite(item["resistance_ohm"]) for items in by_layer.values() for item in items)


def test_bus_network_rejects_unsupported_route_report():
    with pytest.raises(ValueError, match="Unsupported bus route"):
        build_bus_resistance_network({"schema": "wrong"})


def test_bus_network_rejects_invalid_stackup(bus_report):
    with pytest.raises(ValueError, match="stackup"):
        build_bus_resistance_network(bus_report, board_thickness_mm=0.5)
