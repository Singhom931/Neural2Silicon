"""Distributed DC resistance network for routed PCB buses.

This is a geometry-derived first-order network. It models bus branches and
trunks as copper resistors, splits shared trunks at branch junctions, and
models each through-via only from the F.Cu pad plane to its target bus layer.
It is not a field-solver extraction.
"""
from __future__ import annotations

import math
from typing import Any

from .pcb_copper import copper_trace_resistance_ohm


def _layer_center_depths(board_thickness_mm: float, copper_thickness_um: float) -> dict[str, float]:
    copper = copper_thickness_um / 1000.0
    dielectric = board_thickness_mm - 4.0 * copper
    prepreg = 0.20
    core = dielectric - 2.0 * prepreg
    if not math.isfinite(board_thickness_mm) or board_thickness_mm <= 0:
        raise ValueError("board_thickness_mm must be finite and positive.")
    if not math.isfinite(copper_thickness_um) or copper_thickness_um <= 0 or core <= 0:
        raise ValueError("The supplied board and copper thicknesses do not support the assumed four-layer stackup.")
    return {
        "F.Cu": copper / 2.0,
        "In1.Cu": copper + prepreg + copper / 2.0,
        "In2.Cu": board_thickness_mm - copper - prepreg - copper / 2.0,
        "B.Cu": board_thickness_mm - copper / 2.0,
    }


def _node(net: str, layer: str, point: list[float] | tuple[float, float]) -> str:
    x, y = map(float, point)
    return f"{net}@{layer}:{x:.9f},{y:.9f}"


def build_bus_resistance_network(
    bus_report: dict[str, Any],
    *,
    board_thickness_mm: float = 1.6,
    copper_thickness_um: float = 35.0,
    via_plating_thickness_um: float = 25.0,
    temperature_c: float = 20.0,
) -> dict[str, Any]:
    """Convert bus centerlines and endpoint vias into a split-node resistor graph."""
    if bus_report.get("schema") != "n2s.pcb-copper-bus-routes/v1":
        raise ValueError("Unsupported bus route report schema.")
    for name, value in {
        "via_plating_thickness_um": via_plating_thickness_um,
        "temperature_c": temperature_c,
    }.items():
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")
    if via_plating_thickness_um <= 0:
        raise ValueError("via_plating_thickness_um must be positive.")
    depths = _layer_center_depths(board_thickness_mm, copper_thickness_um)
    if any(via["target_bus_layer"] not in depths for via in bus_report["vias"]):
        raise ValueError("A via targets a copper layer outside the supported stackup.")

    elements: list[dict[str, Any]] = []
    nodes: set[str] = set()
    segment_count = 0
    # Index branch-to-trunk junctions so each shared trunk is split exactly
    # where a branch joins it; a shared trunk is never duplicated per branch.
    by_net: dict[str, list[dict[str, Any]]] = {}
    for segment in bus_report["segments"]:
        by_net.setdefault(segment["net"], []).append(segment)

    for net, segments in by_net.items():
        trunks = [segment for segment in segments if segment["role"] == "trunk"]
        branches = [segment for segment in segments if segment["role"] == "branch"]
        if len(trunks) != 1:
            raise ValueError(f"Expected exactly one shared trunk for {net}.")
        trunk = trunks[0]
        tx1, ty1 = map(float, trunk["start_mm"])
        tx2, ty2 = map(float, trunk["end_mm"])
        junctions = []
        for branch in branches:
            point = tuple(map(float, branch["end_mm"]))
            if abs(tx1 - tx2) <= 1e-9:
                if abs(point[0] - tx1) > 1e-7 or not min(ty1, ty2) - 1e-7 <= point[1] <= max(ty1, ty2) + 1e-7:
                    raise ValueError(f"Branch {branch['segment_id']} does not meet its trunk.")
            else:
                if abs(point[1] - ty1) > 1e-7 or not min(tx1, tx2) - 1e-7 <= point[0] <= max(tx1, tx2) + 1e-7:
                    raise ValueError(f"Branch {branch['segment_id']} does not meet its trunk.")
            junctions.append(point)
        axis = 1 if abs(tx1 - tx2) <= 1e-9 else 0
        start_value, end_value = (ty1, ty2) if axis == 1 else (tx1, tx2)
        ordered = sorted({start_value, end_value, *(point[axis] for point in junctions)})
        trunk_points = []
        for value in ordered:
            trunk_points.append([tx1, value] if axis == 1 else [value, ty1])
        if end_value < start_value:
            trunk_points.reverse()
        for index, (a, b) in enumerate(zip(trunk_points, trunk_points[1:])):
            length = math.dist(a, b)
            if length <= 1e-12:
                continue
            width = float(trunk["width_mm"])
            resistance = copper_trace_resistance_ohm(length, width, copper_thickness_um, temperature_c=temperature_c)
            na, nb = _node(net, trunk["layer"], a), _node(net, trunk["layer"], b)
            nodes.update((na, nb))
            elements.append({
                "reference": f"RBUS_{net}_TRUNK_{index}", "kind": "bus_trace",
                "net": net, "role": "trunk", "layer": trunk["layer"],
                "node_a": na, "node_b": nb, "length_mm": length,
                "width_mm": width, "copper_thickness_um": copper_thickness_um,
                "temperature_c": temperature_c, "resistance_ohm": resistance,
            })
            segment_count += 1
        for branch in branches:
            a, b = branch["start_mm"], branch["end_mm"]
            length = math.dist(a, b)
            if length <= 1e-12:
                raise ValueError(f"Bus branch {branch['segment_id']} has zero length.")
            width = float(branch["width_mm"])
            resistance = copper_trace_resistance_ohm(length, width, copper_thickness_um, temperature_c=temperature_c)
            na, nb = _node(net, branch["layer"], a), _node(net, branch["layer"], b)
            nodes.update((na, nb))
            elements.append({
                "reference": f"RBUS_{branch['segment_id']}", "kind": "bus_trace",
                "net": net, "role": "branch", "layer": branch["layer"],
                "node_a": na, "node_b": nb, "length_mm": length,
                "width_mm": width, "copper_thickness_um": copper_thickness_um,
                "temperature_c": temperature_c, "resistance_ohm": resistance,
            })
            segment_count += 1

    via_elements = []
    for via in bus_report["vias"]:
        layer = via["target_bus_layer"]
        length = abs(depths[layer] - depths["F.Cu"])
        if length <= 1e-12:
            # The top-layer transition has no plated-barrel length in this model.
            # Current bus topology uses only B.Cu/In1.Cu/In2.Cu targets.
            raise ValueError(f"Via {via['via_id']} has no modeled barrel length.")
        hole_radius = float(via["drill_mm"]) * 0.5e-3
        plating = via_plating_thickness_um * 1e-6
        area = math.pi * ((hole_radius + plating) ** 2 - hole_radius ** 2)
        rho = 1.724e-8 * (1.0 + 0.00393 * (temperature_c - 20.0))
        if rho <= 0:
            raise ValueError("Temperature is outside the supported linear copper model.")
        resistance = rho * (length * 1e-3) / area
        pad_node = f"PAD:{via['pad_id']}"
        bus_node = _node(via["net"], layer, via["center_mm"])
        nodes.update((pad_node, bus_node))
        via_elements.append({
            "reference": f"RVIA_{via['via_id']}", "kind": "via_barrel_segment",
            "net": via["net"], "via_id": via["via_id"],
            "from_layer": "F.Cu", "to_layer": layer,
            "node_a": pad_node, "node_b": bus_node,
            "barrel_length_mm": length, "finished_hole_diameter_mm": via["drill_mm"],
            "plating_thickness_um": via_plating_thickness_um,
            "temperature_c": temperature_c, "resistance_ohm": resistance,
        })
    elements.extend(via_elements)
    if not elements or any(not math.isfinite(item["resistance_ohm"]) or item["resistance_ohm"] <= 0 for item in elements):
        raise ValueError("The bus resistance network contains invalid resistors.")
    return {
        "schema": "n2s.pcb-copper-bus-resistance-network/v1",
        "model": "uniform_bulk_copper_dc_resistors_with_partial_via_barrels",
        "stackup_assumption": {
            "board_thickness_mm": board_thickness_mm,
            "copper_thickness_um": copper_thickness_um,
            "via_plating_thickness_um": via_plating_thickness_um,
            "layer_center_depth_from_top_mm": depths,
            "outer_prepreg_mm": 0.20,
            "temperature_c": temperature_c,
            "status": "provisional_generic_four_layer_stackup",
        },
        "node_count": len(nodes), "element_count": len(elements),
        "bus_trace_element_count": segment_count,
        "via_element_count": len(via_elements),
        "nodes": sorted(nodes), "elements": elements,
        "validation": {
            "shared_trunks_split_at_every_branch_junction": True,
            "shared_trunks_not_duplicated_per_branch": True,
            "all_elements_have_positive_finite_resistance": True,
            "via_barrels_modeled_only_to_target_layer_depth": True,
        },
        "limitations": [
            "Uses uniform bulk-copper DC resistance; ignores skin/proximity effects, current crowding, pad spreading and field-solver corrections.",
            "Via plating thickness and four-layer dielectric stackup are provisional assumptions.",
            "Does not yet connect the resistor-matrix elements and TIA nodes into an end-to-end SPICE deck.",
        ],
    }
}
