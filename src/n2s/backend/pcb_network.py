"""Distributed DC resistance network for routed PCB buses.

This is a geometry-derived first-order network. It models bus branches and
trunks as copper resistors, splits shared trunks at branch junctions, and
models each through-via only from the F.Cu pad plane to its target bus layer.
It is not a field-solver extraction.
"""
from __future__ import annotations

import math
from typing import Any

from .pcb_copper import copper_trace_resistance_ohm, copper_via_barrel_resistance_ohm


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
    branch_by_id: dict[str, dict[str, Any]] = {}
    for segment in bus_report["segments"]:
        by_net.setdefault(segment["net"], []).append(segment)
        if segment.get("role") == "branch":
            segment_id = segment.get("segment_id")
            if not isinstance(segment_id, str) or segment_id in branch_by_id:
                raise ValueError("Bus branch segment identifiers must be unique non-empty strings.")
            branch_by_id[segment_id] = segment

    seen_via_ids: set[str] = set()
    seen_pad_ids: set[str] = set()
    for via in bus_report["vias"]:
        via_id = via.get("via_id")
        pad_id = via.get("pad_id")
        net = via.get("net")
        route_id = via.get("route_id")
        if not all(isinstance(value, str) and value for value in (via_id, pad_id, net, route_id)):
            raise ValueError("Each bus via must identify a via, pad, net and resistor route.")
        if via_id in seen_via_ids or pad_id in seen_pad_ids:
            raise ValueError("Bus via identifiers and endpoint pad identifiers must be unique.")
        seen_via_ids.add(via_id)
        seen_pad_ids.add(pad_id)
        branch_id = f"{net}_{route_id}_BRANCH"
        branch = branch_by_id.get(branch_id)
        if branch is None:
            raise ValueError(f"Via {via_id} has no matching endpoint bus branch.")
        if via.get("target_bus_layer") != branch.get("layer"):
            raise ValueError(f"Via {via_id} target layer does not match its endpoint branch.")
        center = via.get("center_mm")
        start = branch.get("start_mm")
        if not isinstance(center, (list, tuple)) or len(center) != 2:
            raise ValueError(f"Via {via_id} must have a two-dimensional center.")
        if not isinstance(start, (list, tuple)) or len(start) != 2:
            raise ValueError(f"Branch {branch_id} must have a two-dimensional start point.")
        try:
            cx, cy = map(float, center)
            sx, sy = map(float, start)
        except (TypeError, ValueError):
            raise ValueError(f"Via {via_id} and its branch must have numeric coordinates.") from None
        if not all(math.isfinite(value) for value in (cx, cy, sx, sy)):
            raise ValueError(f"Via {via_id} and its branch coordinates must be finite.")
        if math.hypot(cx - sx, cy - sy) > 1e-7:
            raise ValueError(f"Via {via_id} center does not coincide with its endpoint branch.")

    for net, segments in by_net.items():
        trunks = [segment for segment in segments if segment["role"] == "trunk"]
        branches = [segment for segment in segments if segment["role"] == "branch"]
        if len(trunks) != 1:
            raise ValueError(f"Expected exactly one shared trunk for {net}.")
        trunk = trunks[0]
        tx1, ty1 = map(float, trunk["start_mm"])
        tx2, ty2 = map(float, trunk["end_mm"])
        trunk_vertical = abs(tx1 - tx2) <= 1e-9
        if trunk_vertical == (abs(ty1 - ty2) <= 1e-9):
            raise ValueError(f"Trunk for {net} must be a nonzero axis-aligned segment.")
        junctions = []
        for branch in branches:
            if branch["layer"] != trunk["layer"]:
                raise ValueError(f"Branch {branch['segment_id']} is not on its trunk layer.")
            bx1, by1 = map(float, branch["start_mm"])
            bx2, by2 = map(float, branch["end_mm"])
            branch_vertical = abs(bx1 - bx2) <= 1e-9
            if branch_vertical == (abs(by1 - by2) <= 1e-9):
                raise ValueError(f"Branch {branch['segment_id']} must be a nonzero axis-aligned segment.")
            if branch_vertical == trunk_vertical:
                raise ValueError(f"Branch {branch['segment_id']} must meet its trunk perpendicularly.")
            point = (bx2, by2)
            start_on_trunk = (
                abs(bx1 - tx1) <= 1e-7
                and min(ty1, ty2) - 1e-7 <= by1 <= max(ty1, ty2) + 1e-7
            ) if trunk_vertical else (
                abs(by1 - ty1) <= 1e-7
                and min(tx1, tx2) - 1e-7 <= bx1 <= max(tx1, tx2) + 1e-7
            )
            if start_on_trunk:
                raise ValueError(f"Branch {branch['segment_id']} must terminate, not originate, at its trunk.")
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
        resistance = copper_via_barrel_resistance_ohm(
            length,
            float(via["drill_mm"]),
            via_plating_thickness_um,
            temperature_c=temperature_c,
        )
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
            "Connects matrix elements to ideal bus-trunk ports in the generated SPICE deck; the source and virtual-ground interfaces remain ideal.",
        ],
    }


def _spice_safe_node(node: str) -> str:
    import re
    safe = re.sub(r"[^A-Za-z0-9_]", "_", node)
    return "N_" + safe


def generate_bus_aware_spice_deck(
    design: dict[str, Any],
    bus_network: dict[str, Any],
    route_report: dict[str, Any],
    input_vector: list[float] | tuple[float, ...],
    *,
    input_voltage_scale_v: float = 1e-3,
    transimpedance_ohm: float = 10.0,
) -> tuple[str, dict[str, Any]]:
    """Generate a SPICE deck with matrix traces, routed bus copper and vias.

    Ideal voltage sources and output virtual-ground clamps connect at the
    physical bus trunks. Each matrix resistor connects to its two F.Cu endpoint
    pads, which are linked to the corresponding bus by the modeled via and
    branch resistors.
    """
    import numpy as np

    vector = np.asarray(input_vector, dtype=np.float64).reshape(-1)
    rows, columns = map(int, design["matrix_shape"])
    if vector.size != columns or not np.all(np.isfinite(vector)):
        raise ValueError("input_vector must contain one finite value per matrix column.")
    if not math.isfinite(input_voltage_scale_v) or input_voltage_scale_v <= 0:
        raise ValueError("input_voltage_scale_v must be finite and positive.")
    if not math.isfinite(transimpedance_ohm) or transimpedance_ohm <= 0:
        raise ValueError("transimpedance_ohm must be finite and positive.")
    if bus_network.get("schema") != "n2s.pcb-copper-bus-resistance-network/v1":
        raise ValueError("Unsupported bus resistance network schema.")

    trunk_node: dict[str, str] = {}
    for element in bus_network["elements"]:
        if element.get("role") == "trunk":
            trunk_node.setdefault(element["net"], element["node_a"])
    expected_nets = {
        *(f"VIN_{col}" for col in range(columns)),
        *(f"SUM_{pol}_{row}" for row in range(rows) for pol in ("P", "N")),
    }
    if set(trunk_node) != expected_nets:
        raise ValueError("Bus network does not contain exactly the expected input and output trunks.")

    expected_pads = {
        pad["pad_id"]
        for route in route_report["routes"]
        for pad in route["terminals"]
    }
    modeled_pad_list = [
        element["node_a"].removeprefix("PAD:")
        for element in bus_network["elements"]
        if element["kind"] == "via_barrel_segment" and element["node_a"].startswith("PAD:")
    ]
    modeled_pads = set(modeled_pad_list)
    if len(modeled_pad_list) != len(modeled_pads) or expected_pads != modeled_pads:
        raise ValueError("Bus via network does not connect every matrix endpoint pad exactly once.")

    def node(name: str) -> str:
        return _spice_safe_node(name)

    lines = [
        "* Neural2Silicon distributed PCB copper network.",
        "* Matrix traces, bus branches/trunks and partial through-via barrels are finite resistors.",
        "* Sources and output virtual-ground clamps remain ideal; stackup/plating are provisional.",
        ".option numdgt=12",
        f".temp {float(bus_network['stackup_assumption']['temperature_c']):.12g}",
        "",
    ]
    for col, value in enumerate(vector):
        lines.append(
            f"V_IN_{col} {node(trunk_node[f'VIN_{col}'])} 0 DC "
            f"{input_voltage_scale_v * float(value):.12g}"
        )
    for row in range(rows):
        for polarity, prefix in (("P", "SUM_P"), ("N", "SUM_N")):
            lines.append(
                f"V_{prefix}_{row} {node(trunk_node[f'SUM_{polarity}_{row}'])} 0 DC 0"
            )
    lines.append("")
    for element in bus_network["elements"]:
        lines.append(
            f"{element['reference']} {node(element['node_a'])} {node(element['node_b'])} "
            f"{float(element['resistance_ohm']):.12g}"
        )

    cell_by_index = {
        (int(cell["output_index"]), int(cell["input_index"])): cell
        for cell in design["cells"]
    }
    for row in range(rows):
        for col in range(columns):
            cell = cell_by_index[(row, col)]
            for polarity, prefix in (("positive", "P"), ("negative", "N")):
                route_id = f"R{row}_C{col}_{prefix}"
                resistance = float(cell[polarity]["actual_resistance_ohm"])
                if not math.isfinite(resistance) or resistance <= 0:
                    raise ValueError(f"Invalid matrix resistance for {route_id}.")
                lines.append(
                    f"R_{prefix}_{row}_{col} {node('PAD:' + route_id + '_IN')} "
                    f"{node('PAD:' + route_id + '_OUT')} {resistance:.12g}"
                )
        lines.append(
            f"B_OUT_{row} out_{row} 0 V = {{{transimpedance_ohm:.12g} * "
            f"(I(V_SUM_P_{row}) - I(V_SUM_N_{row}))}}"
        )
    lines.extend(["", ".control", "set noaskquit", "op"])
    for row in range(rows):
        lines.append(f"print v(out_{row})")
    lines.extend(["quit", ".endc", ".end", ""])
    report = {
        "schema": "n2s.pcb-bus-aware-spice/v1",
        "matrix_resistor_count": 2 * rows * columns,
        "bus_trace_resistor_count": bus_network["bus_trace_element_count"],
        "via_barrel_resistor_count": bus_network["via_element_count"],
        "total_resistor_count": 2 * rows * columns + bus_network["element_count"],
        "input_source_count": columns,
        "output_virtual_ground_clamp_count": 2 * rows,
        "input_and_output_sources_connected_at_bus_trunks": True,
        "all_matrix_endpoint_pads_connected_through_vias": True,
        "ideal_frontend_assumption": "ideal voltage sources and virtual-ground clamps",
        "stackup_assumption": bus_network["stackup_assumption"],
        "simulation_performed": False,
    }
    return "\n".join(lines), report



def generate_bus_aware_finite_gain_frontend_spice_deck(
    design: dict[str, Any],
    bus_network: dict[str, Any],
    route_report: dict[str, Any],
    input_vector: list[float] | tuple[float, ...],
    *,
    input_voltage_scale_v: float = 1e-3,
    input_driver_resistance_ohm: float = 0.01,
    transimpedance_ohm: float = 10.0,
    opamp_open_loop_gain: float = 1e5,
    opamp_gain_bandwidth_hz: float = 10e6,
    opamp_output_resistance_ohm: float = 20.0,
    output_load_resistance_ohm: float = 10e3,
    feedback_capacitance_f: float = 1e-12,
) -> tuple[str, dict[str, Any]]:
    """Combine distributed PCB copper, finite input drivers and finite-gain TIAs.

    The output bus trunk drives one finite-gain one-pole TIA per polarity.
    This is a generic behavioural op-amp model, not a vendor macromodel or
    stability signoff. Bus and via resistances use the supplied geometry model.
    """
    import numpy as np

    vector = np.asarray(input_vector, dtype=np.float64).reshape(-1)
    rows, columns = map(int, design["matrix_shape"])
    if vector.size != columns or not np.all(np.isfinite(vector)):
        raise ValueError("input_vector must contain one finite value per matrix column.")
    numeric = {
        "input_voltage_scale_v": input_voltage_scale_v,
        "input_driver_resistance_ohm": input_driver_resistance_ohm,
        "transimpedance_ohm": transimpedance_ohm,
        "opamp_open_loop_gain": opamp_open_loop_gain,
        "opamp_gain_bandwidth_hz": opamp_gain_bandwidth_hz,
        "opamp_output_resistance_ohm": opamp_output_resistance_ohm,
        "output_load_resistance_ohm": output_load_resistance_ohm,
        "feedback_capacitance_f": feedback_capacitance_f,
    }
    for name, value in numeric.items():
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")
    for name in (
        "input_voltage_scale_v", "transimpedance_ohm",
        "opamp_open_loop_gain", "opamp_gain_bandwidth_hz",
        "output_load_resistance_ohm",
    ):
        if numeric[name] <= 0:
            raise ValueError(f"{name} must be positive.")
    for name in ("input_driver_resistance_ohm", "opamp_output_resistance_ohm", "feedback_capacitance_f"):
        if numeric[name] < 0:
            raise ValueError(f"{name} cannot be negative.")
    if opamp_open_loop_gain <= 1:
        raise ValueError("opamp_open_loop_gain must exceed unity.")
    if bus_network.get("schema") != "n2s.pcb-copper-bus-resistance-network/v1":
        raise ValueError("Unsupported bus resistance network schema.")

    trunk_node: dict[str, str] = {}
    for element in bus_network["elements"]:
        if element.get("role") == "trunk":
            trunk_node.setdefault(element["net"], element["node_a"])
    expected_nets = {
        *(f"VIN_{col}" for col in range(columns)),
        *(f"SUM_{pol}_{row}" for row in range(rows) for pol in ("P", "N")),
    }
    if set(trunk_node) != expected_nets:
        raise ValueError("Bus network does not contain exactly the expected input and output trunks.")

    expected_pads = {
        pad["pad_id"]
        for route in route_report["routes"]
        for pad in route["terminals"]
    }
    modeled_pad_list = [
        element["node_a"].removeprefix("PAD:")
        for element in bus_network["elements"]
        if element["kind"] == "via_barrel_segment" and element["node_a"].startswith("PAD:")
    ]
    if len(modeled_pad_list) != len(set(modeled_pad_list)) or expected_pads != set(modeled_pad_list):
        raise ValueError("Bus via network does not connect every matrix endpoint pad exactly once.")

    def node(name: str) -> str:
        return _spice_safe_node(name)

    fp = opamp_gain_bandwidth_hz / opamp_open_loop_gain
    dominant_resistance = 1e6
    dominant_capacitance = 1.0 / (2.0 * math.pi * fp * dominant_resistance)
    gm = opamp_open_loop_gain / dominant_resistance
    lines = [
        "* N2S distributed PCB copper plus finite-gain analog front-end.",
        "* Generic one-pole behavioural op-amp; not a vendor model or stability signoff.",
        "* Stackup, via plating and bus resistances are first-order geometry assumptions.",
        ".option numdgt=12",
        f".temp {float(bus_network['stackup_assumption']['temperature_c']):.12g}",
        "",
    ]
    for col, value in enumerate(vector):
        trunk = node(trunk_node[f"VIN_{col}"])
        source = f"src_{col}"
        lines.append(f"V_IN_{col} {source} 0 DC {input_voltage_scale_v * float(value):.12g}")
        if input_driver_resistance_ohm:
            lines.append(f"R_DRV_{col} {source} {trunk} {input_driver_resistance_ohm:.12g}")
        else:
            lines.append(f"V_LINK_{col} {source} {trunk} DC 0")

    for element in bus_network["elements"]:
        lines.append(
            f"{element['reference']} {node(element['node_a'])} {node(element['node_b'])} "
            f"{float(element['resistance_ohm']):.12g}"
        )

    cells = {
        (int(cell["output_index"]), int(cell["input_index"])): cell
        for cell in design["cells"]
    }
    if set(cells) != {(row, col) for row in range(rows) for col in range(columns)}:
        raise ValueError("Missing or duplicate matrix cells.")
    for row in range(rows):
        for col in range(columns):
            cell = cells[(row, col)]
            for polarity, prefix in (("positive", "P"), ("negative", "N")):
                route_id = f"R{row}_C{col}_{prefix}"
                resistance = float(cell[polarity]["actual_resistance_ohm"])
                if not math.isfinite(resistance) or resistance <= 0:
                    raise ValueError(f"Invalid matrix resistance for {route_id}.")
                lines.append(
                    f"R_{prefix}_{row}_{col} {node('PAD:' + route_id + '_IN')} "
                    f"{node('PAD:' + route_id + '_OUT')} {resistance:.12g}"
                )

    for row in range(rows):
        for prefix in ("P", "N"):
            summing_node = node(trunk_node[f"SUM_{prefix}_{row}"])
            internal = f"amp_int_{prefix.lower()}_{row}"
            buffer = f"amp_buf_{prefix.lower()}_{row}"
            output = f"out_{prefix.lower()}_{row}"
            lines.extend([
                f"G_AMP_{prefix}_{row} {internal} 0 {summing_node} 0 {gm:.12g}",
                f"R_DOM_{prefix}_{row} {internal} 0 {dominant_resistance:.12g}",
                f"C_DOM_{prefix}_{row} {internal} 0 {dominant_capacitance:.12g}",
                f"E_BUF_{prefix}_{row} {buffer} 0 {internal} 0 1",
                f"R_OUT_{prefix}_{row} {buffer} {output} {opamp_output_resistance_ohm:.12g}",
                f"R_FB_{prefix}_{row} {output} {summing_node} {transimpedance_ohm:.12g}",
                f"R_LOAD_{prefix}_{row} {output} 0 {output_load_resistance_ohm:.12g}",
            ])
            if feedback_capacitance_f:
                lines.append(
                    f"C_FB_{prefix}_{row} {output} {summing_node} {feedback_capacitance_f:.12g}"
                )
        lines.extend([
            f"B_DIFF_{row} out_diff_{row} 0 V = {{V(out_n_{row}) - V(out_p_{row})}}",
            f"R_DIFF_LOAD_{row} out_diff_{row} 0 {output_load_resistance_ohm:.12g}",
        ])

    lines.extend(["", ".control", "set noaskquit", "op"])
    for row in range(rows):
        lines.append(f"print v(out_diff_{row})")
    lines.extend(["quit", ".endc", ".end", ""])
    report = {
        "schema": "n2s.pcb-bus-finite-gain-frontend/v1",
        "matrix_resistor_count": 2 * rows * columns,
        "bus_trace_resistor_count": bus_network["bus_trace_element_count"],
        "via_barrel_resistor_count": bus_network["via_element_count"],
        "bus_network_resistor_count": bus_network["element_count"],
        "input_driver_resistor_count": columns if input_driver_resistance_ohm else 0,
        "tia_channel_count": 2 * rows,
        "output_nodes": [f"out_diff_{row}" for row in range(rows)],
        "parameters": {
            **{name: float(value) for name, value in numeric.items()},
            "dominant_pole_hz": fp,
            "dominant_node_resistance_ohm": dominant_resistance,
            "dominant_node_capacitance_f": dominant_capacitance,
            "opamp_transconductance_siemens": gm,
        },
        "included_effects": [
            "distributed geometry-derived bus branch and trunk resistance",
            "partial through-via barrel resistance",
            "geometry-derived differential matrix resistors",
            "finite input-driver resistance",
            "finite open-loop gain and one-pole gain-bandwidth op-amp abstraction",
            "op-amp output resistance, feedback capacitance and output loading",
        ],
        "omitted_effects": [
            "vendor-specific op-amp behaviour, verified phase margin and stability",
            "slew rate, supply rails, common-mode range, offset, bias current and noise",
            "frequency-dependent skin, proximity and dielectric effects",
            "field-solver extraction, manufacturing variation and measured board data",
        ],
        "stackup_assumption": bus_network["stackup_assumption"],
        "simulation_performed": False,
    }
    return "\n".join(lines), report

def generate_bus_aware_multiport_admittance_decks(
    design: dict[str, Any],
    bus_network: dict[str, Any],
    route_report: dict[str, Any],
    *,
    start_frequency_hz: float = 10.0,
    stop_frequency_hz: float = 1e6,
    points_per_decade: int = 30,
) -> dict[str, Any]:
    """Generate one-hot AC basis decks for the routed PCB's boundary-port Y matrix.

    Every input and differential summing-bus trunk is treated as a port against
    the common SPICE reference. One port is driven with 1 V AC per deck and all
    other ports are held at 0 V AC. The negative of each source current is the
    current entering the passive PCB network, so each run yields one Y-matrix
    column. This is a passive interconnect admittance reference, not a TIA
    feedback return-ratio or stability measurement.
    """
    import numpy as np

    rows, columns = map(int, design["matrix_shape"])
    if rows <= 0 or columns <= 0:
        raise ValueError("matrix_shape dimensions must be positive.")
    for name, value in (
        ("start_frequency_hz", start_frequency_hz),
        ("stop_frequency_hz", stop_frequency_hz),
    ):
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")
    if start_frequency_hz <= 0 or stop_frequency_hz <= start_frequency_hz:
        raise ValueError("AC frequency limits must be positive and increasing.")
    if type(points_per_decade) is not int or points_per_decade < 10:
        raise ValueError("points_per_decade must be an integer of at least 10.")
    if bus_network.get("schema") != "n2s.pcb-copper-bus-resistance-network/v1":
        raise ValueError("Unsupported bus resistance network schema.")

    trunk_node: dict[str, str] = {}
    for element in bus_network["elements"]:
        if element.get("role") == "trunk":
            trunk_node.setdefault(element["net"], element["node_a"])
    ports = (
        [f"VIN_{column}" for column in range(columns)]
        + [
            f"SUM_{polarity}_{row}"
            for row in range(rows)
            for polarity in ("P", "N")
        ]
    )
    if set(trunk_node) != set(ports):
        raise ValueError("Bus network does not contain exactly the expected boundary-port trunks.")

    expected_pads = {
        pad["pad_id"]
        for route in route_report["routes"]
        for pad in route["terminals"]
    }
    modeled_pads = [
        element["node_a"].removeprefix("PAD:")
        for element in bus_network["elements"]
        if element.get("kind") == "via_barrel_segment"
        and element.get("node_a", "").startswith("PAD:")
    ]
    if len(modeled_pads) != len(set(modeled_pads)) or set(modeled_pads) != expected_pads:
        raise ValueError("Bus via network does not connect every matrix endpoint pad exactly once.")

    cell_by_index = {
        (int(cell["output_index"]), int(cell["input_index"])): cell
        for cell in design["cells"]
    }
    if len(cell_by_index) != rows * columns:
        raise ValueError("Design must contain exactly one matrix cell per row/column pair.")

    def node(name: str) -> str:
        return _spice_safe_node(name)

    base_lines = [
        "* Neural2Silicon passive distributed PCB boundary-port network.",
        "* Geometry-derived matrix traces, bus copper and via barrels are resistive.",
        "* No TIA, feedback loop, or vendor device is present in this reference.",
        ".option numdgt=15",
        f".temp {float(bus_network['stackup_assumption']['temperature_c']):.12g}",
        "",
    ]
    for element in bus_network["elements"]:
        resistance = float(element["resistance_ohm"])
        if not math.isfinite(resistance) or resistance <= 0:
            raise ValueError(f"Invalid bus resistance in {element.get('reference', 'unknown')}.")
        base_lines.append(
            f"{element['reference']} {node(element['node_a'])} "
            f"{node(element['node_b'])} {resistance:.12g}"
        )
    for row in range(rows):
        for column in range(columns):
            cell = cell_by_index[(row, column)]
            for polarity, suffix in (("positive", "P"), ("negative", "N")):
                route_id = f"R{row}_C{column}_{suffix}"
                resistance = float(cell[polarity]["actual_resistance_ohm"])
                if not math.isfinite(resistance) or resistance <= 0:
                    raise ValueError(f"Invalid matrix resistance for {route_id}.")
                base_lines.append(
                    f"R_{suffix}_{row}_{column} "
                    f"{node('PAD:' + route_id + '_IN')} "
                    f"{node('PAD:' + route_id + '_OUT')} {resistance:.12g}"
                )

    safe_ports = tuple(f"VPORT_{index:02d}" for index in range(len(ports)))
    decks = []
    for excited in range(len(ports)):
        lines = list(base_lines)
        lines.append("")
        for index, port in enumerate(ports):
            ac_value = 1 if index == excited else 0
            lines.append(
                f"{safe_ports[index]} {node(trunk_node[port])} 0 DC 0 AC {ac_value}"
            )
        current_vectors = " ".join(f"i({name})" for name in safe_ports)
        lines.extend([
            "",
            ".control",
            "set noaskquit",
            "set wr_singlescale",
            f"ac dec {points_per_decade} {start_frequency_hz:.12g} {stop_frequency_hz:.12g}",
            f"wrdata pcb_boundary_y.dat {current_vectors}",
            "quit",
            ".endc",
            ".end",
            "",
        ])
        decks.append("\n".join(lines))

    return {
        "schema": "n2s.pcb-boundary-admittance-decks/v1",
        "ports": ports,
        "port_count": len(ports),
        "basis_excitation_count": len(decks),
        "decks": decks,
        "frequency_range_hz": [float(start_frequency_hz), float(stop_frequency_hz)],
        "points_per_decade": points_per_decade,
        "source_current_sign_convention": "Y[row, column] = -I(VPORT_row) in the deck exciting VPORT_column with 1 V AC",
        "measurement_kind": "passive_boundary_port_admittance_matrix",
        "feedback_return_ratio_extracted": False,
        "tia_stability_assessed": False,
        "simulation_performed": False,
        "stackup_assumption": bus_network["stackup_assumption"],
    }
