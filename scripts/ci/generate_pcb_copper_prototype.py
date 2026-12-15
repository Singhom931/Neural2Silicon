from pathlib import Path
import subprocess

Path("artifacts/pcb-copper").mkdir(parents=True, exist_ok=True)

import numpy as np
weights = np.array([
    [1.0, -0.5, 0.25, 0.0],
    [-0.25, 0.75, 0.0, -1.0],
    [0.5, 0.125, -0.75, 0.25],
    [0.0, -0.5, 1.0, -0.25],
], dtype=np.float64)
inputs = np.array([0.25, -0.5, 0.75, 1.0], dtype=np.float64)
np.save("artifacts/pcb-copper/weights.npy", weights)
np.save("artifacts/pcb-copper/input.npy", inputs)

subprocess.run([
    "n2s", "pcb-copper-prototype",
    "artifacts/pcb-copper/weights.npy",
    "--input", "artifacts/pcb-copper/input.npy",
    "--output", "artifacts/pcb-copper/generated",
    "--simulate",
], check=True)

import json
from pathlib import Path
root = Path("artifacts/pcb-copper/generated")
geometry = json.loads((root / "geometry_report.json").read_text())
simulation = json.loads((root / "ngspice_report.json").read_text())
frontend = json.loads((root / "frontend_report.json").read_text())
frontend_simulation = json.loads((root / "frontend_simulation_report.json").read_text())
routes = json.loads((root / "resistor_routes.json").read_text())
buses = json.loads((root / "bus_routes.json").read_text())
topology = json.loads((root / "electrical_topology.json").read_text())
bus_network = json.loads((root / "bus_resistance_network.json").read_text())
bus_aware = json.loads((root / "bus_aware_simulation_report.json").read_text())
bus_frontend = json.loads((root / "bus_frontend_report.json").read_text())
kicad = json.loads((root / "kicad_board_report.json").read_text())
board_file = root / "crossbar.kicad_pcb"
assert board_file.is_file() and board_file.stat().st_size > 1000
assert kicad["schema"] == "n2s.kicad-copper-board/v1"
assert kicad["footprint_count"] == 64
assert kicad["plated_through_hole_endpoint_count"] == 64
assert kicad["track_segment_count"] == 2970
assert kicad["net_count"] == 1
electrical_kicad = json.loads((root / "electrical" / "kicad_board_report.json").read_text())
electrical_board = root / "electrical" / "crossbar_electrical.kicad_pcb"
assert electrical_board.is_file() and electrical_board.stat().st_size > 1000
assert electrical_kicad["schema"] == "n2s.kicad-copper-board/v2"
assert electrical_kicad["net_count"] == 12
assert electrical_kicad["footprint_count"] == 32
assert electrical_kicad["resistor_net_tie_count"] == 32
assert electrical_kicad["plated_through_hole_endpoint_count"] == 64
assert electrical_kicad["resistor_track_segment_count"] == 0
assert electrical_kicad["resistor_copper_polygon_count"] == 32
assert electrical_kicad["bus_track_segment_count"] == 76
assert electrical_kicad["track_segment_count"] == 76
assert electrical_kicad["validation"]["all_tracks_assigned_to_logical_nets"]
assert geometry["electrical_kicad_board_reference"]["net_count"] == 12
assert kicad["stackup"]["copper_thickness_um"] == geometry["copper_thickness_um"]
assert abs(sum(kicad["stackup"]["dielectric_layers_mm"]) + 4 * geometry["copper_thickness_um"] / 1000 - kicad["board_thickness_mm"]) < 1e-9
assert kicad["validation"]["all_route_and_bus_geometry_checks_passed"]
assert kicad["validation"]["inter_route_resistor_track_clearance_passed"]
assert kicad["validation"]["resistor_track_to_foreign_endpoint_pad_clearance_passed"]
assert kicad["resistor_copper_clearances"]["minimum_inter_route_resistor_track_edge_clearance_mm"] >= 0.15
assert kicad["resistor_copper_clearances"]["minimum_resistor_track_to_foreign_pad_edge_clearance_mm"] >= 0.20
assert geometry["matrix_shape"] == [4, 4]
assert geometry["physical_trace_count"] == 32
assert geometry["electrical_reference"]["electrical_budget"]["max_abs_input_driver_current_a"] > 0
assert simulation["simulation_performed"]
assert simulation["numerical_validation"]["passed"]
assert frontend["schema"] == "n2s.pcb-copper-nonideal-frontend/v1"
assert frontend["model"] == "single_pole_finite_gain_voltage_controlled_opamp"
assert frontend_simulation["simulation_performed"]
assert frontend_simulation["all_output_voltages_parsed"]
assert len(frontend_simulation["output_voltages"]) == 4
assert all(__import__("math").isfinite(value) for value in frontend_simulation["output_voltages"].values())
assert routes["schema"] == "n2s.pcb-copper-centerline-routes/v2"
assert routes["trace_count"] == 32
assert routes["pad_count"] == 64
assert len(routes["net_names"]) == 12
assert routes["validation"]["all_centerlines_within_assigned_lanes"]
assert routes["validation"]["lengths_match_requested_quantized_lengths"]
assert routes["validation"]["max_abs_centerline_length_error_mm"] <= 1e-7
assert routes["validation"]["all_terminal_pads_inside_board_edge_clearance"]
assert routes["validation"]["all_terminal_pads_have_minimum_0_20mm_clearance"]
assert topology["schema"] == "n2s.pcb-copper-electrical-topology/v1"
assert topology["logical_node_count"] == 12
assert topology["resistor_element_count"] == 32
assert not topology["kicad_board_relationship"]["equivalent_to_this_resistor_separated_netlist"]
assert buses["net_count"] == 12
assert buses["endpoint_via_count"] == 64
assert bus_network["schema"] == "n2s.pcb-copper-bus-resistance-network/v1"
assert bus_network["bus_trace_element_count"] == 113
assert bus_network["via_element_count"] == 64
assert bus_network["element_count"] == 177
assert bus_network["validation"]["shared_trunks_split_at_every_branch_junction"]
assert bus_aware["schema"] == "n2s.pcb-bus-aware-spice/v1"
assert bus_aware["matrix_resistor_count"] == 32
assert bus_aware["total_resistor_count"] == 209
assert (root / "matrix_with_bus_parasitics.spice").is_file()
assert buses["segment_count"] == 76
assert buses["validation"]["all_bus_segments_inside_board_clearance"]
assert buses["validation"]["different_nets_clear_on_same_copper_layer"]
assert buses["validation"]["through_via_clearance_to_other_net_tracks"]
for route in routes["routes"]:
    input_pad, output_pad = route["terminals"]
    assert input_pad["net"] == f"VIN_{route['input_index']}"
    assert output_pad["net"] == f"SUM_{'P' if route['polarity'] == 'positive' else 'N'}_{route['output_index']}"
    assert input_pad["center_mm"] == route["start_mm"]
    assert output_pad["center_mm"] == route["end_mm"]
import math
import re
import subprocess
bus_deck = root / "matrix_with_bus_parasitics.spice"
bus_run = subprocess.run(["ngspice", "-b", str(bus_deck)], capture_output=True, text=True)
bus_log = bus_run.stdout + "\n" + bus_run.stderr
assert bus_run.returncode == 0, bus_log
bus_matches = re.findall(r"v\((out_\d+)\)\s*=\s*([-+0-9.eE]+)", bus_log, flags=re.IGNORECASE)
assert len(bus_matches) == 4, bus_log
bus_outputs = {node: float(value) for node, value in bus_matches}
assert set(bus_outputs) == {f"out_{row}" for row in range(4)}
assert all(math.isfinite(value) for value in bus_outputs.values())
# Collapse only the distributed bus/via resistors to prove that the
# bus-aware topology converges to the independent ideal matrix deck.
idealized_bus_lines = []
for line in bus_deck.read_text().splitlines():
    if line.startswith(("RBUS_", "RVIA_")):
        fields = line.split()
        fields[-1] = f"{float(fields[-1]) * 1e-9:.12g}"
        line = " ".join(fields)
    idealized_bus_lines.append(line)
idealized_deck = root / "matrix_with_near_ideal_bus.spice"
idealized_deck.write_text("\n".join(idealized_bus_lines) + "\n")
idealized_run = subprocess.run(["ngspice", "-b", str(idealized_deck)], capture_output=True, text=True)
idealized_log = idealized_run.stdout + "\n" + idealized_run.stderr
assert idealized_run.returncode == 0, idealized_log
idealized_matches = re.findall(r"v\((out_\d+)\)\s*=\s*([-+0-9.eE]+)", idealized_log, flags=re.IGNORECASE)
idealized_outputs = {node: float(value) for node, value in idealized_matches}
assert set(idealized_outputs) == {f"out_{row}" for row in range(4)}, idealized_log
idealized_error = max(abs(idealized_outputs[f"out_{row}"] - simulation["output_voltages"][f"out_{row}"]) for row in range(4))
assert idealized_error < 1e-7, f"Near-ideal bus did not converge to ideal matrix result: {idealized_error} V\n{idealized_log}"
print("Near-ideal bus convergence max error (V):", idealized_error)
ideal_outputs = simulation["output_voltages"]
bus_differences = {
    node: bus_outputs[node] - ideal_outputs[node]
    for node in sorted(bus_outputs)
}
bus_comparison = {
    "schema": "n2s.pcb-bus-aware-comparison/v1",
    "ideal_output_volts": ideal_outputs,
    "bus_aware_output_volts": bus_outputs,
    "bus_minus_ideal_difference_volts": bus_differences,
    "max_absolute_bus_difference_volts": max(abs(value) for value in bus_differences.values()),
    "interpretation": "Diagnostic comparison only; distributed bus copper resistance is included, while source and virtual-ground interfaces remain ideal.",
}
(root / "bus_aware_comparison_report.json").write_text(json.dumps(bus_comparison, indent=2) + "\n")
print("Copper prototype ideal ngspice validation passed.")
print("Distributed bus-aware ngspice validation passed:", len(bus_outputs), "outputs")
print("Bus-aware outputs (V):", bus_outputs)
print("Max absolute bus-vs-ideal difference (V):", bus_comparison["max_absolute_bus_difference_volts"])
combined_deck = root / "matrix_with_bus_and_frontend.spice"
assert combined_deck.is_file()
assert bus_frontend["schema"] == "n2s.pcb-bus-finite-gain-frontend/v1"
assert bus_frontend["output_nodes"] == [f"out_diff_{row}" for row in range(4)]
combined_run = subprocess.run(["ngspice", "-b", str(combined_deck)], capture_output=True, text=True)
combined_log = combined_run.stdout + "\n" + combined_run.stderr
assert combined_run.returncode == 0, combined_log
combined_matches = re.findall(r"v\(out_diff_(\d+)\)\s*=\s*([-+0-9.eE]+)", combined_log, flags=re.IGNORECASE)
assert len(combined_matches) == 4, combined_log
combined_outputs = {f"out_diff_{row}": float(value) for row, value in combined_matches}
assert set(combined_outputs) == {f"out_diff_{row}" for row in range(4)}
assert all(math.isfinite(value) for value in combined_outputs.values())
combined_report = {
    "schema": "n2s.pcb-bus-finite-gain-simulation/v1",
    "output_volts": combined_outputs,
    "bus_only_output_volts": bus_outputs,
    "ideal_output_volts": ideal_outputs,
    "max_abs_difference_vs_bus_only_volts": max(
        abs(combined_outputs[f"out_diff_{row}"] - bus_outputs[f"out_{row}"])
        for row in range(4)
    ),
    "max_abs_difference_vs_ideal_volts": max(
        abs(combined_outputs[f"out_diff_{row}"] - ideal_outputs[f"out_{row}"])
        for row in range(4)
    ),
    "interpretation": "Combined distributed copper and generic finite-gain TIA result; diagnostic only, not vendor-model or stability signoff.",
}
(root / "bus_finite_gain_simulation_report.json").write_text(json.dumps(combined_report, indent=2) + "\n")
print("Combined bus + finite-gain TIA ngspice outputs (V):", combined_outputs)
print("Combined max absolute deviation vs ideal (V):", combined_report["max_abs_difference_vs_ideal_volts"])
print("Finite-gain front-end ngspice validation passed:", len(frontend_simulation["output_voltages"]), "outputs")
print("Resistor centerlines and endpoint pads passed:", routes["trace_count"], "traces /", routes["pad_count"], "pads")
print("Layer-separated bus routing passed:", buses["net_count"], "nets /", buses["endpoint_via_count"], "vias /", buses["segment_count"], "segments")
print("Native KiCad board generated:", kicad["footprint_count"], "plated endpoints /", kicad["track_segment_count"], "track segments")
print("Max output error (V):", simulation["numerical_validation"]["max_absolute_error_volts"])
print("Max input driver current (A):", geometry["electrical_reference"]["electrical_budget"]["max_abs_input_driver_current_a"])
print("Copper trace dissipation (W):", geometry["electrical_reference"]["electrical_budget"]["total_copper_trace_dissipation_w"])
