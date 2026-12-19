import json
import math
import re
import subprocess
from pathlib import Path
import numpy as np
from n2s.backend.pcb_copper import encode_fixed_weight_matrix
from n2s.backend.pcb_route import build_resistor_routes
from n2s.backend.pcb_bus import build_bus_routes
from n2s.backend.pcb_network import (
    build_bus_resistance_network,
    generate_bus_aware_finite_gain_frontend_spice_deck,
)
weights = np.array([
    [1.0, -0.5, 0.25, 0.0],
    [-0.25, 0.75, 0.0, -1.0],
    [0.5, 0.125, -0.75, 0.25],
    [0.0, -0.5, 1.0, -0.25],
], dtype=np.float64)
inputs = [0.25, -0.5, 0.75, 1.0]
cases = [
    ("baseline", {}, {}),
    ("copper_25um", {"copper_thickness_um": 25.0}, {}),
    ("copper_50um", {"copper_thickness_um": 50.0}, {}),
    ("via_plating_15um", {"via_plating_thickness_um": 15.0}, {}),
    ("via_plating_35um", {"via_plating_thickness_um": 35.0}, {}),
    ("temperature_0c", {"temperature_c": 0.0}, {}),
    ("temperature_60c", {"temperature_c": 60.0}, {}),
    ("board_1p2mm", {"board_thickness_mm": 1.2}, {}),
    ("board_2p0mm", {"board_thickness_mm": 2.0}, {}),
    ("bus_idealized", {"bus_resistance_scale": 1e-9}, {}),
    ("bus_0p1x", {"bus_resistance_scale": 0.1}, {}),
    ("bus_0p5x", {"bus_resistance_scale": 0.5}, {}),
    ("bus_2x", {"bus_resistance_scale": 2.0}, {}),
    ("bus_5x", {"bus_resistance_scale": 5.0}, {}),
    ("driver_1ohm", {}, {"input_driver_resistance_ohm": 1.0}),
    ("driver_10ohm", {}, {"input_driver_resistance_ohm": 10.0}),
    ("opamp_aol_1e4", {}, {"opamp_open_loop_gain": 1e4}),
    ("opamp_aol_1e6", {}, {"opamp_open_loop_gain": 1e6}),
    ("opamp_gbw_1mhz", {}, {"opamp_gain_bandwidth_hz": 1e6}),
    ("opamp_gbw_100mhz", {}, {"opamp_gain_bandwidth_hz": 100e6}),
    ("opamp_rout_100ohm", {}, {"opamp_output_resistance_ohm": 100.0}),
    ("feedback_cap_10pf", {}, {"feedback_capacitance_f": 10e-12}),
]
results = {}
baseline = None
for name, overrides, frontend_overrides in cases:
    copper = overrides.get("copper_thickness_um", 35.0)
    temp = overrides.get("temperature_c", 20.0)
    design = encode_fixed_weight_matrix(
        weights, copper_thickness_um=copper, temperature_c=temp
    )
    routes = build_resistor_routes(design)
    buses = build_bus_routes(routes)
    network = build_bus_resistance_network(
        buses,
        board_thickness_mm=overrides.get("board_thickness_mm", 1.6),
        copper_thickness_um=copper,
        via_plating_thickness_um=overrides.get("via_plating_thickness_um", 25.0),
        temperature_c=temp,
    )
    bus_scale = overrides.get("bus_resistance_scale", 1.0)
    for element in network["elements"]:
        element["resistance_ohm"] *= bus_scale
    deck, model_report = generate_bus_aware_finite_gain_frontend_spice_deck(
        design, network, routes, inputs,
        input_voltage_scale_v=1e-3, transimpedance_ohm=10.0,
        **frontend_overrides,
    )
    path = Path(f"/tmp/n2s_sensitivity_{name}.spice")
    path.write_text(deck)
    run = subprocess.run(["ngspice", "-b", str(path)], capture_output=True, text=True)
    log = run.stdout + "\n" + run.stderr
    assert run.returncode == 0, f"{name}: {log}"
    matches = re.findall(
        r"v\(out_diff_(\d+)\)\s*=\s*([-+0-9.eE]+)",
        log, flags=re.IGNORECASE,
    )
    outputs = {f"out_diff_{row}": float(value) for row, value in matches}
    assert set(outputs) == {f"out_diff_{row}" for row in range(4)}, f"{name}: {log}"
    assert all(math.isfinite(value) for value in outputs.values())
    trace_r = sum(e["resistance_ohm"] for e in network["elements"] if e["kind"] == "bus_trace")
    via_r = sum(e["resistance_ohm"] for e in network["elements"] if e["kind"] == "via_barrel_segment")
    per_net = {}
    for element in network["elements"]:
        net = element["net"]
        bucket = per_net.setdefault(net, {"trace_resistance_ohm": 0.0, "via_resistance_ohm": 0.0})
        if element["kind"] == "bus_trace":
            bucket["trace_resistance_ohm"] += element["resistance_ohm"]
        elif element["kind"] == "via_barrel_segment":
            bucket["via_resistance_ohm"] += element["resistance_ohm"]
        bucket["total_resistance_ohm"] = bucket["trace_resistance_ohm"] + bucket["via_resistance_ohm"]
    results[name] = {
        "overrides": overrides,
        "frontend_overrides": frontend_overrides,
        "bus_resistance_scale": bus_scale,
        "frontend_parameters": model_report["parameters"],
        "output_volts": outputs,
        "sum_bus_trace_resistance_ohm": trace_r,
        "sum_via_resistance_ohm": via_r,
        "sum_bus_and_via_resistance_ohm": trace_r + via_r,
        "per_net_bus_resistance_ohm": per_net,
        "stackup_assumption": network["stackup_assumption"],
        "frontend_model_schema": model_report["schema"],
    }
    if name == "baseline":
        baseline = outputs
assert baseline is not None
for item in results.values():
    item["output_delta_vs_baseline_volts"] = {
        key: item["output_volts"][key] - baseline[key] for key in baseline
    }
    item["max_abs_output_delta_vs_baseline_volts"] = max(
        abs(value) for value in item["output_delta_vs_baseline_volts"].values()
    )
    item["largest_delta_output"] = max(
        item["output_delta_vs_baseline_volts"],
        key=lambda key: abs(item["output_delta_vs_baseline_volts"][key]),
    )
report = {
    "schema": "n2s.pcb-copper-sensitivity/v1",
    "method": "one_factor_at_a_time_ngspice_dc_sweep",
    "baseline_case": "baseline",
    "cases": results,
    "limitations": [
        "Sensitivity only; no statistical manufacturing distribution or field-solver extraction.",
        "Each case regenerates the resistor geometry for its copper thickness and temperature.",
        "Generic one-pole finite-gain TIA is not a vendor macromodel or stability signoff.",
    ],
}
out = Path("artifacts/pcb-copper/generated/bus_sensitivity_report.json")
out.write_text(json.dumps(report, indent=2) + "\n")
print("PCB sensitivity sweep completed:", len(results), "cases")
for name, item in results.items():
    print(name, "max |output delta| (V):", item["max_abs_output_delta_vs_baseline_volts"],
          "at", item["largest_delta_output"])
    if name.startswith("bus_"):
        print("  output deltas (V):", item["output_delta_vs_baseline_volts"])