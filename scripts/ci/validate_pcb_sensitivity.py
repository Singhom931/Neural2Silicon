import json
from pathlib import Path
report = json.loads(Path("artifacts/pcb-copper/generated/bus_sensitivity_report.json").read_text())
assert report["schema"] == "n2s.pcb-copper-sensitivity/v1"
cases = report["cases"]
expected = {
    "baseline", "copper_25um", "copper_50um",
    "via_plating_15um", "via_plating_35um",
    "temperature_0c", "temperature_60c",
    "board_1p2mm", "board_2p0mm",
    "bus_idealized", "bus_0p1x", "bus_0p5x", "bus_2x", "bus_5x",
    "driver_1ohm", "driver_10ohm",
    "opamp_aol_1e4", "opamp_aol_1e6",
    "opamp_gbw_1mhz", "opamp_gbw_100mhz",
    "opamp_rout_100ohm", "feedback_cap_10pf",
}
assert set(cases) == expected
baseline = cases["baseline"]
assert all(abs(v) < 1e-12 for v in baseline["output_delta_vs_baseline_volts"].values())
assert set(baseline["per_net_bus_resistance_ohm"]) == {
    "VIN_0", "VIN_1", "VIN_2", "VIN_3",
    "SUM_P_0", "SUM_P_1", "SUM_P_2", "SUM_P_3",
    "SUM_N_0", "SUM_N_1", "SUM_N_2", "SUM_N_3",
}
assert abs(sum(v["trace_resistance_ohm"] for v in baseline["per_net_bus_resistance_ohm"].values())
           - baseline["sum_bus_trace_resistance_ohm"]) < 1e-9
assert abs(sum(v["via_resistance_ohm"] for v in baseline["per_net_bus_resistance_ohm"].values())
           - baseline["sum_via_resistance_ohm"]) < 1e-9
assert baseline["largest_delta_output"] in baseline["output_delta_vs_baseline_volts"]
# Copper-thickness cases also regenerate resistor geometry and bus placement,
# so aggregate resistance need not vary monotonically: changed endpoint
# coordinates can lengthen or shorten the bus. Verify the requested stackup
# inputs here; isolated cross-section monotonicity is covered by unit tests.
assert cases["copper_25um"]["stackup_assumption"]["copper_thickness_um"] == 25.0
assert cases["copper_50um"]["stackup_assumption"]["copper_thickness_um"] == 50.0
assert cases["via_plating_15um"]["sum_via_resistance_ohm"] > baseline["sum_via_resistance_ohm"]
assert cases["via_plating_35um"]["sum_via_resistance_ohm"] < baseline["sum_via_resistance_ohm"]
# Temperature cases rebuild the matrix layout as well as the bus network.
# Validate the applied temperature here; the focused network unit test
# checks the copper-resistivity temperature coefficient on fixed geometry.
assert cases["temperature_0c"]["overrides"]["temperature_c"] == 0.0
assert cases["temperature_60c"]["overrides"]["temperature_c"] == 60.0
# A thicker board increases an individual plated-barrel segment's length,
# but this sweep also regenerates routing/endpoint locations and can change
# via count and connectivity. Validate the requested stackup independently;
# the isolated via-resistance formula is covered by focused unit tests.
assert cases["board_1p2mm"]["stackup_assumption"]["board_thickness_mm"] == 1.2
assert cases["board_2p0mm"]["stackup_assumption"]["board_thickness_mm"] == 2.0
assert cases["board_1p2mm"]["sum_via_resistance_ohm"] > 0
assert cases["board_2p0mm"]["sum_via_resistance_ohm"] > 0
for name, item in cases.items():
    assert len(item["output_volts"]) == 4, name
    assert all(__import__("math").isfinite(v) for v in item["output_volts"].values()), name
    assert item["frontend_parameters"], name
assert cases["driver_1ohm"]["frontend_parameters"]["input_driver_resistance_ohm"] == 1.0
assert cases["driver_10ohm"]["frontend_parameters"]["input_driver_resistance_ohm"] == 10.0
assert cases["opamp_aol_1e4"]["frontend_parameters"]["opamp_open_loop_gain"] == 1e4
assert cases["opamp_aol_1e6"]["frontend_parameters"]["opamp_open_loop_gain"] == 1e6
assert cases["opamp_gbw_1mhz"]["frontend_parameters"]["opamp_gain_bandwidth_hz"] == 1e6
assert cases["opamp_gbw_100mhz"]["frontend_parameters"]["opamp_gain_bandwidth_hz"] == 100e6
assert cases["bus_idealized"]["bus_resistance_scale"] == 1e-9
assert cases["bus_0p1x"]["bus_resistance_scale"] == 0.1
assert cases["bus_5x"]["bus_resistance_scale"] == 5.0
assert cases["bus_0p1x"]["sum_bus_and_via_resistance_ohm"] < baseline["sum_bus_and_via_resistance_ohm"]
assert cases["bus_5x"]["sum_bus_and_via_resistance_ohm"] > baseline["sum_bus_and_via_resistance_ohm"]
# GBW and feedback capacitance affect AC response, not DC operating point.
for name in ("opamp_gbw_1mhz", "opamp_gbw_100mhz", "feedback_cap_10pf"):
    dc_delta = max(
        abs(cases[name]["output_volts"][key] - baseline["output_volts"][key])
        for key in baseline["output_volts"]
    )
    assert dc_delta < 1e-9, (name, dc_delta)
print("PCB sensitivity report passed:", len(cases), "cases")