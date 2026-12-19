"""Execute and summarize the integrated vendor-model/distributed-copper harness.

The bundled amplifier is deliberately synthetic: this CI gate validates deck
execution and result parsing, not a real vendor device or analog qualification.
"""
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np

from n2s.backend.pcb_bus import build_bus_routes
from n2s.backend.pcb_copper import encode_fixed_weight_matrix
from n2s.backend.pcb_frontend import (
    generate_series_injection_port_reference_decks,
    run_series_injection_port_reference_analysis,
    parse_ngspice_complex_ac_wrdata,
    summarize_vendor_tia_pulse_response,
    generate_coupled_multi_loop_reference_decks,
    run_coupled_multi_loop_reference_analysis,
  )
from n2s.backend.pcb_network import build_bus_resistance_network
from n2s.backend.pcb_route import build_resistor_routes
from n2s.backend.pcb_vendor_network import (
    audit_vendor_tia_feedback_topology,
    generate_vendor_opamp_distributed_copper_tia_deck,
    generate_vendor_tia_series_voltage_injection_deck,
    generate_vendor_tia_voltage_injection_cut_deck,
    run_vendor_tia_operating_point_comparison,
)

root = Path("artifacts/pcb-copper/generated/vendor-network-characterization")
root.mkdir(parents=True, exist_ok=True)

# Exercise generic N-port basis excitation and Schur/determinant recovery on
# a fully coupled three-port ngspice reference. This remains an abstract
# controlled transfer matrix, not the distributed TIA's measured loop matrix.
multi_loop_gains = (
    (1.8, 0.25, -0.12),
    (-0.18, 1.35, 0.22),
    (0.14, -0.16, 1.1),
)
multi_loop_poles = (
    (1e3, 3e3, 7e3),
    (5e3, 1.5e4, 9e3),
    (2e4, 8e3, 4e4),
)
multi_loop_reference = generate_coupled_multi_loop_reference_decks(
    matrix_gains=multi_loop_gains,
    pole_frequencies_hz=multi_loop_poles,
    start_frequency_hz=10.0,
    stop_frequency_hz=1e6,
    points_per_decade=30,
)
multi_loop_reference_result = run_coupled_multi_loop_reference_analysis(
    multi_loop_reference,
    root / "coupled-three-port-reference",
    elimination_order=("loop_3", "loop_1", "loop_2"),
)
assert multi_loop_reference_result["reference_match"] is True
assert multi_loop_reference_result["matrix_shape"][1:] == [3, 3]
assert multi_loop_reference_result["schur_decomposition"][
    "maximum_determinant_identity_error"
] < 1e-9
(root / "coupled_multi_loop_reference_report.json").write_text(
    json.dumps(multi_loop_reference_result, indent=2) + "\n",
    encoding="utf-8",
)



# Calibrate the AC source-voltage/current orientation independently of the
# distributed TIA. Both source polarities are checked against exact parallel-RC
# admittance theory before interpreting any injected-port current measurements.
series_port_reference = generate_series_injection_port_reference_decks(
    resistance_ohm=2.2e3,
    capacitance_f=470e-12,
    injection_voltage_v=0.2,
    start_frequency_hz=10.0,
    stop_frequency_hz=1e6,
    points_per_decade=30,
)
series_port_reference_result = run_series_injection_port_reference_analysis(
    series_port_reference,
    root / "series-injection-port-reference",
)
assert series_port_reference_result["validation"]["passed"] is True
assert series_port_reference_result["validation"]["source_current_sign_convention_calibrated"] is True
(root / "series_injection_port_reference_report.json").write_text(
    json.dumps(series_port_reference_result, indent=2) + "\n",
    encoding="utf-8",
)

weights = np.array([
    [1.0, -0.5, 0.25, 0.0],
    [-0.25, 0.75, 0.0, -1.0],
    [0.5, 0.125, -0.75, 0.25],
    [0.0, -0.5, 1.0, -0.25],
], dtype=np.float64)
inputs = np.array([0.5, -0.25, 0.75, 1.0], dtype=np.float64)
design = encode_fixed_weight_matrix(weights)
routes = build_resistor_routes(design)
buses = build_bus_routes(routes)
network = build_bus_resistance_network(buses)

model = root / "synthetic_opamp.lib"
model.write_text(
    ".subckt TESTAMP inp inn vplus vminus out\n"
    "E1 out 0 inp inn 1e5\n"
    ".ends TESTAMP\n",
    encoding="utf-8",
)
deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
    design, network, routes, inputs, str(model), "TESTAMP",
    input_voltage_scale_v=1e-4,
    input_driver_resistance_ohm=0.1,
    supply_positive_v=2.5,
    supply_negative_v=-2.5,
    feedback_resistance_ohm=100.0,
    feedback_capacitance_f=1e-12,
)
deck_path = root / "vendor_distributed_tia.cir"
deck_path.write_text(deck, encoding="utf-8")
run = subprocess.run(
    ["ngspice", "-b", deck_path.name],
    cwd=root, capture_output=True, text=True,
)
log = run.stdout + "\n" + run.stderr
(root / "ngspice.log").write_text(log, encoding="utf-8")
assert run.returncode == 0, log
assert "No. of Data Rows" in log, log

operating_points = {
    f"OUT_DIFF_{row}": float(value)
    for row, value in re.findall(
        r"v\(out_diff_(\d+)\)\s*=\s*([-+0-9.eE]+)",
        log, flags=re.IGNORECASE,
    )
}
assert set(operating_points) == {f"OUT_DIFF_{row}" for row in range(4)}, log
assert all(math.isfinite(value) for value in operating_points.values())

# Audit the complete feedback-port inventory, then run each zero-DC
# series-injection candidate independently. These are eight separate candidate
# comparisons, not a sequential neutralization experiment.
feedback_audit = audit_vendor_tia_feedback_topology(deck, report)
# Persist the topology-derived coupling inventory alongside the experiment
# data. This makes the physical loop-node paths inspectable from CI artifacts;
# the reduced passive graph is not interpreted as a transfer matrix.
passive_coupling_graph = feedback_audit["passive_coupling_graph"]
expected_pair_count = feedback_audit["loop_count"] * (feedback_audit["loop_count"] - 1) // 2
assert passive_coupling_graph["pairwise_path_count"] == expected_pair_count
assert len(passive_coupling_graph["pairwise_shortest_paths"]) == expected_pair_count
assert passive_coupling_graph["all_feedback_summing_nodes_passively_coupled"] is True
(root / "feedback_topology_audit.json").write_text(
    json.dumps(feedback_audit, indent=2) + "\n", encoding="utf-8"
)
(root / "feedback_coupling_inventory.json").write_text(
    json.dumps({
        "schema": "n2s.vendor-tia-passive-coupling-inventory/v1",
        "loop_order": passive_coupling_graph["feedback_loop_ids"],
        "summing_nodes": passive_coupling_graph["feedback_summing_nodes"],
        "edge_count": passive_coupling_graph["edge_count"],
        "coupling_resistor_count": passive_coupling_graph["coupling_resistor_count"],
        "pairwise_path_count": passive_coupling_graph["pairwise_path_count"],
        "all_pairwise_paths_present": (
            len(passive_coupling_graph["pairwise_shortest_paths"]) == expected_pair_count
            and all(passive_coupling_graph["pairwise_shortest_paths"].values())
        ),
        "unreachable_pairs": passive_coupling_graph["unreachable_feedback_loop_pairs"],
        "pairwise_shortest_paths": passive_coupling_graph["pairwise_shortest_paths"],
        "analysis_basis": passive_coupling_graph["analysis_basis"],
        "measurement_kind": "reduced_passive_connectivity_graph",
        "transfer_matrix_measured": False,
        "coupling_magnitude_measured": False,
        "loop_independence_proven": False,
        "sequential_neutralization_verified": False,
        "return_ratio_matrix_measured": False,
        "all_loops_nulled_base_stability": "not_verified",
        "scope": (
            "Connectivity-only reduction of copper, bus, via and input-driver "
            "resistors with declared AC source shorts; excludes feedback branches, "
            "loads and op-amp internal models. Paths do not quantify electrical "
            "coupling magnitude, phase, loop independence or stability."
        ),
    }, indent=2) + "\n", encoding="utf-8"
)
series_injection_results = []
series_injection_ac_results = []
parallel_cut_results = []
for loop_index, selected_loop in enumerate(feedback_audit["loops"]):
    injected_deck, injection_report = generate_vendor_tia_series_voltage_injection_deck(
        deck, report, selected_loop["loop_id"], ac_injection_voltage_v=0.1
    )
    selected_feedback_refs = {
        branch["reference"].casefold()
        for branch in selected_loop["candidate_break_port"]["branches"]
    }
    unchanged_resistor_refs = sorted({
        tokens[0]
        for line in deck.splitlines()
        if (tokens := line.strip().split())
        and len(tokens) == 4
        and tokens[0].casefold().startswith("r")
        and tokens[0].casefold() not in selected_feedback_refs
    }, key=str.casefold)
    probe_nodes = list(dict.fromkeys([
        *report["output_nodes"],
        selected_loop["candidate_break_port"]["terminal_positive"],
        selected_loop["candidate_break_port"]["terminal_negative"],
    ]))
    paired_operating_point = run_vendor_tia_operating_point_comparison(
        deck,
        injected_deck,
        probe_nodes,
        root / "series-injection-operating-point" / selected_loop["loop_id"],
        absolute_tolerance_v=1e-9,
        relative_tolerance=1e-6,
        resistor_current_references=unchanged_resistor_refs,
        voltage_source_current_references=[injection_report["injection_source"]["reference"]],
        absolute_current_tolerance_a=1e-12,
        relative_current_tolerance=1e-6,
    )
    assert paired_operating_point["simulation_performed"] is True
    assert paired_operating_point["operating_point_match_verified"] is True, (
        selected_loop["loop_id"],
        paired_operating_point["comparison"],
        paired_operating_point["current_comparison"],
    )
    assert injection_report["dc_feedback_connectivity_preserved_by_zero_volt_series_source"] is True

    # Exercise the distinct parallel-cut candidate as a diagnostic only.
    # This deck removes the selected feedback branch and substitutes a large
    # DC-restoration resistor. That topology is not guaranteed to preserve the
    # closed-loop operating point; record the measured mismatch rather than
    # asserting equivalence or allowing it to masquerade as a validated loop
    # break. The DC-preserving series-injection candidate above is the separate
    # experiment used for the paired operating-point gate.
    cut_deck, cut_report = generate_vendor_tia_voltage_injection_cut_deck(
        deck, report, selected_loop["loop_id"],
        dc_restoration_resistance_ohm=2e9, ac_injection_voltage_v=0.1,
    )
    cut_nodes = list(dict.fromkeys([
        *report["output_nodes"],
        selected_loop["candidate_break_port"]["terminal_positive"],
        selected_loop["candidate_break_port"]["terminal_negative"],
    ]))
    cut_comparison = run_vendor_tia_operating_point_comparison(
        deck, cut_deck, cut_nodes,
        root / "parallel-cut-operating-point" / selected_loop["loop_id"],
        absolute_tolerance_v=1e-6, relative_tolerance=1e-5,
    )
    assert cut_comparison["simulation_performed"] is True
    cut_report["operating_point_comparison"] = cut_comparison
    cut_report["operating_point_match_verified"] = bool(
        cut_comparison["operating_point_match_verified"]
    )
    cut_report["return_ratio_measured"] = False
    cut_report["stability_conclusion"] = "not_provided"
    cut_report["qualification_status"] = (
        "dc_equivalent_under_declared_tolerances"
        if cut_report["operating_point_match_verified"]
        else "dc_mismatch_observed_unqualified"
    )
    parallel_cut_results.append({
        "loop_id": selected_loop["loop_id"],
        "candidate_deck": cut_report,
        "comparison": cut_comparison,
        "validation": {
            "passed": bool(cut_report["operating_point_match_verified"]),
            "diagnostic_simulation_completed": True,
            "operating_point_match_verified": bool(
                cut_report["operating_point_match_verified"]
            ),
            "return_ratio_measured": False,
            "stability_conclusion": "not_provided",
            "interpretation": (
                "DC equivalence observed for this cut candidate."
                if cut_report["operating_point_match_verified"]
                else "DC mismatch observed; candidate is retained as an unqualified diagnostic, not a validated loop break."
            ),
        },
    })

    # Execute the candidate AC deck independently after the DC-preservation
    # gate. Validate the measured series-source voltage polarity/amplitude and
    # ensure its complex current phasor is exported on the same frequency grid.
    # This is a source-port observation only, not a Tian return-ratio result.
    ac_dir = root / "series-injection-ac" / selected_loop["loop_id"]
    ac_dir.mkdir(parents=True, exist_ok=True)
    ac_deck_path = ac_dir / "series_injection_candidate.cir"
    ac_deck_path.write_text(injected_deck, encoding="utf-8")
    ac_run = subprocess.run(
        ["ngspice", "-b", ac_deck_path.name],
        cwd=ac_dir,
        capture_output=True,
        text=True,
    )
    ac_log = ac_run.stdout + "\n" + ac_run.stderr
    (ac_dir / "ngspice.log").write_text(ac_log, encoding="utf-8")
    assert ac_run.returncode == 0, (selected_loop["loop_id"], ac_log)
    ac_data_path = ac_dir / (
        f"vendor_tia_series_injection_{selected_loop['loop_id']}_ac.dat"
    )
    ac_data = parse_ngspice_complex_ac_wrdata(
        ac_data_path,
        vector_names=(
            "tia_series_injection_voltage",
            "tia_series_injection_current",
            "tia_series_feedback_current",
        ),
    )
    ac_frequency = np.asarray(ac_data["frequency_hz"], dtype=np.float64)
    injected_voltage = np.asarray(
        ac_data["phasors"]["tia_series_injection_voltage"], dtype=np.complex128
    )
    injected_current = np.asarray(
        ac_data["phasors"]["tia_series_injection_current"], dtype=np.complex128
    )
    feedback_current = np.asarray(
        ac_data["phasors"]["tia_series_feedback_current"], dtype=np.complex128
    )
    expected_injection_voltage = np.full(
        ac_frequency.shape, 0.1 + 0.0j, dtype=np.complex128
    )
    maximum_injection_voltage_error = float(
        np.max(np.abs(injected_voltage - expected_injection_voltage))
    )
    assert np.allclose(
        injected_voltage, expected_injection_voltage, rtol=1e-8, atol=1e-10
    ), (selected_loop["loop_id"], maximum_injection_voltage_error)
    assert np.all(np.isfinite(injected_current.real))
    assert np.all(np.isfinite(injected_current.imag))
    assert np.all(np.isfinite(feedback_current.real))
    assert np.all(np.isfinite(feedback_current.imag))
    assert float(np.max(np.abs(injected_current))) > 0.0
    current_kcl_error = np.abs(injected_current - feedback_current)
    maximum_current_kcl_error = float(np.max(current_kcl_error))
    current_kcl_scale = max(
        float(np.max(np.abs(injected_current))),
        float(np.max(np.abs(feedback_current))),
        1e-15,
    )
    assert np.allclose(
        injected_current, feedback_current, rtol=1e-6, atol=1e-12
    ), (
        selected_loop["loop_id"],
        maximum_current_kcl_error,
        current_kcl_scale,
    )
    series_injection_ac_results.append({
        "loop_id": selected_loop["loop_id"],
        "simulation_performed": True,
        "ngspice_exit_code": ac_run.returncode,
        "frequency_sample_count": int(ac_frequency.size),
        "frequency_range_hz": [
            float(ac_frequency[0]), float(ac_frequency[-1])
        ],
        "measured_source_voltage_maximum_absolute_error_v": (
            maximum_injection_voltage_error
        ),
        "source_current_magnitude_min_a": float(
            np.min(np.abs(injected_current))
        ),
        "source_current_magnitude_max_a": float(
            np.max(np.abs(injected_current))
        ),
        "feedback_branch_current_magnitude_max_a": float(
            np.max(np.abs(feedback_current))
        ),
        "source_to_feedback_kcl_maximum_absolute_error_a": maximum_current_kcl_error,
        "source_to_feedback_kcl_relative_error": (
            maximum_current_kcl_error / current_kcl_scale
        ),
        "source_to_feedback_kcl_verified": True,
        "feedback_current_expression": injection_report["feedback_current_kcl_expression"],
        "source_current_sign_convention": (
            "ngspice i(Vsource), positive into the source positive terminal; "
            "reported but not independently calibrated as a Tian sign convention"
        ),
        "validation": {
            "passed": True,
            "source_voltage_polarity_and_amplitude_verified": True,
            "complex_source_current_export_verified": True,
            "source_current_matches_oriented_feedback_branch_kcl": True,
            "return_ratio_extracted": False,
            "stability_conclusion": "not_provided",
        },
    })
    series_injection_results.append({
        "sequence_index": loop_index,
        "loop_id": selected_loop["loop_id"],
        "candidate_deck": injection_report,
        "comparison": paired_operating_point,
        "validation": {
            "passed": True,
            "probed_node_count": len(probe_nodes),
            "unchanged_resistor_current_count": len(unchanged_resistor_refs),
            "candidate_only_injection_current_observed": True,
            "scope": (
                "Independent paired DC operating-point equivalence for explicitly "
                "probed nodes and unchanged top-level resistor currents. The inserted "
                "source current is candidate-only. This does not test sequential "
                "neutralization, AC return ratio or stability."
            ),
        },
    })
(root / "parallel_cut_operating_point_comparison.json").write_text(
    json.dumps({
        "schema": "n2s.distributed-copper-parallel-cut-op-validation/v1",
        "loop_order": list(feedback_audit["multiport_experiment_manifest"]["loop_order"]),
        "independent_candidates": parallel_cut_results,
        "validation": {
            "dc_equivalence_candidate_count": sum(
                item["validation"]["operating_point_match_verified"]
                for item in parallel_cut_results
            ),
            "dc_mismatch_candidate_count": sum(
                not item["validation"]["operating_point_match_verified"]
                for item in parallel_cut_results
            ),
            "diagnostics_completed": all(
                item["validation"]["diagnostic_simulation_completed"]
                for item in parallel_cut_results
            ),
            "dc_equivalence_passed": all(
                item["validation"]["operating_point_match_verified"]
                for item in parallel_cut_results
            ),
            "qualification_status": (
                "dc_equivalent"
                if all(item["validation"]["operating_point_match_verified"]
                       for item in parallel_cut_results)
                else "unqualified_dc_mismatch"
            ),
            "candidate_count": len(parallel_cut_results),
            "candidate_count_matches_audit": len(parallel_cut_results) == feedback_audit["loop_count"],
            "return_ratio_matrix_measured": False,
            "sequential_neutralization_verified": False,
            "stability_conclusion": "not_provided",
            "scope": (
                "Parallel-cut operating-point diagnostics were executed for every "
                "audited loop. DC-equivalent candidates and mismatches are classified "
                "separately; a mismatch leaves that candidate unqualified. No AC "
                "return-ratio or stability result is provided."
            ),
        },
    }, indent=2) + "\n",
    encoding="utf-8",
)
assert len(parallel_cut_results) == feedback_audit["loop_count"]
assert all(
    item["validation"]["diagnostic_simulation_completed"]
    for item in parallel_cut_results
)
assert all(
    item["validation"]["passed"]
    == item["validation"]["operating_point_match_verified"]
    for item in parallel_cut_results
)
parallel_dc_equivalent_count = sum(
    item["validation"]["operating_point_match_verified"]
    for item in parallel_cut_results
)
parallel_dc_mismatch_count = len(parallel_cut_results) - parallel_dc_equivalent_count
assert parallel_dc_equivalent_count + parallel_dc_mismatch_count == feedback_audit["loop_count"]
if parallel_dc_mismatch_count:
    assert all(
        item["candidate_deck"]["qualification_status"]
        == "dc_mismatch_observed_unqualified"
        for item in parallel_cut_results
        if not item["validation"]["operating_point_match_verified"]
    )

(root / "series_injection_operating_point_comparison.json").write_text(
    json.dumps({
        "schema": "n2s.distributed-copper-series-injection-op-validation/v2",
        "loop_order": list(feedback_audit["multiport_experiment_manifest"]["loop_order"]),
        "independent_candidates": series_injection_results,
        "validation": {
            "passed": all(item["validation"]["passed"] for item in series_injection_results),
            "candidate_count": len(series_injection_results),
            "candidate_count_matches_audit": (
                len(series_injection_results) == feedback_audit["loop_count"]
            ),
            "sequential_neutralization_verified": False,
            "return_ratio_matrix_measured": False,
            "stability_conclusion": "not_provided",
            "scope": (
                "All independently generated series-injection candidates were checked "
                "for DC operating-point equivalence at explicit node and unchanged "
                "top-level resistor-current probes. This is not sequential loop "
                "neutralization, an AC return-ratio measurement or a stability test."
            ),
        },
    }, indent=2) + "\n",
    encoding="utf-8",
)
assert len(series_injection_results) == feedback_audit["loop_count"]
assert all(item["validation"]["passed"] for item in series_injection_results)
assert len(series_injection_ac_results) == feedback_audit["loop_count"]
assert all(item["validation"]["passed"] for item in series_injection_ac_results)
(root / "series_injection_ac_source_validation.json").write_text(
    json.dumps({
        "schema": "n2s.distributed-copper-series-injection-ac-source-validation/v1",
        "loop_order": list(feedback_audit["multiport_experiment_manifest"]["loop_order"]),
        "independent_candidate_runs": series_injection_ac_results,
        "validation": {
            "passed": True,
            "candidate_count": len(series_injection_ac_results),
            "candidate_count_matches_audit": (
                len(series_injection_ac_results) == feedback_audit["loop_count"]
            ),
            "source_voltage_polarity_and_amplitude_verified": True,
            "complex_source_current_export_verified": True,
            "return_ratio_matrix_extracted": False,
            "sequential_neutralization_verified": False,
            "stability_conclusion": "not_provided",
            "scope": (
                "Independent ngspice AC source-port checks for every audited "
                "series-injection candidate. The ideal source voltage and "
                "complex source-current export are checked; source-current "
                "sign is recorded but not calibrated as a Tian convention. "
                "No return ratio, loop matrix or stability result is produced."
            ),
        },
    }, indent=2) + "\n",
    encoding="utf-8",
)

ac_summaries = []
transient_summaries = []
for row in range(4):
    ac_path = root / f"vendor_network_ac_response_{row}.csv"
    transient_path = root / f"vendor_network_transient_response_{row}.csv"
    assert ac_path.is_file() and ac_path.stat().st_size > 0
    assert transient_path.is_file() and transient_path.stat().st_size > 0
    ac = np.loadtxt(ac_path)
    transient = np.loadtxt(transient_path)
    assert ac.ndim == 2 and ac.shape[0] >= 700 and ac.shape[1] >= 4
    assert transient.ndim == 2 and transient.shape[0] >= 100
    assert np.all(np.isfinite(ac)) and np.all(np.isfinite(transient))
    frequency = ac[:, 0]
    assert np.all(frequency > 0) and np.all(np.diff(frequency) > 0)
    assert math.isclose(float(frequency[0]), 1.0, rel_tol=1e-5)
    assert math.isclose(float(frequency[-1]), 100e6, rel_tol=1e-5)

    magnitude_column = None
    db_column = None
    for mag_col in range(1, ac.shape[1]):
        magnitude = ac[:, mag_col]
        if np.any(magnitude <= 0):
            continue
        expected_db = 20.0 * np.log10(magnitude)
        for db_col in range(1, ac.shape[1]):
            if db_col != mag_col and np.allclose(
                ac[:, db_col], expected_db, rtol=1e-4, atol=1e-4
            ):
                magnitude_column, db_column = mag_col, db_col
                break
        if db_column is not None:
            break
    assert db_column is not None, f"Could not identify AC magnitude/dB columns: {ac_path}"
    magnitude = ac[:, magnitude_column]
    response_db = ac[:, db_column]
    low_frequency_db = float(np.median(response_db[:3]))
    crossings = np.flatnonzero(response_db <= low_frequency_db - 3.01029995664)
    bandwidth = float(frequency[crossings[0]]) if crossings.size else None
    ac_summaries.append({
        "output": f"OUT_DIFF_{row}",
        "sample_count": int(ac.shape[0]),
        "low_frequency_magnitude": float(np.median(magnitude[:3])),
        "low_frequency_db": low_frequency_db,
        "relative_minus_3db_bandwidth_hz": bandwidth,
        "peak_magnitude": float(np.max(magnitude)),
        "frequency_range_hz": [float(frequency[0]), float(frequency[-1])],
    })

    time_s = transient[:, 0]
    voltage_v = transient[:, -1]
    transient_summary = summarize_vendor_tia_pulse_response(
        time_s,
        voltage_v,
        pulse_start_s=float(report["parameters"]["transient_delay_s"]),
        pulse_end_s=(
            float(report["parameters"]["transient_delay_s"])
            + float(report["parameters"]["transient_rise_time_s"])
            + float(report["parameters"]["transient_width_s"])
            + float(report["parameters"]["transient_fall_time_s"])
        ),
    )
    transient_summary["output"] = f"OUT_DIFF_{row}"
    transient_summaries.append(transient_summary)

report["simulation_performed"] = True
report["simulation_execution"] = {
    "engine": "ngspice",
    "mode": "batch",
    "return_code": run.returncode,
    "fixture": "synthetic behavioral amplifier; execution/parser smoke test only",
}
report["operating_point_volts"] = operating_points
report["characterization_results"] = {
    "ac": ac_summaries,
    "transient": transient_summaries,
}
report["validation"] = {
    "passed": True,
    "ac_outputs_validated": len(ac_summaries),
    "transient_outputs_validated": len(transient_summaries),
    "operating_point_outputs_validated": len(operating_points),
    "scope": (
        "Synthetic-model execution and result parsing only. These results are "
        "not vendor-device qualification, loop-gain, phase-margin, noise, "
        "corner, thermal, or fabrication signoff."
    ),
}
report_path = root / "vendor_network_characterization_report.json"
report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
persisted = json.loads(report_path.read_text(encoding="utf-8"))
assert persisted["simulation_performed"] is True
assert persisted["validation"]["passed"] is True
assert persisted["validation"]["ac_outputs_validated"] == 4
assert persisted["validation"]["transient_outputs_validated"] == 4
print("Integrated vendor-network ngspice execution and result parsing passed.")
print("Operating points (V):", operating_points)
print("AC summaries:", ac_summaries)
print("Transient summaries:", transient_summaries)
print("Scope: synthetic fixture only; no vendor or stability signoff.")
