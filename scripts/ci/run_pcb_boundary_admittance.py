"""Run the generated PCB's passive 12-port AC admittance basis simulations."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from n2s.backend.pcb_copper import encode_fixed_weight_matrix
from n2s.backend.pcb_route import build_resistor_routes
from n2s.backend.pcb_bus import build_bus_routes
from n2s.backend.pcb_network import (
    build_bus_resistance_network,
    generate_bus_aware_multiport_admittance_decks,
)
from n2s.backend.pcb_boundary_admittance import run_bus_aware_multiport_admittance


root = Path("artifacts/pcb-copper/generated")
weights = np.load("artifacts/pcb-copper/weights.npy", allow_pickle=False)
geometry = json.loads((root / "geometry_report.json").read_text(encoding="utf-8"))
bus_network_report = json.loads(
    (root / "bus_resistance_network.json").read_text(encoding="utf-8")
)
kicad_report = json.loads((root / "kicad_board_report.json").read_text(encoding="utf-8"))

# Rebuild the electrical geometry from the exact dimensions/material settings
# recorded by the prototype output. The generator and multiport model therefore
# share one explicit set of trace and stackup assumptions.
design = encode_fixed_weight_matrix(
    weights,
    copper_thickness_um=float(geometry["copper_thickness_um"]),
    cell_width_mm=float(geometry["cell_size_mm"][0]),
    cell_height_mm=float(geometry["cell_size_mm"][1]),
    min_resistance_ohm=float(geometry["min_resistance_ohm"]),
    max_resistance_ohm=float(geometry["max_resistance_ohm"]),
    temperature_c=float(geometry["temperature_c"]),
)
routes = build_resistor_routes(design)
buses = build_bus_routes(routes)
network = build_bus_resistance_network(
    buses,
    board_thickness_mm=float(kicad_report["board_thickness_mm"]),
    copper_thickness_um=float(geometry["copper_thickness_um"]),
    via_plating_thickness_um=float(
        bus_network_report["stackup_assumption"]["via_plating_thickness_um"]
    ),
    temperature_c=float(geometry["temperature_c"]),
)
reference = generate_bus_aware_multiport_admittance_decks(
    design,
    network,
    routes,
    start_frequency_hz=10.0,
    stop_frequency_hz=1e6,
    points_per_decade=30,
)
output_dir = root / "boundary_admittance"
report = run_bus_aware_multiport_admittance(
    reference, output_dir, reciprocity_tolerance_siemens=1e-8
)

matrices = np.asarray(
    [
        [
            [complex(value["real"], value["imag"]) for value in row]
            for row in matrix
        ]
        for matrix in report["admittance_siemens"]
    ],
    dtype=np.complex128,
)
assert report["port_count"] == 12
assert report["basis_run_count"] == 12
assert len(report["frequency_hz"]) >= 2
assert matrices.shape == (len(report["frequency_hz"]), 12, 12), matrices.shape
assert np.all(np.isfinite(matrices.real))
assert np.all(np.isfinite(matrices.imag))
assert np.all(np.isfinite(report["reciprocity"]["absolute_error_siemens"]))
assert report["reciprocity"]["within_tolerance"], (
    "Passive PCB Y matrix failed reciprocity tolerance: "
    f"{report['reciprocity']['absolute_error_siemens']}"
)
assert report["passivity_structure"]["all_passed"], report["passivity_structure"]
assert report["passivity_structure"]["all_passed"], report["passivity_structure"]
assert report["simulation_performed"] is True
assert report["field_solver_correlation_performed"] is False
assert report["feedback_return_ratio_extracted"] is False
assert report["tia_stability_assessed"] is False
assert all(item["exit_code"] == 0 for item in report["basis_runs"])
assert (output_dir / "pcb_boundary_admittance_report.json").is_file()

maximum_reciprocity_error = max(report["reciprocity"]["absolute_error_siemens"])
summary = {
    "schema": "n2s.pcb-boundary-admittance-ci-summary/v1",
    "port_count": report["port_count"],
    "basis_run_count": report["basis_run_count"],
    "frequency_count": len(report["frequency_hz"]),
    "frequency_range_hz": [report["frequency_hz"][0], report["frequency_hz"][-1]],
    "matrix_shape": list(matrices.shape),
    "maximum_reciprocity_error_siemens": maximum_reciprocity_error,
    "reciprocity_tolerance_siemens": report["reciprocity"]["tolerance_siemens"],
    "all_values_finite": True,
    "field_solver_correlation_performed": False,
    "feedback_return_ratio_extracted": False,
    "tia_stability_assessed": False,
}
(output_dir / "ci_validation_summary.json").write_text(
    json.dumps(summary, indent=2) + "\n", encoding="utf-8"
)
print("Passive PCB multiport AC validation passed:", json.dumps(summary, indent=2))
