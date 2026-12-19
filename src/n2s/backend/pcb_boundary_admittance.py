"""Execute and validate the passive distributed-PCB multiport reference."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .pcb_frontend import parse_ngspice_complex_ac_wrdata
from .spice import run_ngspice


def run_bus_aware_multiport_admittance(
    reference: dict[str, Any],
    output_dir: str | Path,
    *,
    reciprocity_tolerance_siemens: float = 1e-8,
) -> dict[str, Any]:
    """Execute every one-hot basis deck and reconstruct its passive Y matrix.

    Each basis run must produce frequency followed by real/imaginary source
    current pairs. This runner records the simulator's VPORT currents and applies
    the generator's documented Y[row, column] = -I(VPORT_row) convention.
    Reciprocity is reported as a diagnostic; it is not used to alter results.
    """
    if reference.get("schema") != "n2s.pcb-boundary-admittance-decks/v1":
        raise ValueError("Unsupported multiport admittance reference schema.")
    ports = reference.get("ports")
    decks = reference.get("decks")
    if (
        not isinstance(ports, list)
        or not ports
        or any(not isinstance(port, str) or not port for port in ports)
        or len(set(ports)) != len(ports)
        or not isinstance(decks, list)
        or len(decks) != len(ports)
        or reference.get("port_count") != len(ports)
        or reference.get("basis_excitation_count") != len(ports)
    ):
        raise ValueError("Reference must contain one uniquely named basis deck per port.")
    if not math.isfinite(float(reciprocity_tolerance_siemens)) or reciprocity_tolerance_siemens < 0:
        raise ValueError("reciprocity_tolerance_siemens must be finite and non-negative.")

    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    vector_names = tuple(f"i(VPORT_{index:02d})" for index in range(len(ports)))
    matrix_columns: list[np.ndarray] = []
    frequency_reference: np.ndarray | None = None
    run_reports = []

    for column, deck_text in enumerate(decks):
        if not isinstance(deck_text, str) or ".endc" not in deck_text or ".end" not in deck_text:
            raise ValueError(f"Basis deck {column} is malformed.")
        run_dir = root / f"basis_{column:02d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        deck_path = run_dir / "boundary_admittance.spice"
        data_path = run_dir / "pcb_boundary_y.dat"
        deck_path.write_text(deck_text, encoding="utf-8")
        if data_path.exists():
            data_path.unlink()
        simulation = run_ngspice(deck_path, run_dir)
        if not isinstance(simulation, dict):
            raise RuntimeError(
                f"ngspice returned an invalid report for basis excitation {column}."
            )
        exit_code = simulation.get("exit_code")
        if exit_code != 0 or not simulation.get("simulation_performed") or not data_path.is_file():
            raise RuntimeError(
                f"ngspice did not produce AC data for basis excitation {column} "
                f"(exit code {exit_code}, report: {simulation})."
            )
        parsed = parse_ngspice_complex_ac_wrdata(data_path, vector_names=vector_names)
        frequency = np.asarray(parsed["frequency_hz"], dtype=np.float64)
        if frequency_reference is None:
            frequency_reference = frequency
        elif frequency.shape != frequency_reference.shape or not np.allclose(
            frequency, frequency_reference, rtol=1e-12, atol=0.0
        ):
            raise ValueError(f"Basis excitation {column} has a different AC frequency grid.")
        currents = np.vstack([
            np.asarray(parsed["phasors"][name], dtype=np.complex128)
            for name in vector_names
        ])
        matrix_columns.append(-currents)
        run_reports.append({
            "basis_column": column,
            "excited_port": ports[column],
            "deck": str(deck_path),
            "data": str(data_path),
            "log": str(run_dir / "ngspice.log"),
            "sample_count": int(frequency.size),
            "exit_code": int(exit_code),
            "simulation_report": str(run_dir / "ngspice_report.json"),
        })

    if frequency_reference is None:
        raise ValueError("No basis runs were executed.")
    admittance = np.stack(matrix_columns, axis=2).transpose(1, 0, 2)
    reciprocal_delta = admittance - admittance.transpose(0, 2, 1)
    reciprocity_error = np.max(np.abs(reciprocal_delta), axis=(1, 2))
    max_magnitude = np.max(np.abs(admittance), axis=(1, 2))
    scale = np.maximum(max_magnitude, np.finfo(np.float64).tiny)
    reciprocity_relative = reciprocity_error / scale

    # The passive network includes a common-ground reference. Its port
    # conductance matrix is expected to be symmetric positive semidefinite,
    # but can be singular or poorly conditioned where a common-mode direction
    # has very small conductance. Use the eigenvalue residual as a scale-aware
    # numerical allowance and report it explicitly; never modify the matrix.
    conductance = admittance.real
    imaginary_magnitude = np.max(np.abs(admittance.imag), axis=(1, 2))
    symmetry_error = np.max(
        np.abs(conductance - conductance.transpose(0, 2, 1)), axis=(1, 2)
    )
    diagonal = np.diagonal(conductance, axis1=1, axis2=2)
    off_diagonal = conductance.copy()
    indices = np.arange(len(ports))
    off_diagonal[:, indices, indices] = 0.0
    sign_tolerance = np.maximum(
        1e-12, 100.0 * np.finfo(np.float64).eps * scale
    )
    eigenvalues = np.linalg.eigvalsh(
        0.5 * (conductance + conductance.transpose(0, 2, 1))
    )
    minimum_eigenvalue = eigenvalues[:, 0]
    eigenvalue_tolerance = np.maximum(
        sign_tolerance, 1e-9 * scale
    )
    structural_checks = {
        "real_diagonal_nonnegative": bool(np.all(np.min(diagonal, axis=1) >= -sign_tolerance)),
        "real_offdiagonal_nonpositive": bool(np.all(np.max(off_diagonal, axis=(1, 2)) <= sign_tolerance)),
        "imaginary_component_negligible": bool(np.all(imaginary_magnitude <= sign_tolerance)),
        "real_matrix_symmetric": bool(np.all(symmetry_error <= sign_tolerance)),
        "conductance_positive_semidefinite": bool(np.all(minimum_eigenvalue >= -eigenvalue_tolerance)),
        "sign_tolerance_siemens": sign_tolerance.tolist(),
        "eigenvalue_tolerance_siemens": eigenvalue_tolerance.tolist(),
        "maximum_imaginary_component_siemens": imaginary_magnitude.tolist(),
        "symmetry_error_siemens": symmetry_error.tolist(),
        "minimum_conductance_eigenvalue_siemens": minimum_eigenvalue.tolist(),
        "interpretation": (
            "resistor-only passive-network structural checks; sign and eigenvalue "
            "tolerances are separately scaled to measured admittance; matrix values "
            "are not modified"
        ),
    }
    structural_checks["all_passed"] = all(
        structural_checks[name]
        for name in (
            "real_diagonal_nonnegative",
            "real_offdiagonal_nonpositive",
            "imaginary_component_negligible",
            "real_matrix_symmetric",
            "conductance_positive_semidefinite",
        )
    )

    report = {
        "schema": "n2s.pcb-boundary-admittance-results/v1",
        "ports": ports,
        "port_count": len(ports),
        "basis_run_count": len(run_reports),
        "frequency_hz": frequency_reference.tolist(),
        "admittance_siemens": [
            [
                [
                    {"real": float(value.real), "imag": float(value.imag)}
                    for value in row
                ]
                for row in matrix
            ]
            for matrix in admittance
        ],
        "passivity_structure": structural_checks,
        "reciprocity": {
            "absolute_error_siemens": reciprocity_error.tolist(),
            "relative_error": reciprocity_relative.tolist(),
            "tolerance_siemens": float(reciprocity_tolerance_siemens),
            "within_tolerance": bool(np.all(reciprocity_error <= reciprocity_tolerance_siemens)),
            "interpretation": "diagnostic only; no symmetrization or correction is applied",
        },
        "basis_runs": run_reports,
        "source_current_sign_convention": "Y[row, column] = -I(VPORT_row) for a 1 V AC excitation at VPORT_column",
        "measurement_kind": "passive_boundary_port_admittance_matrix",
        "feedback_return_ratio_extracted": False,
        "tia_stability_assessed": False,
        "simulation_performed": True,
        "field_solver_correlation_performed": False,
    }
    (root / "pcb_boundary_admittance_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report
