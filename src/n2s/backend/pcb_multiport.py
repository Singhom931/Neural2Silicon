"""Scalable ngspice basis-excitation reference for coupled multiport transfer maps.

This validates transfer-matrix acquisition and phasor assembly for a controlled
linear reference. It does not measure feedback return ratios, define physical loop
breaks, or qualify a real TIA.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .pcb_frontend import parse_ngspice_complex_ac_wrdata
from .spice import run_ngspice


def generate_coupled_multiport_reference_decks(
    matrix_gains: Any,
    pole_frequencies_hz: Any,
    *,
    start_frequency_hz: float = 10.0,
    stop_frequency_hz: float = 1e6,
    points_per_decade: int = 30,
    branch_resistance_ohm: float = 1e3,
) -> dict[str, Any]:
    """Generate N basis-excitation decks for an N×N stable first-order transfer map.

    Each run excites one input port and grounds the AC excitation of all
    others. The returned port voltages are the columns of the transfer matrix.
    These are not feedback-loop breakpoints or Tian return-ratio measurements.
    N is limited to 2..8 to cover the prototype's eight TIA feedback channels
    without permitting accidental unbounded deck generation.
    """
    gains = np.asarray(matrix_gains, dtype=np.float64)
    poles = np.asarray(pole_frequencies_hz, dtype=np.float64)
    if gains.ndim != 2 or gains.shape[0] != gains.shape[1] or not 2 <= gains.shape[0] <= 8:
        raise ValueError("matrix_gains must be a square matrix with dimension 2 through 8.")
    if poles.shape != gains.shape or not np.all(np.isfinite(poles)) or np.any(poles <= 0):
        raise ValueError("pole_frequencies_hz must be a positive finite matrix matching matrix_gains.")
    if not np.all(np.isfinite(gains)):
        raise ValueError("matrix_gains must contain only finite values.")
    for name, value in (
        ("start_frequency_hz", start_frequency_hz),
        ("stop_frequency_hz", stop_frequency_hz),
        ("branch_resistance_ohm", branch_resistance_ohm),
    ):
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite.")
    if start_frequency_hz <= 0 or stop_frequency_hz <= start_frequency_hz:
        raise ValueError("AC frequency limits must be positive and increasing.")
    if branch_resistance_ohm <= 0:
        raise ValueError("branch_resistance_ohm must be positive.")
    if type(points_per_decade) is not int or points_per_decade < 10:
        raise ValueError("points_per_decade must be an integer of at least 10.")

    n = gains.shape[0]
    caps = 1.0 / (2.0 * np.pi * branch_resistance_ohm * poles)
    decks = []
    for excited in range(n):
        lines = [
            "* N2S coupled multiport controlled reference; not a physical TIA.",
            ".option numdgt=15",
        ]
        for column in range(n):
            lines.append(
                f"VTEST_{column + 1} inj_{column + 1} 0 DC 0 AC {1 if column == excited else 0}"
            )
        for row in range(n):
            for column in range(n):
                suffix = f"{row + 1}_{column + 1}"
                lines.extend([
                    f"EGAIN_{suffix} pre_{suffix} 0 inj_{column + 1} 0 {gains[row, column]:.16g}",
                    f"RPOLE_{suffix} pre_{suffix} branch_{suffix} {branch_resistance_ohm:.16g}",
                    f"CPOLE_{suffix} branch_{suffix} 0 {caps[row, column]:.16g}",
                ])
            expression = "+".join(f"V(branch_{row + 1}_{column + 1})" for column in range(n))
            lines.append(f"B_RETURN_{row + 1} ret_{row + 1} 0 V = {{{expression}}}")
        vectors = " ".join(f"v(ret_{row + 1})" for row in range(n))
        lines.extend([
            ".control", "set noaskquit", "set wr_singlescale", "op",
            f"ac dec {points_per_decade} {start_frequency_hz:.12g} {stop_frequency_hz:.12g}",
            f"wrdata coupled_multiport_ac.dat {vectors}",
            "quit", ".endc", ".end", "",
        ])
        decks.append("\n".join(lines))

    return {
        "schema": "n2s.coupled-multiport-reference-decks/v1",
        "dimension": n,
        "matrix_gains": gains.tolist(),
        "pole_frequencies_hz": poles.tolist(),
        "frequency_range_hz": [float(start_frequency_hz), float(stop_frequency_hz)],
        "points_per_decade": points_per_decade,
        "decks": decks,
        "simulation_performed": False,
        "measurement_kind": "controlled_transfer_matrix",
        "measurement_scope": "controlled linear multiport transfer matrix only; no feedback return ratio, physical loop-break, NDF, Nyquist, phase-margin or TIA stability claim",
        "loop_gain_extracted": False,
        "return_ratio_matrix_extracted": False,
        "all_loops_nulled_base_stability": "not_verified",
        "hardware_qualification": False,
    }


def run_coupled_multiport_reference_analysis(
    reference: dict[str, Any],
    output_dir: str | Path,
    *,
    relative_tolerance: float = 2e-4,
    absolute_tolerance: float = 2e-7,
) -> dict[str, Any]:
    """Run every basis excitation and verify the measured complex matrix."""
    if not isinstance(reference, dict) or reference.get("schema") != "n2s.coupled-multiport-reference-decks/v1":
        raise ValueError("reference must come from generate_coupled_multiport_reference_decks().")
    n = reference.get("dimension")
    decks = reference.get("decks")
    if type(n) is not int or not 2 <= n <= 8 or not isinstance(decks, list) or len(decks) != n:
        raise ValueError("reference must contain one deck per port for dimension 2 through 8.")
    for name, value in (("relative_tolerance", relative_tolerance), ("absolute_tolerance", absolute_tolerance)):
        if not math.isfinite(float(value)) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")

    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    columns = []
    runs = []
    frequency = None
    vector_names = tuple(f"return_{index + 1}" for index in range(n))
    for column, deck_text in enumerate(decks):
        if not isinstance(deck_text, str) or not deck_text.strip():
            raise ValueError("Every basis-excitation deck must be a non-empty string.")
        run_dir = destination / f"excitation_{column + 1}"
        run_dir.mkdir(parents=True, exist_ok=True)
        deck_path = run_dir / "coupled_multiport_reference.cir"
        deck_path.write_text(deck_text, encoding="utf-8")
        simulation = run_ngspice(deck_path, run_dir)
        if simulation.get("exit_code") != 0:
            raise RuntimeError(f"ngspice multiport excitation {column + 1} failed.")
        data_path = run_dir / "coupled_multiport_ac.dat"
        parsed = parse_ngspice_complex_ac_wrdata(data_path, vector_names=vector_names)
        current_frequency = np.asarray(parsed["frequency_hz"], dtype=np.float64)
        if frequency is None:
            frequency = current_frequency
        elif frequency.shape != current_frequency.shape or not np.allclose(frequency, current_frequency, rtol=1e-10, atol=0.0):
            raise ValueError("Multiport basis-excitation frequency grids must match.")
        columns.append(np.column_stack([
            np.asarray(parsed["phasors"][name], dtype=np.complex128) for name in vector_names
        ]))
        runs.append({"excitation_column": column, "simulation": simulation, "data_file": str(data_path)})

    measured = np.stack(columns, axis=2)
    gains = np.asarray(reference["matrix_gains"], dtype=np.float64)
    poles = np.asarray(reference["pole_frequencies_hz"], dtype=np.float64)
    expected = gains[None, :, :] / (1.0 + 1j * frequency[:, None, None] / poles[None, :, :])
    if measured.shape != expected.shape:
        raise ValueError("Measured multiport matrix has an unexpected shape.")
    error = np.abs(measured - expected)
    maximum_error = float(np.max(error))
    matched = bool(np.allclose(measured, expected, rtol=relative_tolerance, atol=absolute_tolerance))
    if not matched:
        raise RuntimeError(f"Measured multiport matrix differs from analytical reference (max error {maximum_error:.6g}).")
    report = {
        "schema": "n2s.coupled-multiport-reference-analysis/v1",
        "dimension": n,
        "frequency_hz": frequency.tolist(),
        "measured_matrix_real": measured.real.tolist(),
        "measured_matrix_imag": measured.imag.tolist(),
        "maximum_absolute_matrix_error": maximum_error,
        "relative_tolerance": float(relative_tolerance),
        "absolute_tolerance": float(absolute_tolerance),
        "excitation_runs": runs,
        "reference_match": matched,
        "simulation_performed": True,
        "measurement_kind": "controlled_transfer_matrix",
        "measurement_scope": "ngspice-extracted controlled transfer matrix only; not feedback return ratios, physical loop-break validation, NDF, Nyquist analysis, phase margin, stable-base proof or hardware qualification",
        "loop_gain_extracted": False,
        "return_ratio_matrix_extracted": False,
        "all_loops_nulled_base_stability": "not_verified",
        "hardware_qualification": False,
    }
    (destination / "coupled_multiport_reference_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report
