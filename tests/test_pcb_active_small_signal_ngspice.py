"""ngspice AC cross-checks for the active R/C/VCCS state extractor."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from n2s.backend.pcb_active_small_signal import derive_active_rc_state_model_from_spice


def _ngspice_ac_response(
    deck: str, tmp_path: Path, frequencies_hz: np.ndarray,
    source_node: str, output_node: str
) -> np.ndarray:
    if shutil.which("ngspice") is None:
        pytest.skip("ngspice is required for active small-signal AC cross-check")

    data_path = tmp_path / "active_reference_ac.dat"
    ac_deck = tmp_path / "active_reference_ac.cir"
    # SPICE treats the first physical line as the deck title. Keep a
    # title ahead of the first component so R1 is not silently discarded.
    ac_deck.write_text(
        "* active R/C/VCCS AC reference\n"
        + deck
        + "\nVTEST " + source_node + " 0 DC 0 AC 1\n"
        + ".control\nset noaskquit\nset wr_singlescale\n"
        + f"ac dec 6 {frequencies_hz[0]:.17g} {frequencies_hz[-1]:.17g}\n"
        + f"wrdata {data_path} v({output_node})\n"
        + "quit\n.endc\n.end\n",
        encoding="utf-8",
    )
    completed = subprocess.run(
        ["ngspice", "-b", str(ac_deck)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    output = completed.stdout + "\n" + completed.stderr
    assert completed.returncode == 0, (
        f"ngspice AC analysis failed (exit {completed.returncode}):\n{output}"
    )
    assert data_path.exists(), f"ngspice did not create AC data file:\n{output}"

    rows = np.loadtxt(data_path, ndmin=2)
    assert rows.shape[0] == len(frequencies_hz), (
        f"expected {len(frequencies_hz)} AC samples, got {rows.shape[0]}: {rows!r}"
    )
    assert rows.shape[1] == 3, (
        "set wr_singlescale should produce exactly frequency, real and imaginary "
        f"columns; got {rows.shape[1]}: {rows[:2]!r}"
    )
    np.testing.assert_allclose(
        rows[:, 0], frequencies_hz, rtol=2e-6, atol=1e-9
    )
    return rows[:, 1] + 1j * rows[:, 2]


def test_active_rc_state_matrix_matches_ngspice_ac_response(tmp_path):
    # Clamp the VCCS control node to 1 V AC and measure the output node.
    # This directly checks the nonsymmetric off-diagonal transfer stamp.
    deck = (
        "R1 n1 0 1k\nR2 n2 0 2k\n"
        "C1 n1 0 1n\nC2 n2 0 2n\n"
        "G1 n1 0 n2 0 0.5m\n"
    )
    model = derive_active_rc_state_model_from_spice(deck)
    assert model["classification"] == "asymptotically_stable"

    frequencies_hz = np.geomspace(1e3, 1e8, 31)
    actual = _ngspice_ac_response(
        deck, tmp_path, frequencies_hz, source_node="n2", output_node="n1"
    )

    conductance = np.asarray(model["conductance_matrix_siemens"], dtype=float)
    capacitance = np.asarray(model["capacitance_matrix_farad"], dtype=float)
    node_names = model["node_names"]
    input_index = node_names.index("n2")
    output_index = node_names.index("n1")
    omega = 2.0 * np.pi * frequencies_hz
    expected = np.asarray(
        [
            np.linalg.solve(
                (conductance + 1j * frequency * capacitance)[
                    np.ix_([output_index], [output_index])
                ],
                np.asarray(
                    [
                        -(
                            conductance[output_index, input_index]
                            + 1j * frequency * capacitance[output_index, input_index]
                        )
                    ],
                    dtype=np.complex128,
                ),
            )[0]
            for frequency in omega
        ],
        dtype=np.complex128,
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-8)

    state_matrix = np.asarray(model["state_matrix_per_s"], dtype=float)
    expected_poles = np.linalg.eigvals(state_matrix.astype(np.complex128))
    model_poles = np.asarray(
        [complex(item["real"], item["imag"]) for item in model["poles_per_s"]],
        dtype=np.complex128,
    )
    assert model_poles.size == expected_poles.size
    for pole in expected_poles:
        assert np.min(np.abs(model_poles - pole)) <= max(1e-6, abs(pole) * 1e-10)

