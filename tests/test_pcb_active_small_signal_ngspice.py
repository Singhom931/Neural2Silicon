"""ngspice AC cross-checks for the active R/C/VCCS state extractor."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from n2s.backend.pcb_active_small_signal import derive_active_rc_state_model_from_spice


def _ngspice_ac_response(deck: str, tmp_path: Path, frequencies_hz: np.ndarray) -> np.ndarray:
    if shutil.which("ngspice") is None:
        pytest.skip("ngspice is required for active small-signal AC cross-check")

    data_path = tmp_path / "active_reference_ac.dat"
    ac_deck = tmp_path / "active_reference_ac.cir"
    # Inject +1 A into n1. V(n1) is then the driving-point impedance.
    ac_deck.write_text(
        deck
        + "\nIAC 0 n1 DC 0 AC 1\n"
        + ".control\nset noaskquit\n"
        + f"ac lin {len(frequencies_hz)} {frequencies_hz[0]:.17g} {frequencies_hz[-1]:.17g}\n"
        + f"wrdata {data_path} v(n1)\n"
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
    if rows.shape[1] == 3:
        response = rows[:, 1] + 1j * rows[:, 2]
    elif rows.shape[1] == 7:
        # ngspice 45 emits two scale/vector triplets for a complex vector.
        response = rows[:, -2] + 1j * rows[:, -1]
    else:
        raise AssertionError(
            f"unexpected ngspice wrdata layout ({rows.shape[1]} columns): {rows[:2]!r}"
        )
    return response


@pytest.mark.parametrize(
    ("deck", "expected_classification"),
    [
        ("R1 n1 0 1k\nC1 n1 0 1n\nG1 n1 0 n1 0 0.5m\n", "asymptotically_stable"),
        ("R1 n1 0 1k\nC1 n1 0 1n\nG1 n1 0 n1 0 -2m\n", "unstable"),
    ],
)
def test_active_rc_state_matrix_matches_ngspice_ac_response(
    deck, expected_classification, tmp_path
):
    model = derive_active_rc_state_model_from_spice(deck)
    assert model["classification"] == expected_classification

    frequencies_hz = np.geomspace(1e3, 1e8, 31)
    actual = _ngspice_ac_response(deck, tmp_path, frequencies_hz)

    # Compute Z(jw) = (G + jwC)^-1 from the same matrices that define A.
    conductance = np.asarray(model["conductance_matrix_siemens"], dtype=float)
    capacitance = np.asarray(model["capacitance_matrix_farad"], dtype=float)
    assert conductance.shape == (1, 1)
    assert capacitance.shape == (1, 1)
    expected = np.asarray(
        [
            np.linalg.solve(
                conductance + 1j * (2.0 * np.pi * frequency) * capacitance,
                np.ones(1, dtype=np.complex128),
            )[0]
            for frequency in frequencies_hz
        ],
        dtype=np.complex128,
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-8)

    expected_pole = -conductance[0, 0] / capacitance[0, 0]
    model_pole = complex(model["poles_per_s"][0]["real"], model["poles_per_s"][0]["imag"])
    assert model_pole == pytest.approx(expected_pole, rel=1e-10, abs=1e-6)
