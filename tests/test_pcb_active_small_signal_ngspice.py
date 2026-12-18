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
    # A 1 A test current makes the node voltage equal to the driving-point
    # impedance. The AC source is separate from the DC network and does not
    # change its small-signal R/C/VCCS conductance matrix.
    ac_deck.write_text(
        deck
        + "\nIAC 0 n1 DC 0 AC 1\n"
        + ".control\nset noaskquit\n"
        + f"ac lin {len(frequencies_hz)} {frequencies_hz[0]:.17g} {frequencies_hz[-1]:.17g}\n"
        + "let response = v(n1)\n"
        + f"wrdata {data_path} frequency real(response) imag(response)\n"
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

    # wrdata writes frequency followed by the requested real and imaginary
    # vectors; tolerate ngspice's optional repeated scale columns.
    rows = np.loadtxt(data_path, ndmin=2)
    assert rows.shape[0] == len(frequencies_hz), (
        f"expected {len(frequencies_hz)} AC samples, got {rows.shape[0]}: {rows!r}"
    )
    if rows.shape[1] == 3:
        response = rows[:, 1] + 1j * rows[:, 2]
    elif rows.shape[1] == 4:
        response = rows[:, 2] + 1j * rows[:, 3]
    else:
        raise AssertionError(f"unexpected ngspice wrdata columns: {rows.shape[1]}")
    return response


@pytest.mark.parametrize(
    ("deck", "expected_classification", "effective_conductance_s"),
    [
        ("R1 n1 0 1k\nC1 n1 0 1n\nG1 n1 0 n1 0 0.5m\n", "asymptotically_stable", 1.5e-3),
        ("R1 n1 0 1k\nC1 n1 0 1n\nG1 n1 0 n1 0 -2m\n", "unstable", -1.0e-3),
    ],
)
def test_active_rc_state_matrix_matches_ngspice_ac_response(
    deck, expected_classification, effective_conductance_s, tmp_path
):
    model = derive_active_rc_state_model_from_spice(deck)
    assert model["classification"] == expected_classification

    frequencies_hz = np.geomspace(1e3, 1e8, 31)
    actual = _ngspice_ac_response(deck, tmp_path, frequencies_hz)

    # Independently evaluate H(jw) = 1 / (G + jwC), which is the
    # one-node transfer response implied by the extracted state matrix.
    omega = 2.0 * np.pi * frequencies_hz
    expected = 1.0 / (effective_conductance_s + 1j * omega * 1e-9)
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-8)

    expected_pole = -effective_conductance_s / 1e-9
    model_pole = complex(model["poles_per_s"][0]["real"], model["poles_per_s"][0]["imag"])
    assert model_pole == pytest.approx(expected_pole, rel=1e-10, abs=1e-6)
