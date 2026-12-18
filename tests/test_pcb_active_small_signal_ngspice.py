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
    # A current source from ground to n1 injects +1 A into the node.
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
        # ngspice 45.2 writes both the explicit scale and vector scale.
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

    # Independent analytical stamp for this one-node fixture:
    # R contributes 1/R and the VCCS G1 contributes +gm to G[n1,n1].
    # The one-amp test source therefore gives Z = 1 / (1/R + gm + jwC).
    gm_token = deck.split("G1", 1)[1].split()[4]
    gm = float(gm_token[:-1]) * 1e-3 if gm_token.lower().endswith("m") else float(gm_token)
    g_total = 1.0 / 1000.0 + gm
    omega = 2.0 * np.pi * frequencies_hz
    expected = 1.0 / (g_total + 1j * omega * 1e-9)
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-8)

    # The extractor's state matrix must yield the same pole as this independent
    # conductance/capacitance stamp.
    expected_pole = -g_total / 1e-9
    model_pole = complex(model["poles_per_s"][0]["real"], model["poles_per_s"][0]["imag"])
    assert model_pole == pytest.approx(expected_pole, rel=1e-10, abs=1e-6)
