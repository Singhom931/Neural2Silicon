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

    # Pole values are asserted against the hand-derived fixture in the
    # unit tests; this integration test independently checks the AC transfer.



def test_active_rc_state_pole_matches_ngspice_transient_decay(tmp_path):
    """Cross-check the extracted active RC/VCCS pole with simulator decay."""
    if shutil.which("ngspice") is None:
        pytest.skip("ngspice is required for active small-signal transient cross-check")

    deck = (
        "* one-node active RC/VCCS natural-response reference\n"
        "R1 n1 0 1k\n"
        "C1 n1 0 1n\n"
        "G1 n1 0 n1 0 0.5m\n"
        ".ic v(n1)=1\n"
        ".control\n"
        "set noaskquit\n"
        "set wr_singlescale\n"
        "tran 5n 3u 0 5n uic\n"
        f"wrdata {tmp_path / 'active_reference_transient.dat'} v(n1)\n"
        "quit\n"
        ".endc\n"
        ".end\n"
    )
    deck_path = tmp_path / "active_reference_transient.cir"
    data_path = tmp_path / "active_reference_transient.dat"
    deck_path.write_text(deck, encoding="utf-8")
    completed = subprocess.run(
        ["ngspice", "-b", str(deck_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    output = completed.stdout + "\n" + completed.stderr
    assert completed.returncode == 0, (
        f"ngspice transient analysis failed (exit {completed.returncode}):\n{output}"
    )
    assert data_path.exists(), f"ngspice did not create transient data:\n{output}"

    rows = np.loadtxt(data_path, ndmin=2)
    assert rows.shape[1] == 2, (
        "single-scale transient wrdata should contain time and voltage; "
        f"got {rows.shape[1]} columns"
    )
    time_s, voltage = rows[:, 0], rows[:, 1]
    assert time_s[0] > 0.0  # ngspice omits the t=0 operating-point row here.
    assert time_s[0] < 5e-9
    assert time_s[-1] == pytest.approx(3e-6, rel=1e-6)
    assert np.all(np.diff(time_s) > 0.0)
    assert np.all(voltage > 0.0)

    model = derive_active_rc_state_model_from_spice(
        "R1 n1 0 1k\nC1 n1 0 1n\nG1 n1 0 n1 0 0.5m\n"
    )
    expected_pole = model["poles_per_s"][0]["real"]
    assert expected_pole == pytest.approx(-1.5e6, rel=1e-12)
    # Normalize to ngspice's first emitted sample so simulator omission of
    # the t=0 point does not bias the amplitude comparison.
    elapsed_s = time_s - time_s[0]
    expected_voltage = voltage[0] * np.exp(expected_pole * elapsed_s)
    np.testing.assert_allclose(voltage, expected_voltage, rtol=2e-3, atol=2e-7)




def test_coupled_active_rc_state_poles_match_ngspice_transient_modes(tmp_path):
    """Compare both coupled active RC/VCCS modes with ngspice transient data."""
    if shutil.which("ngspice") is None:
        pytest.skip("ngspice is required for coupled active pole cross-check")

    deck = (
        "* coupled active R/C/VCCS natural-response reference\n"
        "R1 n1 0 1k\n"
        "R2 n2 0 2k\n"
        "C1 n1 0 1n\n"
        "C2 n2 0 2n\n"
        "G12 n1 0 n2 0 0.25m\n"
        ".ic v(n1)=1 v(n2)=0.4\n"
        ".control\n"
        "set noaskquit\n"
        "set wr_singlescale\n"
        "tran 2n 8u 0 2n uic\n"
        f"wrdata {tmp_path / 'coupled_active_transient.dat'} v(n1) v(n2)\n"
        "quit\n"
        ".endc\n"
        ".end\n"
    )
    deck_path = tmp_path / "coupled_active_transient.cir"
    data_path = tmp_path / "coupled_active_transient.dat"
    deck_path.write_text(deck, encoding="utf-8")
    completed = subprocess.run(
        ["ngspice", "-b", str(deck_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    output = completed.stdout + "\n" + completed.stderr
    assert completed.returncode == 0, (
        f"ngspice coupled transient failed (exit {completed.returncode}):\n{output}"
    )
    assert data_path.exists(), f"ngspice did not create coupled transient data:\n{output}"

    rows = np.loadtxt(data_path, ndmin=2)
    assert rows.shape[1] == 3, (
        "expected time plus two voltage columns from wrdata; "
        f"got {rows.shape[1]} columns"
    )
    time_s = rows[:, 0]
    observed = rows[:, 1:3]
    assert np.all(np.diff(time_s) > 0.0)
    assert time_s[-1] == pytest.approx(8e-6, rel=1e-6)

    model = derive_active_rc_state_model_from_spice(
        "R1 n1 0 1k\n"
        "R2 n2 0 2k\n"
        "C1 n1 0 1n\n"
        "C2 n2 0 2n\n"
        "G12 n1 0 n2 0 0.25m\n"
    )
    state_matrix = np.asarray(model["state_matrix_per_s"], dtype=float)
    expected_poles = np.asarray(
        [complex(item["real"], item["imag"]) for item in model["poles_per_s"]],
        dtype=np.complex128,
    )
    assert expected_poles.size == 2
    assert np.all(expected_poles.real < 0.0)

    # ngspice may omit the exact t=0 point and can emit a few startup
    # samples after initializing the capacitors. Anchor the matrix response
    # at the first measured state, then propagate only by elapsed simulator
    # time so initialization offset cannot masquerade as a pole mismatch.
    initial_index = 3
    initial = observed[initial_index].astype(np.complex128)
    elapsed_s = time_s[initial_index:] - time_s[initial_index]
    eigenvalues, eigenvectors = np.linalg.eig(state_matrix.astype(np.complex128))
    inverse_eigenvectors = np.linalg.inv(eigenvectors)
    modal_initial = inverse_eigenvectors @ initial
    predicted = np.asarray([
        (eigenvectors @ (np.exp(eigenvalues * float(t)) * modal_initial)).real
        for t in elapsed_s
    ], dtype=float)
    np.testing.assert_allclose(
        observed[initial_index:], predicted, rtol=5e-3, atol=3e-5
    )


def test_coupled_active_rc_state_unstable_poles_match_ngspice_transient_modes(tmp_path):
    """Cross-check a coupled unstable VCCS network against ngspice growth."""
    if shutil.which("ngspice") is None:
        pytest.skip("ngspice is required for coupled unstable pole cross-check")

    deck = (
        "* coupled active R/C/VCCS unstable natural-response reference\n"
        "R1 n1 0 1k\n"
        "R2 n2 0 2k\n"
        "C1 n1 0 1n\n"
        "C2 n2 0 2n\n"
        "G1 n1 0 n1 0 -2.5m\n"
        "G12 n1 0 n2 0 0.25m\n"
        ".ic v(n1)=0.02 v(n2)=0.01\n"
        ".control\n"
        "set noaskquit\n"
        "set wr_singlescale\n"
        "tran 2n 2u 0 2n uic\n"
        f"wrdata {tmp_path / 'coupled_unstable_active_transient.dat'} v(n1) v(n2)\n"
        "quit\n"
        ".endc\n"
        ".end\n"
    )
    deck_path = tmp_path / "coupled_unstable_active_transient.cir"
    data_path = tmp_path / "coupled_unstable_active_transient.dat"
    deck_path.write_text(deck, encoding="utf-8")
    completed = subprocess.run(
        ["ngspice", "-b", str(deck_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    output = completed.stdout + "\n" + completed.stderr
    assert completed.returncode == 0, (
        f"ngspice coupled unstable transient failed (exit {completed.returncode}):\n{output}"
    )
    assert data_path.exists(), (
        f"ngspice did not create coupled unstable transient data:\n{output}"
    )

    rows = np.loadtxt(data_path, ndmin=2)
    assert rows.shape[1] == 3, (
        "expected time plus two voltage columns from wrdata; "
        f"got {rows.shape[1]} columns"
    )
    time_s = rows[:, 0]
    observed = rows[:, 1:3]
    assert np.all(np.diff(time_s) > 0.0)
    assert time_s[-1] == pytest.approx(2e-6, rel=1e-6)
    assert np.all(np.isfinite(observed))

    model = derive_active_rc_state_model_from_spice(
        "R1 n1 0 1k\n"
        "R2 n2 0 2k\n"
        "C1 n1 0 1n\n"
        "C2 n2 0 2n\n"
        "G1 n1 0 n1 0 -2.5m\n"
        "G12 n1 0 n2 0 0.25m\n"
    )
    state_matrix = np.asarray(model["state_matrix_per_s"], dtype=float)
    expected_poles = np.asarray(
        [complex(item["real"], item["imag"]) for item in model["poles_per_s"]],
        dtype=np.complex128,
    )
    assert expected_poles.size == 2
    assert np.any(expected_poles.real > 0.0)
    assert model["classification"] == "unstable"

    # Use the fourth emitted row as the measured initial state, avoiding
    # assumptions about ngspice's omitted t=0 point.
    initial_index = 3
    initial = observed[initial_index].astype(np.complex128)
    elapsed_s = time_s[initial_index:] - time_s[initial_index]
    eigenvalues, eigenvectors = np.linalg.eig(state_matrix.astype(np.complex128))
    inverse_eigenvectors = np.linalg.inv(eigenvectors)
    modal_initial = inverse_eigenvectors @ initial
    predicted = np.asarray([
        (eigenvectors @ (np.exp(eigenvalues * float(t)) * modal_initial)).real
        for t in elapsed_s
    ], dtype=float)
    np.testing.assert_allclose(
        observed[initial_index:], predicted, rtol=5e-3, atol=3e-6
    )
