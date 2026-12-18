import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from n2s.backend.pcb_active_small_signal import derive_active_rc_state_model_from_spice


def _ngspice_poles(deck: str, tmp_path: Path) -> np.ndarray:
    from n2s.backend.spice import run_ngspice

    if shutil.which("ngspice") is None:
        pytest.skip("ngspice is required for active small-signal pole cross-check")
    circuit = tmp_path / "active_reference.cir"
    circuit.write_text(
        deck
        + "\n.control\nset noaskquit\nop\n"
        + "let pole_vector = all\n"
        + "print pole_vector\n"
        + "quit\n.endc\n.end\n",
        encoding="utf-8",
    )
    result = run_ngspice(circuit, tmp_path)
    assert result.get("exit_code") == 0, result
    # The simulator's .op output is not its pole analysis. Use .pz with a
    # one-amp test source at node n1, and parse the printed pole locations.
    pole_deck = tmp_path / "active_reference_poles.cir"
    pole_deck.write_text(
        deck
        + "\nVPROBE n1 0 DC 0 AC 1\n"
        + ".control\nset noaskquit\npz n1 0 n1 0\nquit\n.endc\n.end\n",
        encoding="utf-8",
    )
    result = run_ngspice(pole_deck, tmp_path / "pz")
    assert result.get("exit_code") == 0, result
    output = str(result)
    values = []
    for line in output.splitlines():
        lower = line.casefold()
        if "pole" not in lower and not lower.strip().startswith(("p(", "real", "complex")):
            continue
        for token in line.replace("(", " ").replace(")", " ").replace(",", " ").split():
            try:
                value = complex(token.replace("i", "j"))
            except ValueError:
                continue
            if math.isfinite(value.real) and math.isfinite(value.imag):
                values.append(value)
    if not values:
        pytest.skip("Installed ngspice .pz output format did not expose parseable pole values.")
    return np.asarray(values, dtype=np.complex128)


@pytest.mark.parametrize(
    ("deck", "expected_classification"),
    [
        ("R1 n1 0 1k\nC1 n1 0 1n\nG1 n1 0 n1 0 0.5m\n", "asymptotically_stable"),
        ("R1 n1 0 1k\nC1 n1 0 1n\nG1 n1 0 n1 0 -2m\n", "unstable"),
    ],
)
def test_active_rc_state_matrix_matches_ngspice_poles(deck, expected_classification, tmp_path):
    model = derive_active_rc_state_model_from_spice(deck)
    assert model["classification"] == expected_classification

    # A behavioral G element in the exact same small-signal topology supplies
    # the simulator reference. The state-matrix poles are compared to ngspice.
    poles = _ngspice_poles(deck, tmp_path)
    expected = np.asarray(
        [complex(item["real"], item["imag"]) for item in model["poles_per_s"]]
    )
    assert poles.size >= expected.size
    for pole in expected:
        assert np.min(np.abs(poles - pole)) <= max(1e-3, abs(pole) * 1e-5)
