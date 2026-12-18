"""ngspice pole cross-checks for the active R/C/VCCS state extractor."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from n2s.backend.pcb_active_small_signal import derive_active_rc_state_model_from_spice


def _ngspice_poles(deck: str, tmp_path: Path) -> np.ndarray:
    if shutil.which("ngspice") is None:
        pytest.skip("ngspice is required for active small-signal pole cross-check")

    pole_deck = tmp_path / "active_reference_poles.cir"
    pole_deck.write_text(
        deck
        + "\n.control\nset noaskquit\n"
        + "pz n1 0 n1 0\n"
        + "quit\n.endc\n.end\n",
        encoding="utf-8",
    )
    completed = subprocess.run(
        ["ngspice", "-b", str(pole_deck)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, (
        f"ngspice pole analysis failed (exit {completed.returncode}):\n"
        f"{completed.stdout}\n{completed.stderr}"
    )
    output = completed.stdout + "\n" + completed.stderr

    # ngspice 45 reports poles under the " poles" heading as real/imaginary
    # pairs in its pz summary. Parse only numeric pairs from that section.
    import re

    lines = output.splitlines()
    pole_section = False
    values: list[complex] = []
    numeric = re.compile(
        r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
        r"\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
        r"(?:\s|$)"
    )
    for line in lines:
        if "pole" in line.casefold():
            pole_section = True
            continue
        if pole_section:
            match = numeric.match(line)
            if match:
                values.append(complex(float(match.group(1)), float(match.group(2))))
            elif values and not line.strip():
                break
    if not values:
        raise AssertionError(
            "ngspice completed .pz analysis but emitted no parseable pole rows. "
            f"Output was:\n{output}"
        )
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

    poles = _ngspice_poles(deck, tmp_path)
    expected = np.asarray(
        [complex(item["real"], item["imag"]) for item in model["poles_per_s"]]
    )
    assert poles.size == expected.size
    for pole in expected:
        assert np.min(np.abs(poles - pole)) <= max(1e-3, abs(pole) * 1e-5)
