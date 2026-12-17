"""Bounded ideal-matrix ngspice validation at 16x16 scale.

This intentionally validates the ideal fixed-weight matrix only. The
distributed-bus and finite-gain 16x16 cases remain separate scaling work.
"""
import json
import shutil
import subprocess
import sys

import pytest


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_sixteen_by_sixteen_ideal_matrix_runs_and_matches_quantized_reference(tmp_path):
    script = r"""
import json
import sys
from pathlib import Path

import numpy as np
from n2s.backend.pcb_copper import encode_fixed_weight_matrix, generate_matrix_spice_deck
from n2s.backend.spice import run_ngspice

seed = np.asarray([
    [1.0, -0.5, 0.25, 0.0],
    [-0.25, 0.75, 0.0, -1.0],
    [0.5, 0.125, -0.75, 0.25],
    [0.0, -0.5, 1.0, -0.25],
], dtype=np.float64)
weights = np.resize(seed, (16, 16))
vector = np.resize(np.asarray([1.0, -0.5, 0.25, 0.0], dtype=np.float64), 16)
output = Path(sys.argv[1])
output.mkdir(parents=True, exist_ok=True)
design = encode_fixed_weight_matrix(weights)
deck, electrical = generate_matrix_spice_deck(design, vector)
(output / "matrix.spice").write_text(deck, encoding="utf-8")
design["electrical_reference"] = electrical
simulation = run_ngspice(output / "matrix.spice", output / "ideal_simulation")
if not simulation.get("all_output_voltages_parsed"):
    raise RuntimeError("ngspice did not parse every 16x16 ideal-matrix output.")
nodes = simulation["output_nodes"]
actual = np.asarray([simulation["output_voltages"][node] for node in nodes], dtype=np.float64)
expected = np.asarray(
    design["electrical_reference"]["expected_output_volts_from_quantized_geometry"],
    dtype=np.float64,
)
if actual.shape != (16,) or expected.shape != (16,):
    raise AssertionError(f"Expected 16 output channels, got actual={actual.shape}, expected={expected.shape}.")
if not np.all(np.isfinite(actual)):
    raise AssertionError("The 16x16 ideal-matrix simulation returned non-finite voltages.")
np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
print(json.dumps({
    "matrix_shape": design["matrix_shape"],
    "weight_count": design["weight_count"],
    "output_count": len(nodes),
    "max_absolute_error_volts": float(np.max(np.abs(actual - expected))),
    "simulation_exit_code": simulation["exit_code"],
}))
"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", script, str(tmp_path / "generated")],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("16x16 ideal-matrix ngspice simulation exceeded the 300-second budget.")

    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["matrix_shape"] == [16, 16]
    assert report["weight_count"] == 256
    assert report["output_count"] == 16
    assert report["simulation_exit_code"] == 0
    assert report["max_absolute_error_volts"] <= 1e-8 + 1e-5 * 1e-3
