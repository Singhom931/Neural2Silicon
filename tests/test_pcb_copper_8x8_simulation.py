"""Run an 8x8 copper matrix through geometry generation and ngspice models."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_eight_by_eight_copper_matrix_runs_all_spice_configurations(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    weights = np.resize(
        np.asarray(
            [
                [1.0, -0.5, 0.25, 0.0],
                [-0.25, 0.75, 0.0, -1.0],
                [0.5, 0.125, -0.75, 0.25],
                [0.0, -0.5, 1.0, -0.25],
            ],
            dtype=np.float64,
        ),
        (8, 8),
    )
    vector = np.asarray([1.0, -0.5, 0.25, 0.0, -1.0, 0.75, -0.25, 0.5])
    weights_path = tmp_path / "weights.npy"
    input_path = tmp_path / "input.npy"
    output = tmp_path / "generated"
    np.save(weights_path, weights)
    np.save(input_path, vector)

    subprocess.run(
        [
            sys.executable, "-m", "n2s.cli", "pcb-copper-prototype",
            str(weights_path), "--input", str(input_path),
            "--output", str(output), "--simulate",
        ],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
        timeout=600,
    )

    geometry = json.loads((output / "geometry_report.json").read_text(encoding="utf-8"))
    assert geometry["matrix_shape"] == [8, 8]
    assert geometry["weight_count"] == 64
    reference = np.asarray(
        geometry["electrical_reference"]["expected_output_volts_from_quantized_geometry"],
        dtype=np.float64,
    )
    assert reference.shape == (8,)

    reports = {
        "ideal_matrix": output / "ngspice_report.json",
        "standalone_finite_gain_frontend": output / "frontend_simulation_report.json",
        "distributed_copper_bus": output / "distributed_copper_simulation" / "simulation_report.json",
        "distributed_copper_with_frontend": (
            output / "distributed_copper_with_frontend_simulation" / "simulation_report.json"
        ),
    }
    for case_name, report_path in reports.items():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["exit_code"] == 0, case_name
        assert report["all_output_voltages_parsed"], case_name
        assert len(report["output_nodes"]) == 8, case_name
        actual = np.asarray(
            [report["output_voltages"][node] for node in report["output_nodes"]],
            dtype=np.float64,
        )
        assert actual.shape == (8,)
        assert np.all(np.isfinite(actual))

    ideal = json.loads(reports["ideal_matrix"].read_text(encoding="utf-8"))
    np.testing.assert_allclose(
        [ideal["output_voltages"][node] for node in ideal["output_nodes"]],
        reference,
        rtol=1e-5,
        atol=1e-8,
    )
