"""Integration coverage for the multi-vector PCB/SPICE accuracy sweep."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_pcb_copper_accuracy_sweep_checks_multiple_input_vectors(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "examples" / "pcb_copper_prototype" / "run_accuracy_sweep.py"
    output = tmp_path / "accuracy"
    subprocess.run(
        [sys.executable, str(script), "--output", str(output)],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
        timeout=600,
    )

    report = json.loads((output / "accuracy_sweep.json").read_text(encoding="utf-8"))
    assert report["schema"] == "n2s.pcb-copper-accuracy-sweep/v1"
    assert report["matrix_shape"] == [4, 4]
    assert report["vector_count"] == 5
    assert set(report["vectors"]) == {
        "basis_0", "basis_1", "basis_2", "basis_3", "mixed_signed"
    }

    for vector_case in report["vectors"].values():
        vector = np.asarray(vector_case["input"], dtype=np.float64)
        reference = np.asarray(vector_case["quantized_python_output"], dtype=np.float64)
        assert reference.shape == (4,)
        np.testing.assert_allclose(
            reference,
            np.asarray(report["vectors"][next(
                key for key, value in report["vectors"].items()
                if value is vector_case
            )]["quantized_python_output"]),
        )
        assert vector_case["ideal_matrix_check"]["passed"]
        assert vector_case["ideal_matrix_check"]["max_absolute_error"] < 1e-5
        for case_name in (
            "ideal_matrix",
            "standalone_finite_gain_frontend",
            "distributed_copper_bus",
            "distributed_copper_with_frontend",
        ):
            metrics = vector_case["comparisons"][case_name]
            for field in (
                "max_absolute_error", "mean_absolute_error", "rmse",
                "max_relative_error",
            ):
                assert np.isfinite(metrics[field])
            assert len(metrics["actual"]) == 4

    for case_name, aggregate in report["aggregate_errors"].items():
        assert aggregate["sample_count"] == 5
        assert np.isfinite(aggregate["worst_max_absolute_error"])
        assert np.isfinite(aggregate["worst_rmse"])
        assert np.isfinite(aggregate["worst_max_relative_error"])
