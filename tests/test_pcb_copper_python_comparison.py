import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_pcb_copper_demo_compares_spice_outputs_with_python_reference(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "examples" / "pcb_copper_prototype" / "run_demo.py"
    subprocess.run(
        [sys.executable, str(script), "--output", str(tmp_path / "demo")],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    )

    summary_path = tmp_path / "demo" / "demo_summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["schema"] == "n2s.pcb-copper-demo-summary/v2"

    weights = np.asarray(summary["python_reference"]["target_weights"])
    inputs = np.asarray(summary["input_vector"])
    np.testing.assert_allclose(
        summary["python_reference"]["output"], weights @ inputs
    )

    quantized_weights = np.asarray(
        summary["quantized_python_reference"][
            "weights_after_copper_length_quantization"
        ]
    )
    np.testing.assert_allclose(
        summary["quantized_python_reference"]["output"],
        quantized_weights @ inputs,
    )

    expected_cases = {
        "ideal_matrix",
        "standalone_finite_gain_frontend",
        "distributed_copper_bus",
        "distributed_copper_with_frontend",
    }
    assert set(summary["comparisons_to_python"]) == expected_cases
    assert set(summary["simulation_cases"]) == expected_cases
    for case_name in expected_cases:
        comparison = summary["comparisons_to_python"][case_name]
        for reference_name in (
            "vs_original_python_weights",
            "vs_quantized_python_weights",
        ):
            metrics = comparison[reference_name]
            assert np.isfinite(metrics["max_absolute_error"])
            assert np.isfinite(metrics["mean_absolute_error"])
            assert np.isfinite(metrics["rmse"])
            assert np.isfinite(metrics["max_relative_error"])
            assert len(metrics["spice_output_normalized_to_python_units"]) == 4

    ideal = summary["comparisons_to_python"]["ideal_matrix"]
    assert ideal["vs_quantized_python_weights"]["max_absolute_error"] < 1e-5
    assert (
        summary["python_to_spice_voltage_scale_volts_per_model_unit"] > 0
    )
