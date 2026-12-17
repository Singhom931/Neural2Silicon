import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_user_vendor_tia_example_runs_and_writes_summary(tmp_path):
    root = Path(__file__).resolve().parents[1]
    example = root / "examples" / "pcb_copper_prototype" / "run_vendor_tia.py"
    weights = np.asarray([
        [1.0, -0.5, 0.25, 0.0],
        [-0.25, 0.75, 0.0, -1.0],
        [0.5, 0.125, -0.75, 0.25],
        [0.0, -0.5, 1.0, -0.25],
    ])
    inputs = np.asarray([0.5, -0.25, 0.75, 1.0])
    weights_path = tmp_path / "weights.npy"
    input_path = tmp_path / "input.npy"
    model_path = tmp_path / "synthetic_opamp.lib"
    output = tmp_path / "run"
    np.save(weights_path, weights)
    np.save(input_path, inputs)
    model_path.write_text(
        ".subckt TESTAMP inp inn vplus vminus out\n"
        "E1 out 0 inp inn 1e5\n"
        ".ends TESTAMP\n",
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            sys.executable, str(example),
            "--weights", str(weights_path),
            "--input", str(input_path),
            "--model", str(model_path),
            "--subcircuit", "TESTAMP",
            "--output", str(output),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + "\n" + completed.stderr
    report = json.loads((output / "simulation_summary.json").read_text(encoding="utf-8"))
    assert report["simulation_performed"] is True
    assert report["validation"]["all_operating_points_parsed"] is True
    assert len(report["operating_point_volts"]) == 4
    assert len(report["artifacts"]["ac"]) == 4
    assert len(report["artifacts"]["transient"]) == 4
    assert "no loop-gain" in report["qualification"].lower()


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_synthetic_vendor_tia_demo_is_self_contained(tmp_path):
    root = Path(__file__).resolve().parents[1]
    example = root / "examples" / "pcb_copper_prototype" / "run_synthetic_vendor_tia_demo.py"
    output = tmp_path / "synthetic-demo"
    completed = subprocess.run(
        [sys.executable, str(example), "--output", str(output)],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + "\\n" + completed.stderr
    report_path = output / "simulation" / "simulation_summary.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["simulation_performed"] is True
    assert report["model"]["subcircuit"] == "TESTAMP"
    assert "no loop-gain" in report["qualification"].lower()
