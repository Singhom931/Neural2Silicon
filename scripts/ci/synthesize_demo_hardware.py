"""Generate, compile, and validate the deterministic CI hardware demo."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np


def run(*command: str) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def read_json(path: Path) -> dict:
    if not path.is_file() or path.stat().st_size == 0:
        raise AssertionError(f"Expected non-empty JSON artifact: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise AssertionError(f"Expected JSON object in {path}")
    return payload


def main() -> None:
    root = Path("artifacts")
    root.mkdir(parents=True, exist_ok=True)
    run("n2s", "demo", "--output", str(root / "demo"))

    calibration_path = root / "calibration.npy"
    calibration = np.random.default_rng(7).normal(size=(512, 8)).astype(np.float32)
    np.save(calibration_path, calibration, allow_pickle=False)

    run(
        "n2s", "verilog-ir",
        str(root / "demo" / "model.json"),
        str(calibration_path),
        "--module", "n2s_demo",
        "--output", str(root / "verilog"),
    )
    run(
        "n2s", "synthesize-verilog",
        str(root / "verilog" / "model.sv"),
        "--module", "n2s_demo",
        "--output", str(root / "synthesis"),
    )

    demo_validation = read_json(root / "demo" / "validation.json")
    assert demo_validation.get("passed") is True, demo_validation

    fixedpoint_report = read_json(root / "verilog" / "fixedpoint_report.json")
    verilog_report = read_json(root / "verilog" / "verilog_report.json")
    assert verilog_report.get("module") == "n2s_demo", verilog_report
    assert verilog_report.get("language") == "SystemVerilog", verilog_report
    assert verilog_report.get("simulated") is False, verilog_report
    assert verilog_report.get("synthesized") is False, verilog_report

    synthesis_report = read_json(root / "synthesis" / "synthesis_report.json")
    netlist_json = read_json(root / "synthesis" / "synthesized_netlist.json")
    netlist_verilog = root / "synthesis" / "synthesized_netlist.v"
    assert synthesis_report.get("top_module") == "n2s_demo", synthesis_report
    assert synthesis_report.get("generic_cell_count", 0) > 0, synthesis_report
    assert synthesis_report.get("technology_mapped") is False, synthesis_report
    assert synthesis_report.get("physical_layout_generated") is False, synthesis_report
    assert "n2s_demo" in netlist_json.get("modules", {}), netlist_json.keys()
    assert netlist_verilog.is_file() and netlist_verilog.stat().st_size > 0

    print("Demo numerical validation: passed")
    print("Fixed-point report: validated")
    print("Generic Yosys cells:", synthesis_report["generic_cell_count"])
    print("Technology mapping: not performed (generic synthesis only)")
    print("Physical layout: not generated")


if __name__ == "__main__":
    main()
