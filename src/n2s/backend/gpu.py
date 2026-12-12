"""Optional CULS GPU-assisted AIG optimization backend.

This adapter is deliberately separate from the stable CPU/Yosys scheduler. It
accepts a Yosys-exported AIG, runs CULS' GPU resyn2 flow, and records enough
metadata to benchmark it. It never silently replaces the CPU synthesis path.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any


def find_culs(executable: str | None = None) -> str | None:
    """Resolve an explicitly supplied CULS executable or gpuls on PATH."""
    candidate = executable or "gpuls"
    resolved = shutil.which(candidate)
    if resolved:
        return resolved
    path = Path(candidate).expanduser()
    return str(path.resolve()) if path.is_file() else None


def optimize_aig_with_culs(
    input_aig: str | Path,
    output_aig: str | Path,
    *,
    executable: str | None = None,
    timeout_seconds: float | None = None,
) -> dict[str, Any]:
    """Run CULS GPU AIG resyn2 on an existing AIGER file.

    The caller is responsible for exporting a combinational AIG from Yosys and
    for formal equivalence checking before adopting the optimized artifact.
    """
    source = Path(input_aig).expanduser().resolve()
    destination = Path(output_aig).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Input AIG does not exist: {source}")
    if source == destination:
        raise ValueError("Input and output AIG paths must be different.")
    binary = find_culs(executable)
    if binary is None:
        raise FileNotFoundError(
            "CULS gpuls was not found. Build CULS or pass --culs-executable "
            "with the full path to gpuls."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    # CULS accepts an ABC-style command script. Quote paths so directories
    # containing spaces are passed as one command argument.
    script = f'read "{source.as_posix()}"; resyn2; write "{destination.as_posix()}"'
    started = time.perf_counter()
    completed = subprocess.run(
        [binary, "-c", script],
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        raise RuntimeError(
            "CULS failed with exit code "
            f"{completed.returncode}:\n{completed.stdout[-4000:]}\n{completed.stderr[-4000:]}"
        )
    if not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError("CULS exited successfully but did not produce a non-empty AIG.")
    report = {
        "schema": "n2s.gpu-aig-optimization/v1",
        "backend": "CULS",
        "operation": "resyn2",
        "input_aig": str(source),
        "output_aig": str(destination),
        "input_bytes": source.stat().st_size,
        "output_bytes": destination.stat().st_size,
        "elapsed_seconds": elapsed,
        "return_code": completed.returncode,
        "equivalence_checked": False,
        "limitations": [
            "This is an experimental AIG optimization stage, not a complete technology-mapped synthesis flow.",
            "Formal equivalence must be checked before using the optimized AIG as a replacement.",
            "CULS requires a compatible CUDA toolkit, compiler, driver and supported GPU.",
        ],
        "stdout_tail": completed.stdout[-4000:],
        "stderr_tail": completed.stderr[-4000:],
    }
    report_path = destination.with_suffix(destination.suffix + ".n2s-report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["report_path"] = str(report_path)
    return report
