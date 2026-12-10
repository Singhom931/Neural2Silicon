"""Yosys synthesis integration for generated Neural2Silicon RTL."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any


def synthesize_verilog(
    verilog_path: str | Path,
    output_dir: str | Path,
    *,
    module_name: str = "n2s_model",
) -> dict[str, Any]:
    """Synthesize SystemVerilog into a generic gate-level netlist with Yosys.

    The result is technology-independent. It is not mapped to a foundry cell
    library and does not constitute physical design or an ASIC area estimate.
    """
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", module_name):
        raise ValueError("module_name must be a valid Verilog identifier.")

    executable = shutil.which("yosys")
    if executable is None:
        raise RuntimeError("Yosys was not found. Install Yosys and make the yosys executable available on PATH.")

    source = Path(verilog_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"SystemVerilog source does not exist: {source}")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    netlist_json = destination / "synthesized_netlist.json"
    netlist_verilog = destination / "synthesized_netlist.v"
    log_path = destination / "yosys.log"

    def quote_path(path: Path) -> str:
        return '"' + str(path).replace("\\", "\\\\").replace('"', '\\"') + '"'

    script = "; ".join([
        f"read_verilog -sv {quote_path(source)}",
        f"hierarchy -check -top {module_name}",
        f"synth -top {module_name}",
        "check -assert",
        f"write_json {quote_path(netlist_json.resolve())}",
        f"write_verilog -noattr {quote_path(netlist_verilog.resolve())}",
        "stat",
    ])
    run = subprocess.run(
        [executable, "-p", script],
        capture_output=True,
        text=True,
        check=False,
    )
    log_path.write_text(
        run.stdout + ("\nSTDERR:\n" + run.stderr if run.stderr else ""),
        encoding="utf-8",
    )
    if run.returncode != 0:
        tail = (run.stdout + "\n" + run.stderr)[-5000:]
        raise RuntimeError(f"Yosys synthesis failed (exit {run.returncode}). See {log_path}.\n{tail}")
    if not netlist_json.is_file():
        raise RuntimeError("Yosys completed without producing the requested JSON netlist.")

    payload = json.loads(netlist_json.read_text(encoding="utf-8"))
    modules = payload.get("modules", {})
    if module_name not in modules:
        raise RuntimeError(f"Yosys output does not contain top module {module_name!r}.")
    top = modules[module_name]
    cell_counts = Counter(
        str(cell.get("type", "unknown")) for cell in top.get("cells", {}).values()
    )
    total_cells = int(sum(cell_counts.values()))
    if total_cells <= 0:
        raise RuntimeError("Yosys produced an empty top-level cell netlist.")

    version = subprocess.run(
        [executable, "-V"], capture_output=True, text=True, check=False
    )
    report = {
        "schema": "n2s.yosys-synthesis-report/v1",
        "tool": "Yosys",
        "tool_version": (version.stdout or version.stderr).strip(),
        "top_module": module_name,
        "source": str(source),
        "netlist_json": str(netlist_json.resolve()),
        "netlist_verilog": str(netlist_verilog.resolve()),
        "log": str(log_path.resolve()),
        "flow": "Yosys synth; generic technology-independent mapping",
        "generic_cell_count": total_cells,
        "generic_cell_counts_by_type": dict(sorted(cell_counts.items())),
        "netname_count": len(top.get("netnames", {})),
        "port_count": len(top.get("ports", {})),
        "technology_mapped": False,
        "standard_cell_library": None,
        "physical_layout_generated": False,
        "limitations": [
            "Cell counts are generic Yosys synthesis statistics, not a foundry-specific area estimate.",
            "No standard-cell library or process design kit was supplied.",
            "No floorplanning, placement, clock-tree synthesis, routing or GDSII generation was performed.",
        ],
    }
    report_path = destination / "synthesis_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
