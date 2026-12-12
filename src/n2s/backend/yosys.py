"""Checkpointed, observable Yosys synthesis integration for Neural2Silicon."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import hashlib
import json
import os
import shutil
import sys
import subprocess
import time
from pathlib import Path
from typing import Any


_PHASES = ("begin", "coarse", "fine", "finalize")
_PHASE_LABELS = {
    "begin": "Import RTL + hierarchy",
    "coarse": "Coarse synthesis",
    "fine": "Fine mapping + ABC",
    "finalize": "Checks + netlist export",
}


def _quote_yosys_path(path: Path) -> str:
    # Yosys command strings and RTLIL source attributes do not reliably round-trip
    # Windows backslash paths across separate processes. Forward slashes are
    # accepted by Windows and keep the serialized RTLIL strings unambiguous.
    return '"' + path.resolve().as_posix().replace('"', '\\"') + '"'


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _set_process_affinity(pid: int, cpu_cores: int | None) -> bool:
    """Best-effort CPU affinity restriction; returns whether it was applied."""
    if cpu_cores is None:
        return False
    if os.name == "nt":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle_type = wintypes.HANDLE
        dword = wintypes.DWORD
        size_type = ctypes.c_size_t
        kernel32.OpenProcess.argtypes = [dword, wintypes.BOOL, dword]
        kernel32.OpenProcess.restype = handle_type
        kernel32.GetProcessAffinityMask.argtypes = [
            handle_type, ctypes.POINTER(size_type), ctypes.POINTER(size_type)
        ]
        kernel32.GetProcessAffinityMask.restype = wintypes.BOOL
        kernel32.SetProcessAffinityMask.argtypes = [handle_type, size_type]
        kernel32.SetProcessAffinityMask.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [handle_type]
        kernel32.CloseHandle.restype = wintypes.BOOL

        handle = kernel32.OpenProcess(0x0200 | 0x0400, False, pid)
        if not handle:
            return False
        try:
            process_mask = size_type()
            system_mask = size_type()
            if not kernel32.GetProcessAffinityMask(
                handle, ctypes.byref(process_mask), ctypes.byref(system_mask)
            ):
                return False
            available = int(process_mask.value)
            selected = 0
            selected_count = 0
            for bit in range(available.bit_length()):
                mask = 1 << bit
                if available & mask:
                    selected |= mask
                    selected_count += 1
                    if selected_count >= cpu_cores:
                        break
            return bool(selected and kernel32.SetProcessAffinityMask(handle, selected))
        finally:
            kernel32.CloseHandle(handle)

    if hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
        try:
            available_cpus = sorted(os.sched_getaffinity(pid))
            os.sched_setaffinity(pid, set(available_cpus[:cpu_cores]))
            return True
        except OSError:
            return False
    return False


def _creation_flags(priority: str) -> int:
    if os.name != "nt":
        return 0
    return {
        "normal": 0,
        "below-normal": 0x00004000,
        "low": 0x00000040,
    }[priority]


def _run_stage(
    executable: str,
    stage: str,
    script: str,
    log_path: Path,
    *,
    phase_index: int,
    priority: str,
    cpu_cores: int | None,
) -> tuple[float, bool]:
    """Run one restartable Yosys phase while displaying live log activity."""
    if log_path.exists():
        log_path.unlink()
    command = [executable, "-Q", "-l", str(log_path), "-p", script]
    started = time.monotonic()
    process = subprocess.Popen(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        creationflags=_creation_flags(priority),
    )
    affinity_applied = _set_process_affinity(process.pid, cpu_cores)
    if cpu_cores is not None and not affinity_applied:
        print(
            f"Warning: could not apply the requested {cpu_cores}-core CPU affinity "
            f"limit to the Yosys process (PID {process.pid}).",
            flush=True,
        )
    offset = 0
    latest = "Starting Yosys..."
    spinner = "|/-\\"
    tick = 0
    completed = False
    interactive = sys.stdout.isatty()
    terminal_width = max(40, shutil.get_terminal_size(fallback=(100, 20)).columns)
    last_plain_status = 0.0

    try:
        while process.poll() is None:
            try:
                with log_path.open("r", encoding="utf-8", errors="replace") as handle:
                    handle.seek(offset)
                    new_text = handle.read()
                    offset = handle.tell()
                for line in new_text.splitlines():
                    stripped = line.strip()
                    if stripped and not stripped.startswith("Yosys "):
                        latest = stripped
            except FileNotFoundError:
                pass

            elapsed = time.monotonic() - started
            bar = "#" * phase_index + "-" * (len(_PHASES) - phase_index)
            prefix = (
                f"N2S Yosys [{bar}] {phase_index}/{len(_PHASES)} "
                f"{_PHASE_LABELS[stage]} {spinner[tick % len(spinner)]} "
                f"{elapsed:,.0f}s | "
            )
            available = max(0, terminal_width - len(prefix) - 1)
            line = prefix + latest[-available:] if available else prefix[:terminal_width - 1]

            if interactive:
                # Keep the whole status inside the terminal width. A wrapped
                # line defeats carriage-return updates and looks like log spam.
                print("\r" + line[:terminal_width - 1].ljust(terminal_width - 1),
                      end="", flush=True)
            elif elapsed - last_plain_status >= 15:
                # No cursor is available when stdout is redirected; emit a
                # heartbeat every 15 seconds instead of half-second spam.
                print(line, flush=True)
                last_plain_status = elapsed

            tick += 1
            time.sleep(0.5)

        return_code = process.wait()
        elapsed = time.monotonic() - started
        if return_code == 0:
            completed = True
            final_line = (
                f"N2S Yosys [{'#' * phase_index}{'-' * (len(_PHASES) - phase_index)}] "
                f"{phase_index}/{len(_PHASES)} {_PHASE_LABELS[stage]} "
                f"completed in {elapsed:,.1f}s."
            )
            if interactive:
                print("\r" + final_line[:terminal_width - 1].ljust(terminal_width - 1))
            else:
                print(final_line, flush=True)
            return elapsed, affinity_applied

        tail = ""
        if log_path.is_file():
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-5000:]
        raise RuntimeError(
            f"Yosys {stage} phase failed (exit {return_code}). "
            f"Last completed checkpoint is preserved. Log: {log_path}\n{tail}"
        )
    except KeyboardInterrupt:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        print(
            f"\nInterrupted during {stage}. The checkpoint from the previous "
            "completed phase is preserved."
        )
        raise
    finally:
        if not completed and process.poll() is None:
            process.kill()
            process.wait()


def _extract_stats_payload(text: str) -> dict[str, Any]:
    """Find the JSON object emitted by Yosys stat -json in a mixed log stream."""
    decoder = json.JSONDecoder()
    index = text.rfind("{")
    while index >= 0:
        try:
            payload, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            index = text.rfind("{", 0, index)
            continue
        if isinstance(payload, dict) and isinstance(payload.get("modules"), dict):
            return payload
        index = text.rfind("{", 0, index)
    raise RuntimeError("Could not find a Yosys stat -json payload in the synthesis log.")


def _read_yosys_stats(path: Path, module_name: str) -> tuple[int, dict[str, int]]:
    raw_text = path.read_text(encoding="utf-8", errors="replace")
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError:
        payload = _extract_stats_payload(raw_text)
    modules = payload.get("modules", {})
    module_stats = next(
        (value for name, value in modules.items() if name.lstrip("\\") == module_name),
        None,
    )
    if module_stats is None:
        raise RuntimeError(
            f"Yosys stat JSON did not contain top module {module_name!r}: {path}"
        )
    raw_counts = module_stats.get("num_cells_by_type", {})
    counts = {str(key): int(value) for key, value in raw_counts.items()}
    total = int(module_stats.get("num_cells", sum(counts.values())))
    return total, dict(sorted(counts.items()))


def synthesize_verilog(
    verilog_path: str | Path,
    output_dir: str | Path,
    *,
    module_name: str = "n2s_model",
    resume: bool = True,
    priority: str = "normal",
    cpu_cores: int | None = None,
) -> dict[str, Any]:
    """Synthesize SystemVerilog into a generic gate-level netlist.

    Each major Yosys phase runs in its own process. A completed phase is saved
    as a replayable RTLIL checkpoint, allowing the next invocation to resume
    after the last completed phase. The progress display reports phase-level
    progress, not a fabricated percentage estimate within a Yosys pass.
    """
    import re

    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", module_name):
        raise ValueError("module_name must be a valid Verilog identifier.")
    if priority not in {"normal", "below-normal", "low"}:
        raise ValueError("priority must be one of: normal, below-normal, low.")
    if cpu_cores is not None and cpu_cores < 1:
        raise ValueError("cpu_cores must be at least 1.")

    executable = shutil.which("yosys")
    if executable is None:
        raise RuntimeError(
            "Yosys was not found. Install Yosys and make the yosys executable available on PATH."
        )

    source = Path(verilog_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"SystemVerilog source does not exist: {source}")

    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = destination / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "latest.il"
    checkpoint_temp = checkpoint_dir / "latest.il.tmp"
    state_path = checkpoint_dir / "state.json"
    combined_log = destination / "yosys.log"
    netlist_json = destination / "synthesized_netlist.json"
    netlist_verilog = destination / "synthesized_netlist.v"
    stats_json = destination / "yosys_stats.json"

    version_run = subprocess.run(
        [executable, "-V"], capture_output=True, text=True, check=False
    )
    tool_version = (version_run.stdout or version_run.stderr).strip()
    if version_run.returncode != 0:
        raise RuntimeError(f"Could not query Yosys version: {tool_version}")

    source_hash = _sha256(source)
    state: dict[str, Any] = {}
    if resume and state_path.is_file() and checkpoint_path.is_file():
        try:
            candidate = json.loads(state_path.read_text(encoding="utf-8"))
            compatible = (
                candidate.get("schema") == "n2s.yosys-checkpoint/v1"
                and candidate.get("source_sha256") == source_hash
                and candidate.get("module_name") == module_name
                and candidate.get("yosys_version") == tool_version
                and candidate.get("next_stage") in (*_PHASES, "complete")
            )
            if compatible:
                state = candidate
        except (OSError, json.JSONDecodeError):
            state = {}

    if state:
        start_stage = str(state["next_stage"])
        resumed_from = start_stage
    else:
        start_stage = "begin"
        resumed_from = "fresh"

    if start_stage == "complete" and not all(
        path.is_file() for path in (netlist_json, netlist_verilog, stats_json)
    ):
        start_stage = "finalize"

    manifest = {
        "schema": "n2s.yosys-checkpoint/v1",
        "source": str(source),
        "source_sha256": source_hash,
        "module_name": module_name,
        "yosys_version": tool_version,
        "checkpoint_file": str(checkpoint_path),
        "next_stage": start_stage,
        "last_completed_stage": state.get("last_completed_stage"),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    _write_json_atomic(state_path, manifest)
    combined_log.write_text(
        f"Neural2Silicon checkpointed Yosys synthesis\n"
        f"Source: {source}\nTop: {module_name}\nYosys: {tool_version}\n"
        f"Resume: {resumed_from}\nPriority: {priority}\nCPU cores: {cpu_cores or 'all'}\n",
        encoding="utf-8",
    )

    q = _quote_yosys_path
    phase_scripts = {
        "begin": (
            f"read_verilog -sv {q(source)}; "
            f"hierarchy -check -top {module_name}; "
            f"write_rtlil {q(checkpoint_temp)}"
        ),
        "coarse": (
            f"read_rtlil {q(checkpoint_path)}; "
            f"synth -top {module_name} -run coarse:fine; "
            f"write_rtlil {q(checkpoint_temp)}"
        ),
        "fine": (
            f"read_rtlil {q(checkpoint_path)}; "
            f"synth -top {module_name} -run fine:check; "
            f"write_rtlil {q(checkpoint_temp)}"
        ),
        "finalize": (
            f"read_rtlil {q(checkpoint_path)}; "
            f"hierarchy -check -top {module_name}; "
            "check -assert; "
            f"write_json {q(netlist_json)}; "
            f"write_verilog -noattr {q(netlist_verilog)}; "
            f"stat -json -top {module_name}"
        ),
    }

    phase_durations: dict[str, float] = {}
    phase_affinity: dict[str, bool] = {}
    phase_indexes = {name: index + 1 for index, name in enumerate(_PHASES)}
    start_index = _PHASES.index(start_stage) if start_stage in _PHASES else len(_PHASES)

    for stage in _PHASES[start_index:]:
        manifest["next_stage"] = stage
        manifest["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        _write_json_atomic(state_path, manifest)
        if checkpoint_temp.exists():
            checkpoint_temp.unlink()

        stage_log = destination / f"yosys_{stage}.log"
        try:
            duration, affinity_applied = _run_stage(
                executable,
                stage,
                phase_scripts[stage],
                stage_log,
                phase_index=phase_indexes[stage],
                priority=priority,
                cpu_cores=cpu_cores,
            )
        except KeyboardInterrupt:
            with combined_log.open("a", encoding="utf-8") as output:
                output.write(f"\nInterrupted during phase: {stage}\n")
                if stage_log.is_file():
                    output.write(stage_log.read_text(encoding="utf-8", errors="replace"))
            raise
        except Exception:
            with combined_log.open("a", encoding="utf-8") as output:
                output.write(f"\nFAILED phase: {stage}\n")
                if stage_log.is_file():
                    output.write(stage_log.read_text(encoding="utf-8", errors="replace"))
            raise

        phase_durations[stage] = duration
        phase_affinity[stage] = affinity_applied
        with combined_log.open("a", encoding="utf-8") as output:
            output.write(f"\n===== {stage.upper()} ({duration:.2f}s) =====\n")
            if stage_log.is_file():
                output.write(stage_log.read_text(encoding="utf-8", errors="replace"))

        if stage != "finalize":
            if not checkpoint_temp.is_file():
                raise RuntimeError(
                    f"Yosys {stage} phase completed without writing its checkpoint: "
                    f"{checkpoint_temp}"
                )
            os.replace(checkpoint_temp, checkpoint_path)
            manifest["last_completed_stage"] = stage
            manifest["next_stage"] = _PHASES[phase_indexes[stage]] if stage != "fine" else "finalize"
            manifest["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            _write_json_atomic(state_path, manifest)

    if not netlist_json.is_file() or not netlist_verilog.is_file():
        raise RuntimeError(
            "Yosys completed without producing both the JSON and Verilog netlists. "
            f"See {combined_log}."
        )

    finalize_log = destination / "yosys_finalize.log"
    total_cells, cell_counts = _read_yosys_stats(finalize_log, module_name)
    stats_json.write_text(
        json.dumps(
            {"modules": {module_name: {
                "num_cells": total_cells,
                "num_cells_by_type": cell_counts,
            }}},
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    if total_cells <= 0:
        raise RuntimeError("Yosys produced an empty top-level cell netlist.")

    manifest["next_stage"] = "complete"
    manifest["last_completed_stage"] = "finalize"
    manifest["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json_atomic(state_path, manifest)

    report = {
        "schema": "n2s.yosys-synthesis-report/v2",
        "tool": "Yosys",
        "tool_version": tool_version,
        "top_module": module_name,
        "source": str(source),
        "netlist_json": str(netlist_json),
        "netlist_verilog": str(netlist_verilog),
        "log": str(combined_log),
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_state": str(state_path),
        "resumed_from": resumed_from,
        "phase_durations_seconds": phase_durations,
        "phase_affinity_applied": phase_affinity,
        "process_priority": priority,
        "cpu_cores_limit": cpu_cores,
        "flow": "Yosys synth; generic technology-independent mapping",
        "generic_cell_count": total_cells,
        "generic_cell_counts_by_type": cell_counts,
        "technology_mapped": False,
        "standard_cell_library": None,
        "physical_layout_generated": False,
        "limitations": [
            "Cell counts are generic Yosys synthesis statistics, not a foundry-specific area estimate.",
            "No standard-cell library or process design kit was supplied.",
            "No floorplanning, placement, clock-tree synthesis, routing or GDSII generation was performed.",
            "CPU affinity and process priority reduce contention but do not impose a RAM limit.",
            "Checkpoints are saved after completed phases, not inside an individual Yosys pass.",
        ],
    }
    report_path = destination / "synthesis_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
