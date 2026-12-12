"""Experimental per-neuron parallel Yosys synthesis backend.

The generated design is partitioned at independent neuron/activation boundaries.
Each leaf module is synthesized in its own Yosys process; completed partitions
are checkpointed and the final netlist preserves hierarchy.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from n2s.backend.verilog import (
    _constant_product_expression,
    _csd_terms,
    _identifier,
    _literal,
    _validate_model,
)
from n2s.fixedpoint import FixedPointModel


def _requant_function(multiplier: int, exponent: int) -> list[str]:
    """Generate a constant-specialized Q31 requantizer using CSD shift/add logic."""
    terms: list[str] = []
    for sign, shift in _csd_terms(int(multiplier)):
        term = "extended_accumulator" if shift == 0 else f"(extended_accumulator <<< {shift})"
        terms.append(term if sign > 0 else f"-({term})")
    if not terms:
        terms.append("64'sd0")

    declarations: list[str] = []
    assignments: list[str] = []
    current = list(terms)
    level = 0
    while len(current) > 1:
        next_level: list[str] = []
        for pair_index in range(0, len(current), 2):
            if pair_index + 1 == len(current):
                next_level.append(current[pair_index])
                continue
            wire_name = f"requant_sum_l{level}_{pair_index // 2}"
            declarations.append(f"        logic signed [63:0] {wire_name};")
            assignments.append(
                f"            {wire_name} = {current[pair_index]} + {current[pair_index + 1]};"
            )
            next_level.append(wire_name)
        current = next_level
        level += 1

    lines = [
        "    function automatic logic signed [7:0] n2s_requantize_q31 (",
        "        input logic signed [31:0] accumulator",
        "    );",
        "        logic signed [63:0] extended_accumulator;",
        "        logic signed [63:0] product;",
        "        logic [63:0] magnitude, quotient, remainder_value, halfway;",
        "        logic signed [63:0] rounded_value;",
        "        integer shift_amount;",
        *declarations,
        "        begin",
        "            extended_accumulator = $signed({{32{accumulator[31]}}, accumulator});",
        *assignments,
        f"            product = {current[0]};",
        f"            shift_amount = 31 - ({int(exponent)});",
        "            magnitude = product[63] ? -product : product;",
        "            if (shift_amount > 0) begin",
        "                quotient = magnitude >> shift_amount;",
        "                remainder_value = magnitude - (quotient << shift_amount);",
        "                halfway = 64'd1 << (shift_amount - 1);",
        "                if ((remainder_value > halfway) ||",
        "                    ((remainder_value == halfway) && quotient[0]))",
        "                    quotient = quotient + 64'd1;",
        "            end else if (shift_amount < 0) begin",
        "                if (magnitude > (64'd127 >> (-shift_amount)))",
        "                    quotient = 64'd128;",
        "                else",
        "                    quotient = magnitude << (-shift_amount);",
        "            end else begin",
        "                quotient = magnitude;",
        "            end",
        "            rounded_value = product[63] ? -$signed(quotient) : $signed(quotient);",
        "            if (rounded_value > 64'sd127)",
        "                n2s_requantize_q31 = 8'sd127;",
        "            else if (rounded_value < -64'sd127)",
        "                n2s_requantize_q31 = -8'sd127;",
        "            else",
        "                n2s_requantize_q31 = rounded_value[7:0];",
        "        end",
        "    endfunction",
    ]
    return lines


def _balanced_accumulator_terms(
    terms: list[str], prefix: str, declarations: list[str]
) -> str:
    """Build a balanced 32-bit adder tree instead of a long left-associated chain."""
    if not terms:
        return "32'sd0"
    level = 0
    current = list(terms)
    while len(current) > 1:
        next_level: list[str] = []
        for pair_index in range(0, len(current), 2):
            if pair_index + 1 == len(current):
                next_level.append(current[pair_index])
                continue
            wire_name = f"{prefix}_sum_l{level}_{pair_index // 2}"
            declarations.append(f"    logic signed [31:0] {wire_name};")
            declarations.append(
                f"    assign {wire_name} = {current[pair_index]} + {current[pair_index + 1]};"
            )
            next_level.append(wire_name)
        current = next_level
        level += 1
    return current[0]


def _render_neuron(
    module_name: str, layer: Any, output_index: int, input_features: int
) -> str:
    multiplier = int(layer.requant_multipliers[output_index])
    exponent = int(layer.requant_shifts[output_index])
    lines = [
        f"module {module_name} (",
        f"    input  logic signed [{input_features * 8 - 1}:0] in_data,",
        "    output logic signed [7:0] out_data",
        ");",
        "",
        *_requant_function(multiplier, exponent),
        "",
    ]
    products: list[str] = []
    for input_index in range(input_features):
        feature = f"input_feature_{input_index}"
        product = f"product_{input_index}"
        weight = int(layer.weight.values[output_index][input_index])
        lines.extend([
            f"    logic signed [7:0] {feature};",
            f"    assign {feature} = $signed(in_data[{input_index * 8} +: 8]);",
            f"    logic signed [15:0] {product};",
            f"    assign {product} = {_constant_product_expression(feature, weight)};",
        ])
        products.append(product)

    accumulator = "accumulator"
    lines.append(f"    logic signed [31:0] {accumulator};")
    bias = int(layer.bias_int32[output_index]) if layer.bias_int32 is not None else 0
    terms = [
        _literal(32, bias),
        *[f"{{{{16{{{name}[15]}}}}, {name}}}" for name in products],
    ]
    tree_declarations: list[str] = []
    tree_root = _balanced_accumulator_terms(
        terms, f"l{output_index}", tree_declarations
    )
    lines.extend(tree_declarations)
    lines.append(f"    assign {accumulator} = {tree_root};")
    lines.append(
        f"    assign out_data = n2s_requantize_q31({accumulator});"
    )
    lines.extend(["endmodule", ""])
    return "\n".join(lines)


def _render_activation(module_name: str, layer: Any) -> str:
    multiplier = int(layer.requant_multipliers[0])
    exponent = int(layer.requant_shifts[0])
    lines = [
        f"module {module_name} (",
        "    input  logic signed [7:0] in_data,",
        "    output logic signed [7:0] out_data",
        ");",
        "",
        *_requant_function(multiplier, exponent),
        "",
        "    logic signed [7:0] pre_activation;",
    ]
    if layer.op_type == "ReLU":
        lines.append(
            "    assign pre_activation = (in_data < 8'sd0) ? 8'sd0 : in_data;"
        )
    else:
        lines.append("    assign pre_activation = in_data;")
    lines.append(
        "    assign out_data = n2s_requantize_q31("
        "{{24{pre_activation[7]}}, pre_activation});"
    )
    lines.extend(["endmodule", ""])
    return "\n".join(lines)


def generate_partitioned_verilog(
    model: FixedPointModel,
    output_dir: str | Path,
    *,
    module_name: str = "n2s_model",
    neurons_per_partition: int = 1,
) -> dict[str, Any]:
    """Emit grouped, independently synthesizable neuron cones.

    A group is a single Yosys task containing several neuron modules. This
    reduces process startup and filesystem overhead while retaining parallel
    work between groups. A value of one preserves the original partitioning.
    """
    if neurons_per_partition < 1:
        raise ValueError("neurons_per_partition must be at least one.")
    input_features, output_features = _validate_model(model)
    top = _identifier(module_name)
    destination = Path(output_dir).expanduser().resolve()
    partition_dir = destination / "partitions"
    partition_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, str]] = []

    clip_name = f"{top}_clip8"
    clip_path = partition_dir / f"{clip_name}.sv"
    clip_path.write_text(
        "\n".join([
            f"module {clip_name} (",
            "    input logic signed [7:0] in_data,",
            "    output logic signed [7:0] out_data",
            ");",
            "    assign out_data = (in_data == -8'sd128) ? -8'sd127 : in_data;",
            "endmodule", "",
        ]), encoding="utf-8",
    )
    records.append({"module": clip_name, "kind": "input_clip", "source": clip_path.name})

    top_lines = [
        f"module {top} (",
        f"    input  logic signed [{input_features * 8 - 1}:0] in_data,",
        f"    output logic signed [{output_features * 8 - 1}:0] out_data",
        ");", "",
        f"    wire signed [{input_features * 8 - 1}:0] input_bus;",
    ]
    for feature in range(input_features):
        top_lines.append(
            f"    {clip_name} clip_{feature} ("
            f".in_data($signed(in_data[{feature * 8} +: 8])), "
            f".out_data(input_bus[{feature * 8} +: 8]));"
        )

    previous_bus = "input_bus"
    previous_features = input_features
    for layer_index, layer in enumerate(model.layers):
        count = int(layer.weight.shape[0]) if layer.op_type == "Linear" else previous_features
        current_bus = f"layer_{layer_index}_bus"
        top_lines.append(f"    wire signed [{count * 8 - 1}:0] {current_bus};")

        if layer.op_type == "Linear":
            for group_index, first in enumerate(range(0, count, neurons_per_partition)):
                indices = list(range(first, min(count, first + neurons_per_partition)))
                group_name = f"{top}_l{layer_index}_g{group_index}"
                group_path = partition_dir / f"{group_name}.sv"
                source_parts: list[str] = []
                instances: list[str] = []
                for local_index, output_index in enumerate(indices):
                    neuron_name = f"{group_name}_n{output_index}"
                    source_parts.append(
                        _render_neuron(neuron_name, layer, output_index, previous_features)
                    )
                    instances.append(
                        f"    {neuron_name} neuron_{output_index} ("
                        f".in_data(in_data), "
                        f".out_data(out_data[{local_index * 8} +: 8]));"
                    )
                wrapper = [
                    f"module {group_name} (",
                    f"    input logic signed [{previous_features * 8 - 1}:0] in_data,",
                    f"    output logic signed [{len(indices) * 8 - 1}:0] out_data",
                    ");", *instances, "endmodule", "",
                ]
                group_path.write_text(
                    "\n".join(source_parts + wrapper), encoding="utf-8"
                )
                records.append({
                    "module": group_name, "kind": "neuron_group", "source": group_path.name,
                })
                top_lines.append(
                    f"    {group_name} group_{layer_index}_{group_index} ("
                    f".in_data({previous_bus}), "
                    f".out_data({current_bus}[{first * 8} +: {len(indices) * 8}]));"
                )
        else:
            activation_name = f"{top}_activation_{layer_index}"
            activation_source = _render_activation(activation_name, layer)
            group_name = f"{top}_activation_group_{layer_index}"
            group_path = partition_dir / f"{group_name}.sv"
            instances = [
                f"    {activation_name} activation_{feature} ("
                f".in_data($signed(in_data[{feature * 8} +: 8])), "
                f".out_data(out_data[{feature * 8} +: 8]));"
                for feature in range(count)
            ]
            wrapper = [
                f"module {group_name} (",
                f"    input logic signed [{count * 8 - 1}:0] in_data,",
                f"    output logic signed [{count * 8 - 1}:0] out_data",
                ");", *instances, "endmodule", "",
            ]
            group_path.write_text(
                activation_source + "\n" + "\n".join(wrapper), encoding="utf-8"
            )
            records.append({
                "module": group_name, "kind": "activation_group", "source": group_path.name,
            })
            top_lines.append(
                f"    {group_name} activation_group_{layer_index} ("
                f".in_data({previous_bus}), .out_data({current_bus}));"
            )
        previous_bus = current_bus
        previous_features = count
        top_lines.append("")

    top_lines.extend([f"    assign out_data = {previous_bus};", "endmodule", ""])
    top_path = destination / f"{top}.sv"
    top_path.write_text("\n".join(top_lines), encoding="utf-8")
    manifest = {
        "schema": "n2s.partitioned-rtl/v2",
        "top_module": top,
        "top_file": str(top_path),
        "partition_dir": str(partition_dir),
        "input_features": input_features,
        "output_features": output_features,
        "neurons_per_partition": neurons_per_partition,
        "partition_count": len(records),
        "partitions": records,
    }
    (destination / "partition_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest

def _extract_stats_payload(text: str) -> dict[str, Any]:
    """Extract the JSON object emitted by stat -json from Yosys console output."""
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
    raise RuntimeError("Yosys did not emit a parseable stat -json payload.")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    # Persist the directory entry where the platform supports directory fsync.
    if os.name != "nt":
        try:
            descriptor = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        except OSError:
            pass


def _quote_path(path: Path) -> str:
    return '"' + path.resolve().as_posix().replace('"', '\\"') + '"'


def _windows_safe_temp_path(path: Path) -> Path:
    """Return a temp path ABC can parse in its unquoted Windows script commands."""
    resolved = path.resolve()
    if os.name != "nt" or " " not in str(resolved):
        return resolved
    try:
        import ctypes

        buffer = ctypes.create_unicode_buffer(32768)
        length = ctypes.windll.kernel32.GetShortPathNameW(
            str(resolved), buffer, len(buffer)
        )
        if length and length < len(buffer) and " " not in buffer.value:
            return Path(buffer.value)
    except (AttributeError, OSError):
        pass

    # 8.3 aliases may be disabled on some Windows volumes. Fall back to a
    # process-unique directory directly under the system drive, avoiding the
    # common "C:\\Users\\Name With Spaces\\AppData..." temp path.
    system_drive = os.environ.get("SystemDrive", "C:")
    fallback = Path(system_drive + "\\\\") / "n2s-tmp" / (
        f"{os.getpid()}-{time.time_ns()}"
    )
    try:
        fallback.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(
            "Yosys/ABC requires a temporary directory without spaces on Windows. "
            "Set --scratch-dir to a writable path such as D:\\\\n2s-scratch."
        ) from exc
    return fallback


def _priority_flags(priority: str) -> int:
    if os.name != "nt":
        return 0
    return {
        "normal": 0,
        "below-normal": 0x00004000,
        "low": 0x00000040,
    }[priority]


def _read_tail(path: Path, limit: int = 8192) -> str:
    if not path.is_file():
        return ""
    with path.open("rb") as stream:
        stream.seek(0, os.SEEK_END)
        size = stream.tell()
        stream.seek(max(0, size - limit))
        return stream.read().decode("utf-8", errors="replace")

def _fit_progress_line(status: str, width: int) -> str:
    """Keep an interactive progress update on one physical terminal line."""
    usable_width = max(1, int(width) - 1)
    return status[:usable_width].ljust(usable_width)


def _run_partition(
    executable: str, record: dict[str, str], source_dir: Path, work_dir: Path,
    priority: str, environment: dict[str, str],
) -> dict[str, Any]:
    module = record["module"]
    source = source_dir / record["source"]
    mapped = work_dir / f"{module}.mapped.v"
    temporary = work_dir / f"{module}.mapped.tmp.v"
    log = work_dir / f"{module}.log"
    if temporary.exists():
        temporary.unlink()
    script = (
        f"read_verilog -sv {_quote_path(source)}; "
        # Flatten before logic optimization and ABC so shared expressions
        # across neurons in this group can be optimized together.
        f"synth -top {module} -flatten; "
        "opt_clean; "
        "check -assert; "
        f"write_verilog -noattr {_quote_path(temporary)}; "
        f"stat -json -top {module}"
    )
    started = time.monotonic()
    run = subprocess.run(
        [executable, "-Q", "-l", str(log), "-p", script],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        check=False,
        creationflags=_priority_flags(priority),
        env=environment,
    )
    elapsed = time.monotonic() - started
    if run.returncode != 0 or not temporary.is_file():
        tail = _read_tail(log, 5000)
        raise RuntimeError(
            f"Partition {module} failed (exit {run.returncode}). Log: {log}\n{tail}"
        )
    os.replace(temporary, mapped)
    # Yosys emits stat -json at the end of the log. Read only a bounded tail
    # rather than materializing potentially huge synthesis logs in Python.
    log_text = ""
    if log.exists():
        with log.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(max(0, size - 2 * 1024 * 1024))
            log_text = stream.read().decode("utf-8", errors="replace")
    stats_payload = _extract_stats_payload(log_text)
    module_stats = next(
        (value for name, value in stats_payload.get("modules", {}).items()
         if name.lstrip("\\") == module),
        {},
    )
    return {
        "module": module,
        "kind": record["kind"],
        "elapsed_seconds": round(elapsed, 3),
        "cell_count": int(module_stats.get("num_cells", 0)),
        "source_sha256": _sha256(source),
        "mapped_sha256": _sha256(mapped),
        "mapped_file": str(mapped),
        "log_file": str(log),
    }



def _available_memory_bytes() -> int | None:
    """Best-effort available physical memory query without a hard dependency."""
    try:
        import psutil  # type: ignore
        return int(psutil.virtual_memory().available)
    except ImportError:
        pass
    if os.name == "nt":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullAvailPhys)
        except Exception:
            return None
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        return None


def _auto_worker_count(requested: int) -> tuple[int, int | None]:
    cpu_count = os.cpu_count() or 1
    available = _available_memory_bytes()
    if requested:
        return requested, available
    # Conservative 2 GiB-per-worker heuristic. This is a scheduling heuristic,
    # not a hard RAM limit; explicit --jobs overrides it.
    memory_workers = max(1, available // (2 * 1024**3)) if available is not None else 4
    return max(1, min(8, max(1, cpu_count - 1), int(memory_workers))), available


def _poll_control_key() -> str | None:
    """Read one non-blocking console key; C requests checkpoint, Q requests pause."""
    try:
        if os.name == "nt":
            import msvcrt
            if msvcrt.kbhit():
                return msvcrt.getwch().lower()
        else:
            import select
            ready, _, _ = select.select([__import__("sys").stdin], [], [], 0)
            if ready:
                return __import__("sys").stdin.read(1).lower()
    except (OSError, ValueError):
        return None
    return None


def _confirm_keyboard_pause() -> bool:
    """Ask before Ctrl+C pauses synthesis; non-interactive runs remain safely pausable."""
    if not __import__("sys").stdin.isatty():
        return True
    try:
        answer = input(
            "\nCtrl+C requested a safe pause. Confirm? [y/N]: "
        ).strip().lower()
    except EOFError:
        return True
    return answer in {"y", "yes"}


def _append_journal(path: Path, record: dict[str, Any]) -> None:
    """Append one tiny completion record; do not rewrite the full checkpoint."""
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _load_checkpoint(
    state_path: Path, journal_path: Path, *, version: str, top: str,
    manifest_hash: str, configuration: dict[str, Any],
) -> dict[str, Any]:
    completed: dict[str, Any] = {}
    if state_path.is_file():
        try:
            candidate = json.loads(state_path.read_text(encoding="utf-8"))
            if (
                candidate.get("schema") == "n2s.partition-state/v2"
                and candidate.get("yosys_version") == version
                and candidate.get("top_module") == top
                and candidate.get("manifest_sha256") == manifest_hash
                and candidate.get("configuration") == configuration
            ):
                saved = candidate.get("completed", {})
                if isinstance(saved, dict):
                    completed.update({
                        key: value for key, value in saved.items()
                        if isinstance(key, str) and isinstance(value, dict)
                    })
        except (OSError, json.JSONDecodeError, TypeError, AttributeError):
            pass
    # A torn final journal line is ignored; all earlier completion records survive.
    if journal_path.is_file():
        with journal_path.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                try:
                    entry = json.loads(line)
                    if (
                        isinstance(entry, dict)
                        and entry.get("type") == "completed"
                        and isinstance(entry.get("module"), str)
                        and isinstance(entry.get("checkpoint"), dict)
                    ):
                        completed[entry["module"]] = entry["checkpoint"]
                except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
                    continue
    return completed


def _write_checkpoint(
    state_path: Path, journal_path: Path, state: dict[str, Any],
) -> None:
    """Compact the append-only journal into one atomic, resumable snapshot."""
    state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _atomic_json(state_path, state)
    # Snapshot is durable before journal truncation; a crash between these
    # operations merely replays duplicate records, which are harmless.
    with journal_path.open("w", encoding="utf-8") as stream:
        stream.flush()
        os.fsync(stream.fileno())


def _tail_log_line(path: Path, limit: int = 8192) -> str:
    """Return the latest non-empty Yosys log line without reading the whole log."""
    if not path.is_file():
        return "starting Yosys"
    try:
        with path.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(max(0, size - limit))
            lines = stream.read().decode("utf-8", errors="replace").splitlines()
        for line in reversed(lines):
            line = line.strip()
            if line and not line.startswith("Yosys "):
                return line[-100:]
    except OSError:
        pass
    return "Yosys running"


def _format_eta(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0:
        return "estimating"
    seconds = int(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def synthesize_partitioned(
    model: FixedPointModel,
    output_dir: str | Path,
    *,
    module_name: str = "n2s_model",
    jobs: int = 0,
    resume: bool = True,
    priority: str = "normal",
    neurons_per_partition: int = 0,
    scratch_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Resource-aware parallel synthesis with explicit, resumable checkpoints.

    Interactive controls: C writes a durable checkpoint; Q and Ctrl+C prompt for
    confirmation before stopping scheduling and safely pausing. Completed
    partitions are recorded in a small append-only journal so crash
    recovery does not require repeatedly rewriting large state files.
    """
    if jobs < 0:
        raise ValueError("jobs must be zero (automatic) or a positive integer.")
    if neurons_per_partition < 0:
        raise ValueError("neurons_per_partition cannot be negative.")
    if priority not in {"normal", "below-normal", "low"}:
        raise ValueError("priority must be normal, below-normal, or low.")
    overall_started = time.monotonic()
    executable = shutil.which("yosys")
    if executable is None:
        raise RuntimeError("Yosys was not found on PATH.")

    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    worker_hint, available_memory = _auto_worker_count(jobs)
    rtl_dir = destination / "partitioned_rtl"
    existing_manifest_path = rtl_dir / "partition_manifest.json"
    if neurons_per_partition == 0 and resume and existing_manifest_path.is_file():
        # Preserve the original adaptive grouping across restarts even if
        # available RAM or the automatic worker count has changed.
        try:
            previous_manifest = json.loads(
                existing_manifest_path.read_text(encoding="utf-8")
            )
            if (
                previous_manifest.get("schema") == "n2s.partitioned-rtl/v2"
                and previous_manifest.get("top_module") == _identifier(module_name)
            ):
                saved_group_size = int(
                    previous_manifest.get("neurons_per_partition", 0)
                )
                if saved_group_size > 0:
                    neurons_per_partition = saved_group_size
        except (OSError, ValueError, TypeError, AttributeError, json.JSONDecodeError):
            neurons_per_partition = 0
    if neurons_per_partition == 0:
        # Aim for roughly four waves of work per worker while avoiding tiny
        # partitions on small layers. This is an adaptive heuristic, not a
        # claim that one grouping is optimal for every Yosys/CPU combination.
        dense_shapes = [
            (int(layer.weight.shape[0]), int(layer.weight.shape[1]))
            for layer in model.layers if layer.op_type == "Linear"
        ]
        grouping_workers = worker_hint
        if available_memory is not None:
            memory_workers = max(1, int(available_memory // (2 * 1024**3)))
            grouping_workers = min(grouping_workers, memory_workers)
        target_groups = max(1, grouping_workers * 4)
        desired_group_size = max(
            (math.ceil(width / target_groups) for width, _ in dense_shapes),
            default=1,
        )
        # Bound the approximate multiply-accumulate terms in each Yosys task.
        # This prevents a wide-fan-in layer from creating oversized partitions
        # even when its output width would otherwise suggest large groups.
        target_terms_per_partition = 65_536
        fan_in_group_limit = min(
            (max(1, target_terms_per_partition // fan_in)
             for _, fan_in in dense_shapes),
            default=1,
        )
        neurons_per_partition = max(
            1, min(desired_group_size, fan_in_group_limit)
        )
    manifest = generate_partitioned_verilog(
        model, rtl_dir, module_name=module_name,
        neurons_per_partition=neurons_per_partition,
    )
    top = manifest["top_module"]
    work_dir = destination / "partition_jobs"
    work_dir.mkdir(parents=True, exist_ok=True)
    scratch = (
        Path(scratch_dir).expanduser().resolve()
        if scratch_dir is not None else destination / "scratch"
    )
    scratch.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    # Yosys passes its temporary ABC script path through an unquoted ABC
    # "source" command on Windows. A user profile containing spaces breaks
    # that command, even though subprocess argument quoting is correct.
    yosys_temp = _windows_safe_temp_path(scratch)
    environment["TMPDIR"] = str(yosys_temp)
    if os.name == "nt":
        environment["TEMP"] = str(yosys_temp)
        environment["TMP"] = str(yosys_temp)
    version_run = subprocess.run([executable, "-V"], capture_output=True, text=True)
    if version_run.returncode:
        raise RuntimeError("Could not determine Yosys version.")
    version = (version_run.stdout or version_run.stderr).strip()
    manifest_path = rtl_dir / "partition_manifest.json"
    manifest_hash = _sha256(manifest_path)
    configuration = {"neurons_per_partition": neurons_per_partition}
    state_path = destination / "partition_state.json"
    journal_path = destination / "partition_journal.jsonl"
    completed = (
        _load_checkpoint(
            state_path, journal_path, version=version, top=top,
            manifest_hash=manifest_hash, configuration=configuration,
        )
        if resume else {}
    )
    if not resume:
        journal_path.write_text("", encoding="utf-8")
        state_path.unlink(missing_ok=True)
    state: dict[str, Any] = {
        "schema": "n2s.partition-state/v2",
        "top_module": top,
        "yosys_version": version,
        "manifest_sha256": manifest_hash,
        "configuration": configuration,
        "completed": completed,
    }

    pending: list[dict[str, str]] = []
    results: dict[str, dict[str, Any]] = {}
    for record in manifest["partitions"]:
        source = rtl_dir / "partitions" / record["source"]
        mapped = work_dir / f"{record['module']}.mapped.v"
        digest = _sha256(source)
        previous = completed.get(record["module"], {})
        if not isinstance(previous, dict):
            previous = {}
        cached_result = previous.get("result")
        valid_result = (
            isinstance(cached_result, dict)
            and cached_result.get("module") == record["module"]
            and cached_result.get("kind") == record["kind"]
            and isinstance(cached_result.get("cell_count"), int)
            and cached_result.get("cell_count", -1) >= 0
            and cached_result.get("mapped_file") == str(mapped)
        )
        if (
            resume and mapped.is_file() and valid_result
            and previous.get("source_sha256") == digest
            and previous.get("mapped_sha256") == _sha256(mapped)
            and previous.get("yosys_version") == version
        ):
            results[record["module"]] = cached_result
        else:
            pending.append(record)

    restored = len(results)
    pending.sort(
        key=lambda record: (rtl_dir / "partitions" / record["source"]).stat().st_size,
        reverse=True,
    )
    worker_count, available_memory = _auto_worker_count(jobs)
    worker_count = max(1, min(worker_count, max(1, len(pending))))
    memory_gb = round(available_memory / 1024**3, 2) if available_memory is not None else None
    if jobs and available_memory is not None and jobs * 2 * 1024**3 > available_memory:
        print(
            "WARNING: requested worker count exceeds the automatic 2-GiB-per-worker "
            "memory heuristic. This is not a hard RAM cap; reduce --jobs if Windows pages.",
            flush=True,
        )
    print(
        f"N2S synthesis | {len(results)} restored / {len(manifest['partitions'])} total | "
        f"{len(pending)} pending | {worker_count} workers | priority={priority} | "
        f"available RAM={memory_gb if memory_gb is not None else 'unknown'} GiB | "
        f"group size={neurons_per_partition}",
        flush=True,
    )
    interactive_controls = __import__("sys").stdin.isatty()
    if interactive_controls:
        print(
            "CONTROLS: [C] save checkpoint and continue | [Q] request safe pause "
            "(requires [Y] confirmation; [N] cancels) | [H/?] show controls | "
            "[Ctrl+C] safe pause immediately",
            flush=True,
        )

    started = time.monotonic()
    durations = [
        float(item.get("elapsed_seconds", 0))
        for item in results.values() if item.get("elapsed_seconds")
    ]
    futures: dict[concurrent.futures.Future[dict[str, Any]], dict[str, Any]] = {}
    next_index = 0
    effective_workers = worker_count
    max_active_workers = 0
    last_memory_sample = 0.0
    stop_requested = False
    stop_reason = ""
    error: BaseException | None = None
    last_status = 0.0
    last_checkpoint = "snapshot not requested"
    pause_confirmation_pending = False
    total = len(manifest["partitions"])
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=worker_count)
    try:
        while next_index < len(pending) or futures:
            now = time.monotonic()
            if now - last_memory_sample >= 2.0:
                current_available = _available_memory_bytes()
                if current_available is not None:
                    memory_limit = max(1, int(current_available // (2 * 1024**3)))
                    effective_workers = min(worker_count, memory_limit)
                else:
                    effective_workers = worker_count
                last_memory_sample = now
            while not stop_requested and next_index < len(pending) and len(futures) < effective_workers:
                record = pending[next_index]
                next_index += 1
                future = pool.submit(
                    _run_partition, executable, record,
                    rtl_dir / "partitions", work_dir, priority, environment,
                )
                futures[future] = {
                    "record": record, "submitted": time.monotonic(),
                }
                max_active_workers = max(max_active_workers, len(futures))

            try:
                done, _ = concurrent.futures.wait(
                    futures, timeout=0.5,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
            except KeyboardInterrupt:
                if _confirm_keyboard_pause():
                    stop_requested = True
                    stop_reason = "keyboard interrupt (confirmed)"
                else:
                    print("Pause cancelled. Synthesis continues.", flush=True)
                done = set()

            key = _poll_control_key() if interactive_controls else None
            if key in {"h", "?"}:
                print(
                    "\nCONTROLS: C = save checkpoint and continue; "
                    "Q = request safe pause; then Y = confirm or N = cancel; "
                    "Ctrl+C = immediate safe pause (active partitions finish).",
                    flush=True,
                )
            elif pause_confirmation_pending and key in {"y", "n"}:
                if key == "y":
                    stop_requested = True
                    stop_reason = "user confirmed pause"
                    print("\nPause confirmed. Active partitions will finish before checkpointing.", flush=True)
                else:
                    print("\nPause cancelled. Synthesis will continue.", flush=True)
                pause_confirmation_pending = False
            elif pause_confirmation_pending and key is not None:
                print("\nConfirm pause with Y, or cancel with N.", flush=True)
            elif key == "c":
                _write_checkpoint(state_path, journal_path, state)
                last_checkpoint = time.strftime("%H:%M:%S")
                print(f"\nCheckpoint saved at {last_checkpoint}: {len(state['completed'])} completed partitions.", flush=True)
            elif key == "q":
                pause_confirmation_pending = True
                print("\nPAUSE REQUESTED. This will stop new jobs after active jobs finish and save a checkpoint. "
                      "Press Y to confirm or N to cancel.", flush=True)

            for future in done:
                info = futures.pop(future)
                record = info["record"]
                try:
                    result = future.result()
                except BaseException as exc:
                    error = exc
                    stop_requested = True
                    stop_reason = "worker failure"
                    continue
                results[result["module"]] = result
                durations.append(float(result["elapsed_seconds"]))
                checkpoint = {
                    "source_sha256": result["source_sha256"],
                    "mapped_sha256": result["mapped_sha256"],
                    "yosys_version": version,
                    "result": result,
                }
                state["completed"][result["module"]] = checkpoint
                _append_journal(journal_path, {
                    "type": "completed", "module": result["module"],
                    "checkpoint": checkpoint,
                })

            # Drain already-running jobs after Q/Ctrl+C or an error. Never start
            # another job until the user resumes in a fresh process.
            completed_now = len(results)
            remaining = total - completed_now
            elapsed = time.monotonic() - started
            avg = sum(durations) / len(durations) if durations else 0.0
            eta = (math.ceil(remaining / max(1, effective_workers)) * avg) if avg else float("nan")
            active = []
            for item in futures.values():
                module = item["record"]["module"]
                age = time.monotonic() - item["submitted"]
                latest = _tail_log_line(work_dir / f"{module}.log")
                active.append(f"{module} {age:.0f}s: {latest}")
            percent = 100.0 * completed_now / total if total else 100.0
            filled = int(30 * completed_now / total) if total else 30
            bar = "#" * filled + "-" * (30 - filled)
            status = (
                f"\r[{bar}] {percent:5.1f}% {completed_now}/{total} | "
                f"active {len(futures)}/{effective_workers} (max {worker_count}) | elapsed {_format_eta(elapsed)} | "
                f"ETA {_format_eta(eta)} | journaled {len(state['completed'])} | "
                f"snapshot {last_checkpoint} | "
                f"{' ; '.join(active)[:180]}"
            )
            if __import__("sys").stdout.isatty():
                terminal_width = shutil.get_terminal_size(fallback=(120, 24)).columns
                print(_fit_progress_line(status, terminal_width), end="\\r", flush=True)
            elif time.monotonic() - last_status >= 15 or done:
                print(status.lstrip(), flush=True)
                last_status = time.monotonic()

            if stop_requested and not futures:
                break

        pool.shutdown(wait=True, cancel_futures=True)
    except KeyboardInterrupt:
        if _confirm_keyboard_pause():
            stop_requested = True
            stop_reason = "keyboard interrupt (confirmed)"
        else:
            print("Pause cancelled. Synthesis continues.", flush=True)
        pool.shutdown(wait=False, cancel_futures=False)
    finally:
        if futures:
            # Any submitted work is allowed to reach a safe partition boundary.
            for future, info in list(futures.items()):
                try:
                    result = future.result()
                except BaseException as exc:
                    error = error or exc
                    continue
                checkpoint = {
                    "source_sha256": result["source_sha256"],
                    "mapped_sha256": result["mapped_sha256"],
                    "yosys_version": version,
                    "result": result,
                }
                state["completed"][result["module"]] = checkpoint
                results[result["module"]] = result
                _append_journal(journal_path, {
                    "type": "completed", "module": result["module"],
                    "checkpoint": checkpoint,
                })
            pool.shutdown(wait=True, cancel_futures=True)

    _write_checkpoint(state_path, journal_path, state)
    if error is not None:
        raise RuntimeError(f"Partitioned synthesis paused after a worker failure: {error}") from error
    if stop_requested and len(results) < total:
        report = {
            "schema": "n2s.parallel-synthesis-report/v2",
            "status": "paused",
            "pause_reason": stop_reason,
            "completed_partitions": len(results),
            "partition_count": total,
            "restored_partitions": restored,
            "parallel_workers": worker_count,
            "max_active_workers_observed": max_active_workers,
            "priority": priority,
            "scratch_directory": str(scratch),
            "checkpoint_state": str(state_path),
            "checkpoint_journal": str(journal_path),
            "resume_command": "Rerun the same n2s synthesize-partitioned command with --resume.",
            "elapsed_seconds": round(time.monotonic() - overall_started, 3),
        }
        _atomic_json(destination / "synthesis_report.json", report)
        print(f"\nPaused safely. {len(results)}/{total} partitions are resumable.", flush=True)
        return report

    partition_wall_seconds = time.monotonic() - started
    top_file = Path(manifest["top_file"])
    mapped_files = [
        work_dir / f"{record['module']}.mapped.v"
        for record in manifest["partitions"]
    ]
    netlist_json = destination / "synthesized_netlist.json"
    netlist_verilog = destination / "synthesized_netlist.v"
    final_log = destination / "yosys_finalize.log"
    script_path = destination / "yosys_finalize.ys"
    script_lines = [
        f"read_verilog -sv {_quote_path(top_file)}",
        *[f"read_verilog -sv {_quote_path(path)}" for path in mapped_files],
        f"hierarchy -check -top {top}",
        "check -assert",
        f"write_json {_quote_path(netlist_json)}",
        f"write_verilog -noattr {_quote_path(netlist_verilog)}",
        f"stat -json -top {top}",
    ]
    script_path.write_text("\n".join(script_lines) + "\n", encoding="utf-8")
    final_started = time.monotonic()
    print("Final assembly: importing mapped partitions, checking hierarchy, exporting netlists and flattened statistics.", flush=True)
    final_run = subprocess.run(
        [executable, "-Q", "-l", str(final_log), "-s", str(script_path)],
        stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, check=False,
        creationflags=_priority_flags(priority), env=environment,
    )
    final_seconds = time.monotonic() - final_started
    if final_run.returncode or not netlist_json.is_file() or not netlist_verilog.is_file():
        tail = _read_tail(final_log, 8000)
        raise RuntimeError(f"Final hierarchical netlist assembly failed.\n{tail}")
    with final_log.open("rb") as stream:
        stream.seek(0, os.SEEK_END)
        size = stream.tell()
        stream.seek(max(0, size - 2 * 1024 * 1024))
        final_log_text = stream.read().decode("utf-8", errors="replace")
    stats_payload = _extract_stats_payload(final_log_text)
    stats_path = destination / "yosys_stats.json"
    stats_path.write_text(json.dumps(stats_payload, indent=2) + "\n", encoding="utf-8")
    netlist_payload = json.loads(netlist_json.read_text(encoding="utf-8"))
    top_module_data = next(
        (
            module_data
            for module_name, module_data in netlist_payload.get("modules", {}).items()
            if module_name.lstrip("\\\\") == top
        ),
        {},
    )
    top_level_cells = len(top_module_data.get("cells", {}))
    unique_cells = sum(int(item.get("cell_count", 0)) for item in results.values())

    # Count primitive cells by recursively expanding module instances in the
    # exported JSON. This handles any hierarchy retained inside mapped
    # partitions and exactly matches Yosys' whole-design flatten/stat result,
    # without asking Yosys to flatten the full MNIST-sized top-level design.
    normalized_modules = {
        name.lstrip("\\\\"): data
        for name, data in netlist_payload.get("modules", {}).items()
    }

    def count_expanded_cells(module_name: str, ancestry: tuple[str, ...] = ()) -> int:
        if module_name in ancestry:
            raise RuntimeError(
                "Recursive module hierarchy detected while counting cells: "
                + " -> ".join((*ancestry, module_name))
            )
        module_data = normalized_modules.get(module_name)
        if module_data is None:
            raise RuntimeError(
                f"Netlist references missing module {module_name!r}."
            )
        attributes = module_data.get("attributes", {})
        if attributes.get("blackbox") in ("1", "00000000000000000000000000000001"):
            return 1
        total = 0
        for cell in module_data.get("cells", {}).values():
            cell_type = str(cell.get("type", "")).lstrip("\\\\")
            if cell_type in normalized_modules:
                total += count_expanded_cells(
                    cell_type, (*ancestry, module_name)
                )
            else:
                total += 1
        return total

    expanded_cells = count_expanded_cells(top)
    report = {
        "schema": "n2s.parallel-synthesis-report/v2",
        "status": "complete",
        "tool": "Yosys",
        "tool_version": version,
        "top_module": top,
        "architecture": "adaptive_grouped_neuron_partitions",
        "technology_mapped": False,
        "standard_cell_library": None,
        "physical_layout_generated": False,
        "parallel_workers": worker_count,
        "max_active_workers_observed": max_active_workers,
        "priority": priority,
        "scratch_directory": str(scratch),
        "available_memory_bytes_at_start": available_memory,
        "neurons_per_partition": neurons_per_partition,
        "target_terms_per_partition": 65_536,
        "partition_count": total,
        "completed_partitions": len(results),
        "restored_partitions": restored,
        "partition_results": results,
        "unique_partition_cell_count": unique_cells,
        "flattened_generic_cell_count": expanded_cells,
        "top_level_hierarchical_cell_count": top_level_cells,
        "cell_count_method": "recursive instance expansion of exported Yosys JSON module hierarchy; excludes flatten-only scope metadata",
        "partition_wall_seconds": round(partition_wall_seconds, 3),
        "total_wall_time_seconds": round(time.monotonic() - overall_started, 3),
        "sum_partition_elapsed_seconds": round(
            sum(float(item.get("elapsed_seconds", 0)) for item in results.values()), 3
        ),
        "final_assembly_seconds": round(final_seconds, 3),
        "netlist_json": str(netlist_json),
        "netlist_verilog": str(netlist_verilog),
        "partition_manifest": str(manifest_path),
        "checkpoint_state": str(state_path),
        "checkpoint_journal": str(journal_path),
        "hierarchical_netlist": True,
        "limitations": [
            "Memory-aware worker selection uses a conservative available-RAM heuristic, not a hard memory cap.",
            "Explicit --jobs sets the concurrency ceiling; runtime memory sampling can temporarily throttle it.",
            "Available-RAM sampling is heuristic and cannot guarantee that an individual Yosys task fits in memory.",
            "Partition boundaries can limit cross-neuron sharing and may increase generic cell count.",
            "The instance-expanded generic cell count recursively expands the exported hierarchical JSON; Yosys $scopeinfo debug metadata added by flatten is excluded.",
            "Generic synthesis is not technology mapping or physical layout.",
        ],
    }
    _atomic_json(destination / "synthesis_report.json", report)
    return report
