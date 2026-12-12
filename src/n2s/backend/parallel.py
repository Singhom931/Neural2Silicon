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
    model: FixedPointModel, output_dir: str | Path, *, module_name: str = "n2s_model"
) -> dict[str, Any]:
    """Emit a structural top plus one independently synthesizable module per neuron.

    The partition boundary is a single neuron output. This exposes independent
    combinational cones to process-level parallelism while preserving the exact
    fixed-point datapath. The final netlist remains hierarchical.
    """
    input_features, output_features = _validate_model(model)
    top = _identifier(module_name)
    destination = Path(output_dir).expanduser().resolve()
    partition_dir = destination / "partitions"
    partition_dir.mkdir(parents=True, exist_ok=True)

    partition_records: list[dict[str, str]] = []

    clip_name = f"{top}_clip8"
    clip_path = partition_dir / f"{clip_name}.sv"
    clip_path.write_text(
        "\n".join([
            f"module {clip_name} (",
            "    input logic signed [7:0] in_data,",
            "    output logic signed [7:0] out_data",
            ");",
            "    assign out_data = (in_data == -8'sd128) ? -8'sd127 : in_data;",
            "endmodule",
            "",
        ]),
        encoding="utf-8",
    )
    partition_records.append({
        "module": clip_name, "kind": "input_clip", "source": clip_path.name,
    })

    top_lines = [
        f"module {top} (",
        f"    input  logic signed [{input_features * 8 - 1}:0] in_data,",
        f"    output logic signed [{output_features * 8 - 1}:0] out_data",
        ");",
        "",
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
        if layer.op_type == "Linear":
            count = int(layer.weight.shape[0])
            current_bus = f"layer_{layer_index}_bus"
            top_lines.append(f"    wire signed [{count * 8 - 1}:0] {current_bus};")
            for output_index in range(count):
                leaf_name = f"{top}_l{layer_index}_n{output_index}"
                leaf_path = partition_dir / f"{leaf_name}.sv"
                leaf_path.write_text(
                    _render_neuron(leaf_name, layer, output_index, previous_features),
                    encoding="utf-8",
                )
                partition_records.append({
                    "module": leaf_name, "kind": "neuron", "source": leaf_path.name,
                })
                top_lines.append(
                    f"    {leaf_name} neuron_{layer_index}_{output_index} ("
                    f".in_data({previous_bus}), "
                    f".out_data({current_bus}[{output_index * 8} +: 8]));"
                )
            previous_features = count
        else:
            count = previous_features
            current_bus = f"layer_{layer_index}_bus"
            top_lines.append(f"    wire signed [{count * 8 - 1}:0] {current_bus};")
            activation_name = f"{top}_activation_{layer_index}"
            activation_path = partition_dir / f"{activation_name}.sv"
            activation_path.write_text(
                _render_activation(activation_name, layer), encoding="utf-8"
            )
            partition_records.append({
                "module": activation_name, "kind": "activation", "source": activation_path.name,
            })
            for feature in range(count):
                top_lines.append(
                    f"    {activation_name} activation_{layer_index}_{feature} ("
                    f".in_data($signed({previous_bus}[{feature * 8} +: 8])), "
                    f".out_data({current_bus}[{feature * 8} +: 8]));"
                )
        top_lines.append("")
        previous_bus = current_bus

    top_lines.extend([f"    assign out_data = {previous_bus};", "endmodule", ""])
    top_path = destination / f"{top}.sv"
    top_path.write_text("\n".join(top_lines), encoding="utf-8")

    manifest = {
        "schema": "n2s.partitioned-rtl/v1",
        "top_module": top,
        "top_file": str(top_path),
        "partition_dir": str(partition_dir),
        "input_features": input_features,
        "output_features": output_features,
        "partition_count": len(partition_records),
        "partitions": partition_records,
    }
    manifest_path = destination / "partition_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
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
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _quote_path(path: Path) -> str:
    return '"' + path.resolve().as_posix().replace('"', '\\"') + '"'


def _priority_flags(priority: str) -> int:
    if os.name != "nt":
        return 0
    return {
        "normal": 0,
        "below-normal": 0x00004000,
        "low": 0x00000040,
    }[priority]


def _run_partition(
    executable: str, record: dict[str, str], source_dir: Path, work_dir: Path,
    priority: str,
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
        f"synth -top {module}; "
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
    )
    elapsed = time.monotonic() - started
    if run.returncode != 0 or not temporary.is_file():
        tail = log.read_text(encoding="utf-8", errors="replace")[-5000:] if log.exists() else ""
        raise RuntimeError(
            f"Partition {module} failed (exit {run.returncode}). Log: {log}\n{tail}"
        )
    os.replace(temporary, mapped)
    log_text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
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


def synthesize_partitioned(
    model: FixedPointModel,
    output_dir: str | Path,
    *,
    module_name: str = "n2s_model",
    jobs: int = 0,
    resume: bool = True,
    priority: str = "normal",
) -> dict[str, Any]:
    """Synthesize independent neuron partitions concurrently with resumable outputs."""
    if jobs < 0:
        raise ValueError("jobs must be zero (automatic) or a positive integer.")
    if priority not in {"normal", "below-normal", "low"}:
        raise ValueError("priority must be normal, below-normal, or low.")
    overall_started = time.monotonic()
    executable = shutil.which("yosys")
    if executable is None:
        raise RuntimeError("Yosys was not found on PATH.")

    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    rtl_dir = destination / "partitioned_rtl"
    manifest = generate_partitioned_verilog(model, rtl_dir, module_name=module_name)
    top = manifest["top_module"]
    work_dir = destination / "partition_jobs"
    work_dir.mkdir(parents=True, exist_ok=True)
    version_run = subprocess.run([executable, "-V"], capture_output=True, text=True)
    if version_run.returncode:
        raise RuntimeError("Could not determine Yosys version.")
    version = (version_run.stdout or version_run.stderr).strip()

    state_path = destination / "partition_state.json"
    old_state: dict[str, Any] = {}
    if resume and state_path.is_file():
        try:
            candidate = json.loads(state_path.read_text(encoding="utf-8"))
            if (
                candidate.get("schema") == "n2s.partition-state/v1"
                and candidate.get("yosys_version") == version
                and candidate.get("top_module") == top
            ):
                old_state = candidate
        except (OSError, json.JSONDecodeError):
            old_state = {}
    state: dict[str, Any] = {
        "schema": "n2s.partition-state/v1",
        "top_module": top,
        "yosys_version": version,
        "completed": dict(old_state.get("completed", {})),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    pending: list[dict[str, str]] = []
    results: dict[str, dict[str, Any]] = {}
    for record in manifest["partitions"]:
        source = rtl_dir / "partitions" / record["source"]
        mapped = work_dir / f"{record['module']}.mapped.v"
        previous = state["completed"].get(record["module"], {})
        digest = _sha256(source)
        if (
            resume and mapped.is_file()
            and previous.get("source_sha256") == digest
            and previous.get("mapped_sha256") == _sha256(mapped)
            and previous.get("yosys_version") == version
        ):
            results[record["module"]] = previous["result"]
        else:
            pending.append(record)

    restored_partitions = len(results)
    # Larger source partitions generally have wider fan-in and take longer;
    # schedule them first to reduce the long-tail idle time at the end.
    pending.sort(
        key=lambda record: (rtl_dir / "partitions" / record["source"]).stat().st_size,
        reverse=True,
    )
    worker_count = jobs or max(1, min(4, (os.cpu_count() or 2) - 1))
    worker_count = max(1, min(worker_count, max(1, len(pending))))
    print(
        f"N2S parallel synthesis: {len(results)}/{len(manifest['partitions'])} "
        f"partitions restored; {len(pending)} pending; {worker_count} workers.",
        flush=True,
    )

    started = time.monotonic()
    durations: list[float] = [
        float(item.get("elapsed_seconds", 0))
        for item in results.values() if item.get("elapsed_seconds")
    ]
    futures: dict[concurrent.futures.Future[dict[str, Any]], dict[str, str]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as pool:
        for record in pending:
            future = pool.submit(
                _run_partition, executable, record,
                rtl_dir / "partitions", work_dir, priority,
            )
            futures[future] = record

        while futures:
            done, _ = concurrent.futures.wait(
                futures, timeout=15, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                record = futures.pop(future)
                result = future.result()
                results[result["module"]] = result
                durations.append(float(result["elapsed_seconds"]))
                state["completed"][result["module"]] = {
                    "source_sha256": result["source_sha256"],
                    "mapped_sha256": result["mapped_sha256"],
                    "yosys_version": version,
                    "result": result,
                }
                state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                _atomic_json(state_path, state)

            completed = len(results)
            total = len(manifest["partitions"])
            remaining = total - completed
            elapsed = time.monotonic() - started
            average = (sum(durations) / len(durations)) if durations else 0.0
            eta = math.ceil(remaining / worker_count) * average if remaining else 0.0
            active_modules = ", ".join(
                record["module"] for record in futures.values()
            )
            if len(active_modules) > 120:
                active_modules = active_modules[:117] + "..."
            print(
                f"N2S partitions {completed}/{total} | running {len(futures)} "
                f"[{active_modules}] | elapsed {elapsed:.0f}s | "
                f"estimated remaining ~{eta:.0f}s",
                flush=True,
            )

    partition_wall_seconds = time.monotonic() - started
    top_file = Path(manifest["top_file"])
    mapped_files = [
        work_dir / f"{record['module']}.mapped.v"
        for record in manifest["partitions"]
    ]
    netlist_json = destination / "synthesized_netlist.json"
    netlist_verilog = destination / "synthesized_netlist.v"
    stats_json = destination / "yosys_stats.json"
    final_log = destination / "yosys_finalize.log"
    read_commands = [f"read_verilog -sv {_quote_path(top_file)}"]
    read_commands.extend(f"read_verilog -sv {_quote_path(path)}" for path in mapped_files)
    script_path = destination / "yosys_finalize.ys"
    script_lines = [
        *read_commands,
        f"hierarchy -check -top {top}",
        "check -assert",
        f"write_json {_quote_path(netlist_json)}",
        f"write_verilog -noattr {_quote_path(netlist_verilog)}",
        "flatten",
        f"stat -json -top {top}",
    ]
    script_path.write_text("\n".join(script_lines) + "\n", encoding="utf-8")
    final_started = time.monotonic()
    final_run = subprocess.run(
        [executable, "-Q", "-l", str(final_log), "-s", str(script_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
        check=False,
        creationflags=_priority_flags(priority),
    )
    final_seconds = time.monotonic() - final_started
    if final_run.returncode or not netlist_json.is_file() or not netlist_verilog.is_file():
        tail = final_log.read_text(encoding="utf-8", errors="replace")[-8000:] if final_log.exists() else ""
        raise RuntimeError(f"Final hierarchical netlist assembly failed.\n{tail}")
    final_log_text = final_log.read_text(encoding="utf-8", errors="replace") if final_log.exists() else ""
    stats_json.write_text(
        json.dumps(_extract_stats_payload(final_log_text), indent=2) + "\n",
        encoding="utf-8",
    )

    unique_partition_cells = sum(int(item.get("cell_count", 0)) for item in results.values())
    report = {
        "schema": "n2s.parallel-synthesis-report/v1",
        "tool": "Yosys",
        "tool_version": version,
        "top_module": top,
        "architecture": "independent_per_neuron_leaf_modules",
        "technology_mapped": False,
        "standard_cell_library": None,
        "physical_layout_generated": False,
        "parallel_workers": worker_count,
        "partition_count": len(manifest["partitions"]),
        "completed_partitions": len(results),
        "restored_partitions": restored_partitions,
        "partition_results": results,
        "unique_partition_cell_count": unique_partition_cells,
        "flattened_generic_cell_count": int(
            _extract_stats_payload(final_log_text)["modules"].get(top, {}).get("num_cells", 0)
        ),
        "partition_wall_seconds": round(partition_wall_seconds, 3),
        "total_wall_time_seconds": round(time.monotonic() - overall_started, 3),
        "sum_partition_elapsed_seconds": round(
            sum(float(item.get("elapsed_seconds", 0)) for item in results.values()), 3
        ),
        "final_assembly_seconds": round(final_seconds, 3),
        "netlist_json": str(netlist_json),
        "netlist_verilog": str(netlist_verilog),
        "partition_manifest": str(rtl_dir / "partition_manifest.json"),
        "checkpoint_state": str(state_path),
        "hierarchical_netlist": True,
        "limitations": [
            "Independent partitions are synthesized concurrently; this is process-level parallelism, not multithreaded ABC.",
            "Cross-neuron logic sharing is restricted by partition boundaries and may increase area.",
            "The reported partition cell count sums unique module templates; it is not an instance-expanded total.",
            "No foundry-specific standard-cell library or physical layout is used.",
        ],
    }
    report_path = destination / "synthesis_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    state["final_assembly"] = {
        "netlist_json": str(netlist_json),
        "netlist_verilog": str(netlist_verilog),
        "elapsed_seconds": round(final_seconds, 3),
    }
    state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _atomic_json(state_path, state)
    return report
