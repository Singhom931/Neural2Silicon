import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn

from n2s.backend.parallel import (
    _extract_stats_payload,
    _load_checkpoint,
    _write_checkpoint,
    generate_partitioned_verilog,
    synthesize_partitioned,
)
from n2s.fixedpoint import compile_fixed_point
from n2s.frontend.pytorch import from_pytorch


def _fixed_model(bias=True):
    torch.manual_seed(113)
    model = nn.Sequential(nn.Linear(4, 5, bias=bias), nn.ReLU(), nn.Linear(5, 2, bias=bias)).eval()
    graph = from_pytorch(model, torch.randn(1, 4))
    return compile_fixed_point(graph, torch.randn(96, 4))


def _pack(values):
    return sum((int(value) & 0xFF) << (8 * index) for index, value in enumerate(values))


@pytest.mark.skipif(
    shutil.which("iverilog") is None or shutil.which("vvp") is None,
    reason="Icarus Verilog is required for partitioned RTL simulation",
)
@pytest.mark.parametrize("bias", [True, False])
def test_partitioned_rtl_matches_fixedpoint_reference(tmp_path, bias):
    fixed = _fixed_model(bias=bias)
    manifest = generate_partitioned_verilog(
        fixed, tmp_path / "rtl", module_name="n2s_parallel"
    )
    top_path = Path(manifest["top_file"])
    partition_paths = [
        Path(manifest["partition_dir"]) / item["source"]
        for item in manifest["partitions"]
    ]

    samples = np.random.default_rng(23).normal(size=(8, 4)).astype(np.float32)
    quantized = fixed.quantize_input(samples)
    expected = [
        _pack(fixed.run_quantized(row.reshape(1, -1))[0])
        for row in quantized
    ]
    vectors = [_pack(row) for row in quantized]

    testbench = [
        "module tb;",
        "  logic signed [31:0] in_data;",
        "  wire signed [15:0] out_data;",
        "  n2s_parallel dut (.in_data(in_data), .out_data(out_data));",
        "  initial begin",
    ]
    for value in vectors:
        testbench.extend([
            f"    in_data = 32'h{value:08x};",
            "    #1;",
            '    $display("N2S:%04h", out_data);',
        ])
    testbench.extend(["    $finish;", "  end", "endmodule", ""])
    tb_path = tmp_path / "tb.sv"
    tb_path.write_text("\n".join(testbench), encoding="utf-8")
    executable = tmp_path / "parallel.vvp"

    subprocess.run(
        [
            "iverilog", "-g2012", "-s", "tb", "-o", str(executable),
            str(top_path), *map(str, partition_paths), str(tb_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    run = subprocess.run(
        ["vvp", str(executable)], check=True, capture_output=True, text=True
    )
    actual = [
        int(line.split("N2S:", 1)[1], 16)
        for line in run.stdout.splitlines()
        if "N2S:" in line
    ]
    assert actual == expected
    assert manifest["partition_count"] == 1 + 5 + 2 + 1


def test_partitioned_requantization_handles_zero_multiplier(tmp_path):
    fixed = _fixed_model()
    fixed.layers[0].requant_multipliers[0] = 0
    manifest = generate_partitioned_verilog(
        fixed, tmp_path / "zero", module_name="n2s_zero"
    )
    first_neuron = next(
        item for item in manifest["partitions"]
        if item["kind"] == "neuron_group" and item["module"] == "n2s_zero_l0_g0"
    )
    source = (Path(manifest["partition_dir"]) / first_neuron["source"]).read_text(
        encoding="utf-8"
    )
    assert "product = 64'sd0;" in source


def test_partitioned_neurons_use_balanced_adders_and_csd_requantization(tmp_path):
    fixed = _fixed_model()
    fixed.layers[0].requant_multipliers[0] = 0x55555555
    manifest = generate_partitioned_verilog(
        fixed, tmp_path / "rtl", module_name="n2s_optimized"
    )
    neuron_records = [
        item for item in manifest["partitions"] if item["kind"] == "neuron_group"
    ]
    sources = [
        (Path(manifest["partition_dir"]) / item["source"]).read_text(encoding="utf-8")
        for item in neuron_records
    ]
    assert any("_sum_l" in source for source in sources)
    assert any("requant_sum_l" in source for source in sources)
    assert all(" * " not in source for source in sources)


@pytest.mark.skipif(shutil.which("yosys") is None, reason="Yosys is required")
def test_partitioned_synthesis_writes_hierarchical_netlist_and_checkpoints(tmp_path):
    fixed = _fixed_model()
    report = synthesize_partitioned(
        fixed,
        tmp_path / "parallel",
        module_name="n2s_parallel",
        jobs=2,
        priority="normal",
        neurons_per_partition=2,
    )

    netlist_path = Path(report["netlist_json"])
    netlist = json.loads(netlist_path.read_text(encoding="utf-8"))
    assert "n2s_parallel" in netlist["modules"]
    assert report["hierarchical_netlist"] is True
    assert report["parallel_workers"] == 2
    assert report["completed_partitions"] == report["partition_count"]
    assert report["flattened_generic_cell_count"] > 0
    manifest = json.loads(Path(report["partition_manifest"]).read_text(encoding="utf-8"))
    clip = next(item for item in manifest["partitions"] if item["kind"] == "input_clip")
    expected_expanded_cells = (
        report["partition_results"][clip["module"]]["cell_count"] * manifest["input_features"]
        + sum(
            report["partition_results"][item["module"]]["cell_count"]
            for item in manifest["partitions"] if item["kind"] != "input_clip"
        )
    )
    assert report["flattened_generic_cell_count"] == expected_expanded_cells
    assert report["top_level_hierarchical_cell_count"] > 0

    # Independently flatten this tiny fixture in Yosys and prove that the
    # instance-expanded count derived from partition stats is exact.
    read_commands = [
        f'read_verilog -sv "{manifest["top_file"].replace(chr(92), "/")}"'
    ]
    read_commands.extend(
        f'read_verilog -sv "{report["partition_results"][item["module"]]["mapped_file"].replace(chr(92), "/")}"'
        for item in manifest["partitions"]
    )
    flatten_script = "; ".join([
        *read_commands, "hierarchy -check -top n2s_parallel",
        "flatten", "stat -json -top n2s_parallel",
    ])
    flattened = subprocess.run(
        ["yosys", "-Q", "-p", flatten_script],
        check=True, capture_output=True, text=True,
    )
    flattened_stats = _extract_stats_payload(flattened.stdout + flattened.stderr)
    top_stats = next(
        value for name, value in flattened_stats["modules"].items()
        if name.lstrip("\\") == "n2s_parallel"
    )
    actual_flattened_cells = top_stats["num_cells"]
    assert report["flattened_generic_cell_count"] == actual_flattened_cells

    assert (tmp_path / "parallel" / "partition_state.json").is_file()
    assert (tmp_path / "parallel" / "synthesized_netlist.v").is_file()

    resumed = synthesize_partitioned(
        fixed,
        tmp_path / "parallel",
        module_name="n2s_parallel",
        jobs=2,
        priority="normal",
        neurons_per_partition=2,
        resume=True,
    )
    assert resumed["restored_partitions"] == resumed["partition_count"]

    state = json.loads(
        (tmp_path / "parallel" / "partition_state.json").read_text(encoding="utf-8")
    )
    assert len(state["completed"]) == report["partition_count"]


@pytest.mark.skipif(
    shutil.which("iverilog") is None or shutil.which("vvp") is None,
    reason="Icarus Verilog is required for grouped partition RTL simulation",
)
def test_grouped_partitioned_rtl_matches_fixedpoint_reference(tmp_path):
    fixed = _fixed_model()
    manifest = generate_partitioned_verilog(
        fixed, tmp_path / "grouped", module_name="n2s_grouped",
        neurons_per_partition=2,
    )
    partition_paths = [
        Path(manifest["partition_dir"]) / item["source"]
        for item in manifest["partitions"]
    ]
    samples = np.random.default_rng(29).normal(size=(8, 4)).astype(np.float32)
    quantized = fixed.quantize_input(samples)
    expected = [
        _pack(fixed.run_quantized(row.reshape(1, -1))[0])
        for row in quantized
    ]
    vectors = [_pack(row) for row in quantized]
    testbench = [
        "module tb;",
        "  logic signed [31:0] in_data;",
        "  wire signed [15:0] out_data;",
        "  n2s_grouped dut (.in_data(in_data), .out_data(out_data));",
        "  initial begin",
    ]
    for value in vectors:
        testbench.extend([
            f"    in_data = 32'h{value:08x};",
            "    #1;",
            '    $display("N2S:%04h", out_data);',
        ])
    testbench.extend(["    $finish;", "  end", "endmodule", ""])
    tb_path = tmp_path / "grouped_tb.sv"
    tb_path.write_text("\n".join(testbench), encoding="utf-8")
    executable = tmp_path / "grouped.vvp"
    subprocess.run(
        [
            "iverilog", "-g2012", "-s", "tb", "-o", str(executable),
            str(Path(manifest["top_file"])), *map(str, partition_paths), str(tb_path),
        ],
        check=True, capture_output=True, text=True,
    )
    run = subprocess.run(
        ["vvp", str(executable)], check=True, capture_output=True, text=True
    )
    actual = [
        int(line.split("N2S:", 1)[1], 16)
        for line in run.stdout.splitlines() if "N2S:" in line
    ]
    assert actual == expected
    assert manifest["neurons_per_partition"] == 2
    assert manifest["partition_count"] == 1 + 3 + 1 + 1


def test_checkpoint_journal_recovers_completed_work_and_ignores_torn_tail(tmp_path):
    state_path = tmp_path / "partition_state.json"
    journal_path = tmp_path / "partition_journal.jsonl"
    state = {
        "schema": "n2s.partition-state/v2",
        "top_module": "n2s_test",
        "yosys_version": "Yosys test",
        "manifest_sha256": "manifest",
        "configuration": {"neurons_per_partition": 2},
        "completed": {},
    }
    checkpoint = {
        "source_sha256": "source-hash",
        "mapped_sha256": "mapped-hash",
        "yosys_version": "Yosys test",
        "result": {"module": "n2s_test_l0_g0", "elapsed_seconds": 1.0},
    }
    journal_path.write_text(
        json.dumps({
            "type": "completed", "module": "n2s_test_l0_g0",
            "checkpoint": checkpoint,
        }) + "\n" + '{"type":"completed","module":',
        encoding="utf-8",
    )
    restored = _load_checkpoint(
        state_path, journal_path, version="Yosys test", top="n2s_test",
        manifest_hash="manifest", configuration={"neurons_per_partition": 2},
    )
    assert restored["n2s_test_l0_g0"] == checkpoint

    state["completed"] = restored
    _write_checkpoint(state_path, journal_path, state)
    assert json.loads(state_path.read_text(encoding="utf-8"))["completed"] == restored
    assert journal_path.read_text(encoding="utf-8") == ""
    again = _load_checkpoint(
        state_path, journal_path, version="Yosys test", top="n2s_test",
        manifest_hash="manifest", configuration={"neurons_per_partition": 2},
    )
    assert again == restored
