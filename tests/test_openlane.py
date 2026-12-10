import json
import shutil
import subprocess

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn

from n2s.backend.openlane import generate_clocked_wrapper, prepare_sky130_design, run_openlane
from n2s.backend.verilog import export_verilog, generate_verilog
from n2s.fixedpoint import compile_fixed_point
from n2s.frontend.pytorch import from_pytorch


def make_fixed_model():
    torch.manual_seed(53)
    model = nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 2)).eval()
    graph = from_pytorch(model, torch.randn(1, 4))
    return compile_fixed_point(graph, torch.randn(128, 4))


def test_clocked_wrapper_has_expected_registered_interface():
    source = generate_clocked_wrapper(4, 2, core_module="n2s_core")
    assert "module n2s_sky130_top" in source
    assert "input  logic clk" in source
    assert "input  logic rst_n" in source
    assert "input  logic in_valid" in source
    assert "output logic out_valid" in source
    assert "input  logic signed [31:0] in_data" in source
    assert "output logic signed [15:0] out_data" in source
    assert "if (valid_reg)" in source
    assert "if (in_valid)" in source


def test_prepare_sky130_design_writes_config_sources_and_readme(tmp_path):
    fixed = make_fixed_model()
    core = export_verilog(fixed, tmp_path / "model.sv", module_name="n2s_core")
    design_dir = tmp_path / "sky130"
    report = prepare_sky130_design(core, design_dir, 4, 2, core_module="n2s_core")

    config = json.loads((design_dir / "config.json").read_text(encoding="utf-8"))
    assert config["DESIGN_NAME"] == "n2s_sky130_top"
    assert config["CLOCK_PORT"] == "clk"
    assert config["CLOCK_PERIOD"] == 100.0
    assert config["VERILOG_FILES"] == [
        "dir::src/n2s_core.sv",
        "dir::src/n2s_sky130_top.sv",
    ]
    assert config["pdk::sky130A"]["scl::sky130_fd_sc_hd"]["CLOCK_PERIOD"] == 100.0
    assert (design_dir / "src" / "n2s_core.sv").exists()
    assert (design_dir / "src" / "n2s_sky130_top.sv").exists()
    assert (design_dir / "README.md").exists()
    assert report["physical_design_run"] is False
    assert report["interface_latency_cycles"] == 1


def test_prepare_sky130_rejects_missing_core_module(tmp_path):
    core = tmp_path / "bad.sv"
    core.write_text("module other_core; endmodule\n", encoding="utf-8")
    with pytest.raises(ValueError, match="was not found"):
        prepare_sky130_design(core, tmp_path / "sky130", 4, 2, core_module="n2s_core")


def test_prepare_sky130_rejects_invalid_clock_and_utilization(tmp_path):
    core = tmp_path / "core.sv"
    core.write_text("module n2s_model; endmodule\n", encoding="utf-8")
    with pytest.raises(ValueError, match="clock_period_ns"):
        prepare_sky130_design(core, tmp_path / "clock", 2, 1, clock_period_ns=0)
    with pytest.raises(ValueError, match="core_utilization"):
        prepare_sky130_design(core, tmp_path / "util", 2, 1, core_utilization=90)


@pytest.mark.skipif(
    shutil.which("iverilog") is None or shutil.which("vvp") is None,
    reason="Icarus Verilog is required for wrapper simulation",
)
def test_clocked_sky130_wrapper_matches_fixedpoint_reference(tmp_path):
    fixed = make_fixed_model()
    core_path = export_verilog(fixed, tmp_path / "n2s_core.sv", module_name="n2s_core")
    design_dir = tmp_path / "sky130"
    prepare_sky130_design(core_path, design_dir, 4, 2, core_module="n2s_core")
    wrapper_path = design_dir / "src" / "n2s_sky130_top.sv"

    sample = np.random.default_rng(71).normal(size=(1, 4)).astype(np.float32)
    quantized = fixed.quantize_input(sample)[0]
    expected = fixed.run_quantized(quantized.reshape(1, -1))[0]
    packed_input = sum((int(value) & 0xff) << (8 * i) for i, value in enumerate(quantized))
    packed_output = sum((int(value) & 0xff) << (8 * i) for i, value in enumerate(expected))

    testbench = f"""module tb;
    logic clk = 1'b0;
    logic rst_n = 1'b0;
    logic in_valid = 1'b0;
    logic signed [31:0] in_data = '0;
    wire out_valid;
    wire signed [15:0] out_data;

    n2s_sky130_top dut (
        .clk(clk), .rst_n(rst_n), .in_valid(in_valid),
        .in_data(in_data), .out_valid(out_valid), .out_data(out_data)
    );

    always #5 clk = ~clk;

    initial begin
        #12;
        rst_n = 1'b1;
        @(negedge clk);
        in_data = 32'h{packed_input:08x};
        in_valid = 1'b1;
        @(negedge clk);
        in_valid = 1'b0;
        wait (out_valid === 1'b1);
        #1;
        $display("N2S:%04h", out_data);
        @(negedge clk);
        $finish;
    end
endmodule
"""
    tb_path = tmp_path / "tb.sv"
    tb_path.write_text(testbench, encoding="utf-8")
    executable = tmp_path / "wrapper.vvp"
    subprocess.run(
        [
            "iverilog", "-g2012", "-s", "tb", "-o", str(executable),
            str(core_path), str(wrapper_path), str(tb_path),
        ],
        check=True, capture_output=True, text=True,
    )
    result = subprocess.run(
        ["vvp", str(executable)], check=True, capture_output=True, text=True
    )
    observed = [
        int(line.split("N2S:", 1)[1], 16)
        for line in result.stdout.splitlines()
        if "N2S:" in line
    ]
    assert observed == [packed_output]



def test_run_openlane_uses_active_python_module_and_writes_log(tmp_path, monkeypatch):
    design_dir = tmp_path / "design"
    source_dir = design_dir / "src"
    source_dir.mkdir(parents=True)
    (design_dir / "config.json").write_text("{}", encoding="utf-8")
    (source_dir / "n2s_core.sv").write_text("module n2s_core; endmodule\n", encoding="utf-8")
    (source_dir / "n2s_sky130_top.sv").write_text("module n2s_sky130_top; endmodule\n", encoding="utf-8")

    monkeypatch.setattr("n2s.backend.openlane.importlib.util.find_spec", lambda name: object())
    observed = {}

    def fake_run(command, *, cwd, env, capture_output, text, check):
        observed["command"] = command
        observed["cwd"] = cwd
        return subprocess.CompletedProcess(command, 0, "OpenLane completed", "")

    monkeypatch.setattr("n2s.backend.openlane.subprocess.run", fake_run)
    report = run_openlane(design_dir, dockerized=True)

    assert observed["command"][1:4] == ["-m", "openlane", "--dockerized"]
    assert observed["command"][-2:] == ["Classic", str((design_dir / "config.json").resolve())]
    assert report["physical_design_run"] is True
    assert report["signoff_verified"] is False
    assert (design_dir / "openlane.log").read_text(encoding="utf-8") == "OpenLane completed"
