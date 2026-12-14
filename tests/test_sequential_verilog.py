import shutil
import subprocess

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn

from n2s.backend.sequential import generate_sequential_verilog
from n2s.fixedpoint import compile_fixed_point
from n2s.frontend.pytorch import from_pytorch


def make_fixed_model():
    torch.manual_seed(31)
    model = nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 2)).eval()
    graph = from_pytorch(model, torch.randn(1, 4))
    return compile_fixed_point(graph, torch.randn(128, 4))


def test_sequential_rtl_has_one_weight_product_per_neuron():
    fixed = make_fixed_model()
    source = generate_sequential_verilog(fixed, "sequential_demo")
    assert "module n2s_sequential_demo (" in source
    assert "input  logic clk" in source
    assert "output logic out_valid" in source
    assert "feature_index" in source
    assert "layer_0_neuron_0_weight" in source
    assert "layer_0_neuron_0_product" in source
    assert "layer_0_neuron_0_accumulator" in source
    assert "layer_0_neuron_4_product" in source
    assert "layer_2_neuron_0_product" in source
    assert "rom" not in source.lower()
    assert "$readmem" not in source


@pytest.mark.skipif(
    shutil.which("iverilog") is None or shutil.which("vvp") is None,
    reason="Icarus Verilog is required for RTL simulation",
)
def test_sequential_rtl_matches_fixedpoint_reference(tmp_path):
    fixed = make_fixed_model()
    source = generate_sequential_verilog(fixed, "n2s_seq_dut")
    rtl_path = tmp_path / "sequential.sv"
    rtl_path.write_text(source, encoding="utf-8")

    samples = np.random.default_rng(19).integers(-127, 128, size=(12, 4), dtype=np.int16)
    expected = []
    packed_inputs = []
    for row in samples:
        packed_inputs.append(sum((int(value) & 0xff) << (8 * i) for i, value in enumerate(row)))
        result = fixed.run_quantized(row.reshape(1, -1))[0]
        expected.append(sum((int(value) & 0xff) << (8 * i) for i, value in enumerate(result)))

    tb = [
        "module tb;",
        "  logic clk = 0;",
        "  logic rst_n = 0;",
        "  logic start = 0;",
        "  logic signed [31:0] in_data;",
        "  wire ready;",
        "  wire out_valid;",
        "  wire signed [15:0] out_data;",
        "  n2s_seq_dut dut(.clk(clk), .rst_n(rst_n), .start(start), .in_data(in_data), .ready(ready), .out_valid(out_valid), .out_data(out_data));",
        "  always #5 clk = ~clk;",
        "  initial begin",
        "    repeat (2) @(negedge clk);",
        "    rst_n = 1;",
    ]
    for packed in packed_inputs:
        tb.extend([
            "    wait (ready);",
            "    @(negedge clk);",
            f"    in_data = 32'h{packed:08x};",
            "    start = 1;",
            "    @(negedge clk);",
            "    start = 0;",
            "    wait (out_valid);",
            "    #1;",
            '    $display("N2S:%04h", out_data);',
        ])
    tb.extend(["    $finish;", "  end", "endmodule", ""])
    tb_path = tmp_path / "tb.sv"
    tb_path.write_text("\n".join(tb), encoding="utf-8")

    executable = tmp_path / "sequential.vvp"
    compile_result = subprocess.run(
        ["iverilog", "-g2012", "-s", "tb", "-o", str(executable), str(rtl_path), str(tb_path)],
        check=False, capture_output=True, text=True,
    )
    assert compile_result.returncode == 0, (
        "Icarus Verilog compilation failed:\\n"
        + compile_result.stdout + "\\n" + compile_result.stderr
    )
    run = subprocess.run(
        ["vvp", str(executable)], check=True, capture_output=True, text=True, timeout=30,
    )
    actual = [
        int(line.split("N2S:", 1)[1], 16)
        for line in run.stdout.splitlines()
        if "N2S:" in line
    ]
    assert actual == expected
