import shutil
import subprocess

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn

from n2s.backend.verilog import (
    _constant_product_expression,
    _constant_q31_product_expression,
    _requantize_q31_assignments,
    _csd_terms,
    export_verilog,
    generate_verilog,
)
from n2s.fixedpoint import compile_fixed_point
from n2s.frontend.pytorch import from_pytorch


def make_fixed_model():
    torch.manual_seed(31)
    model = nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 2)).eval()
    graph = from_pytorch(model, torch.randn(1, 4))
    return compile_fixed_point(graph, torch.randn(128, 4))


def test_verilog_embeds_weights_as_constant_arithmetic():
    fixed = make_fixed_model()
    source = generate_verilog(fixed, "demo_mlp")
    code = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("//"))
    assert "module demo_mlp (" in source
    assert "input  logic signed [31:0] in_data" in source
    assert "output logic signed [15:0] out_data" in source
    assert "_requant_rounded" in source
    assert "n2s_requantize_q31" not in source
    assert "logic signed [63:0] layer_0_neuron_0_q31_product" in source
    assert "[127:0]" not in source
    assert "128'd" not in source
    assert "logic signed [31:0] layer_0_neuron_0_accumulator" in source
    assert "$readmem" not in code
    assert "rom" not in code.lower()
    assert "ram" not in code.lower()
    value = fixed.layers[0].weight.values[0][0]
    product_line = next(
        line for line in source.splitlines()
        if "assign layer_0_neuron_0_product_0 =" in line
    )
    assert f"CSD coefficient {value}" in source
    assert "<<<" in product_line or abs(value) <= 1
    assert " * " not in product_line


def test_verilog_relu_and_identity_are_combinational():
    model = nn.Sequential(
        nn.Linear(3, 3), nn.ReLU(), nn.Identity(), nn.Linear(3, 2)
    ).eval()
    graph = from_pytorch(model, torch.randn(1, 3))
    fixed = compile_fixed_point(graph, torch.randn(64, 3))
    source = generate_verilog(fixed)
    assert "layer_1_feature_0_pre" in source
    assert "? 8'sd0 :" in source
    assert "module n2s_model (" in source


def test_verilog_rejects_non_rank_two_models():
    fixed = make_fixed_model()
    fixed.graph.inputs[0].shape = [None, 2, 2]
    with pytest.raises(NotImplementedError, match="rank-2"):
        generate_verilog(fixed)


def test_verilog_rejects_unsupported_flatten():
    fixed = make_fixed_model()
    fixed.layers[1].op_type = "Flatten"
    fixed.layers[1].attributes = {"start_dim": 1, "end_dim": 0}
    with pytest.raises(NotImplementedError, match="Flatten"):
        generate_verilog(fixed)


def test_export_verilog_creates_parent_directories(tmp_path):
    fixed = make_fixed_model()
    destination = tmp_path / "rtl" / "model.sv"
    result = export_verilog(fixed, destination, module_name="N2S Demo")
    assert result == destination
    assert result.exists()
    assert "module N2S_Demo (" in result.read_text(encoding="utf-8")


@pytest.mark.skipif(
    shutil.which("iverilog") is None or shutil.which("vvp") is None,
    reason="Icarus Verilog is required for RTL simulation",
)
def test_rtl_simulation_matches_fixedpoint_reference(tmp_path):
    fixed = make_fixed_model()
    rtl_path = export_verilog(fixed, tmp_path / "model.sv", module_name="n2s_dut")
    samples = np.random.default_rng(19).normal(size=(16, 4)).astype(np.float32)
    quantized = fixed.quantize_input(samples)
    vectors = []
    expected = []
    for row in quantized:
        packed_input = sum((int(value) & 0xff) << (8 * index) for index, value in enumerate(row))
        output_row = fixed.run_quantized(row.reshape(1, -1))[0]
        packed_output = sum((int(value) & 0xff) << (8 * index) for index, value in enumerate(output_row))
        vectors.append(packed_input)
        expected.append(packed_output)

    testbench = [
        "module tb;",
        "  logic signed [31:0] in_data;",
        "  wire signed [15:0] out_data;",
        "  n2s_dut dut (.in_data(in_data), .out_data(out_data));",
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
    executable = tmp_path / "simulation.vvp"
    subprocess.run(
        ["iverilog", "-g2012", "-s", "tb", "-o", str(executable), str(rtl_path), str(tb_path)],
        check=True, capture_output=True, text=True,
    )
    run = subprocess.run(
        ["vvp", str(executable)], check=True, capture_output=True, text=True,
    )
    actual = [
        int(line.split("N2S:", 1)[1], 16)
        for line in run.stdout.splitlines()
        if "N2S:" in line
    ]
    assert actual == expected


def test_verilog_rejects_possible_int32_accumulator_overflow():
    fixed = make_fixed_model()
    fixed.layers[0].weight.values[0] = [1, 0, 0, 0]
    fixed.layers[0].bias_int32[0] = (1 << 31) - 1
    with pytest.raises(OverflowError, match="INT32 accumulator may overflow"):
        generate_verilog(fixed)



@pytest.mark.parametrize("value", list(range(-127, 128)))
def test_csd_terms_reconstruct_all_symmetric_int8_weights(value):
    terms = _csd_terms(value)
    reconstructed = sum(digit * (1 << shift) for digit, shift in terms)
    assert reconstructed == value
    assert all(digit in (-1, 1) for digit, _shift in terms)
    shifts = [shift for _digit, shift in terms]
    assert all(right - left > 1 for left, right in zip(shifts, shifts[1:]))


def test_constant_product_expression_handles_zero_and_signed_weights():
    assert _constant_product_expression("sample", 0) == "16'sd0"
    assert "<<<" not in _constant_product_expression("sample", 1)
    assert "-" in _constant_product_expression("sample", -127)
    assert "*" not in _constant_product_expression("sample", 127)

@pytest.mark.parametrize(
    "multiplier",
    [1, 0x40000000, 0x7FFFFFFF, 0x53646A53, 0x668226DD, 0x1234567],
)
def test_q31_multiplier_expression_is_exact_constant_csd(multiplier):
    terms = _csd_terms(multiplier)
    assert sum(digit * (1 << shift) for digit, shift in terms) == multiplier
    assert all(digit in (-1, 1) for digit, _shift in terms)
    expression = _constant_q31_product_expression("accumulator", multiplier)
    assert "*" not in expression
    assert "accumulator[31]" in expression
    assert "accumulator" in expression


def test_verilog_specializes_q31_multipliers_and_rounding_before_requantization():
    fixed = make_fixed_model()
    source = generate_verilog(fixed, "n2s_q31_demo")
    assert "_q31_product" in source
    assert "_requant_rounded" in source
    assert "n2s_requantize_q31_product" not in source
    assert "shift_amount" not in source
    assert "* $signed({32'd0, multiplier})" not in source


@pytest.mark.parametrize(
    ("exponent", "expected_shift"),
    [(63, -32), (32, -1), (31, 0), (30, 1), (1, 30), (-7, 38), (-8, 39), (-32, 63)],
)
def test_q31_requantization_uses_compile_time_shift_and_ties_to_even(
    exponent, expected_shift
):
    lines = _requantize_q31_assignments("q31_product", exponent, "result", "test")
    source = "\\n".join(lines)
    assert f">> {expected_shift}" in source if expected_shift > 0 else True
    if expected_shift > 1:
        assert f"[{expected_shift - 1}]" in source
        assert f"[{expected_shift - 2}:0]" in source
        assert "test_quotient[0]" in source
    elif expected_shift == 1:
        assert "test_magnitude[0] & test_quotient[0]" in source
    else:
        left_shift = -expected_shift
        assert f"<< {left_shift}" in source
        assert "test_overflow" in source

