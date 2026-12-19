"""Constant-specialized SystemVerilog generation for fixed-point N2S models."""
from __future__ import annotations

import re
from pathlib import Path

from n2s.fixedpoint import FixedPointModel


def _identifier(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_]", "_", value) or "n2s_model"
    return "n2s_" + result if result[0].isdigit() else result


def _literal(width: int, value: int) -> str:
    if width <= 0:
        raise ValueError("Literal width must be positive.")
    digits = (width + 3) // 4
    return f"{width}'sh{(int(value) & ((1 << width) - 1)):0{digits}x}"


def _unsigned_literal(width: int, value: int) -> str:
    if width <= 0 or value < 0 or value >= (1 << width):
        raise ValueError(f"Value {value} does not fit in unsigned {width}-bit literal.")
    digits = (width + 3) // 4
    return f"{width}'h{value:0{digits}x}"




def _csd_terms(value: int) -> list[tuple[int, int]]:
    """Return signed-digit terms (coefficient, shift) for an integer constant.

    Canonical signed digits use only -1, 0 and +1, with no adjacent non-zero
    digits. This limits the number of add/subtract operations for a constant.
    """
    if not isinstance(value, int):
        raise TypeError("CSD coefficients must be integers.")
    if value == 0:
        return []
    sign = -1 if value < 0 else 1
    magnitude = abs(value)
    terms: list[tuple[int, int]] = []
    shift = 0
    while magnitude:
        digit = 0
        if magnitude & 1:
            digit = 2 - (magnitude & 3)
            magnitude -= digit
        if digit:
            terms.append((sign * digit, shift))
        magnitude >>= 1
        shift += 1
    return terms


def _constant_product_expression(input_name: str, coefficient: int) -> str:
    """Build a signed 16-bit shift/add expression for an INT8 input constant."""
    terms = _csd_terms(coefficient)
    if not terms:
        return "16'sd0"
    extended = f"$signed({{{{8{{{input_name}[7]}}}}, {input_name}}})"
    expression = ""
    for sign, shift in terms:
        term = extended if shift == 0 else f"({extended} <<< {shift})"
        if not expression:
            expression = term if sign > 0 else f"-{term}"
        else:
            expression += f" {'+' if sign > 0 else '-'} {term}"
    return expression

def _constant_q31_product_expression(input_name: str, multiplier: int) -> str:
    """Build an exact signed 64-bit product using a constant Q31 CSD multiplier."""
    if not isinstance(multiplier, int) or not 1 <= multiplier <= 0x7FFFFFFF:
        raise ValueError("Q31 multiplier must be a positive signed-31-bit integer.")
    terms = _csd_terms(multiplier)
    extended = f"$signed({{{{32{{{input_name}[31]}}}}, {input_name}}})"
    expression = ""
    for sign, shift in terms:
        term = extended if shift == 0 else f"({extended} <<< {shift})"
        if not expression:
            expression = term if sign > 0 else f"-{term}"
        else:
            expression += f" {'+' if sign > 0 else '-'} {term}"
    return expression



def _requantize_q31_assignments(
    product_name: str,
    exponent: int,
    output_name: str,
    prefix: str,
) -> list[str]:
    """Emit constant-shift round-to-nearest-even and signed INT8 saturation."""
    shift_amount = 31 - exponent
    magnitude = f"{prefix}_magnitude"
    quotient = f"{prefix}_quotient"
    rounded = f"{prefix}_rounded"
    lines = [
        f"    logic [63:0] {magnitude};",
        f"    logic [63:0] {quotient};",
        f"    logic [63:0] {rounded};",
        f"    assign {magnitude} = {product_name}[63] ? -{product_name} : {product_name};",
    ]
    if shift_amount > 0:
        round_up = f"{prefix}_round_up"
        lines.append(f"    logic {round_up};")
        lines.append(f"    assign {quotient} = {magnitude} >> {shift_amount};")
        if shift_amount == 1:
            lines.append(f"    assign {round_up} = {magnitude}[0] & {quotient}[0];")
        else:
            lines.append(
                f"    assign {round_up} = {magnitude}[{shift_amount - 1}] & "
                f"((|{magnitude}[{shift_amount - 2}:0]) | {quotient}[0]);"
            )
        lines.append(
            f"    assign {rounded} = {quotient} + "
            f"{{{{63{{1'b0}}}}, {round_up}}};"
        )
        overflow_condition = f"(|{rounded}[63:7])"
    else:
        left_shift = -shift_amount
        overflow = f"{prefix}_overflow"
        threshold = 127 >> left_shift
        lines.append(f"    logic {overflow};")
        lines.append(f"    assign {overflow} = {magnitude} > 64'd{threshold};")
        lines.append(f"    assign {quotient} = {magnitude} << {left_shift};")
        lines.append(f"    assign {rounded} = {quotient};")
        overflow_condition = f"({overflow} | (|{rounded}[63:7]))"
    lines.append(
        f"    assign {output_name} = {overflow_condition} ? "
        f"({product_name}[63] ? -8'sd127 : 8'sd127) : "
        f"({product_name}[63] ? -$signed({rounded}[7:0]) : "
        f"$signed({rounded}[7:0]));"
    )
    return lines


def _validate_model(model: FixedPointModel) -> tuple[int, int]:
    if (model.weight_bits, model.activation_bits, model.accumulator_bits) != (8, 8, 32):
        raise NotImplementedError("RTL requires INT8 weights/activations and INT32 accumulators.")
    if len(model.graph.inputs) != 1 or len(model.graph.outputs) != 1:
        raise NotImplementedError("RTL requires one graph input and one graph output.")
    if len(model.layers) != len(model.graph.nodes) or not model.layers:
        raise ValueError("Fixed-point layers do not match a non-empty graph.")

    input_shape = model.graph.inputs[0].shape
    output_shape = model.graph.outputs[0].shape
    if len(input_shape) != 2 or len(output_shape) != 2:
        raise NotImplementedError("RTL currently requires rank-2 [batch, features] tensors.")
    if input_shape[0] not in (None, 1) or output_shape[0] not in (None, 1):
        raise NotImplementedError("Generated RTL processes one sample per combinational evaluation.")
    if not isinstance(input_shape[1], int) or input_shape[1] <= 0:
        raise ValueError("Input feature dimension must be a known positive integer.")
    if not isinstance(output_shape[1], int) or output_shape[1] <= 0:
        raise ValueError("Output feature dimension must be a known positive integer.")

    feature_count = int(input_shape[1])
    current_value = model.input_name
    for index, layer in enumerate(model.layers):
        if layer.input_name != current_value:
            raise NotImplementedError("RTL requires a strictly sequential graph.")
        if not model.graph.nodes[index].outputs or layer.output_name != model.graph.nodes[index].outputs[0]:
            raise ValueError(f"Layer output mismatch for {layer.node_name!r}.")

        if layer.op_type == "Linear":
            if layer.weight is None:
                raise ValueError(f"Linear layer {layer.node_name!r} has no quantized weights.")
            weight = layer.weight
            if len(weight.shape) != 2 or weight.axis != 0:
                raise NotImplementedError("Linear weights must be rank-2 and quantized per output channel.")
            out_features, in_features = weight.shape
            if in_features != feature_count:
                raise ValueError(f"Linear layer {layer.node_name!r} input width mismatch.")
            if len(weight.values) != out_features or len(weight.scales) != out_features:
                raise ValueError(f"Quantized weight metadata is inconsistent in {layer.node_name!r}.")
            if layer.bias_int32 is None or len(layer.bias_int32) != out_features:
                raise ValueError(f"INT32 bias vector is missing or malformed in {layer.node_name!r}.")
            if len(layer.requant_multipliers or []) != out_features or len(layer.requant_shifts or []) != out_features:
                raise ValueError(f"Q31 constants are malformed in {layer.node_name!r}.")
            for row in weight.values:
                if not isinstance(row, list) or len(row) != in_features:
                    raise ValueError(f"Quantized weight matrix is malformed in {layer.node_name!r}.")
                if any(not isinstance(value, int) or not -127 <= value <= 127 for value in row):
                    raise ValueError("RTL weights must be in the symmetric INT8 range [-127, 127].")
            if any(not isinstance(value, int) or not -(1 << 31) <= value < (1 << 31) for value in layer.bias_int32):
                raise ValueError("RTL biases must fit signed INT32.")
            for output_index, row in enumerate(weight.values):
                contribution_bound = 127 * sum(abs(value) for value in row)
                bias_value = layer.bias_int32[output_index]
                if (
                    bias_value + contribution_bound > (1 << 31) - 1
                    or bias_value - contribution_bound < -(1 << 31)
                ):
                    raise OverflowError(
                        f"INT32 accumulator may overflow for neuron {output_index} "
                        f"in layer {layer.node_name!r} with an in-range INT8 input."
                    )
            for multiplier, exponent in zip(layer.requant_multipliers, layer.requant_shifts):
                if not isinstance(multiplier, int) or not 1 <= multiplier <= 0x7FFFFFFF:
                    raise ValueError("Q31 multipliers must be positive signed-31-bit integers.")
                if not isinstance(exponent, int) or not -32 <= exponent <= 63:
                    raise NotImplementedError("Q31 exponent outside supported RTL shift range [-32, 63].")
            feature_count = out_features

        elif layer.op_type in ("ReLU", "Identity", "Flatten"):
            if layer.op_type == "Flatten":
                attrs = layer.attributes or {}
                start = int(attrs.get("start_dim", 1))
                end = int(attrs.get("end_dim", -1))
                if end < 0:
                    end += 2
                if (start, end) != (1, 1):
                    raise NotImplementedError("RTL only supports Flatten that preserves a rank-2 feature vector.")
            if len(layer.requant_multipliers or []) != 1 or len(layer.requant_shifts or []) != 1:
                raise ValueError(f"Scalar Q31 constants are invalid in {layer.node_name!r}.")
            if not 1 <= layer.requant_multipliers[0] <= 0x7FFFFFFF:
                raise ValueError(f"Invalid Q31 multiplier in {layer.node_name!r}.")
            if not -32 <= layer.requant_shifts[0] <= 63:
                raise NotImplementedError("Q31 exponent outside supported RTL shift range [-32, 63].")
        else:
            raise NotImplementedError(f"RTL does not support operation {layer.op_type!r}.")
        current_value = layer.output_name

    if current_value != model.output_name:
        raise NotImplementedError("Final fixed-point tensor does not match graph output.")
    if feature_count != int(output_shape[1]):
        raise ValueError("Generated output width does not match graph output width.")
    return int(input_shape[1]), feature_count


def generate_verilog(model: FixedPointModel, module_name: str = "n2s_model") -> str:
    """Generate combinational SystemVerilog; feature zero occupies the least-significant byte."""
    input_features, output_features = _validate_model(model)
    module = _identifier(module_name)
    lines = [
        "// Generated by Neural2Silicon. Do not edit by hand.",
        f"// Model: {_identifier(model.graph.name)}",
        "// Combinational, single-sample, constant-specialized INT8 datapath.",
        "// Feature 0 is in bits [7:0]; feature i is in bits [8*i +: 8].",
        "// Weights and biases are RTL literals; no weight ROM/RAM or $readmem* is generated.",
        f"module {module} (",
        f"    input  logic signed [{input_features * 8 - 1}:0] in_data,",
        f"    output logic signed [{output_features * 8 - 1}:0] out_data",
        ");",
        "",
    ]

    previous = []
    for feature in range(input_features):
        name = f"input_feature_{feature}"
        low = feature * 8
        lines.append(f"    logic signed [7:0] {name};")
        lines.append(
            f"    assign {name} = ($signed(in_data[{low} +: 8]) == -8'sd128) ? "
            f"-8'sd127 : $signed(in_data[{low} +: 8]);"
        )
        previous.append(name)
    lines.append("")

    for layer_index, layer in enumerate(model.layers):
        output_count = layer.weight.shape[0] if layer.op_type == "Linear" else len(previous)
        current = []
        for output in range(output_count):
            output_name = f"layer_{layer_index}_feature_{output}"
            lines.append(f"    logic signed [7:0] {output_name};")
            current.append(output_name)

        if layer.op_type == "Linear":
            for output in range(output_count):
                products = []
                for input_index in range(len(previous)):
                    product_name = f"layer_{layer_index}_neuron_{output}_product_{input_index}"
                    weight_value = layer.weight.values[output][input_index]
                    lines.append(f"    logic signed [15:0] {product_name};")
                    lines.append(
                        f"    // CSD coefficient {weight_value}; trained weight embedded as shift/add logic."
                    )
                    lines.append(
                        f"    assign {product_name} = "
                        f"{_constant_product_expression(previous[input_index], weight_value)};"
                    )
                    products.append(product_name)

                accumulator_name = f"layer_{layer_index}_neuron_{output}_accumulator"
                lines.append(f"    logic signed [31:0] {accumulator_name};")
                terms = [
                    _literal(32, layer.bias_int32[output]),
                    *[f"{{{{16{{{name}[15]}}}}, {name}}}" for name in products],
                ]
                lines.append(f"    assign {accumulator_name} = {' + '.join(terms)};")
                multiplier = layer.requant_multipliers[output]
                product_name = f"layer_{layer_index}_neuron_{output}_q31_product"
                lines.append(f"    logic signed [63:0] {product_name};")
                lines.append(
                    f"    assign {product_name} = "
                    f"{_constant_q31_product_expression(accumulator_name, multiplier)};"
                )
                lines.extend(_requantize_q31_assignments(
                    product_name, layer.requant_shifts[output], current[output],
                    f"layer_{layer_index}_neuron_{output}_requant",
                ))
        else:
            multiplier = layer.requant_multipliers[0]
            exponent = layer.requant_shifts[0]
            for output in range(output_count):
                pre_name = f"layer_{layer_index}_feature_{output}_pre"
                lines.append(f"    logic signed [7:0] {pre_name};")
                if layer.op_type == "ReLU":
                    lines.append(
                        f"    assign {pre_name} = ({previous[output]} < 8'sd0) ? "
                        f"8'sd0 : {previous[output]};"
                    )
                else:
                    lines.append(f"    assign {pre_name} = {previous[output]};")
                extended_name = f"{pre_name}_extended"
                product_name = f"layer_{layer_index}_feature_{output}_q31_product"
                lines.append(f"    logic signed [31:0] {extended_name};")
                lines.append(
                    f"    assign {extended_name} = {{{{24{{{pre_name}[7]}}}}, {pre_name}}};"
                )
                lines.append(f"    logic signed [63:0] {product_name};")
                lines.append(
                    f"    assign {product_name} = "
                    f"{_constant_q31_product_expression(extended_name, multiplier)};"
                )
                lines.extend(_requantize_q31_assignments(
                    product_name, exponent, current[output],
                    f"layer_{layer_index}_feature_{output}_requant",
                ))
        lines.append("")
        previous = current

    for feature, name in enumerate(previous):
        low = feature * 8
        lines.append(f"    assign out_data[{low} +: 8] = {name};")
    lines.extend(["endmodule", ""])
    return "\n".join(lines)


def export_verilog(
    model: FixedPointModel,
    path: str | Path,
    *,
    module_name: str = "n2s_model",
) -> Path:
    """Write generated SystemVerilog to a file and return its path."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(generate_verilog(model, module_name), encoding="utf-8")
    return destination
