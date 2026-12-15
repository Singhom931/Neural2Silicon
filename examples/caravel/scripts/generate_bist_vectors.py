#!/usr/bin/env python3
"""Generate model-specific Verilog BIST vectors from the N2S INT8 reference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from n2s.export import load_json
from n2s.fixedpoint import compile_fixed_point


BIST_INPUTS = np.asarray(
    [
        [0, 0, 0, 0],
        [1, 2, 3, 4],
        [-1, -2, -3, -4],
        [127, 127, 127, 127],
        [-127, -127, -127, -127],
        [20, -40, 60, -80],
        [-127, 0, 127, 0],
        [0, 127, -127, 1],
    ],
    dtype=np.int8,
)


def _pack_int8(values: np.ndarray) -> int:
    packed = 0
    for index, value in enumerate(np.asarray(values).reshape(-1)):
        packed |= (int(value) & 0xFF) << (8 * index)
    return packed


def _emit_case_function(name: str, width: int, values: list[int]) -> str:
    digits = width // 4
    lines = [
        f"function [{width - 1}:0] {name};",
        "    input [2:0] index;",
        "    begin",
        "        case (index)",
    ]
    for index, value in enumerate(values):
        lines.append(f"            3'd{index}: {name} = {width}'h{value:0{digits}X};")
    lines.extend(
        [
            f"            default: {name} = {width}'h{values[-1]:0{digits}X};",
            "        endcase",
            "    end",
            "endfunction",
        ]
    )
    return "\n".join(lines)


def generate_bist_vectors(
    model_path: str | Path,
    calibration_path: str | Path,
) -> tuple[str, dict[str, object]]:
    graph = load_json(model_path)
    if len(graph.inputs) != 1 or len(graph.outputs) != 1:
        raise ValueError("Caravel BIST currently supports one model input and one output.")
    input_shape = graph.inputs[0].shape
    output_shape = graph.outputs[0].shape
    if len(input_shape) != 2 or input_shape[-1] != 4:
        raise ValueError(
            "Caravel BIST packs exactly four INT8 input features; "
            f"model input shape is {input_shape!r}."
        )
    if len(output_shape) != 2 or output_shape[-1] != 2:
        raise ValueError(
            "Caravel BIST packs exactly two INT8 output features; "
            f"model output shape is {output_shape!r}."
        )

    calibration = np.load(calibration_path, allow_pickle=False)
    fixed = compile_fixed_point(graph, calibration)
    expected = np.asarray(fixed.run_quantized(BIST_INPUTS), dtype=np.int8)
    if expected.shape != (len(BIST_INPUTS), 2):
        raise ValueError(f"Expected BIST output shape {(len(BIST_INPUTS), 2)}, got {expected.shape}.")

    packed_inputs = [_pack_int8(row) for row in BIST_INPUTS]
    packed_outputs = [_pack_int8(row) for row in expected]
    source = (
        "// Generated from the exact fixed-point model passed to generate_bist_vectors.py.\n"
        + _emit_case_function("bist_input_vector", 32, packed_inputs)
        + "\n\n"
        + _emit_case_function("bist_expected_output", 16, packed_outputs)
        + "\n"
    )
    report = {
        "schema": "n2s.caravel-bist-vectors/v1",
        "model": graph.name,
        "weight_bits": fixed.weight_bits,
        "activation_bits": fixed.activation_bits,
        "accumulator_bits": fixed.accumulator_bits,
        "input_vectors_int8": BIST_INPUTS.astype(int).tolist(),
        "expected_outputs_int8": expected.astype(int).tolist(),
        "packed_inputs_hex": [f"0x{value:08X}" for value in packed_inputs],
        "packed_outputs_hex": [f"0x{value:04X}" for value in packed_outputs],
        "packing": "feature 0 is least-significant byte",
        "count": len(BIST_INPUTS),
    }
    return source, report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    source, report = generate_bist_vectors(args.model, args.calibration)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(source, encoding="utf-8")
    report_path = args.report or args.output.with_suffix(".json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "report": str(report_path), **report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
