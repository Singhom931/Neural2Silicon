"""N2S command line."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _write_graph(graph, output_dir: str) -> None:
    from n2s.export import export_dot, export_json, export_summary
    from n2s.ir import validate_graph
    validate_graph(graph)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    export_json(graph, destination / "model.json")
    export_dot(graph, destination / "model.dot")
    export_summary(graph, destination / "summary.txt")


def _demo(output_dir: str) -> int:
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise SystemExit("Install PyTorch with: pip install -e '.[pytorch]'") from exc
    from n2s.frontend.pytorch import from_pytorch
    from n2s.validation import compare_outputs
    torch.manual_seed(7)
    model = nn.Sequential(
        nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 2)
    ).eval()
    graph = from_pytorch(model, torch.randn(1, 8), model_name="n2s_demo_mlp")
    _write_graph(graph, output_dir)
    result = compare_outputs(model, graph, torch.randn(5, 8))
    destination = Path(output_dir)
    (destination / "validation.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(graph.summary())
    print(f"\nNumerical validation: {result}")
    print(f"\nArtifacts written to: {destination.resolve()}")
    return 0 if result["passed"] else 1


def _import_onnx(model_path: str, output_dir: str) -> int:
    from n2s.frontend.onnx import from_onnx
    graph = from_onnx(model_path)
    _write_graph(graph, output_dir)
    print(graph.summary())
    print(f"\nONNX import successful. Artifacts written to: {Path(output_dir).resolve()}")
    return 0


def _quantize_ir(model_path: str, output_dir: str, bits: int, per_channel: bool) -> int:
    from n2s.export import load_json
    from n2s.quantization import quantize_graph_weights
    graph = load_json(model_path)
    quantized = quantize_graph_weights(graph, bits=bits, per_channel=per_channel)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "quantized_model.json").write_text(
        json.dumps(quantized.to_dict(), indent=2), encoding="utf-8"
    )
    (destination / "quantization_report.json").write_text(
        json.dumps(quantized.report(), indent=2), encoding="utf-8"
    )
    print(json.dumps(quantized.report(), indent=2))
    print(f"\nQuantized artifacts written to: {destination.resolve()}")
    return 0


def _fixedpoint_ir(model_path: str, calibration_path: str, output_dir: str) -> int:
    from n2s.export import load_json
    from n2s.fixedpoint import compile_fixed_point

    graph = load_json(model_path)
    loaded = np.load(calibration_path, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        try:
            batches = [loaded[key] for key in loaded.files]
        finally:
            loaded.close()
    else:
        batches = [loaded]
    fixed = compile_fixed_point(graph, batches)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "fixedpoint_model.json").write_text(
        json.dumps(fixed.to_dict(), indent=2), encoding="utf-8"
    )
    (destination / "fixedpoint_report.json").write_text(
        json.dumps(fixed.report(), indent=2), encoding="utf-8"
    )
    print(json.dumps(fixed.report(), indent=2))
    print(f"\nFixed-point artifacts written to: {destination.resolve()}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="n2s", description="Neural network to hardware compiler (early development)."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    demo = subparsers.add_parser("demo", help="compile a deterministic example MLP")
    demo.add_argument("--output", default="output/demo")
    onnx_parser = subparsers.add_parser("import-onnx", help="import a supported ONNX model")
    onnx_parser.add_argument("model", help="path to an ONNX model file")
    onnx_parser.add_argument("--output", default="output/onnx-import")
    quant_parser = subparsers.add_parser("quantize-ir", help="quantize weights in exported model.json")
    quant_parser.add_argument("model", help="path to N2S model.json")
    quant_parser.add_argument("--bits", type=int, default=8)
    quant_parser.add_argument("--per-tensor", action="store_true", help="use one scale per tensor")
    quant_parser.add_argument("--output", default="output/quantized")
    fixed_parser = subparsers.add_parser(
        "fixedpoint-ir", help="calibrate and compile an N2S graph into fixed-point inference"
    )
    fixed_parser.add_argument("model", help="path to N2S model.json")
    fixed_parser.add_argument("calibration", help="calibration .npy or .npz file")
    fixed_parser.add_argument("--output", default="output/fixedpoint")
    args = parser.parse_args()
    if args.command == "demo":
        raise SystemExit(_demo(args.output))
    if args.command == "import-onnx":
        raise SystemExit(_import_onnx(args.model, args.output))
    if args.command == "quantize-ir":
        raise SystemExit(_quantize_ir(args.model, args.output, args.bits, not args.per_tensor))
    if args.command == "fixedpoint-ir":
        raise SystemExit(_fixedpoint_ir(args.model, args.calibration, args.output))


if __name__ == "__main__":
    main()
