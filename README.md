# Neural2Silicon (N2S)

An experimental compiler for translating trained neural networks into hardware-oriented representations. The current milestone is model ingestion, a backend-neutral intermediate representation (IR), numerical validation and explicit weight quantization.

**Current status:** Phase 1 compiler foundation. PyTorch and a strict ONNX subset can be imported. N2S can validate and export IR graphs and quantize weights into a portable integer artifact. Digital RTL, analog SPICE and physical GDSII generation are not implemented yet.

## Goals

- Import supported PyTorch and ONNX models while preserving learned parameters.
- Represent operations, tensor shapes, weights, biases and connectivity in a portable IR.
- Validate graph structure and compare IR evaluation against reference frameworks.
- Quantize weights explicitly and report reconstruction error.
- Add separate digital (constant-specialized RTL) and analog (conductance/SPICE) backends.
- Eventually generate physical layouts using technology-specific PDKs.

## Supported model scope

The PyTorch frontend accepts torch.nn.Sequential models containing Linear, ReLU, Identity and Flatten. The ONNX frontend accepts Add, Flatten, Gemm, Identity, MatMul, Relu, Sigmoid and Tanh. Unsupported operators fail explicitly.

The NumPy evaluator currently supports Linear, Gemm, MatMul, Add, ReLU/Relu, Sigmoid, Tanh, Identity and Flatten for single-output graph nodes.

## Install

Python 3.10 or newer is recommended:

    python -m venv .venv
    # Windows PowerShell: .venv\Scripts\Activate.ps1
    # Linux/macOS: source .venv/bin/activate
    pip install -e ".[dev,pytorch,onnx]"

## Quick start

Create and export a deterministic example MLP:

    n2s demo --output output/demo

Import a supported ONNX model:

    n2s import-onnx model.onnx --output output/onnx-import

Quantize weights from an exported N2S graph:

    n2s quantize-ir output/demo/model.json --bits 8 --output output/quantized

Use one scale per tensor rather than per output channel:

    n2s quantize-ir output/demo/model.json --bits 8 --per-tensor

Run tests:

    pytest

The quantization command writes quantized_model.json (signed integer weights, scales and axis metadata) and quantization_report.json (per-parameter MSE, RMSE, maximum absolute error, relative L2 error and estimated weight-storage bits).

## Quantization scope and limitations

The current pass uses signed symmetric uniform quantization with nearest-even rounding. It supports per-tensor and per-channel scales and quantizes parameters marked with role="weight". Biases and runtime activations remain in their original representation. The dequantized graph helper reconstructs a floating approximation for error measurement; this is **not** integer-only inference and does not imply a hardware implementation.

The reported storage estimate counts weight integer bits only. It excludes scale metadata, packing/alignment overhead, bias storage, activation storage and accumulators.

## Design principles

1. No silent memory fallback: future hardwired digital mode must report how every parameter is implemented and reject unintended ROM/RAM inference.
2. Numerical transparency: quantization and approximation are explicit transformations with measurable error.
3. One shared IR: digital and analog backends consume the same validated graph.
4. Physical-design honesty: GDSII is meaningful only when generated against a compatible PDK and verified with its design rules.
5. Reproducibility: outputs record framework, shapes, dtypes and transformation settings.

## Roadmap

- [x] Repository and project skeleton
- [x] Backend-neutral IR and JSON/DOT export
- [x] Initial PyTorch Sequential frontend
- [x] Strict ONNX frontend for an initial operator subset
- [x] Structural IR validator and NumPy evaluator
- [x] Signed symmetric weight quantization and error report
- [ ] Activation calibration and fixed-point inference
- [ ] Bias/accumulator scale handling
- [ ] Digital constant-specialized Verilog backend
- [ ] Digital simulation and synthesis integration
- [ ] Analog conductance mapping and SPICE backend
- [ ] PDK-aware physical design and layout inspection

## Continuous integration

GitHub Actions installs development, PyTorch and ONNX extras, runs pytest, and compiles Python modules.

## Safety

Only load PyTorch checkpoints and Python model files from sources you trust. Python serialization can execute code during loading. Prefer state dictionaries with a separately defined model architecture.
