# Neural2Silicon (N2S)

An experimental compiler for translating trained neural networks into hardware-oriented representations. The current milestone is model ingestion, a backend-neutral intermediate representation (IR), and numerical validation shared by future digital and analog backends.

**Current status:** Phase 1 foundation. The PyTorch importer is implemented. A strict ONNX importer and graph validation are being added. No RTL, SPICE netlist or silicon layout is generated yet.

## Goals

- Import supported PyTorch and ONNX models while preserving learned parameters.
- Represent operations, tensor shapes, weights, biases and connectivity in a portable IR.
- Validate graph structure and compare IR evaluation against reference frameworks.
- Add separate digital (constant-specialized RTL) and analog (conductance/SPICE) backends.
- Eventually generate physical layouts using technology-specific PDKs.

## Initial supported model scope

The PyTorch frontend accepts torch.nn.Sequential models containing Linear, ReLU, Identity and Flatten. The batch dimension is dynamic in the IR, and Flatten supports selected start/end dimensions.

The ONNX frontend currently accepts Add, Flatten, Gemm, Identity, MatMul, Relu, Sigmoid and Tanh. Initializers are extracted as named IR parameters. Unsupported operators and custom domains fail explicitly; they are never silently skipped or approximated.

## Install

Python 3.10 or newer is recommended.

- Core and PyTorch: install the project with the dev and pytorch extras.
- ONNX support: also install the onnx extra.

For example: pip install -e ".[dev,pytorch,onnx]"

## Quick start

Run the deterministic PyTorch demo:

    n2s demo --output output/demo

Import a supported ONNX model:

    n2s import-onnx model.onnx --output output/onnx-import

Run the test suite:

    pytest

The demo writes model.json, model.dot, summary.txt and validation.json. Graphviz can render the DOT file to SVG using: dot -Tsvg output/demo/model.dot -o model.svg.

## Python API

    import torch
    from torch import nn
    from n2s.frontend.pytorch import from_pytorch
    from n2s.validation import compare_outputs

    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 2)).eval()
    example = torch.randn(1, 8)
    graph = from_pytorch(model, example)
    print(compare_outputs(model, graph, torch.randn(4, 8)))

For ONNX, use n2s.frontend.onnx.from_onnx with a ModelProto or model path, then evaluate supported operators with n2s.validation.evaluate_numpy.

## Design principles

1. **No silent memory fallback:** future hardwired digital mode must report how every parameter is implemented and reject unintended ROM/RAM inference.
2. **Numerical transparency:** quantization and approximation are explicit transformations with measurable error.
3. **One shared IR:** digital and analog backends consume the same validated graph.
4. **Physical-design honesty:** GDSII is meaningful only when generated against a compatible PDK and verified with its design rules.
5. **Reproducibility:** outputs record framework, shapes, dtypes and transformation settings.

## Roadmap

- [x] Repository and project skeleton
- [x] Backend-neutral IR and JSON/DOT export
- [x] Initial PyTorch Sequential frontend
- [x] NumPy evaluator and numerical output comparison
- [x] Structural IR validator
- [x] Initial ONNX frontend and import command
- [ ] Explicit fixed-point / INT8 quantization pass
- [ ] Digital constant-specialized Verilog backend
- [ ] Digital simulation and synthesis integration
- [ ] Analog conductance mapping and SPICE backend
- [ ] PDK-aware physical design and layout inspection

## Continuous integration

GitHub Actions installs the development, PyTorch and ONNX extras, runs pytest, and compiles the source and test modules.

## Safety

Only load PyTorch checkpoints and Python model files from sources you trust. Python serialization can execute code during loading. Prefer state dictionaries with a separately defined model architecture.
