# Neural2Silicon (N2S)

An experimental compiler for translating trained neural networks into hardware-oriented representations. The initial milestone is a reliable model importer and backend-neutral intermediate representation (IR), shared by future digital and analog backends.

> **Current status:** Phase 1 foundation. PyTorch model ingestion, IR export and numerical checking are implemented. No RTL, SPICE netlist or silicon layout is generated yet.

## Goals

- Import supported PyTorch models and preserve their learned parameters.
- Represent operations, tensor shapes, weights, biases and connectivity in a portable IR.
- Validate the IR against the source model on supplied test inputs.
- Add separate digital (constant-specialized RTL) and analog (conductance/SPICE) backends.
- Eventually generate physical layouts using technology-specific PDKs.

## Initial supported model scope

The first frontend accepts `torch.nn.Sequential` models containing:

- `torch.nn.Linear`
- `torch.nn.ReLU`
- `torch.nn.Identity`
- `torch.nn.Flatten` (batch dimension preserved)

Unsupported modules fail explicitly rather than being silently approximated. The importer uses an example input to infer non-batch dimensions; the leading dimension of batched inputs is marked dynamic in the IR. Parameters are copied from the source model and represented in their original numeric dtype. Quantization is a separate future compiler pass.

## Install

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# Linux/macOS:
source .venv/bin/activate

pip install -e ".[dev,pytorch]"
```

## Quick start

```bash
n2s demo --output output/demo
pytest
```

The demo is an MLP with dimensions `8 → 16 → 8 → 2` (298 trainable parameters). It writes:

- `model.json`: machine-readable N2S IR, including extracted parameters.
- `model.dot`: Graphviz graph source.
- `summary.txt`: concise model summary.
- `validation.json`: numerical comparison against the original PyTorch model.

You can render the graph with Graphviz, for example `dot -Tsvg output/demo/model.dot -o model.svg`.

## Python API

```python
import torch
from torch import nn
from n2s.frontend.pytorch import from_pytorch
from n2s.validation import compare_outputs

model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 2)).eval()
example = torch.randn(1, 8)
graph = from_pytorch(model, example)
result = compare_outputs(model, graph, torch.randn(4, 8))
print(result)
```

## Design principles

1. **No silent memory fallback:** future hardwired digital mode must report how every parameter is implemented and reject unintended ROM/RAM inference.
2. **Numerical transparency:** quantization and approximation are explicit transformations with measurable error.
3. **One shared IR:** digital and analog backends consume the same validated graph.
4. **Physical-design honesty:** GDSII is meaningful only when generated against a compatible PDK and verified with its design rules.
5. **Reproducibility:** outputs record framework, shapes, dtypes and transformation settings.

## Roadmap

- [x] Repository and project skeleton
- [x] Backend-neutral IR and JSON/DOT export
- [x] Initial PyTorch `Sequential` frontend
- [x] NumPy evaluator and numerical output comparison
- [ ] ONNX frontend
- [ ] Explicit fixed-point / INT8 quantization pass
- [ ] Digital constant-specialized Verilog backend
- [ ] Digital simulation and synthesis integration
- [ ] Analog conductance mapping and SPICE backend
- [ ] PDK-aware physical design and layout inspection

## Safety

Only load PyTorch checkpoints and Python model files from sources you trust. Python serialization can execute code during loading. Prefer state dictionaries with a separately defined model architecture.
