# Neural2Silicon (N2S)

An experimental compiler for translating trained neural networks into hardware-oriented representations. The current foundation includes model ingestion, a backend-neutral intermediate representation (IR), numerical validation, weight quantization, calibrated fixed-point inference and constant-specialized SystemVerilog generation.

**Current status:** N2S can import supported PyTorch and ONNX models, validate/export IR graphs, quantize weights, calibrate activations, run a restricted INT8/INT32 reference simulator and emit combinational SystemVerilog for supported sequential dense networks. Automated CI compiles and simulates generated RTL with Icarus Verilog and compares its outputs against the fixed-point reference. A Yosys integration synthesizes supported RTL into a technology-independent generic gate-level netlist. Analog SPICE and physical GDSII generation are not implemented.

## Goals

- Import supported PyTorch and ONNX models while preserving learned parameters.
- Represent operations, tensor shapes, weights, biases and connectivity in a portable IR.
- Validate graph structure and compare IR evaluation against reference frameworks.
- Quantize weights and activations explicitly and report numerical error.
- Generate digital RTL with learned weights and biases embedded as constants, without inferred weight ROM/RAM.
- Generate technology-independent gate-level netlists and generic synthesis reports.
- Add a separate analog conductance/SPICE backend.
- Eventually generate physical layouts using technology-specific PDKs.

## Supported model scope

The PyTorch frontend accepts torch.nn.Sequential models containing Linear, ReLU, Identity and Flatten. The ONNX frontend accepts Add, Flatten, Gemm, Identity, MatMul, Relu, Sigmoid and Tanh. Unsupported operators fail explicitly.

The fixed-point and initial SystemVerilog backends support strictly sequential, single-input/single-output dense graphs containing Linear, ReLU, Identity and shape-preserving Flatten. Generated RTL requires rank-2 [batch, features] tensors with known feature dimensions and processes one sample per combinational evaluation. It uses per-output-channel symmetric INT8 weights, symmetric INT8 activations, INT32 biases/accumulators and integer Q31 requantization. Unsupported graph shapes or operators fail explicitly.

## Install

Python 3.10 or newer is recommended:

    python -m venv .venv
    # Windows PowerShell: .venv\Scripts\Activate.ps1
    # Linux/macOS: source .venv/bin/activate
    pip install -e ".[dev,pytorch,onnx]"

The synthesis command additionally requires Yosys on PATH. CI installs Icarus Verilog and Yosys for verification.

## Quick start

Create and export a deterministic example MLP:

    n2s demo --output output/demo

Create representative calibration data (shape: batch x input_features):

    python -c "import numpy as np; np.save('calibration.npy', np.random.default_rng(7).normal(size=(512,8)).astype(np.float32))"

Generate a constant-specialized SystemVerilog module:

    n2s verilog-ir output/demo/model.json calibration.npy --module n2s_top --output output/verilog

Run generic logic synthesis:

    n2s synthesize-verilog output/verilog/model.sv --module n2s_top --output output/synthesis

The RTL-generation command writes:
- model.sv: combinational single-sample SystemVerilog with trained weights and biases embedded as arithmetic constants.
- fixedpoint_model.json: integer weights, INT32 biases, Q31 multipliers and activation-scale metadata.
- fixedpoint_report.json: calibrated activation ranges and fixed-point configuration.
- verilog_report.json: generated RTL scope and implementation metadata.

The synthesis command writes:
- synthesized_netlist.v and synthesized_netlist.json: technology-independent generic gate-level netlists.
- synthesis_report.json: generic cell counts and synthesis metadata.
- yosys.log: the full synthesis log.

The GitHub Actions workflow also builds a deterministic demo MLP, generates its RTL, synthesizes it with Yosys and uploads the resulting files as the n2s-demo-hardware commit artifact on successful runs.

The packed input/output buses place feature zero in bits [7:0], feature one in [15:8], and so on. Inputs are already quantized INT8 values. The circuit maps the unused -128 input code to -127 to match the symmetric range used by the fixed-point compiler.

The fixed-point Python API exposes FixedPointModel.predict for dequantized outputs and run_quantized for the integer-only datapath.

## Quantization and hardware limitations

The general weight-quantization pass uses signed symmetric uniform quantization with nearest-even rounding. It supports per-tensor and per-channel scales and quantizes parameters marked with role="weight".

The fixed-point simulator and RTL use signed INT8 weights and activations, INT32 biases and accumulators, and Q31 integer multipliers for requantization. Calibration is offline and currently uses symmetric min/max ranges.

The SystemVerilog backend emits constant multiplications, signed adder chains, combinational activation logic and Q31 requantization without weight ROM/RAM inference. RTL generation is validated by Icarus simulation against the fixed-point reference. Yosys synthesis produces technology-independent generic cells; generic cell counts are not a foundry-specific area estimate. No standard-cell mapping, timing, power, floorplanning, placement, routing, GDSII or fabricated-silicon result is claimed.

## Design principles

1. No silent memory fallback: every trained parameter in hardwired mode is emitted as a constant in the datapath; unsupported parameters are rejected.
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
- [x] Activation calibration and INT8/INT32 fixed-point reference inference
- [ ] Fixed-point export validation and per-layer accuracy diagnostics
- [x] Initial constant-specialized SystemVerilog backend
- [x] RTL compilation and simulation against the fixed-point reference
- [x] Generic logic synthesis and generic cell-count reporting
- [ ] Standard-cell mapping and PDK-aware physical design
- [ ] Analog conductance mapping and SPICE backend

## Continuous integration

GitHub Actions installs development, PyTorch and ONNX extras, runs unit tests, verifies generated RTL with Icarus simulation and Yosys synthesis, compiles Python modules, and builds/uploads a reproducible example RTL and generic netlist artifact.

## Safety

Only load PyTorch checkpoints and Python model files from sources you trust. Python serialization can execute code during loading. Prefer state dictionaries with a separately defined model architecture.
