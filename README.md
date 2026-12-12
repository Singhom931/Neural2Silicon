# Neural2Silicon (N2S)

An experimental compiler for translating trained neural networks into hardware-oriented representations. The current foundation includes model ingestion, a backend-neutral intermediate representation (IR), numerical validation, weight quantization, calibrated fixed-point inference, constant-specialized SystemVerilog generation and an initial SKY130 physical-design handoff.

**Current status:** N2S imports supported PyTorch and ONNX models, validates/export IR graphs, quantizes weights, calibrates activations, validates a restricted INT8/INT32 reference simulator with per-layer accuracy diagnostics, emits constant-specialized SystemVerilog, simulates RTL with Icarus Verilog, and synthesizes generic netlists with Yosys. Its SKY130A/OpenLane 2 flow has completed a baseline floorplan, placement, CTS, routing and GDS generation. The baseline run has clean routing/Magic/KLayout DRC, LVS and antenna checks, but still has max-fanout and slow-corner max-slew violations; full signoff is not verified. A SKY130 P+ poly resistor crossbar has also been simulated with the installed PDK `tt` model and compared with the floating-point IR. The active TIA and ReLU are still ideal behavioral abstractions. No fabricated-silicon result is claimed.

## Goals

- Import supported PyTorch and ONNX models while preserving learned parameters.
- Represent operations, tensor shapes, weights, biases and connectivity in a portable IR.
- Validate graph structure and compare IR evaluation against reference frameworks.
- Quantize weights and activations explicitly and report numerical error.
- Generate digital RTL with learned weights and biases embedded as constants, without inferred weight ROM/RAM.
- Generate technology-independent gate-level netlists and generic synthesis reports.
- Prepare clocked RTL and PDK-specific configuration for ASIC physical design.
- Build a PDK-calibrated analog conductance/device-model backend and transistor-level characterization flow.

## Supported model scope

The PyTorch frontend accepts torch.nn.Sequential models containing Linear, ReLU, Identity and Flatten. The ONNX frontend accepts Add, Flatten, Gemm, Identity, MatMul, Relu, Sigmoid and Tanh. Unsupported operators fail explicitly.

The fixed-point and initial SystemVerilog backends support strictly sequential, single-input/single-output dense graphs containing Linear, ReLU, Identity and shape-preserving Flatten. Generated RTL requires rank-2 [batch, features] tensors with known feature dimensions and processes one sample per combinational evaluation. It uses per-output-channel symmetric INT8 weights, symmetric INT8 activations, INT32 biases/accumulators and integer Q31 requantization. Unsupported graph shapes or operators fail explicitly.

The SKY130 handoff wraps that combinational core with input/output registers and a one-sample-per-cycle valid interface. It generates explicit PNR/signoff SDC constraints for the clock, assumed 20 ns I/O budgets, 33.4 fF output loads, clock uncertainty/transition and electrical design rules; the asynchronous reset is excluded from synchronous data-path timing. These I/O values are reference assumptions and must be replaced with the real system interface budget before treating signoff STA as product timing. The initial clock period is 100 ns, not a measured maximum frequency. The current physical experiment retains the six-sink CTS cluster and fanout limit of 6, uses the SKY130 library's 1.5 ns max-transition constraint, enables OpenLane post-global-route design repair, and allows 30% slew/capacitance repair margins. Post-GRT repair is experimental in OpenLane Classic, so the next complete P&R run must verify that it clears fanout/slew without introducing routing, timing, DRC, LVS or antenna regressions.

## Install

Python 3.10 or newer is recommended:

    python -m venv .venv
    # Windows PowerShell: .venv\Scripts\Activate.ps1
    # Linux/macOS: source .venv/bin/activate
    pip install -e ".[dev,pytorch,onnx]"

Yosys is required for generic logic synthesis. Icarus Verilog is used for RTL simulation. ngspice is optional for running generated analog operating-point decks.

The optional physical-design handoff requires OpenLane 2 and its supported EDA tools. The generated package includes `constraints.sdc`, referenced by both `PNR_SDC_FILE` and `SIGNOFF_SDC_FILE`, to avoid relying on OpenLane's fallback SDC. The documented Docker-based setup is:

    python -m pip install openlane
    python -m openlane --docker-no-tty --dockerized --smoke-test

OpenLane's Volare integration can manage compatible open PDK installations. For an existing PDK root, set PDK_ROOT or pass it to the N2S command.

## Quick start

Create and export a deterministic example MLP:

    n2s demo --output output/demo

# Compact 4-4-2 fixture for quick hardware / P&R checks:
n2s demo --compact --output output/compact-demo

Create representative calibration data (shape: batch x input_features):

    python -c "import numpy as np; np.save('calibration.npy', np.random.default_rng(7).normal(size=(512,8)).astype(np.float32))"

Generate a constant-specialized SystemVerilog module and SKY130 design package:

    n2s fixedpoint-ir output/demo/model.json calibration.npy --validation validation.npy --output output/fixedpoint

n2s verilog-ir output/demo/model.json calibration.npy --module n2s_core --output output/verilog

Run generic logic synthesis (live phase progress, automatic phase checkpoints,
normal process priority, and no CPU affinity restriction by default):

    n2s synthesize-verilog output/verilog/model.sv --module n2s_core --output output/synthesis

Synthesis checkpoints are stored under `output/synthesis/checkpoints/`. If Yosys
or the machine stops unexpectedly, rerun the same command: N2S verifies the
source hash, top module, and Yosys version, then resumes from the last completed
phase. Use `--no-resume` to start over, `--cpu-cores 1` to use one available
CPU core, `--cpu-cores 0` to remove the affinity limit, and `--priority below-normal` or `--priority low`
to make Yosys yield more readily to interactive desktop work. CPU limits do not
cap RAM; N2S writes phase logs and uses Yosys `stat -json` output to avoid
loading the full synthesized JSON into Python just to calculate cell counts.

Generate an ideal differential-conductance SPICE deck for one input sample:

    n2s analog-spice output/demo/model.json input.npy --output output/analog

Calibrate an external compact resistor/device subcircuit using a DC parameter sweep:

    n2s calibrate-analog-device path/to/device-models.spice \
      --subcircuit DEVICE_SUBCKT --parameter geometry_parameter \
      --parameter-values VALUE_1 VALUE_2 VALUE_3 VALUE_4 \
      --read-voltage 0.1 --tie-node 0 --fixed-param width=0.35 \
      --library-section tt --output output/analog/device-calibration

Generate a conductance crossbar using the measured device curve and simulate it:

    n2s analog-spice output/demo/model.json input.npy \
      --device-calibration output/analog/device-calibration/device_calibration.json \
      --output output/analog/pdk-device --simulate

The calibration command expects the device subcircuit's first two pins to be its
crossbar terminals; list any additional pins with repeated `--tie-node` options.
The parameter sweep must be strictly monotonic in measured conductance. Use only
geometry values permitted by the exact compact model and PDK version in use.

For the SKY130 open PDK, the documented generic P+ poly precision-resistor model
is `sky130_fd_pr__res_high_po`; its model subcircuit exposes terminals `r0`,
`r1` and body `b`, with `w` and `l` parameters. A representative calibration
command is:

    n2s calibrate-analog-device /path/to/sky130.lib.spice \
      --subcircuit sky130_fd_pr__res_high_po --parameter l \
      --parameter-values 5 10 20 40 --read-voltage 0.1 \
      --tie-node 0 --fixed-param w=0.35 --library-section tt \
      --output output/analog/sky130-resistor

This is a static precision-resistor encoding of fixed weights, not an RRAM or
nonvolatile programmable synapse. The PDK documents a 0–5 V valid model range
and up to 500 µA/µm width (preferred use at or below 100 µA/µm); choose geometry
and read voltage for the specific model revision and verify current density.
See the [official SKY130 device details](https://github.com/google/skywater-pdk/blob/main/docs/rules/device-details.rst)
and the [P+ poly SPICE subcircuit](https://github.com/google/skywater-pdk-libs-sky130_fd_pr/blob/main/cells/res_high_po/sky130_fd_pr__res_high_po.model.spice).

Run the SKY130A OpenLane 2 Classic flow (requires OpenLane and a compatible PDK):

    n2s run-openlane-sky130 output/verilog/sky130_openlane --dockerized

Inspect the latest run's layout views, metrics and verification-report inventory:

    n2s inspect-openlane output/verilog/sky130_openlane --output output/physical/inspection.json

Use `--run-dir <path>` to inspect a particular run instead of the latest one.
The command inventories GDS, DEF, ODB, SDC, metrics, timing and DRC/LVS/antenna
reports. It deliberately marks signoff as unverified; report presence is not
proof that the design passed the relevant checks.

The N2S runner passes OpenLane's `--docker-no-tty` option before `--dockerized`
and closes subprocess stdin so batch runs work in non-interactive CI environments.

Optionally pass an existing PDK root:

    n2s run-openlane-sky130 output/verilog/sky130_openlane --dockerized --pdk-root ~/.volare

The RTL-generation command writes:
- model.sv: combinational single-sample SystemVerilog with trained weights and biases embedded as arithmetic constants.
- fixedpoint_model.json: integer weights, INT32 biases, Q31 multipliers and activation-scale metadata.
- fixedpoint_report.json: calibrated activation ranges and fixed-point configuration.
- verilog_report.json: RTL scope, limitations and paths to the generated SKY130 design package.
- sky130_openlane/config.json: OpenLane 2 Classic configuration for PDK sky130A and standard-cell library sky130_fd_sc_hd.
- sky130_openlane/src/n2s_core.sv: copied hardwired combinational core.
- sky130_openlane/src/n2s_sky130_top.sv: clocked wrapper with clk, rst_n, in_valid, packed INT8 input, out_valid and packed INT8 output.

The wrapper accepts one sample on a rising edge when in_valid is high. It presents the corresponding result and asserts out_valid on the following rising edge. It supports back-to-back valid samples.

The fixed-point command writes a per-layer `validation_report.json` containing max/mean absolute error, RMSE, relative RMSE, cosine similarity, signed bias, zero occupancy and INT8 boundary occupancy. Supply a separate `--validation` dataset to avoid reusing calibration samples. The command exits non-zero when any activation tensor fails the configured `--atol` / `--rtol` allclose check; the default tolerances are 0.05 each.

The synthesis command writes:
- synthesized_netlist.v and synthesized_netlist.json: technology-independent generic gate-level netlists.
- synthesis_report.json: generic cell counts and synthesis metadata.
- yosys.log: the full synthesis log.

### Experimental parallel neuron synthesis

The conventional `synthesize-verilog` flow sends the complete flattened combinational network
through one Yosys/ABC mapping job. For supported sequential dense models, an experimental
alternative partitions the datapath into independent neuron groups and synthesizes
those groups concurrently in separate Yosys processes:

    n2s synthesize-partitioned output/demo/model.json calibration.npy \
      --module n2s_core --output output/parallel-synthesis --jobs 4

Use `--jobs 0` (the default) for automatic worker selection based on CPU count and available
physical memory (a conservative 2 GiB-per-worker heuristic, capped at eight); a positive value
overrides the heuristic. `--neurons-per-partition 0` (the default) adaptively groups neurons to
create several waves of work per worker while bounding estimated multiply-accumulate terms
per group using layer fan-in; set a positive value to force a group size. Each group
is synthesized in one Yosys process, reducing process startup and file-count overhead while
keeping independent groups parallel.

The live progress display reports completed partitions, percentage, active worker count, each
active Yosys log's latest operation, elapsed time and an ETA estimated from completed jobs.
The estimate is approximate and becomes more useful as jobs finish. On an interactive terminal,
press `C` to write a durable checkpoint now, `Q` to stop scheduling new work, finish active
partitions, checkpoint and pause, or use Ctrl+C for the same safe pause. Rerun the exact command
to resume. Completed work is recorded in a small append-only journal; manual checkpoints
compact that journal into an atomic snapshot rather than repeatedly rewriting the full state.
Resume validates the Yosys version, manifest/configuration, source hashes and mapped-file hashes.
A partition interrupted before its completion record is safely rebuilt.

The command uses normal process priority by default and automatic worker selection. Runtime
memory sampling can temporarily reduce concurrency when available RAM falls; `--jobs` sets the
maximum worker ceiling, not a hard memory cap. Use `--scratch-dir D:\n2s-scratch` to place
Yosys temporary files on a fast SSD/NVMe drive. The final netlist preserves the grouped hierarchy. Each worker flattens only its own group;
the instance-expanded generic cell count is calculated from group statistics and instance
multiplicity, avoiding a potentially expensive whole-design flatten during final assembly.
Each neuron uses a balanced INT32 adder tree and a constant-specialized CSD shift/add Q31
requantizer.

This is process-level parallelism across independent neuron cones, not multithreaded ABC.
Partition boundaries can prevent cross-neuron logic sharing and may increase cell area, so
compare area, timing, and synthesis wall time against the monolithic flow before adopting it.
The first objective is functional equivalence and reliable measurements; speedup is not
assumed and must be benchmarked on representative models. The experimental command accepts
the same restricted fixed-point model family as the current RTL backend.

To measure the trade-off against the conventional monolithic flow on the same machine, run:

    python experiments/benchmarks/benchmark_synthesis.py \
      --model output/mnist/model.json \
      --calibration output/mnist/calibration.npy \
      --output output/mnist/synthesis_benchmark \
      --jobs 4 --priority normal --cpu-cores 0

This performs both real synthesis runs and writes `benchmark_report.json` with wall times,
generic cell counts and the measured speedup ratio. It can take a long time on large models;
start with a small network. Do not compare results from different machines or Yosys versions.

The baseline SKY130 run on commit `a810861` completed synthesis, floorplanning, placement, CTS, global/detailed routing and GDS stream-out. It generated GDS/DEF/LEF/ODB/SDC/SPEF views. Measured baseline results: 18,345 standard cells, 90,698.2 µm² standard-cell area, 31.21% utilization, 38.70 ns worst setup slack at the slow setup corner and 0.138 ns worst hold slack at the fast hold corner under the generated 100 ns clock and assumed 20 ns I/O budgets. Routing DRC, Magic DRC, KLayout DRC, LVS and antenna checks were clear. The remaining electrical checks were not: 415 max-fanout violations and 192 max-slew violations at the worst corner. These constraints and the generated I/O budget are experiment assumptions, not product-level interface requirements. The baseline OpenLane artifact is [available from GitHub Actions](https://github.com/Singhom931/Neural2Silicon/actions/runs/48523409560/artifacts/16394363800). A later configuration enables post-global-route repair and uses a 1.5 ns SKY130 transition limit; its physical result is still under evaluation.

The standard GitHub Actions workflow builds a deterministic demo MLP, verifies the RTL and clocked wrapper with Icarus, synthesizes the generic netlist with Yosys, and uploads the hardware artifact. A separate SKY130 workflow diagnoses Docker/OpenLane, generates a fresh demo design, attempts the OpenLane 2 Classic physical flow, and uploads logs/results even when the tool exits unsuccessfully. A failed run is not a physical-design result; review the uploaded diagnostics before treating the flow as operational.

### Verified SKY130 analog resistor-crossbar run

The `a810861` CI physical run packaged the exact SKY130A ngspice and primitive model trees, generated a P+ poly resistor crossbar using `sky130_fd_pr__res_high_po`, and completed a nominal `tt` operating-point simulation. At the conservative 0.1 V input reference, measured maximum resistor current density was 11.72 µA/µm (below the 100 µA/µm preferred limit). The ngspice outputs matched the floating-point IR within the configured 2% relative / 10 µV absolute tolerance; maximum observed absolute output error was approximately 20.9 µV. This validates the passive resistor crossbar path only. The TIA, summing-node virtual grounds and ReLU are still behavioral abstractions, not transistor-level circuits.

## Quantization and hardware limitations

The general weight-quantization pass uses signed symmetric uniform quantization with nearest-even rounding. It supports per-tensor and per-channel scales and quantizes parameters marked with role="weight".

The fixed-point simulator and RTL use signed INT8 weights and activations, INT32 biases and accumulators, and Q31 integer multipliers for requantization. Calibration is offline and currently uses symmetric min/max ranges.

The SystemVerilog backend emits canonical signed-digit (CSD) shift/add networks for trained INT8 weight constants, signed accumulator chains, combinational activation logic and Q31 requantization without weight ROM/RAM inference. RTL generation is validated by Icarus simulation against the fixed-point reference. Yosys synthesis produces technology-independent generic cells; generic cell counts are not a foundry-specific area estimate. The requantization multiplier datapath uses a 64-bit signed product.

The analog backend supports both an ideal differential-conductance reference crossbar and an externally calibrated device-subcircuit mode. Use `n2s calibrate-analog-device` to sweep a compact SPICE subcircuit parameter at a selected DC read voltage, measure current, and persist the conductance-versus-parameter table. Pass the resulting `device_calibration.json` to `n2s analog-spice --device-calibration` to emit calibrated device instances for the positive/negative conductance cells. An example SKY130 use is the P+ poly resistor subcircuit from the selected SKY130 model library; the model file, section/corner, geometry sweep and pin ties must match the installed PDK revision. These are static resistor cells, not nonvolatile programmable memory. The crossbar summing nodes, transimpedance stage and ReLU remain ideal behavioral abstractions; the device calibration does not yet make the complete analog network transistor-level or signoff-ready.

The SKY130/OpenLane package is a physical-design starting point, not a completed ASIC. No standard-cell mapping, placed/routed layout, timing closure, DRC/LVS clean result, GDSII, or fabricated-silicon result is claimed until the actual OpenLane run and reports have been reviewed.

## Design principles

1. No silent memory fallback: every trained parameter in hardwired mode is emitted as a constant in the datapath; unsupported parameters are rejected.
2. Numerical transparency: quantization and approximation are explicit transformations with measurable error.
3. One shared IR: digital and analog backends consume the same validated graph.
4. Physical-design honesty: GDSII is meaningful only when generated against a compatible PDK and verified with its design rules.
5. Reproducibility: outputs record framework, shapes, dtypes and transformation settings.

### SKY130 PDK-aware analog resistor backend

The optional n2s.backend.sky130_analog backend generates a single-sample
differential crossbar deck using the foundry P+ poly precision resistor
subcircuit sky130_fd_pr__res_high_po. It solves nominal resistor geometry
from the PDK model's zero-bias sheet/contact resistance equation, then includes
the installed sky130.lib.spice model at a selected process corner. The PDK
subcircuit retains voltage dependence, capacitance, matching and corner
behavior. The resistor model's third substrate/parasitic pin is tied to ground in the generated deck. The TIA, virtual-ground clamps, bias current sources and ReLU remain
ideal behavioral elements; this is a PDK-aware passive crossbar, not a
transistor-level complete analog processor. Generic resistor devices are
not used for this analog path. Use a PDK installation containing
sky130A/libs.tech/ngspice/sky130.lib.spice and install ngspice to simulate
the generated deck. The P+ poly model's published operating range is up to 5 V
across the device and 500 µA/µm, with preferred current density at or below
100 µA/µm. The SKY130 resistor-crossbar backend defaults to a conservative
0.1 V input reference. It rejects generated resistor conditions above the
absolute device voltage or current-density limit; use `--v-ref` only when
the intended interface and device operating conditions justify a different
voltage.

### SKY130 analog simulation command

After installing a complete SKY130A PDK and ngspice, generate or simulate
the PDK-backed resistor crossbar:

    n2s sky130-analog-spice model.json input.npy --pdk-root ~/.volare --corner tt --simulate --output output/sky130-analog

The command requires both \`libs.tech/ngspice/sky130.lib.spice\` and
\`libs.ref/sky130_fd_pr/spice\`. It writes the PDK resistor geometry, deck,
simulation log and output comparison report. The default numerical comparison
uses a 2% relative tolerance and 10 µV absolute tolerance against the
floating-point IR; a mismatch is a failed simulation check, not silently
accepted as a successful analog mapping.

## Roadmap

- [x] Repository and project skeleton
- [x] Backend-neutral IR and JSON/DOT export
- [x] Initial PyTorch Sequential frontend
- [x] Strict ONNX frontend for an initial operator subset
- [x] Structural IR validator and NumPy evaluator
- [x] Signed symmetric weight quantization and error report
- [x] Activation calibration and INT8/INT32 fixed-point reference inference
- [x] Fixed-point export validation and per-layer accuracy diagnostics
- [x] Initial constant-specialized SystemVerilog backend
- [x] RTL compilation and simulation against the fixed-point reference
- [x] Generic logic synthesis and generic cell-count reporting
- [x] Clocked SKY130 wrapper and OpenLane 2 design configuration
- [x] OpenLane baseline floorplan, placement, clock-tree synthesis, routing and GDS stream-out
- [x] Baseline routing/Magic/KLayout DRC, LVS and antenna reports reviewed as clear
- [ ] Max-fanout and max-slew closure, complete timing/signoff review and GDSII inspection
- [x] Initial ideal differential-conductance mapping and SPICE deck generation
- [x] Initial SKY130 P+ poly resistor crossbar deck generation (TIA/ReLU remain ideal)
- [x] External compact-subcircuit conductance measurement and calibrated-device crossbar mapping
- [x] SKY130 P+ poly resistor crossbar ngspice simulation against the floating-point IR
- [ ] Transistor-level TIA/ReLU, extracted parasitics, variability and corner characterization

## Continuous integration

The standard GitHub Actions workflow installs development, PyTorch and ONNX extras, installs Icarus Verilog, Yosys and ngspice, runs the digital and analog tests, compiles Python modules, and uploads reproducible RTL and generic-netlist artifacts. The dedicated SKY130 workflow creates a compact 4-4-2 model directly in the backend-neutral IR (without installing PyTorch), records Docker/OpenLane diagnostics, reclaims runner disk before the container pull, streams the physical-flow log, applies an automated GDS/DRC/LVS/antenna/timing/electrical quality gate, packages the precise SKY130 ngspice and primitive-device model trees used by the run, and attempts a real PDK-backed resistor-crossbar ngspice simulation. Artifacts include the models needed to reproduce the analog deck. Pip caching is disabled because the workflow reclaims the pip cache to free disk.

## Safety

Only load PyTorch checkpoints and Python model files from sources you trust. Python serialization can execute code during loading. Prefer state dictionaries with a separately defined model architecture.
