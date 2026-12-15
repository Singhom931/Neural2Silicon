# Neural2Silicon (N2S)

An experimental compiler for translating trained neural networks into hardware-oriented representations. The current foundation includes model ingestion, a backend-neutral intermediate representation (IR), numerical validation, weight quantization, calibrated fixed-point inference, constant-specialized SystemVerilog generation and an initial SKY130 physical-design handoff.

**Current status:** The digital compiler path supports the documented PyTorch/ONNX subsets, backend-neutral IR, quantization and fixed-point validation, constant-specialized INT8/INT32 SystemVerilog, Icarus RTL simulation, and generic Yosys synthesis. The first silicon target is explicitly **digital-only**, with analog crossbar circuitry deferred. A deterministic 4-4-2 fixture has passed 329 Python tests, generic synthesis and eight direct RTL reference vectors. A Caravel-compatible digital V1 integration adapter has now been added: Wishbone control/data/status registers, GPIO busy/done/ready indicators, IRQs, the Caravel user-project wrapper interface, GPIO startup definitions and OpenLane macro/wrapper configurations. CI is being extended to simulate the Wishbone-level Caravel integration. The latest completed core-only SKY130 GDS still had 4 max-fanout and 3 antenna violations; the latest physical experiment remains under review. The Caravel macro and full wrapper have not yet been hardened, merged into a harness, or passed MPW precheck. No fabrication-ready or fabricated-silicon result is claimed.
## Goals

- Import supported PyTorch and ONNX models while preserving learned parameters.
- Represent operations, tensor shapes, weights, biases and connectivity in a portable IR.
- Validate graph structure and compare IR evaluation against reference frameworks.
- Quantize weights and activations explicitly and report numerical error.
- Generate digital RTL with learned weights and biases embedded as constants, without inferred weight ROM/RAM.
- Generate technology-independent gate-level netlists and generic synthesis reports.
- Prepare clocked RTL and PDK-specific configuration for ASIC physical design.
- Preserve the PDK-calibrated analog conductance/device-model backend as a later mixed-signal revision; it is not part of the first digital silicon target.


## First silicon target: digital-only V1

The first Neural2Silicon fabrication target is a **digital-only, hardwired-weight inference ASIC** using the SKY130A `sky130_fd_sc_hd` standard-cell library. Learned weights and biases are compile-time constants in the generated datapath; V1 does not include the analog resistor crossbar, transistor-level TIA, analog bias/summing circuitry, or analog ReLU. The analog backend remains a research track for a later mixed-signal revision.

The initial digital core interface is the existing clocked wrapper: `clk`, asynchronous active-low `rst_n`, `in_valid`, packed signed INT8 `in_data`, `out_valid`, and packed signed INT8 `out_data`. The current supported hardwired graph subset is sequential dense `Linear`, `ReLU`, `Identity`, and shape-preserving `Flatten`, using INT8 activations/weights, INT32 bias/accumulation and Q31 requantization. The compact 4-4-2 model in CI is a physical-flow smoke test, not yet the product model selection.

### Digital V1 release gates

1. **Freeze the workload and interface:** select the actual trained model and supported graph, input preprocessing/scale, tensor packing, accuracy tolerance, latency/throughput, external clock/reset behavior, I/O electrical requirements, operating PVT range, and area/power/frequency targets.
2. **Verify the hardwired RTL:** compare generated RTL against the fixed-point reference on independent validation vectors; cover signed edge cases, overflow/saturation behavior, reset, valid bubbles and back-to-back samples. Add formal/equivalence checks where practical.
3. **Close the digital core physical design:** remove every max-fanout and antenna violation without relaxing the foundry limits; rerun DRC, LVS, STA, slew/capacitance and power-grid checks across required corners, inspect extracted parasitics and final GDS. The latest run is not closed: 4 max-fanout and 3 antenna violations remain.
4. **Integrate a chip-level wrapper:** define padframe and pinout, SKY130 I/O and ESD cells, power/ground pads and rings, PDN, clock/reset ingress, tie-offs, decoupling and package assumptions. The current block-level wrapper is not a complete pad-limited chip.
5. **Add manufacturing test access:** decide and implement scan/test strategy, test modes and manufacturing test vectors/ATPG as appropriate for the selected shuttle and design scope.
6. **Complete signoff and submission precheck:** run the exact foundry/MPW-required DRC/LVS/ERC, antenna, extracted-RC multi-corner STA, electrical/power-integrity and density/fill checks; review the complete chip GDS and required collateral with the shuttle/foundry rules.
7. **Submit and validate first silicon:** freeze/checksum the accepted layout package, submit through the selected MPW/foundry program, then characterize the returned die on a test board against the reference model, timing and power targets.

The shuttle/foundry, die dimensions, actual model, I/O pinout, target clock, power budget and production test strategy are not selected yet. They must be frozen before treating the design as submission-ready.

## Supported model scope

The PyTorch frontend accepts torch.nn.Sequential models containing Linear, ReLU, Identity and Flatten. The ONNX frontend accepts Add, Flatten, Gemm, Identity, MatMul, Relu, Sigmoid and Tanh. Unsupported operators fail explicitly.

The fixed-point and initial SystemVerilog backends support strictly sequential, single-input/single-output dense graphs containing Linear, ReLU, Identity and shape-preserving Flatten. Generated RTL requires rank-2 [batch, features] tensors with known feature dimensions and processes one sample per combinational evaluation. It uses per-output-channel symmetric INT8 weights, symmetric INT8 activations, INT32 biases/accumulators and integer Q31 requantization. Unsupported graph shapes or operators fail explicitly.

The SKY130 handoff wraps that combinational core with input/output registers and a one-sample-per-cycle valid interface. It generates explicit PNR/signoff SDC constraints for the clock, assumed 20 ns I/O budgets, 33.4 fF output loads, clock uncertainty/transition and electrical design rules; the asynchronous reset is excluded from synchronous data-path timing. These I/O values are reference assumptions and must be replaced with the real system interface budget before treating signoff STA as product timing. The initial clock period is 100 ns, not a measured maximum frequency. The physical experiment keeps the SKY130 PDK max-fanout constraint at 6 and uses a stricter generated PNR SDC target of 4 to reserve room for repair-added loads. The PNR SDC and signoff SDC are separate: post-route signoff STA uses the actual SKY130 max-fanout limit of 6. The latest completed CTS experiment still left four clock leaf buffers above fanout 6 (loads 18, 13, 13 and 11), and three final met1 antenna violations on net1679, net1693 and net272. The previous attempt to configure DRT_ANTENNA_REPAIR_ITERS/DRT_ANTENNA_MARGIN was ineffective: the installed OpenLane 2.3.10 DetailedRouting step does not expose those variables, so the keys were silently ignored. The next supported experiment keeps one-sink CTS clustering and adds CTS_MAX_CAP=0.008 pF to encourage more clock buffering (six SKY130 dfrtp sinks are about 10.7 fF before wire capacitance). A DRT_MIN_LAYER=met2 attempt was rejected by TritonRoute with DRT-0155 because global-route guides still contained met1 segments; that incompatible override has been removed. These are measured-report-driven experiments, not guarantees; all fanout and final antenna checks remain hard blockers. The flow retains the 1.5 ns transition limit, post-GRT design repair, 30% slew/capacitance repair margins, disabled heuristic bulk diode insertion, and 10 iterations of GRT antenna repair with 15% margin. A 30% GRT antenna-margin experiment previously increased diode insertion without reducing the residual final antenna violations and worsened fanout, so the 15% margin remains.

## Install

Python 3.10 or newer is recommended:

    python -m venv .venv
    # Windows PowerShell: .venv\Scripts\Activate.ps1
    # Linux/macOS: source .venv/bin/activate
    pip install -e ".[dev,pytorch,onnx]"

Yosys is required for generic logic synthesis. Icarus Verilog is used for RTL simulation. ngspice is optional for running generated analog operating-point decks.

The optional physical-design handoff requires OpenLane 2 and its supported EDA tools. The generated package includes separate `constraints.sdc` (conservative PNR max-fanout target 4) and `signoff_constraints.sdc` (SKY130 post-route signoff max-fanout limit 6), avoiding reliance on OpenLane's fallback SDC. The documented Docker-based setup is:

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

Run generic logic synthesis:

    n2s synthesize-verilog output/verilog/model.sv --module n2s_core --output output/synthesis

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

The baseline SKY130 run on commit `a810861` completed synthesis, floorplanning, placement, CTS, global/detailed routing and GDS stream-out. It generated GDS/DEF/LEF/ODB/SDC/SPEF views. Measured baseline results: 18,345 standard cells, 90,698.2 µm² standard-cell area, 31.21% utilization, 38.70 ns worst setup slack at the slow setup corner and 0.138 ns worst hold slack at the fast hold corner under the generated 100 ns clock and assumed 20 ns I/O budgets. Routing DRC, Magic DRC, KLayout DRC, LVS and antenna checks were clear. The remaining electrical checks were not: 415 max-fanout violations and 192 max-slew violations at the worst corner. These constraints and the generated I/O budget are experiment assumptions, not product-level interface requirements. The baseline OpenLane artifact is [available from GitHub Actions](https://github.com/Singhom931/Neural2Silicon/actions/runs/48523409560/artifacts/16394363800). A later post-global-route repair run on commit `aac2bc3` reduced the reported max-slew violations to zero and preserved clear routing/Magic/KLayout DRC, LVS, antenna, setup and hold checks, but reported 412 max-fanout violations across the available PVT corners. The no-heuristic experiment reduced max-fanout from 412 to 8 while preserving clear DRC/LVS/timing/slew checks, but final antenna inspection found 3 residual violations. A 30% GRT antenna-margin run was worse than the 15% run: diode count rose from 23 to 43, antenna violations remained at 3, and max-fanout increased from 8 to 13. The 15% margin has been restored. The current experiment separately tests a PNR fanout target of 4 and a 10 µm CTS cluster diameter; do not treat this as closed until a full rerun clears both antenna and max-fanout checks.

The standard GitHub Actions workflow builds a deterministic demo MLP, verifies the RTL and clocked wrapper with Icarus, synthesizes the generic netlist with Yosys, and uploads the hardware artifact. A separate SKY130 workflow diagnoses Docker/OpenLane, generates a fresh demo design, attempts the OpenLane 2 Classic physical flow, and uploads logs/results even when the tool exits unsuccessfully. A failed run is not a physical-design result; review the uploaded diagnostics before treating the flow as operational.

### Verified SKY130 analog resistor-crossbar run

The `a810861` CI physical run packaged the exact SKY130A ngspice and primitive model trees, generated a P+ poly resistor crossbar using `sky130_fd_pr__res_high_po`, and completed a nominal `tt` operating-point simulation. At the conservative 0.1 V input reference, measured maximum resistor current density was 11.72 µA/µm (below the 100 µA/µm preferred limit). The ngspice outputs matched the floating-point IR within the configured 2% relative / 10 µV absolute tolerance; maximum observed absolute output error was approximately 20.9 µV. This validates the passive resistor crossbar path only. The TIA, summing-node virtual grounds and ReLU are still behavioral abstractions, not transistor-level circuits.

## Quantization and hardware limitations

The general weight-quantization pass uses signed symmetric uniform quantization with nearest-even rounding. It supports per-tensor and per-channel scales and quantizes parameters marked with role="weight".

The fixed-point simulator and RTL use signed INT8 weights and activations, INT32 biases and accumulators, and Q31 integer multipliers for requantization. Calibration is offline and currently uses symmetric min/max ranges.

The SystemVerilog backend emits canonical signed-digit (CSD) shift/add networks for trained INT8 weight constants, signed accumulator chains, combinational activation logic and Q31 requantization without weight ROM/RAM inference. RTL generation is validated by Icarus simulation against the fixed-point reference. Yosys synthesis produces technology-independent generic cells; generic cell counts are not a foundry-specific area estimate. The requantization multiplier datapath uses a 64-bit signed product.

The analog backend supports both an ideal differential-conductance reference crossbar and an externally calibrated device-subcircuit mode. Use `n2s calibrate-analog-device` to sweep a compact SPICE subcircuit parameter at a selected DC read voltage, measure current, and persist the conductance-versus-parameter table. Pass the resulting `device_calibration.json` to `n2s analog-spice --device-calibration` to emit calibrated device instances for the positive/negative conductance cells. An example SKY130 use is the P+ poly resistor subcircuit from the selected SKY130 model library; the model file, section/corner, geometry sweep and pin ties must match the installed PDK revision. These are static resistor cells, not nonvolatile programmable memory. The crossbar summing nodes, transimpedance stage and ReLU remain ideal behavioral abstractions; the device calibration does not yet make the complete analog network transistor-level or signoff-ready.

The SKY130/OpenLane package is a physical-design starting point, not a completed ASIC. The latest PR run produced standard-cell placement, routed layout and GDSII, and its DRC/LVS/timing reports were reviewed as passing; max-fanout (4) and antenna (3) remain blockers. The padframe/chip wrapper, manufacturing test integration, extracted-parasitic and electrical signoff review, foundry-specific precheck and manufacturing submission are still outstanding. No fabricated-silicon result is claimed.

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
- [x] Max-slew closure in the post-global-route repair run (latest completed run: zero reported violations)
- [ ] Digital V1 core physical closure: latest run 48539909842 produced GDS with DRC/LVS/setup/hold/slew/capacitance/power-grid checks clear, but still has 4 max-fanout and 3 antenna violations; fix these, rerun and review final reports/GDS
- [x] Initial ideal differential-conductance mapping and SPICE deck generation
- [x] Initial SKY130 P+ poly resistor crossbar deck generation (TIA/ReLU remain ideal)
- [x] External compact-subcircuit conductance measurement and calibrated-device crossbar mapping
- [x] SKY130 P+ poly resistor crossbar ngspice simulation against the floating-point IR
- [ ] Transistor-level TIA/ReLU, extracted parasitics, variability and corner characterization

## Continuous integration

The standard GitHub Actions workflow installs development, PyTorch and ONNX extras, installs Icarus Verilog, Yosys and ngspice, runs the digital and analog tests, compiles Python modules, and uploads reproducible RTL and generic-netlist artifacts. The dedicated SKY130 workflow creates a compact 4-4-2 model directly in the backend-neutral IR (without installing PyTorch), records Docker/OpenLane diagnostics, reclaims runner disk before the container pull, streams the physical-flow log, applies an automated GDS/DRC/LVS/antenna/timing/electrical quality gate, packages the precise SKY130 ngspice and primitive-device model trees used by the run, and attempts a real PDK-backed resistor-crossbar ngspice simulation. Artifacts include the models needed to reproduce the analog deck. Pip caching is disabled because the workflow reclaims the pip cache to free disk.

## Safety

Only load PyTorch checkpoints and Python model files from sources you trust. Python serialization can execute code during loading. Prefer state dictionaries with a separately defined model architecture.
