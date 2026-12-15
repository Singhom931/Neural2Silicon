# Neural2Silicon — Digital-first first-silicon plan

**Decision:** The first fabrication target is a digital-only, hardwired-weight inference ASIC. The analog resistor crossbar and transistor-level analog circuitry are explicitly deferred to a later mixed-signal revision.

## V1 architecture

- Target PDK/library: SKY130A / `sky130_fd_sc_hd`.
- Compute: supported sequential dense graph subset (`Linear`, `ReLU`, `Identity`, shape-preserving `Flatten`).
- Numerics: signed INT8 weights and activations, INT32 bias/accumulators, Q31 requantization.
- Parameter storage: trained parameters emitted as constants in the datapath; no weight SRAM/ROM or programmable synapse memory in the current hardwired mode.
- Block interface: existing synchronous sample interface with `clk`, active-low asynchronous `rst_n`, `in_valid`, packed INT8 `in_data`, `out_valid`, packed INT8 `out_data`.
- Excluded from V1: analog resistor crossbar, analog TIA, virtual-ground summing circuitry, analog bias sources and analog activation circuits.

The CI 4-4-2 network is a design-flow fixture, not a selection of the final application model.

## Current baseline

Physical run source commit: `42390acd866af18f691d39e3cbe717f4cbd03adb`  
Latest physical Actions run: [48539909842](https://github.com/Singhom931/Neural2Silicon/actions/runs/48539909842)  
Run directory: `RUN_2026-12-10_12-04-28`

The run completed OpenLane placement, CTS, routing and GDS stream-out. It generated final GDS/DEF/LEF/ODB and reports. Automated results:

| Check | Latest result |
|---|---:|
| Routing DRC | 0 |
| Magic DRC | 0 |
| KLayout DRC | 0 |
| LVS | 0 |
| Setup timing violations | 0 |
| Hold timing violations | 0 |
| Max-slew violations | 0 |
| Max-capacitance violations | 0 |
| Power-grid violations | 0 |
| Max-fanout violations | **4** |
| Antenna violating nets/pins | **3 / 3** |

The workflow correctly rejected this run. Post-route STA identified four clock-tree leaf buffers over the SKY130 hard fanout limit: `clkbuf_2_0__f_clk/X` (18 sinks), `clkbuf_2_1__f_clk/X` (13), `clkbuf_2_3__f_clk/X` (13) and `clkbuf_2_2__f_clk/X` (11), against a limit of 6. The final antenna report identified three met1 violations: `net1679` at `_16237_/A`, `net1693` at `fanout1688/A`, and `net272` at `_18690_/A_N`. GRT antenna repair had cleared its intermediate check, but these three remained after detailed routing. GDS generation and clean DRC/LVS do not override these blockers. This is a core-level implementation artifact, not a complete padframe chip and not foundry signoff.

The PNR SDC uses a conservative fanout target of 4; post-route signoff STA uses the SKY130 hard limit of 6. The latest metric still reports four max-fanout violations in all reported corners, traced to four CTS leaf clock buffers with 18, 13, 13 and 11 sinks. CTS sink clustering at size 1 did not change the observed tree. The prior `DRT_ANTENNA_REPAIR_ITERS` and `DRT_ANTENNA_MARGIN` keys were ignored by installed OpenLane 2.3.10: its `DetailedRouting` step config exposes only thread, min/max layer and optimization-iteration variables, not a DRT antenna repair loop. The `fix/sky130-fanout-metrics` run tested `CTS_MAX_CAP=0.008` pF but still produced the same four over-fanout clock leaves. A follow-up controlled experiment tests `CTS_MAX_CAP=0.004` pF, a 5 um sink-cluster diameter, and a larger global-route antenna-repair budget (`GRT_ANTENNA_ITERS=20`, `GRT_ANTENNA_MARGIN=30`). These are optimization experiments only; they do not change SKY130 signoff limits, and the new settings remain unproven until a fresh OpenLane run reports all checks clear. A `DRT_MIN_LAYER=met2` trial failed before routing: TritonRoute rejected global-route guides that still contained met1 segments (DRT-0155). That incompatible override is removed; the PDK default routing range is restored while antenna reports remain hard acceptance criteria. Do not relax the SKY130 fanout or antenna limits, and do not classify missing metrics as pass.

## Work plan and acceptance gates

### Gate 0 — Freeze workload and product interface

- Select the actual trained model and verify it belongs to the supported graph subset.
- Freeze preprocessing, input/output encoding, feature ordering, fixed-point scales and acceptable accuracy error.
- Define interface timing, clock source, reset behavior, input/output electrical requirements, latency and sustained throughput.
- Set realistic area, power, frequency and operating PVT targets.
- Identify the intended foundry/MPW shuttle and read its submission rules before final top-level integration.

### Gate 1 — Functional and numerical verification

- Generate hardwired RTL from the selected model and compare it against the fixed-point reference using independent held-out vectors.
- Cover negative values, zero, INT8 boundary values, accumulator growth, overflow/requantization and saturation/rounding rules.
- Verify reset, idle cycles, valid bubbles, back-to-back transactions and the exact advertised latency.
- Preserve reproducible model, calibration and validation artifacts.

### Gate 2 — Digital-core physical closure

- Resolve the four clock-tree fanout violations and three post-route met1 antenna violations using the supported CTS capacitance experiment and PDK-compatible routing layers; do not claim a DRT antenna-repair loop in OpenLane 2.3.10.
- Do not change the SKY130 max-fanout or antenna requirements merely to force a green gate.
- Rerun OpenLane and require the appropriate DRC, LVS, antenna, setup/hold, slew/capacitance and power-grid checks to be available and clear.
- Review extracted RC and multi-corner timing with product-realistic constraints.
- Inspect final GDS/DEF/ODB and ensure the final reports refer to the same immutable run.

### Gate 3 — Chip-level integration

A Caravel-compatible digital integration adapter has been added under `examples/caravel/`. It provides the standard user-project wrapper port list, the expected 38-GPIO pass-through mapping, high-impedance analog passthrough, Wishbone control/data/status registers, busy/done/ready GPIOs, IRQs, GPIO startup definitions and OpenLane macro/wrapper configuration templates. The exact fixed wrapper DEF and canonical pin-order file are vendored from upstream Caravel commit `27cbe49c90ba5362ad52c9968dd98e035c30c74f`; their original Git blob hashes are stored in `examples/caravel/vendor/caravel-harness.lock.json`, and CI verifies those hashes before copying them into the OpenLane wrapper tree. The full Caravel repository is not cloned in routine CI. The Caravel harness supplies the actual I/O pad cells, ESD structures, power pads/ring and golden wrapper geometry; this repository's RTL does not invent or instantiate a replacement pad ring.

The Wishbone path is functional test access and an eight-vector built-in functional self-test (BIST) now replays fixed signed-INT8 inputs through the hardwired inference datapath. Expected outputs are generated from the exact fixed-point model by `examples/caravel/scripts/generate_bist_vectors.py` and compiled as `n2s_bist_vectors.vh`; the generator currently enforces a four-feature input and two-feature output interface. BIST reports pass/fail. This provides a repeatable functional production check, but it is **not scan/ATPG** and does not claim structural stuck-at fault coverage. CI exercises ordinary Wishbone inference and BIST. The following physical integration gates remain:

- Pin the exact Caravel harness, SKY130 PDK revision and shuttle rules. The two required Caravel fixed-geometry files are vendored from upstream commit `27cbe49c90ba5362ad52c9968dd98e035c30c74f` with source blob hashes in `vendor/caravel-harness.lock.json`; CI verifies the hashes and synchronizes the canonical fixed wrapper DEF/pin order before any wrapper-hardening attempt. The full Caravel repository is not cloned in routine CI.
- Harden `n2s_caravel_user_project` and generate final GDS/LEF/gate-level netlist, min/nom/max SPEFs and all nine SKY130 PVT/interconnect Liberty corner views. The packager verifies the expected OpenLane final-view layout and writes the exact corner mappings into the wrapper config.
- Integrate the macro into the golden fixed-geometry `user_project_wrapper`; preserve its pin placement, PDN rings/straps and area.
- Add scan insertion/ATPG or document the selected shuttle-approved alternative; complete gate-level and full-harness simulations.
- Run top-level DRC/LVS/ERC/antenna, extracted timing, power-integrity, wrapper XOR and the official MPW precheck.

The new files are an RTL/configuration starting point. They do not yet constitute a hardened Caravel wrapper, a complete harness GDS or a fabrication submission.

### Gate 4 — Foundry/MPW signoff

- Use the exact selected shuttle/foundry PDK revision and rule decks.
- Complete required DRC, LVS, ERC, antenna, density/fill, latch-up and reliability checks.
- Run extracted-parasitic STA across required PVT corners and validate power integrity/electromigration as required.
- Review the complete final chip layout, all reports and submission collateral; freeze and checksum the final GDS and associated files.
- Pass the actual MPW/foundry precheck and submission process.

### Gate 5 — First-silicon validation

- Prepare a board and test interface matching the chip pinout and power requirements.
- Test reset, clocking, transaction protocol and a known set of inference vectors.
- Measure function, timing, power and operating range; compare measured outputs with the software reference.

## Open decisions

These must be chosen before final submission: actual model/network, clock target, throughput, package/pad count, die size, board interface, power budget, shuttle/foundry program and test strategy. The current 4-4-2 CI fixture and 100 ns default clock are not product specifications.

## Deferred work

The analog crossbar remains a separate later phase. It needs transistor-level TIA/summing/bias/activation circuitry, analog layout, extracted parasitic simulation, mismatch and corner analysis, and mixed-signal signoff before it could be included in a manufactured design.
