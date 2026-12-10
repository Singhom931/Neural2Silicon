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

Latest PR head: `42390acd866af18f691d39e3cbe717f4cbd03adb`  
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

The workflow correctly rejected this run. GDS generation and clean DRC/LVS do not override the max-fanout and antenna blockers. This is a core-level implementation artifact, not a complete padframe chip and not foundry signoff.

The PNR SDC uses a conservative fanout target of 4; post-route signoff STA uses the SKY130 hard limit of 6. The latest metric still reports four max-fanout violations in all reported corners. The exact violating loads/nets must be traced from the OpenROAD database and reports before changing constraints. Do not hide violations by relaxing hard PDK rules or by classifying missing metrics as pass.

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

- Resolve the current four max-fanout violations and three antenna violations.
- Do not change the SKY130 max-fanout or antenna requirements merely to force a green gate.
- Rerun OpenLane and require the appropriate DRC, LVS, antenna, setup/hold, slew/capacitance and power-grid checks to be available and clear.
- Review extracted RC and multi-corner timing with product-realistic constraints.
- Inspect final GDS/DEF/ODB and ensure the final reports refer to the same immutable run.

### Gate 3 — Chip-level integration

- Turn the current core into a complete chip top-level.
- Add the correct SKY130 I/O and ESD cells, padframe, pin locations, supply/ground pads, power rings/straps, decoupling and required tie cells.
- Define the package/bonding assumptions and board-facing clock/reset/data signals.
- Add all required analog-independent digital test access and manufacturing test features.
- Run top-level integration, connectivity, power and timing checks.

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
