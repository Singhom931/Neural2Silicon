# Geometry-encoded copper weight prototype

This experiment asks whether a trained, fixed matrix can be encoded directly into ordinary PCB copper geometry. It deliberately starts with a small 4 x 4 differential matrix and a bulk-copper DC model.

## What is implemented

The n2s.backend.pcb_copper module:

- Maps signed weights to positive/negative conductance pairs.
- Converts each target conductance into a copper trace resistance.
- Solves for trace length at candidate widths and a board-level copper thickness.
- Estimates whether a serpentine trace fits in a configured matrix cell.
- Quantizes trace length to a configurable fabrication grid and reports the resulting reconstructed-weight error.
- Estimates per-input driver current, per-trace current, total copper dissipation and TIA output levels.
- Emits a first-order ngspice deck using the geometry-derived resistances.
- Emits a second ngspice deck with finite input-driver resistance, finite open-loop op-amp gain, a single dominant pole, output resistance, feedback capacitance and output loading; this generic model is not vendor-qualified.
- Can run ngspice and compare simulated output voltages with the quantized-geometry matrix reference.
- Writes a JSON report and a schematic geometry summary SVG.
- Generates deterministic 2-D Manhattan serpentine centerlines for each positive/negative resistor path and exports `resistor_routes.json` plus a scaled `resistor_routes.svg`.
- Assigns logical input and differential-output net names to each resistor endpoint and adds local circular endpoint-pad geometry with basic board-edge and pad-to-pad clearance checks.
- Builds a four-layer bus-routing plan: F.Cu resistor paths, B.Cu vertical input trunks, In1.Cu positive-output trunks and In2.Cu negative-output trunks. It uses plated-through-hole endpoint interconnects, offsets the differential output trunks to clear opposite-polarity pads, and checks same-layer track spacing, bus-track clearance, via-to-via copper clearance, drill-to-drill clearance, via copper-to-board-edge clearance and drill-to-board-edge clearance. A distributed DC resistance graph splits each shared trunk at branch junctions and models branch, trunk and partial via-barrel resistance.
- Exports the original geometry-only `crossbar.kicad_pcb` with one `COPPER_MATRIX` net, plus `electrical/crossbar_electrical.kicad_pcb` with 12 logical nets, 32 two-pad net-tie footprints containing filled F.Cu resistor copper polygons, plus 64 plated-through-hole pads. The net ties document intentional logical shorts; they do not make KiCad model finite resistance. The separate SPICE model remains authoritative for distributed copper resistance.

The default experiment uses 35 um copper, a 25 x 25 mm cell, 0.15-0.50 mm trace widths, 0.15 mm spacing, and a 0.1 mm trace-length grid. The differential conductance range corresponds to 0.15-1.5 ohm target traces. These are engineering starting assumptions, not a validated PCB process recipe.

## Important physical constraints

Copper thickness is selected for a PCB copper layer (for example, 0.5 oz, 1 oz or 2 oz). A normal PCB fabrication process does not independently vary copper thickness for each trace. This prototype therefore treats thickness as a stackup-level parameter, while length and width are selected per trace and shape is currently a serpentine packing model.

The resistance model is the bulk-copper DC equation:

    R = rho * L / (w * t)

The backend also provides `copper_via_barrel_resistance_ohm()` for a
plated-through-hole barrel. It models the barrel as a uniform cylindrical
copper shell with annular cross-sectional area:

    A = pi * ((d/2 + p)^2 - (d/2)^2)
    R = rho(T) * board_thickness / A

Here `d` is the finished hole diameter and `p` is radial copper plating
thickness. Board thickness, finished hole diameter and plating thickness
must be supplied explicitly; the function does not assume that the
provisional 1.6 mm stackup or any particular plating thickness is a
fabrication guarantee. The model includes the same first-order copper
temperature coefficient as the trace model. It excludes pad spreading,
current crowding, layer-transition contact effects, plating nonuniformity,
and frequency-dependent behavior. The full-board barrel calculation remains a
standalone helper. The distributed network instead calculates only the barrel
length from the F.Cu copper-layer center to the target bus-layer center. This
avoids incorrectly inserting the full through-hole barrel resistance when an
internal layer taps the barrel.

The resistor route export contains 2-D centerline polylines for each differential copper path. The original geometry-only board models all continuous copper as one net. A second logical-net board assigns 12 named nets and represents each of the 32 resistor paths as a filled F.Cu copper polygon inside a two-pad net-tie footprint. KiCad's net-tie grouping permits the intentional pad-to-pad logical short; it is not a finite-resistance element and must not be interpreted as an electrically separated resistor netlist. SPICE remains the finite-resistance source of truth. The four-layer exporter uses plated-through-hole endpoint pads to connect the bus layers. The board file now records a provisional 1.6 mm FR-4 stackup with 35 µm copper on each layer and 0.20/1.06/0.20 mm dielectric layers; the 35 µm value is taken from the copper model, while the dielectric construction is a generic assumption that must be confirmed with the board house. KiCad therefore does not encode the distributed resistance of each trace; use the generated SPICE deck for the electrical model. The board is an initial CAD geometry export, not a fabrication-ready design. KiCad 9.0.8 CLI DRC is run separately on both board variants in CI. The logical-net board's net-tie footprint library and embedded copper polygons are checked explicitly. In CI run #347, KiCad 9.0.8 DRC reported zero violations and zero unconnected items on this board. A clean DRC is CAD-rule validation only, not proof of the SPICE transfer function or physical resistance. Because the continuous copper is represented as one KiCad net, KiCad's DRC alone does not enforce clearance between same-net traces; the exporter therefore separately checks inter-route resistor-track spacing, resistor-track-to-foreign-pad spacing, bus-track spacing and bus-track-to-through-hole-pad clearance. The router now checks via copper-to-via copper, drill-to-drill, via copper-to-board-edge and drill-to-board-edge clearances against configurable provisional thresholds. Annular-ring sizing, solder-mask rules, copper-pour interactions and process-specific fabrication tolerances still need board-house review. CI now exports Gerber layers and Excellon drill files, but these are experimental manufacturing outputs and are not approved for fabrication until the copper-resistance model, stackup, current limits, thermal behavior and a board-house DFM review are complete. The schematic SVG remains a weight/geometry summary.

The centerline router uses horizontal runs separated by trace-width-plus-clearance pitch, joined by vertical segments. It places positive and negative branches in separate side-by-side lanes. The generated JSON records every route's coordinates, layer, width, endpoints, centerline-length error, endpoint pad IDs, logical nets and pad centers. The bus centerline plan connects each logical endpoint to its row/column trunk on a separate layer and adds endpoint through-vias. The original geometry-only board and the logical-net/net-tie board are separate outputs. The latter improves logical-net visibility and DRC checking, but net ties intentionally short their two pads in KiCad's connectivity model. Neither board alone is a finite-resistance circuit model; `electrical_topology.json` and the SPICE decks preserve that circuit abstraction separately. A zero-violation DRC result does not validate the intended analog transfer function or prove fabrication readiness.

Copper has very low resistivity. The initial low-ohm encoding range is chosen to keep required trace lengths within a small cell; it implies low input voltages and appreciable currents. The analog front end must be designed for the selected conductance, voltage, current, and TIA feedback resistance. The original `matrix.spice` deck remains the ideal-bus baseline. The additional `matrix_with_bus_parasitics.spice` deck connects each matrix-trace resistor through its endpoint via and routed branch/trunk resistors to the input and differential-output buses. Its sources and virtual-ground clamps remain ideal, and its stackup/plating values are provisional. The additional `frontend.spice` deck uses a generic finite-gain, single-pole op-amp macromodel and includes source/output resistance, feedback capacitance and output loading. It still omits rails, slew rate, noise, input bias/offset, nonlinear behavior, vendor-specific compensation and verified stability margins.

## Current engineering status and remaining gates

The distributed bus/via network is now exercised in CI with ngspice. The
workflow checks all four output nodes, verifies convergence toward the ideal
matrix when bus/via resistances are collapsed, and compares the distributed
bus-only result with a generic finite-gain TIA result. Stackup, temperature,
trace and bus resistance sensitivity cases are also generated and validated.
KiCad DRC and Gerber/Excellon export run in CI for both board representations.

These results establish reproducible software and CAD behavior for the
prototype. They do not establish a qualified analog circuit or a
manufacturable board. In particular:

1. The bus-aware SPICE model still uses ideal input voltage sources and ideal
   summing-node interfaces. The standalone generic TIA model uses a
   single-pole behavioural amplifier. Neither is a vendor-qualified system.
2. The vendor-op-amp harness currently emits operating-point, AC transfer and
   pulse-transient analyses. It does not calculate loop gain or phase margin,
   integrated output noise, supply/load corners or a complete thermal budget.
3. No amplifier, input driver, ADC, supply rails, protection components or
   connector scheme has been selected. Electrical requirements must be frozen
   before component selection.
4. The KiCad board uses logical net-ties for the copper resistor paths. These
   represent connectivity for CAD review, not physical finite-resistance
   elements. Use the distributed SPICE network for electrical predictions.
5. Stackup and plating assumptions remain provisional. No field-solver
   extraction, board-house DFM approval or physical measurement is available.

### Next implementation sequence

1. Extend the vendor-model harness and its automated result parser so a
   supplied, documented macromodel can be characterized reproducibly. Add
   explicit pass/fail checks for DC operating point, closed-loop AC response,
   transient settling and output swing. Add a separate loop-stability
   measurement only after its injection topology has been independently
   validated against a known stable/unstable test circuit; do not infer phase
   margin from the closed-loop transfer curve.
2. Add realistic source/driver impedance and the distributed copper network
   to the same electrical testbench, preserving the ideal-bus model as a
   regression reference.
3. Define the required input range, bandwidth/latency, output/ADC range,
   resolution/noise budget, supply rails and power limits. Use those
   requirements to select candidate components rather than assuming the
   exploratory 0.1 mV / 100 ohm point is final.
4. Add model-backed noise, load, supply, temperature and component-tolerance
   analysis. Include thermal/current-density checks and documented limits.
5. Complete graph-to-PCB mapping for activation and inter-layer interfaces.
   A Linear-only board export is not a complete neural-network implementation.
6. Confirm the stackup and fabrication rules with a board house, obtain DFM
   feedback, then freeze Gerbers/drills for a prototype build.
7. Measure the fabricated board and compare trace/bus resistance, transfer
   function, noise, bandwidth and thermal behavior against the models.

Do not order the current Gerber package as a production or validated
prototype design. It is an experimental CAD artifact until the electrical,
manufacturing and physical-measurement gates above are complete.

## Vendor op-amp characterization harness

The backend now includes `generate_vendor_opamp_tia_characterization_deck()` in `n2s.backend.pcb_frontend`. It wraps an explicitly supplied five-pin op-amp SPICE subcircuit in a single-channel TIA testbench and emits operating-point, AC (1 Hz to 100 MHz) and pulse-transient analyses. The pin order is explicit and configurable; the default is non-inverting input, inverting input, positive supply, negative supply, output. The caller must verify this order and the allowed supply rails against the exact vendor model documentation. The harness does not select or endorse an op-amp, and its default ±5 V supply is only a testbench default, not a board specification.

Example:

```python
from n2s.backend.pcb_frontend import generate_vendor_opamp_tia_characterization_deck

deck, report = generate_vendor_opamp_tia_characterization_deck(
    "vendor_model.lib",
    "VENDOR_OPAMP_SUBCKT",
    instance_pin_order=("inp", "inn", "vplus", "vminus", "out"),
    supply_positive_v=2.5,
    supply_negative_v=-2.5,
    feedback_resistance_ohm=10_000,
    feedback_capacitance_f=10e-12,
)
```

Write `deck` to a `.cir` file and run it with ngspice. The testbench writes `tia_ac_response.csv` and `tia_transient_response.csv`. The backend now also exposes `summarize_vendor_tia_ac_response()` and `summarize_vendor_tia_transient_response()` for validated NumPy samples. The AC summary reports low-frequency transimpedance, the first -3 dB crossing and gain peaking. The transient summary reports final output, peak magnitude, overshoot and settling time against a configurable relative band. Both reject malformed/non-finite sample arrays and label their scope explicitly. These are closed-loop transfer/step-response metrics only; they do not measure loop gain or phase margin. The standalone harness still does not include PCB parasitics, real source networks, common-mode variation, noise analysis or a verified stability sweep.

The electrical budget is still an ideal DC estimate: it assumes ideal input voltage sources and virtual-ground output nodes. It is useful for rejecting obviously excessive current and power, but it is not an amplifier stability, thermal, signal-integrity or transient analysis.

When `--simulate` is enabled, the command runs all four generated electrical decks: the ideal matrix baseline, standalone finite-gain front end, distributed bus/via network with ideal summing clamps, and combined distributed-copper plus finite-gain TIA model. The latter two write `distributed_copper_simulation/simulation_report.json` and `distributed_copper_with_frontend_simulation/simulation_report.json`. These contain simulated output voltages and identify the generic behavioural model; they are useful for local experimentation but are not vendor-op-amp qualification or stability signoff.\n\n## Run

Prepare a 4 x 4 NumPy matrix of trained weights and an optional four-element input vector:

    n2s pcb-copper-prototype weights.npy --input input.npy --output output/pcb-copper --simulate

The command writes:

- geometry_report.json — target and reconstructed weights, each trace's width/length/resistance, and error metrics.
- matrix.spice — first-order differential-resistor matrix deck.
- geometry_preview.svg — schematic summary, not a fabrication layout.
- resistor_routes.json — resistor centerline coordinates, endpoint pads, logical net labels and geometric validation.
- resistor_routes.svg — scaled preview of isolated resistor centerlines; it does not render buses or pads.
- bus_routes.json — layer-separated input/output bus centerlines, plated-through-hole endpoint interconnect records and geometric clearance checks.
- electrical_topology.json — 32 finite-resistance copper elements connected between 12 logical input/output nodes; explicitly records that the current one-net KiCad geometry is not an equivalent circuit netlist.
- crossbar.kicad_pcb — native four-layer, one-net geometry-only KiCad board.
- electrical/crossbar_electrical.kicad_pcb — 12-logical-net board with 32 copper-path net-tie footprints and 32 filled copper polygons.
- kicad_board_report.json — footprint, pad, track, connectivity-model and explicit copper-clearance summary.
- N2S.pretty/Endpoint_TH.kicad_mod, N2S.pretty/CopperResistor_NetTie.kicad_mod and fp-lib-table — bundled endpoint and net-tie footprint libraries.
- crossbar.kicad_pro — minimal KiCad project file.
- kicad_drc.json — KiCad 9.0.8 CLI design-rule-check output (0 violations / 0 unconnected items on the CI test matrix).
- gerbers/ and electrical/gerbers/ — per-layer Gerber outputs for both board variants.
- drill/ and electrical/drill/ — Excellon plated-hole drill files and drill maps for both board variants.
- ngspice_report.json and ngspice.log — ideal matrix simulation and numerical validation.
- frontend_simulation_report.json — standalone finite-gain frontend simulation.
- bus_aware_simulation_report.json and distributed_copper_simulation/simulation_report.json — distributed bus/via model and its simulation.
- bus_frontend_report.json and distributed_copper_with_frontend_simulation/simulation_report.json — combined distributed copper and generic finite-gain frontend model and simulation.
- frontend_report.json — assumptions and parameters for the generic finite-gain frontend.
- demo_summary.json — generated by the reproducible example; includes all four simulation output sets and diagnostic comparisons against the ideal matrix case.

Use --copper-thickness-um to evaluate another uniform layer thickness.


## Electrical requirements before component selection

The project now has a dedicated [analog electrical requirements and qualification record](analog-electrical-requirements.md). Its fields are intentionally unfilled: system input/output ranges, bandwidth, noise, rails, power, loads, stackup and fabrication constraints must come from the intended application and fabricator, not from exploratory SPICE defaults. Complete and approve that record before selecting an op-amp, driver, ADC or power components. The release gates in that record supersede any assumption that a clean CI run or KiCad DRC makes the current board fabrication-ready.


## Integrated vendor model and distributed copper

The new `n2s.backend.pcb_vendor_network.generate_vendor_opamp_distributed_copper_tia_deck()`
generator connects a supplied vendor op-amp subcircuit to every positive and
negative TIA channel while retaining the matrix, routed bus, via-barrel and
finite-driver resistances. It generates operating-point, closed-loop AC and
vector-pulse transient analyses. See the [vendor network characterization
guide](vendor-network-characterization.md) for a complete example and the
required model/pinout checks. This remains a characterization harness, not
component qualification or stability signoff.

## Reproducible first simulation

A deterministic end-to-end example, including input generation, all four ngspice simulation cases, output checks and a consolidated summary, is available in [`examples/pcb_copper_prototype/`](../examples/pcb_copper_prototype/README.md). Follow its README to run the prototype locally with Python and ngspice. The example is an exploratory simulation smoke test; it does not replace the electrical requirements, vendor-device qualification, stability analysis, board-house DFM or physical measurements described above.

## Ansys Q3D Extractor Student physical validation\n\nA separate [Q3D Extractor Student validation plan](q3d-extractor-student-validation.md) documents the 3D-conductor workflow for the Student Electronics Desktop package. Q3D is not SIwave: use it as a quasi-static field-solver cross-check of copper resistance and parasitics, and keep its exports separate from the existing SIwave-specific comparison adapters. The plan requires a STEP model that actually contains finite-thickness copper traces, pads and via barrels; a board-outline-only or logical-net-only import is insufficient. No Q3D solve has been run by CI or claimed yet.\n\n## Ansys SIwave handoff preparation

The CI workflow now runs `scripts/ci/prepare_siwave_validation.py` after
generating the reference PCB. It writes
`artifacts/pcb-copper/generated/siwave_validation/` containing:

- `copper_routes.csv`: all 32 weight-trace centerlines, widths, lengths,
  polarity and endpoint identifiers.
- `terminal_coordinates.csv`: coordinates and logical labels for all 64
  plated-through-hole endpoints, including the target bus layer.
- `expected_resistances.csv`: 209 analytical two-terminal reference rows
  (32 weight traces plus 177 bus/via elements). This is a model-derived
  comparison target, not an SIwave result.
- `siwave_handoff.json`: board dimensions, provisional stackup, terminal
  labels, reference-model paths and mandatory import checks.
- `README.md`: import and comparison procedure.

The package identifies the geometry-only KiCad board as the primary import
candidate and Gerber/Excellon as a fallback. The logical-net/net-tie board is
not selected as the primary field-solver input because its net-tie semantics
are a CAD connectivity construct. The geometry-only board has a single
logical net code, so the SIwave import must explicitly be checked to ensure
that the solver retains the physical copper geometry and does not collapse
the net into an ideal zero-ohm connection. If that check fails, stop and
change the import representation before running DC IR.

This CI step validates package generation and terminal bookkeeping only. It
does not install, invoke or validate Ansys SIwave. A real SIwave run still
requires a licensed installation, import-topology inspection, confirmed
fabricator stackup/plating data, mesh refinement and convergence evidence.
Record the exact SIwave version, material temperature, terminal definitions,
mesh settings and path-resistance output when that external run is performed.

### SIwave DC IR measurement definitions

The generated handoff now includes a three-part measurement plan to avoid comparing unlike resistance quantities:

1. **Isolated matrix traces:** measure each of the 32 copper weight paths between its two endpoint pads, with bus branches and shared trunks excluded. These values validate the weight resistor geometry.
2. **Bus and via elements:** measure the 113 routed bus-trace elements and 64 partial via-barrel elements using the endpoint pairs in `bus_resistance_network.json`. Where shared branches exist, isolate the element or account for network current division explicitly.
3. **Assembled network:** run documented one-source-at-a-time DC excitation cases at the 12 named logical nodes. Compare node voltages and currents against the distributed SPICE network using identical source and termination conditions.

An isolated trace resistance must never be compared directly with an assembled-network equivalent resistance. They are different measurements. The SIwave handoff manifest records these measurement groups and their required boundary conditions; the external user must record SIwave port/terminal definitions, mesh convergence and the imported copper continuity check.

### SIwave reference bundle fingerprints

The generated `siwave_handoff.json` now contains a SHA-256 digest for the
reference bundle and individual SHA-256 digests for the geometry-only KiCad
board, geometry report, resistor routes, bus routes, electrical topology,
distributed bus-resistance model, board report and both SIwave terminal/route
CSV files. Preserve this manifest with any external SIwave export. These
fingerprints make it possible to detect stale or mismatched reference inputs
before comparing solver results; they do not prove that SIwave imported the
same geometry correctly or that the solver converged.

The unit test recomputes each per-file digest from the generated files and
recomputes the aggregate bundle digest. This checks the fingerprint mechanism
against the exact bytes written by the package generator, rather than merely
checking digest formatting.


The passive AC comparator now requires numerical mesh evidence rather than accepting a lone `mesh_converged: true`: at least two refinement runs, the maximum elementwise relative change in the 12-port admittance, measured maximum absolute change, and separately approved relative/absolute thresholds. Both measured changes must satisfy the supplied thresholds. The handoff's suggested 2% remains explicitly unapproved; the comparator does not assume it as a design requirement. These fields remain operator-supplied evidence and must be backed by retained SIwave projects, mesh settings and raw matrices.
