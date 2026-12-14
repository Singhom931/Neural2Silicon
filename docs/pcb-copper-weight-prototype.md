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
- Can run ngspice and compare simulated output voltages with the quantized-geometry matrix reference.
- Writes a JSON report and a schematic geometry summary SVG.
- Generates deterministic 2-D Manhattan serpentine centerlines for each positive/negative resistor path and exports `resistor_routes.json` plus a scaled `resistor_routes.svg`.

The default experiment uses 35 um copper, a 25 x 25 mm cell, 0.15-0.50 mm trace widths, 0.15 mm spacing, and a 0.1 mm trace-length grid. The differential conductance range corresponds to 0.15-1.5 ohm target traces. These are engineering starting assumptions, not a validated PCB process recipe.

## Important physical constraints

Copper thickness is selected for a PCB copper layer (for example, 0.5 oz, 1 oz or 2 oz). A normal PCB fabrication process does not independently vary copper thickness for each trace. This prototype therefore treats thickness as a stackup-level parameter, while length and width are selected per trace and shape is currently a serpentine packing model.

The resistance model is the bulk-copper DC equation:

    R = rho * L / (w * t)

The new resistor route export is an actual 2-D centerline polyline for each isolated resistor segment, with trace-width strokes in its SVG preview. It is not yet a connected PCB layout: input/output buses, terminal pads, vias, layer transitions, net connectivity, copper polygon offsets and bend compensation are not generated. The route-length check verifies centerline lengths and cell bounds only; it is not a PCB DRC result. The schematic SVG remains a weight/geometry summary. No Gerber, drill file, DRC result, or fabrication-ready layout is generated yet.

The centerline router uses horizontal runs separated by trace-width-plus-clearance pitch, joined by vertical segments. It places positive and negative branches in separate side-by-side lanes. The generated JSON records every route's coordinates, layer, width, endpoints and centerline-length error. These isolated paths are a stepping stone toward a connected KiCad board, not evidence that the full matrix can yet be routed without crossings.

Copper has very low resistivity. The initial low-ohm encoding range is chosen to keep required trace lengths within a small cell; it implies low input voltages and appreciable currents. The analog front end must be designed for the selected conductance, voltage, current, and TIA feedback resistance. The SPICE deck uses ideal input sources, virtual-ground clamps and behavioral TIAs; it is not a complete circuit simulation.

The first milestone is to compare the analytical report and SPICE result, then replace the packing estimate with a routed PCB implementation and manufacturing-rule checks. Only after that should a physical prototype be ordered.

The electrical budget is still an ideal DC estimate: it assumes ideal input voltage sources and virtual-ground output nodes. It is useful for rejecting obviously excessive current and power, but it is not an amplifier stability, thermal, signal-integrity or transient analysis.

## Run

Prepare a 4 x 4 NumPy matrix of trained weights and an optional four-element input vector:

    n2s pcb-copper-prototype weights.npy --input input.npy --output output/pcb-copper --simulate

The command writes:

- geometry_report.json — target and reconstructed weights, each trace's width/length/resistance, and error metrics.
- matrix.spice — first-order differential-resistor matrix deck.
- geometry_preview.svg — schematic summary, not a fabrication layout.
- resistor_routes.json — isolated resistor centerline coordinates and geometric validation.
- resistor_routes.svg — scaled preview of the isolated resistor centerlines; no buses or pads.
- ngspice_report.json and ngspice.log — generated when --simulate is used.

Use --copper-thickness-um to evaluate another uniform layer thickness.
