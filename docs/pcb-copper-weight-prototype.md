# Geometry-encoded copper weight prototype

This experiment asks whether a trained, fixed matrix can be encoded directly into ordinary PCB copper geometry. It deliberately starts with a small 4 x 4 differential matrix and a bulk-copper DC model.

## What is implemented

The n2s.backend.pcb_copper module:

- Maps signed weights to positive/negative conductance pairs.
- Converts each target conductance into a copper trace resistance.
- Solves for trace length at candidate widths and a board-level copper thickness.
- Estimates whether a serpentine trace fits in a configured matrix cell.
- Quantizes trace length to a configurable fabrication grid and reports the resulting reconstructed-weight error.
- Emits a first-order ngspice deck using the geometry-derived resistances.
- Writes a JSON report and a schematic geometry summary SVG.

The default experiment uses 35 um copper, a 25 x 25 mm cell, 0.15-0.50 mm trace widths, 0.15 mm spacing, and a 0.1 mm trace-length grid. The differential conductance range corresponds to 0.15-1.5 ohm target traces. These are engineering starting assumptions, not a validated PCB process recipe.

## Important physical constraints

Copper thickness is selected for a PCB copper layer (for example, 0.5 oz, 1 oz or 2 oz). A normal PCB fabrication process does not independently vary copper thickness for each trace. This prototype therefore treats thickness as a stackup-level parameter, while length and width are selected per trace and shape is currently a serpentine packing model.

The resistance model is the bulk-copper DC equation:

    R = rho * L / (w * t)

The serpentine capacity is a geometric packing estimate, not an actual routed layout. It does not account for exact bend geometry, vias, pads, etch compensation, copper roughness, current crowding, mutual coupling, skin effect, parasitic capacitance, board temperature gradients, or field-solver effects. The SVG is a weight/geometry summary, not PCB artwork. No Gerber, drill file, DRC result, or fabrication-ready layout is generated yet.

Copper has very low resistivity. The initial low-ohm encoding range is chosen to keep required trace lengths within a small cell; it implies low input voltages and appreciable currents. The analog front end must be designed for the selected conductance, voltage, current, and TIA feedback resistance. The SPICE deck uses ideal input sources, virtual-ground clamps and behavioral TIAs; it is not a complete circuit simulation.

The first milestone is to compare the analytical report and SPICE result, then replace the packing estimate with a routed PCB implementation and manufacturing-rule checks. Only after that should a physical prototype be ordered.

## Run

Prepare a 4 x 4 NumPy matrix of trained weights and an optional four-element input vector:

    n2s pcb-copper-prototype weights.npy --input input.npy --output output/pcb-copper

The command writes:

- geometry_report.json — target and reconstructed weights, each trace's width/length/resistance, and error metrics.
- matrix.spice — first-order differential-resistor matrix deck.
- geometry_preview.svg — schematic summary, not a fabrication layout.

Use --copper-thickness-um to evaluate another uniform layer thickness.
