# Vendor TIA characterization with distributed copper

## Purpose

`n2s.backend.pcb_vendor_network.generate_vendor_opamp_distributed_copper_tia_deck()`
connects an explicitly supplied vendor SPICE subcircuit to the complete
geometry-derived 4-layer matrix network. Unlike the standalone vendor TIA
harness, this deck includes the matrix resistors, bus branches and trunks,
partial via-barrel resistances, finite input-driver resistance, and one
vendor-model TIA for each positive and negative output branch.

The generator does not choose a component or validate a manufacturer's model.
The model file, subcircuit name, five-pin mapping, supply rails, feedback
network and load are explicit inputs.

## Example

Generate the geometry and network using the same reports as the PCB prototype:

```python
import numpy as np

from n2s.backend.pcb_copper import encode_fixed_weight_matrix
from n2s.backend.pcb_route import build_resistor_routes
from n2s.backend.pcb_bus import build_bus_routes
from n2s.backend.pcb_network import build_bus_resistance_network
from n2s.backend.pcb_vendor_network import (
    generate_vendor_opamp_distributed_copper_tia_deck,
)

weights = np.array([
    [1.0, -0.5, 0.25, 0.0],
    [-0.25, 0.75, 0.0, -1.0],
    [0.5, 0.125, -0.75, 0.25],
    [0.0, -0.5, 1.0, -0.25],
])
design = encode_fixed_weight_matrix(weights)
routes = build_resistor_routes(design)
buses = build_bus_routes(routes)
network = build_bus_resistance_network(buses)

deck, report = generate_vendor_opamp_distributed_copper_tia_deck(
    design,
    network,
    routes,
    input_vector=[0.5, -0.25, 0.75, 1.0],
    model_file="vendor_opamp.lib",
    subcircuit_name="VENDOR_OPAMP",
    instance_pin_order=("inp", "inn", "vplus", "vminus", "out"),
    supply_positive_v=2.5,
    supply_negative_v=-2.5,
    input_voltage_scale_v=1e-4,
    input_driver_resistance_ohm=0.1,
    feedback_resistance_ohm=100.0,
    feedback_capacitance_f=1e-12,
)

with open("vendor_distributed_tia.cir", "w", encoding="utf-8") as stream:
    stream.write(deck)
```

Run the generated deck with ngspice from its output directory:

```sh
ngspice -b vendor_distributed_tia.cir
```

## Analyses and artifacts

The generated deck performs:

- **Operating point:** prints each differential output voltage.
- **Closed-loop AC:** sweeps 1 Hz to 100 MHz and writes one
  `vendor_network_ac_response_<row>.csv` file per output.
- **Transient:** applies a vector-scaled input pulse and writes one
  `vendor_network_transient_response_<row>.csv` file per output.

The returned report records the exact model path, subcircuit and pin mapping,
supply and interface parameters, matrix/bus/via element counts, analysis
scopes, and limitations. `simulation_performed` remains false until the
caller actually runs ngspice.

## Model and signoff requirements

Before using a real device model:

1. Obtain the model from the component manufacturer and record its revision
   or hash and the matching datasheet revision.
2. Verify the subcircuit name and all five pin positions against the model
   documentation. Do not assume the default pin order is correct.
3. Check the chosen rails, common-mode range, output swing, output current,
   input current and model operating limits against the datasheet.
4. Review the DC operating point and ensure no channel is saturated or outside
   its permitted range.
5. Inspect AC response, peaking and transient behavior with the actual input,
   feedback network and load.
6. Add a separately validated loop-gain injection method before making any
   phase-margin or stability claim. Closed-loop transfer response is not a
   loop-gain measurement.

The current deck is still a first-order board model. It does not include
integrated noise, supply/load/temperature/component corners, thermal/current
density analysis, field-solver parasitics, manufacturing tolerances or
physical measurements. The stackup and via-plating assumptions remain
provisional. A clean simulation or KiCad DRC does not approve the board for
fabrication.
