# PCB copper analog prototype: first simulation

This example runs the fixed-weight copper prototype from NumPy inputs through
all four generated ngspice decks. It is a software simulation smoke test, not
a fabrication release or a qualified analog design.

## Requirements

- Python 3.10 or newer
- ngspice available on `PATH`
- The repository installed in editable mode

From the repository root:

```bash
python -m pip install -e .
ngspice --version
python examples/pcb_copper_prototype/run_demo.py
```

On Windows, install ngspice separately and make sure `ngspice.exe` is on
`PATH`. The KiCad CLI is not required for this simulation command; the
repository CI separately validates board DRC and fabrication-file export.

## What it does

The script creates a deterministic 4 × 4 signed weight matrix and a four-value
input vector, then runs:

1. Ideal geometry-derived matrix SPICE deck.
2. Standalone generic finite-gain TIA frontend.
3. Distributed copper/via bus network with ideal summing clamps.
4. Distributed copper/via network with the generic finite-gain TIA frontend.

It checks that all expected output voltages are present and finite, checks the
ideal matrix deck's numerical validation, and writes
`demo_summary.json` alongside the generated board, SPICE decks and reports.

To choose another output directory:

```bash
python examples/pcb_copper_prototype/run_demo.py --output output/my-copper-test
```

To use your own matrix and vector directly with the CLI, save them as NumPy
`.npy` files and run:

```bash
n2s pcb-copper-prototype weights.npy --input input.npy --output output/my-copper-test --simulate
```

The matrix must be two-dimensional; the input must match its input dimension.
The demo's board geometry defaults are intentionally explicit in the CLI:
35 µm copper, 25 mm × 25 mm cells, and 0.15–1.5 Ω target trace resistance.
These are prototype assumptions, not a board-house-approved stackup.

## Interpreting the results

- `ngspice_report.json` contains the ideal matrix simulation and its numerical
  comparison against the quantized-geometry reference.
- `frontend_simulation_report.json` compares the generic finite-gain frontend
  against the ideal reference. Differences are expected from finite source
  resistance, finite open-loop gain and output loading.
- `distributed_copper_simulation/simulation_report.json` contains the
  distributed bus/via result.
- `distributed_copper_with_frontend_simulation/simulation_report.json`
  contains the combined distributed-copper and frontend result.
- `geometry_report.json`, `resistor_routes.json`, `bus_routes.json`,
  `bus_resistance_network.json` and the KiCad board files describe the
  generated geometry and electrical abstraction.

The integrated frontend is a generic behavioural one-pole op-amp model. It is
not a vendor macromodel and does not establish loop stability, phase margin,
noise performance, thermal limits, manufacturing tolerances or measured
hardware accuracy. KiCad's net-tie board represents intentional logical
connectivity; finite resistor and bus resistance are represented in SPICE.
Do not submit these files for fabrication without completing the electrical
requirements, device-model, DFM and physical-validation work documented in the
main PCB copper prototype guide.


## Run the vendor-TIA software flow without a vendor model

If you do not have a device macromodel yet, you can still run the complete
vendor-TIA runner end to end using a generated synthetic behavioural amplifier:

```bash
python examples/pcb_copper_prototype/run_synthetic_vendor_tia_demo.py
```

This creates a deterministic 4 × 4 weight matrix, input vector and
`TESTAMP` behavioural SPICE subcircuit, then invokes
`run_vendor_tia.py` and runs ngspice. The generated
`simulation_summary.json`, SPICE deck and AC/transient CSVs are written under
`output/synthetic-vendor-tia-demo/simulation/`. Use `--output` to choose
another directory.

This is a software-pipeline smoke test only. `TESTAMP` is not a physical
amplifier model and its output must not be used to predict a real circuit.
For device-level experiments, use the `--model` and `--subcircuit`
arguments with the exact model supplied by the manufacturer, after checking
its pin order, supply requirements and operating limits.
