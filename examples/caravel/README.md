# Neural2Silicon Caravel integration — digital V1

This is the chip-level integration adapter for the first **digital-only** Neural2Silicon ASIC. It targets the Efabless Caravel user-project interface on SKY130A. Caravel supplies the predesigned harness, GPIO pad cells, ESD/power-pad structures and fixed wrapper geometry; N2S supplies a user macro and the matching `user_project_wrapper`. This directory does not implement a new custom pad ring.

## Integration structure

- `verilog/rtl/n2s_caravel_user_project.sv`: Wishbone-controlled N2S macro.
- `verilog/rtl/user_project_wrapper.sv`: Caravel-compatible top-level port list and 38-GPIO wrapper.
- `verilog/rtl/user_defines.v`: GPIO power-on modes; GPIO 5/6/7 expose busy/done/ready.
- `openlane/n2s_caravel_user_project/`: OpenLane 2 Classic hardening configuration for the N2S macro.
- `openlane/user_project_wrapper/`: fixed Caravel wrapper configuration, pin order and macro placement.
- `tb/tb_n2s_caravel_wishbone.sv`: self-checking bus-level inference and BIST regression, using the deterministic 4-4-2 CI network.

Only GPIO 5, 6 and 7 are user-driven; unused analog connections are high-impedance. GPIO 0–4 retain harness functions. The power ring and actual pad cells come from Caravel, not from this RTL wrapper.

## Wishbone register map

Addresses are byte offsets in the user-project slave window.

| Offset | Access | Meaning |
|---|---|---|
| `0x00` | W/R | Control: bit 0 starts inference; bit 1 clears done/overrun |
| `0x04` | W/R | Four packed signed INT8 inputs; feature 0 is bits 7:0 |
| `0x08` | R | Two packed signed INT8 outputs; output 0 is bits 7:0 |
| `0x0C` | R | Status: bit 0 done, bit 1 busy, bit 2 overrun |
| `0x10` | R | ID register, ASCII `N2S1` |
| `0x14` | W | BIST control: bit 0 starts an 8-vector functional self-test; bit 1 clears its result |
| `0x18` | R | BIST status: bit 0 done, bit 1 active, bit 2 pass, bit 3 fail, bits 6:4 last vector index |

A start is accepted only while idle. A start while busy sets sticky overrun. Completion raises sticky `done` and `user_irq[0]`; `user_irq[1]` reports overrun. GPIO 5/6/7 show busy/done/ready.

Wishbone provides functional test access to load vectors and observe outputs. V1 also has an eight-vector built-in functional self-test (BIST). The eight signed-INT8 input patterns are fixed, while `scripts/generate_bist_vectors.py` computes the expected outputs from the exact fixed-point model being hardened and emits `n2s_bist_vectors.vh` for synthesis. This checks the actual hardwired weights rather than stale demo outputs and reports pass/fail in the BIST status register and `user_irq[2]`. The current packed interface is four input features and two output features. **It is not a scan chain or ATPG implementation and does not claim structural stuck-at fault coverage.** Scan insertion, fault grading and the final manufacturing-test strategy remain release gates.

## Generate RTL from the actual trained model

The compact 4-4-2 model used in CI is only a smoke-test fixture. Use the final trained model and representative calibration data:

~~~bash
n2s verilog-ir path/to/model.json path/to/calibration.npy --module n2s_core --output examples/caravel/build/n2s_generated
~~~

The macro config expects the generated files under `examples/caravel/build/n2s_generated/sky130_openlane/src/`.

## Harden and integrate

1. Install a compatible SKY130A PDK/toolchain and pin the actual shuttle/PDK versions before submission. The repository vendors the two required Caravel fixed-geometry files from pinned upstream commit `27cbe49c90ba5362ad52c9968dd98e035c30c74f`; their source blob hashes are recorded in `vendor/caravel-harness.lock.json`.
2. Validate and copy the exact fixed wrapper DEF and canonical pin order from the hash-pinned vendor snapshot:

   ~~~bash
   python examples/caravel/scripts/setup_caravel.py
   ~~~

3. Generate the macro RTL as above.
4. Harden the N2S macro:

   ~~~bash
   python -m openlane --dockerized --flow Classic examples/caravel/openlane/n2s_caravel_user_project/config.json
   ~~~

5. Package the resulting macro views and inject the exact PVT/interconnect Liberty mappings into the wrapper config:

   ~~~bash
   python examples/caravel/scripts/package_caravel_macro.py
   ~~~

   The packager checks for GDS/LEF/netlist, min/nom/max SPEF and all nine SKY130 `min/nom/max × ff/ss/tt` Liberty views.
6. Harden the wrapper and build the full Caravel harness using the fixed DEF imported in step 2. Do not edit its pin placement, core ring, straps or die geometry. Run RTL/gate-level simulation, DRC, LVS, ERC, antenna, extracted STA, power-integrity and the official MPW precheck.

The hardened N2S macro is a leaf macro: its OpenLane config uses `FP_PDN_MULTILAYER=false` and `FP_PDN_CORE_RING=false`, exporting its `vccd1`/`vssd1` pins. The Caravel wrapper alone generates the top-level core ring and connects those macro supply pins using `PDN_MACRO_CONNECTIONS`. The wrapper configuration keeps `DIE_AREA=[0,0,2920,3520]` and `FP_DEF_TEMPLATE` at the top-level OpenLane config, matching the pinned harness and OpenLane's Caravel integration guide. Caravel's standard user area uses a fixed 2.92 mm × 3.52 mm geometry and fixed I/O placement; use the exact harness-provided fixed DEF and pin-order file instead of inventing replacements ([Caravel integration guide](https://openlane2.readthedocs.io/en/latest/usage/caravel/index.html)). This package is a starting integration adapter—not a completed Caravel GDS or signoff package.

## Outstanding limitations

- The CI fixture weights are demonstration parameters, not the final trained model.
- The 100 ns macro clock is an initial assumption, not a measured product frequency.
- Functional BIST provides known-vector checks but does not replace scan/ATPG or structural fault grading.
- The pinned Caravel fixed wrapper DEF and pin order are vendored, but the generated copy under `openlane/user_project_wrapper/fixed_dont_change/` is created by the setup script. The Caravel harness GDS, hardened macro GDS/LEF/netlist/SPEF/Liberty and a foundry precheck result are not yet committed.
- Analog crossbar/TIA/ReLU circuitry remains deferred from digital V1.
