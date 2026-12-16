# Sequential one-multiplier-per-neuron experiment

This branch contains an experimental cycle-driven SystemVerilog backend.

Generate the RTL with:

```bash
n2s verilog-sequential-ir output/demo/model.json calibration.npy \
  --module n2s_sequential \
  --output output/sequential-verilog
```

The generated module accepts a packed INT8 input vector and exposes `clk`,
active-low `rst_n`, `start`, `ready`, `out_valid`, and a packed INT8 output.
Pulse `start` for one clock while `ready` is high. The design reuses one
weight multiplier per output neuron over input features. Neurons in a layer
run concurrently; layers execute sequentially.

This is not the speed-optimized target architecture. It is an area/latency
trade-off to benchmark against the existing combinational fully parallel
backend. Multiplier count alone is not a chip-area estimate: muxes,
accumulators, requantization, control and routing must also be measured.
