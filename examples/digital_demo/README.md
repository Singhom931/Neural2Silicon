# Digital demo circuit testbench

This directory contains the self-checking testbench used against the generated compact 4-4-2 SystemVerilog design in the SKY130 physical-flow fixture.

The testbench checks eight packed INT8 input samples against outputs computed from the frozen INT8 weights, INT32 biases and Q31 requantization constants in the generated fixed-point model. It exercises the clocked wrapper's valid/data interface as well as arithmetic results.

The weights are a deterministic CI demonstration fixture generated from NumPy seed 7. They are not a trained user model or a product workload. A product circuit must be regenerated from the selected trained model and validated with its own held-out input vectors.

The tests workflow generates the model and RTL on every PR, compiles the generated core and wrapper with Icarus Verilog, and runs this testbench. The generated model, RTL, simulation output and synthesis artifacts are uploaded with that workflow run.
