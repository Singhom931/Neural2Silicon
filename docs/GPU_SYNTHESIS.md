# Experimental GPU-assisted synthesis

## Compatibility contract

The GPU path is **optional**. The existing partitioned Yosys backend remains the
default and retains adaptive neuron grouping, bounded CPU workers, RAM-aware
throttling, scratch-directory selection, live progress/ETA, journaled
checkpoints, pause/resume, Windows temporary-path handling, and final
hierarchical netlist assembly. No GPU dependency is added to the base Python
installation.

## First backend: CULS

N2S exposes an experimental AIG optimization adapter around
[CUHK-EDA/CULS](https://github.com/cuhk-eda/CULS). CULS documents GPU AIG
balancing, rewriting, refactoring and resubstitution, and a standalone
`gpuls` executable. It requires CMake >= 3.8, GCC >= 7.5 and CUDA 11.4–12.5.

Build CULS in a CUDA-capable Linux environment (WSL2 is the recommended path
for a Windows host with NVIDIA GPU passthrough):

```bash
git clone https://github.com/cuhk-eda/CULS.git
cd CULS
mkdir build && cd build
cmake ..
cmake --build . --parallel
```

The resulting executable is normally `build/gpuls`. Verify it can see the GPU
in the environment in which it was built before benchmarking.

## N2S invocation

Export a combinational AIG from a Yosys-generated partition, then run:

```bash
n2s optimize-aig-gpu input.aig --output optimized.aig --culs-executable /path/to/gpuls
```

On Windows, the executable and input/output paths can be passed as quoted
arguments; CULS itself is expected to run in a compatible Linux/WSL environment.

The command writes an adjacent `.n2s-report.json` containing runtime, byte
sizes, process output and explicit verification status. It does **not** claim
formal equivalence and does not replace the CPU netlist. Run a formal
equivalence check before adopting any optimized AIG.

## Planned integration gates

1. Confirm CULS builds and detects the RTX 3050 through WSL2.
2. Export representative N2S partition AIGs from Yosys.
3. Run CULS and compare wall time, AIG nodes/levels and output size against a
   CPU ABC baseline on the same inputs.
4. Prove equivalence with ABC/Yosys before accepting an optimized result.
5. Only then add a selectable GPU stage to the partition scheduler. Preserve
   CPU fallback, per-partition checkpoints, resumability, worker throttling,
   progress, logs and reports.
6. Benchmark the complete MNIST design end-to-end; report synthesis and
   verification time separately.

## Important limits

- CUDA-enabled PyTorch does not imply that the CUDA compiler toolkit or CULS
  is installed.
- CULS' open-source README documents AIG optimization. It does not establish
  that its standalone binary is a drop-in replacement for Yosys/ABC technology
  mapping or that it will be faster on N2S-generated circuits.
- The current adapter is an isolated experiment. It does not alter the stable
  CPU synthesis flow and is not yet wired into per-partition scheduling.
- No speedup is claimed until measured on the target hardware and workload.
