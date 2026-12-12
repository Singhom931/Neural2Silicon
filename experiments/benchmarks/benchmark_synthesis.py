"""Compare monolithic and per-neuron parallel Yosys synthesis.

Example:
  python experiments/benchmarks/benchmark_synthesis.py ^
    --model output/mnist/model.json ^
    --calibration output/mnist/calibration.npy ^
    --output output/mnist/synthesis_benchmark ^
    --jobs 4 --priority normal --cpu-cores 0

This benchmark performs real Yosys synthesis twice. It does not estimate or
predict speedups. Use a small model first before running a large network.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from n2s.backend.parallel import synthesize_partitioned
from n2s.backend.verilog import export_verilog
from n2s.backend.yosys import synthesize_verilog
from n2s.export import load_json
from n2s.fixedpoint import compile_fixed_point


def _load_calibration(path: Path) -> list[np.ndarray]:
    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        try:
            return [loaded[key] for key in loaded.files]
        finally:
            loaded.close()
    return [loaded]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("output/synthesis-benchmark"))
    parser.add_argument("--module", default="n2s_core")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--neurons-per-partition", type=int, default=0)
    parser.add_argument("--scratch-dir", type=Path, default=None)
    parser.add_argument("--priority", choices=["low", "below-normal", "normal"], default="normal")
    parser.add_argument("--cpu-cores", type=int, default=0,
                        help="monolithic Yosys CPU affinity limit; 0 means unrestricted")
    parser.add_argument("--skip-monolithic", action="store_true",
                        help="run only the parallel flow")
    parser.add_argument(
        "--baseline-monolithic-seconds", type=float, default=None,
        help="compare a parallel-only run against a previously measured monolithic wall time",
    )
    args = parser.parse_args()

    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    if args.baseline_monolithic_seconds is not None:
        if args.baseline_monolithic_seconds <= 0:
            parser.error("--baseline-monolithic-seconds must be positive")
        if not args.skip_monolithic:
            parser.error("--baseline-monolithic-seconds requires --skip-monolithic")
    if args.neurons_per_partition < 0:
        parser.error("--neurons-per-partition cannot be negative")
    if args.cpu_cores < 0:
        parser.error("--cpu-cores cannot be negative")

    graph = load_json(args.model)
    fixed = compile_fixed_point(graph, _load_calibration(args.calibration))
    destination = args.output.expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    results: dict[str, object] = {
        "schema": "n2s.synthesis-benchmark/v1",
        "model": str(args.model.resolve()),
        "calibration": str(args.calibration.resolve()),
        "module": args.module,
        "yosys_workers": args.jobs,
        "neurons_per_partition": args.neurons_per_partition,
        "scratch_directory": str(args.scratch_dir.resolve()) if args.scratch_dir else None,
        "baseline_monolithic_seconds": args.baseline_monolithic_seconds,
        "priority": args.priority,
        "runs": {},
        "comparison": None,
        "warning": (
            "Compare only runs on the same machine, with the same Yosys version, "
            "and similar system load. Generic cell count is not physical area."
        ),
    }

    if not args.skip_monolithic:
        monolithic_dir = destination / "monolithic"
        monolithic_dir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        rtl_path = export_verilog(
            fixed, monolithic_dir / "model.sv", module_name=args.module
        )
        mono_report = synthesize_verilog(
            rtl_path,
            monolithic_dir / "synthesis",
            module_name=args.module,
            resume=False,
            priority=args.priority,
            cpu_cores=args.cpu_cores or None,
        )
        mono_wall = time.perf_counter() - started
        results["runs"]["monolithic"] = {
            "wall_seconds": round(mono_wall, 3),
            "generic_cell_count": mono_report["generic_cell_count"],
            "phase_durations_seconds": mono_report["phase_durations_seconds"],
            "report": str(monolithic_dir / "synthesis" / "synthesis_report.json"),
        }

    parallel_dir = destination / "parallel"
    started = time.perf_counter()
    parallel_report = synthesize_partitioned(
        fixed,
        parallel_dir,
        module_name=args.module,
        jobs=args.jobs,
        resume=False,
        priority=args.priority,
        neurons_per_partition=args.neurons_per_partition,
        scratch_dir=args.scratch_dir,
    )
    parallel_wall = time.perf_counter() - started
    results["runs"]["parallel"] = {
        "wall_seconds": round(parallel_wall, 3),
        "flattened_generic_cell_count": parallel_report["flattened_generic_cell_count"],
        "partition_count": parallel_report["partition_count"],
        "workers": parallel_report["parallel_workers"],
        "partition_wall_seconds": parallel_report["partition_wall_seconds"],
        "final_assembly_seconds": parallel_report["final_assembly_seconds"],
        "report": str(parallel_dir / "synthesis_report.json"),
    }

    if "monolithic" in results["runs"]:
        mono = results["runs"]["monolithic"]
        mono_time = float(mono["wall_seconds"])
        speedup = mono_time / parallel_wall if parallel_wall > 0 else None
        results["comparison"] = {
            "wall_time_speedup": round(speedup, 4) if speedup is not None else None,
            "monolithic_wall_seconds": round(mono_time, 3),
            "parallel_wall_seconds": round(parallel_wall, 3),
            "parallel_vs_monolithic_generic_cell_ratio": (
                round(
                    int(parallel_report["flattened_generic_cell_count"])
                    / int(mono["generic_cell_count"]),
                    4,
                )
                if int(mono["generic_cell_count"]) > 0 else None
            ),
        }
    elif args.baseline_monolithic_seconds is not None:
        baseline = args.baseline_monolithic_seconds
        speedup = baseline / parallel_wall if parallel_wall > 0 else None
        results["comparison"] = {
            "wall_time_speedup": round(speedup, 4) if speedup is not None else None,
            "monolithic_wall_seconds": round(baseline, 3),
            "parallel_wall_seconds": round(parallel_wall, 3),
            "baseline_source": "previously measured monolithic run supplied by user",
            "parallel_vs_monolithic_generic_cell_ratio": None,
        }

    report_path = destination / "benchmark_report.json"
    report_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"\nBenchmark report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
