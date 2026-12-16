"""N2S command line."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def _write_graph(graph, output_dir: str) -> None:
    from n2s.export import export_dot, export_json, export_summary
    from n2s.ir import validate_graph
    validate_graph(graph)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    export_json(graph, destination / "model.json")
    export_dot(graph, destination / "model.dot")
    export_summary(graph, destination / "summary.txt")


def _demo(output_dir: str, *, compact: bool = False) -> int:
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise SystemExit("Install PyTorch with: pip install -e '.[pytorch]'") from exc
    from n2s.frontend.pytorch import from_pytorch
    from n2s.validation import compare_outputs
    torch.manual_seed(7)
    input_features = 4 if compact else 8
    if compact:
        model = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2)).eval()
        model_name = "n2s_demo_mlp_compact"
    else:
        model = nn.Sequential(
            nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 2)
        ).eval()
        model_name = "n2s_demo_mlp"
    graph = from_pytorch(
        model, torch.randn(1, input_features), model_name=model_name
    )
    _write_graph(graph, output_dir)
    result = compare_outputs(model, graph, torch.randn(5, input_features))
    destination = Path(output_dir)
    (destination / "validation.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(graph.summary())
    print(f"\nNumerical validation: {result}")
    print(f"\nArtifacts written to: {destination.resolve()}")
    return 0 if result["passed"] else 1


def _import_onnx(model_path: str, output_dir: str) -> int:
    from n2s.frontend.onnx import from_onnx
    graph = from_onnx(model_path)
    _write_graph(graph, output_dir)
    print(graph.summary())
    print(f"\nONNX import successful. Artifacts written to: {Path(output_dir).resolve()}")
    return 0


def _quantize_ir(model_path: str, output_dir: str, bits: int, per_channel: bool) -> int:
    from n2s.export import load_json
    from n2s.quantization import quantize_graph_weights
    graph = load_json(model_path)
    quantized = quantize_graph_weights(graph, bits=bits, per_channel=per_channel)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "quantized_model.json").write_text(
        json.dumps(quantized.to_dict(), indent=2), encoding="utf-8"
    )
    (destination / "quantization_report.json").write_text(
        json.dumps(quantized.report(), indent=2), encoding="utf-8"
    )
    print(json.dumps(quantized.report(), indent=2))
    print(f"\nQuantized artifacts written to: {destination.resolve()}")
    return 0


def _load_calibration(calibration_path: str) -> list[np.ndarray]:
    loaded = np.load(calibration_path, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        try:
            return [loaded[key] for key in loaded.files]
        finally:
            loaded.close()
    return [loaded]


def _fixedpoint_ir(
    model_path: str,
    calibration_path: str,
    output_dir: str,
    validation_path: str | None = None,
    atol: float = 0.05,
    rtol: float = 0.05,
) -> int:
    from n2s.export import load_json
    from n2s.fixedpoint import compile_fixed_point, validate_fixed_point

    graph = load_json(model_path)
    calibration_batches = _load_calibration(calibration_path)
    fixed = compile_fixed_point(graph, calibration_batches)
    validation_batches = (
        _load_calibration(validation_path) if validation_path else calibration_batches
    )
    validation_report = validate_fixed_point(
        fixed, validation_batches, atol=atol, rtol=rtol
    )
    validation_report["dataset"] = (
        "independent_validation" if validation_path else "calibration_reused"
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "fixedpoint_model.json").write_text(
        json.dumps(fixed.to_dict(), indent=2), encoding="utf-8"
    )
    (destination / "fixedpoint_report.json").write_text(
        json.dumps(fixed.report(), indent=2), encoding="utf-8"
    )
    (destination / "validation_report.json").write_text(
        json.dumps(validation_report, indent=2), encoding="utf-8"
    )
    print(json.dumps(fixed.report(), indent=2))
    print(json.dumps(validation_report, indent=2))
    print(f"\nFixed-point artifacts written to: {destination.resolve()}")
    return 0 if validation_report["passed"] else 1


def _verilog_ir(
    model_path: str,
    calibration_path: str,
    output_dir: str,
    module_name: str = "n2s_model",
) -> int:
    from n2s.backend.verilog import export_verilog
    from n2s.export import load_json
    from n2s.fixedpoint import compile_fixed_point

    graph = load_json(model_path)
    fixed = compile_fixed_point(graph, _load_calibration(calibration_path))
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    export_verilog(fixed, destination / "model.sv", module_name=module_name)
    from n2s.backend.openlane import prepare_sky130_design
    sky130_report = prepare_sky130_design(
        destination / "model.sv",
        destination / "sky130_openlane",
        int(fixed.graph.inputs[0].shape[1]),
        int(fixed.graph.outputs[0].shape[1]),
        core_module=module_name,
    )
    (destination / "fixedpoint_model.json").write_text(
        json.dumps(fixed.to_dict(), indent=2), encoding="utf-8"
    )
    (destination / "fixedpoint_report.json").write_text(
        json.dumps(fixed.report(), indent=2), encoding="utf-8"
    )
    rtl_report = {
        "schema": "n2s.verilog-report/v1",
        "module": module_name,
        "language": "SystemVerilog",
        "architecture": "combinational_single_sample_dense_datapath",
        "weight_implementation": "canonical signed-digit constants embedded as shift/add arithmetic",
        "bias_implementation": "signed INT32 constants embedded in accumulator arithmetic",
        "weight_rom_or_ram_inference": False,
        "simulated": False,
        "synthesized": False,
        "physical_layout_generated": False,
        "sky130_openlane_design": sky130_report,
        "limitations": [
            "One sample is processed per combinational evaluation.",
            "Only rank-2 sequential Linear, ReLU, Identity and shape-preserving Flatten are supported.",
            "RTL has not yet been simulated or synthesized by this command.",
        ],
    }
    (destination / "verilog_report.json").write_text(
        json.dumps(rtl_report, indent=2), encoding="utf-8"
    )
    print(json.dumps(rtl_report, indent=2))
    print(f"\nSystemVerilog and fixed-point artifacts written to: {destination.resolve()}")
    return 0


def _synthesize_verilog(
    verilog_path: str,
    output_dir: str,
    module_name: str = "n2s_model",
) -> int:
    from n2s.backend.yosys import synthesize_verilog

    report = synthesize_verilog(verilog_path, output_dir, module_name=module_name)
    print(json.dumps(report, indent=2))
    print(f"\nSynthesis artifacts written to: {Path(output_dir).resolve()}")
    return 0


def _run_openlane_sky130(
    design_dir: str,
    pdk_root: str | None,
    dockerized: bool,
) -> int:
    from n2s.backend.openlane import run_openlane

    report = run_openlane(
        design_dir,
        pdk_root=pdk_root,
        dockerized=dockerized,
        flow="Classic",
    )
    print(json.dumps(report, indent=2))
    return 0




def _analog_spice(
    model_path: str,
    input_path: str,
    output_dir: str,
    g_min: float | None,
    g_max: float | None,
    v_ref: float,
    simulate: bool,
    device_calibration_path: str | None = None,
) -> int:
    from n2s.backend.spice import generate_spice, run_ngspice
    from n2s.export import load_json

    graph = load_json(model_path)
    device_calibration = None
    if device_calibration_path:
        device_calibration = json.loads(
            Path(device_calibration_path).expanduser().read_text(encoding="utf-8")
        )
    loaded = np.load(input_path, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        try:
            if not loaded.files:
                raise ValueError("Input NPZ file contains no arrays.")
            sample = loaded[loaded.files[0]]
        finally:
            loaded.close()
    else:
        sample = loaded

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    deck, report = generate_spice(
        graph, sample, g_min=g_min, g_max=g_max, v_ref=v_ref,
        device_calibration=device_calibration,
    )
    deck_path = destination / "analog_model.cir"
    deck_path.write_text(deck, encoding="utf-8")
    report["deck"] = str(deck_path.resolve())
    (destination / "analog_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    if simulate:
        simulation = run_ngspice(deck_path, destination)
        expected_volts = (
            np.asarray(report["reference_output"], dtype=np.float64)
            * float(report["output_voltage_scale"])
        )
        nodes = report["output_nodes"]
        if not simulation["all_output_voltages_parsed"]:
            simulation["numerical_validation"] = {
                "passed": False,
                "reason": "ngspice output-node voltages could not all be parsed",
            }
        else:
            actual_volts = np.asarray(
                [simulation["output_voltages"][node] for node in nodes],
                dtype=np.float64,
            )
            errors = actual_volts - expected_volts
            passed = bool(np.allclose(actual_volts, expected_volts, rtol=1e-5, atol=1e-7))
            simulation["numerical_validation"] = {
                "passed": passed,
                "reference_output_volts": expected_volts.tolist(),
                "simulated_output_volts": actual_volts.tolist(),
                "max_absolute_error_volts": float(np.max(np.abs(errors))) if errors.size else 0.0,
                "rtol": 1e-5,
                "atol": 1e-7,
            }
        (destination / "ngspice_report.json").write_text(
            json.dumps(simulation, indent=2), encoding="utf-8"
        )
        print(json.dumps(simulation, indent=2))
        if not simulation["numerical_validation"]["passed"]:
            return 1
    else:
        print("SPICE deck generated. Use --simulate to run ngspice.")
    return 0




def _sky130_analog_spice(
    model_path: str,
    input_path: str,
    pdk_root: str,
    output_dir: str,
    corner: str,
    g_min: float,
    g_max: float,
    v_ref: float,
    resistor_width_um: float,
    max_resistor_length_um: float,
    simulate: bool,
) -> int:
    from n2s.backend.sky130_analog import generate_sky130_resistor_crossbar
    from n2s.backend.spice import run_ngspice
    from n2s.export import load_json

    graph = load_json(model_path)
    loaded = np.load(input_path, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        try:
            if not loaded.files:
                raise ValueError("Input NPZ file contains no arrays.")
            sample = loaded[loaded.files[0]]
        finally:
            loaded.close()
    else:
        sample = loaded

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    deck, report = generate_sky130_resistor_crossbar(
        graph,
        sample,
        pdk_root=pdk_root,
        corner=corner,
        g_min=g_min,
        g_max=g_max,
        v_ref=v_ref,
        resistor_width_um=resistor_width_um,
        max_resistor_length_um=max_resistor_length_um,
    )
    deck_path = destination / "sky130_analog_model.cir"
    deck_path.write_text(deck, encoding="utf-8")
    report["deck"] = str(deck_path.resolve())
    report_path = destination / "sky130_analog_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

    if not simulate:
        print("SKY130 resistor deck generated. Use --simulate to run it with ngspice.")
        return 0

    simulation = run_ngspice(deck_path, destination)
    expected_volts = (
        np.asarray(report["reference_output"], dtype=np.float64) * float(v_ref)
    )
    nodes = report["output_nodes"]
    if not simulation["all_output_voltages_parsed"]:
        validation = {
            "passed": False,
            "reason": "ngspice output-node voltages could not all be parsed.",
        }
    else:
        actual_volts = np.asarray(
            [simulation["output_voltages"][node] for node in nodes],
            dtype=np.float64,
        )
        errors = actual_volts - expected_volts
        validation = {
            "passed": bool(np.allclose(actual_volts, expected_volts, rtol=0.02, atol=1e-5)),
            "reference_output_volts": expected_volts.tolist(),
            "simulated_output_volts": actual_volts.tolist(),
            "max_absolute_error_volts": (
                float(np.max(np.abs(errors))) if errors.size else 0.0
            ),
            "rtol": 0.02,
            "atol": 1e-5,
        }
    simulation["numerical_validation"] = validation
    simulation["comparison_target"] = (
        "floating-point N2S IR; PDK device-model deviation is reported, not assumed zero"
    )
    simulation_path = destination / "sky130_ngspice_report.json"
    simulation_path.write_text(json.dumps(simulation, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(simulation, indent=2))
    return 0 if validation["passed"] else 1




def _write_sky130_provenance(pdk_root: str, destination: Path, deck_path: Path, report: dict) -> None:
    """Persist the exact device-model inputs used by a SKY130 analog run."""
    from n2s.backend.sky130_provenance import sky130_pdk_provenance

    manifest = sky130_pdk_provenance(pdk_root)
    manifest_path = destination / "sky130_pdk_provenance.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    report["deck_sha256"] = hashlib.sha256(deck_path.read_bytes()).hexdigest()
    report["pdk_provenance"] = {
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": manifest["manifest_sha256"],
        "file_count": manifest["file_count"],
        "schema": manifest["schema"],
    }
    report["qualification"] = {
        "status": "incomplete",
        "reason": (
            "Deck generation and simulator execution do not establish electrical "
            "qualification; required measurements and acceptance limits are not "
            "yet complete."
        ),
        "required_evidence_missing": [
            "validated DC operating-point measurements",
            "complex AC gain/transimpedance and phase response",
            "validated loop-gain stability measurements",
            "transient settling, slew-rate and overload measurements",
            "input- and output-referred noise measurements",
            "documented PVT-corner results and acceptance limits",
        ],
    }



def _sky130_ota_spice(
    pdk_root: str,
    output_dir: str,
    corner: str,
    vdd: float,
    input_common_mode: float,
    bias_resistance_ohm: float,
    input_differential: float,
    transistor_length_um: float,
    input_width_um: float,
    load_width_um: float,
    tail_width_um: float,
    load_capacitance_f: float,
    simulate: bool,
) -> int:
    from n2s.backend.sky130_ota import generate_sky130_ota
    from n2s.backend.spice import run_ngspice

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    deck, report = generate_sky130_ota(
        pdk_root=pdk_root,
        corner=corner,
        vdd=vdd,
        input_common_mode=input_common_mode,
        bias_resistance_ohm=bias_resistance_ohm,
        input_differential=input_differential,
        transistor_length_um=transistor_length_um,
        input_width_um=input_width_um,
        load_width_um=load_width_um,
        tail_width_um=tail_width_um,
        load_capacitance_f=load_capacitance_f,
    )
    deck_path = destination / "sky130_ota.cir"
    deck_path.write_text(deck, encoding="utf-8")
    report["deck"] = str(deck_path.resolve())
    _write_sky130_provenance(pdk_root, destination, deck_path, report)
    report_path = destination / "sky130_ota_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

    if simulate:
        simulation = run_ngspice(deck_path, destination)
        report["simulation_performed"] = bool(simulation["simulation_performed"])
        report["simulation"] = simulation
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(simulation, indent=2))
        return 0 if simulation["simulation_performed"] else 1

    print("SKY130 OTA deck generated. Use --simulate to run ngspice with the PDK models.")
    return 0



def _sky130_tia_spice(
    pdk_root: str,
    output_dir: str,
    corner: str,
    vdd: float,
    input_common_mode: float,
    bias_resistance_ohm: float,
    feedback_resistance_ohm: float,
    feedback_capacitance_f: float,
    input_current_peak_a: float,
    input_frequency_hz: float,
    simulate: bool,
) -> int:
    from n2s.backend.sky130_tia import generate_sky130_tia
    from n2s.backend.spice import run_ngspice

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    deck, report = generate_sky130_tia(
        pdk_root=pdk_root,
        corner=corner,
        vdd=vdd,
        input_common_mode=input_common_mode,
        bias_resistance_ohm=bias_resistance_ohm,
        feedback_resistance_ohm=feedback_resistance_ohm,
        feedback_capacitance_f=feedback_capacitance_f,
        input_current_peak_a=input_current_peak_a,
        input_frequency_hz=input_frequency_hz,
    )
    deck_path = destination / "sky130_tia.cir"
    deck_path.write_text(deck, encoding="utf-8")
    report["deck"] = str(deck_path.resolve())
    _write_sky130_provenance(pdk_root, destination, deck_path, report)
    report_path = destination / "sky130_tia_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

    if simulate:
        simulation = run_ngspice(deck_path, destination)
        report["simulation_performed"] = bool(simulation["simulation_performed"])
        report["simulation"] = simulation
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(simulation, indent=2))
        return 0 if simulation["simulation_performed"] else 1

    print("SKY130 TIA deck generated. Use --simulate to run ngspice with the PDK models.")
    return 0



def _calibrate_analog_device(
    model_file: str,
    output_dir: str,
    subcircuit: str,
    parameter: str,
    parameter_values: list[float],
    read_voltage: float,
    tie_nodes: list[str],
    fixed_param_specs: list[str],
    library_section: str | None,
) -> int:
    from n2s.backend.spice import calibrate_conductance_device

    fixed_parameters: dict[str, float] = {}
    for assignment in fixed_param_specs:
        if "=" not in assignment:
            raise ValueError(f"Fixed parameter must use key=value syntax: {assignment!r}")
        key, raw_value = assignment.split("=", 1)
        key = key.strip()
        if not key or key in fixed_parameters:
            raise ValueError(f"Fixed parameter name is empty or duplicated: {key!r}")
        try:
            fixed_parameters[key] = float(raw_value)
        except ValueError as exc:
            raise ValueError(f"Fixed parameter value must be numeric: {assignment!r}") from exc

    report = calibrate_conductance_device(
        model_file,
        output_dir,
        subcircuit=subcircuit,
        parameter=parameter,
        parameter_values=parameter_values,
        read_voltage=read_voltage,
        tie_nodes=tie_nodes,
        fixed_parameters=fixed_parameters,
        library_section=library_section,
    )
    print(json.dumps(report, indent=2))
    return 0


def _inspect_openlane(
    design_dir: str,
    run_dir: str | None,
    output_path: str | None,
) -> int:
    from n2s.backend.openlane import inspect_openlane_results

    report = inspect_openlane_results(design_dir, run_dir)
    destination = (
        Path(output_path).expanduser().resolve()
        if output_path
        else Path(design_dir).expanduser().resolve() / "openlane_inspection.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nOpenLane inspection report written to: {destination}")
    return 0 if report["run_directory_found"] else 1

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="n2s", description="Neural network to hardware compiler (early development)."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    demo = subparsers.add_parser("demo", help="compile a deterministic example MLP")
    demo.add_argument(
        "--compact", action="store_true",
        help="use a smaller 4-4-2 MLP for RTL and physical-design smoke tests",
    )
    demo.add_argument("--output", default="output/demo")
    onnx_parser = subparsers.add_parser("import-onnx", help="import a supported ONNX model")
    onnx_parser.add_argument("model", help="path to an ONNX model file")
    onnx_parser.add_argument("--output", default="output/onnx-import")
    quant_parser = subparsers.add_parser("quantize-ir", help="quantize weights in exported model.json")
    quant_parser.add_argument("model", help="path to N2S model.json")
    quant_parser.add_argument("--bits", type=int, default=8)
    quant_parser.add_argument("--per-tensor", action="store_true", help="use one scale per tensor")
    quant_parser.add_argument("--output", default="output/quantized")
    fixed_parser = subparsers.add_parser(
        "fixedpoint-ir", help="calibrate and compile an N2S graph into fixed-point inference"
    )
    fixed_parser.add_argument("model", help="path to N2S model.json")
    fixed_parser.add_argument("calibration", help="calibration .npy or .npz file")
    fixed_parser.add_argument(
        "--validation", default=None,
        help="independent validation .npy or .npz file (defaults to reusing calibration data)",
    )
    fixed_parser.add_argument("--atol", type=float, default=0.05)
    fixed_parser.add_argument("--rtol", type=float, default=0.05)
    fixed_parser.add_argument("--output", default="output/fixedpoint")
    verilog_parser = subparsers.add_parser(
        "verilog-ir", help="compile a calibrated N2S graph into constant-specialized SystemVerilog"
    )
    verilog_parser.add_argument("model", help="path to N2S model.json")
    verilog_parser.add_argument("calibration", help="calibration .npy or .npz file")
    verilog_parser.add_argument("--module", default="n2s_model", help="SystemVerilog module name")
    verilog_parser.add_argument("--output", default="output/verilog")
    synth_parser = subparsers.add_parser(
        "synthesize-verilog", help="synthesize generated SystemVerilog into a generic gate-level netlist"
    )
    synth_parser.add_argument("verilog", help="path to generated SystemVerilog")
    synth_parser.add_argument("--module", default="n2s_model", help="top-level module name")
    synth_parser.add_argument("--output", default="output/synthesis")
    openlane_parser = subparsers.add_parser(
        "run-openlane-sky130", help="run OpenLane 2 Classic for a prepared SKY130A design"
    )
    openlane_parser.add_argument("design_dir", help="directory containing SKY130 config.json and src/")
    openlane_parser.add_argument("--pdk-root", default=None, help="existing Volare/PDK root directory")
    openlane_parser.add_argument("--dockerized", action="store_true", help="run OpenLane through Docker")
    inspect_parser = subparsers.add_parser(
        "inspect-openlane", help="inventory generated OpenLane layout, metrics and signoff reports"
    )
    inspect_parser.add_argument("design_dir", help="prepared OpenLane design directory")
    inspect_parser.add_argument("--run-dir", default=None, help="specific OpenLane run directory; defaults to latest run")
    inspect_parser.add_argument("--output", default=None, help="inspection JSON output path")
    sky130_analog_parser = subparsers.add_parser(
        "sky130-analog-spice",
        help="generate and optionally simulate a SKY130 P+ poly resistor crossbar",
    )
    sky130_analog_parser.add_argument("model", help="path to N2S model.json")
    sky130_analog_parser.add_argument("input", help="one input vector in .npy or .npz form")
    sky130_analog_parser.add_argument("--pdk-root", required=True, help="complete SKY130 PDK root")
    sky130_analog_parser.add_argument("--corner", default="tt", choices=["tt", "ss", "ff", "sf", "fs"])
    sky130_analog_parser.add_argument("--g-min", type=float, default=10e-6)
    sky130_analog_parser.add_argument("--g-max", type=float, default=100e-6)
    sky130_analog_parser.add_argument(
        "--v-ref", type=float, default=0.1,
        help="input voltage scale in volts (default: 0.1 V; obey PDK device limits)",
    )
    sky130_analog_parser.add_argument("--resistor-width-um", type=float, default=0.69)
    sky130_analog_parser.add_argument("--max-resistor-length-um", type=float, default=300.0)
    sky130_analog_parser.add_argument("--output", default="output/sky130-analog")
    sky130_analog_parser.add_argument("--simulate", action="store_true", help="run ngspice using the PDK model")
    sky130_ota_parser = subparsers.add_parser(
        "sky130-ota-spice",
        help="generate and optionally simulate an experimental transistor-level SKY130 OTA",
    )
    sky130_ota_parser.add_argument("--pdk-root", required=True, help="complete SKY130 PDK root")
    sky130_ota_parser.add_argument("--corner", default="tt", choices=["tt", "ss", "ff", "sf", "fs"])
    sky130_ota_parser.add_argument("--vdd", type=float, default=1.8)
    sky130_ota_parser.add_argument("--input-common-mode", type=float, default=0.9)
    sky130_ota_parser.add_argument("--bias-resistance-ohm", type=float, default=100_000.0)
    sky130_ota_parser.add_argument("--input-differential", type=float, default=1e-3)
    sky130_ota_parser.add_argument("--transistor-length-um", type=float, default=0.5)
    sky130_ota_parser.add_argument("--input-width-um", type=float, default=2.0)
    sky130_ota_parser.add_argument("--load-width-um", type=float, default=2.0)
    sky130_ota_parser.add_argument("--tail-width-um", type=float, default=1.0)
    sky130_ota_parser.add_argument("--load-capacitance-f", type=float, default=2e-12)
    sky130_ota_parser.add_argument("--output", default="output/sky130-ota")
    sky130_ota_parser.add_argument("--simulate", action="store_true", help="run the generated deck with ngspice")

    sky130_tia_parser = subparsers.add_parser(
        "sky130-tia-spice",
        help="generate and optionally simulate an experimental closed-loop SKY130 TIA",
    )
    sky130_tia_parser.add_argument("--pdk-root", required=True, help="complete SKY130 PDK root")
    sky130_tia_parser.add_argument("--corner", default="tt", choices=["tt", "ss", "ff", "sf", "fs"])
    sky130_tia_parser.add_argument("--vdd", type=float, default=1.8)
    sky130_tia_parser.add_argument("--input-common-mode", type=float, default=0.9)
    sky130_tia_parser.add_argument("--bias-resistance-ohm", type=float, default=100_000.0)
    sky130_tia_parser.add_argument("--feedback-resistance-ohm", type=float, default=100_000.0)
    sky130_tia_parser.add_argument("--feedback-capacitance-f", type=float, default=100e-15)
    sky130_tia_parser.add_argument("--input-current-peak-a", type=float, default=100e-9)
    sky130_tia_parser.add_argument("--input-frequency-hz", type=float, default=10e3)
    sky130_tia_parser.add_argument("--output", default="output/sky130-tia")
    sky130_tia_parser.add_argument("--simulate", action="store_true", help="run the generated deck with ngspice")
    calibration_parser = subparsers.add_parser(
        "calibrate-analog-device",
        help="measure a supplied SPICE device subcircuit's conductance range with ngspice",
    )
    calibration_parser.add_argument("model_file", help="SPICE model/library file containing the device subcircuit")
    calibration_parser.add_argument("--subcircuit", required=True, help="two-terminal device subcircuit name")
    calibration_parser.add_argument("--parameter", required=True, help="geometry/model parameter to sweep")
    calibration_parser.add_argument("--parameter-values", required=True, nargs="+", type=float)
    calibration_parser.add_argument("--read-voltage", type=float, default=0.1)
    calibration_parser.add_argument("--tie-node", action="append", default=[], help="extra subcircuit pin node; repeat per pin")
    calibration_parser.add_argument("--fixed-param", action="append", default=[], help="fixed instance parameter as key=value; repeat as needed")
    calibration_parser.add_argument("--library-section", default=None, help="optional .lib section such as tt")
    calibration_parser.add_argument("--output", default="output/analog/device-calibration")
    analog_parser = subparsers.add_parser(
        "analog-spice", help="generate an ideal or measured-device differential-conductance SPICE crossbar deck"
    )
    analog_parser.add_argument("model", help="path to N2S model.json")
    analog_parser.add_argument("input", help="one input feature vector in .npy or .npz form")
    analog_parser.add_argument("--g-min", type=float, default=None, help="minimum conductance in siemens (defaults to measured range with --device-calibration)")
    analog_parser.add_argument("--g-max", type=float, default=None, help="maximum conductance in siemens (defaults to measured range with --device-calibration)")
    analog_parser.add_argument("--v-ref", type=float, default=0.1, help="input voltage scale in volts")
    analog_parser.add_argument("--output", default="output/analog", help="output directory for SPICE files")
    analog_parser.add_argument("--simulate", action="store_true", help="run the generated deck with ngspice")
    analog_parser.add_argument("--device-calibration", default=None, help="device_calibration.json produced by calibrate-analog-device")
    args = parser.parse_args()
    if args.command == "demo":
        raise SystemExit(_demo(args.output, compact=args.compact))
    if args.command == "import-onnx":
        raise SystemExit(_import_onnx(args.model, args.output))
    if args.command == "quantize-ir":
        raise SystemExit(_quantize_ir(args.model, args.output, args.bits, not args.per_tensor))
    if args.command == "fixedpoint-ir":
        raise SystemExit(
            _fixedpoint_ir(
                args.model, args.calibration, args.output,
                args.validation, args.atol, args.rtol,
            )
        )
    if args.command == "verilog-ir":
        raise SystemExit(_verilog_ir(args.model, args.calibration, args.output, args.module))
    if args.command == "synthesize-verilog":
        raise SystemExit(_synthesize_verilog(args.verilog, args.output, args.module))
    if args.command == "run-openlane-sky130":
        raise SystemExit(
            _run_openlane_sky130(args.design_dir, args.pdk_root, args.dockerized)
        )
    if args.command == "inspect-openlane":
        raise SystemExit(
            _inspect_openlane(args.design_dir, args.run_dir, args.output)
        )
    if args.command == "sky130-ota-spice":
        raise SystemExit(
            _sky130_ota_spice(
                args.pdk_root, args.output, args.corner, args.vdd,
                args.input_common_mode, args.bias_resistance_ohm,
                args.input_differential, args.transistor_length_um,
                args.input_width_um, args.load_width_um, args.tail_width_um,
                args.load_capacitance_f, args.simulate,
            )
        )
    if args.command == "sky130-tia-spice":
        raise SystemExit(
            _sky130_tia_spice(
                args.pdk_root, args.output, args.corner, args.vdd,
                args.input_common_mode, args.bias_resistance_ohm,
                args.feedback_resistance_ohm, args.feedback_capacitance_f,
                args.input_current_peak_a, args.input_frequency_hz, args.simulate,
            )
        )
    if args.command == "calibrate-analog-device":
        raise SystemExit(
            _calibrate_analog_device(
                args.model_file, args.output, args.subcircuit, args.parameter,
                args.parameter_values, args.read_voltage, args.tie_node,
                args.fixed_param, args.library_section,
            )
        )
    if args.command == "analog-spice":
        raise SystemExit(
            _analog_spice(
                args.model, args.input, args.output,
                args.g_min, args.g_max, args.v_ref, args.simulate,
                args.device_calibration,
            )
        )
    if args.command == "sky130-analog-spice":
        raise SystemExit(
            _sky130_analog_spice(
                args.model, args.input, args.pdk_root, args.output,
                args.corner, args.g_min, args.g_max, args.v_ref,
                args.resistor_width_um, args.max_resistor_length_um,
                args.simulate,
            )
        )


if __name__ == "__main__":
    main()
