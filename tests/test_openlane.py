import json
import shutil
import subprocess

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn

from n2s.backend.openlane import generate_clocked_wrapper, generate_sky130_sdc, inspect_openlane_results, prepare_sky130_design, run_openlane
from n2s.backend.verilog import export_verilog, generate_verilog
from n2s.fixedpoint import compile_fixed_point
from n2s.frontend.pytorch import from_pytorch


def make_fixed_model():
    torch.manual_seed(53)
    model = nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 2)).eval()
    graph = from_pytorch(model, torch.randn(1, 4))
    return compile_fixed_point(graph, torch.randn(128, 4))


def test_clocked_wrapper_has_expected_registered_interface():
    source = generate_clocked_wrapper(4, 2, core_module="n2s_core")
    assert "module n2s_sky130_top" in source
    assert "input  logic clk" in source
    assert "input  logic rst_n" in source
    assert "input  logic in_valid" in source
    assert "output logic out_valid" in source
    assert "input  logic signed [31:0] in_data" in source
    assert "output logic signed [15:0] out_data" in source
    assert "if (valid_reg)" in source
    assert "if (in_valid)" in source


def test_prepare_sky130_design_writes_config_sources_and_readme(tmp_path):
    fixed = make_fixed_model()
    core = export_verilog(fixed, tmp_path / "model.sv", module_name="n2s_core")
    design_dir = tmp_path / "sky130"
    report = prepare_sky130_design(core, design_dir, 4, 2, core_module="n2s_core")

    config = json.loads((design_dir / "config.json").read_text(encoding="utf-8"))
    assert config["DESIGN_NAME"] == "n2s_sky130_top"
    assert config["CLOCK_PORT"] == "clk"
    assert config["CLOCK_PERIOD"] == 100.0
    assert config["PNR_SDC_FILE"] == "dir::constraints.sdc"
    assert config["SIGNOFF_SDC_FILE"] == "dir::signoff_constraints.sdc"
    sdc = (design_dir / "constraints.sdc").read_text(encoding="utf-8")
    signoff_sdc = (design_dir / "signoff_constraints.sdc").read_text(encoding="utf-8")
    assert "create_clock -name clk -period 100.0000" in sdc
    assert "set_input_delay 20.0000" in sdc
    assert "set_output_delay 20.0000" in sdc
    assert "set_load -pin_load 0.033400" in sdc
    assert "set_false_path -from [get_ports {rst_n}]" in sdc
    assert "set_max_transition 1.5000 [current_design]" in sdc
    assert report["timing_assumptions"]["io_delay_ns"] == 20.0
    assert report["timing_assumptions"]["output_load_pf"] == 0.0334
    assert config["CTS_SINK_CLUSTERING_SIZE"] == 1
    assert config["CTS_SINK_CLUSTERING_MAX_DIAMETER"] == 10
    assert config["CTS_MAX_CAP"] == 0.008
    assert config["DRT_MIN_LAYER"] == "met2"
    assert "set_max_fanout 4.0000 [current_design]" in sdc
    assert "set_max_fanout 6.0000 [current_design]" in signoff_sdc
    assert (design_dir / "signoff_constraints.sdc").is_file()
    assert report["timing_assumptions"]["max_fanout"] == 6
    assert report["timing_assumptions"]["pnr_sdc_max_fanout_target"] == 4
    assert report["timing_assumptions"]["signoff_sdc_max_fanout"] == 6
    assert report["physical_optimization"]["max_fanout_constraint"] == 6
    assert report["physical_optimization"]["pnr_sdc_max_fanout_target"] == 4
    assert report["physical_optimization"]["signoff_sdc_max_fanout"] == 6
    assert report["physical_optimization"]["cts_sink_clustering_size"] == 1
    assert report["physical_optimization"]["cts_max_cap_pf"] == 0.008
    assert report["physical_optimization"]["detailed_route_min_layer"] == "met2"
    assert "DRT_ANTENNA_REPAIR_ITERS" not in config
    assert "DRT_ANTENNA_MARGIN" not in config
    assert config["GRT_DESIGN_REPAIR_MAX_WIRE_LENGTH"] == 250
    assert config["RUN_POST_GRT_DESIGN_REPAIR"] is True
    assert config["GRT_DESIGN_REPAIR_MAX_SLEW_PCT"] == 30
    assert config["GRT_DESIGN_REPAIR_MAX_CAP_PCT"] == 30
    assert config["pdk::sky130A"]["MAX_TRANSITION_CONSTRAINT"] == 1.5
    assert config["RUN_HEURISTIC_DIODE_INSERTION"] is False
    assert "HEURISTIC_ANTENNA_THRESHOLD" not in config
    assert config["GRT_ANTENNA_ITERS"] == 10
    assert config["GRT_ANTENNA_MARGIN"] == 15
    assert report["physical_optimization"]["grt_antenna_margin_percent"] == 15
    assert config["RT_CLOCK_MIN_LAYER"] == "met2"
    assert config["VERILOG_FILES"] == [
        "dir::src/n2s_core.sv",
        "dir::src/n2s_sky130_top.sv",
    ]
    assert config["pdk::sky130A"]["scl::sky130_fd_sc_hd"]["CLOCK_PERIOD"] == 100.0
    assert (design_dir / "src" / "n2s_core.sv").exists()
    assert (design_dir / "src" / "n2s_sky130_top.sv").exists()
    assert (design_dir / "README.md").exists()
    assert report["physical_design_run"] is False
    assert report["interface_latency_cycles"] == 1


def test_prepare_sky130_rejects_missing_core_module(tmp_path):
    core = tmp_path / "bad.sv"
    core.write_text("module other_core; endmodule\n", encoding="utf-8")
    with pytest.raises(ValueError, match="was not found"):
        prepare_sky130_design(core, tmp_path / "sky130", 4, 2, core_module="n2s_core")


def test_prepare_sky130_rejects_invalid_clock_and_utilization(tmp_path):
    core = tmp_path / "core.sv"
    core.write_text("module n2s_model; endmodule\n", encoding="utf-8")
    with pytest.raises(ValueError, match="clock_period_ns"):
        prepare_sky130_design(core, tmp_path / "clock", 2, 1, clock_period_ns=0)
    with pytest.raises(ValueError, match="core_utilization"):
        prepare_sky130_design(core, tmp_path / "util", 2, 1, core_utilization=90)


@pytest.mark.skipif(
    shutil.which("iverilog") is None or shutil.which("vvp") is None,
    reason="Icarus Verilog is required for wrapper simulation",
)
def test_clocked_sky130_wrapper_matches_fixedpoint_reference_at_one_sample_per_cycle(tmp_path):
    fixed = make_fixed_model()
    core_path = export_verilog(fixed, tmp_path / "n2s_core.sv", module_name="n2s_core")
    design_dir = tmp_path / "sky130"
    prepare_sky130_design(core_path, design_dir, 4, 2, core_module="n2s_core")
    wrapper_path = design_dir / "src" / "n2s_sky130_top.sv"

    samples = np.random.default_rng(71).normal(size=(3, 4)).astype(np.float32)
    quantized = [
        fixed.quantize_input(sample.reshape(1, -1))[0] for sample in samples
    ]
    expected = [
        fixed.run_quantized(sample.reshape(1, -1))[0] for sample in quantized
    ]
    packed_inputs = [
        sum((int(value) & 0xff) << (8 * i) for i, value in enumerate(sample))
        for sample in quantized
    ]
    packed_outputs = [
        sum((int(value) & 0xff) << (8 * i) for i, value in enumerate(sample))
        for sample in expected
    ]

    drive_inputs = "\n".join(
        f"        @(negedge clk); in_data = 32'h{value:08x}; in_valid = 1'b1;"
        for value in packed_inputs
    )
    testbench = f"""module tb;
    logic clk = 1'b0;
    logic rst_n = 1'b0;
    logic in_valid = 1'b0;
    logic signed [31:0] in_data = '0;
    wire out_valid;
    wire signed [15:0] out_data;
    integer cycle = 0;
    integer seen = 0;

    n2s_sky130_top dut (
        .clk(clk), .rst_n(rst_n), .in_valid(in_valid),
        .in_data(in_data), .out_valid(out_valid), .out_data(out_data)
    );

    always #5 clk = ~clk;

    always @(posedge clk) begin
        cycle = cycle + 1;
        if (out_valid) begin
            $display("N2S:%04h:%0d", out_data, cycle);
            seen = seen + 1;
        end
    end

    initial begin
        #12;
        rst_n = 1'b1;
{drive_inputs}
        @(negedge clk); in_valid = 1'b0;
        wait (seen == 3);
        #1;
        $display("COUNT:%0d", seen);
        $finish;
    end
endmodule
"""
    tb_path = tmp_path / "tb.sv"
    tb_path.write_text(testbench, encoding="utf-8")
    executable = tmp_path / "wrapper.vvp"
    subprocess.run(
        [
            "iverilog", "-g2012", "-s", "tb", "-o", str(executable),
            str(core_path), str(wrapper_path), str(tb_path),
        ],
        check=True, capture_output=True, text=True,
    )
    result = subprocess.run(
        ["vvp", str(executable)], check=True, capture_output=True, text=True
    )
    observed = [
        (int(parts[0], 16), int(parts[1]))
        for line in result.stdout.splitlines()
        if line.startswith("N2S:")
        for parts in [line.split(":", 1)[1].split(":")]
    ]
    assert [value for value, _cycle in observed] == packed_outputs
    assert [cycle for _value, cycle in observed] == list(
        range(observed[0][1], observed[0][1] + len(observed))
    )
    assert "COUNT:3" in result.stdout.splitlines()



def test_run_openlane_streams_output_to_console_and_log(tmp_path, monkeypatch, capsys):
    design_dir = tmp_path / "design"
    source_dir = design_dir / "src"
    source_dir.mkdir(parents=True)
    (design_dir / "config.json").write_text("{}", encoding="utf-8")
    (source_dir / "n2s_core.sv").write_text("module n2s_core; endmodule\n", encoding="utf-8")
    (source_dir / "n2s_sky130_top.sv").write_text(
        "module n2s_sky130_top; endmodule\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        "n2s.backend.openlane.importlib.util.find_spec", lambda name: object()
    )
    observed = {}

    class FakeProcess:
        stdout = iter(["OpenLane started\n", "OpenLane completed\n"])

        def wait(self):
            return 0

    def fake_popen(command, **kwargs):
        observed["command"] = command
        observed["cwd"] = kwargs["cwd"]
        observed["stdin"] = kwargs["stdin"]
        observed["stdout"] = kwargs["stdout"]
        observed["stderr"] = kwargs["stderr"]
        run_dir = design_dir / "runs" / "RUN_FAKE"
        (run_dir / "final").mkdir(parents=True)
        return FakeProcess()

    monkeypatch.setattr("n2s.backend.openlane.subprocess.Popen", fake_popen)
    report = run_openlane(design_dir, dockerized=True)

    assert observed["command"][1:5] == [
        "-m", "openlane", "--docker-no-tty", "--dockerized"
    ]
    assert observed["command"][-2:] == [
        "Classic", str((design_dir / "config.json").resolve())
    ]
    assert observed["stdin"] == subprocess.DEVNULL
    assert observed["stdout"] == subprocess.PIPE
    assert observed["stderr"] == subprocess.STDOUT
    assert report["physical_design_run"] is True
    assert report["signoff_verified"] is False
    assert report["inspection"]["final_directory_found"] is True
    assert (design_dir / "openlane_run_report.json").is_file()
    assert (design_dir / "openlane.log").read_text(encoding="utf-8") == (
        "OpenLane started\nOpenLane completed\n"
    )
    assert "OpenLane started" in capsys.readouterr().out



def test_inspect_openlane_results_inventories_final_views_and_reports(tmp_path):
    design_dir = tmp_path / "design"
    run_dir = design_dir / "runs" / "RUN_TEST"
    final_dir = run_dir / "final"
    report_dirs = [
        run_dir / "65-openroad-stapostpnr",
        run_dir / "66-klayout-drc",
        run_dir / "67-netgen-lvs",
        run_dir / "68-klayout-antenna",
    ]
    for directory in [
        final_dir / "gds", final_dir / "def", final_dir / "odb", final_dir / "sdc",
        *report_dirs, run_dir / "31-openroad-floorplan",
        run_dir / "45-openroad-globalplacement", run_dir / "52-openroad-cts",
        run_dir / "61-openroad-detailedrouting",
    ]:
        directory.mkdir(parents=True, exist_ok=True)
    (final_dir / "gds" / "n2s_sky130_top.gds").write_bytes(b"GDS")
    (final_dir / "def" / "n2s_sky130_top.def").write_text("VERSION 5.8;\n", encoding="utf-8")
    (final_dir / "odb" / "n2s_sky130_top.odb").write_bytes(b"ODB")
    (final_dir / "sdc" / "n2s_sky130_top.sdc").write_text("create_clock\n", encoding="utf-8")
    (final_dir / "metrics.json").write_text(
        json.dumps({
            "design__instance__area": 1234.5,
            "timing__setup__ws": -0.2,
            "route__drc_errors": 0,
            "magic__drc_error__count": 0,
            "klayout__drc_error__count": 0,
            "design__lvs_error__count": 0,
            "antenna__violating__nets": 2,
            "timing__setup_vio__count": 1,
            "timing__hold_vio__count": 0,
            "design__max_fanout_violation__count": 4,
            "design__max_slew_violation__count": 3,
            "design__max_cap_violation__count": 0,
            "design__power_grid_violation__count": 0,
        }),
        encoding="utf-8",
    )
    (final_dir / "metrics.csv").write_text("metric,value\n", encoding="utf-8")
    (report_dirs[0] / "summary.rpt").write_text("WNS: -0.2\n", encoding="utf-8")
    (report_dirs[1] / "drc.lydrc").write_text("0 violations\n", encoding="utf-8")
    (report_dirs[2] / "netgen-lvs.rpt").write_text("Circuits match\n", encoding="utf-8")
    (report_dirs[3] / "antenna.rpt").write_text("Antenna report\n", encoding="utf-8")

    report = inspect_openlane_results(design_dir)

    assert report["run_tag"] == "RUN_TEST"
    assert report["final_directory_found"] is True
    assert report["gds_generated"] is True
    assert report["def_generated"] is True
    assert report["metrics_available"] is True
    assert "31-openroad-floorplan" in report["stage_directories_seen"]
    assert "45-openroad-globalplacement" in report["stage_directories_seen"]
    assert report["stage_summary"]["synthesis"] is False
    assert report["stage_summary"]["floorplan"] is True
    assert report["stage_summary"]["placement"] is True
    assert report["stage_summary"]["clock_tree_synthesis"] is True
    assert report["stage_summary"]["routing"] is True
    assert len(report["reports"]["drc"]) == 1
    assert len(report["reports"]["lvs"]) == 1
    assert len(report["reports"]["antenna"]) == 1
    assert len(report["reports"]["timing"]) == 1
    assert "65-openroad-stapostpnr" in report["reports"]["timing"][0]
    assert report["verification"]["drc"] == "report_found_review_required"
    assert report["automated_checks"]["routing_drc"] == "clear"
    assert report["automated_checks"]["magic_drc"] == "clear"
    assert report["automated_checks"]["klayout_drc"] == "clear"
    assert report["automated_checks"]["lvs"] == "clear"
    assert report["automated_checks"]["antenna"] == "violations"
    assert report["automated_checks"]["setup_timing"] == "violations"
    assert report["automated_checks"]["max_fanout"] == "violations"
    assert report["automated_checks_clear"] is False
    assert "antenna:2" in report["signoff_blockers"]
    assert "setup_timing:1" in report["signoff_blockers"]
    assert report["signoff_verified"] is False
    assert report["ready_for_physical_review"] is True



def test_inspect_openlane_results_aggregates_corner_qualified_metrics(tmp_path):
    design_dir = tmp_path / "design"
    run_dir = design_dir / "runs" / "RUN_CORNERS"
    final_dir = run_dir / "final"
    final_dir.mkdir(parents=True)
    (final_dir / "n2s_sky130_top.gds").write_bytes(b"GDS")
    corner_metrics = {}
    for corner in (
        "nom_tt_025C_1v80",
        "nom_ss_100C_1v60",
        "nom_ff_n40C_1v95",
    ):
        corner_metrics[f"route__drc_errors__corner:{corner}"] = 0
        corner_metrics[f"magic__drc_error__count__corner:{corner}"] = 0
        corner_metrics[f"klayout__drc_error__count__corner:{corner}"] = 0
        corner_metrics[f"design__lvs_error__count__corner:{corner}"] = 0
        corner_metrics[f"antenna__violating__nets__corner:{corner}"] = 0
        corner_metrics[f"timing__setup_vio__count__corner:{corner}"] = 0
        corner_metrics[f"timing__hold_vio__count__corner:{corner}"] = 0
        corner_metrics[f"design__max_fanout_violation__count__corner:{corner}"] = 0
        corner_metrics[f"design__max_slew_violation__count__corner:{corner}"] = 0
        corner_metrics[f"design__max_cap_violation__count__corner:{corner}"] = 0
        corner_metrics[f"design__power_grid_violation__count__corner:{corner}"] = 0

    # A violation in only one corner must remain a blocker.
    corner_metrics[
        "design__max_fanout_violation__count__corner:nom_ss_100C_1v60"
    ] = 412
    (final_dir / "metrics.json").write_text(
        json.dumps(corner_metrics), encoding="utf-8"
    )

    report = inspect_openlane_results(design_dir)

    assert report["automated_checks"]["routing_drc"] == "clear"
    assert report["automated_checks"]["max_fanout"] == "violations"
    assert report["automated_checks"]["max_slew"] == "clear"
    assert report["automated_checks"]["max_capacitance"] == "clear"
    assert report["automated_checks_clear"] is False
    assert "max_fanout:412" in report["signoff_blockers"]
    assert report["check_metric_values"]["max_fanout"][
        "design__max_fanout_violation__count__corner:nom_ss_100C_1v60"
    ] == 412


def test_inspect_openlane_results_uses_worst_corner_without_unqualified_aggregate(tmp_path):
    design_dir = tmp_path / "design"
    run_dir = design_dir / "runs" / "RUN_WORST_CORNER"
    final_dir = run_dir / "final"
    final_dir.mkdir(parents=True)
    (final_dir / "n2s_sky130_top.gds").write_bytes(b"GDS")
    metrics = {}
    for metric_name in (
        "route__drc_errors",
        "magic__drc_error__count",
        "klayout__drc_error__count",
        "design__lvs_error__count",
        "antenna__violating__nets",
        "timing__setup_vio__count",
        "timing__hold_vio__count",
        "design__max_fanout_violation__count",
        "design__max_slew_violation__count",
        "design__max_cap_violation__count",
        "design__power_grid_violation__count",
    ):
        metrics[f"{metric_name}__corner:fast"] = 0
        metrics[f"{metric_name}__corner:slow"] = 0
    metrics["design__max_fanout_violation__count__corner:slow"] = 17
    (final_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    report = inspect_openlane_results(design_dir)

    assert report["automated_checks"]["max_fanout"] == "violations"
    assert "max_fanout:17" in report["signoff_blockers"]


def test_inspect_openlane_results_keeps_unqualified_metric_preferred(tmp_path):
    design_dir = tmp_path / "design"
    run_dir = design_dir / "runs" / "RUN_AGGREGATE"
    final_dir = run_dir / "final"
    final_dir.mkdir(parents=True)
    (final_dir / "n2s_sky130_top.gds").write_bytes(b"GDS")
    metrics = {
        "route__drc_errors": 0,
        "magic__drc_error__count": 0,
        "klayout__drc_error__count": 0,
        "design__lvs_error__count": 0,
        "antenna__violating__nets": 0,
        "timing__setup_vio__count": 0,
        "timing__hold_vio__count": 0,
        "design__max_fanout_violation__count": 0,
        "design__max_slew_violation__count": 0,
        "design__max_cap_violation__count": 0,
        "design__power_grid_violation__count": 0,
        "design__max_fanout_violation__count__corner:slow": 17,
    }
    (final_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    report = inspect_openlane_results(design_dir)

    assert report["automated_checks"]["max_fanout"] == "clear"
    assert report["automated_checks_clear"] is True

def test_inspect_openlane_results_reports_when_design_directory_is_missing(tmp_path):
    report = inspect_openlane_results(tmp_path / "missing-design")
    assert report["design_directory_found"] is False
    assert report["run_directory_found"] is False
    assert report["final_directory_found"] is False
    assert report["signoff_verified"] is False
    assert report["automated_checks_clear"] is False
    assert "no_run_or_final_metrics" in report["signoff_blockers"]


def test_inspect_openlane_results_reports_when_existing_design_has_no_run(tmp_path):
    design_dir = tmp_path / "empty-design"
    design_dir.mkdir()
    report = inspect_openlane_results(design_dir)
    assert report["design_directory_found"] is True
    assert report["run_directory_found"] is False
    assert report["final_directory_found"] is False
    assert report["signoff_verified"] is False
    assert report["automated_checks_clear"] is False
    assert "no_run_or_final_metrics" in report["signoff_blockers"]



def test_inspect_openlane_results_requires_manual_signoff_even_when_metrics_are_clear(tmp_path):
    design_dir = tmp_path / "design"
    run_dir = design_dir / "runs" / "RUN_CLEAR"
    final_dir = run_dir / "final"
    final_dir.mkdir(parents=True)
    (final_dir / "n2s_sky130_top.gds").write_bytes(b"GDS")
    clear_metrics = {
        "route__drc_errors": 0,
        "magic__drc_error__count": 0,
        "klayout__drc_error__count": 0,
        "design__lvs_error__count": 0,
        "antenna__violating__nets": 0,
        "timing__setup_vio__count": 0,
        "timing__hold_vio__count": 0,
        "design__max_fanout_violation__count": 0,
        "design__max_slew_violation__count": 0,
        "design__max_cap_violation__count": 0,
        "design__power_grid_violation__count": 0,
    }
    (final_dir / "metrics.json").write_text(
        json.dumps(clear_metrics), encoding="utf-8"
    )

    report = inspect_openlane_results(design_dir)

    assert report["automated_checks_clear"] is True
    assert not report["signoff_blockers"]
    assert all(status == "clear" for status in report["automated_checks"].values())
    assert report["ready_for_physical_review"] is True
    assert report["signoff_verified"] is False



def test_generate_sky130_sdc_rejects_invalid_constraints():
    with pytest.raises(ValueError, match="clock_period_ns"):
        generate_sky130_sdc(4, 2, clock_period_ns=0)
    with pytest.raises(ValueError, match="output_load_pf"):
        generate_sky130_sdc(4, 2, output_load_pf=float("nan"))
    with pytest.raises(ValueError, match="max_fanout"):
        generate_sky130_sdc(4, 2, max_fanout=0)
