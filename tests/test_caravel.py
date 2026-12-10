import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CARAVEL = ROOT / "examples" / "caravel"


def _git_blob_sha(path: Path) -> str:
    data = path.read_bytes()
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def test_caravel_vendored_fixed_views_match_pinned_upstream_blobs():
    lock = json.loads((CARAVEL / "vendor" / "caravel-harness.lock.json").read_text(encoding="utf-8"))
    assert lock["source_repository"] == "https://github.com/efabless/caravel"
    assert lock["source_commit"] == "27cbe49c90ba5362ad52c9968dd98e035c30c74f"
    for relative, record in lock["files"].items():
        source = ROOT / record["vendored_path"]
        assert source.is_file()
        assert _git_blob_sha(source) == record["git_blob_sha"], relative


def test_caravel_wrapper_keeps_fixed_harness_geometry_at_top_level():
    config = json.loads(
        (CARAVEL / "openlane" / "user_project_wrapper" / "config.json").read_text(encoding="utf-8")
    )
    assert config["DESIGN_NAME"] == "user_project_wrapper"
    assert config["FP_SIZING"] == "absolute"
    assert config["DIE_AREA"] == [0, 0, 2920, 3520]
    assert config["FP_DEF_TEMPLATE"] == "dir::fixed_dont_change/user_project_wrapper.def"
    assert config["FP_PIN_ORDER_CFG"] == "dir::pin_order.cfg"
    assert config["FP_PDN_ENABLE_RAILS"] is True
    assert config["RUN_CTS"] is True
    assert config["RUN_ANTENNA_REPAIR"] is True
    assert config["RUN_FILL_INSERTION"] is True
    assert config["RUN_TAP_ENDCAP_INSERTION"] is True
    assert config["VDD_NETS"] == ["vccd1", "vccd2", "vdda1", "vdda2"]
    assert config["GND_NETS"] == ["vssd1", "vssd2", "vssa1", "vssa2"]
    assert config["PDN_MACRO_CONNECTIONS"] == ["mprj vccd1 vssd1 vccd1 vssd1"]
    assert "DIE_AREA" not in config["pdk::sky130A"]
    assert "FP_DEF_TEMPLATE" not in config["pdk::sky130A"]


def test_caravel_macro_uses_openlane2_pnr_signoff_and_power_config():
    config = json.loads(
        (CARAVEL / "openlane" / "n2s_caravel_user_project" / "config.json").read_text(encoding="utf-8")
    )
    assert config["DESIGN_NAME"] == "n2s_caravel_user_project"
    assert config["DIE_AREA"] == [0, 0, 2800, 1760]
    assert config["CLOCK_PORT"] == "wb_clk_i"
    assert config["CLOCK_PERIOD"] == 25
    assert config["IO_SYNC"] == 0
    assert config["PNR_SDC_FILE"] == "dir::base_n2s_caravel_user_project.sdc"
    assert config["SIGNOFF_SDC_FILE"] == "dir::base_n2s_caravel_user_project.sdc"
    assert config["FP_PIN_ORDER_CFG"] == "dir::pin_order.cfg"
    assert config["FP_PDN_ENABLE_RAILS"] is True
    assert config["FP_PDN_MULTILAYER"] is False
    assert config["FP_PDN_CORE_RING"] is False
    assert config["VERILOG_INCLUDE_DIRS"] == ["dir::../../build/n2s_generated"]
    assert config["VDD_NETS"] == ["vccd1"]
    assert config["GND_NETS"] == ["vssd1"]
    assert config["SYNTH_USE_PG_PINS_DEFINES"] == "USE_POWER_PINS"
    assert "BASE_SDC_FILE" not in config
    assert "PL_TARGET_DENSITY" not in config
    wrapper_config = json.loads(
        (CARAVEL / "openlane" / "user_project_wrapper" / "config.json").read_text(encoding="utf-8")
    )
    assert "lib" in wrapper_config["MACROS"]["n2s_caravel_user_project"]
    assert set(wrapper_config["MACROS"]["n2s_caravel_user_project"]["lib"]) == {
        "min_ff_n40C_1v95", "min_ss_100C_1v60", "min_tt_025C_1v80",
        "nom_ff_n40C_1v95", "nom_ss_100C_1v60", "nom_tt_025C_1v80",
        "max_ff_n40C_1v95", "max_ss_100C_1v60", "max_tt_025C_1v80",
    }
    assert set(wrapper_config["MACROS"]["n2s_caravel_user_project"]["spef"]) == {"min_*", "nom_*", "max_*"}


def test_caravel_macro_exposes_wishbone_bist_and_irq_registers():
    rtl = (CARAVEL / "verilog" / "rtl" / "n2s_caravel_user_project.sv").read_text(encoding="utf-8")
    testbench = (CARAVEL / "tb" / "tb_n2s_caravel_wishbone.sv").read_text(encoding="utf-8")
    for register in ("6'h05", "6'h06"):
        assert register in rtl
    assert chr(96) + 'include "n2s_bist_vectors.vh"' in rtl
    generator = (CARAVEL / "scripts" / "generate_bist_vectors.py").read_text(encoding="utf-8")
    assert "compile_fixed_point(graph, calibration)" in generator
    assert "fixed.run_quantized(BIST_INPUTS)" in generator
    assert "assign irq = {bist_done, overrun, done};" in rtl
    assert "PASS: 8-vector N2S built-in functional self-test" in testbench
    assert "user_irq[2]" in testbench

def test_caravel_macro_sdc_constrains_real_macro_ports():
    sdc = (
        CARAVEL / "openlane" / "n2s_caravel_user_project"
        / "base_n2s_caravel_user_project.sdc"
    ).read_text(encoding="utf-8")
    assert "create_clock -name clk -period 25.000 [get_ports {wb_clk_i}]" in sdc
    assert "irq[*]" in sdc
    assert "[get_ports {user_irq[*]}]" not in sdc
    assert "[get_ports {io_in[*]}]" in sdc
    assert "set_false_path -from [get_ports {wb_rst_i}]" in sdc


def test_caravel_macro_packager_recognizes_openlane_final_view_layout(tmp_path):
    import importlib.util

    package_path = CARAVEL / "scripts" / "package_caravel_macro.py"
    spec = importlib.util.spec_from_file_location("n2s_caravel_packager", package_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    final = tmp_path / "final"
    name = "n2s_caravel_user_project"
    expected_files = [
        final / "gds" / f"{name}.gds",
        final / "lef" / f"{name}.lef",
        final / "nl" / f"{name}.nl.v",
        final / "spef" / "min" / f"{name}.min.spef",
        final / "spef" / "nom" / f"{name}.nom.spef",
        final / "spef" / "max" / f"{name}.max.spef",
    ]
    for path in expected_files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture", encoding="utf-8")

    assert module._one(final, (f"gds/{name}.gds",), "GDS") == expected_files[0]
    assert module._one(final, (f"lef/{name}.lef",), "LEF") == expected_files[1]
    assert module._one(final, (f"nl/{name}.nl.v",), "netlist") == expected_files[2]
    assert module._one(final, (f"spef/min/{name}.min.spef",), "min SPEF") == expected_files[3]
    assert module._one(final, (f"spef/nom/{name}.nom.spef",), "nom SPEF") == expected_files[4]
    assert module._one(final, (f"spef/max/{name}.max.spef",), "max SPEF") == expected_files[5]

    for corner in sorted(module.EXPECTED_LIB_CORNERS):
        path = final / "lib" / corner / f"{name}__{corner}.lib"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("library fixture", encoding="utf-8")
    liberty = module._liberty_views(final, name)
    assert set(liberty) == module.EXPECTED_LIB_CORNERS
