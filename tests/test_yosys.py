import json
import shutil

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from n2s.backend.verilog import export_verilog
from n2s.backend.yosys import _quote_yosys_path, _read_yosys_stats, synthesize_verilog
from n2s.fixedpoint import compile_fixed_point
from n2s.frontend.pytorch import from_pytorch


@pytest.mark.skipif(shutil.which("yosys") is None, reason="Yosys is required for synthesis")
def test_yosys_synthesis_writes_generic_gate_netlist(tmp_path):
    torch.manual_seed(47)
    model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2)).eval()
    graph = from_pytorch(model, torch.randn(1, 3))
    fixed = compile_fixed_point(graph, torch.randn(96, 3))
    rtl_path = export_verilog(fixed, tmp_path / "model.sv", module_name="n2s_top")

    report = synthesize_verilog(rtl_path, tmp_path / "synthesis", module_name="n2s_top")
    netlist_path = tmp_path / "synthesis" / "synthesized_netlist.json"
    netlist = json.loads(netlist_path.read_text(encoding="utf-8"))

    assert netlist["modules"]["n2s_top"]["cells"]
    assert report["generic_cell_count"] > 0
    assert report["technology_mapped"] is False
    assert report["physical_layout_generated"] is False
    assert (tmp_path / "synthesis" / "synthesized_netlist.v").exists()
    assert (tmp_path / "synthesis" / "synthesis_report.json").exists()
    assert (tmp_path / "synthesis" / "yosys_stats.json").exists()
    assert (tmp_path / "synthesis" / "checkpoints" / "latest.il").exists()
    assert (tmp_path / "synthesis" / "checkpoints" / "state.json").exists()

    resumed = synthesize_verilog(rtl_path, tmp_path / "synthesis", module_name="n2s_top")
    assert resumed["resumed_from"] == "complete"


def test_yosys_rejects_invalid_module_names(tmp_path):
    rtl = tmp_path / "model.sv"
    rtl.write_text("module top; endmodule\n", encoding="utf-8")
    with pytest.raises(ValueError, match="valid Verilog identifier"):
        synthesize_verilog(rtl, tmp_path / "output", module_name="not a module")


def test_yosys_stats_reader_handles_escaped_module_names(tmp_path):
    stats_path = tmp_path / "stats.json"
    stats_path.write_text(
        json.dumps(
            {
                "modules": {
                    "\\n2s_top": {
                        "num_cells": 3,
                        "num_cells_by_type": {"$_AND_": 2, "$_NOT_": 1},
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    total, counts = _read_yosys_stats(stats_path, "n2s_top")

    assert total == 3
    assert counts == {"$_AND_": 2, "$_NOT_": 1}



def test_yosys_stats_reader_extracts_json_from_mixed_log(tmp_path):
    stats_path = tmp_path / "yosys.log"
    stats_path.write_text(
        "Yosys synthesis log\\nPrinting statistics.\\n"
        + json.dumps({
            "creator": "Yosys",
            "modules": {
                "n2s_top": {
                    "num_cells": 5,
                    "num_cells_by_type": {"$_AND_": 3, "$_OR_": 2},
                }
            },
        })
        + "\\nEnd of log\\n",
        encoding="utf-8",
    )

    total, counts = _read_yosys_stats(stats_path, "n2s_top")

    assert total == 5
    assert counts == {"$_AND_": 3, "$_OR_": 2}


def test_yosys_path_uses_forward_slashes(tmp_path):
    rendered = _quote_yosys_path(tmp_path / "nested" / "model.sv")

    assert rendered.startswith('"')
    assert rendered.endswith('"')
    assert "\\" not in rendered
