import shutil

import pytest

from n2s.backend.sky130_ota import generate_sky130_ota
from n2s.backend.spice import run_ngspice


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_sky130_ota_deck_runs_with_synthetic_subcircuit_stubs(tmp_path):
    """Check SPICE syntax and control-flow only; this is not PDK validation."""
    pdk = tmp_path / "sky130A"
    library_dir = pdk / "libs.tech" / "ngspice"
    primitive_dir = pdk / "libs.ref" / "sky130_fd_pr" / "spice"
    library_dir.mkdir(parents=True)
    primitive_dir.mkdir(parents=True)
    library = library_dir / "sky130.lib.spice"
    library.write_text(
        ".lib tt\n"
        ".subckt sky130_fd_pr__res_high_po p n b params: w=1 l=1\n"
        "RDEV p n 100k\n"
        ".ends sky130_fd_pr__res_high_po\n"
        ".subckt sky130_fd_pr__nfet_01v8 d g s b params: l=1 w=1\n"
        "RDEV d s 1Meg\n"
        ".ends sky130_fd_pr__nfet_01v8\n"
        ".subckt sky130_fd_pr__pfet_01v8 d g s b params: l=1 w=1\n"
        "RDEV d s 1Meg\n"
        ".ends sky130_fd_pr__pfet_01v8\n"
        ".endl tt\n",
        encoding="utf-8",
    )
    deck, report = generate_sky130_ota(pdk_root=tmp_path)
    deck_path = tmp_path / "ota.cir"
    deck_path.write_text(deck, encoding="utf-8")

    simulation = run_ngspice(deck_path, tmp_path / "simulation")
    assert simulation["simulation_performed"] is True
    assert simulation["all_output_voltages_parsed"] is True
    assert set(simulation["output_voltages"]) == {"out", "nref", "tail"}
    assert report["simulation_performed"] is False
    log = (tmp_path / "simulation" / "ngspice.log").read_text(encoding="utf-8")
    assert "No. of Data Rows" in log or "v(out)" in log.lower()
