from pathlib import Path

import pytest

from n2s.backend.sky130_tia import generate_sky130_tia


def _fake_pdk(root: Path) -> Path:
    library_dir = root / "sky130A" / "libs.tech" / "ngspice"
    library_dir.mkdir(parents=True)
    primitive_dir = root / "sky130A" / "libs.ref" / "sky130_fd_pr" / "spice"
    primitive_dir.mkdir(parents=True)
    library = library_dir / "sky130.lib.spice"
    library.write_text(".lib tt\n.endl tt\n", encoding="utf-8")
    return library


def test_sky130_tia_generates_closed_loop_feedback_and_analyses(tmp_path):
    library = _fake_pdk(tmp_path)
    deck, report = generate_sky130_tia(pdk_root=tmp_path)

    assert f'.lib "{library.resolve()}" tt' in deck
    assert "IIN 0 inm DC 0 AC 1 SIN(0 1e-07 10000)" in deck
    assert "R_FEEDBACK out inm 100000" in deck
    assert "C_FEEDBACK out inm 1e-13" in deck
    assert "X_NTAIL tail vbias 0 0 sky130_fd_pr__nfet_01v8" in deck
    assert "X_NBIAS vbias vbias 0 0 sky130_fd_pr__nfet_01v8" in deck
    assert "ac dec 40 1 100Meg" in deck
    assert "let transimpedance_real = real(v(out))" in deck
    assert "let transimpedance_imag = imag(v(out))" in deck
    assert "wrdata tia_ac.dat frequency transimpedance_real transimpedance_imag" in deck
    assert "set wr_singlescale" in deck
    assert "tran 1n 100u" in deck
    assert report["backend"] == "sky130_closed_loop_tia"
    assert report["feedback"]["resistance_ohm"] == 100_000.0
    assert report["feedback"]["capacitance_f"] == pytest.approx(100e-15)
    assert report["simulation_performed"] is False
    assert "complex output voltage is transimpedance in ohms" in report["input"]["ac_excitation"]
    assert "loop stability is not established" in report["limitations"][0]


def test_sky130_tia_rejects_invalid_feedback_and_excitation(tmp_path):
    _fake_pdk(tmp_path)
    with pytest.raises(ValueError, match="feedback_resistance_ohm"):
        generate_sky130_tia(pdk_root=tmp_path, feedback_resistance_ohm=0)
    with pytest.raises(ValueError, match="input_current_peak_a"):
        generate_sky130_tia(pdk_root=tmp_path, input_current_peak_a=0)
    with pytest.raises(ValueError, match="capacitances"):
        generate_sky130_tia(pdk_root=tmp_path, feedback_capacitance_f=-1)
    with pytest.raises(ValueError, match="corner must be"):
        generate_sky130_tia(pdk_root=tmp_path, corner="invalid")
