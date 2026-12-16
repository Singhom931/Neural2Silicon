from pathlib import Path

import pytest

from n2s.backend.sky130_ota import generate_sky130_ota


def _fake_pdk(root: Path) -> Path:
    library_dir = root / "sky130A" / "libs.tech" / "ngspice"
    library_dir.mkdir(parents=True)
    primitive_dir = root / "sky130A" / "libs.ref" / "sky130_fd_pr" / "spice"
    primitive_dir.mkdir(parents=True)
    library = library_dir / "sky130.lib.spice"
    library.write_text(".lib tt\n.endl tt\n", encoding="utf-8")
    return library


def test_sky130_ota_deck_uses_foundry_devices_and_three_analyses(tmp_path):
    library = _fake_pdk(tmp_path)
    deck, report = generate_sky130_ota(pdk_root=tmp_path)

    assert f'.lib "{library.resolve()}" tt' in deck
    assert deck.count("sky130_fd_pr__nfet_01v8") == 4
    assert deck.count("sky130_fd_pr__pfet_01v8") == 2
    assert "X_NBIAS vbias vbias 0 0 sky130_fd_pr__nfet_01v8" in deck
    assert "X_NTAIL tail vbias 0 0 sky130_fd_pr__nfet_01v8" in deck
    assert "X_BIAS_RES vdd vbias 0 sky130_fd_pr__res_high_po" in deck
    assert "ac dec 40 1 100Meg" in deck
    assert "AC 0.5 0" in deck
    assert "AC 0.5 180" in deck
    assert "let gain_real = real(v(out))" in deck
    assert "let gain_imag = imag(v(out))" in deck
    assert "wrdata ota_ac.dat frequency gain_real gain_imag" in deck
    assert "set wr_singlescale" in deck
    assert "tran 1n 10u" in deck
    assert report["backend"] == "sky130_ota_with_mos_bias_mirror"
    assert report["transistor_count"] == 6
    assert report["resistor_count"] == 1
    assert report["simulation_performed"] is False
    assert report["ac_excitation"]["type"] == "differential"
    assert report["ac_excitation"]["differential_ac_v"] == 1.0
    assert report["biasing"]["implementation"] == (
        "pdk_pplus_poly_resistor_and_diode_connected_nmos_current_mirror"
    )


def test_sky130_ota_rejects_invalid_corner_and_supply(tmp_path):
    _fake_pdk(tmp_path)
    with pytest.raises(ValueError, match="corner must be"):
        generate_sky130_ota(pdk_root=tmp_path, corner="bad")
    with pytest.raises(ValueError, match="model range"):
        generate_sky130_ota(pdk_root=tmp_path, vdd=3.3)
    with pytest.raises(ValueError, match="supply rail"):
        generate_sky130_ota(pdk_root=tmp_path, input_common_mode=1.7998)


def test_sky130_ota_rejects_invalid_geometry_and_bias(tmp_path):
    _fake_pdk(tmp_path)
    with pytest.raises(ValueError, match="dimensions"):
        generate_sky130_ota(pdk_root=tmp_path, input_width_um=0)
    with pytest.raises(ValueError, match="bias_resistance_ohm"):
        generate_sky130_ota(pdk_root=tmp_path, bias_resistance_ohm=0)
