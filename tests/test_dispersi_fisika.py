"""Uji fisika model dispersi v2 terhadap angka yang sudah dipakai di deck klien."""
import math

import numpy as np
import pytest

from app.services.dispersi import fisika


def test_viskositas_sutherland_300k():
    assert fisika.viskositas_udara(300.0) == pytest.approx(1.846e-5, rel=1e-3)


@pytest.mark.parametrize("d_um, vt_cm_s", [(2.5, 0.046), (10.0, 0.74), (50.0, 18.4)])
def test_kecepatan_jatuh_cocok_tabel_deck(d_um, vt_cm_s):
    # Tabel lampiran deck: densitas 2.500 kg/m³, suhu 27 °C.
    vt = fisika.kecepatan_jatuh(d_um, 2500.0, t_kelvin=300.15)
    assert vt * 100 == pytest.approx(vt_cm_s, rel=0.02)


def test_sigma_briggs_kelas_d_500m():
    x = np.array([500.0])
    assert fisika.sigma_y("D", x)[0] == pytest.approx(39.0, abs=0.1)
    assert fisika.sigma_z("D", x)[0] == pytest.approx(22.7, abs=0.1)


def test_kelas_gabungan_adalah_rata_rata():
    x = np.array([1000.0])
    assert fisika.sigma_z("AB", x)[0] == pytest.approx(
        0.5 * (fisika.sigma_z("A", x)[0] + fisika.sigma_z("B", x)[0]))


def test_rumus_tenaga_ahli_contoh_deck_72_ug():
    # Contoh slide rumus: x = 500 m, y = 0, kelas D, d = 10 µm, u = 2,5 m/s, H = 3 m, z = 2 m.
    vs = fisika.kecepatan_jatuh(10.0, 2500.0)
    c = fisika.konsentrasi_per_q(np.array([500.0]), 0.0, 2.0, 3.0, 2.5, "D", vs, vs, 0.0, 0.0,
                                 rumus="miring_tanpa_pantulan")
    assert c[0] == pytest.approx(71.9, abs=0.3)


def test_sel_contoh_deck_4_8_ug():
    # Sel bergaris tebal pada contoh sumber area: x = 542 m, y = 96 m → g = 4,8.
    vs = fisika.kecepatan_jatuh(10.0, 2500.0)
    c = fisika.konsentrasi_per_q(np.array([542.0]), 96.0, 2.0, 3.0, 2.5, "D", vs, vs, 0.0, 0.0,
                                 rumus="miring_tanpa_pantulan")
    assert c[0] == pytest.approx(4.8, abs=0.1)


def test_ermak_tanpa_jatuh_sama_dengan_gaussian_berpantul():
    x = np.array([200.0, 800.0, 3000.0])
    z, h, u = 2.0, 3.0, 3.0
    c = fisika.konsentrasi_per_q(x, 25.0, z, h, u, "C", 0.0, 0.0, 0.0, 0.0)
    sy, sz = fisika.sigma_y("C", x), fisika.sigma_z("C", x)
    baku = 1e6 / (2 * math.pi * u * sy * sz) * np.exp(-0.5 * (25.0 / sy) ** 2) * (
        np.exp(-0.5 * ((z - h) / sz) ** 2) + np.exp(-0.5 * ((z + h) / sz) ** 2))
    np.testing.assert_allclose(c, baku, rtol=1e-9)


def test_ermak_partikel_besar_lebih_cepat_hilang():
    # Pada jarak jauh, debu kasar (jatuh cepat) lebih encer daripada debu halus.
    x = np.array([3000.0])
    halus = fisika.kecepatan_jatuh(2.5, 2500.0)
    kasar = fisika.kecepatan_jatuh(30.0, 2500.0)
    c_halus = fisika.konsentrasi_per_q(x, 0.0, 2.0, 3.0, 2.0, "D", halus, max(halus, 0.001), 0.0, 0.0)
    c_kasar = fisika.konsentrasi_per_q(x, 0.0, 2.0, 3.0, 2.0, "D", kasar, kasar, 0.0, 0.0)
    assert c_kasar[0] < 0.6 * c_halus[0]


def test_belakang_sumber_nol_dan_tanpa_nan():
    c = fisika.konsentrasi_per_q(np.array([-50.0, 0.0, 0.5, 1e5]), 0.0, 2.0, 3.0, 1.0, "F",
                                 0.02, 0.02, 5.0, 2.0)
    assert c[0] == 0.0 and c[1] == 0.0
    assert np.all(np.isfinite(c)) and np.all(c >= 0)


def test_rotasi_angin_dari_barat_ke_timur():
    # Angin dari barat (270°): reseptor 1 km di timur sumber berada tepat searah angin.
    x, y = fisika.ke_koordinat_plume(np.array([1000.0]), np.array([0.0]), 270.0)
    assert x[0] == pytest.approx(1000.0) and y[0] == pytest.approx(0.0, abs=1e-9)


def test_kelas_stabilitas_siang_dan_malam():
    assert fisika.kelas_stabilitas(1.5, 950, 10, True) == "A"
    assert fisika.kelas_stabilitas(4.0, 500, 50, True) == "C"
    assert fisika.kelas_stabilitas(4.0, 0, 80, False) == "D"
    assert fisika.kelas_stabilitas(2.5, 0, 10, False) == "F"


def test_profil_angin_dan_batas_bawah():
    p = {"A": 0.07, "B": 0.07, "C": 0.10, "D": 0.15, "E": 0.35, "F": 0.55}
    assert fisika.angin_di_ketinggian(3.0, 3.0, "D", p, 1.0) == pytest.approx(3 * 0.3 ** 0.15)
    assert fisika.angin_di_ketinggian(0.5, 3.0, "F", p, 1.0) == 1.0
