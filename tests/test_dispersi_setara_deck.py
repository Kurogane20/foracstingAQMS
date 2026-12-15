"""Mode setara deck: plume, stabilitas, angin per segmen, dan blok 10 menit mengikuti script tenaga ahli."""
import math
import os

import numpy as np
import pytest

for k in ("SENSOR_DB_NAME", "SENSOR_DB_USER", "SENSOR_DB_PASSWORD", "RESULT_DB_NAME", "RESULT_DB_USER", "RESULT_DB_PASSWORD"):
    os.environ.setdefault(k, "uji")
os.environ.setdefault("INTERNAL_API_KEY", "kunci-uji")

from app.services.dispersi import ekspor_csv, fisika, inversi_jam, jalankan, meteo, parameter  # noqa: E402
from tests.test_dispersi_peta import klien  # noqa: E402,F401  (fixture)


def _deck(x, y, u, kelas, H, z, vs, dz=0.0):
    """Salinan mandiri hitung_gaussian_plume (r = 0) dari script v0.9."""
    k = {"A": (.22, .20, 0, 0), "B": (.16, .12, 0, 0), "C": (.11, .08, .0002, .5), "D": (.08, .06, .0015, .5),
         "E": (.06, .03, .0003, 1), "F": (.04, .016, .0003, 1)}
    if x <= 0:
        return 0.0
    u, xe = max(u, 0.5), max(x, 10.0)
    sy = np.mean([k[c][0] * xe * (1 + 1e-4 * xe) ** -0.5 for c in kelas])
    sz = np.mean([k[c][1] * xe * (1 + k[c][2] * xe) ** -k[c][3] for c in kelas])
    he = max(H + dz - vs * xe / u, 0.0)
    return 1e6 / (2 * math.pi * u * sy * sz) * math.exp(-.5 * (y / sy) ** 2) * math.exp(-.5 * ((z - he) / sz) ** 2)


@pytest.mark.parametrize("x,y,u,kelas,vs,dz", [
    (500, 20, 2.0, "F", 0.0099, 0), (3, 0, 1.0, "D", 0.004, 0), (4000, 50, 0.7, "AB", 0.0099, 0),
    (800, 0, 3.0, "CD", 0.001, 25.0), (800, 0, 3.0, "E", 0.001, -40.0), (-50, 0, 3.0, "D", 0.001, 0)])
def test_rumus_deck_sama_dengan_script(x, y, u, kelas, vs, dz):
    from app.services.dispersi import dem
    h = dem.tinggi_efektif(np.array([3.0]), np.array([dz]), 0.0)     # dipotong 0 dulu, hasil akhirnya sama
    c = fisika.konsentrasi_per_q(np.array([float(x)]), float(y), 2.0, h, u, kelas, vs, vs, 0.0, 0.0, rumus="deck")[0]
    assert c == pytest.approx(_deck(x, y, u, kelas, 3.0, 2.0, vs, dz), rel=1e-9)


def test_sumbu_plume_deck_tidak_turun_ke_bawah_tanah():
    a = (np.array([5000.0]), 0.0, 2.0, 3.0, 0.7, "F", 0.0099, 0.0099, 0.0, 0.0)
    assert fisika.konsentrasi_per_q(*a, rumus="deck")[0] > 2 * fisika.konsentrasi_per_q(*a, rumus="miring_tanpa_pantulan")[0]


def test_tabel_stabilitas_deck():
    u = (1.0, 2.0, 3.0, 5.0, 6.0)
    f = fisika.kelas_stabilitas_deck
    assert [f(x, 600, 0, True) for x in u] == ["A", "AB", "B", "C", "C"]
    assert [f(x, 300, 0, True) for x in u] == ["AB", "B", "BC", "CD", "D"]
    assert [f(x, 299, 0, True) for x in u] == ["B", "C", "C", "D", "D"]
    assert [f(x, 0, 50, False) for x in u] == ["F", "E", "D", "D", "D"]
    assert [f(x, 0, 49, False) for x in u] == ["F", "F", "E", "D", "D"]


def test_angin_per_segmen_aqms_lalu_era5_dan_sumber_stasiun():
    st = [{"uid": "A", "segmen": 1}, {"uid": "B", "segmen": 1}, {"uid": "C", "segmen": 2}]
    m = {"u10": 4.0, "arah": 10.0, "awan": 20.0, "radiasi": 100.0, "hujan": 0.0, "suhu_k": 300.0, "siang": True}
    met = {u: {0: dict(m), 3600: dict(m)} for u in "ABC"}
    obs = {"A": {0: {"tsp": 1.0, "angin_u": 2.0, "angin_arah": 350.0}}}
    out, n = meteo.angin_per_segmen(st, met, obs, True)
    assert out["A"][0]["u10"] == 3.0 and abs((out["B"][0]["arah"] + 180) % 360 - 180) < 1e-6
    assert out["A"][3600]["u10"] == 4.0 and out["C"][0]["arah"] == pytest.approx(10.0) and n == {"A": 1, "B": 0, "C": 0}
    par = parameter.setara_deck(parameter.muat_parameter(), angin_aqms=False)
    era5, ket = jalankan.terapkan_sumber_angin(st, obs, met, par)
    assert era5["A"][0]["u10"] == 4.0 and "segmen" in ket["A"]


def test_jam_sah_empat_dari_enam_blok():
    def blok(n, tsp, ws=0):
        return {"n": n, "tsp": tsp * n, "pm10": 0, "pm25": 0, "n_pm_rumus": 0, "nw": 10 * ws, "us": 20 * ws,
                "na": 10 * ws, "ss": 10 * ws, "sc": 0}
    b = {i * 600: blok(10 if i < 4 else 4, 50.0 + i) for i in range(6)}                   # 4 blok sah
    b |= {3600 + i * 600: blok(10 if i < 3 else 4, 50.0, ws=1) for i in range(6)}         # 3 sah, angin lengkap
    out = ekspor_csv.jam_dari_blok(b, min_data=5)
    assert out[0]["tsp"] == pytest.approx(51.5) and "angin_u" not in out[0]
    assert "tsp" not in out[3600] and out[3600]["angin_u"] == 2.0 and out[3600]["angin_arah"] == pytest.approx(90.0)


def test_parameter_bawaan_tidak_berubah_dan_mode_deck():
    par = parameter.muat_parameter()
    d = parameter.setara_deck(par)
    assert par["inversi_jam"]["rumus"] == "miring_tanpa_pantulan" and par["angin_tenang_m_s"] == 1.0
    assert d["inversi_jam"]["rumus"] == "deck" and not d["inversi_jam"]["openpit"]
    assert d["jenis"]["pit"]["densitas_kg_m3"] == 2320.0 and d["jenis"]["pit"]["tinggi_pelepasan_m"] == 3.0
    m = {"u10": 0.2, "hujan": 9.0}
    assert meteo.jam_layak(1_793_462_400 + 12 * 3600, m, {1_793_462_400 + 12 * 3600: 9.0}, d) is None
    assert fisika.angin_di_ketinggian(3.0, 3.0, "BC", d["eksponen_angin"], d["angin_min_m_s"]) == 3.0


def test_endpoint_setara_deck(klien, monkeypatch):
    c, d, mod = klien
    assert c.get("/dispersi/v2/inversi-jam?setara_deck=true").status_code == 404
    jalankan.simpan({"mode": "setara_deck", "polutan": {}}, d / inversi_jam.BERKAS_HASIL_DECK)
    assert c.get("/dispersi/v2/inversi-jam?setara_deck=true").json()["mode"] == "setara_deck"
    assert c.get("/dispersi/v2/inversi-jam").status_code == 404
