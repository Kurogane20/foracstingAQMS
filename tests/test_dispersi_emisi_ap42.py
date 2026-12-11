"""Faktor emisi AP-42 dan pembagian laju emisi ke kelompok sumber (emisi_ap42.py)."""
import importlib.util
import os
from pathlib import Path

import pytest

for k in ("SENSOR_DB_NAME", "SENSOR_DB_USER", "SENSOR_DB_PASSWORD",
          "RESULT_DB_NAME", "RESULT_DB_USER", "RESULT_DB_PASSWORD"):
    os.environ.setdefault(k, "uji")

from app.services.dispersi import emisi_ap42 as e  # noqa: E402
from app.services.dispersi import jalankan, parameter  # noqa: E402

PAR = parameter.muat_parameter("/tidak/ada.json")
FE = PAR["faktor_emisi"]
AKT = {"ob_bcm": 1_000_000.0, "batubara_t": 300_000.0, "jarak_ob_km": 3.0, "jarak_batubara_km": 20.0}


def test_ef_jalan_sesuai_rumus_ap42():
    # s = 12%, W = 3 short ton → E = k lb/VMT (semua suku pangkat = 1)
    w_t = 3.0 / e.SHORT_TON_PER_T
    for pol in ("tsp", "pm10", "pm25"):
        assert e.ef_jalan_g_per_km(pol, 12.0, w_t, FE) == pytest.approx(
            FE["jalan_k_lb_vmt"][pol] * 453.59237 / 1.609344)
    assert e.ef_jalan_g_per_km("tsp", 8.4, 100, FE) > e.ef_jalan_g_per_km("pm10", 8.4, 100, FE) \
        > e.ef_jalan_g_per_km("pm25", 8.4, 100, FE)


def test_ef_tumpah_sesuai_rumus_dan_dijepit():
    # U = 2,2 m/s dan M = 2% → E = k × 0,0016 kg/Mg = k × 1,6 g/t
    assert e.ef_tumpah_g_per_t("pm10", 2.2, 2.0, FE) == pytest.approx(0.35 * 1.6)
    assert e.ef_tumpah_g_per_t("tsp", 20.0, 2.0, FE) == e.ef_tumpah_g_per_t("tsp", 6.7, 2.0, FE)
    assert e.ef_tumpah_g_per_t("tsp", 2.2, 30.0, FE) == e.ef_tumpah_g_per_t("tsp", 2.2, 4.8, FE)


def test_laju_site_naik_dengan_produksi_dan_urut_ukuran():
    luas = {"pit": 100.0, "disposal": 200.0, "cpp_stockpile": 10.0, "jalan_angkut": 15.0}
    q1 = e.laju_site(AKT, "2026-09", "tsp", 3.0, luas, FE)
    q2 = e.laju_site({**AKT, "batubara_t": 2 * AKT["batubara_t"]}, "2026-09", "tsp", 3.0, luas, FE)
    assert q2["jalan_angkut"] == pytest.approx(2 * q1["jalan_angkut"])
    assert q2["cpp_stockpile"] > q1["cpp_stockpile"]
    p10 = e.laju_site(AKT, "2026-09", "pm10", 3.0, luas, FE)
    p25 = e.laju_site(AKT, "2026-09", "pm25", 3.0, luas, FE)
    for j in q1:
        assert q1[j] >= p10[j] >= p25[j] >= 0


def test_penyiraman_mengurangi_emisi_jalan():
    luas = {"pit": 0.0, "disposal": 0.0, "cpp_stockpile": 0.0}
    tanpa = e.laju_site(AKT, "2026-09", "pm10", 3.0, luas, {**FE, "efisiensi_penyiraman": 0.0})
    dengan = e.laju_site(AKT, "2026-09", "pm10", 3.0, luas, FE)
    assert dengan["jalan_angkut"] == pytest.approx(tanpa["jalan_angkut"] * (1 - FE["efisiensi_penyiraman"]))


def test_pilih_bulan_terdekat_sebelumnya():
    akt = {"2026-09": {"a": 1}, "2026-10": {"a": 2}}
    assert e.pilih_bulan(akt, "2026-10")[0] == "2026-10"
    assert e.pilih_bulan(akt, "2026-11")[0] == "2026-10"
    assert e.pilih_bulan(akt, "2026-08") is None


def _garis(lat, lon, site, d=0.01):
    return {"type": "Feature", "properties": {"id": f"j{lat}", "jenis": "jalan_angkut", "site": site, "nama": "j"},
            "geometry": {"type": "LineString", "coordinates": [[lon, lat], [lon + d, lat]]}}


def _kotak(lat, lon, jenis, site, d=0.003):
    return {"type": "Feature", "properties": {"id": f"{jenis}{lat}", "jenis": jenis, "site": site, "nama": jenis},
            "geometry": {"type": "Polygon", "coordinates": [[[lon, lat], [lon + d, lat], [lon + d, lat + d],
                                                             [lon, lat + d], [lon, lat]]]}}


def test_q_kelompok_menjaga_total_site():
    stasiun = [{"uid": "A", "nama": "A", "lat": 2.10, "lon": 117.40, "segmen": 1, "site": "X"},
               {"uid": "B", "nama": "B", "lat": 2.20, "lon": 117.50, "segmen": 2, "site": "X"}]
    fitur = [_garis(2.10, 117.40, "S1"), _garis(2.20, 117.50, "S1", d=0.02),
             _kotak(2.11, 117.41, "pit", "S1"), _kotak(2.21, 117.51, "disposal", "S1"),
             _kotak(2.15, 117.45, "pit", "S2")]
    ks = e.susun_kelompok_site(fitur, jalankan.PROYEKSI, PAR, 50.0, stasiun)
    assert {x.site for x in ks} == {"S1", "S2"}
    total = e.total_ukuran(ks)
    akt = {"S1": {"2026-09": AKT}}                      # S2 tanpa data aktivitas
    jam = 1789000000                                    # September 2026
    q, laju = e.q_kelompok(ks, akt, total, jam, 3.0, "tsp", PAR)
    for j in ("jalan_angkut", "pit", "disposal"):
        jumlah = sum(qi for qi, x in zip(q, ks) if x.site == "S1" and x.kelompok.jenis == j)
        assert jumlah == pytest.approx(laju["S1"][j])
    jalan = [(qi, x.ukuran) for qi, x in zip(q, ks) if x.site == "S1" and x.kelompok.jenis == "jalan_angkut"]
    assert len(jalan) == 2 and jalan[0][0] / jalan[0][1] == pytest.approx(jalan[1][0] / jalan[1][1])
    assert laju["S2"] is None and all(qi == 0 for qi, x in zip(q, ks) if x.site == "S2")


def test_impor_aktivitas_membaca_blok_site():
    p = Path(__file__).resolve().parents[1] / "scripts" / "dispersi_impor_aktivitas.py"
    spec = importlib.util.spec_from_file_location("impor_aktivitas", p)
    imp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(imp)
    baris = [("Site", "Item", "Aug", "Sep"),
             ("Lati", "OB (BCM)", 100.0, 200.0), (None, "Coal (Ton)", 10.0, 20.0),
             (None, "OB Distance (km)", 1.5, 1.6), (None, "Coal Distance (km)", 12.0, None),
             ("All Site", "OB (BCM)", 999.0, 999.0)]
    d = imp.baca_produksi(baris, 2026)
    assert set(d) == {("Lati", "2026-08"), ("Lati", "2026-09")}
    assert d[("Lati", "2026-08")] == {"ob_bcm": 100.0, "batubara_t": 10.0, "jarak_ob_km": 1.5, "jarak_batubara_km": 12.0}
    assert "jarak_batubara_km" not in d[("Lati", "2026-09")]


def test_kadar_air_tanpa_jepit_mengurangi_emisi_tumpahan():
    fe = {**FE, "jepit_kadar_air": False}
    assert e.ef_tumpah_g_per_t("tsp", 3.0, 20.0, fe) < e.ef_tumpah_g_per_t("tsp", 3.0, 20.0, FE)
    assert e.ef_tumpah_g_per_t("tsp", 3.0, 4.0, fe) == e.ef_tumpah_g_per_t("tsp", 3.0, 4.0, FE)


def test_site_basah_mengikuti_hujan_segmen_dan_jendela():
    stasiun = [{"uid": "A", "nama": "A", "lat": 2.10, "lon": 117.40, "segmen": 1, "site": "X"},
               {"uid": "B", "nama": "B", "lat": 2.30, "lon": 117.60, "segmen": 2, "site": "X"}]
    fitur = [_kotak(2.10, 117.40, "pit", "S1"), _kotak(2.30, 117.60, "pit", "S2")]
    ks = e.susun_kelompok_site(fitur, jalankan.PROYEKSI, PAR, 50.0, stasiun)
    assert {(x.site, x.segmen) for x in ks} == {("S1", 1), ("S2", 2)}
    t = 1789000000 // 3600 * 3600
    hujan = {1: {t: 2.0}}
    par = {**PAR, "faktor_emisi": {**FE, "jam_basah_setelah_hujan": 3}}
    cek = e.site_basah(ks, hujan, par)
    assert cek(t) == {"S1": True, "S2": False}
    assert cek(t + 3 * 3600)["S1"] and not cek(t + 4 * 3600)["S1"]
    luas = {"pit": 10.0}
    assert sum(e.laju_site(AKT, "2026-09", "tsp", 3.0, luas, FE, basah=True).values()) == 0.0


def test_batas_kelas_stabilitas():
    from app.services.dispersi import meteo
    malam_tenang = {"u10": 1.5, "radiasi": 0.0, "awan": 0.0, "siang": False}
    assert meteo.lengkapi(malam_tenang, {})["kelas"] == "F"
    assert meteo.lengkapi(malam_tenang, {"kelas_paling_stabil": "E"})["kelas"] == "E"
    siang = {"u10": 1.5, "radiasi": 800.0, "awan": 0.0, "siang": True}
    assert meteo.lengkapi(siang, {"kelas_paling_stabil": "E"})["kelas"] == meteo.lengkapi(siang, {})["kelas"]
    assert "kelas_paling_stabil" not in PAR          # inversi dan peta pola tidak ikut berubah
