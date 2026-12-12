"""Inversi per jam per segmen (metode tenaga ahli) dan peta sertakan="inversi_jam"."""
import os

import numpy as np
import pytest

for k in ("SENSOR_DB_NAME", "SENSOR_DB_USER", "SENSOR_DB_PASSWORD",
          "RESULT_DB_NAME", "RESULT_DB_USER", "RESULT_DB_PASSWORD"):
    os.environ.setdefault(k, "uji")
os.environ.setdefault("INTERNAL_API_KEY", "kunci-uji")

from app.services.dispersi import inversi, inversi_jam, parameter, peta  # noqa: E402
from app.services.dispersi.sumber import Proyeksi  # noqa: E402
from tests.test_dispersi_peta import klien  # noqa: E402,F401  (fixture)

CFG = parameter.muat_parameter()["inversi_jam"]


def test_nnls_memulihkan_q_bila_sistem_cukup():
    A = np.array([[5.0, 0.5], [0.4, 6.0], [2.0, 2.0]])
    q = np.array([3.0, 1.5])
    res = inversi_jam.selesaikan(A, A @ q, False, CFG)
    assert res["mode"] == "NNLS" and np.allclose(res["Q"], q, atol=1e-6)


def test_ridge_bila_sensor_lebih_sedikit_dan_q_tidak_negatif():
    A = np.array([[5.0, 4.0, 0.5]])
    res = inversi_jam.selesaikan(A, np.array([40.0]), False, CFG)
    assert res["mode"] == "Ridge" and np.all(res["Q"] >= 0)
    assert np.linalg.norm(A @ res["Q"] - 40.0) <= CFG["maks_residu_relatif"] * 40.0 + 1e-6


def test_latar_sensor_bersih_segmen_sama_lalu_terdekat_lalu_tetap():
    xy = np.array([[0.0, 0.0], [100.0, 0.0], [5000.0, 0.0], [9000.0, 0.0]])
    seg = np.array([1, 1, 2, 3])
    c = np.array([80.0, 30.0, 20.0, np.nan])
    expo = np.array([True, False, True, True])
    b, aturan = inversi_jam.pilih_latar(expo, c, xy, seg, 18.5)
    assert b[0] == 30.0 and aturan[0] == "segmen sama"
    assert b[2] == 30.0 and aturan[2] == "terdekat"
    c2 = np.array([80.0, np.nan, 20.0, np.nan])
    b2, aturan2 = inversi_jam.pilih_latar(expo, c2, xy, seg, 18.5)
    assert b2[0] == 18.5 and aturan2[0] == "tetap"


def test_siapkan_joint_bila_sensor_cukup_spasial_bila_kurang():
    A = np.array([[4.0, 0.2], [0.3, 5.0], [2.0, 2.0], [1.0, 3.0]])
    c = np.array([50.0, 60.0, 55.0, 58.0])
    s, _ = inversi_jam.siapkan(CFG, A, c, A.max(1) >= 1, np.full(4, 20.0), np.ones(4, bool))
    assert s["joint"]
    v = np.array([True, True, False, False])
    s2, _ = inversi_jam.siapkan(CFG, A, c, A.max(1) >= 1, np.full(4, 20.0), v)
    assert not s2["joint"] and np.allclose(s2["y"], [30.0, 40.0])
    s3, alasan = inversi_jam.siapkan(CFG, A * 0.01, c, np.zeros(4, bool), np.full(4, 20.0), np.ones(4, bool))
    assert s3 is None and "terpapar" in alasan


def test_qc_pencilan_membuang_jam_untuk_semua_polutan():
    rng = np.random.default_rng(0)
    per_jam = {3600 * i: {"tsp": float(v), "pm10": float(v) * 0.4, "pm25": float(v) * 0.15}
               for i, v in enumerate(rng.lognormal(4, 0.3, 200))}
    per_jam[3600 * 50]["tsp"] = 6000.0
    per_jam[3600 * 60]["pm10"] = 4000.0
    bersih, dibuang = inversi_jam.qc_pencilan({"S": per_jam}, CFG)
    assert 3600 * 50 not in bersih["S"] and 3600 * 60 not in bersih["S"] and len(bersih["S"]) == 198
    assert {d["jam"] for d in dibuang} == {3600 * 50, 3600 * 60}


def _sistem_sintetis(q_benar, gangguan=0.0, seed=0):
    """Satu segmen, 3 stasiun, 2 kelompok; plume berganti tiap jam, latar 20 + regional."""
    rng = np.random.default_rng(seed)
    st = [{"uid": f"S{i}", "nama": f"S{i}", "lat": 2.15 + 0.005 * i, "lon": 117.45, "segmen": 1, "site": "U"}
          for i in range(3)]
    A, c, si, js = [], [], [], []
    for t in range(600):
        jam = 1_790_000_000 + 3600 * t
        reg = 20.0 + 10.0 * rng.random()
        for i in range(3):
            a = rng.random(2) * 4.0 * (rng.random(2) < 0.6)
            A.append(a); si.append(i); js.append(jam)
            c.append(reg + a @ q_benar + gangguan * rng.normal())
    sis = inversi.Sistem(polutan="tsp", A=np.array(A), c=np.array(c), stasiun=np.array(si), jam=np.array(js),
                         uid=[s["uid"] for s in st], kelompok=["segmen1:pit", "segmen1:jalan_angkut"], alasan_ditolak={})
    return sis, st


def test_uji_daya_jelas_layak_bila_plume_menjelaskan_kadar():
    sis, st = _sistem_sintetis(np.array([8.0, 5.0]))
    jam, Q, uji, status = inversi_jam.jalankan_polutan(sis, st, Proyeksi(2.15, 117.45), CFG, 18.5)
    assert status[1].get("Q dihitung", 0) > 300
    hasil = inversi_jam.uji_daya_jelas(uji, st, parameter.muat_parameter()["kriteria"], CFG)
    assert hasil["layak"] and hasil["segmen_layak"] == [1]
    assert np.nanmedian(Q[:, 0]) == pytest.approx(8.0, rel=0.3)


def test_uji_daya_jelas_tidak_layak_bila_kadar_tanpa_plume():
    sis, st = _sistem_sintetis(np.array([0.0, 0.0]), gangguan=15.0)
    _, _, uji, _ = inversi_jam.jalankan_polutan(sis, st, Proyeksi(2.15, 117.45), CFG, 18.5)
    hasil = inversi_jam.uji_daya_jelas(uji, st, parameter.muat_parameter()["kriteria"], CFG)
    assert not hasil["layak"] and hasil["segmen_layak"] == []


def _hasil_jam(layak=True):
    return {"dibuat": "2026-12-11T00:00:00+00:00", "periode": {"mulai": "2026-08-04", "selesai": "2026-11-03"},
            "stasiun": [{"uid": "S1", "nama": "S 1", "lat": 2.150, "lon": 117.450, "segmen": 1, "site": "Uji"},
                        {"uid": "S2", "nama": "S 2", "lat": 2.152, "lon": 117.452, "segmen": 1, "site": "Uji"}],
            "polutan": {"tsp": {"emisi": [{"kelompok": "segmen1:pit", "segmen": 1, "jenis": "pit", "n_jam": 400,
                                           "q_wakil_g_s": 2.0, "q_median_g_s": 1.0, "q_p95_g_s": 9.0}],
                                "uji_daya_jelas": {"semua": {"n": 900, "perbaikan_mae": 3.0, "ci95_perbaikan_mae": [1.0, 5.0]},
                                                   "segmen_tanpa_uji": []},
                                "kelayakan_lapor": {"layak": layak, "alasan": [] if layak else ["uji"],
                                                    "segmen_layak": [1] if layak else []}}}}


def _peta(hasil, monkeypatch):
    from tests.test_dispersi_peta import SEKARANG, _cuaca, _kotak
    return peta.peta_prakiraan("tsp", [0], "inversi_jam", 300.0, 0.0, hasil=hasil, fitur=[_kotak(2.150, 117.455)],
                               cuaca={**_cuaca(), "S2": _cuaca()["S1"]}, sekarang=SEKARANG)


def test_peta_inversi_jam_dari_q_wakil_bila_layak(monkeypatch):
    out = _peta(_hasil_jam(True), monkeypatch)
    assert out["sertakan"] == "inversi_jam" and out["label"] == "inversi per jam"
    assert out["kelompok"][0]["q"] == 2.0 and out["frames"][0]["maks"] > 0


def test_peta_inversi_jam_kosong_bila_tidak_layak(monkeypatch):
    out = _peta(_hasil_jam(False), monkeypatch)
    assert out["kelompok"] == [] and out["frames"] == []
    assert any("Belum lolos uji daya jelas" in w for w in out["peringatan"])


def test_peta_inversi_jam_memakai_sebaran_ukuran(monkeypatch):
    """Satu ukuran 2,5 µm fraksi 1 harus sama dengan medan hitung_medan biasa."""
    par = parameter.muat_parameter()
    par["inversi_jam"]["psd"]["tsp"] = [[2.5, 1.0]]
    monkeypatch.setattr(peta.parameter, "muat_parameter", lambda path=None: par)
    a = _peta(_hasil_jam(True), monkeypatch)["frames"][0]["maks"]
    par["inversi_jam"]["psd"]["tsp"] = [[2.5, 0.5], [2.5, 0.5]]
    b = _peta(_hasil_jam(True), monkeypatch)["frames"][0]["maks"]
    assert a == pytest.approx(b, rel=1e-6)


def test_endpoint_inversi_jam(klien, monkeypatch):
    c, _, mod = klien
    monkeypatch.setattr(mod.inversi_jam, "muat_hasil", lambda path=None: None)
    assert c.get("/dispersi/v2/inversi-jam").status_code == 404
    assert c.post("/dispersi/v2/peta", json={"sertakan": "inversi_jam", "polutan": "tsp"}).status_code == 404
    h = _hasil_jam(True)
    h["polutan"]["tsp"]["q_per_jam"] = {"jam": [1], "kelompok": ["segmen1:pit"], "q_g_s": [[1.0]]}
    monkeypatch.setattr(mod.inversi_jam, "muat_hasil", lambda path=None: h)
    r = c.get("/dispersi/v2/inversi-jam")
    assert r.status_code == 200 and "q_per_jam" not in r.json()["polutan"]["tsp"]
    assert "q_per_jam" in c.get("/dispersi/v2/inversi-jam?per_jam=true").json()["polutan"]["tsp"]


# ── Topografi (DEM) ─────────────────────────────────────────────────────────

def _tif(path, lon0, lat0, d, z, nodata=None):
    from PIL import Image, TiffImagePlugin
    info = TiffImagePlugin.ImageFileDirectory_v2()
    info[33550] = (d, d, 0.0)
    info[33922] = (0.0, 0.0, 0.0, lon0, lat0, 0.0)
    if nodata is not None:
        info[42113] = str(nodata)
    Image.fromarray(z.astype(np.float32), mode="F").save(path, tiffinfo=info)


def test_dem_utama_menang_cadangan_mengisi_dan_nol_sah(tmp_path):
    from app.services.dispersi import dem
    z1 = np.full((10, 10), 100.0)
    z1[0, 0] = 1.175494351e-38                       # nodata DEMNAS
    _tif(tmp_path / "a.tif", 117.0, 2.0, 0.01, z1, nodata=1.175494351e-38)
    _tif(tmp_path / "b.tif", 117.0, 2.0, 0.02, np.zeros((10, 10)))      # lebih luas, elevasi 0 (laut) sah
    d, ringkas = dem.bangun([tmp_path / "a.tif"], [tmp_path / "b.tif"], (117.02, 1.85, 117.15, 1.98), 0.005)
    assert ringkas["kosong_persen"] == 0.0 and ringkas["cadangan_persen"] > 0
    assert d.elevasi(np.array([1.95]), np.array([117.05]))[0] == pytest.approx(100.0)
    assert d.elevasi(np.array([1.86]), np.array([117.14]))[0] == pytest.approx(0.0)
    dem.simpan(d, tmp_path / "dem.npz")
    assert dem.muat(tmp_path / "dem.npz").z.shape == d.z.shape


def test_tinggi_efektif_mengikuti_medan():
    from app.services.dispersi import dem
    h = np.array([3.0, 3.0, 3.0])
    he = dem.tinggi_efektif(h, np.array([50.0, 10.0, np.nan]), 20.0)
    assert np.allclose(he, [33.0, 0.0, 3.0])       # lebih tinggi, terpotong 0, elevasi tak diketahui = datar


def test_kernel_stasiun_memakai_tinggi_efektif():
    from app.services.dispersi.sumber import Kelompok
    par = parameter.muat_parameter()
    k = Kelompok("segmen1:pit", "S", "pit", timur=np.array([100.0]), utara=np.array([0.0]), bobot=np.array([1.0]),
                 sy0=np.array([5.0]), sz0=np.array([1.0]), h=np.array([3.0]), z=np.array([60.0]))
    st = {"uid": "S", "lat": 2.15, "lon": 117.45, "z_dem": 20.0}
    proj = Proyeksi(2.15, 117.45)
    datar = inversi._kernel_stasiun(st, [k], proj, par)
    medan = inversi._kernel_stasiun(st, [k], proj, {**par, "pakai_dem": True})
    assert datar["h"][0] == 3.0 and medan["h"][0] == 43.0


# ── Peta rata-rata 24 jam tertinggi ─────────────────────────────────────────

def test_q_jam_terisi_wakil_hanya_bila_segmen_kosong():
    Q = np.array([[np.nan, np.nan, 2.0], [1.0, np.nan, np.nan]])
    seg = np.array([1, 1, 2])
    out = inversi_jam._q_jam_terisi(Q, seg, np.array([5.0, 6.0, 7.0]))
    assert out.tolist() == [[5.0, 6.0, 2.0], [1.0, 0.0, 7.0]]


def test_maks_24j_memilih_hari_tertinggi_dan_titik_stasiun():
    from tests.test_dispersi_peta import _kotak
    par = parameter.muat_parameter()
    par["inversi_jam"]["pakai_dem"] = False
    par["inversi_jam"]["psd"]["tsp"] = [[10.0, 1.0]]
    par["inversi_jam"]["maks_24j"].update(langkah_saring_m=600.0, langkah_m=300.0, tepi_km=2.0, kandidat=2)
    st = [{"uid": "S1", "nama": "S 1", "lat": 2.150, "lon": 117.462, "segmen": 1, "site": "Uji"}]
    t0 = 1_793_462_400                               # 1 Nov 2026 00:00 WITA (31 Okt 16:00 UTC)
    m = {"u10": 3.0, "arah": 270.0, "awan": 50.0, "radiasi": 400.0, "hujan": 0.0, "suhu_k": 300.0, "siang": True}
    met = {"S1": {t0 + 3600 * h: dict(m) for h in range(48)}}
    jam = np.array([t0 + 3600 * h for h in range(48)])
    Q = np.full((48, 1), 1.0)
    Q[24:, 0] = 3.0                                  # hari kedua 3× lebih besar
    obs = {"S1": {int(j): {"tsp": 80.0} for j in jam}}
    out = inversi_jam.maks_24j("tsp", jam, Q, ["segmen1:pit"], np.array([1.0]), [1], [_kotak(2.150, 117.455)],
                               st, obs, met, par, Proyeksi(2.15, 117.45), t0, t0 + 48 * 3600, log=lambda *_: None)
    assert out["dihitung"] and out["tanggal_wita"] == "2026-11-02" and out["jam_cuaca"] == 24
    harian = out["maks_harian_saring"]
    assert harian["2026-11-02"] == pytest.approx(3 * harian["2026-11-01"], rel=0.01)
    assert out["stasiun"][0]["model_tambang_ug_m3"] > 0 and out["stasiun"][0]["ukur_rata_24j_ug_m3"] == 80.0
    assert out["baku_mutu_ug_m3"] == 230.0 and out["grid"]


def test_peta_maks_24j_disembunyikan_bila_dipaksa():
    h = _hasil_jam(True)
    m = {"dihitung": True, "tanggal_wita": "2026-11-02", "jam_cuaca": 24, "jam_q_diisi_wakil": 0, "maks_ug_m3": 300.0,
         "baku_mutu_ug_m3": 230.0, "melebihi_baku_mutu": True, "stasiun": [], "maks_harian_saring": {},
         "puncak_per_kelompok": {}, "grid": [[2.15, 117.45, 300.0]]}
    h["polutan"]["tsp"]["maks_24j"] = m
    out = peta.peta_prakiraan("tsp", None, "inversi_jam", mode="maks_24j", hasil=h)
    assert out["frames"][0]["maks"] == 300.0 and out["melebihi_baku_mutu"]
    h["polutan"]["tsp"]["maks_24j"] = {**m, "dipaksa_tanpa_uji": True}
    out = peta.peta_prakiraan("tsp", None, "inversi_jam", mode="maks_24j", hasil=h)
    assert out["frames"] == [] and "pemeriksaan internal" in out["peringatan"][0]
    assert "grid" not in inversi_jam.ringkasan(h, per_jam=True)["polutan"]["tsp"]["maks_24j"]
    with pytest.raises(ValueError):
        peta.peta_prakiraan("tsp", None, "pola", mode="maks_24j", hasil=h)
