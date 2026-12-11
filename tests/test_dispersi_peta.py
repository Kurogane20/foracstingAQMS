"""Peta kadar v2 dan endpoint /dispersi/v2 (tanpa jaringan, tanpa basis data)."""
import json
import os
from datetime import datetime, timezone

import numpy as np
import pytest

for k in ("SENSOR_DB_NAME", "SENSOR_DB_USER", "SENSOR_DB_PASSWORD",
          "RESULT_DB_NAME", "RESULT_DB_USER", "RESULT_DB_PASSWORD"):
    os.environ.setdefault(k, "uji")
os.environ.setdefault("INTERNAL_API_KEY", "kunci-uji")

from app.services.dispersi import jalankan, parameter, peta  # noqa: E402

SEKARANG = datetime(2026, 11, 20, 3, 0, tzinfo=timezone.utc)
JAM0 = int(SEKARANG.timestamp())
STASIUN = [{"uid": "S1", "nama": "S 1", "lat": 2.150, "lon": 117.450, "segmen": 1, "site": "Uji"}]


def _kotak(lat, lon, d=0.002):
    return {"type": "Feature", "properties": {"id": "pit#0", "jenis": "pit", "nama": "Pit uji", "site": "Binungan"},
            "geometry": {"type": "Polygon", "coordinates": [[[lon - d, lat - d], [lon + d, lat - d], [lon + d, lat + d],
                                                             [lon - d, lat + d], [lon - d, lat - d]]]}}


def _hasil(status="teridentifikasi", q=2.0, layak=True):
    return {"dibuat": "2026-11-29T00:00:00+00:00", "periode": {"mulai": "2026-08-04", "selesai": "2026-11-03"},
            "model_latar": "uji", "stasiun": STASIUN, "asumsi": {"x": "asumsi"},
            "polutan": {"pm25": {"emisi": [{"kelompok": "segmen1:pit", "q_g_s": q, "status": status}],
                                 "kelayakan_lapor": {"layak": layak, "alasan": [] if layak else ["uji"]},
                                 "anomali_regional": [[1, 2.0]]}}}


def _cuaca(arah=270.0, u=3.0):
    m = {"u10": u, "arah": arah, "awan": 50.0, "radiasi": 400.0, "hujan": 0.0, "suhu_k": 300.0, "siang": True}
    return {"S1": {JAM0 + 3600 * h: dict(m) for h in range(-23, 3)}}


def test_peta_searah_angin_dan_hulu_nol():
    fitur = [_kotak(2.150, 117.455)]
    out = peta.peta_prakiraan("pm25", [0], hasil=_hasil(), fitur=fitur, cuaca=_cuaca(arah=270.0),
                              sekarang=SEKARANG, langkah_m=200, ambang_ug=0.0)
    f = out["frames"][0]
    assert f["maks"] > 0 and out["label"] == "indikatif"
    g = np.array(f["grid"])
    timur = g[(np.abs(g[:, 0] - 2.150) < 0.002) & (g[:, 1] > 117.46) & (g[:, 1] < 117.47)]
    barat = g[(np.abs(g[:, 0] - 2.150) < 0.002) & (g[:, 1] < 117.445) & (g[:, 1] > 117.435)]
    # Angin dari barat: kadar di timur sumber jauh lebih tinggi daripada di barat (hulu).
    assert timur[:, 2].max() > 10 * max(barat[:, 2].max(), 1e-6)


def test_peta_linear_terhadap_q():
    fitur = [_kotak(2.150, 117.455)]
    a = peta.peta_prakiraan("pm25", [0], hasil=_hasil(q=1.0), fitur=fitur, cuaca=_cuaca(), sekarang=SEKARANG,
                            ambang_ug=0.0)["frames"][0]["maks"]
    b = peta.peta_prakiraan("pm25", [0], hasil=_hasil(q=3.0), fitur=fitur, cuaca=_cuaca(), sekarang=SEKARANG,
                            ambang_ug=0.0)["frames"][0]["maks"]
    assert b == pytest.approx(3 * a, rel=0.01)


def test_q_tidak_teridentifikasi_tidak_dipetakan_kecuali_diminta():
    fitur = [_kotak(2.150, 117.455)]
    kosong = peta.peta_prakiraan("pm25", [0], hasil=_hasil(status="tidak_teridentifikasi"), fitur=fitur,
                                 cuaca=_cuaca(), sekarang=SEKARANG)
    assert kosong["frames"] == [] and any("kosong" in w for w in kosong["peringatan"])
    pola = peta.peta_prakiraan("pm25", [0], sertakan="pola", hasil=_hasil(status="tidak_teridentifikasi"),
                               fitur=fitur, cuaca=_cuaca(), sekarang=SEKARANG)
    assert pola["frames"] and pola["label"] == "pola" and pola["satuan"] == "relatif terhadap cuaca acuan"
    assert pola["frames"][0]["maks"] > 0 and pola["acuan"]["kelas"] == "D"
    assert any("bukan kadar" in w for w in pola["peringatan"])


def test_mode_24_jam_rata_rata():
    fitur = [_kotak(2.150, 117.455)]
    out = peta.peta_prakiraan("pm25", mode="24_jam", hasil=_hasil(), fitur=fitur, cuaca=_cuaca(),
                              sekarang=SEKARANG, ambang_ug=0.0)
    assert out["frames"][0]["jam_terhitung"] == 24


# ── Endpoint ────────────────────────────────────────────────────────────────

@pytest.fixture
def klien(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.routers import dispersi_v2

    monkeypatch.setattr(parameter, "DATA_DIR", tmp_path)
    app = FastAPI()
    app.include_router(dispersi_v2.router)
    return TestClient(app, headers={"X-API-Key": "kunci-uji"}), tmp_path, dispersi_v2


def test_endpoint_status_dan_emisi(klien):
    c, d, _ = klien
    r = c.get("/dispersi/v2/status")
    assert r.status_code == 200 and r.json()["hasil_inversi"] is None
    assert c.get("/dispersi/v2/emisi").status_code == 404
    jalankan.simpan(_hasil(), d / "hasil_inversi.json")
    r = c.get("/dispersi/v2/status").json()
    assert r["hasil_inversi"]["teridentifikasi"]["pm25"] == "1 dari 1"
    e = c.get("/dispersi/v2/emisi", params={"polutan": "pm25"}).json()
    assert e["label"] == "indikatif" and "anomali_regional" not in e["polutan"]["pm25"]
    assert "anomali_regional" in c.get("/dispersi/v2/emisi", params={"sertakan_regional": True}).json()["polutan"]["pm25"]


def test_endpoint_tanpa_kunci_ditolak(klien):
    c, _, _ = klien
    assert c.get("/dispersi/v2/status", headers={"X-API-Key": "salah"}).status_code == 401


def test_endpoint_peta_validasi_dan_hasil(klien, monkeypatch):
    c, d, mod = klien
    jalankan.simpan(_hasil(), d / "hasil_inversi.json")
    assert c.post("/dispersi/v2/peta", json={"jam_ke_depan": [99]}).status_code == 422
    assert c.post("/dispersi/v2/peta", json={"polutan": "co2"}).status_code == 422
    monkeypatch.setattr(mod.peta, "peta_prakiraan", lambda *a, **k: {"frames": [], "argumen": list(a)})
    r = c.post("/dispersi/v2/peta", json={"polutan": "tsp", "mode": "24_jam"})
    assert r.status_code == 200 and r.json()["argumen"][0] == "tsp" and r.json()["argumen"][5] == "24_jam"


def test_simpan_lalu_muat(tmp_path):
    p = tmp_path / "h.json"
    jalankan.simpan({"a": np.float64(1.5)}, p)
    assert json.loads(p.read_text())["a"] == 1.5


def test_peta_kosong_bila_model_belum_lolos_uji_daya_jelas():
    fitur = [_kotak(2.150, 117.455)]
    out = peta.peta_prakiraan("pm25", [0], hasil=_hasil(layak=False), fitur=fitur, cuaca=_cuaca(), sekarang=SEKARANG)
    assert out["frames"] == [] and any("belum lolos uji daya jelas" in w for w in out["peringatan"])
    pola = peta.peta_prakiraan("pm25", [0], sertakan="pola", hasil=_hasil(layak=False), fitur=fitur,
                               cuaca=_cuaca(), sekarang=SEKARANG)
    assert pola["frames"] and any("belum lolos uji daya jelas" in w for w in pola["peringatan"])


def test_kelayakan_lapor_regional():
    from app.services.dispersi import validasi
    gagal = {"uji_tahan_waktu": {"r2_model": 0.75, "r2_regional_saja": 0.76},
             "uji_tahan_stasiun": {u: {"r2_model": 0.5, "r2_regional_saja": 0.5} for u in "abcd"}}
    lolos = {"uji_tahan_waktu": {"r2_model": 0.80, "r2_regional_saja": 0.70},
             "uji_tahan_stasiun": {u: {"r2_model": 0.6, "r2_regional_saja": 0.5} for u in "abcd"}}
    assert validasi.kelayakan_lapor(gagal, True)["layak"] is False
    assert validasi.kelayakan_lapor(lolos, True)["layak"] is True


# ── Simpanan per jam & hitung awal (jalur API, tanpa data suntikan) ─────────

def _aktivitas_uji(monkeypatch, tmp=None):
    """Data aktivitas palsu (Binungan, semua bulan 2026) dan basis data AQMS palsu untuk peta estimasi."""
    import tempfile
    from app import db
    berkas = os.path.join(tmp or tempfile.mkdtemp(), "aktivitas.csv")
    with open(berkas, "w") as fh:
        fh.write("site,bulan,ob_bcm,batubara_t,jarak_ob_km,jarak_batubara_km\n")
        for b in range(1, 13):
            fh.write(f"Binungan,2026-{b:02d},9000000,1000000,3,30\n")
    monkeypatch.setattr(peta, "_berkas_aktivitas", lambda: __import__("pathlib").Path(berkas))
    monkeypatch.setattr(db, "get_hourly_pm", lambda uid, a, b: {a: {"tsp": 80.0, "pm10": 30.0, "pm25": 10.0}})
    return berkas


def _jam_sekarang():
    return int(datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0).timestamp())


@pytest.fixture
def produksi(monkeypatch):
    """Jalur API dengan hasil inversi, peta sumber, dan cuaca palsu; menghitung pemanggilan."""
    for d in (peta._MEDAN, peta._CUACA, peta._KUNCI, peta._LATAR):
        d.clear()
    j0 = _jam_sekarang()
    m = {"u10": 3.0, "arah": 270.0, "awan": 50.0, "radiasi": 400.0, "hujan": 0.0, "suhu_k": 300.0, "siang": True}
    panggil = {"cuaca": 0, "hitung": 0}

    def cuaca_palsu(lat, lon, klien=None):
        panggil["cuaca"] += 1
        return {j0 + 3600 * h: dict(m) for h in range(-23, 8)}

    asli = peta._hitung_medan_bingkai

    def hitung(*a, **k):
        panggil["hitung"] += 1
        return asli(*a, **k)

    monkeypatch.setattr(jalankan, "muat_hasil", lambda path=None: _hasil())
    monkeypatch.setattr(peta.sumber, "muat_geojson", lambda path: [_kotak(2.150, 117.455)])
    monkeypatch.setattr(peta.meteo, "ambil_prakiraan", cuaca_palsu)
    monkeypatch.setattr(peta, "_hitung_medan_bingkai", hitung)
    _aktivitas_uji(monkeypatch)
    yield panggil
    for t in list(peta._LATAR.values()):
        t.join(60)
    for d in (peta._MEDAN, peta._CUACA, peta._KUNCI, peta._LATAR):
        d.clear()


def test_simpanan_satu_hitungan_untuk_ambang_berbeda(produksi):
    a = peta.peta_prakiraan("pm25", [0, 1], "teridentifikasi", 300.0, 0.0)
    b = peta.peta_prakiraan("pm25", [0, 1], "teridentifikasi", 300.0, 50.0)
    assert produksi["hitung"] == 1 and produksi["cuaca"] == 1
    assert 0 < len(b["frames"][0]["grid"]) < len(a["frames"][0]["grid"])
    assert all(v >= 50.0 for _, _, v in b["frames"][0]["grid"])
    assert a["frames"][0]["maks"] == b["frames"][0]["maks"]


def test_cuaca_diambil_sekali_per_jam_untuk_pilihan_berbeda(produksi):
    peta.peta_prakiraan("pm25", [0], "teridentifikasi", 300.0, 1.0)
    peta.peta_prakiraan("pm25", [0], "semua", 300.0, 1.0)
    peta.peta_prakiraan("pm25", None, "semua", 300.0, 1.0, "24_jam")
    assert produksi["hitung"] == 3 and produksi["cuaca"] == 1


def test_prahitung_mengisi_semua_kombinasi(produksi):
    # pola: 3 polutan × 2 mode (tanpa hasil inversi); teridentifikasi: pm25 (satu-satunya di hasil) × 2 mode;
    # estimasi: tsp (satu-satunya yang terkalibrasi) × 2 mode
    assert peta.prahitung() == 10
    n = produksi["hitung"]
    peta.peta_prakiraan("pm25", list(range(7)), "semua", 300.0, 10.0, "prakiraan")
    peta.peta_prakiraan("pm25", list(range(7)), "teridentifikasi", 300.0, 10.0, "24_jam")
    assert produksi["hitung"] == n


def test_data_suntikan_tidak_memakai_simpanan(produksi):
    peta.peta_prakiraan("pm25", [0], hasil=_hasil(), fitur=[_kotak(2.150, 117.455)], cuaca=_cuaca(),
                        sekarang=SEKARANG)
    assert not peta._MEDAN


def test_simpanan_jam_lalu_dibuang(produksi):
    peta._MEDAN[("lama", _jam_sekarang() - 3600)] = {}
    peta.peta_prakiraan("pm25", [0], "teridentifikasi", 300.0, 1.0)
    assert peta._MEDAN and all(k[-1] == _jam_sekarang() for k in peta._MEDAN)


# ── Peta pola sebaran relatif ───────────────────────────────────────────────

def _cuaca_semua(arah=270.0, u=3.0):
    m = {"u10": u, "arah": arah, "awan": 50.0, "radiasi": 400.0, "hujan": 0.0, "suhu_k": 300.0, "siang": True}
    return {s["uid"]: {JAM0 + 3600 * h: dict(m) for h in range(-23, 3)} for s in peta.sumber.STASIUN}


def test_pola_tidak_bergantung_q_inversi():
    fitur = [_kotak(2.150, 117.455)]
    a = peta.peta_prakiraan("pm25", [0], "pola", hasil=_hasil(q=1.0), fitur=fitur, cuaca=_cuaca(), sekarang=SEKARANG)
    b = peta.peta_prakiraan("pm25", [0], "pola", hasil=_hasil(q=900.0, status="tidak_teridentifikasi"), fitur=fitur,
                            cuaca=_cuaca(), sekarang=SEKARANG)
    assert a["frames"][0]["grid"] == b["frames"][0]["grid"]


def _cuaca_per_jam(*jam):
    """Cuaca S1 untuk H+0, H+1, ... dari daftar dict penimpa."""
    dasar = {"u10": 3.0, "arah": 270.0, "awan": 50.0, "radiasi": 400.0, "hujan": 0.0, "suhu_k": 300.0, "siang": True}
    return {"S1": {JAM0 + 3600 * h: {**dasar, **ubah} for h, ubah in enumerate(jam)}}


def test_pola_dinormalkan_terhadap_cuaca_acuan():
    fitur = [_kotak(2.150, 117.455)]
    acuan = {**parameter.BAWAAN["cuaca_acuan_pola"], "arah": 270.0}
    stabil = {"u10": 1.0, "awan": 10.0, "radiasi": 0.0, "siang": False}       # malam cerah, angin lemah: F
    kencang = {"u10": 9.0, "radiasi": 800.0, "siang": True}                   # siang berangin kencang
    out = peta.peta_prakiraan("pm25", [0, 1, 2], "pola", hasil=_hasil(), fitur=fitur,
                              cuaca=_cuaca_per_jam(acuan, stabil, kencang), sekarang=SEKARANG)
    maks = [f["maks"] for f in out["frames"]]
    assert maks[0] == pytest.approx(1.0, abs=0.002)      # cuaca acuan = 1
    assert maks[1] > 1.0 > maks[2]                        # lebih buruk / lebih baik daripada acuan


def test_pola_tidak_bergantung_jam_lain_dalam_rangkaian():
    fitur = [_kotak(2.150, 117.455)]
    stabil = {"u10": 1.0, "awan": 10.0, "radiasi": 0.0, "siang": False}
    sendiri = peta.peta_prakiraan("pm25", [0], "pola", hasil=_hasil(), fitur=fitur,
                                  cuaca=_cuaca_per_jam({}), sekarang=SEKARANG)["frames"][0]["maks"]
    berdua = peta.peta_prakiraan("pm25", [0, 1], "pola", hasil=_hasil(), fitur=fitur,
                                 cuaca=_cuaca_per_jam({}, stabil), sekarang=SEKARANG)["frames"][0]["maks"]
    assert sendiri == berdua


def test_porsi_jenis_dari_tabel_katestone():
    from app.services.dispersi import emisi_tipikal
    for pol in ("tsp", "pm10", "pm25"):
        p = emisi_tipikal.porsi_jenis(pol)
        assert set(p) == {"jalan_angkut", "disposal", "pit", "cpp_stockpile"}
        assert sum(p.values()) == pytest.approx(1.0)
    tsp, pm25 = emisi_tipikal.porsi_jenis("tsp"), emisi_tipikal.porsi_jenis("pm25")
    assert max(tsp, key=tsp.get) == "jalan_angkut" and max(pm25, key=pm25.get) == "disposal"
    # TSP: jalan angkut = debu roda 52,4 + grader 0,4 dari 99,8 yang terpetakan
    assert tsp["jalan_angkut"] == pytest.approx(52.8 / 99.8, abs=1e-4)


def test_q_pola_total_per_jenis_mengikuti_porsi_dan_luas():
    from types import SimpleNamespace as K
    par = parameter.muat_parameter()
    kel = [K(kunci="s1:jalan_angkut", jenis="jalan_angkut", luas_ha=0.0, panjang_km=10.0, titik=0),
           K(kunci="s1:disposal", jenis="disposal", luas_ha=300.0, panjang_km=0.0, titik=0),
           K(kunci="s2:disposal", jenis="disposal", luas_ha=100.0, panjang_km=0.0, titik=0)]
    q = peta.q_pola(kel, par, "tsp")
    porsi = peta.porsi_emisi_pola(par, "tsp")
    ada = porsi["jalan_angkut"] + porsi["disposal"]       # pit & CPP tidak ada di peta ini
    total = sum(v["q"] for v in q.values())
    assert q["s1:jalan_angkut"]["q"] / total == pytest.approx(porsi["jalan_angkut"] / ada)
    assert q["s1:disposal"]["q"] == pytest.approx(3 * q["s2:disposal"]["q"])   # dalam satu jenis: menurut luas
    # Penimpa parameter.json
    par["porsi_emisi_pola"] = {"tsp": {"jalan_angkut": 0.5, "disposal": 0.5}}
    q2 = peta.q_pola(kel, par, "tsp")
    assert q2["s1:jalan_angkut"]["q"] == pytest.approx(q2["s1:disposal"]["q"] + q2["s2:disposal"]["q"])


def test_puncak_kelompok_24_jam_satu_skala_dengan_peta():
    fitur = [_kotak(2.150, 117.455)]
    out = peta.peta_prakiraan("pm25", mode="24_jam", hasil=_hasil(), fitur=fitur, cuaca=_cuaca(),
                              sekarang=SEKARANG, ambang_ug=0.0)
    f = out["frames"][0]
    # Satu kelompok: puncak rata-rata 24 jam kelompok = puncak peta (dulu puncak per jam, lebih besar)
    assert f["puncak_per_kelompok"]["segmen1:pit"] == pytest.approx(f["maks"], abs=0.1)


def test_pola_tanpa_hasil_inversi(monkeypatch):
    monkeypatch.setattr(jalankan, "muat_hasil", lambda path=None: None)
    out = peta.peta_prakiraan("tsp", [0], "pola", fitur=[_kotak(2.150, 117.455)], cuaca=_cuaca_semua(),
                              sekarang=SEKARANG)
    assert out["frames"] and out["inversi"] is None and out["ambang_relatif"] > 0
    with pytest.raises(ValueError):
        peta.peta_prakiraan("tsp", [0], "teridentifikasi", fitur=[_kotak(2.150, 117.455)], cuaca=_cuaca_semua(),
                            sekarang=SEKARANG)


def test_semua_diperlakukan_sebagai_pola():
    fitur = [_kotak(2.150, 117.455)]
    out = peta.peta_prakiraan("pm25", [0], "semua", hasil=_hasil(), fitur=fitur, cuaca=_cuaca(), sekarang=SEKARANG)
    assert out["sertakan"] == "pola" and out["frames"][0]["maks"] > 0


def test_endpoint_pola_tanpa_hasil_inversi(klien, monkeypatch):
    c, _, mod = klien
    monkeypatch.setattr(mod.peta, "peta_prakiraan", lambda *a, **k: {"frames": [], "argumen": list(a)})
    assert c.post("/dispersi/v2/peta", json={"sertakan": "teridentifikasi"}).status_code == 404
    r = c.post("/dispersi/v2/peta", json={"sertakan": "pola"})
    assert r.status_code == 200 and r.json()["argumen"][2] == "pola"


def test_tanpa_tunggu_mulai_latar_lalu_tersedia(produksi):
    assert peta.peta_atau_hitung_latar("pm25", [0], "pola", 300.0, 0.0, "prakiraan") is None
    assert peta.peta_atau_hitung_latar("pm25", [0], "pola", 300.0, 0.0, "prakiraan") is None   # tidak dobel
    for t in list(peta._LATAR.values()):
        t.join(60)
    out = peta.peta_atau_hitung_latar("pm25", [0], "pola", 300.0, 0.0, "prakiraan")
    assert out and out["frames"] and produksi["hitung"] == 1


def test_endpoint_tanpa_tunggu_202(klien, monkeypatch):
    c, d, mod = klien
    monkeypatch.setattr(mod.peta, "peta_atau_hitung_latar", lambda *a, **k: None)
    r = c.post("/dispersi/v2/peta", json={"sertakan": "pola", "tunggu": False})
    assert r.status_code == 202 and r.json()["status"] == "dihitung"
    monkeypatch.setattr(mod.peta, "peta_atau_hitung_latar", lambda *a, **k: {"frames": [1]})
    assert c.post("/dispersi/v2/peta", json={"sertakan": "pola", "tunggu": False}).json() == {"frames": [1]}


def test_ringkasan_uji_pola_dari_berkas_terbaru(tmp_path, monkeypatch):
    monkeypatch.setattr(parameter, "DATA_DIR", tmp_path)
    assert peta.ringkasan_uji_pola("tsp") is None
    u = {"periode": {"mulai": "2026-08-04", "selesai": "2026-11-03"},
         "varian": {"bobot Katestone": {"selisih_atas_bawah": -0.72, "ci95": [-29.67, 23.26]}}}
    (tmp_path / "uji_pola_tsp_2026-08-04_2026-11-03.json").write_text(json.dumps(u))
    teks = peta.ringkasan_uji_pola("tsp")
    assert "BELUM terbukti" in teks and "-0,7" in teks and "+23,3" in teks
    u["varian"]["bobot Katestone"] = {"selisih_atas_bawah": 5.0, "ci95": [1.2, 9.0]}
    (tmp_path / "uji_pola_tsp_2026-08-04_2026-11-03.json").write_text(json.dumps(u))
    assert "didukung data" in peta.ringkasan_uji_pola("tsp")


# ── Peta estimasi terkalibrasi (AP-42) ──────────────────────────────────────

def _estimasi(monkeypatch, cuaca=None, polutan="tsp", par=None):
    _aktivitas_uji(monkeypatch)
    if par is not None:
        monkeypatch.setattr(peta.parameter, "muat_parameter", lambda path=None: par)
    return peta.peta_prakiraan(polutan, [0], "estimasi", 300.0, 0.0, fitur=[_kotak(2.150, 117.455)],
                               cuaca=cuaca or _cuaca_semua(), sekarang=SEKARANG)


def test_estimasi_kadar_searah_angin_tanpa_inversi(monkeypatch):
    monkeypatch.setattr(jalankan, "muat_hasil", lambda path=None: None)
    out = _estimasi(monkeypatch)
    assert out["sertakan"] == "estimasi" and out["satuan"] == "µg/m³" and out["inversi"] is None
    assert out["kalibrasi"]["skala"] == pytest.approx(0.041)
    f = out["frames"][0]
    assert f["maks"] > 0 and f["laju_emisi"]["Binungan"]["ap42_g_s"]["pit"] > 0
    # angin dari barat (270°): sebaran ke timur, sisi barat sumber tetap nol
    lon = np.array([g[1] for g in f["grid"] if g[2] > 0.01 * f["maks"]])
    assert np.median(lon) > 117.455


def test_estimasi_sebanding_skala_kalibrasi(monkeypatch):
    par = parameter.muat_parameter()
    a = _estimasi(monkeypatch, par=par)["frames"][0]["maks"]
    par2 = json.loads(json.dumps(par))
    par2["kalibrasi_ap42"]["skala"]["tsp"] = 2 * par["kalibrasi_ap42"]["skala"]["tsp"]
    b = _estimasi(monkeypatch, par=par2)["frames"][0]["maks"]
    assert b == pytest.approx(2 * a, rel=0.01)


def test_estimasi_jam_hujan_emisi_nol(monkeypatch):
    c = _cuaca_semua()
    for d in c.values():
        for m in d.values():
            m["hujan"] = 5.0
    f = _estimasi(monkeypatch, cuaca=c)["frames"][0]
    assert f["site_basah"] == ["Binungan"] and f["maks"] == 0


def test_estimasi_ditolak_untuk_polutan_tanpa_kalibrasi(monkeypatch):
    with pytest.raises(ValueError, match="pola"):
        _estimasi(monkeypatch, polutan="pm25")


def test_estimasi_tsp_tidak_kurang_dari_pm10_bila_pm10_dikalibrasi_sama(monkeypatch):
    par = parameter.muat_parameter()
    par = json.loads(json.dumps(par))
    par["kalibrasi_ap42"]["skala"]["pm10"] = par["kalibrasi_ap42"]["skala"]["tsp"]
    pm10 = _estimasi(monkeypatch, polutan="pm10", par=par)["frames"][0]["maks"]
    tsp = _estimasi(monkeypatch, polutan="tsp", par=par)["frames"][0]["maks"]
    assert tsp >= pm10 > 0


def test_estimasi_memuat_kadar_terukur_di_jalur_api(produksi):
    out = peta.peta_prakiraan("tsp", [0], "estimasi", 300.0, 1.0)
    assert out["kadar_terukur"] and out["kadar_terukur"][0]["rata_ug_m3"] == 80.0
    with pytest.raises(ValueError):
        peta.peta_atau_hitung_latar("pm25", [0], "estimasi", 300.0, 1.0, "prakiraan")


def test_endpoint_estimasi(klien, monkeypatch):
    c, _, mod = klien
    monkeypatch.setattr(mod.peta, "peta_prakiraan", lambda *a, **k: {"frames": [], "argumen": list(a)})
    r = c.post("/dispersi/v2/peta", json={"sertakan": "estimasi", "polutan": "tsp"})
    assert r.status_code == 200 and r.json()["argumen"][2] == "estimasi"
