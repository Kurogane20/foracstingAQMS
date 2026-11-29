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
    return {"type": "Feature", "properties": {"id": "pit#0", "jenis": "pit", "nama": "Pit uji"},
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
    semua = peta.peta_prakiraan("pm25", [0], sertakan="semua", hasil=_hasil(status="tidak_teridentifikasi"),
                                fitur=fitur, cuaca=_cuaca(), sekarang=SEKARANG)
    assert semua["frames"] and any("TIDAK teridentifikasi" in w for w in semua["peringatan"])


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
    ilustrasi = peta.peta_prakiraan("pm25", [0], sertakan="semua", hasil=_hasil(layak=False), fitur=fitur,
                                    cuaca=_cuaca(), sekarang=SEKARANG)
    assert ilustrasi["frames"] and any("ilustrasi" in w for w in ilustrasi["peringatan"])


def test_kelayakan_lapor_regional():
    from app.services.dispersi import validasi
    gagal = {"uji_tahan_waktu": {"r2_model": 0.75, "r2_regional_saja": 0.76},
             "uji_tahan_stasiun": {u: {"r2_model": 0.5, "r2_regional_saja": 0.5} for u in "abcd"}}
    lolos = {"uji_tahan_waktu": {"r2_model": 0.80, "r2_regional_saja": 0.70},
             "uji_tahan_stasiun": {u: {"r2_model": 0.6, "r2_regional_saja": 0.5} for u in "abcd"}}
    assert validasi.kelayakan_lapor(gagal, True)["layak"] is False
    assert validasi.kelayakan_lapor(lolos, True)["layak"] is True
