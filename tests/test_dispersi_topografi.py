"""Pembaca kontur DXF, kedalaman pit, dan lapisan tampilan /dispersi/v2/sumber dan /kontur."""
import io
import json
import os
import zipfile

import numpy as np
import pytest
from scipy.spatial import cKDTree

for k in ("SENSOR_DB_NAME", "SENSOR_DB_USER", "SENSOR_DB_PASSWORD",
          "RESULT_DB_NAME", "RESULT_DB_USER", "RESULT_DB_PASSWORD"):
    os.environ.setdefault(k, "uji")
os.environ.setdefault("INTERNAL_API_KEY", "kunci-uji")

from app.services.dispersi import jalankan, lapisan, parameter, topografi  # noqa: E402


def _dxf(*entitas: list[tuple[int, object]], blok: list[tuple[int, object]] = ()) -> str:
    """DXF ASCII minimal: BLOCKS (diabaikan) lalu ENTITIES."""
    baris = [(0, "SECTION"), (2, "HEADER"), (9, "$INSUNITS"), (70, 6), (0, "ENDSEC"),
             (0, "SECTION"), (2, "BLOCKS"), *blok, (0, "ENDSEC"), (0, "SECTION"), (2, "ENTITIES")]
    for e in entitas:
        baris += e
    baris += [(0, "ENDSEC"), (0, "EOF")]
    return "".join(f"  {k}\r\n{v}\r\n" for k, v in baris)


LWPOLY = [(0, "LWPOLYLINE"), (8, "CNT"), (90, 3), (70, 1), (38, -25.0),
          (10, 0.0), (20, 0.0), (10, 10.0), (20, 0.0), (10, 10.0), (20, 10.0)]
LINE = [(0, "LINE"), (8, "CNT"), (10, 1.0), (20, 2.0), (30, 5.0), (11, 3.0), (21, 4.0), (31, 5.0)]
POLY3D = [(0, "POLYLINE"), (8, "CNT"), (66, 1), (10, 0.0), (20, 0.0), (30, 0.0), (70, 8),
          (0, "VERTEX"), (8, "CNT"), (10, 100.0), (20, 200.0), (30, 40.0), (70, 32),
          (0, "VERTEX"), (8, "CNT"), (10, 110.0), (20, 200.0), (30, 40.0), (70, 32),
          (0, "SEQEND"), (8, "CNT")]


def test_baca_dxf_lwpolyline_line_polyline3d_dan_abaikan_blocks():
    teks = _dxf(LWPOLY, LINE, POLY3D, blok=[(0, "BLOCK"), (2, "B"), (0, "LINE"), (10, 9.0), (20, 9.0), (11, 9.0), (21, 9.0)])
    g = topografi.baca_dxf(io.StringIO(teks))

    assert len(g) == 3
    xy, z = g[0]
    assert xy.tolist() == [[0, 0], [10, 0], [10, 10], [0, 0]] and set(z) == {-25.0}   # tertutup (70 & 1)
    assert g[1][0].tolist() == [[1, 2], [3, 4]] and g[1][1].tolist() == [5, 5]
    assert g[2][0].tolist() == [[100, 200], [110, 200]] and g[2][1].tolist() == [40, 40]  # z per vertex (3D)


def test_baca_berkas_zip(tmp_path):
    p = tmp_path / "k.zip"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("a/k.dxf", _dxf(LWPOLY))
        zf.writestr("baca.txt", "bukan dxf")
    assert len(topografi.baca_berkas(p)) == 1


def test_sederhanakan():
    lurus = np.column_stack([np.arange(11.0), np.zeros(11)])
    assert topografi.sederhanakan(lurus, 1.0).tolist() == [[0, 0], [10, 0]]
    zigzag = np.array([[0, 0], [5, 5], [10, 0]], float)
    assert len(topografi.sederhanakan(zigzag, 1.0)) == 3


def _corong():
    """Pit kerucut: elevasi 50 m di r ≥ 500 m, turun linear ke 0 m di pusat; kontur tiap 5 m."""
    titik, z = [], []
    for lv in range(0, 55, 5):
        r = max(lv / 50 * 500, 5.0)
        t = np.linspace(0, 2 * np.pi, 120)
        titik.append(np.column_stack([r * np.cos(t), r * np.sin(t)]))
        z.append(np.full(120, float(lv)))
    for r in (600.0, 700.0):
        t = np.linspace(0, 2 * np.pi, 200)
        titik.append(np.column_stack([r * np.cos(t), r * np.sin(t)]))
        z.append(np.full(200, 50.0))
    return np.vstack(titik), np.concatenate(z)


def test_kedalaman_pit_kerucut():
    xy, z = _corong()
    t = np.linspace(0, 2 * np.pi, 64)
    cincin = np.column_stack([500 * np.cos(t), 500 * np.sin(t)])
    h = topografi.kedalaman_pit([[cincin]], cKDTree(xy), z, sel_m=20.0, radius_m=60.0)

    assert h["cakupan"] == 1.0
    assert h["bibir_m"] == pytest.approx(50.0, abs=1.0)
    assert h["dasar_m"] <= 5.0          # persentil 2: kontur 0 m hanya lingkaran kecil di pusat
    assert 44.0 <= h["kedalaman_m"] <= 50.0
    assert h["kedalaman_m"] == pytest.approx(h["bibir_m"] - h["dasar_m"], abs=0.11)
    # kerucut: volume = 1/3 · luas · tinggi → kedalaman efektif ≈ 50/3
    assert h["kedalaman_efektif_m"] == pytest.approx(50 / 3, abs=3.0)


def test_kedalaman_pit_tanpa_kontur():
    xy, z = _corong()
    cincin = np.array([[5000, 5000], [5400, 5000], [5400, 5400], [5000, 5400], [5000, 5000]], float)
    h = topografi.kedalaman_pit([[cincin]], cKDTree(xy), z)
    assert h["cakupan"] == 0 and "dasar_m" not in h


def test_kontur_tampil_hanya_kelipatan_interval_dan_garis_panjang():
    panjang = np.column_stack([np.linspace(0, 500, 50), np.zeros(50)])
    garis = [(panjang, np.full(50, 25.0)), (panjang, np.full(50, 30.0)), (panjang[:5], np.full(5, 50.0)),
             (panjang, np.full(50, 50.0)), (panjang, np.linspace(0, 10, 50))]
    out = topografi.kontur_tampil(garis, lambda x, y: (x / 1000, y / 1000), interval_m=25.0)

    assert [f["properties"]["z"] for f in out["features"]] == [25.0, 50.0]
    assert out["features"][0]["geometry"]["coordinates"][0] == [[0.0, 0.0], [0.5, 0.0]]


# ── Lapisan dan endpoint ────────────────────────────────────────────────────

def _sumber():
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"id": "pit#0", "jenis": "pit", "nama": "Pit A", "site": "Uji",
                                           "atribut": {"luas_ha": 12.345}},
         "geometry": {"type": "Polygon", "coordinates": [[[117.45, 2.15], [117.451, 2.15], [117.451, 2.151],
                                                          [117.45, 2.151], [117.45, 2.15]]]}},
        {"type": "Feature", "properties": {"id": "jalan#0", "jenis": "jalan_angkut"},
         "geometry": {"type": "LineString", "coordinates": [[117.40, 2.10], [117.401, 2.10000001], [117.402, 2.10]]}},
    ]}


def _hasil():
    return {"dibuat": "2026-11-30T00:00:00+00:00", "periode": {"mulai": "2026-08-04", "selesai": "2026-11-03"},
            "kelompok": [{"kunci": "segmen1:pit", "wilayah": "Segmen 1 (Uji)", "jenis": "pit", "fitur": ["Pit A"]}],
            "polutan": {"tsp": {"emisi": [{"kelompok": "segmen1:pit", "q_g_s": 9.9, "status": "tidak_teridentifikasi",
                                           "alasan": ["Q = 0 (batas bawah)"]}],
                                "kelayakan_lapor": {"layak": False}}}}


@pytest.fixture
def klien(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.routers import dispersi_v2

    monkeypatch.setattr(parameter, "DATA_DIR", tmp_path)
    app = FastAPI()
    app.include_router(dispersi_v2.router)
    return TestClient(app, headers={"X-API-Key": "kunci-uji"}), tmp_path


def test_endpoint_sumber_dengan_kelompok_status_dan_topografi(klien):
    c, d = klien
    assert c.get("/dispersi/v2/sumber").status_code == 404
    (d / "sumber.geojson").write_text(json.dumps(_sumber()))
    r = c.get("/dispersi/v2/sumber").json()
    assert r["inversi"] is None and r["features"][0]["properties"]["kelompok"] is None

    jalankan.simpan(_hasil(), d / "hasil_inversi.json")
    (d / "topografi_pit.json").write_text(json.dumps({"sumber": "uji", "pit": {"pit#0": {"kedalaman_m": 40.0}}}))
    r = c.get("/dispersi/v2/sumber").json()
    pit, jalan = (f["properties"] for f in r["features"])
    assert pit["kelompok"] == "segmen1:pit" and pit["wilayah"] == "Segmen 1 (Uji)" and pit["luas_ha"] == 12.3
    assert pit["status"] == {"tsp": {"status": "tidak_teridentifikasi", "alasan": ["Q = 0 (batas bawah)"]}}
    assert "q_g_s" not in json.dumps(r)                        # laju emisi tidak ikut
    assert pit["topografi"] == {"kedalaman_m": 40.0} and r["topografi"] == {"sumber": "uji"}
    assert jalan["kelompok"] is None and jalan["status"] is None
    assert len(r["features"][1]["geometry"]["coordinates"]) == 2     # titik tengah segaris dibuang
    assert r["inversi"]["layak_lapor"] == {"tsp": False} and r["kontur_tersedia"] is False


def test_endpoint_kontur(klien):
    c, d = klien
    assert c.get("/dispersi/v2/kontur").status_code == 404
    (d / "kontur_tampil.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [], "interval_m": 25}))
    assert c.get("/dispersi/v2/kontur").json()["interval_m"] == 25
    assert c.get("/dispersi/v2/sumber").status_code == 404     # sumber belum ada


def test_simpanan_lapisan_diperbarui_saat_berkas_berubah(klien):
    c, d = klien
    (d / "sumber.geojson").write_text(json.dumps(_sumber()))
    a = lapisan.peta_sumber()
    assert lapisan.peta_sumber() is a
    (d / "topografi_pit.json").write_text(json.dumps({"pit": {"pit#0": {"kedalaman_m": 1.0}}}))
    assert lapisan.peta_sumber()["features"][0]["properties"]["topografi"] == {"kedalaman_m": 1.0}
