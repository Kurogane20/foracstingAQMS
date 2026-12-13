"""Grid angin prakiraan untuk animasi peta (tanpa jaringan)."""
import math
from datetime import datetime, timezone

import httpx
import pytest

from app.services.dispersi import angin_grid, parameter
from tests.test_dispersi_peta import klien  # noqa: F401  (fixture)


def test_uv_arah_bertiup():
    # angin DARI utara (0°) bertiup ke selatan: v negatif
    u, v = angin_grid.uv(5.0, 0.0)
    assert abs(u) < 1e-9 and v == pytest.approx(-5.0)
    # angin DARI timur laut (45°) bertiup ke barat daya: u, v negatif
    u, v = angin_grid.uv(math.sqrt(2), 45.0)
    assert u == pytest.approx(-1.0) and v == pytest.approx(-1.0)
    # angin DARI barat (270°) bertiup ke timur: u positif
    u, v = angin_grid.uv(3.0, 270.0)
    assert u == pytest.approx(3.0) and abs(v) < 1e-9


def test_batas_menutupi_stasiun_dan_sumber():
    fitur = [{"geometry": {"type": "Polygon", "coordinates": [[[117.0, 2.5], [117.1, 2.5], [117.1, 2.6], [117.0, 2.5]]]}}]
    la0, la1, lo0, lo1 = angin_grid.batas_area(fitur)
    assert lo0 <= 117.0 - angin_grid.TEPI_DEG + 1e-9 and la0 <= 2.5 - angin_grid.TEPI_DEG + 1e-9
    for s in angin_grid.sumber.STASIUN:
        assert la0 < s["lat"] < la1 and lo0 < s["lon"] < lo1
    lats, lons = angin_grid.titik_grid((la0, la1, lo0, lo1))
    assert lats[0] == pytest.approx(la0, abs=1e-4) and lats[-1] >= la1 - 1e-4 and lons[-1] >= lo1 - 1e-4


def _jawaban(n, jam, arah=90.0, kec=4.0):
    return [{"hourly": {"time": jam, "wind_speed_10m": [kec] * len(jam),
                        "wind_direction_10m": [arah] * len(jam)}} for _ in range(n)]


def test_susun_putar_dan_urutan():
    jam = [1000, 4600]
    data = _jawaban(6, jam, arah=90.0)
    data[1]["hourly"]["wind_speed_10m"][1] = None
    h = angin_grid.susun(data, [1.0, 1.05], [2.0, 2.05, 2.1], jam, 90.0, ["a", "b"])
    assert (h["nx"], h["ny"], h["lat0"], h["lon0"]) == (3, 2, 1.0, 2.0)
    f0 = h["frames"][0]
    # 90° + putar 90° = dari selatan → bertiup ke utara
    assert f0["u"][0] == pytest.approx(0.0, abs=0.01) and f0["v"][0] == pytest.approx(4.0)
    assert h["frames"][1]["u"][1] is None and h["frames"][1]["kecepatan_maks"] == 4.0
    with pytest.raises(ValueError):
        angin_grid.susun(data[:5], [1.0, 1.05], [2.0, 2.05, 2.1], jam, 0.0, ["a", "b"])


def _klien_palsu(hitung):
    def tangani(req):
        hitung.append(req.url)
        n = len(req.url.params["latitude"].split(","))
        jam0 = int(datetime(2026, 12, 13, 5, tzinfo=timezone.utc).timestamp())
        return httpx.Response(200, json=_jawaban(n, [jam0 + 3600 * i for i in range(-24, 48)]))
    return httpx.Client(transport=httpx.MockTransport(tangani))


def test_grid_prakiraan_disimpan_per_jam(tmp_path, monkeypatch):
    monkeypatch.setattr(parameter, "DATA_DIR", tmp_path)
    angin_grid._SIMPAN.clear()
    hitung = []
    k = _klien_palsu(hitung)
    t = datetime(2026, 12, 13, 5, 20, tzinfo=timezone.utc)
    h = angin_grid.grid_prakiraan([0, 1, 2], sekarang=t, klien=k)
    assert [f["label"] for f in h["frames"]] == ["Sekarang 13:00 WITA", "H+1 14:00 WITA", "H+2 15:00 WITA"]
    assert len(h["frames"][0]["u"]) == h["nx"] * h["ny"]
    angin_grid.grid_prakiraan([0, 1, 2], sekarang=t.replace(minute=50), klien=k)
    assert len(hitung) == 1
    angin_grid.grid_prakiraan([0, 1, 2], sekarang=t.replace(hour=6), klien=k)
    assert len(hitung) == 2 and len(angin_grid._SIMPAN) == 1


def test_endpoint_angin_grid(klien, monkeypatch):  # noqa: F811
    c, _, router = klien
    monkeypatch.setattr(router.angin_grid, "grid_prakiraan", lambda jam: {"frames": [{"label": str(j)} for j in jam]})
    r = c.get("/dispersi/v2/angin-grid?jam_maks=2")
    assert r.status_code == 200 and len(r.json()["frames"]) == 3
    assert c.get("/dispersi/v2/angin-grid?jam_maks=99").status_code == 422

    def gagal(jam):
        raise httpx.ConnectError("putus")
    monkeypatch.setattr(router.angin_grid, "grid_prakiraan", gagal)
    assert c.get("/dispersi/v2/angin-grid").status_code == 502
