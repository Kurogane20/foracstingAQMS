"""Grid kualitas udara regional CAMS untuk peta indeks (tanpa jaringan)."""
from datetime import datetime, timezone

import httpx
import pytest

from app.services.dispersi import kualitas_udara_grid as kg, parameter
from tests.test_dispersi_peta import klien  # noqa: F401  (fixture)

JAM0 = int(datetime(2026, 12, 14, 2, tzinfo=timezone.utc).timestamp())


def test_rata_24_butuh_cukup_jam():
    seri = {JAM0 - 3600 * h: 10.0 + h for h in range(24)}
    assert kg.rata_24(seri, JAM0) == pytest.approx(21.5)
    kurang = {JAM0 - 3600 * h: 5.0 for h in range(17)}
    assert kg.rata_24(kurang, JAM0) is None
    seri[JAM0 - 3600] = None
    assert kg.rata_24(seri, JAM0) is not None


def _jawaban(n, nilai=8.0):
    jam = [JAM0 + 3600 * i for i in range(-24, 48)]
    return [{"hourly": {"time": jam, "pm10": [nilai * 1.3] * len(jam), "pm2_5": [nilai] * len(jam)}} for _ in range(n)]


def test_susun_dan_simpanan(tmp_path, monkeypatch):
    monkeypatch.setattr(parameter, "DATA_DIR", tmp_path)
    kg._SIMPAN.clear()
    hitung = []

    def tangani(req):
        hitung.append(req.url)
        assert req.url.params["domains"] == "cams_global" and req.url.params["hourly"] == "pm10,pm2_5"
        return httpx.Response(200, json=_jawaban(len(req.url.params["latitude"].split(","))))
    k = httpx.Client(transport=httpx.MockTransport(tangani))
    t = datetime(2026, 12, 14, 2, 30, tzinfo=timezone.utc)
    h = kg.grid_prakiraan([0, 1], sekarang=t, klien=k)
    assert [f["label"] for f in h["frames"]] == ["Sekarang 10:00 WITA", "H+1 11:00 WITA"]
    f = h["frames"][0]
    assert len(f["pm25_24j"]) == h["nx"] * h["ny"] and f["pm25_24j"][0] == 8.0 and f["pm10"][0] == pytest.approx(10.4)
    kg.grid_prakiraan([0, 1], sekarang=t.replace(minute=55), klien=k)
    assert len(hitung) == 1
    with pytest.raises(ValueError):
        kg.susun(_jawaban(3), [1.0, 1.4], [2.0, 2.4], [JAM0], ["a"])


def test_endpoint(klien, monkeypatch):  # noqa: F811
    c, _, router = klien
    monkeypatch.setattr(router.kualitas_udara_grid, "grid_prakiraan", lambda jam: {"frames": [{"label": str(j)} for j in jam]})
    assert len(c.get("/dispersi/v2/kualitas-udara-grid?jam_maks=3").json()["frames"]) == 4
    assert c.get("/dispersi/v2/kualitas-udara-grid?jam_maks=48").status_code == 422

    def gagal(jam):
        raise httpx.ConnectError("putus")
    monkeypatch.setattr(router.kualitas_udara_grid, "grid_prakiraan", gagal)
    assert c.get("/dispersi/v2/kualitas-udara-grid").status_code == 502
