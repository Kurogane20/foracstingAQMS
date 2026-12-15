"""Koreksi arah sensor angin AQMS: satu angka atau per periode."""
import os
from datetime import datetime, timezone

import pytest

for k in ("SENSOR_DB_NAME", "SENSOR_DB_USER", "SENSOR_DB_PASSWORD", "RESULT_DB_NAME", "RESULT_DB_USER", "RESULT_DB_PASSWORD"):
    os.environ.setdefault(k, "uji")
os.environ.setdefault("INTERNAL_API_KEY", "kunci-uji")

from app.services.dispersi import jalankan, meteo, parameter  # noqa: E402

PERIODE = [{"mulai": "2026-11-24", "derajat": 10}, {"selesai": "2026-11-21", "derajat": -130}]


def _wita(bulan, hari, jam):
    return int(datetime(2026, bulan, hari, jam, tzinfo=timezone.utc).timestamp()) - 8 * 3600


def _data(jam):
    m = {"u10": 2.0, "arah": 5.0, "awan": 0.0, "radiasi": 0.0, "hujan": 0.0, "suhu_k": 300.0, "siang": False}
    return {j: dict(m) for j in jam}, {j: {"angin_u": 1.0, "angin_arah": 150.0} for j in jam}


def test_satu_angka_tetap_berlaku_untuk_semua_jam():
    jam = [_wita(10, 1, 0), _wita(12, 1, 0)]
    out, n = meteo.pakai_angin_aqms(*_data(jam), -30, 10.0)
    assert n == 2 and {out[j]["arah"] for j in jam} == {120.0}


def test_per_periode_tanggal_wita_inklusif_dan_celah_memakai_era5():
    a, b, c, d = _wita(11, 21, 23), _wita(11, 22, 0), _wita(11, 23, 23), _wita(11, 24, 0)
    out, n = meteo.pakai_angin_aqms(*_data([a, b, c, d]), PERIODE, 10.0)
    assert n == 2 and out[a]["arah"] == 20.0 and out[d]["arah"] == 160.0
    assert out[b]["arah"] == out[c]["arah"] == 5.0 and "sumber_angin" not in out[b]


@pytest.mark.parametrize("salah", [
    [{"selesai": "2026-11-22", "derajat": 1}, {"mulai": "2026-11-22", "derajat": 2}],       # bertumpuk
    [{"mulai": "2026-11-22", "selesai": "2026-11-21", "derajat": 1}],                       # terbalik
    [{"mulai": "2026-11-22"}], [{"dari": "2026-11-22", "derajat": 1}], [{"mulai": "22/11/2026", "derajat": 1}], "5", True])
def test_periode_salah_ditolak(salah):
    with pytest.raises(ValueError):
        meteo.urai_koreksi(salah)


def test_terapkan_sumber_angin_per_periode():
    par = parameter.muat_parameter()
    par["angin"].update(sumber="aqms", koreksi_arah_deg={"S": PERIODE})
    jam = [_wita(11, 1, 0), _wita(11, 22, 12)]
    m, o = _data(jam)
    out, ket = jalankan.terapkan_sumber_angin([{"uid": "S"}], {"S": o}, {"S": m}, par)
    assert out["S"][jam[0]]["arah"] == 20.0 and out["S"][jam[1]]["arah"] == 5.0
    assert "1 jam" in ket["S"] and "-130° s.d. 2026-11-21" in ket["S"]


def test_argumen_koreksi_skrip_diagnosis():
    from scripts.dispersi_diagnosis_angin import baca_koreksi
    assert baca_koreksi(["A=5", "S=-130@..2026-11-21", "S=10@2026-11-24.."]) == {
        "A": 5.0, "S": [{"derajat": -130.0, "selesai": "2026-11-21"}, {"derajat": 10.0, "mulai": "2026-11-24"}]}
    with pytest.raises(ValueError):
        baca_koreksi(["S=5", "S=10@2026-11-24.."])


def test_obs_dari_db_mengambil_angin_hanya_bila_sumber_aqms(monkeypatch):
    from datetime import date
    from app import db
    minta = []
    monkeypatch.setattr(db, "get_hourly_pm", lambda uid, a, b, angin=False: minta.append(angin) or {})
    par = parameter.muat_parameter()
    jalankan.obs_dari_db(date(2026, 11, 1), date(2026, 11, 2), par)
    par["angin"]["sumber"] = "aqms"
    jalankan.obs_dari_db(date(2026, 11, 1), date(2026, 11, 2), par)
    n = len(minta) // 2
    assert not any(minta[:n]) and all(minta[n:])
