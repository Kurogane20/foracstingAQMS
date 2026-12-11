"""Pemetaan penakar hujan ke segmen berdasarkan koordinat (scripts/dispersi_impor_hujan.py)."""
import importlib.util
from pathlib import Path

import pytest

_p = Path(__file__).resolve().parents[1] / "scripts" / "dispersi_impor_hujan.py"
_spec = importlib.util.spec_from_file_location("dispersi_impor_hujan", _p)
imp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(imp)

STASIUN = [
    {"segmen": 1, "lat": 2.00, "lon": 117.00},
    {"segmen": 1, "lat": 2.02, "lon": 117.02},
    {"segmen": 2, "lat": 2.30, "lon": 117.50},
]
PENAKAR = {
    "dekat1": {"lat": 2.01, "lon": 117.02},     # ±1,1 km dari acuan segmen 1
    "agak1":  {"lat": 2.05, "lon": 117.01},     # ±4,5 km
    "jauh":   {"lat": 2.50, "lon": 117.50},     # ±22 km dari segmen 2
}


def test_acuan_segmen_rata_rata_stasiun():
    acuan = imp.acuan_segmen(STASIUN)
    assert acuan[1] == pytest.approx((2.01, 117.01))
    assert acuan[2] == pytest.approx((2.30, 117.50))


def test_jarak_km_satu_derajat_lintang():
    assert imp.jarak_km(0, 117, 1, 117) == pytest.approx(111.19, abs=0.05)


def test_urutan_terdekat_dan_batas_jarak():
    urutan = imp.urutan_penakar(imp.acuan_segmen(STASIUN), PENAKAR, 10.0)
    assert [n for n, _ in urutan[1]] == ["dekat1", "agak1"]
    assert urutan[2] == []                       # satu-satunya penakar > 10 km → segmen pakai ERA5


def test_hujan_dari_terdekat_lalu_cadangan():
    urutan = imp.urutan_penakar(imp.acuan_segmen(STASIUN), PENAKAR, 10.0)
    per_jam = {("dekat1", 0): 2.0, ("agak1", 0): 9.0,   # jam 0: terdekat ada → dipakai
               ("agak1", 3600): 4.0,                    # jam 1: terdekat kosong → cadangan
               ("jauh", 7200): 5.0}                     # jam 2: hanya penakar jauh → tidak ditulis
    h = imp.hujan_per_segmen(per_jam, urutan)
    assert h[(1, 0)][:2] == (2.0, "dekat1")
    assert h[(1, 3600)][:2] == (4.0, "agak1")
    assert (1, 7200) not in h and not any(s == 2 for s, _ in h)


def test_semua_penakar_punya_koordinat_wajar():
    for nama, p in imp.PENAKAR.items():
        assert 1.7 < p["lat"] < 2.4 and 117.1 < p["lon"] < 117.7, nama
