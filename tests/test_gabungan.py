"""Model TSP gabungan dengan data jam berjalan."""
from datetime import datetime, timedelta
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from app.config import N_FORECAST_HOURS
from app.models import gabungan, pipeline
from app.services import tsp_gabungan
from tests.conftest import FAST_PARAMS, make_hourly

UIDS = ["AQI01B", "AQI02S"]


def _ember(uid: str, days: int = 40) -> pd.DataFrame:
    """Ember 5 menit (5 bacaan) di sekitar deret per jam sintetis."""
    df = make_hourly(days=days, seed=UIDS.index(uid))
    rng = np.random.default_rng(9)
    jam = (df.index - pd.Timestamp(0)) // pd.Timedelta(seconds=1)
    out = pd.DataFrame({"ember": np.repeat(jam.values, 12) + np.tile(np.arange(12) * 300, len(df))})
    out["n_readings"], out["n_pm_rumus"] = 5, 0
    derau = np.exp(rng.normal(0, 0.1, len(out)))
    for c in gabungan.KOLOM:
        out[c] = np.repeat(df[c].values, 12) * (derau if c != "humidity" else 1.0) * 5
        out[f"n_{c}"] = 5
    out["maks"] = out["tsp"] / 5 * 1.2
    return out


@pytest.fixture(autouse=True)
def bersih(monkeypatch):
    monkeypatch.setattr(gabungan, "_cache_model", {})
    monkeypatch.setattr(gabungan, "_cache_data", {})


@pytest.fixture(scope="module")
def data():
    return {u: gabungan.ringkas(u, _ember(u)) for u in UIDS}


@pytest.fixture
def bundel(models_dir, data):
    return gabungan.latih(UIDS, data=data, params=FAST_PARAMS)


def _sekarang(data, menit=55):
    """Jam terakhir pada data diperlakukan sebagai jam berjalan."""
    return data["AQI01B"]["jam"].index[-1] + pd.Timedelta(minutes=menit)


def test_bawaan_mati(monkeypatch):
    monkeypatch.delenv("TSP_GABUNGAN", raising=False)
    assert not gabungan.gabungan_aktif()


def test_jam_berjalan_hanya_memakai_menit_0_sampai_49():
    e = _ember("AQI01B", days=20)
    ubah = e.copy()
    ubah.loc[ubah["ember"] % 3600 >= 50 * 60, ["tsp", "maks"]] *= 10
    a, b = gabungan.ringkas("AQI01B", e), gabungan.ringkas("AQI01B", ubah)
    for k in ("jalan", "awal", "akhir", "dalam"):
        pd.testing.assert_frame_equal(a[k], b[k])
    assert not np.allclose(a["jam"]["tsp"], b["jam"]["tsp"])


def test_bacaan_kurang_tidak_menjadi_jangkar():
    e = _ember("AQI01B", days=20)
    jam = e["ember"].iloc[-1] // 3600 * 3600
    e = e[(e["ember"] < jam) | (e["ember"] >= jam + 35 * 60)]      # 15 bacaan di menit 35–49
    assert np.isnan(gabungan.ringkas("AQI01B", e)["jalan"]["tsp"].iloc[-1])


def test_fitur_tidak_melihat_masa_depan():
    """Semua bacaan sesudah menit 49 jam berjalan tidak boleh mengubah fitur."""
    ember = {u: _ember(u, days=20) for u in UIDS}
    asal = gabungan.ringkas("AQI01B", ember["AQI01B"])["jam"].index[400]
    batas = int((asal + pd.Timedelta(hours=1, minutes=50)).timestamp())

    def fitur(kali):
        d = {}
        for u, e in ember.items():
            e = e.copy()
            e.loc[e["ember"] >= batas, ["tsp", "pm_10", "pm_25", "maks"]] *= kali
            d[u] = gabungan.ringkas(u, e)
        return gabungan.susun_baris(d, ["AQI01B"], origins=pd.DatetimeIndex([asal]))

    (xa, ma), (xb, mb) = fitur(1.0), fitur(7.0)
    pd.testing.assert_frame_equal(xa, xb)
    assert np.allclose(ma["anchor"], mb["anchor"])
    assert not np.allclose(ma["z_true"], mb["z_true"])


def test_jangkar_dan_selisih_berpangkal_pada_jam_berjalan(data):
    _, m = gabungan.susun_baris(data, ["AQI01B"])
    jb = data["AQI01B"]["jalan"]["tsp"].reindex(m["t"] + pd.Timedelta(hours=1)).values
    assert np.allclose(m["anchor"], jb)
    ada = m["delta"].notna()
    assert np.allclose((m["anchor"] + m["delta"])[ada], m["z_true"][ada])


def test_periode_dikecualikan_ikut_dikosongkan():
    jam = int(pd.Timestamp("2026-12-07", tz="UTC").timestamp())
    e = pd.DataFrame({"ember": jam + np.arange(12) * 300, "n_readings": 5, "n_pm_rumus": 0, "maks": 2000.0,
                      **{c: 5 * 50.0 for c in gabungan.KOLOM}, **{f"n_{c}": 5 for c in gabungan.KOLOM}})
    r = gabungan.ringkas("AQI05S", e)
    assert r["jalan"]["tsp"].isna().all() and r["jam"]["tsp"].isna().all() and r["dalam"]["maks"].isna().all()
    assert r["jalan"]["pm_10"].notna().all()


def test_prakiraan_enam_langkah_pita_terurut(bundel, data):
    now = _sekarang(data)
    with patch.object(gabungan, "muat_ringkas", return_value=data) as baca:
        for uid in UIDS:
            baris = gabungan.prakirakan(uid, now.floor("h") - pd.Timedelta(hours=1), now)
            assert len(baris) == N_FORECAST_HOURS
            assert all(0 <= lo <= p <= hi for p, lo, hi in baris)
        assert baca.call_count == 1                     # sekali baca untuk seluruh siklus
    jb = np.expm1(data["AQI02S"]["jalan"]["tsp"].iloc[-1])
    assert 0.6 * jb < baris[0][0] < 1.6 * jb


def test_stasiun_tanpa_kelembapan_tetap_diprakirakan(bundel, data):
    tanpa = {u: {k: (v.assign(humidity=np.nan) if "humidity" in v else v) for k, v in r.items()}
             for u, r in data.items()}
    now = _sekarang(data)
    with patch.object(gabungan, "muat_ringkas", return_value=tanpa):
        baris = gabungan.prakirakan("AQI01B", now.floor("h") - pd.Timedelta(hours=1), now)
    assert len(baris) == N_FORECAST_HOURS


def test_none_bila_belum_menit_50_jam_lain_atau_uid_tak_dikenal(bundel, data):
    now = _sekarang(data)
    last = now.floor("h") - pd.Timedelta(hours=1)
    with patch.object(gabungan, "muat_ringkas", return_value=data):
        assert gabungan.prakirakan("AQI01B", last, _sekarang(data, 49)) is None
        assert gabungan.prakirakan("AQI01B", last - pd.Timedelta(hours=1), now) is None
        assert gabungan.prakirakan("AQI99X", last, now) is None


def test_none_bila_bacaan_jam_berjalan_tidak_ada(bundel, data):
    now = _sekarang(data) + pd.Timedelta(hours=1)       # jam berjalan tanpa satu pun bacaan
    with patch.object(gabungan, "muat_ringkas", return_value=data):
        assert gabungan.prakirakan("AQI01B", now.floor("h") - pd.Timedelta(hours=1), now) is None


def test_pembacaan_sebagian_gagal_tidak_disimpan(bundel, data):
    sebagian = {"AQI01B": data["AQI01B"]}
    jam = _sekarang(data).floor("h")
    with patch.object(gabungan, "muat_ringkas", return_value=sebagian) as baca:
        gabungan._data_siklus(UIDS, jam)
        gabungan._data_siklus(UIDS, jam)
    assert baca.call_count == 2


def test_laporan_memuat_tiap_stasiun(bundel, models_dir):
    import json
    r = json.loads((models_dir / "_tsp_gabungan" / "backtest.json").read_text())
    assert set(r["stasiun"]) == set(UIDS) and r["semua"]["overall"]["n"] > 0


def _titik():
    return ({"tsp": [1.0] * 6, "pm_10": [2.0] * 6}, {"tsp": [0.0] * 6}, {"tsp": [3.0] * 6})


def test_pipeline_mengganti_tsp_saja():
    p, lo, hi = _titik()
    with patch.object(gabungan, "prakirakan", return_value=[(10.0, 5.0, 20.0)] * 6):
        pipeline._pakai_gabungan("AQI01B", pd.Timestamp("2026-01-01"), p, lo, hi)
    assert (p["tsp"], lo["tsp"], hi["tsp"]) == ([10.0] * 6, [5.0] * 6, [20.0] * 6)
    assert p["pm_10"] == [2.0] * 6


@pytest.mark.parametrize("perilaku", [{"return_value": None}, {"side_effect": RuntimeError("db putus")}])
def test_pipeline_kembali_ke_model_lama(perilaku):
    p, lo, hi = _titik()
    with patch.object(gabungan, "prakirakan", **perilaku):
        pipeline._pakai_gabungan("AQI01B", pd.Timestamp("2026-01-01"), p, lo, hi)
    assert p["tsp"] == [1.0] * 6


def test_latih_ulang_tiap_tujuh_hari_dan_gagal_tidak_merusak():
    t = datetime(2026, 12, 16)
    with patch.object(gabungan, "muat_model", return_value={"dilatih": t - timedelta(days=6)}), \
         patch.object(gabungan, "latih") as latih:
        assert not tsp_gabungan.latih_bila_perlu(UIDS, t)
        latih.assert_not_called()
    with patch.object(gabungan, "muat_model", return_value={"dilatih": t - timedelta(days=7)}), \
         patch.object(gabungan, "latih", side_effect=ValueError("kurang")):
        assert not tsp_gabungan.latih_bila_perlu(UIDS, t)
