"""Model peluang TSP mode bayangan."""
import importlib.util
import os
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from app.models import peluang
from app.services import peluang_bayangan
from tests.conftest import make_hourly

CEPAT = {"n_estimators": 30, "learning_rate": 0.2, "n_jobs": 1}
SEKARANG = datetime(2026, 2, 10, 0, 55)


def _data(uid: str) -> pd.DataFrame:
    df = make_hourly(seed={"AQI01B": 0, "AQI02S": 1}.get(uid, 2))
    df["tsp"] *= 2.5                                     # cukup banyak jam di atas 230
    return df


@pytest.fixture
def bundel(models_dir):
    return peluang.latih(["AQI01B", "AQI02S"], muat=_data, params=CEPAT)


def test_label_hanya_untuk_jam_terukur():
    df = _data("AQI01B")
    df.iloc[200:210, df.columns.get_loc("tsp")] = np.nan
    X, meta = peluang.susun_baris(df)
    assert meta.loc[meta["z_true"].isna(), "y"].isna().all()
    ada = meta["z_true"].notna()
    assert ((np.expm1(meta["z_true"][ada]) > peluang.AMBANG) == (meta["y"][ada] == 1)).all()
    assert np.allclose(X["jarak"], np.log1p(peluang.AMBANG) - meta["anchor"])


def test_fitur_tidak_melihat_masa_depan():
    df = _data("AQI01B")
    asal = df.index[600]
    lain = df.copy()
    lain.loc[lain.index > asal] = 999.0
    a, _ = peluang.susun_baris(df, origins=pd.DatetimeIndex([asal]))
    b, _ = peluang.susun_baris(lain, origins=pd.DatetimeIndex([asal]))
    pd.testing.assert_frame_equal(a, b)


def test_latih_simpan_muat_dan_prakirakan(bundel):
    m = peluang.muat_model()
    assert m["uids"] == ["AQI01B", "AQI02S"] and m["kejadian"] > 50
    baris = peluang.prakirakan(m, "AQI01B", muat=_data)
    assert [r["step"] for r in baris] == [1, 2, 3, 4, 5, 6]
    assert all(0.0 <= r["probability"] <= 1.0 for r in baris)
    akhir = _data("AQI01B").index[-1]
    assert baris[0]["target_time"] == (akhir + pd.Timedelta(hours=1)).to_pydatetime()
    assert baris[0]["anchor_value"] == pytest.approx(_data("AQI01B")["tsp"].iloc[-1])


def test_model_membedakan_jam_tinggi_dan_rendah(bundel):
    df = _data("AQI01B")
    X, meta = peluang.susun_baris(df)
    X = X.astype("float32")
    X["uid"] = pd.Categorical(["AQI01B"] * len(X), categories=bundel["uids"])
    p = bundel["model"].predict_proba(X[bundel["fitur"]])[:, 1]
    assert p[(meta["y"] == 1).values].mean() > p[(meta["y"] == 0).values].mean() + 0.2


def test_prakirakan_kosong_bila_tak_dikenal_atau_basi(bundel):
    assert peluang.prakirakan(bundel, "AQI99X", muat=_data) == []

    def basi(uid):
        df = _data(uid)
        df.iloc[-6:] = np.nan
        return df
    assert peluang.prakirakan(bundel, "AQI01B", muat=basi) == []


def test_stasiun_kurang_data_dilewati_dan_kejadian_minim_ditolak(models_dir):
    b = peluang.latih(["AQI01B", "AQI07B"], params=CEPAT,
                      muat=lambda u: _data(u) if u == "AQI01B" else _data(u).iloc[:100])
    assert b["uids"] == ["AQI01B"]
    with pytest.raises(ValueError, match="terlalu sedikit"):
        peluang.latih(["AQI01B"], params=CEPAT, muat=lambda u: make_hourly().assign(tsp=50.0))


def test_perlu_latih(bundel):
    t = bundel["dilatih"]
    assert peluang.perlu_latih(None, t)
    assert not peluang.perlu_latih(bundel, t + timedelta(days=6))
    assert peluang.perlu_latih(bundel, t + timedelta(days=7))


@pytest.mark.parametrize("nilai,harap", [(None, False), ("0", False), ("", False), ("1", True), ("on", True)])
def test_bawaan_mati(monkeypatch, nilai, harap):
    monkeypatch.delenv("PELUANG_BAYANGAN", raising=False)
    if nilai is not None:
        monkeypatch.setenv("PELUANG_BAYANGAN", nilai)
    assert peluang.bayangan_aktif() is harap


def test_siklus_galat_satu_stasiun_tidak_menghentikan_yang_lain():
    b = {"dilatih": SEKARANG, "uids": ["A", "B", "C"]}

    def prakirakan(_, uid):
        if uid == "A":
            raise RuntimeError("boom")
        return [] if uid == "B" else [{"step": 1}]
    with patch.object(peluang, "muat_model", return_value=b), \
         patch.object(peluang, "prakirakan", side_effect=prakirakan), \
         patch.object(peluang_bayangan, "save_exceedance_shadow") as simpan:
        assert peluang_bayangan.jalankan(["A", "B", "C"], SEKARANG) == 1
    simpan.assert_called_once()
    assert simpan.call_args[0][0] == "C"


def test_siklus_memakai_model_lama_bila_latih_ulang_gagal():
    lama = {"dilatih": SEKARANG - timedelta(days=30), "uids": ["A"]}
    for model, harap in ((lama, 1), (None, 0)):
        with patch.object(peluang, "muat_model", return_value=model), \
             patch.object(peluang, "latih", side_effect=ValueError("x")), \
             patch.object(peluang, "prakirakan", return_value=[{"step": 1}]), \
             patch.object(peluang_bayangan, "save_exceedance_shadow"):
            assert peluang_bayangan.jalankan(["A"], SEKARANG) == harap


def test_save_exceedance_shadow():
    from app.db import save_exceedance_shadow
    conn = MagicMock()
    with patch("app.db.mysql.connector.connect", return_value=conn):
        save_exceedance_shadow("AQI01B", "tsp", 230.0, SEKARANG, SEKARANG,
                               [{"target_time": SEKARANG, "step": 1, "probability": 0.4, "anchor_value": 180.0}])
    sql, baris = conn.cursor.return_value.executemany.call_args[0]
    assert "exceedance_shadow" in sql and sql.count("%s") == len(baris[0])
    conn.commit.assert_called_once()
    conn.close.assert_called_once()


def test_ringkasan_evaluasi():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "evaluasi_bayangan.py")
    spec = importlib.util.spec_from_file_location("evaluasi_bayangan", path)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    d = pd.DataFrame({"probability": [0.6, 0.6, 0.05, 0.05], "anchor_value": [100.0, 300.0, 300.0, 100.0],
                      "threshold": 230.0, "aktual": [250.0, 260.0, 100.0, 100.0], "titik": [200.0, 240.0, 100.0, 100.0]})
    r = ev.ringkas(d)
    assert r.loc["peluang > 0.5", ["tertangkap", "palsu", "csi"]].tolist() == [1.0, 0.0, 1.0]
    assert r.loc["model titik > ambang", "tertangkap"] == 0.5
    assert r.loc["nilai terakhir > ambang", ["tertangkap", "palsu"]].tolist() == [0.5, 0.5]
