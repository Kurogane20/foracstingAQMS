"""Model TSP gabungan semua stasiun yang memakai data JAM BERJALAN.

Prakiraan terbit pada menit :55, tetapi model per stasiun berangkat dari jam penuh
terakhir dan membuang ±55 menit bacaan terbaru (preprocessor.drop_incomplete_hour).
Model ini memakai bacaan menit 0–49 jam berjalan itu (5 menit sisanya jeda kirim):

  * jangkarnya rata-rata bacaan yang sudah masuk, bukan jam penuh terakhir;
  * fiturnya ditambah tren di dalam jam dan keadaan stasiun lain pada saat yang sama;
  * satu model untuk semua stasiun, uid sebagai fitur kategori.

Langkah 1 adalah jam berjalan itu sendiri. Galatnya kecil karena sebagian besar jam
itu sudah terukur, BUKAN karena kemampuan meramal: pembanding "persistence" pada laporan
model ini memakai rata-rata yang sama, dan di langkah 1 sulit dikalahkan.

Hanya TSP yang diganti. Bila saklar mati, modelnya belum ada, uid tidak dikenal, atau
bacaan jam berjalan kurang, prakiraan TSP tetap dari model per stasiun.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timedelta, timezone

import joblib
import mysql.connector
import numpy as np
import pandas as pd

from app.config import (
    BACKTEST_FOLD_HOURS, FEATURE_SCHEMA_VERSION, MODELS_DIR, N_FORECAST_HOURS,
    PHYSICAL_LIMITS, PREDICT_HISTORY_HOURS, PRIMARY_PARAM, SENSOR_DB_CONFIG, TRAIN_HISTORY_HOURS,
)
from app.models.backtest import MIN_TRAIN_ROWS, fit_calibration, plan_folds, score_target
from app.models.calibration import calibrated_deltas
from app.models.features import build_rows, from_model_space, to_model_space
from app.models.forecaster import fit_models, predict_deltas
from app.models.preprocessor import (
    COUNT_COL, MIN_READINGS_PER_HOUR, PM_RUMUS_COL, SQL_N_PM_RUMUS, SQL_TERUKUR,
    buang_bukan_ukuran, to_hourly_frame,
)

logger = logging.getLogger(__name__)

PARAM = PRIMARY_PARAM
KOLOM = ["tsp", "pm_10", "pm_25", "humidity"]
VERSI = 1
LATIH_ULANG_HARI = 7
MIN_JAM_STASIUN = 24 * 14
LIPATAN = 5

MENIT_BATAS = 50        # bacaan menit 0–49 jam berjalan yang dipakai
MIN_BACAAN = 25         # dari ±50; kurang dari ini dianggap telat kirim
MIN_BACAAN_UJUNG = 5    # untuk potongan 15 menit pertama/terakhir
# Kalibrasi per stasiun baru dipakai bila prakiraan luar-sampelnya minimal 14 hari.
MIN_KALIBRASI = 24 * 14 * N_FORECAST_HOURS

PARAMS = dict(n_estimators=700, num_leaves=63, min_child_samples=100, learning_rate=0.05)


def gabungan_aktif() -> bool:
    """TSP_GABUNGAN=1 menyalakan; bawaan mati."""
    return os.getenv("TSP_GABUNGAN", "0").strip().lower() in ("1", "true", "on", "yes")


# ── Data ─────────────────────────────────────────────────────────────────────

def ambil_ember(uid: str, hours: int) -> pd.DataFrame:
    """Jumlah dan banyaknya bacaan per 5 menit, hanya hasil ukur (SQL_TERUKUR)."""
    awal = (int(time.time()) // 3600 - hours) * 3600
    kolom = ", ".join(f"SUM(`{c}`) AS `{c}`, COUNT(`{c}`) AS `n_{c}`" for c in KOLOM)
    conn = mysql.connector.connect(**SENSOR_DB_CONFIG)
    try:
        cursor = conn.cursor()
        cursor.execute(
            f"""
            SELECT FLOOR(datetime_unix / 300) * 300 AS ember, COUNT(*) AS {COUNT_COL},
                   {SQL_N_PM_RUMUS} AS {PM_RUMUS_COL}, MAX(tsp) AS maks, {kolom}
            FROM t_loggers
            WHERE uid = %s AND datetime_unix >= %s AND deleted_at IS NULL AND {SQL_TERUKUR}
            GROUP BY ember ORDER BY ember
            """, (uid, awal))
        df = pd.DataFrame(cursor.fetchall(), columns=[d[0] for d in cursor.description])
    finally:
        conn.close()
    return df.apply(pd.to_numeric, errors="coerce")


def _rata(uid: str, ember: pd.DataFrame, minimal: int) -> pd.DataFrame:
    """Ember → rata-rata per jam di ruang model, tersaring seperti data latih."""
    g = ember.groupby("hour_start").sum()
    out = pd.DataFrame({c: g[c] / g[f"n_{c}"].where(g[f"n_{c}"] > 0) for c in KOLOM})
    out[COUNT_COL], out[PM_RUMUS_COL] = g[COUNT_COL], g[PM_RUMUS_COL]
    out = buang_bukan_ukuran(uid, out.reset_index())
    out = to_hourly_frame(out)
    nilai = out.reindex(columns=KOLOM)
    nilai[~(out[COUNT_COL] >= minimal)] = np.nan
    for c in KOLOM:
        lo, hi, _ = PHYSICAL_LIMITS[c]
        nilai[c] = nilai[c].where(nilai[c].between(lo, hi))
    return to_model_space(nilai)


def ringkas(uid: str, ember: pd.DataFrame) -> dict[str, pd.DataFrame] | None:
    """Deret per jam: "jam" (penuh), "jalan" (menit 0–49), "awal"/"akhir" (15 menit
    pertama/terakhir dari menit 0–49), dan "dalam" (sebaran di dalam menit 0–49)."""
    if ember.empty:
        return None
    e = ember.copy()
    e["hour_start"] = (e["ember"] // 3600 * 3600).astype("int64")
    menit = (e.pop("ember") - e["hour_start"]) // 60
    maks = np.log1p(e.pop("maks"))
    jalan = menit < MENIT_BATAS
    r = {
        "jam": _rata(uid, e, MIN_READINGS_PER_HOUR),
        "jalan": _rata(uid, e[jalan], MIN_BACAAN),
        "awal": _rata(uid, e[menit < 15], MIN_BACAAN_UJUNG),
        "akhir": _rata(uid, e[jalan & (menit >= MENIT_BATAS - 15)], MIN_BACAAN_UJUNG),
    }
    log5 = np.log1p(e["tsp"] / e[COUNT_COL])
    dalam = pd.DataFrame({"sd": log5[jalan].groupby(e["hour_start"][jalan]).std(),
                          "maks": maks[jalan].groupby(e["hour_start"][jalan]).max()})
    dalam.index = pd.to_datetime(dalam.index, unit="s")
    idx = r["jam"].index
    for k in ("jalan", "awal", "akhir"):
        r[k] = r[k].reindex(idx)
    r["dalam"] = dalam.reindex(idx).where(r["jalan"][PARAM].notna())
    return r


def muat_ringkas(uids: list[str], hours: int) -> dict[str, dict]:
    """Ringkasan semua stasiun; stasiun yang gagal dibaca dilewati."""
    hasil = {}
    for uid in uids:
        try:
            r = ringkas(uid, ambil_ember(uid, hours))
            if r is not None:
                hasil[uid] = r
        except Exception as e:
            logger.error(f"[gabungan] data {uid} gagal dibaca: {e}")
    return hasil


# ── Fitur ────────────────────────────────────────────────────────────────────

def _simpangan(data: dict[str, dict]) -> pd.DataFrame:
    """Simpangan TSP jam berjalan tiap stasiun dari median 7 harinya sendiri."""
    n = pd.DataFrame({u: r["jalan"][PARAM] for u, r in data.items()})
    return (n - n.rolling(168, min_periods=48).median()) if len(n) else n


def susun_baris(data: dict[str, dict], uids: list[str],
                origins: pd.DatetimeIndex | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(X, meta) untuk `uids`. Jam asal t = jam penuh terakhir; jam berjalan = t + 1.

    meta["anchor"] dan meta["delta"] berpangkal pada rata-rata jam berjalan. Baris tanpa
    bacaan jam berjalan yang cukup tidak ikut. `data` boleh memuat stasiun lain: mereka
    hanya dipakai untuk fitur jaringan.
    """
    simpangan = _simpangan(data)
    bagian_x, bagian_m = [], []
    for uid in uids:
        r = data.get(uid)
        if r is None:
            continue
        X, m = build_rows(r["jam"], PARAM, origins=origins)
        if X.empty:
            continue
        berjalan = pd.DatetimeIndex(m["t"] + pd.Timedelta(hours=1))
        lama = m["anchor"].values

        def pada(s: pd.Series) -> np.ndarray:
            return s.reindex(berjalan).values

        jalan, awal, akhir = r["jalan"], r["awal"], r["akhir"]
        jangkar = pada(jalan[PARAM])
        X["jb"] = jangkar - lama
        X["jb_awal"] = pada(awal[PARAM]) - lama
        X["jb_akhir"] = pada(akhir[PARAM]) - lama
        X["jb_tren"] = pada(akhir[PARAM]) - pada(awal[PARAM])
        X["jb_sd"] = pada(r["dalam"]["sd"])
        X["jb_maks"] = pada(r["dalam"]["maks"]) - lama
        X["jb_pm10"], X["jb_pm25"] = pada(jalan["pm_10"]), pada(jalan["pm_25"])
        X["jb_pm10_tren"] = pada(akhir["pm_10"]) - pada(jalan["pm_10"])
        X["jb_rh"] = pada(jalan["humidity"])
        X["jb_rh_d"] = pada(jalan["humidity"]) - r["jam"]["humidity"].reindex(m["t"]).values
        lain = simpangan.drop(columns=uid)
        rata = lain.mean(axis=1)
        X["jar"], X["jar_maks"] = pada(rata), pada(lain.max(axis=1))
        X["jar_d2"] = pada(rata - rata.shift(2))
        X["jar_diri"] = pada(simpangan[uid])

        m["uid"] = uid
        m["z_seasonal"] = X["sn24"].values + lama       # jam target yang sama kemarin
        m["anchor"] = jangkar
        m["delta"] = m["z_true"] - jangkar
        ada = ~np.isnan(jangkar)
        bagian_x.append(X[ada])
        bagian_m.append(m[ada])
    if not bagian_x:
        return pd.DataFrame(), pd.DataFrame()
    return (pd.concat(bagian_x, ignore_index=True).astype("float32"),
            pd.concat(bagian_m, ignore_index=True))


def _dengan_uid(X: pd.DataFrame, uid: pd.Series, uids: list[str]) -> pd.DataFrame:
    X = X.copy()
    X["uid"] = pd.Categorical(uid, categories=uids)
    return X


# ── Kalibrasi dan uji mundur ─────────────────────────────────────────────────

def _kalibrasi(oos: pd.DataFrame) -> dict:
    """(α, q) gabungan (kunci None) dan per stasiun yang datanya cukup."""
    hasil = {None: fit_calibration(oos)}
    for uid, g in oos.groupby("uid"):
        if len(g) >= MIN_KALIBRASI:
            hasil[uid] = fit_calibration(g)
    return hasil


def _terapkan(raw: pd.DataFrame, kalibrasi: dict) -> pd.DataFrame:
    """Tambahkan cal_point/cal_lower/cal_upper dengan kalibrasi stasiun masing-masing."""
    out = raw.copy()
    for uid, i in out.groupby("uid").indices.items():
        alpha, q = kalibrasi.get(uid, kalibrasi[None])
        g = out.iloc[i]
        nilai = calibrated_deltas(g["point"].values, g["lower"].values, g["upper"].values,
                                  g["h"].values, alpha, q)
        for nama, v in zip(("cal_point", "cal_lower", "cal_upper"), nilai):
            out.loc[out.index[i], nama] = v
    return out


def uji_mundur(X: pd.DataFrame, meta: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Prakiraan luar-sampel rolling-origin; aturannya sama dengan backtest.backtest_target."""
    target = meta["t"] + pd.to_timedelta(meta["h"], unit="h")
    ada = meta["delta"].notna().values
    folds = plan_folds(pd.date_range(meta["t"].min(), meta["t"].max(), freq="h"),
                       n_folds=LIPATAN, fold_hours=BACKTEST_FOLD_HOURS)
    selesai: list[pd.DataFrame] = []
    for k, (a, b) in enumerate(folds):
        latih_ = ada & (target < a).values
        uji = ada & ((meta["t"] >= a) & (meta["t"] < b)).values
        if int(latih_.sum()) < MIN_TRAIN_ROWS or not uji.any():
            continue
        raw = predict_deltas(fit_models(X[latih_], meta.loc[latih_, "delta"].values, params), X[uji])
        out = meta[uji].copy().assign(fold=k, **raw)
        if selesai:
            out = _terapkan(out, _kalibrasi(pd.concat(selesai)))
        else:
            out[["cal_point", "cal_lower", "cal_upper"]] = np.nan
        selesai.append(out)
    return pd.concat(selesai, ignore_index=True) if selesai else pd.DataFrame()


# ── Latih, simpan, muat ──────────────────────────────────────────────────────

def folder_model() -> str:
    # Awalan "_" tidak pernah menjadi uid sensor.
    return os.path.join(MODELS_DIR, "_tsp_gabungan")


def latih(uids: list[str], data: dict[str, dict] | None = None, params: dict | None = None) -> dict:
    """Latih satu model untuk semua stasiun yang datanya cukup, uji mundur, dan simpan."""
    mulai = time.time()
    data = muat_ringkas(uids, TRAIN_HISTORY_HOURS) if data is None else data
    dipakai = [u for u in uids
               if u in data and int(data[u]["jalan"][PARAM].notna().sum()) >= MIN_JAM_STASIUN]
    if not dipakai:
        raise ValueError("Tidak ada stasiun dengan data jam berjalan yang cukup")
    data = {u: data[u] for u in dipakai}
    X, meta = susun_baris(data, dipakai)
    X = _dengan_uid(X, meta["uid"], dipakai)
    params = {**PARAMS, **(params or {})}
    oos = uji_mundur(X, meta, params)
    skor = score_target(oos, PARAM)
    if skor is None:
        raise ValueError("Data belum cukup untuk uji mundur model gabungan")

    ada = meta["delta"].notna().values
    bundel = {
        "versi": VERSI, "skema": FEATURE_SCHEMA_VERSION,
        "models": fit_models(X[ada], meta.loc[ada, "delta"].values, params),
        "kalibrasi": _kalibrasi(oos), "fitur": list(X.columns), "uids": dipakai,
        "dilatih": datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0),
    }
    laporan = {
        "dilatih": bundel["dilatih"].isoformat(), "baris": int(ada.sum()), "uids": dipakai,
        "catatan": "persistence = rata-rata jam berjalan; langkah 1 = jam berjalan",
        "semua": skor,
        "stasiun": {u: score_target(g, PARAM) for u, g in oos.groupby("uid")},
    }
    os.makedirs(folder_model(), exist_ok=True)
    path = jalur_model()
    joblib.dump(bundel, path + ".tmp", compress=3)
    os.replace(path + ".tmp", path)
    with open(os.path.join(folder_model(), "backtest.json"), "w", encoding="utf-8") as fh:
        json.dump(laporan, fh, ensure_ascii=False, indent=1)
    logger.info(f"[gabungan] dilatih: {len(dipakai)} stasiun, {int(ada.sum())} baris, "
                f"MAE TSP {skor['overall']['mae']}, {time.time() - mulai:.0f} dtk")
    return bundel


def jalur_model() -> str:
    return os.path.join(folder_model(), "model.pkl")


_kunci = threading.Lock()
_cache_model: dict = {}
_cache_data: dict = {}


def muat_model() -> dict | None:
    """Model tersimpan, atau None bila belum ada atau versinya lain."""
    path = jalur_model()
    if not os.path.exists(path):
        return None
    st = os.stat(path)
    sidik = (path, st.st_mtime_ns, st.st_size)
    if _cache_model.get("sidik") != sidik:
        _cache_model.update(sidik=sidik, bundel=joblib.load(path))
    bundel = _cache_model["bundel"]
    if bundel.get("versi") != VERSI or bundel.get("skema") != FEATURE_SCHEMA_VERSION:
        return None
    return bundel


def perlu_latih(bundel: dict | None, sekarang: datetime) -> bool:
    return bundel is None or sekarang - bundel["dilatih"] >= timedelta(days=LATIH_ULANG_HARI)


# ── Prediksi ─────────────────────────────────────────────────────────────────

def _data_siklus(uids: list[str], jam: pd.Timestamp) -> dict[str, dict]:
    """Data semua stasiun, dibaca sekali per jam lalu dipakai bersama oleh seluruh siklus."""
    with _kunci:
        kunci = (jam, tuple(uids))
        if _cache_data.get("kunci") != kunci:
            data = muat_ringkas(uids, PREDICT_HISTORY_HOURS)
            if len(data) < len(uids):       # ada yang gagal dibaca: jangan disimpan
                return data
            _cache_data.update(kunci=kunci, data=data)
        return _cache_data["data"]


def prakirakan(uid: str, last_hour: pd.Timestamp,
               now: datetime | None = None) -> list[tuple[float, float, float]] | None:
    """(titik, bawah, atas) TSP µg/m³ untuk 6 langkah sesudah `last_hour`, atau None bila
    model gabungan tidak bisa dipakai sekarang."""
    now = pd.Timestamp(now or datetime.now(timezone.utc).replace(tzinfo=None))
    jam = now.floor("h")
    # Sebelum menit 50 rata-rata jam berjalan bukan besaran yang dilatihkan.
    if now.minute < MENIT_BATAS or last_hour != jam - pd.Timedelta(hours=1):
        return None
    bundel = muat_model()
    if bundel is None or uid not in bundel["uids"]:
        return None
    X, meta = susun_baris(_data_siklus(bundel["uids"], jam), [uid],
                          origins=pd.DatetimeIndex([last_hour]))
    if len(X) != N_FORECAST_HOURS:
        return None
    X = _dengan_uid(X, meta["uid"], bundel["uids"])
    # Fitur kolom yang kosong total di jendela prediksi (mis. kelembapan pada stasiun tanpa
    # modul cuaca) tidak terbentuk; masuk sebagai NaN, sama seperti saat latih.
    raw = meta.assign(**predict_deltas(bundel["models"], X.reindex(columns=bundel["fitur"])))
    out = _terapkan(raw, bundel["kalibrasi"]).sort_values("h")
    lo, hi, _ = PHYSICAL_LIMITS[PARAM]
    kolom = [np.clip(from_model_space(out["anchor"].values + out[c].values, PARAM), lo, hi)
             for c in ("cal_point", "cal_lower", "cal_upper")]
    if not np.isfinite(kolom).all():
        return None
    return [tuple(float(v) for v in baris) for baris in zip(*kolom)]
