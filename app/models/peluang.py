"""Model peluang TSP per jam melewati ambang — MODE BAYANGAN.

Hasilnya hanya dicatat ke tabel `exceedance_shadow` untuk dinilai (lihat
scripts/evaluasi_bayangan.py). Tidak ada endpoint, tampilan web, atau notifikasi yang
membacanya.

Satu pengklasifikasi LightGBM untuk semua stasiun (uid ikut sebagai fitur kategori):
jam di atas ambang jarang, dan model per stasiun terbukti lebih buruk karena contohnya
terlalu sedikit. Fiturnya sama dengan model prakiraan (features.build_rows) ditambah
jarak ke ambang.

Uji rolling-origin 26 Agu–16 Des 2026 pada jam hasil ukur: 72 % jam > 230 µg/m³
tertangkap dengan 51 % peringatan palsu (model titik: 45 % / 32 %). Pada jumlah
peringatan yang sama keduanya setara; keunggulan nyata hanya pada AWAL lonjakan
(jam asal masih ≤ ambang).

Ambang 230 µg/m³ adalah baku mutu TSP rata-rata 24 JAM (PP 22/2021 Lampiran VII); di
sini dipakai sebagai penanda jam berdebu tinggi, bukan penilaian kepatuhan.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from app.config import EXCEEDANCE_THRESHOLDS, MODELS_DIR, PRIMARY_PARAM
from app.models.features import build_rows, to_model_space
from app.models.forecaster import N_JOBS
from app.models.preprocessor import load_for_predict, load_for_training

logger = logging.getLogger(__name__)

PARAM = PRIMARY_PARAM
AMBANG = EXCEEDANCE_THRESHOLDS[PARAM]
VERSI = 1
LATIH_ULANG_HARI = 7
MIN_JAM_STASIUN = 24 * 14
MIN_KEJADIAN = 50

PARAMS = dict(
    objective="binary", n_estimators=250, learning_rate=0.04, num_leaves=15,
    min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
    reg_lambda=5.0, verbose=-1, random_state=0, n_jobs=N_JOBS,
)


def bayangan_aktif() -> bool:
    """PELUANG_BAYANGAN=1 menyalakan; bawaan mati."""
    return os.getenv("PELUANG_BAYANGAN", "0").strip().lower() in ("1", "true", "on", "yes")


def jalur_model() -> str:
    # Awalan "_" tidak pernah menjadi uid sensor.
    return os.path.join(MODELS_DIR, "_peluang", f"{PARAM}.pkl")


def susun_baris(hourly: pd.DataFrame, origins: pd.DatetimeIndex | None = None
                ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(X, meta) satu stasiun. meta["y"] = 1/0 melewati ambang, NaN bila tidak terukur."""
    z = to_model_space(hourly)
    X, meta = build_rows(z, PARAM, origins=origins)
    batas = np.log1p(AMBANG)
    s = z[PARAM]
    jangkar = meta["anchor"].values
    X["jarak"] = batas - jangkar
    X["frek7"] = (s > batas).astype("float64").where(s.notna()).rolling(
        168, min_periods=48).mean().reindex(meta["t"]).values
    X["sn_jarak"] = X["sn24"].values + jangkar - batas
    X["mx24_jarak"] = X["mx24"].values + jangkar - batas
    meta["y"] = (meta["z_true"] > batas).astype("float64").where(meta["z_true"].notna())
    return X, meta


def latih(uids: list[str], muat=load_for_training, params: dict | None = None) -> dict:
    """Latih model gabungan dari semua stasiun yang datanya cukup dan simpan."""
    bagian_x, bagian_y, dipakai = [], [], []
    for uid in uids:
        hourly = muat(uid)
        if hourly.empty or int(hourly[PARAM].notna().sum()) < MIN_JAM_STASIUN:
            logger.info(f"[peluang] {uid} dilewati: data terukur < {MIN_JAM_STASIUN} jam")
            continue
        X, meta = susun_baris(hourly)
        ada = meta["y"].notna().values
        X = X[ada].astype("float32")
        X["uid"] = uid
        bagian_x.append(X)
        bagian_y.append(meta["y"].values[ada].astype(int))
        dipakai.append(uid)
    y = np.concatenate(bagian_y) if bagian_y else np.array([], dtype=int)
    if int(y.sum()) < MIN_KEJADIAN:
        raise ValueError(f"Kejadian di atas ambang terlalu sedikit: {int(y.sum())} < {MIN_KEJADIAN}")
    X = pd.concat(bagian_x, ignore_index=True)
    X["uid"] = pd.Categorical(X["uid"], categories=dipakai)
    model = lgb.LGBMClassifier(**{**PARAMS, **(params or {})}).fit(X, y)
    bundel = {
        "versi": VERSI, "model": model, "fitur": list(X.columns), "uids": dipakai,
        "ambang": AMBANG, "dilatih": datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0),
        "baris": int(len(y)), "kejadian": int(y.sum()),
    }
    path = jalur_model()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(bundel, path + ".tmp", compress=3)
    os.replace(path + ".tmp", path)
    logger.info(f"[peluang] dilatih: {len(dipakai)} stasiun, {len(y)} baris, {int(y.sum())} di atas ambang")
    return bundel


def muat_model() -> dict | None:
    """Model tersimpan, atau None bila belum ada atau versinya/ambangnya lain."""
    path = jalur_model()
    if not os.path.exists(path):
        return None
    bundel = joblib.load(path)
    if bundel.get("versi") != VERSI or bundel.get("ambang") != AMBANG:
        return None
    return bundel


def perlu_latih(bundel: dict | None, sekarang: datetime) -> bool:
    return bundel is None or sekarang - bundel["dilatih"] >= timedelta(days=LATIH_ULANG_HARI)


def prakirakan(bundel: dict, uid: str, muat=load_for_predict) -> list[dict]:
    """Peluang tiap langkah dari jam penuh terakhir; [] bila stasiun tak dikenal atau datanya basi."""
    if uid not in bundel["uids"]:
        return []
    hourly = muat(uid)
    if hourly.empty:
        return []
    asal = hourly.index[-1]
    X, meta = susun_baris(hourly, origins=pd.DatetimeIndex([asal]))
    if X.empty:
        return []
    X = X.astype("float32")
    X["uid"] = pd.Categorical([uid] * len(X), categories=bundel["uids"])
    p = bundel["model"].predict_proba(X.reindex(columns=bundel["fitur"]))[:, 1]
    jangkar = float(np.expm1(meta["anchor"].iloc[0]))
    return [{"step": int(h), "target_time": (asal + pd.Timedelta(hours=int(h))).to_pydatetime(),
             "probability": float(v), "anchor_value": jangkar}
            for h, v in zip(meta["h"], p)]
