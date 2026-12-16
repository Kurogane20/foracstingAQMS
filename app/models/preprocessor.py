"""Data sensor → deret per jam yang bersih, TANPA nilai buatan.

Perubahan mendasar dari versi sebelumnya: lubang data tidak lagi diisi. Dulu
celah berjam-jam (bahkan berhari-hari) diinterpolasi garis lurus lalu dilatihkan
seolah-olah pengukuran. Model pohon menerima NaN apa adanya, jadi jam yang tidak
terukur cukup dibiarkan kosong: ia tidak menjadi target latih, tidak menjadi
jangkar, dan tidak dihitung dalam skor.

Hal yang sama berlaku untuk angka yang BUKAN hasil ukur (lihat
services.dispersi.mutu_data): baris estimasi isian server, TSP ≤ 0 (sensor gagal
ukur), periode simulasi logger atau gangguan sensor, dan PM yang dihitung logger dari TSP. Nilai aktual
pembanding di services.accuracy memakai saringan yang sama.
"""
import logging
import time

import mysql.connector
import numpy as np
import pandas as pd

from app.config import (
    SENSOR_DB_CONFIG, FEATURE_COLS, PHYSICAL_LIMITS,
    MIN_READINGS_PER_HOUR, PREDICT_HISTORY_HOURS, TRAIN_HISTORY_HOURS,
)

from app.services.dispersi.mutu_data import DIKECUALIKAN, PM, POLUTAN, PORSI_PM_RUMUS

logger = logging.getLogger(__name__)

COUNT_COL = "n_readings"
PM_RUMUS_COL = "n_pm_rumus"

# Syarat baris hasil ukur, dipakai bersama oleh data latih, data prediksi, dan nilai aktual.
SQL_TERUKUR = "tsp > 0 AND (sumber_data IS NULL OR sumber_data <> 'estimasi')"
# Jumlah baris yang PM-nya cocok rumus logger TSP × faktor (mutu_data.cocok_rumus_pm).
SQL_N_PM_RUMUS = ("SUM(pm_10 BETWEEN tsp * 0.299 AND tsp * 0.401 "
                  "AND pm_25 BETWEEN tsp * 0.099 AND tsp * 0.201)")
# Kolom yang nilainya berasal dari PM; `aqi_index` gabungan ikut karena memuat indeks PM.
PM_COLS = [
    "pm_25", "pm_25_correction", "pm_10", "pm_10_correction",
    "aqi_index_pm25", "aqi_index_pm10", "aqi_index",
]
# Kolom yang nilainya berasal dari TSP, termasuk indeks gabungan.
TSP_COLS = ["tsp", "tsp_correction", "aqi_index_tsp", "aqi_index"]


def kolom_bukan_ukuran(uid: str, hour_unix: int, n: float, n_pm_rumus: float) -> set[str]:
    """Kolom FEATURE_COLS yang nilainya pada jam ini bukan hasil ukur."""
    kolom: set[str] = set()
    for p in DIKECUALIKAN:
        if p.uid != uid or hour_unix < p.mulai.timestamp():
            continue
        if p.selesai is not None and hour_unix >= p.selesai.timestamp():
            continue
        if set(POLUTAN) <= set(p.polutan):      # simulasi: seluruh baris bukan hasil ukur
            return set(FEATURE_COLS)
        if "tsp" in p.polutan:
            kolom |= set(TSP_COLS)
        if set(PM) & set(p.polutan):
            kolom |= set(PM_COLS)
    if n and n_pm_rumus >= PORSI_PM_RUMUS * n:
        kolom |= set(PM_COLS)
    return kolom


def fetch_hourly_rows(uid: str, hours: int) -> pd.DataFrame:
    """Rata-rata per jam + jumlah bacaan, dihitung di MySQL.

    Agregasi di basis data menggantikan penarikan ~525 ribu baris per menit per
    sensor untuk setahun data. Definisinya sama persis dengan nilai aktual di
    `services.accuracy.fetch_actual_for_step`: AVG atas [awal jam, awal jam + 1
    jam), sehingga yang dilatihkan dan yang dipakai menilai adalah besaran yang
    sama.

    Hanya baris hasil ukur (SQL_TERUKUR). Kolom: `hour_start` (detik UNIX, UTC),
    `n_readings`, `n_pm_rumus`, lalu FEATURE_COLS.
    """
    # time.time() selalu UTC. pd.Timestamp.now() naif berisi jam dinding lokal
    # server, dan .timestamp() menafsirkannya sebagai UTC — di server WITA
    # jendelanya bergeser 8 jam.
    cutoff_unix = (int(time.time()) // 3600 - hours) * 3600
    cols_sql = ", ".join(f"AVG(`{c}`) AS `{c}`" for c in FEATURE_COLS)
    conn = None
    try:
        conn = mysql.connector.connect(**SENSOR_DB_CONFIG)
        cursor = conn.cursor()
        cursor.execute(
            f"""
            SELECT FLOOR(datetime_unix / 3600) * 3600 AS hour_start,
                   COUNT(*) AS {COUNT_COL}, {SQL_N_PM_RUMUS} AS {PM_RUMUS_COL}, {cols_sql}
            FROM t_loggers
            WHERE uid = %s AND datetime_unix >= %s AND deleted_at IS NULL
              AND {SQL_TERUKUR}
            GROUP BY hour_start
            ORDER BY hour_start ASC
            """,
            (uid, cutoff_unix),
        )
        columns = [desc[0] for desc in cursor.description]
        return pd.DataFrame(cursor.fetchall(), columns=columns)
    finally:
        if conn is not None:
            conn.close()


def buang_bukan_ukuran(uid: str, rows: pd.DataFrame) -> pd.DataFrame:
    """Kosongkan PM hasil hitungan logger dan nilai pada periode yang dikecualikan."""
    if rows.empty or PM_RUMUS_COL not in rows.columns:
        return rows
    out = rows.drop(columns=PM_RUMUS_COL).reset_index(drop=True)
    kosong: dict[str, list[int]] = {}
    for i, (jam, n, r) in enumerate(zip(rows["hour_start"], rows[COUNT_COL], rows[PM_RUMUS_COL])):
        for c in kolom_bukan_ukuran(uid, int(jam), float(n or 0), float(r or 0)):
            kosong.setdefault(c, []).append(i)
    for c, baris in kosong.items():
        if c not in out.columns:      # pemanggil boleh membawa sebagian kolom saja
            continue
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
        out.loc[baris, c] = np.nan
    return out


def to_hourly_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """Baris agregat → DataFrame per jam berindeks waktu (UTC naif, label = awal
    jam) yang KONTINU: jam tanpa data hadir sebagai baris NaN, sehingga `shift(k)`
    selalu berarti "k jam yang lalu"."""
    if rows.empty:
        return pd.DataFrame(columns=FEATURE_COLS + [COUNT_COL], dtype="float64",
                            index=pd.DatetimeIndex([], freq="h"))
    df = rows.copy()
    df.index = pd.to_datetime(df.pop("hour_start").astype("int64"), unit="s")
    df = df.apply(pd.to_numeric, errors="coerce").astype("float64")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.asfreq("h")


def apply_quality_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Kosongkan (NaN) nilai yang tidak layak dipercaya; kembalikan FEATURE_COLS.

    1. Jam dengan bacaan terlalu sedikit bukan rata-rata jam yang bermakna.
    2. Nilai di luar batas fisik berasal dari sensor rusak, bukan dari udara.
       Batasnya sengaja longgar — lihat catatan PHYSICAL_LIMITS: penyaring
       statistik (3-sigma, pagar Tukey) menghapus persis kejadian debu yang
       ingin diramalkan.

    Tidak ada interpolasi di sini maupun di tempat lain.
    """
    out = df[FEATURE_COLS].astype("float64").copy()
    if COUNT_COL in df.columns:
        out[df[COUNT_COL].fillna(0) < MIN_READINGS_PER_HOUR] = np.nan
    for col in FEATURE_COLS:
        limits = PHYSICAL_LIMITS.get(col)
        if limits is None:
            continue
        lo, hi, _ = limits
        out.loc[(out[col] < lo) | (out[col] > hi), col] = np.nan
    return out


def drop_incomplete_hour(df: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Buang bin jam yang belum selesai (indeks naif UTC, label = awal jam).

    Bin jam berjalan hanya berisi bacaan beberapa menit pertama. Bila ikut masuk,
    ia menjadi JANGKAR yang selisihnya diramal model — padahal saat latih setiap
    jangkar adalah rata-rata satu jam penuh.
    """
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if now.tzinfo is not None:
        now = now.tz_convert("UTC").tz_localize(None)
    return df[df.index < now.floor("h")]


def extend_to(df: pd.DataFrame, last_hour: pd.Timestamp) -> pd.DataFrame:
    """Perpanjang indeks sampai `last_hour` dengan baris NaN.

    Bila sensor berhenti mengirim, baris terakhir yang ada adalah jam lampau.
    Tanpa perpanjangan ini prakiraan akan berangkat dari jam itu dan diberi label
    waktu yang sudah lewat. Dengan baris kosong, usia jangkar terhitung benar dan
    prakiraan ditolak bila datanya sudah basi.
    """
    if df.empty or df.index[-1] >= last_hour:
        return df
    return df.reindex(pd.date_range(df.index[0], last_hour, freq="h"))


def load_hourly(uid: str, hours: int, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Deret per jam siap pakai: jam penuh saja, tersaring, kontinu sampai jam
    penuh terakhir."""
    now_utc = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if now_utc.tzinfo is not None:
        now_utc = now_utc.tz_convert("UTC").tz_localize(None)
    frame = drop_incomplete_hour(to_hourly_frame(buang_bukan_ukuran(uid, fetch_hourly_rows(uid, hours))), now_utc)
    clean = apply_quality_filters(frame)
    return extend_to(clean, now_utc.floor("h") - pd.Timedelta(hours=1))


def load_for_training(uid: str) -> pd.DataFrame:
    return load_hourly(uid, TRAIN_HISTORY_HOURS)


def load_for_predict(uid: str) -> pd.DataFrame:
    return load_hourly(uid, PREDICT_HISTORY_HOURS)
