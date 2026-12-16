import json
import math
from datetime import datetime, timezone
import mysql.connector
from app.config import SENSOR_DB_CONFIG, RESULT_DB_CONFIG, FEATURE_COLS


def _parse_bounds(row: dict) -> dict:
    row = dict(row)
    for key in ("lower_bounds", "upper_bounds"):
        val = row.get(key)
        if isinstance(val, str):
            try:
                row[key] = json.loads(val)
            except json.JSONDecodeError:
                row[key] = None
    return row


def get_all_uids() -> list[str]:
    """Daftar sensor (uid) yang pernah mengirim data.

    Sengaja TANPA filter ``deleted_at``: kolom itu tidak berindeks, sehingga filter
    tersebut memaksa pemindaian penuh t_loggers (5,4 juta baris, 20–60 detik di RDS)
    setiap /retrain/all, /predict/all, dan siklus prediksi per jam. Tanpa filter,
    MySQL cukup membaca indeks (uid, datetime_unix) dengan loose index scan
    ("Using index for group-by", ±0,05 detik). Hasilnya sama untuk data AQMS
    (diuji 24 Nov 2026: 15 uid identik); baris yang dihapus tetap disaring oleh
    kueri data per sensor.
    """
    conn = mysql.connector.connect(**SENSOR_DB_CONFIG)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT DISTINCT uid FROM t_loggers ORDER BY uid")
        return [row[0] for row in cursor.fetchall()]
    finally:
        conn.close()


def get_latest_predictions(uid: str) -> list[dict]:
    conn = mysql.connector.connect(**RESULT_DB_CONFIG)
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            """
            SELECT * FROM predictions
            WHERE uid = %s
              AND predicted_at = (
                  SELECT MAX(predicted_at) FROM predictions WHERE uid = %s
              )
            ORDER BY step ASC
            """,
            (uid, uid),
        )
        return [_parse_bounds(dict(r)) for r in cursor.fetchall()]
    finally:
        conn.close()


def get_all_latest_predictions() -> dict[str, list[dict]]:
    conn = mysql.connector.connect(**RESULT_DB_CONFIG)
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            """
            SELECT p.*
            FROM predictions p
            INNER JOIN (
                SELECT uid, MAX(predicted_at) AS max_pa
                FROM predictions
                GROUP BY uid
            ) latest ON p.uid = latest.uid AND p.predicted_at = latest.max_pa
            ORDER BY p.uid, p.step ASC
            """
        )
        rows = cursor.fetchall()
        result: dict[str, list] = {}
        for row in rows:
            uid = row["uid"]
            if uid not in result:
                result[uid] = []
            result[uid].append(_parse_bounds(dict(row)))
        return result
    finally:
        conn.close()


def get_model_status() -> list[dict]:
    conn = mysql.connector.connect(**RESULT_DB_CONFIG)
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM model_metadata ORDER BY uid")
        return [dict(r) for r in cursor.fetchall()]
    finally:
        conn.close()


def get_metadata(uid: str) -> dict | None:
    """Status dan waktu latih terakhir satu sensor (None bila belum ada baris)."""
    conn = mysql.connector.connect(**RESULT_DB_CONFIG)
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT status, last_trained_at FROM model_metadata WHERE uid = %s", (uid,))
        r = cursor.fetchone()
        return dict(r) if r else None
    finally:
        conn.close()


def upsert_metadata(
    uid: str,
    status: str,
    last_trained_at: datetime = None,
    last_predicted_at: datetime = None,
    training_samples: int = None,
    mae_score: float = None,
    error_message: str = None,
) -> None:
    conn = mysql.connector.connect(**RESULT_DB_CONFIG)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO model_metadata
                (uid, status, last_trained_at, last_predicted_at,
                 training_samples, mae_score, error_message)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
                status           = VALUES(status),
                last_trained_at  = COALESCE(VALUES(last_trained_at), last_trained_at),
                last_predicted_at= COALESCE(VALUES(last_predicted_at), last_predicted_at),
                training_samples = COALESCE(VALUES(training_samples), training_samples),
                mae_score        = COALESCE(VALUES(mae_score), mae_score),
                error_message    = VALUES(error_message)
            """,
            (uid, status, last_trained_at, last_predicted_at,
             training_samples, mae_score, error_message),
        )
        conn.commit()
    finally:
        conn.close()


def upsert_lat_lng(uid: str, lat: float, lng: float) -> None:
    conn = mysql.connector.connect(**RESULT_DB_CONFIG)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO model_metadata (uid, status, lat, lng)
            VALUES (%s, 'untrained', %s, %s)
            ON DUPLICATE KEY UPDATE lat = VALUES(lat), lng = VALUES(lng)
            """,
            (uid, lat, lng),
        )
        conn.commit()
    finally:
        conn.close()


def get_sensor_lat_lng(uid: str) -> dict | None:
    """Return {"lat": float, "lng": float} or None if not stored yet."""
    conn = mysql.connector.connect(**RESULT_DB_CONFIG)
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT lat, lng FROM model_metadata WHERE uid = %s", (uid,))
        row = cursor.fetchone()
        if not row or row.get("lat") is None or row.get("lng") is None:
            return None
        return {"lat": float(row["lat"]), "lng": float(row["lng"])}
    finally:
        conn.close()


def save_predictions(uid: str, predicted_at: datetime, predictions: list[dict]) -> None:
    conn = mysql.connector.connect(**RESULT_DB_CONFIG)
    try:
        cursor = conn.cursor()
        cursor.execute(
            "DELETE FROM predictions WHERE uid = %s AND predicted_at = %s",
            (uid, predicted_at),
        )
        cols_sql = ", ".join(f"`{c}`" for c in FEATURE_COLS)
        placeholders = ", ".join(["%s"] * len(FEATURE_COLS))
        for pred in predictions:
            values = tuple(pred.get(c) for c in FEATURE_COLS)
            lower = json.dumps(pred["lower_bounds"]) if pred.get("lower_bounds") is not None else None
            upper = json.dumps(pred["upper_bounds"]) if pred.get("upper_bounds") is not None else None
            cursor.execute(
                f"""
                INSERT INTO predictions
                    (uid, predicted_at, target_time, step, {cols_sql}, lower_bounds, upper_bounds)
                VALUES (%s, %s, %s, %s, {placeholders}, %s, %s)
                """,
                (uid, predicted_at, pred["target_time"], pred["step"], *values, lower, upper),
            )
        conn.commit()
    finally:
        conn.close()


def save_exceedance_shadow(uid: str, param: str, threshold: float, predicted_at: datetime,
                           model_trained_at: datetime, rows: list[dict]) -> None:
    """Catat peluang melewati ambang (mode bayangan; lihat app/models/peluang.py)."""
    conn = mysql.connector.connect(**RESULT_DB_CONFIG)
    try:
        cursor = conn.cursor()
        cursor.executemany(
            """
            INSERT INTO exceedance_shadow
                (uid, param, threshold, predicted_at, target_time, step,
                 probability, anchor_value, model_trained_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            [(uid, param, threshold, predicted_at, r["target_time"], r["step"],
              r["probability"], r["anchor_value"], model_trained_at) for r in rows],
        )
        conn.commit()
    finally:
        conn.close()


BATAS_AKTUAL_HARI = 14


def get_unresolved_predictions(uid: str) -> list[dict]:
    """Prediksi yang jam targetnya SUDAH SELESAI dan belum punya nilai aktual.

    `target_time` adalah awal jam (UTC naif); aktualnya rata-rata [t, t+1 jam).
    Dulu syaratnya `target_time <= NOW()`: begitu ada 10 bacaan, rata-rata dari
    beberapa menit pertama tercatat permanen sebagai "aktual satu jam". NOW()
    juga mengikuti zona waktu sesi MySQL, padahal kolomnya UTC.

    Dibatasi BATAS_AKTUAL_HARI ke belakang: jam yang tidak pernah punya hasil ukur
    (estimasi, sensor mati) tidak akan terisi, dan tanpa batas ia dikueri ulang tiap jam
    selamanya. Kiriman susulan logger tiba paling lambat sepekan.
    """
    conn = mysql.connector.connect(**RESULT_DB_CONFIG)
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            f"""
            SELECT uid, target_time, step, predicted_at
            FROM predictions
            WHERE uid = %s
              AND target_time <= UTC_TIMESTAMP() - INTERVAL 1 HOUR
              AND target_time >= UTC_TIMESTAMP() - INTERVAL {BATAS_AKTUAL_HARI} DAY
              AND actual_values IS NULL
            ORDER BY target_time ASC
            """,
            (uid,),
        )
        return [dict(r) for r in cursor.fetchall()]
    finally:
        conn.close()


def update_prediction_actuals(uid: str, target_time, actual_values: dict) -> int:
    conn = mysql.connector.connect(**RESULT_DB_CONFIG)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE predictions
            SET actual_values = %s
            WHERE uid = %s AND target_time = %s AND actual_values IS NULL
            """,
            (json.dumps(actual_values), uid, target_time),
        )
        conn.commit()
        return cursor.rowcount
    finally:
        conn.close()


def get_resolved_predictions(uid: str, n: int = 100) -> list[dict]:
    conn = mysql.connector.connect(**RESULT_DB_CONFIG)
    try:
        cursor = conn.cursor(dictionary=True)
        cols_sql = ", ".join(f"`{c}`" for c in FEATURE_COLS)
        cursor.execute(
            f"""
            SELECT step, target_time, {cols_sql}, actual_values
            FROM predictions
            WHERE uid = %s AND actual_values IS NOT NULL
            ORDER BY target_time DESC
            LIMIT %s
            """,
            (uid, n),
        )
        rows = []
        for r in cursor.fetchall():
            row = dict(r)
            val = row.get("actual_values")
            if isinstance(val, str):
                try:
                    row["actual_values"] = json.loads(val)
                except json.JSONDecodeError:
                    row["actual_values"] = None
            rows.append(row)
        return rows
    finally:
        conn.close()


def get_prediction_history(uid: str, days: int = 7) -> list[dict]:
    conn = mysql.connector.connect(**RESULT_DB_CONFIG)
    try:
        cursor = conn.cursor(dictionary=True)
        cols_sql = ", ".join(f"`{c}`" for c in FEATURE_COLS)
        cursor.execute(
            f"""
            SELECT step, target_time, predicted_at, {cols_sql}
            FROM predictions
            WHERE uid = %s
              AND predicted_at >= NOW() - INTERVAL %s DAY
            ORDER BY predicted_at ASC, step ASC
            """,
            (uid, days),
        )
        rows = []
        for r in cursor.fetchall():
            row = dict(r)
            for k, v in row.items():
                if isinstance(v, datetime):
                    row[k] = v.isoformat()
            rows.append(row)
        return rows
    finally:
        conn.close()


def get_hourly_tsp(uid: str, hours: int = 24) -> dict[int, float]:
    """
    Hourly-mean TSP for the past `hours` hours from the sensor DB.
    Returns {unix_hour_start: mean_tsp}.
    """
    import time as _time
    since = int(_time.time()) - hours * 3600
    conn = mysql.connector.connect(**SENSOR_DB_CONFIG)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT FLOOR(datetime_unix / 3600) * 3600 AS hour_start, AVG(tsp)
            FROM t_loggers
            WHERE uid = %s AND tsp > 0 AND deleted_at IS NULL
              AND datetime_unix >= %s
            GROUP BY hour_start
            """,
            (uid, since),
        )
        return {int(h): float(v) for h, v in cursor.fetchall() if v is not None}
    finally:
        conn.close()


def get_hourly_pm(uid: str, start_unix: int, end_unix: int, angin: bool = False) -> dict[int, dict]:
    """Rata-rata per jam PM2.5, PM10, dan TSP untuk model dispersi v2.

    Baris dengan TSP ≤ 0 dianggap tidak valid (sensor mengirim nol saat gagal ukur). Baris
    estimasi (sumber_data = 'estimasi', isian server saat logger tidak mengirim) bukan hasil ukur
    dan tidak dipakai. Periode simulasi logger disaring terpisah (dispersi.mutu_data).
    Returns {unix_jam: {"pm25", "pm10", "tsp", "n", "n_pm_rumus"}}; `n` = jumlah baris valid,
    dipakai pemanggil untuk menyaring jam yang kurang lengkap; `n_pm_rumus` = baris yang PM-nya
    cocok dengan rumus logger PM = TSP × faktor (mutu_data.cocok_rumus_pm).
    angin=True: tambah "angin_u" dan "angin_arah" (rata-rata vektor berbobot kecepatan) bila ≥ 50% baris
    jam itu berangin, aturan yang sama dengan ekspor_csv.per_jam_dari_csv.
    """
    ws, wd = "COALESCE(wind_speed, 0)", "COALESCE(wind_dir, 0)"
    kolom_angin = (f", SUM({ws} > 0 OR {wd} > 0), SUM({ws}), SUM({ws} * SIN(RADIANS({wd}))), "
                   f"SUM({ws} * COS(RADIANS({wd})))") if angin else ""
    conn = mysql.connector.connect(**SENSOR_DB_CONFIG)
    try:
        cursor = conn.cursor()
        cursor.execute(
            f"""
            SELECT FLOOR(datetime_unix / 3600) * 3600 AS hour_start, COUNT(*),
                   AVG(pm_25), AVG(pm_10), AVG(tsp),
                   SUM(pm_10 BETWEEN tsp * 0.299 AND tsp * 0.401 AND pm_25 BETWEEN tsp * 0.099 AND tsp * 0.201)
                   {kolom_angin}
            FROM t_loggers
            WHERE uid = %s AND tsp > 0 AND deleted_at IS NULL
              AND (sumber_data IS NULL OR sumber_data <> 'estimasi')
              AND datetime_unix >= %s AND datetime_unix < %s
            GROUP BY hour_start
            """,
            (uid, int(start_unix), int(end_unix)),
        )
        hasil = {}
        for h, n, p25, p10, t, r, *w in cursor.fetchall():
            d = {"n": int(n), "pm25": float(p25 or 0), "pm10": float(p10 or 0), "tsp": float(t or 0),
                 "n_pm_rumus": int(r or 0)}
            if w and float(w[0] or 0) >= 0.5 * d["n"]:
                d["angin_u"] = float(w[1] or 0) / float(w[0])
                d["angin_arah"] = (math.degrees(math.atan2(float(w[2] or 0), float(w[3] or 0))) + 360.0) % 360.0
            hasil[int(h)] = d
        return hasil
    finally:
        conn.close()


def get_blok10_pm(uid: str, start_unix: int, end_unix: int) -> dict[int, dict]:
    """Jumlah per blok 10 menit debu dan angin untuk inversi mode setara deck (ekspor_csv.jam_dari_blok).

    Baris estimasi tidak dipakai; debu hanya baris TSP > 0; arah angin pada kecepatan 0 tidak ikut."""
    conn = mysql.connector.connect(**SENSOR_DB_CONFIG)
    try:
        cursor = conn.cursor()
        arah = "wind_speed > 0 AND wind_dir BETWEEN 0 AND 360"
        cursor.execute(
            f"""
            SELECT FLOOR(datetime_unix / 600) * 600 AS blok,
                   SUM(tsp > 0), SUM(IF(tsp > 0, tsp, 0)), SUM(IF(tsp > 0, pm_10, 0)), SUM(IF(tsp > 0, pm_25, 0)),
                   SUM(tsp > 0 AND pm_10 BETWEEN tsp * 0.299 AND tsp * 0.401
                       AND pm_25 BETWEEN tsp * 0.099 AND tsp * 0.201),
                   SUM(wind_speed >= 0), SUM(IF(wind_speed >= 0, wind_speed, 0)),
                   SUM({arah}), SUM(IF({arah}, SIN(RADIANS(wind_dir)), 0)), SUM(IF({arah}, COS(RADIANS(wind_dir)), 0))
            FROM t_loggers
            WHERE uid = %s AND deleted_at IS NULL AND (sumber_data IS NULL OR sumber_data <> 'estimasi')
              AND datetime_unix >= %s AND datetime_unix < %s
            GROUP BY blok
            """,
            (uid, int(start_unix), int(end_unix)),
        )
        kunci = ("n", "tsp", "pm10", "pm25", "n_pm_rumus", "nw", "us", "na", "ss", "sc")
        return {int(r[0]): {k: float(v or 0) for k, v in zip(kunci, r[1:])} for r in cursor.fetchall()}
    finally:
        conn.close()


def _ensure_emission_sources_table(cursor) -> None:
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS emission_sources (
            id INT AUTO_INCREMENT PRIMARY KEY,
            lat DOUBLE NOT NULL,
            lng DOUBLE NOT NULL,
            strength DOUBLE NOT NULL,
            cell_deg DOUBLE NOT NULL,
            method VARCHAR(32) NOT NULL DEFAULT 'inversion',
            run_at DATETIME NOT NULL,
            active TINYINT(1) NOT NULL DEFAULT 1,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )


def replace_emission_sources(rows: list[dict], method: str, run_at: datetime) -> None:
    """
    Replace the active emission-source set produced by an inversion run.
    Each row: {lat, lng, strength, cell_deg}.
    """
    conn = mysql.connector.connect(**RESULT_DB_CONFIG)
    try:
        cursor = conn.cursor()
        _ensure_emission_sources_table(cursor)
        cursor.execute(
            "UPDATE emission_sources SET active = 0 WHERE method = %s", (method,)
        )
        for r in rows:
            cursor.execute(
                """
                INSERT INTO emission_sources (lat, lng, strength, cell_deg, method, run_at, active)
                VALUES (%s, %s, %s, %s, %s, %s, 1)
                """,
                (r["lat"], r["lng"], r["strength"], r["cell_deg"], method, run_at),
            )
        conn.commit()
    finally:
        conn.close()


def get_emission_sources() -> list[dict]:
    """Active emission sources (empty list when none / table missing)."""
    conn = mysql.connector.connect(**RESULT_DB_CONFIG)
    try:
        cursor = conn.cursor(dictionary=True)
        try:
            cursor.execute(
                "SELECT lat, lng, strength, cell_deg, method, run_at "
                "FROM emission_sources WHERE active = 1 ORDER BY strength DESC"
            )
            return [dict(r) for r in cursor.fetchall()]
        except mysql.connector.Error:
            return []
    finally:
        conn.close()


def _ensure_dispersion_validation_table(cursor) -> None:
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS dispersion_validation (
            id INT AUTO_INCREMENT PRIMARY KEY,
            target_uid VARCHAR(32) NOT NULL,
            forecast_at DATETIME NOT NULL,
            target_time DATETIME NOT NULL,
            step TINYINT NOT NULL,
            pred_conc FLOAT NOT NULL,
            actual_tsp FLOAT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE KEY uq_dv (target_uid, forecast_at, step),
            KEY idx_dv_pending (actual_tsp, target_time)
        )
        """
    )


def save_dispersion_validation(rows: list[dict]) -> None:
    """
    Log cross-sensor dispersal predictions for later validation.
    Each row: {target_uid, forecast_at, target_time, step, pred_conc}.
    Duplicate (target_uid, forecast_at, step) rows are ignored.
    """
    if not rows:
        return
    conn = mysql.connector.connect(**RESULT_DB_CONFIG)
    try:
        cursor = conn.cursor()
        _ensure_dispersion_validation_table(cursor)
        for r in rows:
            cursor.execute(
                """
                INSERT IGNORE INTO dispersion_validation
                    (target_uid, forecast_at, target_time, step, pred_conc)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (r["target_uid"], r["forecast_at"], r["target_time"],
                 r["step"], r["pred_conc"]),
            )
        conn.commit()
    finally:
        conn.close()


def resolve_dispersion_actuals(limit: int = 200) -> int:
    """
    Fill actual_tsp for validation rows whose target_time has passed, using the
    sensor DB's mean TSP within ±30 min of target_time (UTC). Returns the
    number of rows resolved.
    """
    conn = mysql.connector.connect(**RESULT_DB_CONFIG)
    try:
        cursor = conn.cursor(dictionary=True)
        try:
            cursor.execute(
                """
                SELECT id, target_uid, target_time FROM dispersion_validation
                WHERE actual_tsp IS NULL AND target_time <= UTC_TIMESTAMP()
                ORDER BY target_time ASC LIMIT %s
                """,
                (limit,),
            )
            pending = cursor.fetchall()
        except mysql.connector.Error:
            return 0  # table not created yet
        if not pending:
            return 0

        sconn = mysql.connector.connect(**SENSOR_DB_CONFIG)
        try:
            scur = sconn.cursor()
            ucur = conn.cursor()
            resolved = 0
            for row in pending:
                ts = int(row["target_time"].replace(tzinfo=timezone.utc).timestamp())
                scur.execute(
                    """
                    SELECT AVG(tsp) FROM t_loggers
                    WHERE uid = %s AND tsp > 0 AND deleted_at IS NULL
                      AND datetime_unix BETWEEN %s AND %s
                    """,
                    (row["target_uid"], ts - 1800, ts + 1800),
                )
                val = scur.fetchone()[0]
                if val is not None:
                    ucur.execute(
                        "UPDATE dispersion_validation SET actual_tsp = %s WHERE id = %s",
                        (float(val), row["id"]),
                    )
                    resolved += 1
            conn.commit()
            return resolved
        finally:
            sconn.close()
    finally:
        conn.close()


def update_drift_metadata(
    uid: str,
    drift_score: float | None,
    last_accuracy_check_at,
) -> int:
    conn = mysql.connector.connect(**RESULT_DB_CONFIG)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE model_metadata
            SET drift_score = %s, last_accuracy_check_at = %s
            WHERE uid = %s
            """,
            (drift_score, last_accuracy_check_at, uid),
        )
        conn.commit()
        return cursor.rowcount
    finally:
        conn.close()
