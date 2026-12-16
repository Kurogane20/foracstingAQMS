"""Nilai model peluang mode bayangan terhadap hasil ukur (hanya membaca DB).

    python scripts/evaluasi_bayangan.py --mulai 2026-12-17 [--selesai 2026-12-31]

Tanggal UTC, selesai eksklusif. Pembanding: model titik yang sedang berjalan (tabel
predictions) pada stasiun, jam target, dan langkah yang sama. Aktual = rata-rata jam dari
hasil ukur saja (models.preprocessor).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

AMBANG_PELUANG = (0.1, 0.15, 0.2, 0.3, 0.4, 0.5)


def deteksi(peringatan, kejadian) -> dict:
    w, y = np.asarray(peringatan, bool), np.asarray(kejadian, bool)
    kena = int((w & y).sum())
    return {"peringatan": int(w.sum()),
            "tertangkap": kena / y.sum() if y.any() else float("nan"),
            "palsu": 1 - kena / w.sum() if w.any() else float("nan"),
            "csi": kena / (w | y).sum() if (w | y).any() else float("nan")}


def ringkas(d: pd.DataFrame) -> pd.DataFrame:
    """d: probability, anchor_value, threshold, aktual, titik."""
    y = d["aktual"] > d["threshold"]
    baris = {f"peluang > {a:g}": deteksi(d["probability"] > a, y) for a in AMBANG_PELUANG}
    baris["model titik > ambang"] = deteksi(d["titik"] > d["threshold"], y)
    baris["nilai terakhir > ambang"] = deteksi(d["anchor_value"] > d["threshold"], y)
    return pd.DataFrame(baris).T


def muat(mulai: pd.Timestamp, selesai: pd.Timestamp) -> pd.DataFrame:
    import mysql.connector
    from app.config import PRIMARY_PARAM, RESULT_DB_CONFIG
    from app.models.preprocessor import load_hourly
    conn = mysql.connector.connect(**RESULT_DB_CONFIG)
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT uid, target_time, step, probability, anchor_value, threshold FROM exceedance_shadow "
                    "WHERE param = %s AND target_time >= %s AND target_time < %s ORDER BY predicted_at",
                    (PRIMARY_PARAM, mulai.to_pydatetime(), selesai.to_pydatetime()))
        b = pd.DataFrame(cur.fetchall())
        cur.execute(f"SELECT uid, target_time, step, `{PRIMARY_PARAM}` AS titik FROM predictions "
                    "WHERE target_time >= %s AND target_time < %s ORDER BY predicted_at",
                    (mulai.to_pydatetime(), selesai.to_pydatetime()))
        t = pd.DataFrame(cur.fetchall())
    finally:
        conn.close()
    if b.empty or t.empty:
        return pd.DataFrame()
    kunci = ["uid", "target_time", "step"]
    d = b.drop_duplicates(kunci, keep="last").merge(t.drop_duplicates(kunci, keep="last"), on=kunci)
    jam = int((pd.Timestamp.now(tz="UTC").tz_localize(None) - mulai) / pd.Timedelta(hours=1)) + 2
    aktual = pd.concat({u: load_hourly(u, jam)[PRIMARY_PARAM] for u in d["uid"].unique()})
    d["aktual"] = aktual.reindex(pd.MultiIndex.from_arrays([d["uid"], d["target_time"]])).values
    return d.dropna(subset=["aktual", "titik"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mulai", required=True)
    ap.add_argument("--selesai", default=None)
    a = ap.parse_args()
    selesai = pd.Timestamp(a.selesai) if a.selesai else pd.Timestamp.now(tz="UTC").tz_localize(None)
    d = muat(pd.Timestamp(a.mulai), selesai)
    if d.empty:
        print("Belum ada data bayangan pada rentang ini.")
        return
    pd.set_option("display.width", 160)
    for nama, x in (("Semua jam", d), ("Awal lonjakan (nilai terakhir masih di bawah ambang)",
                                       d[d["anchor_value"] <= d["threshold"]])):
        n = int((x["aktual"] > x["threshold"]).sum())
        print(f"\n{nama}: {len(x)} jam-prakiraan, {n} di atas ambang, {x['uid'].nunique()} stasiun")
        print(ringkas(x).round(2).to_string())


if __name__ == "__main__":
    main()
