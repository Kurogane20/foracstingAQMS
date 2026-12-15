"""Cek kelayakan angin sensor AQMS sebelum dipakai inversi dispersi.

Pemakaian:
    python scripts/dispersi_cek_angin.py --csv-dir ~/Documents/aqms-138-export-20261103/csv \
        --mulai 2026-10-03 --selesai 2026-11-03

Untuk tiap stasiun yang punya data angin:
  - ketersediaan jam angin dan porsi jam tenang (< 0,5 m/s);
  - selisih arah rata-rata terhadap ERA5 (petunjuk penanda utara sensor angin tidak lurus utara);
  - kecocokan arah dengan ERA5 setelah selisih itu dikoreksi;
  - kecocokan dengan stasiun AQMS tetangga terdekat yang berangin.
Selisih terhadap ERA5 hanya petunjuk: koreksi final harus dari pemeriksaan
orientasi di lapangan (kompas). Nilai koreksi yang sudah dipastikan dimasukkan ke
data/dispersi/parameter.json:
    {"angin": {"sumber": "aqms", "koreksi_arah_deg": {"AQI03S": 0, ...}}}
Bila orientasi sensor berubah di tengah periode, isi daftar periode (lihat meteo.urai_koreksi):
    {"AQI03S": [{"selesai": "2026-11-21", "derajat": -130}, {"mulai": "2026-11-24", "derajat": 10}]}
"""
from __future__ import annotations

import argparse
import math
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.dispersi import meteo, parameter, sumber  # noqa: E402
from app.services.dispersi.ekspor_csv import per_jam_dari_csv  # noqa: E402

MIN_JAM = 240                 # ±10 hari data angin
MIN_COCOK = 0.5               # porsi jam dengan arah dalam ±45° setelah koreksi
MAKS_TENANG = 0.5


def _beda(a, b):
    return (np.asarray(b) - np.asarray(a) + 180.0) % 360.0 - 180.0


def _rata_sudut(d):
    r = np.radians(d)
    return float(np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv-dir", required=True)
    ap.add_argument("--mulai", required=True)
    ap.add_argument("--selesai", required=True)
    a = ap.parse_args()
    par = parameter.muat_parameter()
    mulai, selesai = date.fromisoformat(a.mulai), date.fromisoformat(a.selesai)
    t0 = int(datetime(mulai.year, mulai.month, mulai.day, tzinfo=timezone.utc).timestamp())
    t1 = int(datetime(selesai.year, selesai.month, selesai.day, tzinfo=timezone.utc).timestamp()) + 86400

    angin, era5 = {}, {}
    for s in sumber.STASIUN:
        p = Path(a.csv_dir) / f"{s['uid']}.csv"
        if not p.exists():
            continue
        o = per_jam_dari_csv(p, parameter.DATA_DIR / "cache_aqms" / f"{s['uid']}.json", par["min_kelengkapan_jam"])
        w = {j: (v["angin_u"], v["angin_arah"]) for j, v in o.items() if t0 <= j < t1 and "angin_u" in v}
        n_pm = sum(1 for j in o if t0 <= j < t1)
        if w:
            angin[s["uid"]] = (w, n_pm)
            era5[s["uid"]] = meteo.ambil_era5(s["lat"], s["lon"], mulai, selesai, parameter.DATA_DIR / "cache_era5")

    print(f"{'stasiun':8s} {'jam angin':>9s} {'tenang':>7s} {'beda ERA5':>9s} {'cocok±45 awal':>13s} "
          f"{'setelah koreksi':>15s} {'tetangga (beda, cocok)':>24s}  kesimpulan")
    koreksi = {}
    for s in sumber.STASIUN:
        if s["uid"] not in angin:
            continue
        w, n_pm = angin[s["uid"]]
        u = np.array([v[0] for v in w.values()])
        tenang = float(np.mean(u < 0.5))
        pas = [(w[j][1], era5[s["uid"]][j]["arah"]) for j in w
               if j in era5[s["uid"]] and w[j][0] >= 1.0 and era5[s["uid"]][j]["u10"] >= 1.0]
        if len(pas) < 24:
            print(f"{s['nama']:8s} {len(w):9d} {tenang:7.0%}   (jam berangin terlalu sedikit untuk dibandingkan)")
            continue
        aqms, e5 = np.array(pas).T
        d = _beda(aqms, e5)
        off = _rata_sudut(d)
        cocok0 = float(np.mean(np.abs(d) <= 45))
        cocok1 = float(np.mean(np.abs(_beda(aqms + off, e5)) <= 45))
        # tetangga AQMS terdekat yang berangin
        teks_tetangga = "-"
        lain = [t for t in sumber.STASIUN if t["uid"] in angin and t["uid"] != s["uid"]]
        if lain:
            t = min(lain, key=lambda t: math.hypot(t["lat"] - s["lat"], (t["lon"] - s["lon"]) * math.cos(0.037)))
            wt = angin[t["uid"]][0]
            jj = [j for j in w if j in wt and w[j][0] >= 1 and wt[j][0] >= 1]
            if len(jj) >= 24:
                dt = _beda([w[j][1] for j in jj], [wt[j][1] for j in jj])
                teks_tetangga = f"{t['nama']} {_rata_sudut(dt):+.0f}°, {np.mean(np.abs(dt) <= 45):.0%}"
        if len(w) < MIN_JAM or tenang > MAKS_TENANG:
            kesimpulan = "belum layak: data terlalu sedikit atau terlalu banyak jam tenang"
        elif abs(off) > 30:
            kesimpulan = f"cek orientasi di lapangan (dugaan selisih {off:+.0f}°)"
            koreksi[s["uid"]] = round(off)
        elif cocok1 < MIN_COCOK:
            kesimpulan = "arah tidak konsisten; cek sensor"
        else:
            kesimpulan = "layak"
            koreksi[s["uid"]] = round(off)
        print(f"{s['nama']:8s} {len(w):9d} {tenang:7.0%} {off:+8.0f}° {cocok0:13.0%} {cocok1:15.0%} "
              f"{teks_tetangga:>24s}  {kesimpulan}")
    if koreksi:
        print("\nDugaan koreksi arah (verifikasi dulu di lapangan sebelum dipakai):")
        print("  " + ", ".join(f'"{k}": {v}' for k, v in koreksi.items()))


if __name__ == "__main__":
    main()
