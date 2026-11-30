"""Agregasi per jam dari ekspor data AQMS per menit (dipakai skrip luring)."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from app.services.dispersi.mutu_data import cocok_rumus_pm

# Naikkan bila aturan agregasi berubah, agar cache lama dihitung ulang.
VERSI_CACHE = 3   # 2: baris estimasi dibuang; 3: hitung n_pm_rumus


def per_jam_dari_csv(path: Path, cache: Path, min_lengkap: float) -> dict[int, dict]:
    """Rata-rata per jam dari ekspor per menit; baris bernilai 0 dan baris estimasi
    (kolom sumber_data = 'estimasi') dianggap tidak valid."""
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        with open(cache, encoding="utf-8") as fh:
            isi = json.load(fh)
        if isinstance(isi, dict) and isi.get("versi") == VERSI_CACHE and isi.get("min_lengkap") == min_lengkap:
            return {int(k): v for k, v in isi["jam"].items()}
    acc = defaultdict(lambda: {"n": 0, "pm25": 0.0, "pm10": 0.0, "tsp": 0.0, "nw": 0, "ue": 0.0, "un": 0.0, "us": 0.0,
                               "n_pm_rumus": 0})
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                if (r.get("sumber_data") or "").strip().lower() == "estimasi":
                    continue
                tsp = float(r["tsp"] or 0)
                if tsp <= 0:
                    continue
                jam = int(r["datetime_unix"]) // 3600 * 3600
                a = acc[jam]
                a["n"] += 1
                a["tsp"] += tsp
                pm10, pm25 = float(r["pm_10"] or 0), float(r["pm_25"] or 0)
                a["pm10"] += pm10
                a["pm25"] += pm25
                a["n_pm_rumus"] += cocok_rumus_pm(pm25, pm10, tsp)
                ws, wd = float(r.get("wind_speed") or 0), float(r.get("wind_dir") or 0)
                if ws > 0 or wd > 0:
                    a["nw"] += 1
                    a["us"] += ws
                    a["ue"] += ws * math.sin(math.radians(wd))
                    a["un"] += ws * math.cos(math.radians(wd))
            except (ValueError, KeyError):
                continue
    if not acc:
        return {}
    tipikal = float(np.median([a["n"] for a in acc.values()]))
    hasil = {}
    for jam, a in acc.items():
        if a["n"] < min_lengkap * tipikal:
            continue
        d = {p: a[p] / a["n"] for p in ("pm25", "pm10", "tsp")}
        d["n"], d["n_pm_rumus"] = a["n"], a["n_pm_rumus"]
        if a["nw"] >= 0.5 * a["n"]:
            d["angin_u"] = a["us"] / a["nw"]
            d["angin_arah"] = (math.degrees(math.atan2(a["ue"], a["un"])) + 360) % 360
        hasil[jam] = d
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "w", encoding="utf-8") as fh:
        json.dump({"versi": VERSI_CACHE, "min_lengkap": min_lengkap, "jam": hasil}, fh)
    return hasil
