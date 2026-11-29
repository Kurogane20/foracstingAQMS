"""Agregasi per jam dari ekspor data AQMS per menit (dipakai skrip luring)."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def per_jam_dari_csv(path: Path, cache: Path, min_lengkap: float) -> dict[int, dict]:
    """Rata-rata per jam dari ekspor per menit; baris bernilai 0 dianggap tidak valid."""
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        with open(cache, encoding="utf-8") as fh:
            return {int(k): v for k, v in json.load(fh).items()}
    acc = defaultdict(lambda: {"n": 0, "pm25": 0.0, "pm10": 0.0, "tsp": 0.0, "nw": 0, "ue": 0.0, "un": 0.0, "us": 0.0})
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                tsp = float(r["tsp"] or 0)
                if tsp <= 0:
                    continue
                jam = int(r["datetime_unix"]) // 3600 * 3600
                a = acc[jam]
                a["n"] += 1
                a["tsp"] += tsp
                a["pm10"] += float(r["pm_10"] or 0)
                a["pm25"] += float(r["pm_25"] or 0)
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
        if a["nw"] >= 0.5 * a["n"]:
            d["angin_u"] = a["us"] / a["nw"]
            d["angin_arah"] = (math.degrees(math.atan2(a["ue"], a["un"])) + 360) % 360
        hasil[jam] = d
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "w", encoding="utf-8") as fh:
        json.dump(hasil, fh)
    return hasil
