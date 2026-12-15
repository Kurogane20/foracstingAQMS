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


# ── Agregasi deck tenaga ahli: blok 10 menit → jam (kml_to_multisegmen.aggregate_aqms) ──

VERSI_CACHE_BLOK = 1


def jam_dari_blok(blok: dict[int, dict], min_data: int, min_blok: int = 4) -> dict[int, dict]:
    """Blok 10 menit → rata-rata jam. Blok sah bila datanya ≥ min_data; jam sah bila ≥ min_blok dari 6 blok sah.

    blok: {unix_blok: {"n", "tsp", "pm10", "pm25" (jumlah), "n_pm_rumus", "nw", "us" (banyak dan jumlah
    kecepatan, termasuk 0), "na", "ss", "sc" (banyak, jumlah sin, jumlah cos arah; kecepatan 0 tidak ikut)}}.
    Debu dan angin dinilai terpisah: jam berangin tanpa debu sah tetap disimpan (tanpa kunci polutan)."""
    jam: dict[int, list] = defaultdict(list)
    for b, v in blok.items():
        jam[b // 3600 * 3600].append(v)
    hasil = {}
    for j, vs in sorted(jam.items()):
        d: dict = {}
        debu = [v for v in vs if v["n"] >= min_data]
        if len(debu) >= min_blok:
            for p in ("pm25", "pm10", "tsp"):
                d[p] = sum(v[p] / v["n"] for v in debu) / len(debu)
            d["n"], d["n_pm_rumus"] = sum(v["n"] for v in vs), sum(v["n_pm_rumus"] for v in vs)
        laju = [v["us"] / v["nw"] for v in vs if v["nw"] >= min_data]
        arah = [math.atan2(v["ss"], v["sc"]) for v in vs if v["na"] and math.hypot(v["ss"], v["sc"]) / v["na"] > 1e-9]
        if len(laju) >= min_blok and len(arah) >= min_blok:
            s, c = sum(map(math.sin, arah)) / len(arah), sum(map(math.cos, arah)) / len(arah)
            if math.hypot(s, c) > 1e-9:
                d["angin_u"] = sum(laju) / len(laju)
                d["angin_arah"] = (math.degrees(math.atan2(s, c)) + 360.0) % 360.0
        if d:
            hasil[j] = d
    return hasil


def per_jam_blok_dari_csv(path: Path, cache: Path) -> dict[int, dict]:
    """Seperti per_jam_dari_csv, tetapi dengan aturan deck (slide 12): blok 10 menit sah bila ≥ 50% data,
    jam sah bila ≥ 4 dari 6 blok. Kolom debu tetap yang MENTAH: kolom koreksi (bawaan script tenaga ahli)
    untuk PM2.5 dan PM10 praktis 0,15 dan 0,40 × TSP, jadi bukan informasi terpisah."""
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        isi = json.loads(cache.read_text(encoding="utf-8"))
        if isi.get("versi") == VERSI_CACHE_BLOK:
            return {int(k): v for k, v in isi["jam"].items()}
    nol = ("n", "tsp", "pm10", "pm25", "n_pm_rumus", "nw", "us", "na", "ss", "sc")
    acc: dict[int, dict] = defaultdict(lambda: dict.fromkeys(nol, 0))
    waktu = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                if (r.get("sumber_data") or "").strip().lower() == "estimasi":
                    continue
                t = int(r["datetime_unix"])
                a = acc[t // 600 * 600]
                waktu.append(t)
                tsp = float(r["tsp"] or 0)
                if tsp > 0:
                    pm10, pm25 = float(r["pm_10"] or 0), float(r["pm_25"] or 0)
                    a["n"] += 1
                    a["tsp"] += tsp
                    a["pm10"] += pm10
                    a["pm25"] += pm25
                    a["n_pm_rumus"] += cocok_rumus_pm(pm25, pm10, tsp)
                if r.get("wind_speed") not in (None, ""):
                    ws = float(r["wind_speed"])
                    if ws >= 0:
                        a["nw"] += 1
                        a["us"] += ws
                    if ws > 0 and r.get("wind_dir") not in (None, "") and 0 <= float(r["wind_dir"]) <= 360:
                        wd = math.radians(float(r["wind_dir"]))
                        a["na"] += 1
                        a["ss"] += math.sin(wd)
                        a["sc"] += math.cos(wd)
            except (ValueError, KeyError):
                continue
    if len(waktu) < 2:
        return {}
    dt = float(np.median(np.diff(np.unique(waktu))))
    hasil = jam_dari_blok(acc, max(1, math.ceil(0.5 * max(1, round(600.0 / dt)))))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"versi": VERSI_CACHE_BLOK, "jam": hasil}), encoding="utf-8")
    return hasil
