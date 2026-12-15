"""Cuaca per jam untuk model dispersi v2.

Angin utama: ERA5 dari arsip Open-Meteo, diambil per lokasi stasiun dan disimpan
di cache (data dihitung ulang tanpa mengunduh lagi). Hujan: penakar ARG milik
klien per segmen bila tersedia (lihat scripts/dispersi_impor_hujan.py), dengan
ERA5 sebagai cadangan. Fungsi `jam_layak` memutuskan jam mana yang boleh masuk
inversi.
"""
from __future__ import annotations

import csv
import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx

from app.services.dispersi import fisika

ARSIP_URL = "https://archive-api.open-meteo.com/v1/archive"
VARIABEL = "wind_speed_10m,wind_direction_10m,cloud_cover,shortwave_radiation,precipitation,temperature_2m,is_day"


def ambil_era5(lat: float, lon: float, mulai: date, selesai: date, cache_dir: Path | None = None,
               klien: httpx.Client | None = None) -> dict[int, dict]:
    """Cuaca per jam {unix_jam_utc: {...}} dari arsip ERA5 Open-Meteo, dengan cache."""
    cache = None
    if cache_dir:
        cache = Path(cache_dir) / f"era5_{lat:.3f}_{lon:.3f}_{mulai}_{selesai}.json"
        if cache.exists():
            with open(cache, encoding="utf-8") as fh:
                return {int(k): v for k, v in json.load(fh).items()}
    params = {"latitude": lat, "longitude": lon, "start_date": str(mulai), "end_date": str(selesai),
              "hourly": VARIABEL, "wind_speed_unit": "ms", "timezone": "UTC"}
    c = klien or httpx.Client(timeout=120.0)
    try:
        r = c.get(ARSIP_URL, params=params)
        r.raise_for_status()
        h = r.json()["hourly"]
    finally:
        if klien is None:
            c.close()
    hasil = _urai_per_jam(h)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "w", encoding="utf-8") as fh:
            json.dump(hasil, fh)
    return hasil


PRAKIRAAN_URL = "https://api.open-meteo.com/v1/forecast"


def _urai_per_jam(h: dict) -> dict[int, dict]:
    hasil: dict[int, dict] = {}
    for i, t in enumerate(h["time"]):
        u, d = h["wind_speed_10m"][i], h["wind_direction_10m"][i]
        if u is None or d is None:
            continue
        jam = int(datetime.fromisoformat(t).replace(tzinfo=timezone.utc).timestamp())
        hasil[jam] = {
            "u10": float(u), "arah": float(d),
            "awan": float(h["cloud_cover"][i] if h["cloud_cover"][i] is not None else 50.0),
            "radiasi": float(h["shortwave_radiation"][i] or 0.0),
            "hujan": float(h["precipitation"][i] or 0.0),
            "suhu_k": float(h["temperature_2m"][i] if h["temperature_2m"][i] is not None else 27.0) + 273.15,
            "siang": bool(h["is_day"][i]),
        }
    return hasil


def ambil_prakiraan(lat: float, lon: float, klien: httpx.Client | None = None) -> dict[int, dict]:
    """Cuaca per jam 24 jam terakhir hingga 2 hari ke depan (model prakiraan Open-Meteo)."""
    params = {"latitude": lat, "longitude": lon, "hourly": VARIABEL, "wind_speed_unit": "ms",
              "timezone": "UTC", "past_days": 1, "forecast_days": 2}
    c = klien or httpx.Client(timeout=30.0)
    try:
        r = c.get(PRAKIRAAN_URL, params=params)
        r.raise_for_status()
        return _urai_per_jam(r.json()["hourly"])
    finally:
        if klien is None:
            c.close()


def muat_hujan_segmen(path: Path) -> dict[int, dict[int, float]]:
    """{segmen: {unix_jam_utc: mm}} dari CSV hasil impor ARG."""
    out: dict[int, dict[int, float]] = {}
    if not Path(path).exists():
        return out
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out.setdefault(int(r["segmen"]), {})[int(r["jam_unix"])] = float(r["hujan_mm"])
    return out


def lengkapi(met: dict, par: dict) -> dict:
    """Tambahkan kelas stabilitas ke satu jam cuaca."""
    m = dict(met)
    skema = fisika.kelas_stabilitas_deck if par.get("skema_stabilitas") == "deck" else fisika.kelas_stabilitas
    kelas = skema(m["u10"], m["radiasi"], m["awan"], m["siang"])
    batas = par.get("kelas_paling_stabil", "F")
    m["kelas"] = min(kelas, batas)       # "A" < … < "F": kelas lebih stabil dari batas dipotong ke batas
    return m


def jam_layak(jam_unix: int, met: dict, hujan_segmen: dict[int, float] | None, par: dict) -> str | None:
    """None bila jam boleh dipakai inversi; selain itu alasan penolakannya."""
    if met["u10"] < par["angin_tenang_m_s"]:
        return "angin_tenang"
    jam_lokal = ((jam_unix // 3600) + par["utc_offset_jam"]) % 24
    if jam_lokal in par["jam_dikecualikan_lokal"]:
        return "jam_peledakan"
    batas = par["hujan_mm_per_jam"]
    if hujan_segmen:
        h0, h1 = hujan_segmen.get(jam_unix), hujan_segmen.get(jam_unix - 3600)
        if h0 is not None or h1 is not None:
            if max(h0 or 0.0, h1 or 0.0) >= batas:
                return "hujan"
            return None
    if met["hujan"] >= batas:
        return "hujan"
    return None


def urai_koreksi(koreksi, utc_offset_jam: int = 8) -> list[tuple[float, float, float]]:
    """Koreksi arah satu stasiun → [(unix mulai, unix selesai eksklusif, derajat)], urut waktu.

    koreksi: satu angka (berlaku selamanya) atau daftar periode
    [{"mulai": "2026-11-24", "selesai": "2026-12-31", "derajat": 10}, ...]. Tanggal WITA dan inklusif;
    "mulai"/"selesai" yang tidak diisi berarti tanpa batas. Periode tidak boleh bertumpuk."""
    if isinstance(koreksi, (int, float)) and not isinstance(koreksi, bool):
        return [(-math.inf, math.inf, float(koreksi))]
    if not isinstance(koreksi, (list, tuple)):
        raise ValueError(f"koreksi arah harus angka atau daftar periode, bukan {koreksi!r}")

    def unix(tanggal, tambah_hari: int) -> float:
        t = date.fromisoformat(str(tanggal)) + timedelta(days=tambah_hari)
        return datetime(t.year, t.month, t.day, tzinfo=timezone.utc).timestamp() - utc_offset_jam * 3600

    out = []
    for p in koreksi:
        asing = set(p) - {"mulai", "selesai", "derajat"}
        if asing or p.get("derajat") is None:
            raise ValueError(f"periode koreksi arah tidak dikenali: {p!r} (kunci: mulai, selesai, derajat)")
        a = unix(p["mulai"], 0) if p.get("mulai") else -math.inf
        b = unix(p["selesai"], 1) if p.get("selesai") else math.inf
        if a >= b:
            raise ValueError(f"periode koreksi arah terbalik: {p!r}")
        out.append((a, b, float(p["derajat"])))
    out.sort()
    for x, y in zip(out, out[1:]):
        if y[0] < x[1]:
            raise ValueError(f"periode koreksi arah bertumpuk: {koreksi!r}")
    return out


def teks_koreksi(koreksi) -> str:
    """Ringkasan koreksi untuk laporan, mis. "+130° s.d. 2026-11-21; +0° mulai 2026-11-24"."""
    if not isinstance(koreksi, (list, tuple)):
        return f"{float(koreksi):+.0f}°"
    return "; ".join(" ".join([f"{float(p['derajat']):+.0f}°"] + ([f"mulai {p['mulai']}"] if p.get("mulai") else [])
                              + ([f"s.d. {p['selesai']}"] if p.get("selesai") else [])) for p in koreksi)


def pakai_angin_aqms(met_st: dict[int, dict], obs_st: dict[int, dict], koreksi_deg,
                     tinggi_m: float, utc_offset_jam: int = 8) -> tuple[dict[int, dict], int]:
    """Ganti angin ERA5 dengan angin AQMS pada jam yang punya data angin AQMS.

    Arah dikoreksi selisih orientasi sensor (penanda utara sensor angin); kecepatan dinaikkan dari tinggi
    anemometer ke 10 m dengan eksponen netral 0,15. Radiasi, awan, suhu, dan
    hujan tetap dari ERA5. koreksi_deg: angka atau daftar periode (urai_koreksi); jam di luar
    semua periode tetap memakai ERA5. Hasil: (cuaca baru, jumlah jam yang diganti).
    """
    periode = urai_koreksi(koreksi_deg, utc_offset_jam)
    baru, n = dict(met_st), 0
    for jam, o in obs_st.items():
        if "angin_u" not in o or jam not in met_st:
            continue
        derajat = next((d for a, b, d in periode if a <= jam < b), None)
        if derajat is None:
            continue
        m = dict(met_st[jam])
        m["u10"] = float(o["angin_u"]) * (10.0 / max(tinggi_m, 1.0)) ** 0.15
        m["arah"] = (float(o["angin_arah"]) + derajat) % 360.0
        m["sumber_angin"] = "aqms"
        baru[jam] = m
        n += 1
    return baru, n


def angin_per_segmen(stasiun: list[dict], met: dict, obs: dict, pakai_aqms: bool) -> tuple[dict, dict]:
    """Cuaca rata-rata per segmen seperti script tenaga ahli (build_meteo), dipakai semua stasiun segmen itu.

    Tiap stasiun memakai angin AQMS jam itu bila kecepatan dan arahnya ada, selain itu ERA5. Lalu per segmen:
    kecepatan dirata-rata aritmetika, arah secara vektor satuan. Angin AQMS dipakai mentah: arah tanpa
    koreksi orientasi dan kecepatan tanpa konversi ke 10 m. Hasil: (cuaca, jam AQMS per stasiun)."""
    n_aqms = {s["uid"]: 0 for s in stasiun}
    out: dict = {}
    for seg in sorted({s["segmen"] for s in stasiun}):
        anggota = [s["uid"] for s in stasiun if s["segmen"] == seg]
        per_jam = {}
        for jam in sorted({j for u in anggota for j in met.get(u, {})}):
            us, arah, dasar = [], [], []
            for uid in anggota:
                m = met.get(uid, {}).get(jam)
                if m is None:
                    continue
                o = obs.get(uid, {}).get(jam) or {}
                if pakai_aqms and o.get("angin_u") is not None and o.get("angin_arah") is not None:
                    us.append(float(o["angin_u"])); arah.append(float(o["angin_arah"]))
                    n_aqms[uid] += 1
                else:
                    us.append(m["u10"]); arah.append(m["arah"])
                dasar.append(m)
            s = sum(math.sin(math.radians(a)) for a in arah)
            c = sum(math.cos(math.radians(a)) for a in arah)
            if math.hypot(s, c) / len(arah) <= 1e-9:
                continue                                    # arah saling meniadakan: tidak terdefinisi
            rata = {k: sum(m[k] for m in dasar) / len(dasar) for k in ("awan", "radiasi", "hujan", "suhu_k")}
            per_jam[jam] = {**dasar[0], **rata, "u10": sum(us) / len(us), "arah": rata_arah(arah)}
        for uid in anggota:
            out[uid] = per_jam
    return out, n_aqms


def putar_arah(met_st: dict[int, dict], derajat: float) -> dict[int, dict]:
    """Putar arah angin model (ERA5/Open-Meteo) sebesar `derajat` searah jarum jam; jam dengan angin
    terukur AQMS (sumber_angin = "aqms") tidak diubah. derajat 0 → data dikembalikan apa adanya."""
    if not derajat:
        return met_st
    return {j: (m if m.get("sumber_angin") == "aqms" else {**m, "arah": (m["arah"] + derajat) % 360.0})
            for j, m in met_st.items()}


def rata_arah(arah_deg, bobot=None) -> float:
    """Rata-rata arah angin secara vektor (derajat)."""
    s = c = 0.0
    for i, d in enumerate(arah_deg):
        w = 1.0 if bobot is None else bobot[i]
        s += w * math.sin(math.radians(d))
        c += w * math.cos(math.radians(d))
    return (math.degrees(math.atan2(s, c)) + 360.0) % 360.0
