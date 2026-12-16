"""Saringan mutu data sensor AQMS untuk inversi dan uji pola.

Tiga lapis:
1. Baris estimasi (`t_loggers.sumber_data = 'estimasi'`, isian server saat logger tidak mengirim)
   dibuang SEBELUM dirata-rata per jam: di app.db.get_hourly_pm dan ekspor_csv.per_jam_dari_csv.
2. PM hasil hitungan logger, bukan ukuran: mode RK300 logger menulis PM10 = TSP × acak(0,3–0,4) dan
   PM2.5 = TSP × acak(0,1–0,2). Pembaca data menghitung baris per jam yang cocok rumus ini
   (`n_pm_rumus`); bila porsinya ≥ PORSI_PM_RUMUS, PM jam itu dibuang (TSP tetap). Di stasiun yang
   PM-nya diukur, kecocokan kebetulan 0–2 % baris per hari, sedangkan periode hitungan 85–100 %.
   Ditemukan Mei–Nov 2026 di 10 stasiun (mis. AQI02B/03B terus-menerus, AQI01G sampai 10 Nov).
3. Simulasi logger (DIKECUALIKAN): TSP juga acak, jadi seluruh jam dibuang. Ditemukan dari pola
   nilai; payload logger tidak punya penanda simulasi, jadi daftar ini diperbarui bila ada periode baru.
   Daftar yang sama memuat dugaan gangguan sensor; di sana hanya polutan yang terganggu yang dibuang.
   Data di basis data dan dasbor tidak diubah.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import NamedTuple

POLUTAN = ("pm25", "pm10", "tsp")
PM = ("pm25", "pm10")
PORSI_PM_RUMUS = 0.2


def cocok_rumus_pm(pm25: float, pm10: float, tsp: float) -> bool:
    """PM satu baris cocok dengan rumus logger RK300 (sama dengan kueri app.db.get_hourly_pm)."""
    return tsp > 0 and tsp * 0.299 <= pm10 <= tsp * 0.401 and tsp * 0.099 <= pm25 <= tsp * 0.201


class Pengecualian(NamedTuple):
    uid: str
    mulai: datetime                 # UTC, inklusif
    selesai: datetime | None        # UTC, eksklusif; None = masih berlangsung
    polutan: tuple[str, ...]        # polutan yang dibuang; semua = seluruh jam dibuang
    alasan: str


def _utc(*a: int) -> datetime:
    return datetime(*a, tzinfo=timezone.utc)


# Batas simulasi dibulatkan ke hari (UTC), gangguan sensor ke jam, mencakup seluruh periode.
DIKECUALIKAN: list[Pengecualian] = [
    Pengecualian("AQI06B", _utc(2026, 10, 26), _utc(2026, 11, 28), POLUTAN,
                 "simulasi logger 26 Okt ±15:00 – 27 Nov ±12:00 WITA: TSP seragam 30–200, PM = TSP × faktor acak"),
    Pengecualian("AQI05S", _utc(2026, 11, 2), _utc(2026, 11, 18), POLUTAN,
                 "simulasi logger 2 Nov 21:29 – 17 Nov ±13:00 WITA (pola sama dengan AQI06B)"),
    # Dugaan dari pola data, belum dikonfirmasi tim lapangan. TSP melonjak dari ±10 ke > 1.600 dalam
    # hitungan menit dan bertahan, sementara PM10 tetap ±5.
    Pengecualian("AQI05S", _utc(2026, 12, 4, 23), _utc(2026, 12, 5, 8), ("tsp",),
                 "dugaan gangguan sensor TSP 5 Des ±07:45–15:35 WITA: TSP jam 1.562–3.279, PM10 ±5"),
    Pengecualian("AQI05S", _utc(2026, 12, 6, 4), _utc(2026, 12, 8, 5), ("tsp",),
                 "dugaan gangguan sensor TSP 6 Des ±12:55 – 8 Des ±12:45 WITA: TSP jam 1.290–2.259, PM10 ±4"),
]


def saring(obs: dict[str, dict[int, dict]],
           daftar: list[Pengecualian] | None = None) -> tuple[dict[str, dict[int, dict]], list[dict]]:
    """Buang jam/polutan yang tercantum di `daftar` (bawaan DIKECUALIKAN), lalu PM jam yang
    ≥ PORSI_PM_RUMUS barisnya cocok rumus logger (butuh kunci "n" dan "n_pm_rumus").

    obs: {uid: {jam_unix: {"pm25", "pm10", "tsp", "n", "n_pm_rumus", ...}}}. Jam yang semua
    polutannya dibuang dihapus; selain itu hanya kunci polutannya yang dihapus (pembaca memakai
    .get(polutan) → None → dilewati). Hasil: (obs baru, ringkasan per aturan yang mengenai data).
    """
    daftar = DIKECUALIKAN if daftar is None else daftar
    hasil = {uid: dict(o) for uid, o in obs.items()}
    ringkasan = []
    for p in daftar:
        o = hasil.get(p.uid)
        if not o:
            continue
        a = int(p.mulai.timestamp())
        b = int(p.selesai.timestamp()) if p.selesai else None
        kena = [j for j in o if j >= a and (b is None or j < b)]
        if not kena:
            continue
        semua = set(POLUTAN) <= set(p.polutan)
        for j in kena:
            if semua:
                del o[j]
            else:
                o[j] = {k: v for k, v in o[j].items() if k not in p.polutan}
        ringkasan.append({"uid": p.uid, "mulai": p.mulai.isoformat(),
                          "selesai": p.selesai.isoformat() if p.selesai else None,
                          "polutan": "semua" if semua else list(p.polutan), "jam": len(kena), "alasan": p.alasan})
    for uid, o in hasil.items():
        kena = sorted(j for j, v in o.items()
                      if v.get("n") and v.get("n_pm_rumus", 0) >= PORSI_PM_RUMUS * v["n"] and any(k in v for k in PM))
        if not kena:
            continue
        for j in kena:
            o[j] = {k: v for k, v in o[j].items() if k not in PM}
        ringkasan.append({"uid": uid, "mulai": datetime.fromtimestamp(kena[0], timezone.utc).isoformat(),
                          "selesai": datetime.fromtimestamp(kena[-1] + 3600, timezone.utc).isoformat(),
                          "polutan": list(PM), "jam": len(kena), "otomatis": True,
                          "alasan": f"PM cocok rumus logger TSP × faktor (≥{PORSI_PM_RUMUS:.0%} baris per jam)"})
    return {uid: o for uid, o in hasil.items() if o}, ringkasan
