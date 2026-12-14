"""Grid kualitas udara regional (model CAMS global lewat Open-Meteo) untuk peta indeks di web.

Model CAMS global beresolusi ±0,4° (±45 km) dan TIDAK memuat sumber debu tambang: ia menggambarkan
latar regional (asap kebakaran hutan/lahan, kabut, angkutan jarak jauh), bukan debu tambang. Grid
mengikuti area regional grid angin (angin_grid.batas_area) dengan langkah LANGKAH_DEG.

Untuk tiap jam bingkai dihitung rata-rata 24 jam ke belakang (jam t-23..t) PM10 dan PM2.5, karena
ISPU PM menurut PermenLHK 14/2020 memakai rata-rata 24 jam; nilai per jam ikut dikirim sebagai info.
Konversi ke ISPU dilakukan di web (satu tempat rumus).
"""
from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone

import httpx

from app.services.dispersi import angin_grid

KUALITAS_UDARA_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
LANGKAH_DEG = 0.4
MIN_JAM_24 = 18          # rata-rata 24 jam hanya bila ≥ 18 dari 24 jam ada nilainya
WITA = timezone(timedelta(hours=8))

_SIMPAN: dict[tuple, dict] = {}
_KUNCI = threading.Lock()


def _ambil(lats: list[float], lons: list[float], klien: httpx.Client | None = None) -> list[dict]:
    params = {"latitude": ",".join(f"{la:.4f}" for la in lats for _ in lons),
              "longitude": ",".join(f"{lo:.4f}" for _ in lats for lo in lons),
              "hourly": "pm10,pm2_5", "domains": "cams_global", "timezone": "UTC", "timeformat": "unixtime",
              "past_days": 1, "forecast_days": 2}
    c = klien or httpx.Client(timeout=60.0)
    try:
        r = c.get(KUALITAS_UDARA_URL, params=params)
        r.raise_for_status()
        d = r.json()
        return d if isinstance(d, list) else [d]
    finally:
        if klien is None:
            c.close()


def rata_24(seri: dict[int, float | None], jam: int) -> float | None:
    """Rata-rata jam jam-23h..jam; None bila kurang dari MIN_JAM_24 nilai."""
    nilai = [v for h in range(24) if (v := seri.get(jam - 3600 * h)) is not None]
    return round(sum(nilai) / len(nilai), 1) if len(nilai) >= MIN_JAM_24 else None


def susun(data: list[dict], lats: list[float], lons: list[float], jam_unix: list[int], label: list[str]) -> dict:
    if len(data) != len(lats) * len(lons):
        raise ValueError(f"Open-Meteo menjawab {len(data)} titik, diminta {len(lats) * len(lons)}")
    seri = []
    for d in data:
        h = d["hourly"]
        seri.append({k: {int(t): v for t, v in zip(h["time"], h[k])} for k in ("pm10", "pm2_5")})
    frames = []
    for j, lab in zip(jam_unix, label):
        f = {"label": lab, "unix": j, "pm10_24j": [], "pm25_24j": [], "pm10": [], "pm25": []}
        for s in seri:
            f["pm10_24j"].append(rata_24(s["pm10"], j))
            f["pm25_24j"].append(rata_24(s["pm2_5"], j))
            f["pm10"].append(s["pm10"].get(j))
            f["pm25"].append(s["pm2_5"].get(j))
        if any(v is not None for v in f["pm25_24j"] + f["pm10_24j"]):
            frames.append(f)
    return {"sumber": "CAMS global (Copernicus) lewat Open-Meteo, ±45 km; tanpa sumber debu tambang",
            "lat0": lats[0], "lon0": lons[0], "dlat": LANGKAH_DEG, "dlon": LANGKAH_DEG,
            "ny": len(lats), "nx": len(lons), "satuan": "µg/m³", "frames": frames}


def grid_prakiraan(jam_ke_depan: list[int] | None = None, sekarang: datetime | None = None,
                   klien: httpx.Client | None = None) -> dict:
    """Grid PM regional jam sekarang s.d. H+n (jam UTC berjalan), disimpan per jam."""
    jam_ke_depan = sorted(set(jam_ke_depan if jam_ke_depan is not None else range(7)))
    jam0 = int((sekarang or datetime.now(timezone.utc)).replace(minute=0, second=0, microsecond=0).timestamp())
    kunci = (jam0, tuple(jam_ke_depan))
    with _KUNCI:
        if kunci in _SIMPAN:
            return _SIMPAN[kunci]
        lats, lons = angin_grid.titik_grid(angin_grid.batas_area(), LANGKAH_DEG)
        data = _ambil(lats, lons, klien)
        jam = [jam0 + 3600 * h for h in jam_ke_depan]
        label = [("Sekarang " if h == 0 else f"H+{h} ") + datetime.fromtimestamp(j, WITA).strftime("%H:%M") + " WITA"
                 for h, j in zip(jam_ke_depan, jam)]
        hasil = susun(data, lats, lons, jam, label)
        for k in [k for k in _SIMPAN if k[0] != jam0]:
            del _SIMPAN[k]
        _SIMPAN[kunci] = hasil
        return hasil
