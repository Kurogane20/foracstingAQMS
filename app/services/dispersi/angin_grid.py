"""Grid angin prakiraan (Open-Meteo) untuk animasi arah dan kecepatan angin di peta web.

Satu permintaan multi-titik ke Open-Meteo untuk grid teratur REGIONAL: kotak yang menutupi stasiun dan
sumber debu diperlebar TEPI_DEG (±110 km) ke segala arah, supaya peta warna kecepatan angin
menunjukkan pola kawasan (darat–laut, Selat Makassar) seperti peta BMKG/Windy, bukan satu warna di
area tambang. Langkah LANGKAH_DEG 0,25° sesuai resolusi model (±9–25 km); Open-Meteo menghitung tiap
titik sebagai satu panggilan (±130 titik per jam bila ada yang membuka peta). Hasil disimpan per jam UTC.

Arah diputar angin.putar_era5_deg (koreksi bias arah model, sama dengan peta dispersi). Komponen
(u, v) dalam m/s ke arah angin BERTIUP (u ke timur, v ke utara), bukan arah asal.
"""
from __future__ import annotations

import math
import threading
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np

from app.services.dispersi import meteo, parameter, sumber

LANGKAH_DEG = 0.25
TEPI_DEG = 1.0
WITA = timezone(timedelta(hours=8))

_SIMPAN: dict[tuple, dict] = {}
_KUNCI = threading.Lock()


def batas_area(fitur: list[dict] | None = None) -> tuple[float, float, float, float]:
    """(lat_min, lat_maks, lon_min, lon_maks) yang menutupi stasiun dan semua sumber debu."""
    if fitur is None:
        p = parameter.DATA_DIR / "sumber.geojson"
        fitur = sumber.muat_geojson(p) if p.exists() else []
    lat = [s["lat"] for s in sumber.STASIUN]
    lon = [s["lon"] for s in sumber.STASIUN]

    def kumpul(c):
        if isinstance(c, (list, tuple)) and c and isinstance(c[0], (int, float)):
            lon.append(float(c[0]))
            lat.append(float(c[1]))
        elif isinstance(c, (list, tuple)):
            for x in c:
                kumpul(x)

    for f in fitur:
        kumpul((f.get("geometry") or {}).get("coordinates") or [])
    return min(lat) - TEPI_DEG, max(lat) + TEPI_DEG, min(lon) - TEPI_DEG, max(lon) + TEPI_DEG


def titik_grid(batas: tuple[float, float, float, float], langkah: float = LANGKAH_DEG):
    """Titik grid baris demi baris dari selatan ke utara, tiap baris barat ke timur."""
    la0, la1, lo0, lo1 = batas
    ny = int(math.ceil((la1 - la0) / langkah)) + 1
    nx = int(math.ceil((lo1 - lo0) / langkah)) + 1
    lats = [round(la0 + i * langkah, 4) for i in range(ny)]
    lons = [round(lo0 + j * langkah, 4) for j in range(nx)]
    return lats, lons


def uv(kecepatan: float, arah_asal_deg: float) -> tuple[float, float]:
    """Kecepatan + arah ASAL meteorologi → (u ke timur, v ke utara) arah angin bertiup."""
    r = math.radians(arah_asal_deg)
    return -kecepatan * math.sin(r), -kecepatan * math.cos(r)


def _ambil_open_meteo(lats: list[float], lons: list[float], klien: httpx.Client | None = None) -> list[dict]:
    titik_lat = [la for la in lats for _ in lons]
    titik_lon = [lo for _ in lats for lo in lons]
    params = {"latitude": ",".join(f"{x:.4f}" for x in titik_lat),
              "longitude": ",".join(f"{x:.4f}" for x in titik_lon),
              "hourly": "wind_speed_10m,wind_direction_10m", "wind_speed_unit": "ms",
              "timezone": "UTC", "timeformat": "unixtime", "past_days": 1, "forecast_days": 2}
    c = klien or httpx.Client(timeout=60.0)
    try:
        r = c.get(meteo.PRAKIRAAN_URL, params=params)
        r.raise_for_status()
        d = r.json()
        return d if isinstance(d, list) else [d]
    finally:
        if klien is None:
            c.close()


def susun(data: list[dict], lats: list[float], lons: list[float], jam_unix: list[int], putar_deg: float,
          label: list[str]) -> dict:
    """Respons API dari jawaban Open-Meteo (satu objek per titik, urutan sama dengan titik_grid)."""
    if len(data) != len(lats) * len(lons):
        raise ValueError(f"Open-Meteo menjawab {len(data)} titik, diminta {len(lats) * len(lons)}")
    indeks = [{int(t): i for i, t in enumerate(d["hourly"]["time"])} for d in data]
    frames = []
    for j, lab in zip(jam_unix, label):
        u_all, v_all, kec = [], [], []
        for d, idx in zip(data, indeks):
            i = idx.get(j)
            s = d["hourly"]["wind_speed_10m"][i] if i is not None else None
            a = d["hourly"]["wind_direction_10m"][i] if i is not None else None
            if s is None or a is None:
                u_all.append(None)
                v_all.append(None)
                continue
            u, v = uv(float(s), (float(a) + putar_deg) % 360.0)
            u_all.append(round(u, 2))
            v_all.append(round(v, 2))
            kec.append(float(s))
        if not kec:
            continue
        frames.append({"label": lab, "unix": j, "u": u_all, "v": v_all,
                       "kecepatan_maks": round(max(kec), 2), "kecepatan_rata": round(float(np.mean(kec)), 2)})
    return {"sumber": "Open-Meteo prakiraan (model terbaik untuk lokasi)", "putar_arah_deg": putar_deg,
            "lat0": lats[0], "lon0": lons[0], "dlat": LANGKAH_DEG, "dlon": LANGKAH_DEG,
            "ny": len(lats), "nx": len(lons), "satuan": "m/s, arah angin bertiup (u timur, v utara)",
            "frames": frames}


def grid_prakiraan(jam_ke_depan: list[int] | None = None, sekarang: datetime | None = None,
                   klien: httpx.Client | None = None) -> dict:
    """Grid angin untuk jam sekarang s.d. H+n (jam UTC berjalan), disimpan per jam."""
    jam_ke_depan = sorted(set(jam_ke_depan if jam_ke_depan is not None else range(7)))
    jam0 = int((sekarang or datetime.now(timezone.utc)).replace(minute=0, second=0, microsecond=0).timestamp())
    putar = float(parameter.muat_parameter().get("angin", {}).get("putar_era5_deg", 0.0) or 0.0)
    kunci = (jam0, putar, tuple(jam_ke_depan))
    with _KUNCI:
        if kunci in _SIMPAN:
            return _SIMPAN[kunci]
        lats, lons = titik_grid(batas_area())
        data = _ambil_open_meteo(lats, lons, klien)
        jam = [jam0 + 3600 * h for h in jam_ke_depan]
        label = [("Sekarang " if h == 0 else f"H+{h} ") + datetime.fromtimestamp(j, WITA).strftime("%H:%M") + " WITA"
                 for h, j in zip(jam_ke_depan, jam)]
        hasil = susun(data, lats, lons, jam, putar, label)
        for k in [k for k in _SIMPAN if k[0] != jam0]:
            del _SIMPAN[k]
        _SIMPAN[kunci] = hasil
        return hasil
