"""Stasiun AQMS, peta sumber debu, dan pemecahannya menjadi elemen hitung.

Peta sumber dibaca dari GeoJSON (WGS84) hasil `scripts/dispersi_impor_sumber.py`.
Setiap fitur dipecah menjadi elemen sumber kecil:
  - poligon (pit, disposal, stockpile) → sel bujur sangkar, σy0 = sisi/4,3
    (setara sumber volume AERMOD);
  - garis (jalan angkut) → titik setiap `spasi_jalan_m`, σy0 = (lebar + 6 m)/2,15
    (EPA Haul Road Workgroup, 2012);
  - titik (crusher) → satu elemen kecil.
Fitur dikelompokkan per wilayah (segmen stasiun terdekat) dan jenis sumber; satu
kelompok punya satu laju emisi Q (g/s) yang dicari lewat inversi.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

M_PER_DEG_LAT = 110_574.0
M_PER_DEG_LON_EQ = 111_320.0

# Koordinat dari tabel klien "Koordinat Stasiun AQMS PT Berau Coal" (2026-11-12).
# Segmen mengikuti saran tenaga ahli; dipakai sebagai nama wilayah kelompok sumber.
STASIUN: list[dict] = [
    {"uid": "AQI04B", "nama": "AQ 04 B", "lat": 1.952306, "lon": 117.332889, "segmen": 1, "site": "Binungan"},
    {"uid": "AQI01S", "nama": "AQ 01 S", "lat": 2.162075, "lon": 117.411491, "segmen": 2, "site": "Sambarata"},
    {"uid": "AQI02S", "nama": "AQ 02 S", "lat": 2.178018, "lon": 117.455460, "segmen": 3, "site": "Sambarata"},
    {"uid": "AQI03S", "nama": "AQ 03 S", "lat": 2.179876, "lon": 117.461245, "segmen": 3, "site": "Sambarata"},
    {"uid": "AQI04S", "nama": "AQ 04 S", "lat": 2.179488, "lon": 117.462730, "segmen": 3, "site": "Sambarata"},
    {"uid": "AQI05S", "nama": "AQ 05 S", "lat": 2.180517, "lon": 117.463245, "segmen": 3, "site": "Sambarata"},
    {"uid": "AQI01B", "nama": "AQ 01 B", "lat": 2.144194, "lon": 117.463578, "segmen": 4, "site": "Binungan"},
    {"uid": "AQI02B", "nama": "AQ 02 B", "lat": 2.140000, "lon": 117.469917, "segmen": 4, "site": "Binungan"},
    {"uid": "AQI03B", "nama": "AQ 03 B", "lat": 2.146077, "lon": 117.460182, "segmen": 4, "site": "Binungan"},
    {"uid": "AQI05B", "nama": "AQ 05 B", "lat": 2.127769, "lon": 117.474403, "segmen": 4, "site": "Binungan"},
    {"uid": "AQI06B", "nama": "AQ 06 B", "lat": 2.144665, "lon": 117.456722, "segmen": 4, "site": "Binungan"},
    {"uid": "AQI01G", "nama": "AQ 01 G", "lat": 2.177525, "lon": 117.580689, "segmen": 5, "site": "Gurimbang"},
    {"uid": "AQI01L", "nama": "AQ 01 L", "lat": 2.213493, "lon": 117.602381, "segmen": 6, "site": "Lati"},
    {"uid": "AQI02L", "nama": "AQ 02 L", "lat": 2.217626, "lon": 117.600315, "segmen": 6, "site": "Lati"},
]


class Proyeksi:
    """Proyeksi datar lokal (ekuirektangular) di sekitar titik acuan.

    Untuk wilayah ±50 km di sekitar khatulistiwa, galat jaraknya jauh di bawah
    ukuran sel, sehingga tidak perlu pustaka proyeksi saat aplikasi berjalan.
    """

    def __init__(self, lat0: float, lon0: float):
        self.lat0, self.lon0 = lat0, lon0
        self.m_lon = M_PER_DEG_LON_EQ * math.cos(math.radians(lat0))

    def ke_meter(self, lat, lon):
        return (np.asarray(lon) - self.lon0) * self.m_lon, (np.asarray(lat) - self.lat0) * M_PER_DEG_LAT

    def ke_derajat(self, timur, utara):
        return self.lat0 + np.asarray(utara) / M_PER_DEG_LAT, self.lon0 + np.asarray(timur) / self.m_lon


@dataclass
class Kelompok:
    """Satu kelompok sumber dengan satu laju emisi Q."""
    kunci: str                      # mis. "segmen4:pit"
    wilayah: str                    # mis. "Segmen 4 (Binungan)"
    jenis: str
    fitur: list[str] = field(default_factory=list)
    timur: np.ndarray = None        # posisi elemen (m)
    utara: np.ndarray = None
    bobot: np.ndarray = None        # porsi emisi tiap elemen, jumlah = 1
    sy0: np.ndarray = None
    sz0: np.ndarray = None
    h: np.ndarray = None
    luas_ha: float = 0.0
    panjang_km: float = 0.0
    titik: int = 0
    jarak_min_km: float = 0.0       # jarak elemen terdekat ke stasiun mana pun
    z: np.ndarray = None            # elevasi tanah tiap elemen (m, dem.pasang); None = medan datar
    id_fitur: np.ndarray = None     # indeks fitur (ke `fitur`) tiap elemen
    cincin: list = None             # cincin luar tiap fitur (list array N×2 m); None untuk garis/titik
    pit: list = None                # geometri open pit per fitur (openpit.pasang); None = tanpa algoritme pit


def _di_dalam(px: np.ndarray, py: np.ndarray, cincin: np.ndarray) -> np.ndarray:
    """Uji titik-dalam-poligon (ray casting) tervektor."""
    dalam = np.zeros(px.shape, dtype=bool)
    x1, y1 = cincin[:-1, 0], cincin[:-1, 1]
    x2, y2 = cincin[1:, 0], cincin[1:, 1]
    for a, b, c, d in zip(x1, y1, x2, y2):
        if b == d:
            continue
        silang = ((b > py) != (d > py)) & (px < (c - a) * (py - b) / (d - b) + a)
        dalam ^= silang
    return dalam


def _pecah_poligon(cincin_list: list[np.ndarray], sel: float):
    luar, lubang = cincin_list[0], cincin_list[1:]
    x0, y0 = luar.min(axis=0)
    x1, y1 = luar.max(axis=0)
    xs = np.arange(x0 + sel / 2, x1, sel)
    ys = np.arange(y0 + sel / 2, y1, sel)
    if len(xs) == 0 or len(ys) == 0:
        c = luar[:-1].mean(axis=0)
        return np.array([c[0]]), np.array([c[1]])
    gx, gy = np.meshgrid(xs, ys)
    gx, gy = gx.ravel(), gy.ravel()
    m = _di_dalam(gx, gy, luar)
    for h in lubang:
        m &= ~_di_dalam(gx, gy, h)
    if not np.any(m):
        c = luar[:-1].mean(axis=0)
        return np.array([c[0]]), np.array([c[1]])
    return gx[m], gy[m]


def _pecah_garis(garis: np.ndarray, spasi: float):
    """Titik tengah potongan-potongan sepanjang `spasi`, dengan bobot panjang."""
    px, py, w = [], [], []
    for (ax, ay), (bx, by) in zip(garis[:-1], garis[1:]):
        L = math.hypot(bx - ax, by - ay)
        if L <= 0:
            continue
        n = max(1, int(round(L / spasi)))
        t = (np.arange(n) + 0.5) / n
        px.append(ax + t * (bx - ax))
        py.append(ay + t * (by - ay))
        w.append(np.full(n, L / n))
    if not px:
        return np.array([]), np.array([]), np.array([])
    return np.concatenate(px), np.concatenate(py), np.concatenate(w)


def muat_geojson(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)["features"]


def susun_kelompok(fitur: list[dict], proj: Proyeksi, par: dict, sel_m: float,
                   stasiun: list[dict] | None = None, semua: bool = False) -> list[Kelompok]:
    """Pecah fitur menjadi elemen dan kelompokkan per segmen stasiun terdekat × jenis.

    Fitur yang lebih jauh dari `radius_sumber_km` dari semua stasiun dilewati,
    kecuali `semua=True` (untuk peta). Di kelompok cpp_stockpile, emisi dibagi
    rata per luas antara stockpile dan crusher: satu crusher setara satu sel.
    """
    stasiun = stasiun or STASIUN
    se, sn = proj.ke_meter([s["lat"] for s in stasiun], [s["lon"] for s in stasiun])
    radius = par["radius_sumber_km"] * 1000.0
    lebar_sy0 = (par["lebar_jalan_m"] + 6.0) / 2.15
    kumpul: dict[str, dict] = {}

    for f in fitur:
        p = f["properties"]
        jenis = p["jenis"]
        geom = f["geometry"]
        par_j = par["jenis"][jenis]
        if geom["type"] in ("Polygon", "MultiPolygon"):
            polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
            ex, ey, luas, luar = [], [], 0.0, []
            for poly in polys:
                cincin = []
                for ring in poly:
                    a = np.asarray(ring, dtype=float)
                    x, y = proj.ke_meter(a[:, 1], a[:, 0])
                    cincin.append(np.column_stack([x, y]))
                luar.append(cincin[0])
                px, py = _pecah_poligon(cincin, sel_m)
                ex.append(px)
                ey.append(py)
                luas += abs(_luas(cincin[0])) - sum(abs(_luas(h)) for h in cincin[1:])
            ex, ey = np.concatenate(ex), np.concatenate(ey)
            w = np.full(len(ex), luas / len(ex))
            sy0 = np.full(len(ex), sel_m / 4.3 if par.get("sebaran_awal", True) else 0.0)
            ukuran = ("luas", luas / 1e4)
        elif geom["type"] in ("LineString", "MultiLineString"):
            luar = None
            lines = geom["coordinates"] if geom["type"] == "MultiLineString" else [geom["coordinates"]]
            parts = []
            for ln in lines:
                a = np.asarray(ln, dtype=float)
                x, y = proj.ke_meter(a[:, 1], a[:, 0])
                parts.append(_pecah_garis(np.column_stack([x, y]), par["spasi_jalan_m"]))
            ex = np.concatenate([q[0] for q in parts])
            ey = np.concatenate([q[1] for q in parts])
            w = np.concatenate([q[2] for q in parts])
            sy0 = np.full(len(ex), lebar_sy0)
            ukuran = ("panjang", float(w.sum()) / 1000.0)
        elif geom["type"] in ("Point", "MultiPoint"):
            luar = None
            pts = geom["coordinates"] if geom["type"] == "MultiPoint" else [geom["coordinates"]]
            a = np.asarray(pts, dtype=float)
            ex, ey = proj.ke_meter(a[:, 1], a[:, 0])
            ex, ey = np.atleast_1d(ex), np.atleast_1d(ey)
            w = np.full(len(ex), sel_m * sel_m)   # satu crusher setara satu sel
            sy0 = np.full(len(ex), par["sigma_y0_titik_m"])
            ukuran = ("titik", len(ex))
        else:
            continue
        if len(ex) == 0:
            continue

        jarak = np.sqrt((ex[:, None] - se[None, :]) ** 2 + (ey[:, None] - sn[None, :]) ** 2)
        dmin = float(jarak.min())
        if dmin > radius and not semua:
            continue
        terdekat = stasiun[int(np.argmin(jarak.min(axis=0)))]
        kunci = f"segmen{terdekat['segmen']}:{jenis}"
        k = kumpul.setdefault(kunci, {
            "wilayah": f"Segmen {terdekat['segmen']} ({terdekat['site']})", "jenis": jenis,
            "fitur": [], "e": [], "n": [], "w": [], "sy0": [], "luas": 0.0, "panjang": 0.0, "titik": 0,
            "dmin": math.inf, "par": par_j, "idf": [], "cincin": [],
        })
        k["idf"].append(np.full(len(ex), len(k["fitur"]), dtype=int))
        k["cincin"].append(luar)
        k["fitur"].append(str(p.get("nama") or p.get("id")))
        k["e"].append(ex)
        k["n"].append(ey)
        k["w"].append(w)
        k["sy0"].append(sy0)
        k["dmin"] = min(k["dmin"], dmin)
        if ukuran[0] == "luas":
            k["luas"] += ukuran[1]
        elif ukuran[0] == "panjang":
            k["panjang"] += ukuran[1]
        else:
            k["titik"] += ukuran[1]

    hasil = []
    for kunci in sorted(kumpul):
        k = kumpul[kunci]
        w = np.concatenate(k["w"])
        n = len(w)
        hasil.append(Kelompok(
            kunci=kunci, wilayah=k["wilayah"], jenis=k["jenis"], fitur=k["fitur"],
            timur=np.concatenate(k["e"]), utara=np.concatenate(k["n"]), bobot=w / w.sum(),
            sy0=np.concatenate(k["sy0"]),
            sz0=np.full(n, k["par"]["sigma_z0_m"] if par.get("sebaran_awal", True) else 0.0),
            h=np.full(n, k["par"]["tinggi_pelepasan_m"]),
            luas_ha=round(k["luas"], 1), panjang_km=round(k["panjang"], 2), titik=k["titik"],
            jarak_min_km=round(k["dmin"] / 1000.0, 2),
            id_fitur=np.concatenate(k["idf"]), cincin=k["cincin"],
        ))
    return hasil


def _luas(c: np.ndarray) -> float:
    x, y = c[:, 0], c[:, 1]
    return 0.5 * float(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1]))
