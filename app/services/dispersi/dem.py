"""Elevasi permukaan (DEM) untuk tinggi plume yang mengikuti medan.

Sumber (scripts/dispersi_impor_dem.py menggabungkan keduanya menjadi satu grid lintang-bujur):
- DEMNAS (BIG, ±8 m) sebagai sumber utama, ubin GeoTIFF dari folder Simulasi Inversi tenaga ahli;
- Copernicus GLO-30 (±30 m, data terbuka ESA) untuk bagian yang tidak tertutup DEMNAS.
- kontur survei pit klien (butir 7.2, Okt 2026, UTM 50N) mengganti keduanya di wilayah survei, sehingga
  kedalaman pit dan timbunan disposal mengikuti kondisi tambang terbaru (timpa_kontur).
DEMNAS dan Copernicus adalah model permukaan (DSM): puncak pohon dan bangunan ikut terbaca; kontur survei
adalah permukaan tanah.

Dipakai seperti script tenaga ahli (inversi_multisegmen_v0_9, "terrain-following"): tinggi plume
efektif sumber terhadap reseptor He = max(H + z_sumber − z_reseptor, 0). Bukit tidak membelokkan atau
menahan plume. Bila elevasi salah satu titik tidak ada, beda elevasi dianggap nol (medan datar).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from app.services.dispersi import parameter

BERKAS = "dem.npz"


@dataclass
class Dem:
    lon0: float             # bujur kolom pertama (pusat sel)
    lat0: float             # lintang baris pertama (pusat sel, paling selatan)
    dlon: float
    dlat: float
    z: np.ndarray           # (baris lintang, kolom bujur) m, NaN = tidak ada data
    sumber: str = ""

    def elevasi(self, lat, lon) -> np.ndarray:
        """Elevasi bilinear di (lat, lon); NaN di luar grid atau di sel tanpa data."""
        lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
        i = (lat - self.lat0) / self.dlat
        j = (lon - self.lon0) / self.dlon
        z = map_coordinates(self.z, [i.ravel(), j.ravel()], order=1, mode="constant", cval=np.nan)
        return z.reshape(lat.shape)


_SIMPANAN: dict = {}


def muat(path: Path | None = None) -> Dem | None:
    """DEM dari data/dispersi/dem.npz (disimpan di memori per waktu ubah berkas); None bila belum diimpor."""
    p = Path(path) if path else parameter.DATA_DIR / BERKAS
    if not p.exists():
        return None
    kunci = (str(p), p.stat().st_mtime_ns)
    if kunci not in _SIMPANAN:
        d = np.load(p, allow_pickle=False)
        _SIMPANAN.clear()
        _SIMPANAN[kunci] = Dem(float(d["lon0"]), float(d["lat0"]), float(d["dlon"]), float(d["dlat"]),
                               d["z"].astype(np.float32), str(d["sumber"]))
    return _SIMPANAN[kunci]


def simpan(dem: Dem, path: Path) -> None:
    np.savez_compressed(path, lon0=dem.lon0, lat0=dem.lat0, dlon=dem.dlon, dlat=dem.dlat,
                        z=dem.z.astype(np.float32), sumber=dem.sumber)


# ── Impor GeoTIFF ────────────────────────────────────────────────────────────

def baca_tif(path: Path) -> tuple[float, float, float, float, np.ndarray]:
    """GeoTIFF lintang-bujur (DEMNAS, Copernicus) → (lon kiri, lat atas, dlon, dlat, z).

    Hanya butuh Pillow: georeferensi dari tag ModelPixelScale (33550) dan ModelTiepoint (33922).
    Nilai nodata (tag 42113; DEMNAS 1,18e-38), < −1000 m, atau > 9000 m → NaN. Nol adalah elevasi sah (laut, sungai). Koordinat tiepoint = tepi sel kiri-atas.
    """
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as im:
        t = im.tag_v2
        skala, ikat = t.get(33550), t.get(33922)
        if not skala or not ikat:
            raise ValueError(f"{path}: tidak ada georeferensi GeoTIFF")
        z = np.asarray(im, dtype=np.float32).copy()
        nodata = t.get(42113)
    if nodata not in (None, ""):
        try:
            z[np.isclose(z, float(str(nodata).strip("\x00")), rtol=1e-6, atol=0)] = np.nan
        except ValueError:
            pass
    z[(z < -1000) | (z > 9000)] = np.nan
    return float(ikat[3]), float(ikat[4]), float(skala[0]), float(skala[1]), z


def _sampel(raster, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lon_kiri, lat_atas, dlon, dlat, z = raster
    i = (lat_atas - lat) / dlat - 0.5          # baris (dari atas), pusat sel
    j = (lon - lon_kiri) / dlon - 0.5
    return map_coordinates(z, [i, j], order=1, mode="constant", cval=np.nan)


def bangun(utama: list[Path], cadangan: list[Path], batas: tuple[float, float, float, float],
           langkah_deg: float) -> tuple[Dem, dict]:
    """Grid lintang-bujur batas (lon_min, lat_min, lon_max, lat_max): nilai dari ubin `utama` (urutan
    pertama menang), sisanya dari `cadangan`. Hasil: (Dem, ringkasan cakupan)."""
    lon_min, lat_min, lon_max, lat_max = batas
    lons = np.arange(lon_min, lon_max + langkah_deg / 2, langkah_deg)
    lats = np.arange(lat_min, lat_max + langkah_deg / 2, langkah_deg)
    z = np.full((len(lats), len(lons)), np.nan, dtype=np.float32)
    asal = np.zeros(z.shape, dtype=np.int8)        # 0 kosong, 1 utama, 2 cadangan
    for kode, daftar in ((1, utama), (2, cadangan)):
        for p in daftar:
            r = baca_tif(p)
            lon_kiri, lat_atas, dlon, dlat, zr = r
            lon_kanan, lat_bawah = lon_kiri + dlon * zr.shape[1], lat_atas - dlat * zr.shape[0]
            jj = np.where((lons >= lon_kiri) & (lons <= lon_kanan))[0]
            ii = np.where((lats >= lat_bawah) & (lats <= lat_atas))[0]
            if not len(jj) or not len(ii):
                continue
            sub = np.isnan(z[np.ix_(ii, jj)])
            if not sub.any():
                continue
            LA, LO = np.meshgrid(lats[ii], lons[jj], indexing="ij")
            nilai = _sampel(r, LA[sub], LO[sub])
            ada = np.isfinite(nilai)
            blok, blok_asal = z[np.ix_(ii, jj)], asal[np.ix_(ii, jj)]
            idx = np.argwhere(sub)[ada]
            blok[idx[:, 0], idx[:, 1]] = nilai[ada]
            blok_asal[idx[:, 0], idx[:, 1]] = kode
            z[np.ix_(ii, jj)], asal[np.ix_(ii, jj)] = blok, blok_asal
    n = z.size
    ringkas = {"sel": int(n), "utama_persen": round(100 * float((asal == 1).sum()) / n, 1),
               "cadangan_persen": round(100 * float((asal == 2).sum()) / n, 1),
               "kosong_persen": round(100 * float((asal == 0).sum()) / n, 1)}
    nama = (f"DEMNAS ({len(utama)} ubin) + Copernicus GLO-30 ({len(cadangan)} ubin)" if cadangan
            else f"DEMNAS ({len(utama)} ubin)")
    return Dem(float(lons[0]), float(lats[0]), langkah_deg, langkah_deg, z, nama), ringkas


def timpa_kontur(d: Dem, xy: np.ndarray, z: np.ndarray, ke_utm, maks_jarak_m: float = 150.0,
                 sel_m: float = 20.0) -> dict:
    """Ganti elevasi DEM di wilayah survei dengan permukaan dari kontur (titik UTM xy, elevasi z).

    Titik kontur dirata-rata per sel sel_m (verteks kontur rapat, ±3–6 m), lalu diinterpolasi linear
    (triangulasi). Sel DEM diganti bila titik kontur terdekat ≤ maks_jarak_m; di luar itu DEM tetap.
    ke_utm(lon, lat) → (x, y) di proyeksi kontur. Hasil: ringkasan perubahan."""
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import cKDTree

    kunci = np.floor(xy / sel_m).astype(np.int64)
    _, inv = np.unique(kunci, axis=0, return_inverse=True)
    inv = inv.ravel()
    n = np.bincount(inv)
    px = np.bincount(inv, xy[:, 0]) / n
    py = np.bincount(inv, xy[:, 1]) / n
    pz = np.bincount(inv, z) / n
    pohon = cKDTree(np.column_stack([px, py]))
    lats = d.lat0 + np.arange(d.z.shape[0]) * d.dlat
    lons = d.lon0 + np.arange(d.z.shape[1]) * d.dlon
    LA, LO = np.meshgrid(lats, lons, indexing="ij")
    gx, gy = ke_utm(LO.ravel(), LA.ravel())
    gx, gy = np.asarray(gx), np.asarray(gy)
    dalam_kotak = ((gx >= px.min() - maks_jarak_m) & (gx <= px.max() + maks_jarak_m) &
                   (gy >= py.min() - maks_jarak_m) & (gy <= py.max() + maks_jarak_m))
    idx = np.where(dalam_kotak)[0]
    jarak, _ = pohon.query(np.column_stack([gx[idx], gy[idx]]), distance_upper_bound=maks_jarak_m)
    idx = idx[np.isfinite(jarak)]
    nilai = LinearNDInterpolator(np.column_stack([px, py]), pz)(gx[idx], gy[idx])
    ok = np.isfinite(nilai)
    idx, nilai = idx[ok], nilai[ok]
    datar = d.z.ravel()
    lama = datar[idx].copy()
    datar[idx] = nilai
    d.z = datar.reshape(d.z.shape)
    d.sumber += " + kontur survei klien"
    beda = nilai - lama
    beda = beda[np.isfinite(beda)]
    return {"titik_kontur": int(len(z)), "sel_diganti": int(len(idx)),
            "sel_diganti_persen": round(100 * len(idx) / d.z.size, 1),
            "beda_median_m": round(float(np.median(beda)), 1) if len(beda) else None,
            "beda_p5_m": round(float(np.percentile(beda, 5)), 1) if len(beda) else None,
            "elevasi_min_m": round(float(nilai.min()), 1) if len(nilai) else None}


# ── Elevasi untuk model ──────────────────────────────────────────────────────

def pasang(kelompok: list, stasiun: list[dict], proj, dem: Dem) -> dict:
    """Isi k.z (elevasi tiap elemen) dan s["z_dem"] (elevasi stasiun). Hasil: ringkasan cakupan."""
    n_el = n_ada = 0
    for k in kelompok:
        lat, lon = proj.ke_derajat(k.timur, k.utara)
        k.z = dem.elevasi(lat, lon).astype(float)
        n_el += len(k.z)
        n_ada += int(np.isfinite(k.z).sum())
    for s in stasiun:
        s["z_dem"] = float(dem.elevasi(np.array([s["lat"]]), np.array([s["lon"]]))[0])
    return {"sumber": dem.sumber, "elemen_berelevasi_persen": round(100 * n_ada / max(n_el, 1), 1),
            "elevasi_stasiun_m": {s["uid"]: (round(s["z_dem"], 1) if np.isfinite(s["z_dem"]) else None)
                                  for s in stasiun}}


def tinggi_efektif(h: np.ndarray, z_sumber: np.ndarray | None, z_reseptor) -> np.ndarray:
    """He = max(H + z_sumber − z_reseptor, 0); beda elevasi yang tidak diketahui (NaN) dianggap 0."""
    if z_sumber is None or z_reseptor is None:
        return h
    beda = np.nan_to_num(np.asarray(z_sumber, dtype=float) - np.asarray(z_reseptor, dtype=float), nan=0.0)
    return np.maximum(h + beda, 0.0)
