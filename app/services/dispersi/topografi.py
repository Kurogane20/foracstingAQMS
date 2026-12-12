"""Topografi pit dari kontur survei klien (butir 7.2, survei Oktober 2026).

Kontur dikirim sebagai DXF (interval 5 m) tanpa berkas proyeksi. Koordinatnya cocok dengan UTM
zona 50N (x 514–571 km, y 206–265 km = 1,9–2,4° LU, 117,1–117,6° BT); skrip impor memeriksa
bahwa kontur di dalam poligon pit memang lebih rendah daripada sekelilingnya.

Dipakai untuk:
- kedalaman tiap pit: data pendukung algoritme open pit (AERMOD/ISC3) yang BELUM dipakai
  perhitungan;
- elevasi DEM inversi per jam: scripts/dispersi_impor_dem.py --kontur menimpa DEMNAS/Copernicus di
  wilayah survei dengan permukaan dari kontur ini (dem.timpa_kontur); inversi v2 tetap medan datar;
- lapisan kontur ringkas untuk tampilan peta.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from app.services.dispersi.sumber import _di_dalam

EPSG_KONTUR = 32650        # WGS 84 / UTM zona 50N (diasumsikan; DXF klien tanpa .prj)

Garis = tuple[np.ndarray, np.ndarray]   # (xy N×2 meter, z N meter)


# ── Pembaca DXF ASCII ───────────────────────────────────────────────────────

def _pasangan(fh: Iterable[str]) -> Iterator[tuple[int, str]]:
    it = iter(fh)
    for kode in it:
        try:
            nilai = next(it)
        except StopIteration:
            return
        kode = kode.strip()
        if kode.lstrip("-").isdigit():
            yield int(kode), nilai.strip()


def _angka(pasangan: list[tuple[int, str]], kode: int, bawaan: float = 0.0) -> float:
    for k, v in pasangan:
        if k == kode:
            return float(v)
    return bawaan


def _proses(jenis: str, pasangan: list[tuple[int, str]], poly: dict | None, keluar: list[Garis]) -> dict | None:
    """Ubah satu entitas menjadi garis. POLYLINE dikumpulkan lewat VERTEX sampai SEQEND."""
    if jenis == "LWPOLYLINE":
        xs = [float(v) for k, v in pasangan if k == 10]
        ys = [float(v) for k, v in pasangan if k == 20]
        n = min(len(xs), len(ys))
        if n >= 2:
            xy = np.column_stack([xs[:n], ys[:n]])
            if int(_angka(pasangan, 70)) & 1:
                xy = np.vstack([xy, xy[:1]])
            keluar.append((xy, np.full(len(xy), _angka(pasangan, 38))))
        return poly
    if jenis == "LINE":
        xy = np.array([[_angka(pasangan, 10), _angka(pasangan, 20)], [_angka(pasangan, 11), _angka(pasangan, 21)]])
        keluar.append((xy, np.array([_angka(pasangan, 30), _angka(pasangan, 31)])))
        return poly
    if jenis == "POLYLINE":
        bendera = int(_angka(pasangan, 70))
        return {"elev": _angka(pasangan, 30), "3d": bool(bendera & 8), "tutup": bool(bendera & 1), "titik": []}
    if jenis == "VERTEX" and poly is not None:
        if not int(_angka(pasangan, 70)) & 16:            # 16 = titik kendali spline, bukan titik garis
            poly["titik"].append((_angka(pasangan, 10), _angka(pasangan, 20), _angka(pasangan, 30)))
        return poly
    if jenis == "SEQEND" and poly is not None:
        t = np.array(poly["titik"], dtype=float).reshape(-1, 3)
        if len(t) >= 2:
            if poly["tutup"]:
                t = np.vstack([t, t[:1]])
            keluar.append((t[:, :2], t[:, 2] if poly["3d"] else np.full(len(t), poly["elev"])))
        return None
    return poly


def baca_dxf(fh: Iterable[str]) -> list[Garis]:
    """Garis kontur dari bagian ENTITIES sebuah DXF ASCII.

    LWPOLYLINE: z = elevasi (kode 38). POLYLINE + VERTEX: z per titik untuk polyline 3D, selain
    itu elevasi polyline. LINE: dua titik dengan z masing-masing. Entitas lain dan isi BLOCKS
    diabaikan; koordinat dianggap WCS.
    """
    garis: list[Garis] = []
    bagian, tunggu_nama = None, False
    jenis, isi, poly = None, [], None
    for kode, nilai in _pasangan(fh):
        if kode == 0:
            if jenis is not None:
                poly = _proses(jenis, isi, poly, garis)
            jenis, isi = None, []
            if nilai == "SECTION":
                tunggu_nama = True
            elif nilai == "ENDSEC":
                bagian = None
            elif bagian == "ENTITIES":
                jenis = nilai
            continue
        if tunggu_nama and kode == 2:
            bagian, tunggu_nama = nilai, False
        elif jenis is not None:
            isi.append((kode, nilai))
    if jenis is not None:
        _proses(jenis, isi, poly, garis)
    return garis


def baca_berkas(path: Path) -> list[Garis]:
    """DXF langsung atau semua .dxf di dalam ZIP."""
    path = Path(path)
    if path.suffix.lower() == ".zip":
        garis = []
        with zipfile.ZipFile(path) as zf:
            for nama in sorted(zf.namelist()):
                if nama.lower().endswith(".dxf"):
                    with zf.open(nama) as fh:
                        garis += baca_dxf(io.TextIOWrapper(fh, encoding="latin-1"))
        return garis
    with open(path, encoding="latin-1") as fh:
        return baca_dxf(fh)


# ── Geometri ────────────────────────────────────────────────────────────────

def sederhanakan(xy: np.ndarray, toleransi: float) -> np.ndarray:
    """Douglas–Peucker: buang titik yang menyimpang ≤ `toleransi` dari garis penyederhanaannya."""
    n = len(xy)
    if n < 3 or toleransi <= 0:
        return xy
    simpan = np.zeros(n, dtype=bool)
    simpan[0] = simpan[-1] = True
    tumpukan = [(0, n - 1)]
    while tumpukan:
        a, b = tumpukan.pop()
        if b <= a + 1:
            continue
        p, A, B = xy[a + 1:b], xy[a], xy[b]
        d = B - A
        L = float(np.hypot(*d))
        jarak = (np.hypot(*(p - A).T) if L == 0
                 else np.abs(d[0] * (p[:, 1] - A[1]) - d[1] * (p[:, 0] - A[0])) / L)
        i = int(np.argmax(jarak))
        if jarak[i] > toleransi:
            k = a + 1 + i
            simpan[k] = True
            tumpukan += [(a, k), (k, b)]
    return xy[simpan]


def panjang(xy: np.ndarray) -> float:
    return float(np.hypot(*np.diff(xy, axis=0).T).sum()) if len(xy) > 1 else 0.0


def _titik_sepanjang(cincin: np.ndarray, spasi: float) -> np.ndarray:
    out = []
    for a, b in zip(cincin[:-1], cincin[1:]):
        L = float(np.hypot(*(b - a)))
        n = max(1, int(L // spasi))
        t = np.arange(n) / n
        out.append(a + t[:, None] * (b - a))
    return np.vstack(out) if out else cincin[:1]


def _dalam_poligon(px: np.ndarray, py: np.ndarray, poligon: list[list[np.ndarray]]) -> np.ndarray:
    """poligon: daftar bagian, tiap bagian [cincin luar, lubang...] dalam meter."""
    m = np.zeros(px.shape, dtype=bool)
    for cincin in poligon:
        b = _di_dalam(px, py, cincin[0])
        for h in cincin[1:]:
            b &= ~_di_dalam(px, py, h)
        m |= b
    return m


def idw(pohon, z: np.ndarray, titik: np.ndarray, radius: float, k: int = 8) -> np.ndarray:
    """Elevasi di `titik` dari k titik kontur terdekat dalam `radius` (bobot 1/d²); NaN bila tidak ada."""
    d, i = pohon.query(titik, k=k, distance_upper_bound=radius)
    d, i = np.atleast_2d(d), np.atleast_2d(i)
    ok = np.isfinite(d)
    w = np.where(ok, 1.0 / np.maximum(d, 1.0) ** 2, 0.0)
    i = np.where(ok, i, 0)
    s = w.sum(axis=1)
    out = np.full(len(titik), np.nan)
    m = s > 0
    out[m] = (w[m] * z[i[m]]).sum(axis=1) / s[m]
    return out


def kedalaman_pit(poligon: list[list[np.ndarray]], pohon, z: np.ndarray, sel_m: float = 20.0,
                  radius_m: float = 60.0) -> dict:
    """Kedalaman satu pit dari kontur (koordinat meter UTM).

    - dasar: persentil 2 elevasi sel di dalam poligon (bukan minimum, agar satu titik salah tidak
      menentukan);
    - bibir: median elevasi di sepanjang batas poligon;
    - kedalaman = bibir − dasar; kedalaman efektif = volume di bawah bibir / luas terukur (sama
      dengan "effective depth" algoritme open pit AERMOD).
    Sel tanpa titik kontur dalam `radius_m` tidak dihitung; `cakupan` = porsi sel yang terukur.
    """
    semua = np.vstack([c[0] for c in poligon])
    x0, y0 = semua.min(axis=0)
    x1, y1 = semua.max(axis=0)
    gx, gy = np.meshgrid(np.arange(x0 + sel_m / 2, x1, sel_m), np.arange(y0 + sel_m / 2, y1, sel_m))
    gx, gy = gx.ravel(), gy.ravel()
    m = _dalam_poligon(gx, gy, poligon)
    if not m.any():
        return {"cakupan": 0.0, "keterangan": "poligon lebih kecil dari satu sel"}
    zs = idw(pohon, z, np.column_stack([gx[m], gy[m]]), radius_m)
    zb = idw(pohon, z, np.vstack([_titik_sepanjang(c[0], sel_m) for c in poligon]), radius_m)
    terukur = np.isfinite(zs)
    cakupan = float(terukur.mean())
    if cakupan == 0 or np.isfinite(zb).sum() < 5:
        return {"cakupan": round(cakupan, 2), "keterangan": "tidak ada kontur di area pit"}
    bibir = float(np.nanmedian(zb))
    dasar = float(np.percentile(zs[terukur], 2))
    vol = float(np.clip(bibir - zs[terukur], 0, None).sum() * sel_m ** 2)
    return {"dasar_m": round(dasar, 1), "bibir_m": round(bibir, 1), "kedalaman_m": round(bibir - dasar, 1),
            "kedalaman_efektif_m": round(vol / (terukur.sum() * sel_m ** 2), 1),
            "volume_juta_m3": round(vol / 1e6, 2), "cakupan": round(cakupan, 2)}


def kontur_tampil(garis: list[Garis], ke_lonlat, interval_m: float = 25.0, toleransi_m: float = 12.0,
                  panjang_min_m: float = 150.0) -> dict:
    """GeoJSON ringkas untuk peta: kontur kelipatan `interval_m` saja, disederhanakan dan
    dikelompokkan per elevasi (satu MultiLineString per elevasi). `ke_lonlat(x, y) -> (lon, lat)`."""
    per_z: dict[float, list] = {}
    for xy, z in garis:
        if len(xy) < 2 or np.ptp(z) > 0.01:
            continue
        lv = float(z[0])
        if abs(lv / interval_m - round(lv / interval_m)) > 1e-6 or panjang(xy) < panjang_min_m:
            continue
        s = sederhanakan(xy, toleransi_m)
        lon, lat = ke_lonlat(s[:, 0], s[:, 1])
        per_z.setdefault(lv, []).append([[round(float(a), 5), round(float(b), 5)] for a, b in zip(lon, lat)])
    return {"type": "FeatureCollection", "interval_m": interval_m,
            "features": [{"type": "Feature", "properties": {"z": lv},
                          "geometry": {"type": "MultiLineString", "coordinates": per_z[lv]}}
                         for lv in sorted(per_z)]}
