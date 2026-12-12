"""Gabungkan ubin DEM GeoTIFF menjadi data/dispersi/dem.npz (grid lintang-bujur) untuk tinggi plume
yang mengikuti medan (app/services/dispersi/dem.py).

Pemakaian:
    python scripts/dispersi_impor_dem.py \\
        --utama "docs/Simulai Inversi"/DEMNAS_*.tif \\
        --cadangan ~/Unduhan/Copernicus_DSM_COG_10_N01_00_E117_00_DEM.tif ~/Unduhan/Copernicus_DSM_COG_10_N02_00_E117_00_DEM.tif

--utama   : DEMNAS (BIG, ±8 m); ubin pertama menang di daerah tumpang tindih.
--kontur  : folder kontur survei pit klien (butir 7.2, .zip/.dxf, UTM 50N). Di wilayah survei (≤ 150 m dari
            garis kontur) elevasi diganti permukaan dari kontur, termasuk dasar pit. Butuh pyproj.
--cadangan: Copernicus GLO-30 (±30 m), mengisi daerah yang tidak tertutup DEMNAS. Unduh tanpa akun:
            https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N02_00_E117_00_DEM/Copernicus_DSM_COG_10_N02_00_E117_00_DEM.tif
            (ganti N02 dengan N01 untuk 1–2° LU).
Batas grid bawaan: semua fitur sumber dan stasiun ditambah tepi --tepi-deg. Butuh Pillow.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.dispersi import dem, jalankan, parameter, sumber  # noqa: E402


def _koordinat(c):
    if isinstance(c[0], (int, float)):
        yield c
    else:
        for x in c:
            yield from _koordinat(x)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--utama", nargs="+", required=True, help="ubin DEMNAS (.tif)")
    ap.add_argument("--cadangan", nargs="*", default=[], help="ubin Copernicus GLO-30 (.tif)")
    ap.add_argument("--kontur", default=None, help="folder atau berkas kontur survei (.zip/.dxf)")
    ap.add_argument("--kontur-jarak-m", type=float, default=150.0, help="jarak maks sel DEM ke garis kontur")
    ap.add_argument("--sumber", default=str(parameter.DATA_DIR / "sumber.geojson"))
    ap.add_argument("--tepi-deg", type=float, default=0.12, help="tepi di luar sumber dan stasiun (±13 km)")
    ap.add_argument("--langkah-deg", type=float, default=0.0005, help="ukuran sel grid (0,0005° ≈ 55 m)")
    ap.add_argument("--keluar", default=str(parameter.DATA_DIR / dem.BERKAS))
    a = ap.parse_args()

    fitur = sumber.muat_geojson(a.sumber)
    titik = [p[:2] for f in fitur for p in _koordinat(f["geometry"]["coordinates"])]
    titik += [(s["lon"], s["lat"]) for s in sumber.STASIUN]
    lon, lat = np.array(titik).T
    batas = (lon.min() - a.tepi_deg, lat.min() - a.tepi_deg, lon.max() + a.tepi_deg, lat.max() + a.tepi_deg)
    print(f"Batas grid: bujur {batas[0]:.3f}–{batas[2]:.3f}, lintang {batas[1]:.3f}–{batas[3]:.3f}")
    d, ringkas = dem.bangun([Path(p) for p in a.utama], [Path(p) for p in a.cadangan], batas, a.langkah_deg)
    print(f"Grid {d.z.shape[0]}×{d.z.shape[1]} sel: DEMNAS {ringkas['utama_persen']}%, "
          f"cadangan {ringkas['cadangan_persen']}%, kosong {ringkas['kosong_persen']}%")

    if a.kontur:
        from pyproj import Transformer

        from app.services.dispersi import topografi
        masuk = Path(a.kontur)
        berkas = sorted(p for p in masuk.iterdir() if p.suffix.lower() in (".zip", ".dxf")) if masuk.is_dir() else [masuk]
        garis = [g for p in berkas for g in topografi.baca_berkas(p)]
        xy = np.vstack([g[0] for g in garis])
        zk = np.concatenate([g[1] for g in garis])
        ke_utm = Transformer.from_crs(4326, topografi.EPSG_KONTUR, always_xy=True).transform
        r = dem.timpa_kontur(d, xy, zk, ke_utm, a.kontur_jarak_m)
        print(f"Kontur survei ({len(berkas)} berkas, {r['titik_kontur']} titik): {r['sel_diganti']} sel diganti "
              f"({r['sel_diganti_persen']}%), beda median {r['beda_median_m']} m, P5 {r['beda_p5_m']} m, "
              f"elevasi terendah {r['elevasi_min_m']} m")

    par = parameter.muat_parameter()
    kel = sumber.susun_kelompok(fitur, jalankan.PROYEKSI, par, par["ukuran_sel_inversi_m"], stasiun=sumber.STASIUN,
                                semua=True)
    stasiun = [dict(s) for s in sumber.STASIUN]
    info = dem.pasang(kel, stasiun, jalankan.PROYEKSI, d)
    print(f"Elemen sumber berelevasi: {info['elemen_berelevasi_persen']}%")
    for k in kel:
        z = k.z[np.isfinite(k.z)]
        if len(z):
            print(f"  {k.kunci:28s} z {np.percentile(z, 5):6.0f} – {np.percentile(z, 95):6.0f} m (P5–P95)")
    print("Elevasi stasiun (m): " + ", ".join(f"{u} {z}" for u, z in info["elevasi_stasiun_m"].items()))
    dem.simpan(d, Path(a.keluar))
    print(f"→ {a.keluar} ({Path(a.keluar).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
