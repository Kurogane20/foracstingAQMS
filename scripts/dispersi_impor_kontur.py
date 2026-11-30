"""Impor kontur survei pit klien (butir 7.2, DXF/ZIP) menjadi kedalaman pit dan kontur tampilan.

Pemakaian:
    python scripts/dispersi_impor_kontur.py --masukan "<folder 07 Topografi/7.2 Survei pit terbaru>"

Keluaran (di DATA_DIR, atau --keluar):
    topografi_pit.json      kedalaman tiap pit di sumber.geojson (dibaca /dispersi/v2/sumber)
    kontur_tampil.geojson   kontur kelipatan --interval meter, disederhanakan (dibaca /dispersi/v2/kontur)

Model dispersi tidak memakai keluaran ini: medan tetap dianggap datar. Kedalaman pit disiapkan
untuk algoritme open pit bila nanti diterapkan.

Proyeksi DXF diasumsikan UTM 50N (berkas klien tanpa .prj). Skrip mencetak pemeriksaan: elevasi
kontur di dalam pit dibanding cincin 300–600 m di luarnya. Bila proyeksi salah, pit tidak akan
tampak lebih rendah dari sekelilingnya.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.dispersi import parameter, sumber, topografi  # noqa: E402


def _poligon_utm(geom: dict, ke_utm) -> list[list[np.ndarray]]:
    bagian = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    keluar = []
    for cincin_list in bagian:
        keluar.append([np.column_stack(ke_utm(*np.asarray(c, float)[:, :2].T)) for c in cincin_list])
    return keluar


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masukan", required=True, help="folder berisi .zip/.dxf kontur, atau satu berkas")
    ap.add_argument("--sumber", default=str(parameter.DATA_DIR / "sumber.geojson"))
    ap.add_argument("--keluar", default=str(parameter.DATA_DIR))
    ap.add_argument("--interval", type=float, default=25.0, help="interval kontur tampilan (m)")
    ap.add_argument("--toleransi", type=float, default=12.0, help="toleransi penyederhanaan kontur tampilan (m)")
    ap.add_argument("--sel", type=float, default=20.0, help="ukuran sel hitung kedalaman (m)")
    a = ap.parse_args()
    t0 = time.time()

    masuk = Path(a.masukan)
    berkas = sorted(p for p in masuk.iterdir() if p.suffix.lower() in (".zip", ".dxf")) if masuk.is_dir() else [masuk]
    garis, kotak = [], {}
    for p in berkas:
        g = topografi.baca_berkas(p)
        semua = np.vstack([xy for xy, _ in g])
        kotak[p.name] = (*semua.min(axis=0), *semua.max(axis=0))
        zz = np.concatenate([z for _, z in g])
        print(f"{p.name}: {len(g)} garis, {len(semua)} titik, z {zz.min():.0f}…{zz.max():.0f} m")
        garis += g
    xy = np.vstack([g[0] for g in garis])
    z = np.concatenate([g[1] for g in garis])
    print(f"Total {len(garis)} garis, {len(xy)} titik ({time.time() - t0:.0f} s)")
    pohon = cKDTree(xy)

    ke_utm = Transformer.from_crs(4326, topografi.EPSG_KONTUR, always_xy=True).transform
    ke_lonlat = Transformer.from_crs(topografi.EPSG_KONTUR, 4326, always_xy=True).transform
    pit = {}
    lebih_rendah = diperiksa = 0
    for f in sumber.muat_geojson(a.sumber):
        p, g = f["properties"], f.get("geometry") or {}
        if p.get("jenis") != "pit" or g.get("type") not in ("Polygon", "MultiPolygon"):
            continue
        pol = _poligon_utm(g, ke_utm)
        hasil = topografi.kedalaman_pit(pol, pohon, z, sel_m=a.sel)
        bx0, by0 = np.vstack([c[0] for c in pol]).min(axis=0)
        bx1, by1 = np.vstack([c[0] for c in pol]).max(axis=0)
        hasil["berkas"] = [n for n, (x0, y0, x1, y1) in kotak.items() if x0 <= bx1 and x1 >= bx0 and y0 <= by1 and y1 >= by0]
        # Pemeriksaan proyeksi: titik kontur di dalam pit vs cincin 300–600 m di luar kotak pit
        idx = np.array(pohon.query_ball_point([(bx0 + bx1) / 2, (by0 + by1) / 2],
                                              r=float(np.hypot(bx1 - bx0, by1 - by0)) / 2 + 600), dtype=int)
        if len(idx):
            px, py = xy[idx, 0], xy[idx, 1]
            dalam = topografi._dalam_poligon(px, py, pol)
            dx = np.maximum(np.maximum(bx0 - px, px - bx1), 0)
            dy = np.maximum(np.maximum(by0 - py, py - by1), 0)
            jarak = np.hypot(dx, dy)
            luar = (jarak >= 300) & (jarak <= 600)
            if dalam.sum() >= 20 and luar.sum() >= 20:
                hasil["cek_median_dalam_m"] = round(float(np.median(z[idx][dalam])), 1)
                hasil["cek_median_luar_m"] = round(float(np.median(z[idx][luar])), 1)
                diperiksa += 1
                lebih_rendah += hasil["cek_median_dalam_m"] < hasil["cek_median_luar_m"]
        pit[p["id"]] = hasil
        print(f"  {p.get('nama') or p['id']:28s} " + (
            f"dasar {hasil['dasar_m']:7.1f}  bibir {hasil['bibir_m']:6.1f}  dalam {hasil['kedalaman_m']:5.1f} m"
            f"  efektif {hasil['kedalaman_efektif_m']:5.1f} m  cakupan {hasil['cakupan']:.0%}"
            if "dasar_m" in hasil else f"{hasil.get('keterangan')} (cakupan {hasil['cakupan']:.0%})")
            + (f"  [cek dalam {hasil['cek_median_dalam_m']} vs luar {hasil['cek_median_luar_m']}]"
               if "cek_median_dalam_m" in hasil else ""))
    print(f"Pemeriksaan proyeksi: pit lebih rendah dari sekelilingnya di {lebih_rendah} dari {diperiksa} pit")

    keluar = Path(a.keluar)
    keluar.mkdir(parents=True, exist_ok=True)
    topo = {
        "dibuat": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sumber": "kontur survei pit klien Okt 2026 (butir 7.2): " + ", ".join(p.name for p in berkas),
        "proyeksi": f"EPSG:{topografi.EPSG_KONTUR} (UTM 50N, diasumsikan; DXF tanpa .prj)",
        "cek_proyeksi": f"pit lebih rendah dari cincin 300–600 m di sekelilingnya pada {lebih_rendah} dari {diperiksa} pit",
        "metode": {
            "sel_m": a.sel, "radius_interpolasi_m": 60.0,
            "dasar": "persentil 2 elevasi sel di dalam poligon pit",
            "bibir": "median elevasi sepanjang batas poligon pit",
            "kedalaman_efektif": "volume di bawah bibir / luas terukur (setara effective depth open pit AERMOD)",
            "catatan": "belum dipakai perhitungan dispersi; medan dianggap datar",
        },
        "pit": pit,
    }
    with open(keluar / "topografi_pit.json", "w", encoding="utf-8") as fh:
        json.dump(topo, fh, ensure_ascii=False, indent=1)
    tampil = topografi.kontur_tampil(garis, ke_lonlat, a.interval, a.toleransi)
    tampil["sumber"] = topo["sumber"]
    with open(keluar / "kontur_tampil.geojson", "w", encoding="utf-8") as fh:
        json.dump(tampil, fh, separators=(",", ":"))
    ukuran = (keluar / "kontur_tampil.geojson").stat().st_size
    print(f"Kontur tampil: {len(tampil['features'])} elevasi, {ukuran / 1e6:.1f} MB")
    print(f"Selesai dalam {time.time() - t0:.0f} s → {keluar}")


if __name__ == "__main__":
    main()
