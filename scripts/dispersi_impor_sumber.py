"""Impor peta sumber debu dari klien (shapefile dalam zip) menjadi satu GeoJSON WGS84.

Pemakaian:
    python scripts/dispersi_impor_sumber.py \
        --folder "docs/Kebutuhan Data Model Dispersi Debu - PT Berau Coal/01 Peta sumber debu aktif" \
        --keluar data/dispersi/sumber.geojson

Jenis sumber diambil dari awalan nama file (konvensi nama folder unggah):
    1_1_pit_aktif_*            → pit
    1_2_jalan_angkut_*         → jalan_angkut
    1_3_rom_*, 1_4_titik_crusher_* → cpp_stockpile
    1_5_disposal_aktif_*       → disposal
Butuh pyshp dan pyproj (requirements-dev.txt); aplikasi sendiri hanya membaca GeoJSON.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import zipfile
from pathlib import Path

import shapefile
from pyproj import CRS, Transformer

JENIS = [
    (re.compile(r"^1_1_pit"), "pit"),
    (re.compile(r"^1_2_jalan"), "jalan_angkut"),
    (re.compile(r"^1_3_rom|^1_4_titik_crusher"), "cpp_stockpile"),
    (re.compile(r"^1_5_disposal"), "disposal"),
]
SITE = re.compile(r"_(binungan|sambarata|gurimbang|lati)_", re.I)


def jenis_dari_nama(nama: str) -> str | None:
    for pola, jenis in JENIS:
        if pola.search(nama):
            return jenis
    return None


def baca_zip(path: Path) -> list[dict]:
    zf = zipfile.ZipFile(path)
    names = zf.namelist()
    shp = next(n for n in names if n.lower().endswith(".shp"))
    base = shp[:-4]

    def ambil(ext):
        return io.BytesIO(zf.read(next(n for n in names if n.lower() == (base + ext).lower())))

    prj = next(n for n in names if n.lower().endswith(".prj"))
    crs = CRS.from_wkt(zf.read(prj).decode("utf-8", "ignore"))
    ke_wgs = Transformer.from_crs(crs, 4326, always_xy=True)
    sf = shapefile.Reader(shp=ambil(".shp"), shx=ambil(".shx"), dbf=ambil(".dbf"))
    kolom = [f[0] for f in sf.fields[1:]]
    jenis = jenis_dari_nama(path.stem)
    m = SITE.search(path.stem)
    site = m.group(1).capitalize() if m else ""
    fitur = []
    for i, (bentuk, rek) in enumerate(zip(sf.shapes(), sf.records())):
        atr = dict(zip(kolom, rek))
        geo = bentuk.__geo_interface__

        def ubah(coords):
            if coords and isinstance(coords[0], (int, float)):
                lon, lat = ke_wgs.transform(coords[0], coords[1])
                return [round(lon, 7), round(lat, 7)]
            return [ubah(c) for c in coords]

        geo = {"type": geo["type"], "coordinates": ubah(geo["coordinates"])}
        nama = atr.get("nama_area") or atr.get("ket") or atr.get("blok") or ""
        fitur.append({
            "type": "Feature",
            "geometry": geo,
            "properties": {
                "id": f"{path.stem}#{i}",
                "jenis": jenis,
                "site": site,
                "sub_site": str(atr.get("site") or atr.get("Site") or ""),
                "nama": f"{site} {nama}".strip() if nama else f"{path.stem}#{i}",
                "file": path.name,
                "atribut": {k: (v if isinstance(v, (int, float, str)) or v is None else str(v)) for k, v in atr.items()},
            },
        })
    return fitur


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", required=True, help="folder '01 Peta sumber debu aktif'")
    ap.add_argument("--keluar", default="data/dispersi/sumber.geojson")
    a = ap.parse_args()
    semua = []
    for z in sorted(Path(a.folder).rglob("*.zip")):
        if jenis_dari_nama(z.stem) is None:
            print(f"lewati (jenis tidak dikenal): {z.name}")
            continue
        f = baca_zip(z)
        semua += f
        print(f"{z.name}: {len(f)} fitur, jenis {f[0]['properties']['jenis'] if f else '-'}")
    out = Path(a.keluar)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"type": "FeatureCollection", "features": semua}, fh, ensure_ascii=False)
    print(f"{len(semua)} fitur → {out}")


if __name__ == "__main__":
    main()
