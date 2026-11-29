"""Impor data penakar hujan otomatis (ARG) klien menjadi hujan per jam per segmen.

Pemakaian:
    python scripts/dispersi_impor_hujan.py --zip "<.../2026_Data Hujan-....zip>" \
        --keluar data/dispersi/hujan_per_jam.csv

Arsip klien berisi zip bersarang; tiap CSV per stasiun per bulan, data per 10 menit.
Asumsi (belum dikonfirmasi klien): stempel waktu dalam WITA, dan nilai hujan pada
stempel t mewakili 10 menit yang berakhir di t. Koordinat penakar belum dikirim,
jadi penakar dipetakan ke segmen dari nama lokasinya:
    BMO2_*                → segmen 1 (sekitar AQ 04 B)
    BMO1_*, PMO_*         → segmen 4 (kluster AQ 01–06 B)
    Sambarata_*, SMO_*    → segmen 2 dan 3
    GMO_*                 → segmen 5
    LMO_*                 → segmen 6
    BMO3_*                → tidak dipakai (jauh dari semua stasiun)
Hujan per jam suatu segmen = rata-rata penakar segmen itu yang punya data jam tersebut.
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import zipfile
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

WITA = timezone(timedelta(hours=8))
PETA = [(re.compile(r"_BMO2_"), [1]), (re.compile(r"_BMO1_|_PMO_"), [4]),
        (re.compile(r"_Sambarata_|_SMO_"), [2, 3]), (re.compile(r"_GMO_"), [5]),
        (re.compile(r"_LMO_"), [6])]


def segmen_penakar(nama: str) -> list[int]:
    for pola, seg in PETA:
        if pola.search(nama):
            return seg
    return []


def kolom_hujan(header: list[str]) -> int:
    for i, h in enumerate(header):
        if re.match(r"Rain\s*\(?10 menit\)?", h):
            return i
    raise ValueError(f"kolom hujan 10 menit tidak ditemukan: {header[:4]}")


def baca_csv(teks: str, nama: str, per_jam: dict) -> int:
    rd = csv.reader(io.StringIO(teks))
    header = next(rd)
    ih = kolom_hujan(header)
    n = 0
    for row in rd:
        if not row or not row[0]:
            continue
        try:
            t = datetime.strptime(row[0][:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=WITA)
            mm = float(row[ih])
        except (ValueError, IndexError):
            continue
        akhir = t - timedelta(seconds=1)          # nilai pada t mewakili 10 menit yang berakhir di t
        jam = int(akhir.timestamp()) // 3600 * 3600
        per_jam[(nama, jam)] = per_jam.get((nama, jam), 0.0) + max(mm, 0.0)
        n += 1
    return n


def jelajahi(zf: zipfile.ZipFile, per_jam: dict, hitung: dict) -> None:
    for info in zf.infolist():
        if info.filename.lower().endswith(".zip"):
            jelajahi(zipfile.ZipFile(io.BytesIO(zf.read(info))), per_jam, hitung)
        elif info.filename.lower().endswith(".csv"):
            nama = re.sub(r"_20\d{4}\.csv$", "", Path(info.filename).name)
            hitung[nama] += baca_csv(zf.read(info).decode("utf-8", "replace"), nama, per_jam)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--keluar", default="data/dispersi/hujan_per_jam.csv")
    a = ap.parse_args()
    per_jam: dict = {}
    hitung: dict = defaultdict(int)
    jelajahi(zipfile.ZipFile(a.zip), per_jam, hitung)

    seg_jam: dict = defaultdict(list)
    for (nama, jam), mm in per_jam.items():
        for s in segmen_penakar(nama):
            seg_jam[(s, jam)].append(mm)
    for nama, n in sorted(hitung.items()):
        print(f"{nama:28s} {n:7d} baris → segmen {segmen_penakar(nama) or '-'}")
    out = Path(a.keluar)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["segmen", "jam_unix", "hujan_mm", "n_penakar"])
        for (s, jam), v in sorted(seg_jam.items()):
            w.writerow([s, jam, round(sum(v) / len(v), 2), len(v)])
    print(f"{len(seg_jam)} baris segmen-jam → {out}")


if __name__ == "__main__":
    main()
