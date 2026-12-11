"""Impor data penakar hujan otomatis (ARG) klien menjadi hujan per jam per segmen.

Pemakaian:
    python scripts/dispersi_impor_hujan.py --zip "<.../2026_Data Hujan-....zip>" \
        --keluar data/dispersi/hujan_per_jam.csv

Arsip klien berisi zip bersarang; tiap CSV per stasiun per bulan, data per 10 menit.
Asumsi (belum dikonfirmasi klien): stempel waktu dalam WITA, dan nilai hujan pada
stempel t mewakili 10 menit yang berakhir di t.

Penakar dipetakan ke segmen dari koordinatnya (KOORDINAT ARG & AWLR BC.xlsx, kiriman klien
Desember 2026, butir 6.2). Titik acuan segmen = rata-rata koordinat stasiun AQMS di segmen itu.
Hujan suatu segmen pada jam tertentu diambil dari penakar terdekat yang punya data jam itu,
selama jaraknya tidak lebih dari --jarak-maks-km. Bila tidak ada, jam itu tidak ditulis dan
model memakai hujan ERA5 (lihat meteo.jam_layak). Hujan bersifat lokal, jadi penakar yang jauh
tidak dirata-ratakan.
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import re
import sys
import zipfile
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

WITA = timezone(timedelta(hours=8))

# Nama penakar di arsip data → koordinat dari daftar klien (lintang, bujur WGS84).
# Padanan nama arsip ke baris daftar klien ditentukan dari site dan nama lokasi; yang ditandai
# "dugaan" belum dikonfirmasi klien karena nama di arsip dan di daftar berbeda.
PENAKAR: dict[str, dict] = {
    "ARG_105_BMO2_Office":     {"lat": 1.976627, "lon": 117.364221, "lokasi": "BMO 2 – Office BMO 2"},
    "ARG_139_BMO2_Pit_CD":     {"lat": 1.948256, "lon": 117.319103, "lokasi": "BMO 2 – View Point C2",
                                "dugaan": "satu-satunya penakar BMO 2 tersisa; nama arsip Pit CD, daftar klien C2"},
    "ARG_140_BMO2_Pit_J_West": {"lat": 1.896373, "lon": 117.252610, "lokasi": "BMO 2 – View Point Pit J"},
    "ARG_141_BMO1_Pit_D2":     {"lat": 2.033226, "lon": 117.435820, "lokasi": "BMO 1 – Pit D2"},
    "ARG_188_PMO_Pit_Q":       {"lat": 2.135421, "lon": 117.461127, "lokasi": "PMO – Change Shift Pit Servis",
                                "dugaan": "satu-satunya penakar PMO; nama arsip Pit Q"},
    "ARG_189_SMO_Void_BBE_sl": {"lat": 2.312087, "lon": 117.376829, "lokasi": "SMO – Pit BBE"},
    "ARG_111_Sambarata_sl":    {"lat": 2.281986, "lon": 117.382766, "lokasi": "SMO – Pit C2HS",
                                "dugaan": "penakar SMO selain BBE"},
    "ARG_190_LMO_Tos_Km_8":    {"lat": 2.280003, "lon": 117.577456, "lokasi": "LMO – Tos, Change Shift KM 8.5"},
    "ARG_191_GMO_Utara":       {"lat": 2.164681, "lon": 117.608148, "lokasi": "GMO – Pit East",
                                "dugaan": "Pit East terletak ±5,7 km di utara Pit West"},
    "ARG_250_GMO_Selatan":     {"lat": 2.113634, "lon": 117.575099, "lokasi": "GMO – Pit West",
                                "dugaan": "Pit West terletak di selatan Pit East"},
    "ARG_192_BMO3_Pit_S2_sl":  {"lat": 2.120987, "lon": 117.179749, "lokasi": "BMO 3 – Control Room Area",
                                "dugaan": "satu-satunya penakar BMO 3"},
}
JARAK_MAKS_KM = 10.0


def jarak_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Jarak haversine (km)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def acuan_segmen(stasiun: list[dict]) -> dict[int, tuple[float, float]]:
    """{segmen: (lintang, bujur)} = rata-rata koordinat stasiun AQMS tiap segmen."""
    kumpul: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for s in stasiun:
        kumpul[s["segmen"]].append((s["lat"], s["lon"]))
    return {seg: (sum(p[0] for p in v) / len(v), sum(p[1] for p in v) / len(v)) for seg, v in kumpul.items()}


def urutan_penakar(acuan: dict[int, tuple[float, float]], penakar: dict[str, dict],
                   jarak_maks_km: float) -> dict[int, list[tuple[str, float]]]:
    """{segmen: [(nama penakar, jarak km), ...]} dari terdekat, hanya yang dalam jarak_maks_km."""
    out = {}
    for seg, (la, lo) in sorted(acuan.items()):
        cal = sorted((jarak_km(la, lo, p["lat"], p["lon"]), nama) for nama, p in penakar.items())
        out[seg] = [(nama, d) for d, nama in cal if d <= jarak_maks_km]
    return out


def hujan_per_segmen(per_jam: dict[tuple[str, int], float],
                     urutan: dict[int, list[tuple[str, float]]]) -> dict[tuple[int, int], tuple[float, str, float]]:
    """{(segmen, jam): (mm, penakar, jarak km)} dari penakar terdekat yang punya data jam itu."""
    jam_semua = sorted({jam for _, jam in per_jam})
    out = {}
    for seg, daftar in urutan.items():
        for jam in jam_semua:
            for nama, d in daftar:
                mm = per_jam.get((nama, jam))
                if mm is not None:
                    out[(seg, jam)] = (mm, nama, d)
                    break
    return out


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
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app.services.dispersi import sumber  # noqa: E402

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--keluar", default="data/dispersi/hujan_per_jam.csv")
    ap.add_argument("--jarak-maks-km", type=float, default=JARAK_MAKS_KM)
    a = ap.parse_args()
    per_jam: dict = {}
    hitung: dict = defaultdict(int)
    jelajahi(zipfile.ZipFile(a.zip), per_jam, hitung)

    tanpa_koordinat = sorted(set(hitung) - set(PENAKAR))
    if tanpa_koordinat:
        print("Penakar tanpa koordinat (tidak dipakai):", ", ".join(tanpa_koordinat))
    for nama, n in sorted(hitung.items()):
        p = PENAKAR.get(nama, {})
        print(f"{nama:26s} {n:7d} baris  {p.get('lokasi', '-')}"
              f"{'  [padanan dugaan: ' + p['dugaan'] + ']' if 'dugaan' in p else ''}")

    urutan = urutan_penakar(acuan_segmen(sumber.STASIUN), PENAKAR, a.jarak_maks_km)
    hasil = hujan_per_segmen(per_jam, urutan)
    print(f"\nPenakar per segmen (≤ {a.jarak_maks_km:g} km, urut terdekat):")
    for seg, daftar in urutan.items():
        n_seg = sum(1 for (s, _) in hasil if s == seg)
        pakai = defaultdict(int)
        for (s, _), (_, nama, _) in hasil.items():
            if s == seg:
                pakai[nama] += 1
        isi = ", ".join(f"{nama} {d:.1f} km ({pakai[nama]} jam)" for nama, d in daftar) or "tidak ada → ERA5"
        print(f"  segmen {seg}: {n_seg:6d} jam  {isi}")

    out = Path(a.keluar)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["segmen", "jam_unix", "hujan_mm", "penakar", "jarak_km"])
        for (s, jam), (mm, nama, d) in sorted(hasil.items()):
            w.writerow([s, jam, round(mm, 2), nama, round(d, 2)])
    print(f"{len(hasil)} baris segmen-jam → {out}")


if __name__ == "__main__":
    main()
