"""Impor data produksi bulanan klien (butir 5.3) menjadi CSV aktivitas untuk faktor emisi.

Pemakaian (butuh openpyxl):
    python scripts/dispersi_impor_aktivitas.py \
        --xlsx "docs/Kebutuhan Data .../05 Aktivitas tambang/5.3 Produksi/Data Produksi Jan - Oct 2026.xlsx" \
        --tahun 2026 --keluar data/dispersi/aktivitas_bulanan.csv

File klien: satu blok per site (Lati, Binungan, Sambarata, Gurimbang) berisi baris OB (BCM),
Coal (Ton), OB Distance (km), Coal Distance (km), dengan kolom bulan Jan–Okt. Baris "All Site"
dilewati. Keluaran: site, bulan (YYYY-MM), ob_bcm, batubara_t, jarak_ob_km, jarak_batubara_km.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

BULAN = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "mei": 5, "jun": 6, "jul": 7, "aug": 8, "agu": 8,
         "sep": 9, "oct": 10, "okt": 10, "nov": 11, "dec": 12, "des": 12}
KOLOM = {"ob (bcm)": "ob_bcm", "coal (ton)": "batubara_t", "ob distance (km)": "jarak_ob_km",
         "coal distance (km)": "jarak_batubara_km"}


def baca_produksi(baris: list[tuple], tahun: int) -> dict[tuple[str, str], dict]:
    """{(site, 'YYYY-MM'): {kolom: nilai}} dari baris lembar produksi (header di baris pertama)."""
    header = baris[0]
    bulan_kol = {i: BULAN[str(h).strip().lower()[:3]] for i, h in enumerate(header)
                 if h and str(h).strip().lower()[:3] in BULAN}
    out: dict[tuple[str, str], dict] = {}
    site = None
    for r in baris[1:]:
        if r[0]:
            site = str(r[0]).strip()
        item = KOLOM.get(str(r[1] or "").strip().lower())
        if not site or site.lower() == "all site" or not item:
            continue
        for i, b in bulan_kol.items():
            v = r[i] if i < len(r) else None
            if isinstance(v, (int, float)):
                out.setdefault((site, f"{tahun}-{b:02d}"), {})[item] = float(v)
    return out


def main() -> None:
    import openpyxl

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xlsx", required=True)
    ap.add_argument("--tahun", type=int, required=True)
    ap.add_argument("--keluar", default="data/dispersi/aktivitas_bulanan.csv")
    a = ap.parse_args()
    ws = openpyxl.load_workbook(a.xlsx, data_only=True).worksheets[0]
    data = baca_produksi([tuple(r) for r in ws.iter_rows(values_only=True)], a.tahun)
    out = Path(a.keluar)
    out.parent.mkdir(parents=True, exist_ok=True)
    kol = ["ob_bcm", "batubara_t", "jarak_ob_km", "jarak_batubara_km"]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["site", "bulan"] + kol)
        for (site, bulan), v in sorted(data.items()):
            w.writerow([site, bulan] + [v.get(k, "") for k in kol])
    print(f"{len(data)} baris site-bulan → {out}")


if __name__ == "__main__":
    main()
