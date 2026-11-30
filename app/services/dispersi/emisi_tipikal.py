"""Pembagian emisi debu tipikal tambang batubara terbuka per jenis sumber (untuk peta pola).

Sumber angka: Katestone Environmental (2011), *NSW Coal Mining Benchmarking Study: International
Best Practice Measures to Prevent and/or Minimise Emissions of Particulate Matter from Coal
Mining*, laporan KE1006953 untuk NSW OEH, Tabel 32 (TSP), 33 (PM10), 34 (PM2.5), hlm. 84–86:
proporsi emisi tahunan per kegiatan dari inventaris tambang batubara Greater Metropolitan Region
(NSW). Angka disalin apa adanya (persen); "Other" dan mesin diesel tidak dipetakan.

Pemetaan kegiatan → jenis sumber peta klien adalah ASUMSI (lihat PEMETAAN), karena peta klien
hanya membedakan pit, jalan angkut, CPP/stockpile, dan disposal:
- Bulldozer bekerja di pit dan di disposal → dibagi rata.
- "Exposed area (wind erosion)" (lahan terbuka) → dibagi rata pit dan disposal.
- Pemuatan overburden dan batubara oleh loader terjadi di muka pit → pit.

Angka ini dari tambang Australia (iklim lebih kering, praktik penyiraman berbeda). Dipakai hanya
sebagai bobot relatif antarjenis untuk peta pola, bukan laju emisi, sampai klien mengirim data
aktivitas (butir 5.2 ritase, 5.5 penyiraman). Bisa ditimpa lewat parameter.json
("porsi_emisi_pola": {"tsp": {"jalan_angkut": ..., ...}, ...}).
"""
from __future__ import annotations

SUMBER = ("Katestone (2011) NSW Coal Mining Benchmarking Study, KE1006953, "
          "Tabel 32–34 hlm. 84–86 (inventaris tambang batubara GMR NSW)")

# Persen total emisi per kegiatan (Tabel 32 TSP, 33 PM10, 34 PM2.5)
TABEL: dict[str, dict[str, float]] = {
    "tsp": {
        "Wheel generated dust": 52.4, "Wind Erosion (overburden)": 18.6, "Bulldozers": 9.1,
        "Trucks (dumping overburden)": 4.0, "Blasting": 3.5, "Exposed area (wind erosion)": 2.4,
        "Loaders (coal)": 2.2, "Dragline (Other)": 1.9, "Unloading from stockpiles (coal)": 1.6,
        "Wind Erosion (coal)": 1.6, "Loaders (overburden)": 0.8, "Trucks (dumping coal)": 0.7,
        "Graders": 0.4, "Loading stockpiles (coal)": 0.4, "Drilling": 0.2, "Other": 0.2,
    },
    "pm10": {
        "Wheel generated dust": 39.1, "Wind Erosion (overburden)": 27.3, "Bulldozers": 8.3,
        "Blasting": 5.6, "Trucks (dumping overburden)": 4.2, "Loaders (coal)": 3.6,
        "Exposed area (wind erosion)": 3.1, "Wind Erosion (coal)": 2.1, "Unloading from stockpiles (coal)": 1.8,
        "Dragline (Other)": 1.6, "Loaders (overburden)": 1.2, "Trucks (dumping coal)": 0.8,
        "Loading stockpiles (coal)": 0.4, "Graders": 0.3, "Drilling": 0.3, "Other": 0.3,
    },
    "pm25": {
        "Wind Erosion (overburden)": 31.8, "Wheel generated dust": 22.6, "Blasting": 20.6, "Bulldozers": 8.6,
        "Exposed area (wind erosion)": 3.6, "Trucks (dumping overburden)": 3.1, "Wind Erosion (coal)": 2.4,
        "Loaders (coal)": 2.0, "Dragline (Other)": 1.3, "Unloading from stockpiles (coal)": 1.1,
        "Loaders (overburden)": 0.7, "Trucks (dumping coal)": 0.5, "Internal Combustion Engine (Diesel, P>450kW)": 0.3,
        "Graders": 0.3, "Loading stockpiles (coal)": 0.3, "Other": 0.5,
    },
}

# Kegiatan → {jenis: bagian}. Kegiatan yang tidak tercantum (Other, mesin diesel) tidak dipakai.
PEMETAAN: dict[str, dict[str, float]] = {
    "Wheel generated dust": {"jalan_angkut": 1.0},
    "Graders": {"jalan_angkut": 1.0},
    "Wind Erosion (overburden)": {"disposal": 1.0},
    "Trucks (dumping overburden)": {"disposal": 1.0},
    "Bulldozers": {"pit": 0.5, "disposal": 0.5},
    "Exposed area (wind erosion)": {"pit": 0.5, "disposal": 0.5},
    "Blasting": {"pit": 1.0},
    "Drilling": {"pit": 1.0},
    "Dragline (Other)": {"pit": 1.0},
    "Loaders (overburden)": {"pit": 1.0},
    "Loaders (coal)": {"pit": 1.0},
    "Unloading from stockpiles (coal)": {"cpp_stockpile": 1.0},
    "Loading stockpiles (coal)": {"cpp_stockpile": 1.0},
    "Wind Erosion (coal)": {"cpp_stockpile": 1.0},
    "Trucks (dumping coal)": {"cpp_stockpile": 1.0},
}


def porsi_jenis(polutan: str) -> dict[str, float]:
    """Proporsi emisi per jenis sumber (jumlah 1) dari TABEL dan PEMETAAN."""
    porsi: dict[str, float] = {}
    for kegiatan, persen in TABEL[polutan].items():
        for jenis, bagian in PEMETAAN.get(kegiatan, {}).items():
            porsi[jenis] = porsi.get(jenis, 0.0) + persen * bagian
    total = sum(porsi.values())
    return {j: v / total for j, v in porsi.items()}
