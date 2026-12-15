"""Inversi laju emisi per jam per segmen (metode tenaga ahli) dengan uji daya jelas.

Pemakaian:
    python scripts/dispersi_inversi_jam.py --csv-dir ~/Documents/aqms-138-export-20261103/csv \\
        --mulai 2026-08-04 --selesai 2026-11-03
    python scripts/dispersi_inversi_jam.py --dari-db --mulai 2026-09-01 --selesai 2026-11-30

Metode dan perbedaannya dengan inversi v2: lihat app/services/dispersi/inversi_jam.py.
Masukan sama dengan scripts/dispersi_inversi.py (sumber.geojson, hujan_per_jam.csv, angin ERA5).
Keluaran: data/dispersi/hasil_inversi_jam.json (dibaca /dispersi/v2/inversi-jam dan peta sertakan="inversi_jam").
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.dispersi import inversi_jam, jalankan, meteo, parameter, sumber  # noqa: E402
from app.services.dispersi.ekspor_csv import per_jam_blok_dari_csv, per_jam_dari_csv  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv-dir", help="folder ekspor per menit <uid>.csv")
    src.add_argument("--dari-db", action="store_true", help="baca t_loggers dari basis data sensor (.env)")
    ap.add_argument("--mulai", default="2026-08-04")
    ap.add_argument("--selesai", default="2026-11-03")
    ap.add_argument("--sumber", default=str(parameter.DATA_DIR / "sumber.geojson"))
    ap.add_argument("--hujan", default=str(parameter.DATA_DIR / "hujan_per_jam.csv"))
    ap.add_argument("--polutan", default="tsp,pm10,pm25")
    ap.add_argument("--parameter", default=None, help="file JSON penimpa parameter")
    ap.add_argument("--keluar", default=None, help="bawaan: data/dispersi/hasil_inversi_jam.json, atau "
                                                   "hasil_inversi_jam_deck.json dengan --setara-deck")
    ap.add_argument("--setara-deck", action="store_true",
                    help="plume, cuaca, densitas, dan aturan jam sah mengikuti deck tenaga ahli (parameter.SETARA_DECK)")
    ap.add_argument("--angin", choices=["aqms", "era5"], default="aqms",
                    help="hanya dengan --setara-deck: aqms = urutan deck (AQMS lalu ERA5), era5 = ERA5 saja")
    ap.add_argument("--paksa-maks-24j", action="store_true",
                    help="hitung peta rata-rata 24 jam tertinggi untuk semua segmen walau belum lolos uji "
                         "(pemeriksaan internal; API tetap tidak menampilkannya)")
    a = ap.parse_args()
    par = parameter.muat_parameter(a.parameter)
    if a.setara_deck:
        par = parameter.setara_deck(par, angin_aqms=a.angin == "aqms")
    a.keluar = a.keluar or str(parameter.DATA_DIR / (inversi_jam.BERKAS_HASIL_DECK if a.setara_deck
                                                     else inversi_jam.BERKAS_HASIL))
    mulai, selesai = date.fromisoformat(a.mulai), date.fromisoformat(a.selesai)
    t0 = int(datetime(mulai.year, mulai.month, mulai.day, tzinfo=timezone.utc).timestamp())
    t1 = int(datetime(selesai.year, selesai.month, selesai.day, tzinfo=timezone.utc).timestamp()) + 86400
    t = time.time()
    if a.dari_db:
        obs = jalankan.obs_dari_db(mulai, selesai, par)
    else:
        obs = {}
        for st in sumber.STASIUN:
            p = Path(a.csv_dir) / f"{st['uid']}.csv"
            if p.exists():
                if par.get("agregasi_blok_10_menit"):
                    semua = per_jam_blok_dari_csv(p, parameter.DATA_DIR / "cache_aqms" / f"{st['uid']}_blok10.json")
                else:
                    semua = per_jam_dari_csv(p, parameter.DATA_DIR / "cache_aqms" / f"{st['uid']}.json",
                                             par["min_kelengkapan_jam"])
                obs[st["uid"]] = {j: v for j, v in semua.items() if t0 <= j < t1}
    stasiun = [s for s in sumber.STASIUN if obs.get(s["uid"])]
    met = {s["uid"]: meteo.ambil_era5(s["lat"], s["lon"], mulai, selesai, parameter.DATA_DIR / "cache_era5")
           for s in stasiun}
    hujan = meteo.muat_hujan_segmen(Path(a.hujan))
    hasil = inversi_jam.jalankan(stasiun, obs, met, hujan, sumber.muat_geojson(a.sumber), par, mulai, selesai,
                                 polutan=a.polutan.split(","), paksa_maks_24j=a.paksa_maks_24j)
    hasil["sumber_data_sensor"] = ("basis data" if a.dari_db else f"ekspor CSV {a.csv_dir}") + " (tanpa baris estimasi)"
    for pol, hp in hasil["polutan"].items():
        if "uji_daya_jelas" not in hp:
            print(f"\n=== {pol.upper()}: {hp.get('catatan')}")
            continue
        u = hp["uji_daya_jelas"]
        print(f"\n=== {pol.upper()}  {hp['jam']} jam")
        for sg, st in hp["status_per_segmen"].items():
            print(f"  segmen {sg}: " + ", ".join(f"{k} {v}" for k, v in sorted(st.items())))
        print("  Q per kelompok (g/s): wakil (rata-rata terpangkas) | median | P95 | jam")
        for e in hp["emisi"]:
            print(f"    {e['kelompok']:26s} {e['q_wakil_g_s']!s:>8} {e['q_median_g_s']!s:>8} {e['q_p95_g_s']!s:>8} {e['n_jam']:5d}")
        print("  Uji stasiun disisihkan: latar + Q vs latar saja")
        for nama, v in [("semua", u["semua"])] + [(f"segmen {k}", v) for k, v in u["per_segmen"].items()]:
            if not v:
                continue
            m, b = v["model"], v["latar_saja"]
            print(f"    {nama:10s} n {v['n']:5d} | FAC2 {m.get('fac2')} / {b.get('fac2')} | NMSE {m.get('nmse')} / "
                  f"{b.get('nmse')} | r {m.get('r')} / {b.get('r')} | perbaikan MAE {v['perbaikan_mae']} "
                  f"CI95 {v['ci95_perbaikan_mae']}{' ✓' if v['lebih_baik'] else ''}")
        print(f"    tanpa uji (1 sensor): segmen {u['segmen_tanpa_uji']}")
        m24 = hp.get("maks_24j") or {}
        if m24.get("dihitung"):
            print(f"  maks 24 jam: {m24['tanggal_wita']} ({m24['jam_cuaca']} jam, {m24['jam_q_diisi_wakil']} diisi Q wakil), "
                  f"puncak {m24['maks_ug_m3']} µg/m³ vs baku mutu {m24['baku_mutu_ug_m3']}"
                  f"{' — DIPAKSA, belum lolos uji' if m24.get('dipaksa_tanpa_uji') else ''}")
            for s in m24["stasiun"]:
                print(f"    {s['uid']}: model tambang {s['model_tambang_ug_m3']} | ukur rata-rata 24 jam {s['ukur_rata_24j_ug_m3']}")
        else:
            print(f"  maks 24 jam: tidak dihitung ({m24.get('alasan')})")
        kl = hp["kelayakan_lapor"]
        print(f"  kelayakan lapor: {'LAYAK, segmen ' + str(kl['segmen_layak']) if kl['layak'] else 'tidak layak'}"
              f"{' — ' + '; '.join(kl['alasan']) if kl['alasan'] else ''}")
    jalankan.simpan(hasil, Path(a.keluar))
    print(f"\nSelesai dalam {time.time() - t:.0f} s → {a.keluar}")


if __name__ == "__main__":
    main()
