"""Jalankan inversi laju emisi v2 secara luring dari ekspor data AQMS per menit atau dari basis data.

Pemakaian:
    python scripts/dispersi_inversi.py --csv-dir ~/Documents/aqms-138-export-20261103/csv \
        --mulai 2026-08-04 --selesai 2026-11-03
    python scripts/dispersi_inversi.py --dari-db --mulai 2026-08-24 --selesai 2026-11-22 \
        --keluar data/dispersi/hasil_inversi_baru.json

Baris estimasi (sumber_data = 'estimasi') dan periode simulasi logger (dispersi.mutu_data) tidak dipakai.

Masukan yang harus sudah ada (lihat skrip impor):
    data/dispersi/sumber.geojson     peta sumber klien
    data/dispersi/hujan_per_jam.csv  hujan ARG per segmen (opsional; tanpa ini dipakai hujan ERA5)
Keluaran:
    data/dispersi/hasil_inversi.json (dibaca endpoint /dispersi/v2/*), ringkasan di layar.
Butuh akses internet ke arsip Open-Meteo untuk angin ERA5 (disimpan di cache).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.dispersi import jalankan, meteo, parameter, sumber  # noqa: E402
from app.services.dispersi.ekspor_csv import per_jam_dari_csv  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sumber_data = ap.add_mutually_exclusive_group(required=True)
    sumber_data.add_argument("--csv-dir", help="folder ekspor per menit <uid>.csv")
    sumber_data.add_argument("--dari-db", action="store_true", help="baca t_loggers dari basis data sensor (.env)")
    ap.add_argument("--mulai", default="2026-08-04")
    ap.add_argument("--selesai", default="2026-11-03")
    ap.add_argument("--sumber", default=str(parameter.DATA_DIR / "sumber.geojson"))
    ap.add_argument("--hujan", default=str(parameter.DATA_DIR / "hujan_per_jam.csv"))
    ap.add_argument("--keluar", default=str(parameter.DATA_DIR / "hasil_inversi.json"))
    ap.add_argument("--bootstrap", type=int, default=None)
    ap.add_argument("--polutan", default="tsp,pm10,pm25")
    ap.add_argument("--parameter", default=None, help="file JSON penimpa parameter (bawaan: data/dispersi/parameter.json)")
    a = ap.parse_args()
    par = parameter.muat_parameter(a.parameter)
    n_boot = a.bootstrap if a.bootstrap is not None else par["bootstrap_ulangan"]
    mulai, selesai = date.fromisoformat(a.mulai), date.fromisoformat(a.selesai)
    t0u = int(datetime(mulai.year, mulai.month, mulai.day, tzinfo=timezone.utc).timestamp())
    t1u = int(datetime(selesai.year, selesai.month, selesai.day, tzinfo=timezone.utc).timestamp()) + 86400
    t_mulai = time.time()

    # ── Data AQMS per jam ─────────────────────────────────────────────────────
    obs: dict = {}
    if a.dari_db:
        obs = jalankan.obs_dari_db(mulai, selesai, par)
    else:
        for st in sumber.STASIUN:
            p = Path(a.csv_dir) / f"{st['uid']}.csv"
            if not p.exists():
                continue
            semua = per_jam_dari_csv(p, parameter.DATA_DIR / "cache_aqms" / f"{st['uid']}.json",
                                     par["min_kelengkapan_jam"])
            obs[st["uid"]] = {j: v for j, v in semua.items() if t0u <= j < t1u}
    stasiun = [s for s in sumber.STASIUN if obs.get(s["uid"])]
    print(f"Stasiun berdata: {len(stasiun)} | jam per stasiun: " +
          ", ".join(f"{s['nama']} {len(obs[s['uid']])}" for s in stasiun))

    # ── Cuaca ERA5 per stasiun ────────────────────────────────────────────────
    met = {}
    for s in stasiun:
        met[s["uid"]] = meteo.ambil_era5(s["lat"], s["lon"], mulai, selesai, parameter.DATA_DIR / "cache_era5")
    hujan = meteo.muat_hujan_segmen(Path(a.hujan))
    print(f"ERA5: {sum(len(v) for v in met.values())} jam-stasiun | hujan ARG: {len(hujan)} segmen")

    fitur = sumber.muat_geojson(a.sumber)
    hasil = jalankan.jalankan_inversi(stasiun, obs, met, hujan, fitur, par, mulai, selesai,
                                      polutan=a.polutan.split(","), n_boot=n_boot)
    for pol, hp in hasil["polutan"].items():
        if "emisi" not in hp:
            print(f"\n=== {pol.upper()}: {hp.get('catatan')}")
            continue
        print(f"\n=== {pol.upper()}  ({hp['baris']} baris, {hp['jam_unik']} jam)  ditolak: {hp['jam_ditolak']}")
        for e in hp["emisi"]:
            ci = e.get("ci95_g_s")
            ci_s = f"[{ci[0]:.2f}–{ci[1]:.2f}]" if ci and all(np.isfinite(ci)) else ""
            q = e["q_g_s"] if e["q_g_s"] is not None else "-"
            print(f"  {e['kelompok']:26s} Q={q:>8} g/s {ci_s:18s} hilir={e['jam_hilir']:5d}  {e['status']}"
                  f"{' — ' + '; '.join(e['alasan']) if e['alasan'] else ''}")
        print("  dalam sampel   :", hp["kecocokan_dalam_sampel"])
        print("  tanpa plume    :", hp["pembanding_tanpa_plume_dalam_sampel"])
        print("  tahan-waktu    :", hp["uji_tahan_waktu"])
        print("  tahan-stasiun  :  R²(model)  R²(tanpa plume)  plume rata (µg/m³)")
        for uid, m in hp["uji_tahan_stasiun"].items():
            print(f"     {uid}: {m.get('r2_model', m.get('r'))!s:>8} {m.get('r2_regional_saja', '-')!s:>14} "
                  f"{m.get('plume_rata', '-')!s:>12}")
        for uid, k in hp["kontribusi"].items():
            reg = f" + regional {k['regional_rata']}" if k.get("regional_rata") is not None else ""
            print(f"  kontribusi {uid}: ukur {k['rata_ukur']} = latar {k['latar']}{reg} + tambang {k['tambang_total']}")

    hasil["sumber_data_sensor"] = ("basis data" if a.dari_db else f"ekspor CSV {a.csv_dir}") + " (tanpa baris estimasi)"
    for pol, hp in hasil["polutan"].items():
        if "kelayakan_lapor" in hp:
            kl = hp["kelayakan_lapor"]
            print(f"  kelayakan lapor {pol}: {'LAYAK' if kl['layak'] else 'tidak layak'}"
                  f"{' — ' + '; '.join(kl['alasan']) if kl['alasan'] else ''}")
    out = Path(a.keluar)
    jalankan.simpan(hasil, out)
    print(f"\nCek data: {json.dumps(hasil['cek_data'], ensure_ascii=False)}")
    print(f"Selesai dalam {time.time() - t_mulai:.0f} s → {out}")


if __name__ == "__main__":
    main()
