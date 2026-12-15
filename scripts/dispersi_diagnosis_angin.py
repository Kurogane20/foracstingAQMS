"""Diagnosis: apakah ketepatan arah angin yang membuat inversi per jam gagal uji daya jelas?

Pemakaian:
    python scripts/dispersi_diagnosis_angin.py --csv-dir ~/Documents/aqms-138-export-20261103/csv \\
        --mulai 2026-08-04 --selesai 2026-11-03 --koreksi AQI03S=-144 AQI04S=-71 AQI06B=50

Uji daya jelas (inversi_jam.uji_daya_jelas: latar + Q vs latar saja di stasiun yang disisihkan) dijalankan
untuk beberapa varian angin, dengan topografi dan open pit seperti parameter inversi_jam:
  era5           : angin ERA5 (dasar);
  era5_putar±Δ   : arah ERA5 diputar Δ derajat (bias arah sistematis?);
  aqms           : angin sensor AQMS (arah dikoreksi --koreksi) menggantikan ERA5 pada jam yang ada,
                   dinilai hanya pada jam-stasiun yang anginnya dari AQMS;
  sepakat±S      : angin ERA5, dinilai hanya pada jam-stasiun ketika arah AQMS terkoreksi dan ERA5 berbeda ≤ S°.
Bila uji membaik nyata pada varian dengan arah lebih tepercaya, arah angin adalah penghambat utama dan
data stasiun cuaca tambang (butir 4.2) layak dikejar. Nanti angin stasiun cuaca tambang bisa diuji di sini.
"""
from __future__ import annotations

import argparse
import copy
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.dispersi import dem, inversi_jam, jalankan, meteo, mutu_data, openpit, parameter, sumber  # noqa: E402
from app.services.dispersi.ekspor_csv import per_jam_dari_csv  # noqa: E402


def _beda(a, b):
    return (np.asarray(b) - np.asarray(a) + 180.0) % 360.0 - 180.0


def baca_koreksi(daftar: list[str]) -> dict:
    """["A=5", "B=-130@..2026-11-21", "B=10@2026-11-24.."] → nilai angin.koreksi_arah_deg."""
    out: dict = {}
    for x in daftar:
        uid, nilai = x.split("=", 1)
        derajat, _, rentang = nilai.partition("@")
        if not rentang:
            if uid in out:
                raise ValueError(f"{uid}: koreksi tanpa periode tidak bisa digabung dengan koreksi lain")
            out[uid] = float(derajat)
            continue
        if isinstance(out.get(uid), float):
            raise ValueError(f"{uid}: koreksi tanpa periode tidak bisa digabung dengan koreksi lain")
        mulai, pemisah, selesai = rentang.partition("..")
        if not pemisah:
            raise ValueError(f"periode harus mulai..selesai: {x}")
        out.setdefault(uid, []).append({"derajat": float(derajat), **({"mulai": mulai} if mulai else {}),
                                        **({"selesai": selesai} if selesai else {})})
    for k in out.values():
        meteo.urai_koreksi(k)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv-dir")
    src.add_argument("--dari-db", action="store_true", help="baca data sensor dari basis data (.env)")
    ap.add_argument("--mulai", default="2026-08-04")
    ap.add_argument("--selesai", default="2026-11-03")
    ap.add_argument("--polutan", default="tsp")
    ap.add_argument("--koreksi", nargs="*", default=[], help="UID=derajat, koreksi orientasi sensor angin AQMS. "
                    "Per periode (tanggal WITA, inklusif, ulangi UID): UID=derajat@mulai..selesai, batas boleh kosong, "
                    "mis. AQI03S=-130@..2026-11-21 AQI03S=10@2026-11-24..")
    ap.add_argument("--putar", default="-40,-20,20,40", help="sudut putar arah ERA5 (derajat)")
    ap.add_argument("--sepakat", default="30,15", help="batas beda arah AQMS–ERA5 untuk varian sepakat")
    ap.add_argument("--jendela", default=None, help="daftar panjang jendela Q (jam), mis. 1,24,168; "
                                                   "tiap jendela diuji dengan putaran yang sama")
    ap.add_argument("--pisah", default=None, help="tanggal: nilai juga dicetak terpisah sebelum/sesudah tanggal "
                                                   "ini (cek konsistensi; sudut terbaik dipilih di satu paruh, diuji di paruh lain)")
    a = ap.parse_args()
    par = parameter.muat_parameter()
    cfg = par["inversi_jam"]
    koreksi = baca_koreksi(a.koreksi)
    mulai, selesai = date.fromisoformat(a.mulai), date.fromisoformat(a.selesai)
    t0 = int(datetime(mulai.year, mulai.month, mulai.day, tzinfo=timezone.utc).timestamp())
    t1 = int(datetime(selesai.year, selesai.month, selesai.day, tzinfo=timezone.utc).timestamp()) + 86400

    obs = {}
    if a.dari_db:
        obs = jalankan.obs_dari_db(mulai, selesai, par)
    for st in ([] if a.dari_db else sumber.STASIUN):
        p = Path(a.csv_dir) / f"{st['uid']}.csv"
        if p.exists():
            semua = per_jam_dari_csv(p, parameter.DATA_DIR / "cache_aqms" / f"{st['uid']}.json", par["min_kelengkapan_jam"])
            obs[st["uid"]] = {j: v for j, v in semua.items() if t0 <= j < t1}
    obs, _ = mutu_data.saring(obs)
    obs, _ = inversi_jam.qc_pencilan(obs, cfg)
    stasiun = [dict(s) for s in sumber.STASIUN if obs.get(s["uid"])]
    era5 = {s["uid"]: meteo.ambil_era5(s["lat"], s["lon"], mulai, selesai, parameter.DATA_DIR / "cache_era5")
            for s in stasiun}
    hujan = meteo.muat_hujan_segmen(parameter.DATA_DIR / "hujan_per_jam.csv")
    kel = sumber.susun_kelompok(sumber.muat_geojson(parameter.DATA_DIR / "sumber.geojson"), jalankan.PROYEKSI, par,
                                par["ukuran_sel_inversi_m"], stasiun=stasiun)
    d_dem = dem.muat() if cfg.get("pakai_dem") else None
    if d_dem is not None:
        dem.pasang(kel, stasiun, jalankan.PROYEKSI, d_dem)
        par = {**par, "pakai_dem": True}
        if cfg.get("openpit"):
            openpit.pasang(kel, jalankan.PROYEKSI, d_dem)
            par = {**par, "openpit": True}
    print(f"Stasiun {len(stasiun)}, kelompok {len(kel)}, topografi {d_dem.sumber if d_dem else 'tidak'}, "
          f"open pit {'ya' if par.get('openpit') else 'tidak'}")

    # Angin AQMS terkoreksi per stasiun-jam
    aqms: dict[str, dict[int, dict]] = {}
    for s in stasiun:
        if s["uid"] not in koreksi:
            continue
        baru, n = meteo.pakai_angin_aqms(era5[s["uid"]], obs[s["uid"]], koreksi[s["uid"]],
                                         par["angin"]["tinggi_anemometer_aqms_m"])
        aqms[s["uid"]] = {j: m for j, m in baru.items() if m.get("sumber_angin") == "aqms"}
        print(f"  angin AQMS {s['uid']}: {n} jam, koreksi {meteo.teks_koreksi(koreksi[s['uid']])}")

    sis_simpan: dict = {}

    def uji_varian(met: dict, pol: str, jendela: int | None = None, kunci=None):
        if kunci is None or (kunci, pol) not in sis_simpan:
            s = inversi_jam.susun_sistem_psd(pol, stasiun, obs, met, hujan, kel, jalankan.PROYEKSI, par)
            if kunci is not None:
                sis_simpan[(kunci, pol)] = s
        else:
            s = sis_simpan[(kunci, pol)]
        c = {**cfg, "jendela_jam": jendela or cfg.get("jendela_jam", 1)}
        _, _, uji, _ = inversi_jam.jalankan_polutan(s, stasiun, jalankan.PROYEKSI, c, cfg["latar_tetap_ug_m3"][pol],
                                                    par["utc_offset_jam"])
        return uji

    def nilai(uji, saring=None):
        rows = [u for u in uji if saring is None or saring(u)]
        if len(rows) < 30:
            return f"n {len(rows):5d}  (terlalu sedikit)"
        cfg_uji = copy.deepcopy(cfg)
        cfg_uji["uji"]["min_baris"] = 30
        r = inversi_jam.uji_daya_jelas(rows, stasiun, par["kriteria"], cfg_uji)["semua"]
        m, b = r["model"], r["latar_saja"]
        lo, hi = r["ci95_perbaikan_mae"]
        return (f"n {r['n']:5d}  hari {r['hari']:3d} | perbaikan MAE {r['perbaikan_mae']:+7.1f} [{lo:+7.1f}, {hi:+7.1f}]"
                f"{' ✓' if r['lebih_baik'] else '  '} | FAC2 {m.get('fac2')} / {b.get('fac2')} | r {m.get('r')} / {b.get('r')}")

    uid = [s["uid"] for s in stasiun]
    t_pisah = None
    if a.pisah:
        d = date.fromisoformat(a.pisah)
        t_pisah = int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())

    def cetak(nama, uji, saring=None):
        print(f"  {nama:16s} {nilai(uji, saring)}")
        if t_pisah:
            for lab, f in (("  ↳ paruh 1", lambda r: r[0] < t_pisah), ("  ↳ paruh 2", lambda r: r[0] >= t_pisah)):
                print(f"  {lab:16s} {nilai(uji, (lambda r, f=f: f(r) and saring(r)) if saring else f)}")
    for pol in a.polutan.split(","):
        print(f"\n=== {pol.upper()}  (perbaikan MAE > 0 = Q membantu; ✓ = signifikan)")
        if a.jendela:
            for d in [0.0] + [float(x) for x in a.putar.split(",") if x]:
                met = {u: meteo.putar_arah(m, d) for u, m in era5.items()}
                for jd in (int(x) for x in a.jendela.split(",")):
                    cetak(f"putar{d:+.0f} Q/{jd}j", uji_varian(met, pol, jd, kunci=d))
            continue
        uji0 = uji_varian(era5, pol)
        cetak("era5", uji0)
        for d in (float(x) for x in a.putar.split(",") if x):
            met = {u: meteo.putar_arah(m, d) for u, m in era5.items()}
            cetak(f"era5_putar{d:+.0f}", uji_varian(met, pol))
        if aqms:
            met = {u: {**era5[u], **aqms.get(u, {})} for u in era5}
            uji_a = uji_varian(met, pol)
            print(f"  {'aqms (jam AQMS)':16s} {nilai(uji_a, lambda r: int(r[0]) in aqms.get(uid[int(r[2])], {}))}")
            print(f"  {'era5 (jam sama)':16s} {nilai(uji0, lambda r: int(r[0]) in aqms.get(uid[int(r[2])], {}))}")
            for batas in (float(x) for x in a.sepakat.split(",") if x):
                def sepakat(r, batas=batas):
                    u, j = uid[int(r[2])], int(r[0])
                    m = aqms.get(u, {}).get(j)
                    return m is not None and j in era5[u] and abs(_beda(m["arah"], era5[u][j]["arah"])) <= batas
                print(f"  {f'sepakat±{batas:.0f}':16s} {nilai(uji0, sepakat)}")


if __name__ == "__main__":
    main()
