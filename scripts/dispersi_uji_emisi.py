"""Uji laju emisi faktor AP-42 (emisi_ap42.py) terhadap kadar terukur di stasiun AQMS.

Pemakaian:
    python scripts/dispersi_uji_emisi.py --csv-dir ~/Documents/aqms-138-export-20261103/csv \
        --mulai 2026-08-04 --selesai 2026-11-03
    python scripts/dispersi_uji_emisi.py --dari-db --mulai 2026-08-04 --selesai 2026-11-03

Tidak ada laju emisi yang dicocokkan ke data: Q dihitung dari aktivitas, lalu kadar di tiap
stasiun = latar + Σ a·Q, dengan a dari rumus dispersi yang sama dengan inversi dan jam yang sama
(angin tenang, hujan, dan jam peledakan dibuang). Yang dilaporkan per polutan:
- latar saja vs latar + plume: FAC2, FB, NMSE, r (Chang & Hanna 2004). Latar = persentil ke-10
  kadar terukur tiap stasiun (parameter persentil_latar_tahan_stasiun).
- efek tetap: R² model "latar stasiun + anomali regional per jam" tanpa dan dengan plume AP-42.
  Plume membantu bila R² naik.
- skala terbaik: faktor pengali plume yang paling cocok setelah efek tetap dibuang. 1 = AP-42
  pas, < 1 = AP-42 terlalu tinggi, ≈ 0 = pola plume tidak terlihat di data.
- per stasiun: kelebihan terukur di atas latar vs plume model, dan sumbangan per jenis sumber.

Masukan: data/dispersi/sumber.geojson, data/dispersi/aktivitas_bulanan.csv
(scripts/dispersi_impor_aktivitas.py), data/dispersi/hujan_per_jam.csv (opsional), cache ERA5.
Keluaran: data/dispersi/uji_emisi_ap42_<mulai>_<selesai>.json dan ringkasan di layar.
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

from app.services.dispersi import (emisi_ap42, inversi, jalankan, meteo, mutu_data,  # noqa: E402
                                   parameter, sumber, validasi)
from app.services.dispersi.ekspor_csv import per_jam_dari_csv  # noqa: E402

JENIS = ("jalan_angkut", "pit", "disposal", "cpp_stockpile")


def _r2(y: np.ndarray, sisa: np.ndarray) -> float:
    return float(1.0 - np.sum(sisa ** 2) / np.sum((y - y.mean()) ** 2))


def _bulat(x, n=3):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


# Fraksi ukuran: massa polutan dibagi ke kelas ukuran yang masing-masing diangkut dengan diameter
# wakilnya sendiri, supaya TSP tetap ≥ PM10 ≥ PM2.5 setelah partikel besar mengendap.
KELAS_UKURAN = {"pm25": ["pm25"], "pm10": ["pm25", "pm10"], "tsp": ["pm25", "pm10", "tsp"]}


def uji_polutan(pol: str, stasiun: list[dict], obs: dict, met: dict, hujan: dict, ks: list, akt: dict,
                par: dict) -> dict:
    kel = [x.kelompok for x in ks]
    total = emisi_ap42.total_ukuran(ks)
    sis = None
    sumbang = 0.0
    q_bawah = None
    for kelas in KELAS_UKURAN[pol]:
        par_k = json.loads(json.dumps(par))
        par_k["polutan"][pol]["diameter_um"] = par["polutan"][kelas]["diameter_um"]
        s_k = inversi.susun_sistem(pol, stasiun, obs, met, hujan, kel, jalankan.PROYEKSI, par_k)
        if sis is None:
            sis = s_k
            if len(sis.c) < 100:
                return {"catatan": f"baris layak terlalu sedikit ({len(sis.c)})", "jam_ditolak": sis.alasan_ditolak}
        Q = np.zeros_like(s_k.A)
        for r in range(len(s_k.c)):
            uid = s_k.uid[s_k.stasiun[r]]
            jam = int(s_k.jam[r])
            Q[r], _ = emisi_ap42.q_kelompok(ks, akt, total, jam, met[uid][jam]["u10"], kelas, par)
        q_kelas = Q if q_bawah is None else np.maximum(Q - q_bawah, 0.0)   # massa kelas ini saja
        sumbang = sumbang + s_k.A * q_kelas    # µg/m³ per kelompok per baris
        q_bawah = Q
    P = sumbang.sum(axis=1)
    jenis_kel = np.array([k.jenis for k in kel])

    n_st = len(stasiun)
    persen = par["persentil_latar_tahan_stasiun"]
    latar = np.array([np.percentile(sis.c[sis.stasiun == i], persen) if np.any(sis.stasiun == i) else np.nan
                      for i in range(n_st)])
    L = latar[sis.stasiun]
    krit = par["kriteria"]

    _, jt = np.unique(sis.jam, return_inverse=True)
    n_jam = int(jt.max()) + 1
    b0, r0 = inversi._efek_tetap(sis.c, sis.stasiun, jt, n_st, n_jam)
    b1, r1 = inversi._efek_tetap(sis.c - P, sis.stasiun, jt, n_st, n_jam)
    sisa0 = sis.c - b0[sis.stasiun] - r0[jt]
    sisa1 = sis.c - P - b1[sis.stasiun] - r1[jt]
    cr = inversi._buang_efek_tetap(sis.c, sis.stasiun, jt, n_st, n_jam)
    pr = inversi._buang_efek_tetap(P, sis.stasiun, jt, n_st, n_jam)
    alpha = float(cr @ pr / (pr @ pr)) if pr @ pr > 0 else float("nan")
    r_sisa = float(np.corrcoef(cr, pr)[0, 1]) if pr.std() > 0 else float("nan")

    per_st = {}
    for i, s in enumerate(stasiun):
        m = sis.stasiun == i
        if not m.any():
            continue
        lebih = sis.c[m] - latar[i]
        porsi = {j: _bulat(sumbang[m][:, jenis_kel == j].sum() / max(P[m].sum(), 1e-12), 3) for j in JENIS}
        # Kadar terukur saat model menyatakan stasiun di hilir tambang (plume kuartil atas) vs di
        # hulu (kuartil bawah). Bila arah plume benar, kadar saat hilir harus lebih tinggi.
        p25, p75 = np.percentile(P[m], [25, 75])
        hilir, hulu = sis.c[m][P[m] >= p75], sis.c[m][P[m] <= p25]
        # Sama, tetapi dibandingkan dalam jam lokal yang sama, supaya pola harian (malam stabil →
        # plume model besar, dan kadar terukur juga naik) tidak terbaca sebagai pengaruh arah angin.
        jam_lokal = ((sis.jam[m] // 3600) + par["utc_offset_jam"]) % 24
        beda_u, beda_m, bobot = [], [], []
        for h in range(24):
            mh = jam_lokal == h
            if mh.sum() < 16:
                continue
            ph, ch = P[m][mh], sis.c[m][mh]
            a25, a75 = np.percentile(ph, [25, 75])
            if a75 <= a25:
                continue
            beda_u.append(ch[ph >= a75].mean() - ch[ph <= a25].mean())
            beda_m.append(ph[ph >= a75].mean() - ph[ph <= a25].mean())
            bobot.append(mh.sum())
        beda_ukur = float(np.average(beda_u, weights=bobot)) if bobot else float("nan")
        beda_model = float(np.average(beda_m, weights=bobot)) if bobot else float("nan")
        per_st[s["uid"]] = {
            "n": int(m.sum()), "rata_ukur": _bulat(sis.c[m].mean(), 1), "latar_p10": _bulat(latar[i], 1),
            "lebih_rata": _bulat(lebih.mean(), 1), "plume_rata": _bulat(P[m].mean(), 1),
            "plume_p95": _bulat(np.percentile(P[m], 95), 1),
            "rasio_plume_lebih": _bulat(P[m].mean() / lebih.mean(), 2) if lebih.mean() > 0 else None,
            "r_plume_lebih": _bulat(np.corrcoef(P[m], lebih)[0, 1], 3) if P[m].std() > 0 else None,
            "porsi_plume_per_jenis": porsi,
            "ukur_saat_hilir": _bulat(hilir.mean(), 1) if len(hilir) else None,
            "ukur_saat_hulu": _bulat(hulu.mean(), 1) if len(hulu) else None,
            "plume_saat_hilir": _bulat(P[m][P[m] >= p75].mean(), 1),
            "beda_hilir_hulu_jam_sama": {"ukur": _bulat(beda_ukur, 1), "model": _bulat(beda_model, 1)},
        }
    return {
        "baris": int(len(sis.c)), "jam_unik": n_jam, "jam_ditolak": sis.alasan_ditolak,
        "latar_saja": validasi.metrik(sis.c, L, krit),
        "latar_plus_plume": validasi.metrik(sis.c, L + P, krit),
        "efek_tetap": {"r2_tanpa_plume": _bulat(_r2(sis.c, sisa0), 4), "r2_dengan_plume": _bulat(_r2(sis.c, sisa1), 4)},
        "skala_terbaik": {"alpha": _bulat(alpha, 4), "r_setelah_efek_tetap": _bulat(r_sisa, 4)},
        "plume_rata_semua": _bulat(P.mean(), 2),
        "per_stasiun": per_st,
    }


def inventaris(ks: list, akt: dict, met_acuan: dict[int, dict], par: dict, t0: int, t1: int) -> dict:
    """Rata-rata laju emisi per site per jenis (g/s dan ton/tahun) selama periode, angin ERA5 satu titik."""
    total = emisi_ap42.total_ukuran(ks)
    out: dict = {}
    for pol in par["polutan"]:
        jumlah: dict = {}
        n = 0
        for jam, m in met_acuan.items():
            if not t0 <= jam < t1:
                continue
            _, laju = emisi_ap42.q_kelompok(ks, akt, total, jam, m["u10"], pol, par)
            n += 1
            for site, d in laju.items():
                for j, v in (d or {}).items():
                    jumlah.setdefault(site, {}).setdefault(j, 0.0)
                    jumlah[site][j] += v
        out[pol] = {site: {j: {"g_s": round(v / n, 2), "t_tahun": round(v / n * emisi_ap42.DETIK_PER_TAHUN / 1e6)}
                           for j, v in d.items()} for site, d in jumlah.items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv-dir")
    src.add_argument("--dari-db", action="store_true")
    ap.add_argument("--mulai", default="2026-08-04")
    ap.add_argument("--selesai", default="2026-11-03")
    ap.add_argument("--sumber", default=str(parameter.DATA_DIR / "sumber.geojson"))
    ap.add_argument("--aktivitas", default=str(parameter.DATA_DIR / "aktivitas_bulanan.csv"))
    ap.add_argument("--hujan", default=str(parameter.DATA_DIR / "hujan_per_jam.csv"))
    ap.add_argument("--polutan", default="tsp,pm10,pm25")
    ap.add_argument("--parameter", default=None)
    ap.add_argument("--keluar", default=None)
    a = ap.parse_args()
    par = parameter.muat_parameter(a.parameter)
    mulai, selesai = date.fromisoformat(a.mulai), date.fromisoformat(a.selesai)
    t0 = int(datetime(mulai.year, mulai.month, mulai.day, tzinfo=timezone.utc).timestamp())
    t1 = int(datetime(selesai.year, selesai.month, selesai.day, tzinfo=timezone.utc).timestamp()) + 86400
    mulai_proses = time.time()

    if a.dari_db:
        obs = jalankan.obs_dari_db(mulai, selesai, par)
    else:
        obs = {}
        for st in sumber.STASIUN:
            p = Path(a.csv_dir) / f"{st['uid']}.csv"
            if p.exists():
                semua = per_jam_dari_csv(p, parameter.DATA_DIR / "cache_aqms" / f"{st['uid']}.json",
                                         par["min_kelengkapan_jam"])
                obs[st["uid"]] = {j: v for j, v in semua.items() if t0 <= j < t1}
    obs, _ = mutu_data.saring(obs)
    stasiun = [s for s in sumber.STASIUN if obs.get(s["uid"])]
    met = {s["uid"]: meteo.ambil_era5(s["lat"], s["lon"], mulai, selesai, parameter.DATA_DIR / "cache_era5")
           for s in stasiun}
    met, _ = jalankan.terapkan_sumber_angin(stasiun, obs, met, par)
    hujan = meteo.muat_hujan_segmen(Path(a.hujan))
    akt = emisi_ap42.muat_aktivitas(a.aktivitas)
    ks = emisi_ap42.susun_kelompok_site(sumber.muat_geojson(a.sumber), jalankan.PROYEKSI, par,
                                        par["ukuran_sel_inversi_m"], stasiun)
    print(f"Stasiun: {len(stasiun)} | kelompok sumber: {len(ks)} | hujan ARG: {len(hujan)} segmen")

    hasil = {
        "versi": "uji-emisi-ap42-1",
        "dibuat": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "periode": {"mulai": a.mulai, "selesai": a.selesai},
        "faktor_emisi": par["faktor_emisi"],
        "asumsi": {k: v for k, v in parameter.ASUMSI.items() if k.startswith("faktor_emisi")},
        "inventaris": inventaris(ks, akt, met[stasiun[0]["uid"]], par, t0, t1),
        "polutan": {},
    }
    print(f"\nInventaris TSP rata-rata (ton/tahun), angin ERA5 di {stasiun[0]['nama']}:")
    for site, d in hasil["inventaris"]["tsp"].items():
        print(f"  {site:10s} " + "  ".join(f"{j} {v['t_tahun']:>6}" for j, v in d.items()))

    for pol in a.polutan.split(","):
        t = time.time()
        hp = uji_polutan(pol, stasiun, obs, met, hujan, ks, akt, par)
        hasil["polutan"][pol] = hp
        if "catatan" in hp:
            print(f"\n=== {pol.upper()}: {hp['catatan']}")
            continue
        print(f"\n=== {pol.upper()}  ({hp['baris']} baris, {hp['jam_unik']} jam, {time.time() - t:.0f} s)")
        print("  latar saja      :", hp["latar_saja"])
        print("  latar + plume   :", hp["latar_plus_plume"])
        print("  efek tetap R²   :", hp["efek_tetap"])
        print("  skala terbaik   :", hp["skala_terbaik"])
        print("  stasiun        n  ukur latar lebih plume  p95  rasio     r  hilir/hulu (plume hilir)"
              "  beda jam-sama ukur/model  porsi jalan/pit/disp/cpp")
        for uid, m in hp["per_stasiun"].items():
            po = m["porsi_plume_per_jenis"]
            print(f"  {uid:8s} {m['n']:5d} {m['rata_ukur']:6} {m['latar_p10']:5} {m['lebih_rata']:5} "
                  f"{m['plume_rata']:5} {m['plume_p95']:5} {m['rasio_plume_lebih']!s:>6} {m['r_plume_lebih']!s:>6}  "
                  f"{m['ukur_saat_hilir']!s:>6}/{m['ukur_saat_hulu']!s:<6} ({m['plume_saat_hilir']!s:>6})  "
                  f"{m['beda_hilir_hulu_jam_sama']['ukur']!s:>7}/{m['beda_hilir_hulu_jam_sama']['model']!s:<7}  "
                  + "/".join(f"{po[j]:.2f}" if po[j] is not None else "-" for j in JENIS))

    out = Path(a.keluar or parameter.DATA_DIR / f"uji_emisi_ap42_{a.mulai}_{a.selesai}.json")
    out.write_text(json.dumps(hasil, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nSelesai dalam {time.time() - mulai_proses:.0f} s → {out}")


if __name__ == "__main__":
    main()
