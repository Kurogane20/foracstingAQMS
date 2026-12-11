"""Uji laju emisi faktor AP-42 (emisi_ap42.py) terhadap kadar terukur di stasiun AQMS, dan kalibrasinya.

Pemakaian:
    python scripts/dispersi_uji_emisi.py --csv-dir ~/Documents/aqms-138-export-20261103/csv \
        --mulai 2026-08-04 --selesai 2026-11-03 --latih-sampai 2026-10-01 --rinci
    python scripts/dispersi_uji_emisi.py --dari-db --mulai 2026-08-04 --selesai 2026-11-03
    # uji sensitivitas: --parameter skenario.json (mis. {"faktor_emisi": {"efisiensi_penyiraman": 0.5}})

Q dihitung dari aktivitas, tidak dicocokkan ke data. Kadar di tiap stasiun = latar + α·Σ a·Q, dengan a
dari rumus dispersi yang sama dengan inversi dan jam yang sama (angin tenang, hujan, dan jam peledakan
dibuang). Kelas stabilitas paling stabil dibatasi menurut kalibrasi_ap42 (bawaan E), kecuali ditimpa.

Yang dilaporkan per polutan:
- tanpa kalibrasi (α = 1), seluruh periode.
- dengan --latih-sampai: α = Σ beda terukur hilir–hulu / Σ beda model (jam lokal yang sama) dari periode
  latih, lalu diuji pada periode sesudahnya. "kontras ukur/model" ≈ 1 pada periode uji berarti amplitudo
  plume terkalibrasi berlaku di luar periode latihnya.
- FAC2, FB, NMSE, r (Chang & Hanna 2004) untuk latar + plume dan latar saja (--latar, bawaan regional:
  latar khas stasiun × anomali regional jam yang sama dari stasiun lain).
- efek tetap: R² "latar stasiun + anomali regional per jam" tanpa dan dengan plume, dan skala kuadrat
  terkecil (peka terhadap puncak plume ekstrem; kontras hilir–hulu lebih kokoh).
- per stasiun (--rinci): kadar, latar, plume, ukuran kinerja, kontras, sumbangan per jenis sumber.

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


def hitung_plume(pol: str, stasiun: list[dict], obs: dict, met: dict, hujan: dict, ks: list, akt: dict,
                 par: dict):
    """Sistem jam layak dan sumbangan tiap kelompok (µg/m³, baris × kelompok) dari Q AP-42."""
    kel = [x.kelompok for x in ks]
    total = emisi_ap42.total_ukuran(ks)
    basah_fn = emisi_ap42.site_basah(ks, hujan, par)
    basah_jam: dict[int, dict] = {}
    sis, sumbang, q_bawah = None, 0.0, None
    for kelas in KELAS_UKURAN[pol]:
        par_k = json.loads(json.dumps(par))
        par_k["polutan"][pol]["diameter_um"] = par["polutan"][kelas]["diameter_um"]
        s_k = inversi.susun_sistem(pol, stasiun, obs, met, hujan, kel, jalankan.PROYEKSI, par_k)
        if sis is None:
            sis = s_k
            if len(sis.c) < 100:
                return sis, None
        Q = np.zeros_like(s_k.A)
        for r in range(len(s_k.c)):
            uid = s_k.uid[s_k.stasiun[r]]
            jam = int(s_k.jam[r])
            if jam not in basah_jam:
                basah_jam[jam] = basah_fn(jam)
            Q[r], _ = emisi_ap42.q_kelompok(ks, akt, total, jam, met[uid][jam]["u10"], kelas, par,
                                            basah=basah_jam[jam])
        q_kelas = Q if q_bawah is None else np.maximum(Q - q_bawah, 0.0)   # massa kelas ini saja
        sumbang = sumbang + s_k.A * q_kelas
        q_bawah = Q
    return sis, sumbang


def kontras(c: np.ndarray, P: np.ndarray, jam: np.ndarray, par: dict) -> tuple[float, float]:
    """Beda rata-rata kadar terukur dan plume model antara jam hilir (plume kuartil atas) dan jam
    hulu (kuartil bawah), dihitung dalam jam lokal yang sama lalu dirata-rata tertimbang.

    Pola harian (malam stabil → plume model besar, kadar terukur juga naik) tidak ikut terbaca
    sebagai pengaruh arah angin. Hasil: (beda terukur, beda model) dalam µg/m³."""
    jam_lokal = ((jam // 3600) + par["utc_offset_jam"]) % 24
    bu, bm, w = [], [], []
    for h in range(24):
        mh = jam_lokal == h
        if mh.sum() < 16:
            continue
        ph, ch = P[mh], c[mh]
        a25, a75 = np.percentile(ph, [25, 75])
        if a75 <= a25:
            continue
        bu.append(ch[ph >= a75].mean() - ch[ph <= a25].mean())
        bm.append(ph[ph >= a75].mean() - ph[ph <= a25].mean())
        w.append(mh.sum())
    if not w:
        return float("nan"), float("nan")
    return float(np.average(bu, weights=w)), float(np.average(bm, weights=w))


def latar_stasiun(sis, baris: np.ndarray, n_st: int, persen: float, P: np.ndarray | None = None,
                  cara: str = "p10", par: dict | None = None) -> np.ndarray:
    """Latar tiap baris (µg/m³), dihitung dari baris `baris` saja.

    p10      : persentil `persen` kadar terukur per stasiun.
    hulu     : rata-rata kadar terukur per stasiun pada jam stasiun di hulu tambang (plume model
               kuartil bawah stasiun itu).
    hulu_jam : sama, per stasiun × jam lokal (pola harian latar ikut terbawa).
    regional : latar khas stasiun × anomali regional jam yang sama. Latar khas m_i = rata-rata kadar
               stasiun saat di hulu tambang (plume model ≤ kuartil bawahnya) pada `baris`. Anomali jam t
               = median c_j,t / m_j di stasiun LAIN yang sedang di hulu (bila tidak ada, semua stasiun
               lain). Stasiun yang dinilai tidak ikut menaksir anomalinya sendiri. Cara ini bisa dipakai
               peta operasional, karena kadar AQMS jam berjalan tersedia.
    Hasil berupa array per baris semua data (bukan per stasiun), supaya bisa per jam lokal."""
    out = np.full(len(sis.c), np.nan)
    jam_lokal = ((sis.jam // 3600) + (par or {}).get("utc_offset_jam", 8)) % 24
    if cara == "regional":
        batas, khas = np.full(n_st, np.inf), np.full(n_st, np.nan)
        for i in range(n_st):
            m = baris & (sis.stasiun == i)
            if m.any():
                batas[i] = np.percentile(P[m], 25)
                khas[i] = sis.c[m & (P <= batas[i])].mean()
        hulu = P <= batas[sis.stasiun]
        z = sis.c / khas[sis.stasiun]
        urut = np.argsort(sis.jam, kind="stable")
        jam_u, awal = np.unique(sis.jam[urut], return_index=True)
        for k in range(len(jam_u)):
            idx = urut[awal[k]:(awal[k + 1] if k + 1 < len(jam_u) else len(urut))]
            for r in idx:
                lain = idx[idx != r]
                if not len(lain):
                    continue
                lain = lain[np.isfinite(z[lain])]
                if not len(lain) or not np.isfinite(khas[sis.stasiun[r]]):
                    continue
                pilih = lain[hulu[lain]]
                out[r] = khas[sis.stasiun[r]] * np.median(z[pilih if len(pilih) else lain])
        return out
    for i in range(n_st):
        mi = sis.stasiun == i
        m = baris & mi
        if not m.any():
            continue
        if cara == "p10":
            out[mi] = np.percentile(sis.c[m], persen)
            continue
        hulu = m & (P <= np.percentile(P[m], 25))
        if cara == "hulu":
            out[mi] = sis.c[hulu].mean()
            continue
        dasar = sis.c[hulu].mean()
        for h in range(24):
            mh = hulu & (jam_lokal == h)
            out[mi & (jam_lokal == h)] = sis.c[mh].mean() if mh.sum() >= 8 else dasar
    return out


def kalibrasi(sis, P: np.ndarray, baris: np.ndarray, stasiun: list[dict], par: dict) -> tuple[float, dict]:
    """Faktor skala plume = Σ beda terukur / Σ beda model (kontras hilir–hulu) semua stasiun."""
    per, su, sm = {}, 0.0, 0.0
    for i, s in enumerate(stasiun):
        m = baris & (sis.stasiun == i)
        if m.sum() < 200:
            continue
        u, mo = kontras(sis.c[m], P[m], sis.jam[m], par)
        if not (np.isfinite(u) and np.isfinite(mo)):
            continue
        per[s["uid"]] = {"beda_ukur": _bulat(u, 1), "beda_model": _bulat(mo, 1)}
        su += u
        sm += mo
    return (su / sm if sm > 0 else float("nan")), per


def evaluasi(sis, sumbang: np.ndarray, baris: np.ndarray, latar: np.ndarray, alpha: float,
             stasiun: list[dict], par: dict) -> dict:
    """Ukuran kinerja pada baris terpilih untuk kadar = latar + alpha × plume."""
    P = alpha * sumbang.sum(axis=1)
    baris = baris & np.isfinite(latar)        # jam tanpa latar (mis. hanya satu stasiun berdata) dilewati
    c, st = sis.c[baris], sis.stasiun[baris]
    L, Pb = latar[baris], P[baris]
    krit = par["kriteria"]
    jenis_kel = np.array([k.split(":")[-1] for k in sis.kelompok])
    sb = sumbang[baris]
    su, sm, positif, n_kontras = 0.0, 0.0, 0, 0
    per_st = {}
    for i, s in enumerate(stasiun):
        m = st == i
        if m.sum() < 48:
            continue
        lebih = c[m] - L[m]
        u, mo = kontras(c[m], Pb[m], sis.jam[baris][m], par)
        if np.isfinite(u) and np.isfinite(mo):
            su, sm, n_kontras, positif = su + u, sm + mo, n_kontras + 1, positif + (u > 0)
        per_st[s["uid"]] = {
            "n": int(m.sum()), "rata_ukur": _bulat(c[m].mean(), 1), "latar": _bulat(L[m].mean(), 1),
            "lebih_rata": _bulat(lebih.mean(), 1), "plume_rata": _bulat(Pb[m].mean(), 1),
            "plume_p95": _bulat(np.percentile(Pb[m], 95), 1),
            "model": validasi.metrik(c[m], L[m] + Pb[m], krit),
            "latar_saja": validasi.metrik(c[m], L[m], krit),
            "kontras_hilir_hulu": {"ukur": _bulat(u, 1), "model": _bulat(mo, 1)},
            "porsi_plume_per_jenis": {j: _bulat(sb[m][:, jenis_kel == j].sum() / max(sb[m].sum(), 1e-12), 3)
                                      for j in JENIS},
        }
    return {
        "alpha": _bulat(alpha, 4), "baris": int(baris.sum()),
        "latar_saja": validasi.metrik(c, L, krit),
        "latar_plus_plume": validasi.metrik(c, L + Pb, krit),
        "kontras": {"rasio_ukur_model": _bulat(su / sm, 3) if sm > 0 else None,
                    "stasiun_positif": f"{positif} dari {n_kontras}"},
        "per_stasiun": per_st,
    }


def efek_tetap(sis, P: np.ndarray, n_st: int) -> dict:
    """R² latar stasiun + anomali regional per jam, tanpa dan dengan plume tetap, serta skala terbaik."""
    _, jt = np.unique(sis.jam, return_inverse=True)
    n_jam = int(jt.max()) + 1
    b0, r0 = inversi._efek_tetap(sis.c, sis.stasiun, jt, n_st, n_jam)
    b1, r1 = inversi._efek_tetap(sis.c - P, sis.stasiun, jt, n_st, n_jam)
    cr = inversi._buang_efek_tetap(sis.c, sis.stasiun, jt, n_st, n_jam)
    pr = inversi._buang_efek_tetap(P, sis.stasiun, jt, n_st, n_jam)
    return {"r2_tanpa_plume": _bulat(_r2(sis.c, sis.c - b0[sis.stasiun] - r0[jt]), 4),
            "r2_dengan_plume": _bulat(_r2(sis.c, sis.c - P - b1[sis.stasiun] - r1[jt]), 4),
            "skala_kuadrat_terkecil": _bulat(float(cr @ pr / (pr @ pr)) if pr @ pr > 0 else float("nan"), 4)}


def uji_polutan(pol: str, stasiun: list[dict], obs: dict, met: dict, hujan: dict, ks: list, akt: dict,
                par: dict, t_pisah: int | None, cara_latar: str = "p10") -> dict:
    sis, sumbang = hitung_plume(pol, stasiun, obs, met, hujan, ks, akt, par)
    if sumbang is None:
        return {"catatan": f"baris layak terlalu sedikit ({len(sis.c)})", "jam_ditolak": sis.alasan_ditolak}
    n_st, persen = len(stasiun), par["persentil_latar_tahan_stasiun"]
    semua = np.ones(len(sis.c), bool)
    P1 = sumbang.sum(axis=1)
    hasil = {
        "baris": int(len(sis.c)), "jam_ditolak": sis.alasan_ditolak, "latar": cara_latar,
        "tanpa_kalibrasi": evaluasi(sis, sumbang, semua, latar_stasiun(sis, semua, n_st, persen, P1, cara_latar, par),
                                    1.0, stasiun, par),
        "efek_tetap": efek_tetap(sis, sumbang.sum(axis=1), n_st),
    }
    if t_pisah:
        latih = sis.jam < t_pisah
        uji = ~latih
        alpha, per = kalibrasi(sis, sumbang.sum(axis=1), latih, stasiun, par)
        latar = latar_stasiun(sis, latih, n_st, persen, P1, cara_latar, par)
        hasil["kalibrasi"] = {
            "latih_sampai_unix": t_pisah, "alpha": _bulat(alpha, 4), "kontras_latih_per_stasiun": per,
            "uji_tanpa_kalibrasi": evaluasi(sis, sumbang, uji, latar, 1.0, stasiun, par),
            "uji_terkalibrasi": evaluasi(sis, sumbang, uji, latar, alpha, stasiun, par),
        }
    return hasil


def _cetak(nama: str, ev: dict) -> None:
    lp, ls = ev["latar_plus_plume"], ev["latar_saja"]
    print(f"  {nama:22s} α={ev['alpha']:<7} n={ev['baris']:<6} latar+plume FB {lp.get('fb')!s:>6} "
          f"FAC2 {lp.get('fac2')!s:>5} NMSE {lp.get('nmse')!s:>6} r {lp.get('r')!s:>6} lulus {lp.get('lulus')}"
          f" | latar saja FB {ls.get('fb')!s:>5} FAC2 {ls.get('fac2')!s:>5} NMSE {ls.get('nmse')!s:>5}"
          f" r {ls.get('r')!s:>6} lulus {ls.get('lulus')}"
          f" | kontras ukur/model {ev['kontras']['rasio_ukur_model']} ({ev['kontras']['stasiun_positif']} positif)")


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
    ap.add_argument("--latih-sampai", default=None,
                    help="tanggal pisah kalibrasi: faktor skala dihitung sebelum tanggal ini, diuji sesudahnya")
    ap.add_argument("--latar", choices=["p10", "hulu", "hulu_jam", "regional"], default="regional",
                    help="cara menaksir latar tiap stasiun (lihat latar_stasiun)")
    ap.add_argument("--rinci", action="store_true", help="cetak tabel per stasiun")
    ap.add_argument("--keluar", default=None)
    a = ap.parse_args()
    par = parameter.muat_parameter(a.parameter)
    # Batas kelas stabilitas hasil kalibrasi berlaku untuk jalur AP-42 (kecuali file --parameter menimpanya).
    par.setdefault("kelas_paling_stabil", par["kalibrasi_ap42"]["kelas_paling_stabil"])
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
        "versi": "uji-emisi-ap42-2",
        "dibuat": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "periode": {"mulai": a.mulai, "selesai": a.selesai},
        "faktor_emisi": par["faktor_emisi"], "kalibrasi_tersimpan": par["kalibrasi_ap42"],
        "kelas_paling_stabil": par["kelas_paling_stabil"],
        "asumsi": {k: v for k, v in parameter.ASUMSI.items() if k.startswith("faktor_emisi")},
        "inventaris": inventaris(ks, akt, met[stasiun[0]["uid"]], par, t0, t1),
        "polutan": {},
    }
    print(f"\nInventaris TSP rata-rata (ton/tahun), angin ERA5 di {stasiun[0]['nama']}:")
    for site, d in hasil["inventaris"]["tsp"].items():
        print(f"  {site:10s} " + "  ".join(f"{j} {v['t_tahun']:>6}" for j, v in d.items()))

    t_pisah = None
    if a.latih_sampai:
        d = date.fromisoformat(a.latih_sampai)
        t_pisah = int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())
    for pol in a.polutan.split(","):
        t = time.time()
        hp = uji_polutan(pol, stasiun, obs, met, hujan, ks, akt, par, t_pisah, a.latar)
        hasil["polutan"][pol] = hp
        if "catatan" in hp:
            print(f"\n=== {pol.upper()}: {hp['catatan']}")
            continue
        print(f"\n=== {pol.upper()}  ({hp['baris']} baris, {time.time() - t:.0f} s)  efek tetap: {hp['efek_tetap']}")
        _cetak("semua, tanpa kalibrasi", hp["tanpa_kalibrasi"])
        if "kalibrasi" in hp:
            _cetak("uji, tanpa kalibrasi", hp["kalibrasi"]["uji_tanpa_kalibrasi"])
            _cetak("uji, terkalibrasi", hp["kalibrasi"]["uji_terkalibrasi"])
        if a.rinci:
            ev = hp["kalibrasi"]["uji_terkalibrasi"] if "kalibrasi" in hp else hp["tanpa_kalibrasi"]
            print("  stasiun        n   ukur latar plume   p95 | model FB  FAC2  NMSE    r | latar saja FB  FAC2  NMSE    r"
                  " | kontras ukur/model  porsi jalan/pit/disp/cpp")
            for uid, m in ev["per_stasiun"].items():
                po, mo, ls, k = m["porsi_plume_per_jenis"], m["model"], m["latar_saja"], m["kontras_hilir_hulu"]
                print(f"  {uid:8s} {m['n']:5d} {m['rata_ukur']:6} {m['latar']:5} {m['plume_rata']:5} {m['plume_p95']:6}"
                      f" | {mo.get('fb')!s:>6} {mo.get('fac2')!s:>5} {mo.get('nmse')!s:>5} {mo.get('r')!s:>6}"
                      f" | {ls.get('fb')!s:>6} {ls.get('fac2')!s:>5} {ls.get('nmse')!s:>5} {ls.get('r')!s:>6}"
                      f" | {k['ukur']!s:>7}/{k['model']!s:<7}  "
                      + "/".join(f"{po[j]:.2f}" if po[j] is not None else "-" for j in JENIS))

    out = Path(a.keluar or parameter.DATA_DIR / f"uji_emisi_ap42_{a.mulai}_{a.selesai}.json")
    out.write_text(json.dumps(hasil, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nSelesai dalam {time.time() - mulai_proses:.0f} s → {out}")


if __name__ == "__main__":
    main()
