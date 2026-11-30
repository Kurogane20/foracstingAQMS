"""Uji kualitatif peta pola: apakah jam ketika stasiun berada di area pola yang pekat memang
menunjukkan kadar di atas latar stasiun dan anomali regional?

Untuk tiap baris inversi (stasiun × jam yang layak: bukan angin tenang, hujan, atau jam peledakan):
  pola   = A · q_pola        (A: sumbangan tiap kelompok per g/s di lokasi stasiun, q_pola: bobot peta pola)
  sisa   = ukur − latar_stasiun − anomali_regional_per_jam   (efek tetap tanpa plume)
Bila peta pola bermakna, sisa naik bersama pola. Pembanding:
  - "luas sama": bobot lama (emisi sama per luas permukaan aktif);
  - "angin dibalik": A dihitung ulang dengan arah angin diputar 180°. Bila pola benar-benar menangkap
    arah sebaran, versi terbalik harus lebih buruk.

Data sensor dari basis data (replica) TANPA baris estimasi (sumber_data = 'estimasi') dan tanpa
periode yang diketahui bukan hasil ukur (dispersi.mutu_data.DIKECUALIKAN: simulasi logger AQI06B dan
AQI05S, PM AQI02B/03B/02L = TSP × faktor acak). Angin ERA5.

    python scripts/dispersi_uji_pola.py --mulai 2026-08-04 --selesai 2026-11-03 --polutan tsp
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.dispersi import inversi, jalankan, meteo, mutu_data, parameter, peta, sumber  # noqa: E402

def ukuran(pola: np.ndarray, sisa: np.ndarray, st: np.ndarray, hari: np.ndarray, n_boot: int, rng) -> dict:
    """Korelasi Spearman dan selisih rata-rata sisa (pola ≥ P90 stasiun dikurangi pola ≤ median stasiun)."""
    rho = float(spearmanr(pola, sisa).statistic)
    atas = np.zeros(len(pola), bool)
    bawah = np.zeros(len(pola), bool)
    per_stasiun = {}
    for i in np.unique(st):
        m = st == i
        if m.sum() < 200 or np.all(pola[m] == pola[m][0]):
            continue
        p90, p50 = np.percentile(pola[m], 90), np.percentile(pola[m], 50)
        a, b = m & (pola >= p90), m & (pola <= p50)
        atas |= a
        bawah |= b
        per_stasiun[int(i)] = {"n": int(m.sum()), "rho": round(float(spearmanr(pola[m], sisa[m]).statistic), 3),
                               "selisih": round(float(sisa[a].mean() - sisa[b].mean()), 2)}

    def selisih(idx):
        a, b = idx[atas[idx]], idx[bawah[idx]]
        return sisa[a].mean() - sisa[b].mean() if len(a) and len(b) else np.nan

    semua = np.arange(len(pola))
    nilai = float(selisih(semua))
    # Bootstrap per hari: jam-jam dalam satu hari saling berkorelasi
    hari_u = np.unique(hari)
    baris_hari = {h: np.flatnonzero(hari == h) for h in hari_u}
    boot = []
    for _ in range(n_boot):
        pilih = rng.choice(hari_u, size=len(hari_u), replace=True)
        boot.append(selisih(np.concatenate([baris_hari[h] for h in pilih])))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return {"rho": round(rho, 3), "selisih_atas_bawah": round(nilai, 2), "ci95": [round(float(lo), 2), round(float(hi), 2)],
            "per_stasiun": per_stasiun}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mulai", default="2026-08-04")
    ap.add_argument("--selesai", default="2026-11-03")
    ap.add_argument("--polutan", default="tsp")
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--keluar", default=None)
    a = ap.parse_args()
    mulai, selesai = date.fromisoformat(a.mulai), date.fromisoformat(a.selesai)
    pol = a.polutan
    par = parameter.muat_parameter()
    obs, dikecualikan = mutu_data.saring(jalankan.obs_dari_db(mulai, selesai, par))
    stasiun = [s for s in sumber.STASIUN if s["uid"] in obs]
    met = {s["uid"]: meteo.ambil_era5(s["lat"], s["lon"], mulai, selesai, parameter.DATA_DIR / "cache_era5")
           for s in stasiun}
    hujan = meteo.muat_hujan_segmen(parameter.DATA_DIR / "hujan_per_jam.csv")
    fitur = sumber.muat_geojson(parameter.DATA_DIR / "sumber.geojson")
    kel = sumber.susun_kelompok(fitur, jalankan.PROYEKSI, par, par["ukuran_sel_inversi_m"], stasiun=stasiun)

    def sistem(met_pakai):
        return inversi.susun_sistem(pol, stasiun, obs, met_pakai, hujan, kel, jalankan.PROYEKSI, par)

    sis = sistem(met)
    met_balik = {u: {j: {**m, "arah": (m["arah"] + 180.0) % 360.0} for j, m in c.items()} for u, c in met.items()}
    sis_balik = sistem(met_balik)

    def q_vektor(sis_, par_):
        q = peta.q_pola(kel, par_, pol)
        return np.array([q.get(k, {}).get("q", 0.0) for k in sis_.kelompok])

    par_luas = dict(par)
    luas = {}
    for k in kel:
        luas[k.jenis] = luas.get(k.jenis, 0.0) + peta._luas_aktif_m2(k, par)
    par_luas["porsi_emisi_pola"] = {pol: {j: v / sum(luas.values()) for j, v in luas.items()}}

    def sisa_dari(sis_):
        _, jt = np.unique(sis_.jam, return_inverse=True)
        b, r = inversi._efek_tetap(sis_.c, sis_.stasiun, jt, len(stasiun), int(jt.max()) + 1)
        return sis_.c - b[sis_.stasiun] - r[jt]

    rng = np.random.default_rng(0)
    hasil = {"periode": {"mulai": a.mulai, "selesai": a.selesai}, "polutan": pol, "baris": int(len(sis.c)),
             "stasiun": [s["uid"] for s in stasiun], "dikecualikan": dikecualikan,
             "varian": {}}
    for nama, sis_, par_ in (("bobot Katestone", sis, par), ("luas sama", sis, par_luas),
                             ("angin dibalik (Katestone)", sis_balik, par)):
        pola = sis_.A @ q_vektor(sis_, par_)
        hari = (sis_.jam // 86400).astype(int)
        hasil["varian"][nama] = ukuran(pola, sisa_dari(sis_), sis_.stasiun, hari, a.bootstrap, rng)
        v = hasil["varian"][nama]
        print(f"{nama:28s} rho {v['rho']:+.3f}  selisih sisa (pola P90 − ≤median) {v['selisih_atas_bawah']:+.2f} µg/m³ "
              f"CI95 [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]")
    for i, s in enumerate(stasiun):
        v = hasil["varian"]["bobot Katestone"]["per_stasiun"].get(i)
        if v:
            print(f"   {s['uid']}: n {v['n']}, rho {v['rho']:+.3f}, selisih {v['selisih']:+.2f}")
    keluar = Path(a.keluar) if a.keluar else parameter.DATA_DIR / f"uji_pola_{pol}_{a.mulai}_{a.selesai}.json"
    keluar.write_text(json.dumps(hasil, ensure_ascii=False, indent=1))
    print("disimpan:", keluar)


if __name__ == "__main__":
    main()
