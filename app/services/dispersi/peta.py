"""Peta kenaikan kadar debu akibat tambang (µg/m³) dari laju emisi hasil inversi.

Peta hanya memuat sumbangan tambang. Latar stasiun dan anomali regional tidak
ditambahkan, karena keduanya tidak punya sebaran ruang yang diketahui di luar
lokasi stasiun (gaya laporan AERMOD: kenaikan dari sumber yang dimodelkan).

Empat pilihan `sertakan`:
  - "teridentifikasi": kadar (µg/m³) dari Q hasil inversi, hanya untuk kelompok yang
    teridentifikasi DAN bila model lolos gerbang kelayakan lapor. Selama gerbang gagal,
    peta kosong dengan peringatan.
  - "pola": POLA SEBARAN RELATIF, bukan kadar. Total emisi tiap jenis sumber mengikuti pembagian
    tipikal tambang batubara terbuka (emisi_tipikal.py, Katestone 2011), dibagi ke kelompok menurut
    luas permukaan aktif (jalan angkut: panjang × lebar jalan). Nilai dinormalkan terhadap kadar
    puncak pada cuaca acuan tetap (parameter cuaca_acuan_pola), jadi bisa dibandingkan antarjam dan
    antarhari; di atas 1 = penyebaran lebih buruk daripada acuan. Hasil inversi tidak dipakai, jadi
    Q yang tidak terbatasi data (pernah ratusan g/s) tidak bisa menghasilkan angka liar.
    "semua" (pilihan lama) diperlakukan sama dengan "pola".
  - "estimasi": kenaikan kadar akibat tambang (µg/m³), ESTIMASI TERKALIBRASI, hanya untuk polutan yang
    punya faktor skala di parameter kalibrasi_ap42 (saat ini TSP). Q dihitung dari data aktivitas dengan
    faktor emisi AP-42 (emisi_ap42.py) untuk semua sumber, massa dibagi ke kelas ukuran yang diangkut
    terpisah, lalu dikalikan faktor skala hasil kalibrasi terhadap kontras hilir–hulu AQMS
    (scripts/dispersi_uji_emisi.py), dengan batas kelas stabilitas yang sama. Hasil inversi tidak dipakai.
    Kadar TSP terukur terakhir di tiap stasiun AQMS disertakan sebagai konteks latar.
  - "inversi_jam": kadar (µg/m³) dari Q wakil (rata-rata terpangkas) inversi per jam per segmen
    (metode tenaga ahli, inversi_jam.py), dengan rumus dan sebaran ukuran partikel yang sama dengan
    inversinya. Hanya segmen yang lolos uji daya jelas (latar + Q lebih tepat daripada latar saja di
    stasiun yang disisihkan); selama uji gagal, peta kosong dengan peringatan.
    mode "maks_24j" (hanya untuk "inversi_jam"): hari dengan rata-rata 24 jam tertinggi selama periode
    inversi, dihitung saat inversi (inversi_jam.maks_24j) dan dibandingkan dengan baku mutu 24 jam.
  - "inversi_jam_indikatif": sama dengan "inversi_jam", tetapi selama belum lolos uji memetakan Q wakil
    semua segmen yang punya Q (termasuk segmen satu sensor yang tidak bisa diuji), ditandai indikatif.
    Peta 24 jam tertinggi memakai hasil paksaan (scripts/dispersi_inversi_jam.py --paksa-maks-24j).
"""
from __future__ import annotations

import copy
import hashlib
import re
import json
import logging
import math
import threading
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np

from app.services.dispersi import dem, emisi_ap42, openpit, emisi_tipikal, fisika, inversi_jam, meteo, parameter, sumber
from app.services.dispersi.sumber import Kelompok

WITA = timezone(timedelta(hours=8))
MAKS_PASANGAN = 2_000_000          # titik × elemen per potongan hitung, membatasi memori


def kelompok_peta(fitur: list[dict], par: dict, stasiun: list[dict], proj: sumber.Proyeksi) -> list[Kelompok]:
    """Kelompok sumber dengan sel kasar untuk peta (aturan keanggotaan sama dengan inversi)."""
    p = copy.deepcopy(par)
    p["spasi_jalan_m"] = par["ukuran_sel_peta_m"]
    return sumber.susun_kelompok(fitur, proj, p, par["ukuran_sel_peta_m"], stasiun=stasiun)


def pilih_q(hasil: dict, polutan: str, sertakan: str) -> dict[str, dict]:
    """{kunci_kelompok: {"q": g/s, "status": ...}} untuk kelompok yang dipetakan."""
    hp = hasil["polutan"].get(polutan) or {}
    out = {}
    if sertakan == "teridentifikasi" and not (hp.get("kelayakan_lapor") or {}).get("layak"):
        return out          # model belum terbukti menambah daya jelas → tidak ada Q yang layak dipetakan
    for e in hp.get("emisi", []):
        q = e.get("q_g_s")
        if q is None or q <= 0:
            continue
        if sertakan == "teridentifikasi" and e.get("status") != "teridentifikasi":
            continue
        out[e["kelompok"]] = {"q": float(q), "status": e.get("status"), "ci95_g_s": e.get("ci95_g_s")}
    return out


SERTAKAN_JAM = ("inversi_jam", "inversi_jam_indikatif")


def indikatif_jam(hasil: dict | None, polutan: str, sertakan: str) -> bool:
    """True bila peta inversi per jam ditampilkan tanpa lolos uji (pilihan indikatif, model belum layak)."""
    kl = (((hasil or {}).get("polutan") or {}).get(polutan) or {}).get("kelayakan_lapor") or {}
    return sertakan == "inversi_jam_indikatif" and not kl.get("layak")


def pilih_q_jam(hasil: dict, polutan: str, indikatif: bool = False) -> dict[str, dict]:
    """Q wakil hasil inversi per jam, hanya kelompok di segmen yang lolos uji daya jelas. indikatif=True:
    selama belum lolos uji, semua kelompok dengan Q wakil > 0 (peta ditandai indikatif)."""
    hp = hasil["polutan"].get(polutan) or {}
    kl = hp.get("kelayakan_lapor") or {}
    if not kl.get("layak"):
        if not indikatif:
            return {}
        return {e["kelompok"]: {"q": float(e["q_wakil_g_s"]), "status": "indikatif", "segmen": e["segmen"],
                                "n_jam": e["n_jam"], "q_median_g_s": e.get("q_median_g_s"), "q_p95_g_s": e.get("q_p95_g_s")}
                for e in hp.get("emisi", []) if e.get("q_wakil_g_s") and e["q_wakil_g_s"] > 0}
    segmen = set(kl.get("segmen_layak") or [])
    return {e["kelompok"]: {"q": float(e["q_wakil_g_s"]), "status": "inversi_jam", "segmen": e["segmen"],
                            "n_jam": e["n_jam"], "q_median_g_s": e.get("q_median_g_s"), "q_p95_g_s": e.get("q_p95_g_s")}
            for e in hp.get("emisi", [])
            if e["segmen"] in segmen and e.get("q_wakil_g_s") and e["q_wakil_g_s"] > 0}


def _peringatan_jam(hasil: dict, polutan: str, q_pakai: dict, indikatif: bool = False) -> list[str]:
    hp = hasil["polutan"].get(polutan) or {}
    u = hp.get("uji_daya_jelas") or {}
    s = u.get("semua") or {}
    angka = lambda x: "-" if x is None else f"{x:+.1f}".replace(".", ",")
    w = ["INDIKATIF: model belum lolos uji daya jelas; peta memakai laju emisi semua segmen yang punya Q, termasuk "
         "segmen satu sensor yang tidak bisa diuji. Nilai tidak untuk dilaporkan atau dibandingkan dengan baku mutu."
         ] if indikatif else []
    w += [f"Laju emisi dari inversi per jam per segmen (metode tenaga ahli) periode {hasil['periode']['mulai']}–"
         f"{hasil['periode']['selesai']}; peta memakai Q wakil (rata-rata terpangkas P5–P95) tiap kelompok sumber."]
    if s:
        lo, hi = s.get("ci95_perbaikan_mae") or [None, None]
        w.append(f"Uji stasiun yang disisihkan ({s['n']} jam-stasiun): dibanding latar saja, galat rata-rata berubah "
                 f"{angka(s.get('perbaikan_mae'))} µg/m³ (CI95 {angka(lo)} s.d. {angka(hi)}; positif = Q membantu).")
    if u.get("segmen_tanpa_uji"):
        w.append("Segmen dengan satu sensor tidak bisa diuji" + (" (ikut dipetakan, indikatif): " if indikatif
                 else " dan tidak dipetakan: ") + ", ".join(str(x) for x in u["segmen_tanpa_uji"]) + ".")
    kl = hp.get("kelayakan_lapor") or {}
    if not kl.get("layak"):
        w.append("Belum lolos uji daya jelas: " + "; ".join(kl.get("alasan", [])) + (". Ditampilkan indikatif."
                                                                                     if indikatif else ". Peta kosong."))
    elif not q_pakai:
        w.append("Tidak ada kelompok sumber di segmen yang lolos uji; peta kosong.")
    w.append("Peta adalah kenaikan kadar akibat sumber tambang yang dimodelkan, tanpa latar.")
    w.append("Sebaran ukuran partikel, latar tetap, dan pantulan tanah masih asumsi (lihat 'asumsi').")
    return w


def medan_psd(kel: list[Kelompok], q_pakai: dict[str, dict], met_j: dict, stasiun: list[dict],
              proj: sumber.Proyeksi, par: dict, psd: list, ge: np.ndarray, gn: np.ndarray,
              per_kelompok: dict | None = None, zg: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Medan untuk sebaran ukuran [(diameter µm, fraksi massa)]; satu ukuran = hitung_medan biasa."""
    if len(psd) == 1 and psd[0][1] == 1.0:
        return hitung_medan(kel, q_pakai, met_j, stasiun, proj, par, psd[0][0], ge, gn, per_kelompok=per_kelompok,
                            zg=zg)
    total, pk = np.zeros(len(ge)), {}
    for d, f in psd:
        q_f = {k: {**v, "q": v["q"] * f} for k, v in q_pakai.items()}
        medan, _ = hitung_medan(kel, q_f, met_j, stasiun, proj, par, float(d), ge, gn, per_kelompok=pk, zg=zg)
        total += medan
    if per_kelompok is not None:
        for k, v in pk.items():
            per_kelompok[k] = per_kelompok.get(k, 0.0) + v
    return total, {k: float(v.max()) for k, v in pk.items()}


# Jumlah laju emisi semua kelompok pada peta pola (g/s). Tidak berpengaruh pada hasil karena medan
# dinormalkan terhadap cuaca acuan; dipilih supaya angka mentah berorde kadar nyata.
Q_TOTAL_POLA = 100.0


def porsi_emisi_pola(par: dict, polutan: str) -> dict[str, float]:
    """Proporsi emisi per jenis sumber: penimpa parameter.json bila ada, selain itu tabel Katestone."""
    timpa = (par.get("porsi_emisi_pola") or {}).get(polutan)
    return dict(timpa) if timpa else emisi_tipikal.porsi_jenis(polutan)


def _luas_aktif_m2(k: Kelompok, par: dict) -> float:
    sel = par["ukuran_sel_inversi_m"]
    return k.luas_ha * 1e4 + k.panjang_km * 1000.0 * par["lebar_jalan_m"] + k.titik * sel * sel


def q_pola(kelompok: list[Kelompok], par: dict, polutan: str) -> dict[str, dict]:
    """Q relatif peta pola: total emisi tiap jenis sumber mengikuti porsi_emisi_pola, lalu dibagi ke
    kelompok jenis itu menurut luas permukaan aktif (jalan angkut: panjang × lebar jalan)."""
    luas = {k.kunci: _luas_aktif_m2(k, par) for k in kelompok}
    luas_jenis: dict[str, float] = {}
    for k in kelompok:
        luas_jenis[k.jenis] = luas_jenis.get(k.jenis, 0.0) + luas[k.kunci]
    porsi = porsi_emisi_pola(par, polutan)
    ada = {j for j, v in luas_jenis.items() if v > 0 and porsi.get(j, 0.0) > 0}
    total_porsi = sum(porsi[j] for j in ada)
    out = {}
    for k in kelompok:
        if k.jenis not in ada or luas[k.kunci] <= 0:
            continue
        bagian = porsi[k.jenis] / total_porsi * luas[k.kunci] / luas_jenis[k.jenis]
        out[k.kunci] = {"q": Q_TOTAL_POLA * bagian, "status": "pola", "porsi_emisi": round(bagian, 4),
                        "luas_aktif_ha": round(luas[k.kunci] / 1e4, 1)}
    return out


def _stasiun_wakil(k: Kelompok, stasiun: list[dict], proj: sumber.Proyeksi) -> dict:
    """Stasiun di segmen kelompok yang paling dekat ke pusat kelompok (sumber cuaca)."""
    seg = int(re.search(r"segmen(\d+)", k.kunci).group(1))
    calon = [s for s in stasiun if s["segmen"] == seg] or stasiun
    ce, cn = float(np.average(k.timur, weights=k.bobot)), float(np.average(k.utara, weights=k.bobot))

    def jarak(s):
        se, sn = proj.ke_meter(s["lat"], s["lon"])
        return math.hypot(float(se) - ce, float(sn) - cn)
    return min(calon, key=jarak)


def grid_untuk(kelompok: list[Kelompok], langkah_m: float, tepi_m: float = 3000.0):
    e = np.concatenate([k.timur for k in kelompok])
    n = np.concatenate([k.utara for k in kelompok])
    xs = np.arange(e.min() - tepi_m, e.max() + tepi_m + langkah_m, langkah_m)
    ys = np.arange(n.min() - tepi_m, n.max() + tepi_m + langkah_m, langkah_m)
    ge, gn = np.meshgrid(xs, ys)
    return ge.ravel(), gn.ravel()


def kontribusi_kelompok(k: Kelompok, ge: np.ndarray, gn: np.ndarray, met: dict, diameter_um: float,
                        par: dict, jangkauan_m: float, zg: np.ndarray | None = None) -> np.ndarray:
    """Kadar di titik grid untuk kelompok k yang melepas 1 g/s (µg/m³)."""
    out = np.zeros(len(ge))
    m = ((ge >= k.timur.min() - jangkauan_m) & (ge <= k.timur.max() + jangkauan_m) &
         (gn >= k.utara.min() - jangkauan_m) & (gn <= k.utara.max() + jangkauan_m))
    if not m.any():
        return out
    pe, pn = ge[m], gn[m]
    zr = zg[m][:, None] if (zg is not None and k.z is not None and par.get("pakai_dem")) else None
    kelas = met["kelas"]
    vs = fisika.kecepatan_jatuh(diameter_um, par["jenis"][k.jenis]["densitas_kg_m3"], met["suhu_k"])
    vd = max(vs, par["vd_min_m_s"])
    u = fisika.angin_di_ketinggian(met["u10"], float(k.h[0]), kelas, par["eksponen_angin"], par["angin_min_m_s"])
    acc = np.zeros(len(pe))
    el = np.arange(len(k.bobot))
    pakai_pit = bool(par.get("openpit") and k.pit)
    if pakai_pit:                                        # elemen pit lewat algoritme open pit (openpit.py)
        el = np.setdiff1d(el, np.concatenate([p.idx for p in k.pit]))
    potong = max(1, MAKS_PASANGAN // max(len(pe), 1))
    for a in range(0, len(el), potong):
        b = el[a:a + potong]
        x, y = fisika.ke_koordinat_plume(pe[:, None] - k.timur[None, b], pn[:, None] - k.utara[None, b], met["arah"])
        h = k.h[None, b] if zr is None else dem.tinggi_efektif(k.h[None, b], k.z[None, b], zr)
        c = fisika.konsentrasi_per_q(x, y, par["tinggi_sensor_m"], h, u, kelas, vs, vd,
                                     k.sy0[None, b], k.sz0[None, b], rumus=par["rumus"])
        acc += (c * k.bobot[None, b]).sum(axis=1)
    if pakai_pit:
        zp = None if zr is None else zr[:, 0]
        cp = openpit.kontribusi(k, pe, pn, zp, met, diameter_um, par, par["rumus"])
        cp[openpit.di_dalam_pit(k, pe, pn)] = 0.0       # reseptor di dalam pit tidak dihitung (AERMOD)
        acc += cp
    out[m] = acc
    return out


def hitung_medan(kelompok: list[Kelompok], q_pakai: dict[str, dict], met_per_uid: dict[str, dict],
                 stasiun: list[dict], proj: sumber.Proyeksi, par: dict, diameter_um: float,
                 ge: np.ndarray, gn: np.ndarray, per_kelompok: dict | None = None,
                 zg: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Jumlah sumbangan semua kelompok terpakai pada satu jam cuaca (zg: elevasi titik grid, bila DEM).

    Hasil: (medan, puncak tiap kelompok, tanpa pembulatan). Bila `per_kelompok` diberikan, medan
    tiap kelompok ditambahkan ke dalamnya (untuk puncak rata-rata 24 jam per kelompok).
    """
    total = np.zeros(len(ge))
    puncak = {}
    for k in kelompok:
        if k.kunci not in q_pakai:
            continue
        st = _stasiun_wakil(k, stasiun, proj)
        met = met_per_uid.get(st["uid"])
        if met is None:
            continue
        met = meteo.lengkapi(met, par)
        if met["u10"] < par["angin_tenang_m_s"]:
            met = dict(met, u10=par["angin_tenang_m_s"])   # angin tenang: batas bawah, ditandai di hasil
        c = q_pakai[k.kunci]["q"] * kontribusi_kelompok(k, ge, gn, met, diameter_um, par,
                                                        par.get("jangkauan_peta_km", 20.0) * 1000.0, zg)
        total += c
        puncak[k.kunci] = float(c.max())
        if per_kelompok is not None:
            per_kelompok[k.kunci] = per_kelompok.get(k.kunci, 0.0) + c
    return total, puncak


def ringkasan_uji_pola(polutan: str) -> str | None:
    """Kalimat dari hasil terbaru scripts/dispersi_uji_pola.py (data/dispersi/uji_pola_<polutan>_*.json)."""
    berkas = sorted(parameter.DATA_DIR.glob(f"uji_pola_{polutan}_*.json"), key=lambda p: p.stat().st_mtime)
    if not berkas:
        return None
    try:
        u = json.loads(berkas[-1].read_text(encoding="utf-8"))
        v = u["varian"]["bobot Katestone"]
    except (OSError, ValueError, KeyError):
        return None
    angka = lambda x: f"{x:+.1f}".replace(".", ",")
    terbukti = v["ci95"][0] > 0
    return (f"Uji terhadap data stasiun {u['periode']['mulai']}–{u['periode']['selesai']}: saat stasiun berada di area "
            f"pola paling pekat, kadar di atas latar dan anomali regional berbeda {angka(v['selisih_atas_bawah'])} µg/m³ "
            f"(CI95 {angka(v['ci95'][0])} s.d. {angka(v['ci95'][1])}); "
            + ("arah sebaran didukung data." if terbukti else "arah sebaran BELUM terbukti cocok dengan pengukuran."))


def _peringatan_pola(hasil: dict | None, par: dict, polutan: str) -> list[str]:
    a = par["cuaca_acuan_pola"]
    w = ["Peta POLA SEBARAN RELATIF, bukan kadar. Bobot tiap jenis sumber mengikuti pembagian emisi tipikal "
         "tambang batubara terbuka (inventaris NSW, Katestone 2011: jalan angkut terbesar), lalu dibagi menurut "
         "luas permukaan aktif. Hasil inversi tidak dipakai.",
         f"Nilai 1 = kadar puncak pola pada cuaca acuan (stabilitas netral, angin {a['u10']:g} m/s); di atas 1 = "
         "penyebaran lebih buruk daripada acuan. Bisa dibandingkan antarjam dan antarhari, tetapi tidak dengan baku mutu.",
         "Hanya sumber dalam radius 5 km dari stasiun AQMS yang dipetakan."]
    uji = ringkasan_uji_pola(polutan)
    if uji:
        w.append(uji)
    if hasil:
        n_layak = [pol for pol, hp in hasil.get("polutan", {}).items() if (hp.get("kelayakan_lapor") or {}).get("layak")]
        if not n_layak:
            w.append("Peta kadar (µg/m³) belum tersedia: model inversi belum lolos uji daya jelas.")
    w.append("Parameter tinggi pelepasan dan partikel masih asumsi (lihat 'asumsi').")
    return w


def _peringatan(hasil: dict, polutan: str, q_pakai: dict, sertakan: str) -> list[str]:
    hp = hasil["polutan"].get(polutan) or {}
    n_total = len(hp.get("emisi", []))
    n_id = sum(1 for e in hp.get("emisi", []) if e.get("status") == "teridentifikasi")
    w = [f"{n_id} dari {n_total} kelompok sumber teridentifikasi pada inversi {hasil['periode']['mulai']}"
         f"–{hasil['periode']['selesai']}."]
    kl = hp.get("kelayakan_lapor") or {}
    if not kl.get("layak"):
        w.append("Model belum lolos uji daya jelas (plume tidak mengalahkan model tanpa plume): "
                 + "; ".join(kl.get("alasan", [])) + ".")
    if sertakan == "semua" and (not kl.get("layak") or any(v["status"] != "teridentifikasi" for v in q_pakai.values())):
        w.append("Peta memuat laju emisi yang TIDAK teridentifikasi; hanya untuk ilustrasi, bukan untuk dilaporkan.")
    if not q_pakai:
        w.append("Tidak ada kelompok sumber yang bisa dipetakan; peta kosong.")
    w.append("Peta adalah kenaikan kadar akibat sumber tambang yang dimodelkan, tanpa latar dan anomali regional.")
    w.append("Parameter tinggi pelepasan dan partikel masih asumsi (lihat 'asumsi').")
    return w


# ── Estimasi terkalibrasi (AP-42) ────────────────────────────────────────────
# Kelas ukuran yang diangkut terpisah, sama dengan scripts/dispersi_uji_emisi.py: TSP = <2,5 µm +
# 2,5–10 µm + 10–30 µm, masing-masing dengan diameter wakil kelas itu.
KELAS_UKURAN = {"pm25": ["pm25"], "pm10": ["pm25", "pm10"], "tsp": ["pm25", "pm10", "tsp"]}
BERKAS_AKTIVITAS = "aktivitas_bulanan.csv"


def skala_estimasi(par: dict, polutan: str) -> float | None:
    """Faktor kalibrasi AP-42 → AQMS; None bila polutan belum punya kalibrasi yang sah (α ≤ 0)."""
    a = ((par.get("kalibrasi_ap42") or {}).get("skala") or {}).get(polutan)
    return float(a) if a and a > 0 else None


def _berkas_aktivitas():
    return parameter.DATA_DIR / BERKAS_AKTIVITAS


def _sidik_aktivitas() -> str | None:
    try:
        return f"{_berkas_aktivitas().stat().st_mtime_ns}"
    except OSError:
        return None


def par_estimasi(par: dict) -> dict:
    """Parameter peta estimasi: sel kasar peta dan batas kelas stabilitas yang dipakai saat kalibrasi."""
    p = copy.deepcopy(par)
    p["spasi_jalan_m"] = par["ukuran_sel_peta_m"]
    p["kelas_paling_stabil"] = par["kalibrasi_ap42"]["kelas_paling_stabil"]
    return p


def hujan_segmen_prakiraan(cuaca: dict[str, dict[int, dict]], stasiun: list[dict]) -> dict[int, dict[int, float]]:
    """{segmen: {jam: hujan mm}} dari prakiraan cuaca stasiun (terbesar antarstasiun segmen itu)."""
    out: dict[int, dict[int, float]] = {}
    for s in stasiun:
        for j, m in (cuaca.get(s["uid"]) or {}).items():
            d = out.setdefault(s["segmen"], {})
            d[j] = max(d.get(j, 0.0), float(m.get("hujan", 0.0)))
    return out


def medan_estimasi_jam(ks: list, akt: dict, total: dict, jam: int, met_j: dict[str, dict], basah: dict[str, bool],
                       polutan: str, stasiun: list[dict], proj: sumber.Proyeksi, par: dict, ge: np.ndarray,
                       gn: np.ndarray, per_kelompok: dict) -> tuple[np.ndarray, dict]:
    """Medan kenaikan kadar (sebelum skala kalibrasi) satu jam, dijumlah atas kelas ukuran.

    Q tiap kelas = Q AP-42 kumulatif kelas itu dikurangi kelas di bawahnya (massa kelas itu saja).
    Medan tiap kelompok dijumlahkan ke per_kelompok. Hasil: (medan, laju per site per jenis untuk polutan).
    """
    kel = [x.kelompok for x in ks]
    u10 = float(np.mean([m["u10"] for m in met_j.values()]))
    total_medan = np.zeros(len(ge))
    q_bawah, laju = None, {}
    for kelas in KELAS_UKURAN[polutan]:
        Q, laju = emisi_ap42.q_kelompok(ks, akt, total, jam, u10, kelas, par, basah=basah)
        Q = np.asarray(Q)
        q_kelas = Q if q_bawah is None else np.maximum(Q - q_bawah, 0.0)
        q_bawah = Q
        q_pakai = {k.kunci: {"q": float(q)} for k, q in zip(kel, q_kelas) if q > 0}
        if q_pakai:
            medan, _ = hitung_medan(kel, q_pakai, met_j, stasiun, proj, par, par["polutan"][kelas]["diameter_um"],
                                    ge, gn, per_kelompok=per_kelompok)
            total_medan += medan
    return total_medan, laju


def _ringkas_laju(laju: dict, skala: float) -> dict:
    """Laju emisi per site per jenis (g/s, AP-42 mentah dan setelah kalibrasi) untuk keluaran."""
    out = {}
    for site, l in laju.items():
        if l is None:
            out[site] = None
            continue
        out[site] = {"ap42_g_s": {j: round(v, 2) for j, v in l.items()},
                     "terkalibrasi_g_s": {j: round(v * skala, 3) for j, v in l.items()}}
    return out


def _peringatan_estimasi(par: dict, polutan: str, bulan: dict) -> list[str]:
    k = par["kalibrasi_ap42"]
    a = skala_estimasi(par, polutan)
    angka = lambda x, d=2: f"{x:.{d}f}".replace(".", ",")
    w = [f"ESTIMASI kenaikan kadar {polutan.upper()} akibat kegiatan tambang (µg/m³), bukan kadar total: latar "
         "regional (debu di luar tambang, kebakaran, jalan umum) tidak termasuk. Laju emisi dihitung dari data "
         "produksi bulanan dengan faktor emisi US EPA AP-42, lalu dikalikan faktor kalibrasi "
         f"{angka(a, 3)} yang menyamakan beda kadar hilir–hulu model dengan pengukuran AQMS."]
    u = k.get("uji_tsp") if polutan == "tsp" else None
    if u and k.get("periode_uji"):
        w.append(f"Uji pada data terpisah {k['periode_uji'][0]} s.d. {k['periode_uji'][1]}: beda hilir–hulu "
                 f"terkalibrasi {angka(u['rasio_kontras'])} kali beda terukur; bias rata-rata kecil (FB "
                 f"{angka(u['fb'])}, FAC2 {angka(u['fac2'])}), tetapi sebaran per jam masih lebar (NMSE "
                 f"{angka(u['nmse'])}, batas 1,5). Angka per jam bersifat indikatif dan tidak untuk "
                 "dibandingkan langsung dengan baku mutu.")
    w.append(f"Kelas stabilitas dibatasi paling stabil {k['kelas_paling_stabil']}, sama dengan saat kalibrasi.")
    if bulan:
        w.append("Data aktivitas yang dipakai: " + "; ".join(f"{s} {b}" for s, b in sorted(bulan.items())) + ".")
    tanpa = [s for s, b in bulan.items() if b is None]
    if tanpa:
        w.append("Site tanpa data aktivitas (emisi dianggap nol): " + ", ".join(sorted(tanpa)) + ".")
    w.append("Jam hujan di segmen site menurut prakiraan dianggap permukaan basah (emisi nol).")
    w.append("Penyiraman, kadar lanau, dan berat truk masih asumsi (lihat 'asumsi').")
    return w


def kadar_terukur_terakhir(stasiun: list[dict], polutan: str, jam0: int, jam: int = 6) -> list[dict]:
    """Rata-rata kadar terukur AQMS `jam` jam terakhir per stasiun, sebagai konteks latar (bukan bagian
    medan). Gagal baca basis data → daftar kosong."""
    from app import db

    out = []
    for s in stasiun:
        try:
            d = db.get_hourly_pm(s["uid"], jam0 - jam * 3600, jam0 + 3600)
        except Exception as e:      # basis data tidak terjangkau: peta tetap dibuat
            logger.warning(f"[peta] kadar terukur {s['uid']} gagal: {e}")
            return []
        nilai = [v.get(polutan) for v in d.values() if v.get(polutan) is not None]
        if nilai:
            out.append({"uid": s["uid"], "nama": s.get("nama"), "lat": s["lat"], "lon": s["lon"],
                        "rata_ug_m3": round(float(np.mean(nilai)), 1), "jam_terukur": len(nilai),
                        "terakhir_unix": max(d)})
    return out


# ── Simpanan per jam ─────────────────────────────────────────────────────────
# Medan kadar mentah (sebelum ambang) dan cuaca prakiraan disimpan di memori untuk jam berjalan.
# Kunci memuat jam (UTC, dibulatkan) di posisi terakhir; kunci jam lain dibuang saat jam berganti.
# Hitung rata-rata 24 jam semua sumber ±47 dtk, jadi prahitung() mengisinya tiap jam.
_MEDAN: dict[tuple, dict] = {}
_CUACA: dict[tuple, dict] = {}
_KUNCI: dict[tuple, threading.Lock] = {}
_LATAR: dict[tuple, threading.Thread] = {}      # hitungan latar dari peta_atau_hitung_latar()
_KUNCI_INDUK = threading.Lock()
logger = logging.getLogger(__name__)


def _kunci_untuk(k: tuple) -> threading.Lock:
    with _KUNCI_INDUK:
        return _KUNCI.setdefault(k, threading.Lock())


def _buang_jam_lain(jam0: int) -> None:
    with _KUNCI_INDUK:
        for d in (_MEDAN, _CUACA, _KUNCI, _LATAR):
            for k in [k for k in d if k[-1] != jam0]:
                d.pop(k, None)


def _sidik_parameter(par: dict) -> str:
    return hashlib.sha1(json.dumps(par, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _cuaca_stasiun(stasiun: list[dict], perlu: set[str], jam0: int, pakai_simpanan: bool) -> dict[str, dict[int, dict]]:
    out, ambil = {}, []
    for s in stasiun:
        if s["uid"] not in perlu:
            continue
        k = (s["uid"], round(s["lat"], 4), round(s["lon"], 4), jam0)
        if pakai_simpanan and k in _CUACA:
            out[s["uid"]] = _CUACA[k]
        else:
            ambil.append((s, k))
    if ambil:
        with httpx.Client(timeout=30.0) as c:
            for s, k in ambil:
                out[s["uid"]] = meteo.ambil_prakiraan(s["lat"], s["lon"], c)
                if pakai_simpanan:
                    _CUACA[k] = out[s["uid"]]
    putar = float(parameter.muat_parameter().get("angin", {}).get("putar_era5_deg", 0.0) or 0.0)
    return {u: meteo.putar_arah(m, putar) for u, m in out.items()} if putar else out


_ACUAN: dict[tuple, float] = {}


def _acuan_pola(polutan: str, kel: list[Kelompok], q_pakai: dict[str, dict], stasiun: list[dict],
                proj: sumber.Proyeksi, par: dict, diam: float, ge: np.ndarray, gn: np.ndarray, langkah_m: float) -> float:
    """Puncak medan pola pada cuaca acuan (par["cuaca_acuan_pola"]), terbesar dari empat arah angin.
    Disimpan per polutan/langkah/parameter/kelompok; tidak bergantung jam."""
    kunci = (polutan, float(langkah_m), _sidik_parameter(par), tuple(sorted(q_pakai)), len(ge))
    if kunci not in _ACUAN:
        a = par["cuaca_acuan_pola"]
        terbesar = 0.0
        for arah in (0.0, 90.0, 180.0, 270.0):
            met = {"u10": a["u10"], "arah": arah, "awan": a["awan"], "radiasi": a["radiasi"], "siang": a["siang"],
                   "suhu_k": a["suhu_k"], "hujan": a["hujan"]}
            medan, _ = hitung_medan(kel, q_pakai, {s["uid"]: met for s in stasiun}, stasiun, proj, par, diam, ge, gn)
            terbesar = max(terbesar, float(medan.max()))
        _ACUAN[kunci] = terbesar
    return _ACUAN[kunci]


def _hitung_medan_bingkai(polutan: str, jam_ke_depan: list[int], sertakan: str, langkah_m: float, mode: str,
                          hasil: dict, fitur: list[dict], cuaca: dict | None, jam0: int, par: dict,
                          pakai_simpanan: bool) -> dict:
    """Bagian peta yang mahal: medan kadar per bingkai tanpa ambang."""
    from app.services.dispersi import jalankan

    proj = jalankan.PROYEKSI
    if sertakan == "estimasi":
        return _hitung_bingkai_estimasi(polutan, jam_ke_depan, langkah_m, mode, fitur, cuaca, jam0, par,
                                        pakai_simpanan)
    pola = sertakan == "pola"
    per_jam = sertakan in SERTAKAN_JAM
    indikatif = indikatif_jam(hasil, polutan, sertakan)
    if per_jam:
        par = copy.deepcopy(par)
        par["rumus"] = par["inversi_jam"]["rumus"]
        par["pakai_dem"] = bool(par["inversi_jam"].get("pakai_dem")) and (hasil or {}).get("topografi") is not None
    stasiun = hasil["stasiun"] if hasil else [{k: s[k] for k in ("uid", "nama", "lat", "lon", "segmen", "site")}
                                              for s in sumber.STASIUN]
    semua_kel = kelompok_peta(fitur, par, stasiun, proj)
    d_dem = dem.muat() if par.get("pakai_dem") else None
    if d_dem is not None:
        dem.pasang(semua_kel, [], proj, d_dem)
        if per_jam and par["inversi_jam"].get("openpit") and (hasil or {}).get("openpit") is not None:
            openpit.pasang(semua_kel, proj, d_dem)
            par["openpit"] = True
    q_pakai = (q_pola(semua_kel, par, polutan) if pola else pilih_q_jam(hasil, polutan, indikatif) if per_jam
               else pilih_q(hasil, polutan, sertakan))
    kel = [k for k in semua_kel if k.kunci in q_pakai]
    dasar = {
        "versi": "dispersi-v2", "label": "pola" if pola else ("inversi per jam (indikatif)" if indikatif else "inversi per jam") if per_jam
        else "indikatif", "indikatif": indikatif, "polutan": polutan,
        "satuan": "relatif terhadap cuaca acuan" if pola else "µg/m³", "mode": mode, "sertakan": sertakan,
        "inversi": ({"dibuat": hasil.get("dibuat"), "periode": hasil["periode"], "model_latar": hasil.get("model_latar")}
                    if hasil else None),
        "kelompok": [{"kelompok": k, **v} for k, v in q_pakai.items()],
        "peringatan": (_peringatan_pola(hasil, par, polutan) if pola else _peringatan_jam(hasil, polutan, q_pakai, indikatif)
                       if per_jam else _peringatan(hasil, polutan, q_pakai, sertakan)),
        "asumsi": (hasil or {}).get("asumsi") or parameter.ASUMSI,
    }
    if not kel:
        return {"dasar": dasar, "bingkai": []}

    diam = par["polutan"][polutan]["diameter_um"]
    psd = [tuple(x) for x in par["inversi_jam"]["psd"][polutan]] if per_jam else [(diam, 1.0)]
    if cuaca is None:
        perlu = {_stasiun_wakil(k, stasiun, proj)["uid"] for k in kel}
        cuaca = _cuaca_stasiun(stasiun, perlu, jam0, pakai_simpanan)
    ge, gn = grid_untuk(kel, langkah_m, par.get("tepi_peta_km", 12.0) * 1000.0)
    lat, lon = proj.ke_derajat(ge, gn)
    zg = d_dem.elevasi(lat, lon) if d_dem is not None else None

    bingkai = []
    if mode == "24_jam":
        jumlah, n, per_kel = np.zeros(len(ge)), 0, {}
        for j in range(jam0 - 23 * 3600, jam0 + 3600, 3600):
            met_j = {u: c[j] for u, c in cuaca.items() if j in c}
            if not met_j:
                continue
            nilai, _ = medan_psd(kel, q_pakai, met_j, stasiun, proj, par, psd, ge, gn, per_kelompok=per_kel, zg=zg)
            jumlah += nilai
            n += 1
        if n:
            # Puncak rata-rata 24 jam tiap kelompok (bukan puncak per jam), satu skala dengan peta
            puncak_all = {kk: float(np.max(v)) / n for kk, v in per_kel.items()}
            mulai = datetime.fromtimestamp(jam0 - 23 * 3600, WITA).strftime("%d/%m %H:%M")
            akhir = datetime.fromtimestamp(jam0 + 3600, WITA).strftime("%d/%m %H:%M")
            bingkai.append((f"Rata-rata 24 jam {mulai}–{akhir} WITA",
                            {"jam_terhitung": n, "puncak_per_kelompok": puncak_all}, jumlah / n))
    else:
        for h in jam_ke_depan:
            j = jam0 + int(h) * 3600
            met_j = {u: c[j] for u, c in cuaca.items() if j in c}
            if not met_j:
                continue
            nilai, puncak = medan_psd(kel, q_pakai, met_j, stasiun, proj, par, psd, ge, gn, zg=zg)
            tenang = any(m["u10"] < par["angin_tenang_m_s"] for m in met_j.values())
            waktu = datetime.fromtimestamp(j, WITA).strftime("%H:%M")
            bingkai.append((("Sekarang " if h == 0 else f"H+{h} ") + waktu + " WITA",
                            {"jam_ke": int(h), "unix": j, "angin_tenang": tenang,
                             "angin": {u: {"u10": round(m["u10"], 1), "arah": round(m["arah"])} for u, m in met_j.items()},
                             "puncak_per_kelompok": puncak}, nilai))
    skala, desimal = 1.0, 1
    if pola and bingkai:
        # Normalkan terhadap puncak pada cuaca acuan tetap (bukan maksimum rangkaian ini), supaya peta
        # antarjam dan antarhari bisa dibandingkan.
        acuan = _acuan_pola(polutan, kel, q_pakai, stasiun, proj, par, diam, ge, gn, langkah_m)
        skala, desimal = (1.0 / acuan if acuan > 0 else 1.0), 3
        a = par["cuaca_acuan_pola"]
        dasar["acuan"] = {**a, "kelas": fisika.kelas_stabilitas(a["u10"], a["radiasi"], a["awan"], a["siang"]),
                          "keterangan": "1 = kadar puncak pola pada cuaca acuan"}
    bingkai = [(lab, {**ex, "puncak_per_kelompok": {kk: round(v * skala, desimal)
                                                   for kk, v in ex["puncak_per_kelompok"].items()}},
                nil * skala) for lab, ex, nil in bingkai]
    return {"dasar": dasar, "lat": lat, "lon": lon, "bingkai": bingkai}


def _hitung_bingkai_estimasi(polutan: str, jam_ke_depan: list[int], langkah_m: float, mode: str,
                             fitur: list[dict], cuaca: dict | None, jam0: int, par: dict, pakai_simpanan: bool) -> dict:
    """Medan estimasi terkalibrasi per bingkai (µg/m³, tanpa ambang). Semua sumber di peta, tanpa batas radius."""
    from app.services.dispersi import jalankan

    skala = skala_estimasi(par, polutan)
    if skala is None:
        raise ValueError(f"Peta estimasi belum tersedia untuk {polutan}: belum ada faktor kalibrasi yang sah "
                         "(pakai sertakan='pola')")
    try:
        akt = emisi_ap42.muat_aktivitas(_berkas_aktivitas())
    except OSError:
        raise ValueError(f"Data aktivitas {BERKAS_AKTIVITAS} belum ada (jalankan scripts/dispersi_impor_aktivitas.py)")
    proj = jalankan.PROYEKSI
    p = par_estimasi(par)
    stasiun = [{k: s[k] for k in ("uid", "nama", "lat", "lon", "segmen", "site")} for s in sumber.STASIUN]
    ks = emisi_ap42.susun_kelompok_site(fitur, proj, p, p["ukuran_sel_peta_m"], stasiun)
    ks = [x for x in ks if x.site in akt]
    total = emisi_ap42.total_ukuran(ks)
    kel = [x.kelompok for x in ks]
    bulan_akt = {}
    for site in total:
        pb = emisi_ap42.pilih_bulan(akt.get(site, {}), emisi_ap42.bulan_dari_jam(jam0, p["utc_offset_jam"]))
        bulan_akt[site] = pb[0] if pb else None
    k = p["kalibrasi_ap42"]
    dasar = {
        "versi": "dispersi-v2", "label": "estimasi", "polutan": polutan, "satuan": "µg/m³", "mode": mode,
        "sertakan": "estimasi", "inversi": None,
        "kalibrasi": {"skala": skala, "kelas_paling_stabil": k["kelas_paling_stabil"],
                      "periode_latih": k.get("periode_latih"), "periode_uji": k.get("periode_uji"),
                      "uji": k.get("uji_tsp") if polutan == "tsp" else None},
        "aktivitas_bulan": bulan_akt,
        "kelompok": [{"kelompok": x.kelompok.kunci, "site": x.site, "jenis": x.kelompok.jenis,
                      "ukuran": round(x.ukuran, 2), "satuan_ukuran": "km" if x.kelompok.jenis == "jalan_angkut" else "ha"}
                     for x in ks],
        "peringatan": _peringatan_estimasi(p, polutan, bulan_akt),
        "asumsi": parameter.ASUMSI,
        "kadar_terukur": kadar_terukur_terakhir(stasiun, polutan, jam0) if pakai_simpanan else [],
    }
    if not kel:
        return {"dasar": dasar, "bingkai": []}
    if cuaca is None:
        perlu = {_stasiun_wakil(kk, stasiun, proj)["uid"] for kk in kel}
        cuaca = _cuaca_stasiun(stasiun, perlu, jam0, pakai_simpanan)
    basah_fn = emisi_ap42.site_basah(ks, hujan_segmen_prakiraan(cuaca, stasiun), p)
    ge, gn = grid_untuk(kel, langkah_m, p.get("tepi_peta_km", 12.0) * 1000.0)
    lat, lon = proj.ke_derajat(ge, gn)

    def puncak(per_kel: dict, bagi: float = 1.0) -> dict:
        return {kk: round(float(v.max()) * skala / bagi, 1) for kk, v in per_kel.items()}

    bingkai = []
    if mode == "24_jam":
        jumlah, n, per_kel, laju_jumlah = np.zeros(len(ge)), 0, {}, None
        for j in range(jam0 - 23 * 3600, jam0 + 3600, 3600):
            met_j = {u: c[j] for u, c in cuaca.items() if j in c}
            if not met_j:
                continue
            nilai, laju = medan_estimasi_jam(ks, akt, total, j, met_j, basah_fn(j), polutan, stasiun, proj, p,
                                             ge, gn, per_kel)
            jumlah += nilai
            n += 1
            laju_jumlah = laju if laju_jumlah is None else {
                s: (None if l is None else {jj: laju_jumlah[s][jj] + v for jj, v in l.items()}) for s, l in laju.items()}
        if n:
            mulai = datetime.fromtimestamp(jam0 - 23 * 3600, WITA).strftime("%d/%m %H:%M")
            akhir = datetime.fromtimestamp(jam0 + 3600, WITA).strftime("%d/%m %H:%M")
            laju_rata = {s: (None if l is None else {jj: v / n for jj, v in l.items()}) for s, l in laju_jumlah.items()}
            bingkai.append((f"Rata-rata 24 jam {mulai}–{akhir} WITA",
                            {"jam_terhitung": n, "puncak_per_kelompok": puncak(per_kel, n),
                             "laju_emisi": _ringkas_laju(laju_rata, skala)}, jumlah * skala / n))
    else:
        for h in jam_ke_depan:
            j = jam0 + int(h) * 3600
            met_j = {u: c[j] for u, c in cuaca.items() if j in c}
            if not met_j:
                continue
            basah = basah_fn(j)
            per_kel: dict = {}
            nilai, laju = medan_estimasi_jam(ks, akt, total, j, met_j, basah, polutan, stasiun, proj, p,
                                             ge, gn, per_kel)
            waktu = datetime.fromtimestamp(j, WITA).strftime("%H:%M")
            bingkai.append((("Sekarang " if h == 0 else f"H+{h} ") + waktu + " WITA",
                            {"jam_ke": int(h), "unix": j,
                             "angin_tenang": any(m["u10"] < p["angin_tenang_m_s"] for m in met_j.values()),
                             "angin": {u: {"u10": round(m["u10"], 1), "arah": round(m["arah"])} for u, m in met_j.items()},
                             "site_basah": sorted(s for s, b in basah.items() if b),
                             "puncak_per_kelompok": puncak(per_kel), "laju_emisi": _ringkas_laju(laju, skala)},
                            nilai * skala))
    return {"dasar": dasar, "lat": lat, "lon": lon, "bingkai": bingkai}


def _kunci_medan(polutan: str, mode: str, sertakan: str, langkah_m: float, jam_ke_depan: list[int],
                 hasil: dict | None, par: dict, jam0: int) -> tuple:
    """Kunci simpanan medan; jam (UTC) di posisi terakhir (lihat _buang_jam_lain)."""
    sumber_q = {"pola": None, "estimasi": _sidik_aktivitas()}.get(sertakan, (hasil or {}).get("dibuat"))
    return (polutan, mode, sertakan, float(langkah_m), tuple(jam_ke_depan) if mode == "prakiraan" else (),
            sumber_q, _sidik_parameter(par), jam0)


def peta_maks_24j(polutan: str, hasil: dict, sertakan: str = "inversi_jam") -> dict:
    """Peta rata-rata 24 jam tertinggi tersimpan di hasil inversi per jam. Hasil paksaan (tanpa lolos uji)
    hanya ditampilkan untuk sertakan="inversi_jam_indikatif", ditandai indikatif."""
    if polutan not in hasil["polutan"]:
        raise ValueError(f"Polutan {polutan} tidak ada di hasil inversi per jam")
    hp = hasil["polutan"][polutan]
    m = hp.get("maks_24j") or {}
    indikatif = indikatif_jam(hasil, polutan, sertakan)
    tampil = bool(m.get("dihitung")) and (not m.get("dipaksa_tanpa_uji") or indikatif)
    w = _peringatan_jam(hasil, polutan, pilih_q_jam(hasil, polutan, indikatif), indikatif)
    if tampil and indikatif:
        w.insert(1, f"Rata-rata 24 jam tertinggi INDIKATIF: {m['tanggal_wita']} (WITA), {m['jam_cuaca']} jam; "
                    f"{m['jam_q_diisi_wakil']} jam tanpa Q diisi Q wakil. Kenaikan akibat tambang saja, tanpa latar; "
                    "belum lolos uji, tidak untuk dibandingkan dengan baku mutu.")
    elif tampil:
        w.insert(0, f"Rata-rata 24 jam TERTINGGI selama periode inversi: {m['tanggal_wita']} (WITA), {m['jam_cuaca']} jam; "
                    f"{m['jam_q_diisi_wakil']} jam tanpa Q diisi Q wakil. Kenaikan akibat tambang saja, tanpa latar; "
                    f"baku mutu 24 jam {m['baku_mutu_ug_m3']} µg/m³ berlaku untuk kadar total.")
    elif m.get("dihitung"):
        w.insert(0, "Peta rata-rata 24 jam tertinggi hanya dihitung untuk pemeriksaan internal (belum lolos uji); "
                    "tidak ditampilkan.")
    else:
        w.insert(0, f"Peta rata-rata 24 jam tertinggi belum tersedia: {m.get('alasan', 'belum dihitung')}.")
    dasar = {"versi": "dispersi-v2", "label": "inversi per jam (indikatif)" if indikatif else "inversi per jam",
             "indikatif": indikatif, "polutan": polutan, "satuan": "µg/m³", "mode": "maks_24j", "sertakan": sertakan,
             "inversi": {"dibuat": hasil.get("dibuat"), "periode": hasil["periode"], "topografi": hasil.get("topografi")},
             "kelompok": [{"kelompok": k, **v} for k, v in pilih_q_jam(hasil, polutan, indikatif).items()],
             "peringatan": w, "asumsi": hasil.get("asumsi") or parameter.ASUMSI}
    if not tampil:
        return {**dasar, "frames": []}
    # Indikatif: tidak ada penilaian "melebihi baku mutu" dari model yang belum lolos uji
    return {**dasar, "baku_mutu_ug_m3": m["baku_mutu_ug_m3"],
            "melebihi_baku_mutu": None if indikatif else m["melebihi_baku_mutu"],
            "stasiun": m["stasiun"], "maks_harian": m["maks_harian_saring"],
            "frames": [{"label": f"Rata-rata 24 jam tertinggi {m['tanggal_wita']} WITA", "tanggal_wita": m["tanggal_wita"],
                        "jam_terhitung": m["jam_cuaca"], "maks": m["maks_ug_m3"],
                        "puncak_per_kelompok": m["puncak_per_kelompok"], "grid": m["grid"]}]}


def peta_prakiraan(polutan: str = "pm25", jam_ke_depan: list[int] | None = None, sertakan: str = "teridentifikasi",
                   langkah_m: float = 300.0, ambang_ug: float = 1.0, mode: str = "prakiraan",
                   hasil: dict | None = None, fitur: list[dict] | None = None,
                   cuaca: dict[str, dict[int, dict]] | None = None, sekarang: datetime | None = None) -> dict:
    """Peta per jam (mode "prakiraan") atau rata-rata 24 jam terakhir (mode "24_jam").

    Tanpa data suntikan (pemakaian API), medan kadar disimpan per jam; ambang diterapkan saat
    membentuk respons, jadi permintaan dengan ambang berbeda memakai hitungan yang sama.
    """
    from app.services.dispersi import jalankan

    par = parameter.muat_parameter()
    if sertakan == "semua":
        sertakan = "pola"        # pilihan lama: dulu memetakan Q tak teridentifikasi, kini pola relatif
    pola = sertakan == "pola"
    if mode == "maks_24j":
        if sertakan not in SERTAKAN_JAM:
            raise ValueError("mode maks_24j hanya untuk sertakan='inversi_jam' atau 'inversi_jam_indikatif'")
        hasil = hasil or inversi_jam.muat_hasil()
        if hasil is None:
            raise ValueError("Belum ada hasil inversi per jam (POST /dispersi/v2/inversi-jam)")
        return peta_maks_24j(polutan, hasil, sertakan)
    pakai_simpanan = hasil is None and fitur is None and cuaca is None and sekarang is None
    if sertakan in SERTAKAN_JAM:
        hasil = hasil or inversi_jam.muat_hasil()
        if hasil is None:
            raise ValueError("Belum ada hasil inversi per jam (jalankan scripts/dispersi_inversi_jam.py atau "
                             "POST /dispersi/v2/inversi-jam)")
    elif sertakan != "estimasi":
        hasil = hasil or jalankan.muat_hasil()
    if pola or sertakan == "estimasi":
        if polutan not in par["polutan"]:
            raise ValueError(f"Polutan {polutan} tidak dikenal")
        if sertakan == "estimasi" and skala_estimasi(par, polutan) is None:
            raise ValueError(f"Peta estimasi belum tersedia untuk {polutan}: belum ada faktor kalibrasi yang sah "
                             "(pakai sertakan='pola')")
    else:
        if hasil is None:
            raise ValueError("Belum ada hasil inversi (jalankan scripts/dispersi_inversi.py atau POST /dispersi/v2/inversi)")
        if polutan not in hasil["polutan"]:
            raise ValueError(f"Polutan {polutan} tidak ada di hasil inversi")
    jam_ke_depan = list(jam_ke_depan) if jam_ke_depan is not None else list(range(7))
    jam0 = int((sekarang or datetime.now(timezone.utc)).replace(minute=0, second=0, microsecond=0).timestamp())

    def hitung():
        f = fitur if fitur is not None else sumber.muat_geojson(parameter.DATA_DIR / "sumber.geojson")
        return _hitung_medan_bingkai(polutan, jam_ke_depan, sertakan, langkah_m, mode, hasil, f, cuaca, jam0, par,
                                     pakai_simpanan)

    if pakai_simpanan:
        _buang_jam_lain(jam0)
        kunci = _kunci_medan(polutan, mode, sertakan, langkah_m, jam_ke_depan, hasil, par, jam0)
        medan = _MEDAN.get(kunci)
        if medan is None:
            with _kunci_untuk(kunci):        # satu hitungan per kunci; peminta lain menunggu hasilnya
                medan = _MEDAN.get(kunci)
                if medan is None:
                    medan = hitung()
                    _MEDAN[kunci] = medan
    else:
        medan = hitung()

    # Peta pola memakai ambang relatif sendiri; ambang_ug (µg/m³) tidak bermakna untuk nilai 0–1.
    ambang = par.get("ambang_pola", 0.003) if pola else ambang_ug
    desimal = 3 if pola else 1
    frames = []
    for label, extra, nilai in medan["bingkai"]:
        m = nilai >= ambang
        frames.append({"label": label, **extra, "maks": round(float(nilai.max()), desimal),
                       "grid": [[round(float(a), 5), round(float(b), 5), round(float(v), desimal)]
                                for a, b, v in zip(medan["lat"][m], medan["lon"][m], nilai[m])]})
    keluar = {**medan["dasar"], "frames": frames}
    if pola:
        keluar["ambang_relatif"] = ambang
    return keluar


def _hitung_latar(*argumen) -> None:
    try:
        peta_prakiraan(*argumen)
    except Exception as e:      # dicatat; peminta berikutnya memicu ulang
        logger.warning(f"[peta] hitung latar {argumen[:2]}/{argumen[2]}/{argumen[5]} gagal: {e}")


def peta_atau_hitung_latar(polutan: str, jam_ke_depan: list[int] | None, sertakan: str, langkah_m: float,
                           ambang_ug: float, mode: str) -> dict | None:
    """Jalur API tanpa menunggu: peta bila medan jam berjalan sudah ada di simpanan; bila belum,
    hitungan dimulai di latar (satu per kunci) dan None dikembalikan (router menjawab 202).

    Rata-rata 24 jam semua sumber bisa ±60 dtk, lebih lama dari batas tunggu web; prahitung()
    tiap jam biasanya sudah mengisi simpanan sebelum ada yang meminta.
    """
    from app.services.dispersi import jalankan

    if sertakan == "semua":
        sertakan = "pola"
    if mode == "maks_24j":                       # tersimpan di hasil inversi; tidak dihitung saat diminta
        return peta_prakiraan(polutan, jam_ke_depan, sertakan, langkah_m, ambang_ug, mode)
    par = parameter.muat_parameter()
    jam_ke_depan = list(jam_ke_depan) if jam_ke_depan is not None else list(range(7))
    if sertakan == "estimasi" and skala_estimasi(par, polutan) is None:
        raise ValueError(f"Peta estimasi belum tersedia untuk {polutan}: belum ada faktor kalibrasi yang sah "
                         "(pakai sertakan='pola')")
    hasil = (None if sertakan in ("pola", "estimasi") else inversi_jam.muat_hasil() if sertakan in SERTAKAN_JAM
             else jalankan.muat_hasil())
    jam0 = int(datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0).timestamp())
    kunci = _kunci_medan(polutan, mode, sertakan, langkah_m, jam_ke_depan, hasil, par, jam0)
    if kunci in _MEDAN:
        return peta_prakiraan(polutan, jam_ke_depan, sertakan, langkah_m, ambang_ug, mode)
    with _KUNCI_INDUK:
        t = _LATAR.get(kunci)
        if t is None or not t.is_alive():
            t = threading.Thread(target=_hitung_latar, daemon=True,
                                 args=(polutan, jam_ke_depan, sertakan, langkah_m, ambang_ug, mode))
            _LATAR[kunci] = t
            t.start()
    return None


# Kombinasi yang diminta web (bc-enviro-web: jam 0–6, grid 300 m)
PRAHITUNG_MODE = ("prakiraan", "24_jam")
PRAHITUNG_SERTAKAN = ("teridentifikasi", "pola", "estimasi", "inversi_jam", "inversi_jam_indikatif")


def prahitung(langkah_m: float = 300.0) -> int:
    """Isi simpanan jam berjalan. Peta kadar untuk polutan hasil inversi; peta pola untuk semua polutan
    (tidak butuh hasil inversi); peta estimasi untuk polutan yang punya faktor kalibrasi AP-42.
    Hasil: jumlah kombinasi."""
    from app.services.dispersi import jalankan

    hasil = jalankan.muat_hasil()
    par = parameter.muat_parameter()
    tugas = [(pol, "pola") for pol in par["polutan"]]
    tugas += [(pol, "estimasi") for pol in par["polutan"] if skala_estimasi(par, pol) is not None]
    hasil_jam = inversi_jam.muat_hasil()
    if hasil_jam is not None:
        tugas += [(pol, s) for pol, hp in hasil_jam["polutan"].items() if hp.get("emisi")
                  for s in ("inversi_jam", "inversi_jam_indikatif")]
    if hasil is not None:
        tugas += [(pol, "teridentifikasi") for pol, hp in hasil["polutan"].items() if hp.get("emisi")]
    n = 0
    for pol, sertakan in tugas:
        for mode in PRAHITUNG_MODE:
            try:
                peta_prakiraan(pol, list(range(7)), sertakan, langkah_m, 1.0, mode)
                n += 1
            except Exception as e:      # satu kombinasi gagal (mis. cuaca) tidak menghentikan lainnya
                logger.warning(f"[peta] prahitung {pol}/{mode}/{sertakan} gagal: {e}")
    return n
