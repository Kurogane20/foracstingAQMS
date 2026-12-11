"""Laju emisi debu dari data aktivitas tambang dengan faktor emisi US EPA AP-42.

Ini jalur "dari bawah": Q dihitung dari produksi, jarak angkut, dan luas area terbuka, bukan
ditebak dari data sensor seperti inversi. Angka dan dasarnya ada di parameter.BAWAAN["faktor_emisi"].

Per site dan per bulan (produksi butir 5.3 dibagi rata ke semua jam bulan itu):
- jalan_angkut: angkutan batubara. Jarak tempuh = rit × 2 × jarak angkut batubara.
- pit, disposal: angkutan OB (dibagi menurut porsi_jalan_ob), tumpahan OB, muat batubara,
  erosi angin.
- cpp_stockpile: tumpahan dan penanganan batubara, erosi angin.
Emisi jalan dikurangi efisiensi penyiraman. Tumpahan bergantung kecepatan angin jam itu. Jam hujan,
angin tenang, dan peledakan sudah dibuang di inversi.susun_sistem, jadi tidak ditangani di sini.

Dalam satu site, emisi satu jenis sumber dibagi rata per luas (area) atau per panjang (jalan),
sama seperti bobot elemen di sumber.susun_kelompok, sehingga Q kelompok = intensitas × ukuran kelompok.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from app.services.dispersi import sumber

G_PER_LB = 453.59237
KM_PER_MIL = 1.609344
SHORT_TON_PER_T = 1.10231
DETIK_PER_TAHUN = 365.25 * 86400.0


def ef_jalan_g_per_km(polutan: str, kadar_lanau: float, berat_rata_t: float, fe: dict) -> float:
    """AP-42 §13.2.2 pers. 1a untuk jalan tanah industri, dalam gram per km tempuh kendaraan."""
    w = berat_rata_t * SHORT_TON_PER_T
    lb_vmt = (fe["jalan_k_lb_vmt"][polutan] * (kadar_lanau / 12.0) ** fe["jalan_a"][polutan]
              * (w / 3.0) ** fe["jalan_b"])
    return lb_vmt * G_PER_LB / KM_PER_MIL


def ef_tumpah_g_per_t(polutan: str, u_m_s: float, kadar_air: float, fe: dict) -> float:
    """AP-42 §13.2.4 pers. 1 (gram per ton). U dijepit ke rentang berlaku persamaan (0,6–6,7 m/s).

    M dijepit ke 0,25–4,8% bila fe["jepit_kadar_air"]; bila tidak, persamaan diekstrapolasi ke
    kadar air yang lebih tinggi (di luar rentang uji AP-42, dicatat sebagai asumsi).
    """
    u = min(max(u_m_s, 0.6), 6.7)
    m = min(max(kadar_air, 0.25), 4.8) if fe.get("jepit_kadar_air", True) else max(kadar_air, 0.25)
    return fe["tumpah_k"][polutan] * 0.0016 * (u / 2.2) ** 1.3 / (m / 2.0) ** 1.4 * 1000.0


def berat_rata(truk: dict) -> float:
    """Berat rata-rata truk berangkat bermuatan dan pulang kosong (ton)."""
    return truk["berat_kosong_t"] + truk["muatan_t"] / 2.0


def muat_aktivitas(path: str | Path) -> dict[str, dict[str, dict]]:
    """{site: {'YYYY-MM': {ob_bcm, batubara_t, jarak_ob_km, jarak_batubara_km}}} dari CSV impor."""
    out: dict[str, dict[str, dict]] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out.setdefault(r["site"], {})[r["bulan"]] = {
                k: float(r[k]) if r[k] not in ("", None) else 0.0
                for k in ("ob_bcm", "batubara_t", "jarak_ob_km", "jarak_batubara_km")}
    return out


def bulan_dari_jam(jam_unix: int, utc_offset_jam: int) -> str:
    t = datetime.fromtimestamp(jam_unix + utc_offset_jam * 3600, tz=timezone.utc)
    return f"{t.year}-{t.month:02d}"


def _jam_dalam_bulan(bulan: str) -> float:
    th, bl = (int(x) for x in bulan.split("-"))
    awal = datetime(th, bl, 1, tzinfo=timezone.utc)
    akhir = datetime(th + (bl == 12), bl % 12 + 1, 1, tzinfo=timezone.utc)
    return (akhir - awal).total_seconds() / 3600.0


def pilih_bulan(akt_site: dict[str, dict], bulan: str) -> tuple[str, dict] | None:
    """Data bulan itu; bila tidak ada, bulan terdekat sebelumnya (mis. awal November → Oktober)."""
    if bulan in akt_site:
        return bulan, akt_site[bulan]
    lalu = [b for b in akt_site if b < bulan]
    return (max(lalu), akt_site[max(lalu)]) if lalu else None


def laju_site(akt: dict, bulan: str, polutan: str, u10: float, luas_ha: dict[str, float], fe: dict,
              basah: bool = False) -> dict[str, float]:
    """Laju emisi (g/s) per jenis sumber satu site pada satu jam.

    akt: aktivitas site bulan itu. luas_ha: luas area terbuka site per jenis (untuk erosi angin).
    basah: permukaan masih basah oleh hujan → debu jalan, tumpahan, dan erosi angin dianggap nol.
    """
    if basah:
        return {j: 0.0 for j in ("pit", "jalan_angkut", "cpp_stockpile", "disposal")}
    jam = _jam_dalam_bulan(bulan)
    ob_t_jam = akt["ob_bcm"] * fe["densitas_ob_t_per_bcm"] / jam
    bb_t_jam = akt["batubara_t"] / jam
    bebas_siram = 1.0 - fe["efisiensi_penyiraman"]
    s = fe["kadar_lanau_jalan_persen"]
    q = {j: 0.0 for j in ("pit", "jalan_angkut", "cpp_stockpile", "disposal")}

    # Angkutan batubara di jalan angkut
    tb = fe["truk_batubara"]
    km_jam = bb_t_jam / tb["muatan_t"] * 2.0 * akt["jarak_batubara_km"]
    q["jalan_angkut"] += km_jam * ef_jalan_g_per_km(polutan, s, berat_rata(tb), fe) * bebas_siram / 3600.0
    # Angkutan OB pit → disposal
    to = fe["truk_ob"]
    km_jam = ob_t_jam / to["muatan_t"] * 2.0 * akt["jarak_ob_km"]
    q_ob = km_jam * ef_jalan_g_per_km(polutan, s, berat_rata(to), fe) * bebas_siram / 3600.0
    for j, porsi in fe["porsi_jalan_ob"].items():
        q[j] += q_ob * porsi
    # Tumpahan
    e_ob = ef_tumpah_g_per_t(polutan, u10, fe["kadar_air_persen"]["ob"], fe)
    e_bb = ef_tumpah_g_per_t(polutan, u10, fe["kadar_air_persen"]["batubara"], fe)
    for j, n in fe["tumpah_ob"].items():
        q[j] += n * ob_t_jam * e_ob / 3600.0
    for j, n in fe["tumpah_batubara"].items():
        q[j] += n * bb_t_jam * e_bb / 3600.0
    # Erosi angin lahan terbuka
    laju_ha = fe["erosi_angin_t_ha_tahun"] * 1e6 * fe["fraksi_ukuran_erosi"][polutan] / DETIK_PER_TAHUN
    for j in fe["erosi_angin_jenis"]:
        q[j] += luas_ha.get(j, 0.0) * laju_ha
    return q


@dataclass
class KelompokSite:
    kelompok: sumber.Kelompok
    site: str
    ukuran: float           # ha (area) atau km (jalan)
    segmen: int = 0         # segmen stasiun terdekat (untuk hujan ARG per segmen)


def ukuran_kelompok(k: sumber.Kelompok, sel_m: float) -> float:
    """Ukuran yang sama dengan dasar bobot elemen: km untuk jalan, ha untuk area (crusher = satu sel)."""
    if k.jenis == "jalan_angkut":
        return k.panjang_km
    return k.luas_ha + k.titik * sel_m * sel_m / 1e4


def susun_kelompok_site(fitur: list[dict], proj: sumber.Proyeksi, par: dict, sel_m: float,
                        stasiun: list[dict]) -> list[KelompokSite]:
    """Kelompok sumber per site × segmen × jenis, untuk semua fitur (tanpa batas radius).

    Dipisah per site karena intensitas emisi (per ha atau per km) berbeda antarsite.
    """
    hasil = []
    for site in sorted({f["properties"]["site"] for f in fitur}):
        sub = [f for f in fitur if f["properties"]["site"] == site]
        for k in sumber.susun_kelompok(sub, proj, par, sel_m, stasiun=stasiun, semua=True):
            segmen = int(k.kunci.split(":")[0].removeprefix("segmen"))
            k.kunci = f"{site}:{k.kunci}"
            hasil.append(KelompokSite(k, site, ukuran_kelompok(k, sel_m), segmen))
    return hasil


def total_ukuran(ks: list[KelompokSite]) -> dict[str, dict[str, float]]:
    """{site: {jenis: ukuran total}}."""
    out: dict[str, dict[str, float]] = {}
    for x in ks:
        d = out.setdefault(x.site, {})
        d[x.kelompok.jenis] = d.get(x.kelompok.jenis, 0.0) + x.ukuran
    return out


def site_basah(ks: list[KelompokSite], hujan_segmen: dict[int, dict[int, float]], par: dict):
    """Fungsi jam → {site: basah?}. Site basah bila hujan ARG ≥ ambang di salah satu segmennya
    pada jam itu atau dalam `jam_basah_setelah_hujan` jam sebelumnya. Tanpa data hujan = kering."""
    fe = par["faktor_emisi"]
    n, ambang = int(fe.get("jam_basah_setelah_hujan", 0)), fe.get("ambang_hujan_basah_mm", 0.254)
    seg_site: dict[str, set] = {}
    for x in ks:
        seg_site.setdefault(x.site, set()).add(x.segmen)
    hujan_jam = {s: {j for j, mm in hujan_segmen.get(s, {}).items() if mm >= ambang}
                 for segs in seg_site.values() for s in segs}

    def cek(jam_unix: int) -> dict[str, bool]:
        jendela = {jam_unix - 3600 * i for i in range(n + 1)}
        return {site: any(jendela & hujan_jam.get(s, set()) for s in segs) for site, segs in seg_site.items()}
    return cek


def q_kelompok(ks: list[KelompokSite], akt: dict, total: dict, jam_unix: int, u10: float, polutan: str,
               par: dict, basah: dict[str, bool] | None = None) -> tuple[list[float], dict]:
    """Q (g/s) tiap kelompok pada satu jam, serta laju per site per jenis.

    Site tanpa data aktivitas mendapat Q = 0 (dicatat di keluaran laju per site sebagai None).
    basah: {site: True} bila permukaan site masih basah oleh hujan (lihat site_basah).
    """
    fe = par["faktor_emisi"]
    bulan = bulan_dari_jam(jam_unix, par["utc_offset_jam"])
    laju: dict = {}
    for site, uk in total.items():
        pb = pilih_bulan(akt.get(site, {}), bulan)
        laju[site] = None if pb is None else laju_site(pb[1], pb[0], polutan, u10, uk, fe,
                                                        basah=bool(basah and basah.get(site)))
    q = []
    for x in ks:
        ls = laju[x.site]
        tot = total[x.site][x.kelompok.jenis]
        q.append(0.0 if ls is None or tot <= 0 else ls[x.kelompok.jenis] * x.ukuran / tot)
    return q, laju
