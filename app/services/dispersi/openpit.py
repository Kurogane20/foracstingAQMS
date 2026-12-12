"""Algoritme open pit (US EPA ISC3/AERMOD OPENPIT) untuk sumber di dalam pit.

Rujukan: ISC3 User's Guide Vol. II §1.2.4 (pers. 1-68 s.d. 1-78) dan kode AERMOD (pitarea.f: ESCAPE,
ADJEMI, AMFRAC, LWIND, PDEPTH, PTFRAC, PITEFF). Per jam dan per kelas ukuran partikel:

  ε_i  = 1 / (1 + v_g,i / (α·U10)),  α = 0,029 (Thompson 1994)      — fraksi yang lolos dari pit
  R    = L·(1 − θ/90) + W·θ/90                                       — panjang searah angin
  Dr   = (d_e − H) / R                                               — kedalaman relatif
  Ae   = 0,08 bila Dr ≥ 0,2, selain itu √(1 − 1,7·Dr^(1/3))          — porsi bukaan pit yang melepas emisi
  emisi lolos keluar dari bagian HULU bukaan pit seluas Ae, di bibir pit, dengan σz0 = d_e / 4,3.

θ = sudut arah angin terhadap sumbu panjang pit (0–90°), d_e = kedalaman efektif (volume di bawah bibir /
luas), H = tinggi pelepasan dari dasar pit. Reseptor di dalam pit tidak dihitung (kadar 0), sama dengan AERMOD.

Penyesuaian untuk pit tidak beraturan dari peta klien:
  - L, W, dan arah sumbu panjang dari momen kedua sebaran elemen pit, diskalakan sehingga L·W = luas pit;
  - "bagian hulu seluas Ae" = elemen pit dengan koordinat searah angin terkecil sampai bobotnya Ae dari
    total (AERMOD: persegi panjang dari sudut hulu; pada θ = 0° atau 90° keduanya sama);
  - bibir pit = median elevasi DEM sepanjang batas poligon; d_e = rata-rata (bibir − elevasi elemen) ≥ 0.
Butuh DEM (dem.py) yang memuat dasar pit, misalnya dengan kontur survei klien.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.services.dispersi import dem, fisika

ALPHA = 0.029


@dataclass
class Pit:
    idx: np.ndarray         # indeks elemen kelompok milik pit ini
    sudut_deg: float        # arah sumbu panjang dari utara (0–180)
    L: float
    W: float
    bibir_m: float
    dalam_efektif_m: float
    cincin: np.ndarray      # batas luar (m), untuk menolak reseptor di dalam pit


def _titik_batas(cincin: np.ndarray, spasi: float = 20.0) -> np.ndarray:
    out = []
    for a, b in zip(cincin[:-1], cincin[1:]):
        n = max(1, int(np.hypot(*(b - a)) // spasi))
        t = np.arange(n) / n
        out.append(a[None, :] + t[:, None] * (b - a)[None, :])
    return np.vstack(out) if out else cincin


def bangun_pit(e: np.ndarray, n: np.ndarray, w: np.ndarray, z: np.ndarray, cincin: list[np.ndarray],
               d_dem: dem.Dem, proj) -> Pit | None:
    """Geometri satu pit dari elemennya (e, n, bobot w, elevasi z) dan cincin batas (m)."""
    from app.services.dispersi.sumber import _luas

    cincin = [c for c in cincin if c is not None]
    if len(e) < 2 or not cincin or not np.isfinite(z).any():
        return None
    luas = float(sum(abs(_luas(c)) for c in cincin))        # bobot elemen dinormalkan, bukan luas
    ce, cn = np.average(e, weights=w), np.average(n, weights=w)
    C = np.cov(np.vstack([e - ce, n - cn]), aweights=w)
    nilai, vektor = np.linalg.eigh(C)
    v = vektor[:, 1]                                  # sumbu panjang
    sudut = float(np.degrees(np.arctan2(v[0], v[1])) % 180.0)
    u = np.array([v[1], -v[0]])
    pa, pb = (e - ce) * v[0] + (n - cn) * v[1], (e - ce) * u[0] + (n - cn) * u[1]
    Lx, Wx = max(np.ptp(pa), 1.0), max(np.ptp(pb), 1.0)
    s = np.sqrt(luas / (Lx * Wx))
    L, W = Lx * s, Wx * s
    if W > L:
        L, W, sudut = W, L, (sudut + 90.0) % 180.0
    batas = np.vstack([_titik_batas(c) for c in cincin if c is not None])
    lat, lon = proj.ke_derajat(batas[:, 0], batas[:, 1])
    zb = d_dem.elevasi(lat, lon)
    if not np.isfinite(zb).any():
        return None
    bibir = float(np.nanmedian(zb))
    dalam = np.clip(bibir - z, 0.0, None)
    d_e = float(np.average(np.nan_to_num(dalam), weights=w))
    return Pit(idx=np.array([], dtype=int), sudut_deg=sudut, L=float(L), W=float(W), bibir_m=bibir,
               dalam_efektif_m=d_e, cincin=np.vstack(cincin))


def pasang(kelompok: list, proj, d_dem: dem.Dem, min_dalam_m: float = 1.0) -> dict:
    """Isi k.pit untuk kelompok jenis pit yang elemennya berelevasi (dem.pasang lebih dulu)."""
    ringkas = {}
    for k in kelompok:
        if k.jenis != "pit" or k.z is None or k.id_fitur is None or k.cincin is None:
            continue
        daftar = []
        for f in np.unique(k.id_fitur):
            idx = np.where(k.id_fitur == f)[0]
            c = k.cincin[f]
            pit = bangun_pit(k.timur[idx], k.utara[idx], k.bobot[idx], k.z[idx], c, d_dem, proj) if c else None
            if pit is None or pit.dalam_efektif_m < min_dalam_m:
                continue
            pit.idx = idx
            daftar.append(pit)
            ringkas[k.fitur[f]] = {"kelompok": k.kunci, "dalam_efektif_m": round(pit.dalam_efektif_m, 1),
                                   "bibir_m": round(pit.bibir_m, 1), "L_m": round(pit.L), "W_m": round(pit.W)}
        k.pit = daftar or None
    return ringkas


def fraksi_lolos(vs: float, u10: float) -> float:
    return 1.0 / (1.0 + vs / (ALPHA * max(u10, 0.01)))


def fraksi_area(pit: Pit, arah_dari_deg: float, tinggi_lepas_m: float) -> float:
    """Ae dari kedalaman relatif (PTFRAC) dengan panjang searah angin (LWIND)."""
    teta = abs(((arah_dari_deg - pit.sudut_deg) + 90.0) % 180.0 - 90.0)       # 0–90°
    R = pit.L * (1.0 - teta / 90.0) + pit.W * (teta / 90.0)
    dr = (pit.dalam_efektif_m - tinggi_lepas_m) / max(R, 1.0)
    if dr >= 0.2:
        return 0.08
    return float(np.sqrt(max(1.0 - 1.7 * max(dr, 0.0) ** (1.0 / 3.0), 0.0))) or 0.08


def elemen_efektif(k, pit: Pit, arah_dari_deg: float, tinggi_lepas_m: float):
    """(indeks elemen hulu, bobot baru) — seluruh emisi pit keluar dari bagian hulu seluas Ae."""
    ae = fraksi_area(pit, arah_dari_deg, tinggi_lepas_m)
    th = np.radians(arah_dari_deg + 180.0)                                    # arah angin bertiup
    s = k.timur[pit.idx] * np.sin(th) + k.utara[pit.idx] * np.cos(th)          # koordinat searah angin
    urut = np.argsort(s)
    w = k.bobot[pit.idx][urut]
    kum = np.cumsum(w) / w.sum()
    n = int(np.searchsorted(kum, ae) + 1)
    pilih = pit.idx[urut[:n]]
    wb = k.bobot[pilih] / k.bobot[pilih].sum() * k.bobot[pit.idx].sum()
    return pilih, wb, ae


def di_dalam_pit(k, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Titik reseptor yang berada di dalam salah satu pit kelompok k."""
    from app.services.dispersi.sumber import _di_dalam

    m = np.zeros(px.shape, dtype=bool)
    for f in {int(k.id_fitur[p.idx[0]]) for p in (k.pit or [])}:
        for c in (k.cincin[f] or []):
            m |= _di_dalam(px, py, c)
    return m


def kontribusi(k, px: np.ndarray, py: np.ndarray, zr, met: dict, diameter_um: float, par: dict,
               rumus: str) -> np.ndarray:
    """Kadar (µg/m³ per 1 g/s kelompok) di titik (px, py) dari semua pit kelompok k pada satu jam.

    Elemen kelompok yang bukan bagian pit tidak dihitung di sini (pemanggil menghitungnya seperti biasa).
    zr = elevasi reseptor (skalar/array) atau None (medan datar)."""
    out = np.zeros(len(px))
    kelas = met["kelas"]
    h0 = float(par["jenis"]["pit"]["tinggi_pelepasan_m"])
    vs = fisika.kecepatan_jatuh(diameter_um, par["jenis"]["pit"]["densitas_kg_m3"], met["suhu_k"])
    vd = max(vs, par["vd_min_m_s"])
    eps = fraksi_lolos(vs, met["u10"])
    u = fisika.angin_di_ketinggian(met["u10"], max(h0, 1.0), kelas, par["eksponen_angin"], par["angin_min_m_s"])
    for pit in k.pit or []:
        pilih, wb, _ = elemen_efektif(k, pit, met["arah"], h0)
        x, y = fisika.ke_koordinat_plume(px[:, None] - k.timur[None, pilih], py[:, None] - k.utara[None, pilih], met["arah"])
        h = np.zeros((1, len(pilih)))                                          # dilepas di bibir pit
        if zr is not None:
            h = dem.tinggi_efektif(h, np.full((1, len(pilih)), pit.bibir_m), np.asarray(zr, dtype=float).reshape(-1, 1)
                                   if np.ndim(zr) else zr)
        sz0 = np.full((1, len(pilih)), pit.dalam_efektif_m / 4.3)
        c = fisika.konsentrasi_per_q(x, y, par["tinggi_sensor_m"], h, u, kelas, vs, vd,
                                     k.sy0[None, pilih], sz0, rumus=rumus)
        out += eps * (c * wb[None, :]).sum(axis=1)
    return out
