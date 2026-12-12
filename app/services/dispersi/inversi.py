"""Inversi laju emisi: C(i,t) = b_i + Σ_g a(i,g,t)·Q_g, dengan Q_g ≥ 0 dan b_i ≥ 0.

a(i,g,t) adalah kadar di stasiun i pada jam t bila kelompok sumber g melepas 1 g/s
(rata-rata tertimbang elemen kelompok), dihitung dengan rumus di `fisika`. Satu
sistem memuat semua stasiun dan semua kelompok, sehingga debu yang terbawa
melintasi segmen tetap terhitung. Latar b_i dihitung per stasiun supaya debu lokal
di sekitar stasiun (jalan kampung, pembakaran) tidak dianggap berasal dari tambang.

Model ini linear terhadap Q, sehingga hasilnya sama dengan siklus "ubah Q sampai
cocok" pada alur tenaga ahli, tetapi diperoleh langsung dengan kuadrat terkecil.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy.optimize import lsq_linear

from app.services.dispersi import dem, openpit, fisika, meteo
from app.services.dispersi.sumber import Kelompok, Proyeksi

logger = logging.getLogger(__name__)


@dataclass
class Sistem:
    """Matriks inversi untuk satu polutan."""
    polutan: str
    A: np.ndarray            # (baris, kelompok) µg/m³ per g/s
    c: np.ndarray            # kadar terukur (µg/m³)
    stasiun: np.ndarray      # indeks stasiun per baris
    jam: np.ndarray          # unix jam per baris
    uid: list[str]
    kelompok: list[str]
    alasan_ditolak: dict


def _kernel_stasiun(st: dict, kelompok: list[Kelompok], proj: Proyeksi, par: dict):
    """Geometri tetap elemen terhadap satu stasiun (elemen dalam jangkauan saja)."""
    se, sn = proj.ke_meter(st["lat"], st["lon"])
    jang = par["jangkauan_maks_km"] * 1000.0
    dE, dN, w, sy0, sz0, h, gi = [], [], [], [], [], [], []
    pit_g = []
    for g, k in enumerate(kelompok):
        de, dn = se - k.timur, sn - k.utara
        m = de * de + dn * dn <= jang * jang
        if par.get("openpit") and k.pit:                 # elemen pit dihitung openpit.kontribusi per jam
            idx = np.concatenate([p.idx for p in k.pit])
            if m[idx].any():
                pit_g.append(g)
            m[idx] = False
        if not np.any(m):
            continue
        dE.append(de[m]); dN.append(dn[m]); w.append(k.bobot[m])
        sy0.append(k.sy0[m]); sz0.append(k.sz0[m])
        if par.get("pakai_dem") and k.z is not None:     # tinggi plume mengikuti medan (dem.py)
            h.append(dem.tinggi_efektif(k.h[m], k.z[m], st.get("z_dem")))
        else:
            h.append(k.h[m])
        gi.append(np.full(int(m.sum()), g))
    if not dE and not pit_g:
        return None
    if not dE:
        geo = {k: np.zeros(0, dtype=int if k == "g" else float) for k in ("dE", "dN", "w", "sy0", "sz0", "h", "g")}
    else:
        geo = {k: np.concatenate(v) for k, v in dict(dE=dE, dN=dN, w=w, sy0=sy0, sz0=sz0, h=h, g=gi).items()}
    geo.update(pit_g=pit_g, se=float(se), sn=float(sn), z=st.get("z_dem") if par.get("pakai_dem") else None)
    return geo


def baris_kernel(geo: dict, met: dict, kelompok: list[Kelompok], diameter_um: float, par: dict) -> np.ndarray:
    """Vektor a (per kelompok) untuk satu stasiun dan satu jam cuaca."""
    G = len(kelompok)
    if geo is None:
        return np.zeros(G)
    kelas = met["kelas"]
    x, y = fisika.ke_koordinat_plume(geo["dE"], geo["dN"], met["arah"])
    vs_g = np.array([fisika.kecepatan_jatuh(diameter_um, par["jenis"][k.jenis]["densitas_kg_m3"], met["suhu_k"])
                     for k in kelompok])
    u_g = np.array([fisika.angin_di_ketinggian(met["u10"], float(k.h[0]), kelas, par["eksponen_angin"],
                                               par["angin_min_m_s"]) for k in kelompok])
    vs = vs_g[geo["g"]]
    vd = np.maximum(vs, par["vd_min_m_s"])
    k_el = fisika.konsentrasi_per_q(x, y, par["tinggi_sensor_m"], geo["h"], u_g[geo["g"]], kelas,
                                    vs, vd, geo["sy0"], geo["sz0"], rumus=par["rumus"])
    out = np.bincount(geo["g"], weights=k_el * geo["w"], minlength=G).astype(float)
    for g in geo.get("pit_g", []):                      # algoritme open pit (openpit.py)
        out[g] += openpit.kontribusi(kelompok[g], np.array([geo["se"]]), np.array([geo["sn"]]), geo["z"], met,
                                     diameter_um, par, par["rumus"])[0]
    return out


def susun_sistem(polutan: str, stasiun: list[dict], obs: dict, met: dict, hujan: dict,
                 kelompok: list[Kelompok], proj: Proyeksi, par: dict) -> Sistem:
    """Bangun matriks untuk satu polutan dari jam-jam yang layak.

    obs:   {uid: {jam_unix: {polutan: µg/m³}}}
    met:   {uid: {jam_unix: cuaca ERA5}}
    hujan: {segmen: {jam_unix: mm}}
    """
    diam = par["polutan"][polutan]["diameter_um"]
    rows, cs, si, js = [], [], [], []
    alasan: dict = {}
    for i, st in enumerate(stasiun):
        geo = _kernel_stasiun(st, kelompok, proj, par)
        m_st, o_st = met.get(st["uid"], {}), obs.get(st["uid"], {})
        h_seg = hujan.get(st["segmen"])
        for jam in sorted(o_st):
            v = o_st[jam].get(polutan)
            if v is None or not np.isfinite(v) or v <= 0:
                continue
            mj = m_st.get(jam)
            if mj is None:
                alasan["tanpa_cuaca"] = alasan.get("tanpa_cuaca", 0) + 1
                continue
            tolak = meteo.jam_layak(jam, mj, h_seg, par)
            if tolak:
                alasan[tolak] = alasan.get(tolak, 0) + 1
                continue
            rows.append(baris_kernel(geo, meteo.lengkapi(mj, par), kelompok, diam, par))
            cs.append(v); si.append(i); js.append(jam)
    G = len(kelompok)
    return Sistem(polutan=polutan, A=np.array(rows).reshape(-1, G), c=np.array(cs), stasiun=np.array(si, dtype=int),
                  jam=np.array(js, dtype=np.int64), uid=[s["uid"] for s in stasiun],
                  kelompok=[k.kunci for k in kelompok], alasan_ditolak=alasan)


def selesaikan(A: np.ndarray, c: np.ndarray, stasiun: np.ndarray, n_stasiun: int):
    """Kuadrat terkecil dengan Q ≥ 0 dan b ≥ 0. Kolom A yang selalu nol → Q = NaN."""
    G = A.shape[1]
    norma = np.linalg.norm(A, axis=0)
    aktif = norma > 0
    E = np.zeros((len(c), n_stasiun))
    E[np.arange(len(c)), stasiun] = 1.0
    ada_st = E.sum(axis=0) > 0
    M = np.hstack([A[:, aktif] / norma[aktif], E[:, ada_st]])
    res = lsq_linear(M, c, bounds=(0.0, np.inf), method="bvls")
    q = np.full(G, np.nan)
    q[aktif] = res.x[: aktif.sum()] / norma[aktif]
    b = np.full(n_stasiun, np.nan)
    b[ada_st] = res.x[aktif.sum():]
    return q, b


def prediksi(A: np.ndarray, stasiun: np.ndarray, q: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.nan_to_num(b[stasiun]) + A @ np.nan_to_num(q)


# ── Latar regional per jam ──────────────────────────────────────────────────
# Kadar di semua stasiun naik-turun bersama (kabut asap, kelembapan, lapisan
# pencampuran). Model:  C(i,t) = b_i + r_t + Σ_g a(i,g,t)·Q_g,  dengan b_i latar
# tetap stasiun dan r_t anomali regional per jam yang sama untuk semua stasiun.
# b dan r tidak dibatasi tanda, sehingga Q bisa dihitung dengan membuang efek tetap
# stasiun dan jam dari A dan C lebih dulu (teorema Frisch–Waugh–Lovell), lalu NNLS
# biasa pada sisa. Hasilnya identik dengan memasukkan b dan r sebagai kolom.

def _buang_efek_tetap(X: np.ndarray, st: np.ndarray, jt: np.ndarray, n_st: int, n_jam: int,
                      iterasi: int = 200, tol: float = 1e-10) -> np.ndarray:
    """Sisa X setelah efek tetap stasiun dan jam dibuang (proyeksi bergantian)."""
    X = np.array(X, dtype=float, copy=True)
    vektor = X.ndim == 1
    if vektor:
        X = X[:, None]
    n_s = np.bincount(st, minlength=n_st).astype(float)
    n_t = np.bincount(jt, minlength=n_jam).astype(float)
    for _ in range(iterasi):
        sebelum = X.copy()
        for k in range(X.shape[1]):
            X[:, k] -= (np.bincount(st, weights=X[:, k], minlength=n_st) / np.maximum(n_s, 1))[st]
            X[:, k] -= (np.bincount(jt, weights=X[:, k], minlength=n_jam) / np.maximum(n_t, 1))[jt]
        if np.max(np.abs(X - sebelum)) < tol * (1 + np.max(np.abs(X))):
            break
    return X[:, 0] if vektor else X


def _efek_tetap(sisa: np.ndarray, st: np.ndarray, jt: np.ndarray, n_st: int, n_jam: int, iterasi: int = 200):
    """b_i dan r_t yang paling cocok dengan `sisa` (rata-rata r_t dibuat nol)."""
    n_s = np.bincount(st, minlength=n_st).astype(float)
    n_t = np.bincount(jt, minlength=n_jam).astype(float)
    b, r = np.zeros(n_st), np.zeros(n_jam)
    for _ in range(iterasi):
        b_baru = np.bincount(st, weights=sisa - r[jt], minlength=n_st) / np.maximum(n_s, 1)
        r = np.bincount(jt, weights=sisa - b_baru[st], minlength=n_jam) / np.maximum(n_t, 1)
        if np.max(np.abs(b_baru - b)) < 1e-9:
            b = b_baru
            break
        b = b_baru
    geser = r[n_t > 0].mean()
    b = np.where(n_s > 0, b + geser, np.nan)
    r = np.where(n_t > 0, r - geser, np.nan)
    return b, r


def selesaikan_regional(A: np.ndarray, c: np.ndarray, stasiun: np.ndarray, jam: np.ndarray, n_stasiun: int):
    """Q ≥ 0 dengan latar stasiun b_i dan anomali regional per jam r_t.

    Hasil: (q, b, jam_unik, r). Kolom A yang nol setelah efek tetap dibuang → Q = NaN.
    """
    jam_unik, jt = np.unique(jam, return_inverse=True)
    G = A.shape[1]
    Ar = _buang_efek_tetap(A, stasiun, jt, n_stasiun, len(jam_unik))
    cr = _buang_efek_tetap(c, stasiun, jt, n_stasiun, len(jam_unik))
    norma = np.linalg.norm(Ar, axis=0)
    aktif = norma > 1e-9 * max(norma.max(), 1e-30)
    q = np.full(G, np.nan)
    if aktif.any():
        res = lsq_linear(Ar[:, aktif] / norma[aktif], cr, bounds=(0.0, np.inf), method="bvls")
        q[aktif] = res.x / norma[aktif]
    b, r = _efek_tetap(c - A @ np.nan_to_num(q), stasiun, jt, n_stasiun, len(jam_unik))
    return q, b, jam_unik, r


def _pecah_hari(jam: np.ndarray):
    hari = jam // 86400
    unik = np.unique(hari)
    return unik, {d: np.where(hari == d)[0] for d in unik}


def bootstrap(sis: Sistem, n: int, seed: int = 0, regional: bool = False) -> np.ndarray:
    """Bootstrap blok harian: hari diambil ulang dengan pengembalian. Hasil (n, G).

    Pada mode regional, hari yang terambil dua kali diberi stempel jam baru supaya
    anomali regionalnya dihitung sebagai jam tersendiri.
    """
    rng = np.random.default_rng(seed)
    unik, idx_hari = _pecah_hari(sis.jam)
    hasil = np.full((n, sis.A.shape[1]), np.nan)
    for k in range(n):
        pilihan = rng.choice(unik, size=len(unik), replace=True)
        idx = np.concatenate([idx_hari[d] for d in pilihan])
        if regional:
            ulang = np.concatenate([np.full(len(idx_hari[d]), i) for i, d in enumerate(pilihan)])
            jam_b = sis.jam[idx] + ulang.astype(np.int64) * 10_000_000_000
            hasil[k] = selesaikan_regional(sis.A[idx], sis.c[idx], sis.stasiun[idx], jam_b, len(sis.uid))[0]
        else:
            hasil[k] = selesaikan(sis.A[idx], sis.c[idx], sis.stasiun[idx], len(sis.uid))[0]
    return hasil


def diagnosis(sis: Sistem, q: np.ndarray, boot: np.ndarray, par: dict, regional: bool = False) -> list[dict]:
    """Status identifikasi tiap Q: jam hilir angin, kolinearitas, lebar rentang keyakinan.

    Pada mode regional, kolinearitas diukur setelah efek tetap stasiun dan jam
    dibuang, karena hanya sisa itulah yang dipakai untuk menghitung Q.
    """
    A = sis.A
    out = []
    A_kor = A
    if regional:
        _, jt = np.unique(sis.jam, return_inverse=True)
        A_kor = _buang_efek_tetap(A, sis.stasiun, jt, len(sis.uid), int(jt.max()) + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        korr = np.corrcoef(A_kor.T) if A.shape[0] > 2 else np.eye(A.shape[1])
    for g, kunci in enumerate(sis.kelompok):
        col = A[:, g]
        alasan = []
        if not np.any(col > 0):
            out.append({"kelompok": kunci, "jam_hilir": 0, "status": "tidak_terlihat",
                        "alasan": ["tidak pernah di hulu angin stasiun mana pun"]})
            continue
        ambang = par["ambang_hilir_relatif"] * col.max()
        jam_hilir = int(len(np.unique(sis.jam[col >= ambang])))
        if jam_hilir < par["min_jam_hilir"]:
            alasan.append(f"jam hilir angin {jam_hilir} < {par['min_jam_hilir']}")
        kr = np.nan_to_num(np.abs(korr[g]), nan=0.0)
        kr[g] = 0.0
        if kr.max() > par["korelasi_kolom_maks"]:
            alasan.append(f"kolinear dengan {sis.kelompok[int(kr.argmax())]} (r={kr.max():.2f})")
        lo, hi = np.nanpercentile(boot[:, g], [2.5, 97.5]) if np.any(np.isfinite(boot[:, g])) else (np.nan, np.nan)
        rel = (hi - lo) / q[g] if q[g] > 0 else np.inf
        if not rel <= par["ci_relatif_maks"]:
            alasan.append("rentang keyakinan terlalu lebar" if q[g] > 0 else "Q = 0 (batas bawah)")
        out.append({"kelompok": kunci, "jam_hilir": jam_hilir, "ci95_g_s": [float(lo), float(hi)],
                    "status": "teridentifikasi" if not alasan else "tidak_teridentifikasi", "alasan": alasan})
    return out
