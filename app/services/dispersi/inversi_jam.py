"""Inversi laju emisi PER JAM, PER SEGMEN (metode tenaga ahli, inversi_multisegmen_v0_9.py).

Berbeda dengan inversi v2 (inversi.py: satu Q tetap per kelompok untuk seluruh periode, latar stasiun +
anomali regional), di sini tiap (jam, segmen, polutan) adalah sistem kecil tersendiri:

    y_i = C_i − b_i = Σ_j A_ij Q_j       (i = sensor segmen itu, j = kelompok sumber segmen itu)

Alurnya mengikuti script tenaga ahli (nomor baris v0.9 di tanda kurung):
  - Sumber teridentifikasi bila max_i A_ij ≥ min_A (1 µg/m³ per g/s); sumber lain Q = NaN (1244).
  - Latar "auto" (1244): b diestimasi bersama Q bila sensor ≥ sumber + 2 dan matriks terkondisi baik
    (κ < 1000); selain itu latar spasial = kadar sensor bersih terdekat di segmen sama, lalu sensor bersih
    terdekat mana pun, lalu nilai tetap (1102). y negatif dipotong ke nol.
  - NNLS bila persamaan cukup dan terkondisi baik, selain itu Ridge dengan α dari kurva-L, dibatasi residu
    ≤ 10% ‖y‖ dan dipaksa semua sumber aktif bila bisa (1166–1237).
  - Uji: stasiun disisihkan satu per satu (leave-one-station-out) per segmen, latar dihitung ulang tanpa
    stasiun itu; hanya sah bila semua sumber yang memengaruhi stasiun uji punya Q (1639).
  - Q wakil per sumber = rata-rata terpangkas P5–P95 jam teridentifikasi (2286).
  - QC pencilan: jam-stasiun dengan TSP > 5000 µg/m³ atau log10 kadar > 5 MAD di atas median stasiun
    (dan > 300 µg/m³) dibuang untuk semua polutan (2240).

Yang memakai komponen sistem kita (bukan salinan script):
  - Kelompok sumber = sumber.susun_kelompok (segmen × jenis dari peta sumber klien), bukan poligon KML manual.
  - Kernel plume = fisika.konsentrasi_per_q dengan rumus `inversi_jam.rumus` (bawaan tanpa pantulan tanah,
    sama dengan r = 0 di script), sebaran ukuran partikel `inversi_jam.psd`, densitas per jenis sumber.
  - Cuaca, kelas stabilitas, dan penolakan jam (hujan, angin tenang, peledakan) = inversi.susun_sistem.
  - Topografi (inversi_jam.pakai_dem): tinggi plume mengikuti medan dari data/dispersi/dem.npz (dem.py,
    DEMNAS + Copernicus GLO-30), He = max(H + z_sumber − z_reseptor, 0), seperti script.
  - Peta rata-rata 24 jam tertinggi (maks_24j, script v0.9 max_24h) dihitung saat inversi, hanya untuk
    segmen yang lolos uji; ditampilkan lewat /peta mode "maks_24j".
  - "Terpapar" untuk memilih sensor bersih = plume model ≥ min_A dari kelompok mana pun (script memakai
    kriteria geometris 2σy dan ≤ 3 km; keduanya menandai sensor di dalam plume).

Tambahan sistem kita: uji daya jelas. Prediksi di stasiun yang disisihkan (latar + Q) dibandingkan dengan
LATAR SAJA pada baris yang sama; selisih galat absolut rata-rata diuji dengan bootstrap per hari. Hasil
hanya layak dipetakan sebagai kadar bila Q terbukti memperkecil galat (lihat uji_daya_jelas).
"""
from __future__ import annotations

import copy
import re
from datetime import datetime, timezone

import numpy as np
from scipy.optimize import lsq_linear, nnls

from app.services.dispersi import dem, inversi, openpit, mutu_data, parameter, sumber, validasi
from app.services.dispersi.sumber import Kelompok, Proyeksi


def _bulat(x, n=3):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def segmen_kunci(kunci: str) -> int:
    return int(re.search(r"segmen(\d+)", kunci).group(1))


# ── QC pencilan (script 2240) ────────────────────────────────────────────────

def qc_pencilan(obs: dict, cfg: dict) -> tuple[dict, list[dict]]:
    """Buang jam-stasiun tak wajar untuk semua polutan. Hasil: (obs bersih, daftar yang dibuang)."""
    q = cfg["qc"]
    out, dibuang = {}, []
    for uid, per_jam in obs.items():
        jam = sorted(per_jam)
        tanda = {j: [] for j in jam}
        for pol in ("tsp", "pm10", "pm25"):
            v = np.array([per_jam[j].get(pol) or np.nan for j in jam], dtype=float)
            with np.errstate(invalid="ignore", divide="ignore"):
                L = np.log10(np.where(v > 0, v, np.nan))
            if np.isfinite(L).sum() < 10:
                continue
            med = np.nanmedian(L)
            mad = np.nanmedian(np.abs(L - med)) * 1.4826
            if mad > 1e-6:
                with np.errstate(invalid="ignore"):
                    b = ((L - med) / mad > q["k"]) & (v > q["min_ug_m3"])
                for j, f in zip(jam, b):
                    if f:
                        tanda[j].append(f"{pol} log-MAD")
        for j in jam:
            if (per_jam[j].get("tsp") or 0) > q["batas_tsp_ug_m3"]:
                tanda[j].append("tsp batas fisik")
        out[uid] = {j: per_jam[j] for j in jam if not tanda[j]}
        dibuang += [{"uid": uid, "jam": int(j), "aturan": ", ".join(t)} for j, t in tanda.items() if t]
    return out, dibuang


# ── Matriks dengan sebaran ukuran partikel ───────────────────────────────────

def susun_sistem_psd(polutan: str, stasiun: list[dict], obs: dict, met: dict, hujan: dict,
                     kelompok: list[Kelompok], proj: Proyeksi, par: dict) -> inversi.Sistem:
    """A = Σ_k f_k · A(d_k) untuk sebaran ukuran inversi_jam.psd[polutan], rumus inversi_jam.rumus."""
    cfg = par["inversi_jam"]
    sis = None
    for d, f in cfg["psd"][polutan]:
        p = copy.deepcopy(par)
        p["rumus"] = cfg["rumus"]
        p["pakai_dem"] = bool(par.get("pakai_dem"))
        p["polutan"][polutan]["diameter_um"] = float(d)
        s = inversi.susun_sistem(polutan, stasiun, obs, met, hujan, kelompok, proj, p)
        if sis is None:
            sis = s
            sis.A = s.A * float(f)
        else:
            sis.A = sis.A + s.A * float(f)        # baris sama: penolakan jam tidak bergantung diameter
    return sis


# ── Latar (script 1102) ──────────────────────────────────────────────────────

def pilih_latar(expo: np.ndarray, c: np.ndarray, xy: np.ndarray, seg: np.ndarray, tetap: float):
    """Sensor bersih terdekat di segmen sama → sensor bersih terdekat → nilai tetap. Hasil: (b, aturan)."""
    N = len(c)
    bersih = np.isfinite(c) & ~expo
    D = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    D[np.eye(N, dtype=bool)] = np.inf
    sama = seg[:, None] == seg[None, :]
    d_sama = np.where(bersih[None, :] & sama, D, np.inf)
    d_any = np.where(bersih[None, :], D, np.inf)
    ada_sama, ada_any = np.isfinite(d_sama.min(1)), np.isfinite(d_any.min(1))
    j = np.where(ada_sama, d_sama.argmin(1), d_any.argmin(1))
    ada = ada_sama | ada_any
    b = np.where(ada, c[j], tetap)
    aturan = np.where(ada_sama, "segmen sama", np.where(ada_any, "terdekat", "tetap"))
    return b, aturan


# ── Penyelesai (script 1148–1237) ────────────────────────────────────────────

def _nnls(A, y):
    try:
        return nnls(A, y)[0]
    except RuntimeError:
        return lsq_linear(A, y, bounds=(0, np.inf)).x


def _sudut(errs, sms):
    le, ls = np.log10(errs + 1e-12), np.log10(sms + 1e-12)
    p1, p2 = np.array([le[0], ls[0]]), np.array([le[-1], ls[-1]])
    tali = np.linalg.norm(p2 - p1)
    if tali < 1e-12:
        return int(np.argmax(sms))
    v, P = p2 - p1, np.column_stack([le, ls]) - p1
    return int(np.argmax(np.abs(v[0] * P[:, 1] - v[1] * P[:, 0]) / tali))


def mode_otomatis(A: np.ndarray, joint: bool) -> str:
    M = np.column_stack([A, np.ones(len(A))]) if joint else A
    cukup = M.shape[0] >= M.shape[1] and np.linalg.cond(M / np.maximum(np.linalg.norm(M, axis=0), 1e-12)) < 1e3
    return "NNLS" if cukup else "Ridge"


def selesaikan_blok(A: np.ndarray, y: np.ndarray, B: np.ndarray, cfg: dict) -> dict:
    """y = A Q + B b, Q ≥ 0, b ≥ 0; hanya Q yang diregularisasi. B: satu kolom per latar yang ditaksir
    bersama Q (latar joint satu jam), boleh kosong."""
    n, J, ynorm = A.shape[1], B.shape[1], float(np.linalg.norm(y))
    M = np.column_stack([A, B]) if J else A
    cukup = M.shape[0] >= M.shape[1] and np.linalg.cond(M / np.maximum(np.linalg.norm(M, axis=0), 1e-12)) < 1e3
    mode = "NNLS" if cukup else "Ridge"
    if ynorm < 1e-12:
        return {"Q": np.zeros(n), "b": np.zeros(J), "mode": mode, "alpha": 0.0}
    if mode == "NNLS" or n < 1:
        X, alpha = _nnls(M, y), 0.0
    else:
        Dm = np.column_stack([np.eye(n), np.zeros((n, J))]) if J else np.eye(n)
        s = float(np.linalg.norm(A, 2)) or 1.0
        alphas = np.logspace(np.log10(cfg["alpha_rentang"][0]), np.log10(cfg["alpha_rentang"][1]), cfg["alpha_langkah"])
        Xs = [_nnls(np.vstack([M, a * s * Dm]), np.concatenate([y, np.zeros(n)])) for a in alphas]
        errs = np.array([np.linalg.norm(y - M @ q) for q in Xs])
        sms = np.array([np.linalg.norm(Dm @ q) for q in Xs])
        batas = cfg["maks_residu_relatif"] * ynorm
        sah = np.where(errs <= batas)[0]
        cadangan = int(sah[0]) if len(sah) else int(np.argmin(errs))
        i = _sudut(errs, sms)
        i = i if errs[i] <= batas else cadangan
        if cfg["pastikan_semua_aktif"] and np.sum(Xs[i][:n] > 1e-3) < n:
            for k, q in enumerate(Xs):
                if np.sum(q[:n] > 1e-3) >= n:
                    i = k
                    break
        X, alpha = Xs[i], float(alphas[i])
    return {"Q": X[:n], "b": X[n:], "mode": mode, "alpha": alpha}


def selesaikan(A: np.ndarray, y: np.ndarray, joint: bool, cfg: dict) -> dict:
    """Satu (jam, segmen): y = A Q (+ b bila joint), Q ≥ 0, b ≥ 0; b tidak diregularisasi."""
    r = selesaikan_blok(A, y, np.ones((len(y), 1)) if joint else np.zeros((len(y), 0)), cfg)
    return {**r, "b": float(r["b"][0]) if joint else None}


def siapkan(cfg: dict, A_all: np.ndarray, c: np.ndarray, expo: np.ndarray, b: np.ndarray, valid: np.ndarray):
    """Sistem satu (jam, segmen) dari sensor `valid`. Hasil: (dict, None) atau (None, alasan)."""
    min_a = cfg["min_A_ug_m3_per_g_s"]
    if not valid.any():
        return None, "tidak ada sensor valid"
    jangkau = A_all.max(axis=1) > min_a
    A = A_all[valid]
    ident = A.max(axis=0) >= min_a
    k = int(ident.sum())
    if k and valid.sum() >= k + 1 + cfg["joint_min_dof"] and (jangkau & valid).any():
        M = np.column_stack([A[:, ident], np.ones(len(A))])
        if np.linalg.cond(M / np.linalg.norm(M, axis=0)) < cfg["joint_maks_cond"]:
            return {"pakai": valid.copy(), "A": A[:, ident], "y": c[valid], "b": None, "ident": ident, "joint": True}, None
    pakai = valid & expo
    if not pakai.any():
        return None, "tidak ada sensor terpapar"
    pakai = pakai & jangkau
    if not pakai.any():
        return None, "plume tidak mencapai sensor"
    A = A_all[pakai]
    ident = A.max(axis=0) >= min_a
    if not ident.any():
        return None, "tidak ada sumber teridentifikasi"
    return {"pakai": pakai, "A": A[:, ident], "y": np.maximum(c[pakai] - b[pakai], 0.0), "b": b[pakai],
            "ident": ident, "joint": False}, None


# ── Lintasan per jam ─────────────────────────────────────────────────────────

def _gabung(blok: list[dict], n: int, cfg: dict):
    """Satu sistem dari beberapa jam (Q tetap dalam jendela): baris ditumpuk, satu kolom latar per jam joint.
    blok: [{"A": baris × n (semua sumber segmen), "y", "joint"}]. Hasil: (ident, hasil selesaikan_blok, b per blok)."""
    A = np.vstack([b["A"] for b in blok])
    y = np.concatenate([b["y"] for b in blok])
    ident = A.max(axis=0) >= cfg["min_A_ug_m3_per_g_s"]
    kolom = [i for i, b in enumerate(blok) if b["joint"]]
    B = np.zeros((len(y), len(kolom)))
    awal = np.cumsum([0] + [len(b["y"]) for b in blok])
    for c, i in enumerate(kolom):
        B[awal[i]:awal[i + 1], c] = 1.0
    res = selesaikan_blok(A[:, ident], y, B, cfg)
    b_blok = {i: float(res["b"][c]) for c, i in enumerate(kolom)}
    return ident, res, b_blok


def jalankan_polutan(sis: inversi.Sistem, stasiun: list[dict], proj: Proyeksi, cfg: dict, latar_tetap: float,
                     utc_offset_jam: int = 8):
    """Inversi semua jam satu polutan. Hasil: (jam, Q[jam, kelompok], baris uji, hitungan status per segmen).

    cfg["jendela_jam"] (bawaan 1): Q dianggap tetap dalam jendela sepanjang itu (24 = per hari WITA,
    168 = per minggu). Latar tetap per jam (sensor bersih / tetap, atau ditaksir bersama Q per jam).
    Dengan 1, hasil sama dengan inversi per jam script tenaga ahli."""
    N, G = len(stasiun), len(sis.kelompok)
    xy = np.array([proj.ke_meter(s["lat"], s["lon"]) for s in stasiun], dtype=float)
    seg_st = np.array([s["segmen"] for s in stasiun])
    seg_kel = np.array([segmen_kunci(k) for k in sis.kelompok])
    segmen = sorted(set(seg_st) & set(seg_kel))
    min_a = cfg["min_A_ug_m3_per_g_s"]
    jendela = max(int(cfg.get("jendela_jam", 1)), 1)
    jam_u, inv = np.unique(sis.jam, return_inverse=True)
    Q = np.full((len(jam_u), G), np.nan)
    uji, status = [], {int(s): {} for s in segmen}

    def catat(sg, alasan):
        status[int(sg)][alasan] = status[int(sg)].get(alasan, 0) + 1

    # Tahap 1: sistem tiap (jam, segmen) dan lipatan tanpa tiap stasiun, dikumpulkan per jendela.
    utama: dict = {}            # (jendela, segmen) → [(t, blok)]
    lipat: dict = {}            # (jendela, segmen, ii) → [(t, blok, b_k, k)]
    info: dict = {}             # (t, segmen) → (idx, kol, A_all, c)
    urut = np.argsort(inv, kind="stable")
    batas = np.searchsorted(inv[urut], np.arange(len(jam_u) + 1))
    for t in range(len(jam_u)):
        r = urut[batas[t]:batas[t + 1]]
        w_id = (int(jam_u[t]) + utc_offset_jam * 3600) // (jendela * 3600)
        c = np.full(N, np.nan)
        A = np.zeros((N, G))
        c[sis.stasiun[r]] = sis.c[r]
        A[sis.stasiun[r]] = sis.A[r]
        expo = A.max(axis=1) >= min_a
        b_all, _ = pilih_latar(expo, c, xy, seg_st, latar_tetap)
        for sg in segmen:
            idx = np.where(seg_st == sg)[0]
            kol = np.where(seg_kel == sg)[0]
            A_all = A[np.ix_(idx, kol)]
            c_loc = c[idx]
            valid = np.isfinite(c_loc)
            if not valid.any():
                catat(sg, "tanpa data sensor")
                continue
            info[(t, sg)] = (idx, kol, A_all, c)
            expo_loc = A_all.max(axis=1) >= min_a
            sist, alasan = siapkan(cfg, A_all, c_loc, expo_loc, b_all[idx], valid)
            if sist is None:
                catat(sg, alasan)
            else:
                utama.setdefault((w_id, sg), []).append((t, {"A": A_all[sist["pakai"]], "y": sist["y"],
                                                             "joint": sist["joint"]}))
                catat(sg, "Q dihitung")
            if len(idx) < 2:
                continue
            for k, ii in enumerate(idx):          # stasiun disisihkan
                if not valid[k]:
                    continue
                c_tanpa = c.copy()
                c_tanpa[ii] = np.nan
                b_tanpa, _ = pilih_latar(expo, c_tanpa, xy, seg_st, latar_tetap)
                v = valid.copy()
                v[k] = False
                fold, _ = siapkan(cfg, A_all, c_loc, expo_loc, b_tanpa[idx], v)
                if fold is None:
                    continue
                lipat.setdefault((w_id, sg, int(ii)), []).append(
                    (t, {"A": A_all[fold["pakai"]], "y": fold["y"], "joint": fold["joint"]}, float(b_tanpa[ii]), k))

    # Tahap 2: selesaikan per jendela.
    for (w_id, sg), daftar in utama.items():
        ident, res, _ = _gabung([b for _, b in daftar], len(np.where(seg_kel == sg)[0]), cfg)
        kol = np.where(seg_kel == sg)[0]
        q = np.full(len(kol), np.nan)
        q[ident] = res["Q"]
        for t, _ in daftar:
            Q[t, kol] = q
    for (w_id, sg, ii), daftar in lipat.items():
        ident, res, b_blok = _gabung([b for _, b, _, _ in daftar], len(np.where(seg_kel == sg)[0]), cfg)
        for i, (t, blok, b_spasial, k) in enumerate(daftar):
            idx, kol, A_all, c = info[(t, sg)]
            if np.any(A_all[k][~ident] > min_a):
                continue
            b_k = b_blok.get(i, b_spasial) if blok["joint"] else b_spasial
            uji.append((int(jam_u[t]), int(sg), int(ii), float(c[ii]), b_k,
                        b_k + float(A_all[k][ident] @ res["Q"]), bool(A_all[k].max() >= min_a)))
    uji.sort()
    return jam_u, Q, uji, status


def _trim(v: np.ndarray, persen: float) -> float:
    v = v[np.isfinite(v)]
    if not len(v):
        return float("nan")
    lo, hi = np.percentile(v, [persen, 100 - persen])
    w = v[(v >= lo) & (v <= hi)]
    return float(w.mean()) if len(w) else float(np.median(v))


def ringkas_q(Q: np.ndarray, kelompok: list[Kelompok], persen: float) -> list[dict]:
    out = []
    for g, k in enumerate(kelompok):
        v = Q[:, g]
        ok = v[np.isfinite(v)]
        st = (lambda f: _bulat(f(ok))) if len(ok) else (lambda f: None)
        out.append({"kelompok": k.kunci, "segmen": segmen_kunci(k.kunci), "jenis": k.jenis, "n_jam": int(len(ok)),
                    "q_wakil_g_s": _bulat(_trim(v, persen)), "q_rata_g_s": st(np.mean), "q_median_g_s": st(np.median),
                    "q_p25_g_s": st(lambda x: np.percentile(x, 25)), "q_p75_g_s": st(lambda x: np.percentile(x, 75)),
                    "q_p95_g_s": st(lambda x: np.percentile(x, 95)), "q_maks_g_s": st(np.max)})
    return out


# ── Uji daya jelas: latar + Q vs latar saja di stasiun yang disisihkan ───────

def _banding(rows: np.ndarray, kriteria: dict, cfg: dict, rng) -> dict:
    jam, ukur, latar, model = rows[:, 0], rows[:, 3], rows[:, 4], rows[:, 5]
    e_m, e_b = np.abs(ukur - model), np.abs(ukur - latar)
    hari = (jam // 86400).astype(np.int64)
    hh = np.unique(hari)
    per_hari = [np.where(hari == h)[0] for h in hh]
    B = []
    for _ in range(cfg["uji"]["ulangan_bootstrap"]):
        s = np.concatenate([per_hari[i] for i in rng.integers(0, len(hh), len(hh))])
        B.append(e_b[s].mean() - e_m[s].mean())
    lo, hi = np.percentile(B, [2.5, 97.5])
    return {"n": int(len(rows)), "hari": int(len(hh)), "porsi_terpapar": _bulat(rows[:, 6].mean(), 2),
            "model": validasi.metrik(ukur, model, kriteria), "latar_saja": validasi.metrik(ukur, latar, kriteria),
            "mae_model": _bulat(e_m.mean(), 1), "mae_latar_saja": _bulat(e_b.mean(), 1),
            "perbaikan_mae": _bulat(e_b.mean() - e_m.mean(), 1), "ci95_perbaikan_mae": [_bulat(lo, 1), _bulat(hi, 1)],
            "lebih_baik": bool(lo > 0)}


def uji_daya_jelas(uji: list[tuple], stasiun: list[dict], kriteria: dict, cfg: dict, seed: int = 0) -> dict:
    """Bandingkan latar + Q dengan latar saja; layak bila batas bawah CI95 perbaikan galat > 0."""
    rng = np.random.default_rng(seed)
    segmen_semua = sorted({s["segmen"] for s in stasiun})
    if not uji:
        return {"semua": None, "per_segmen": {}, "segmen_tanpa_uji": segmen_semua,
                "layak": False, "segmen_layak": [], "alasan": ["tidak ada baris uji stasiun disisihkan"]}
    rows = np.array(uji, dtype=float)
    min_n = cfg["uji"]["min_baris"]
    semua = _banding(rows, kriteria, cfg, rng)
    per = {}
    for sg in np.unique(rows[:, 1]).astype(int):
        m = rows[:, 1] == sg
        if m.sum() >= min_n:
            per[int(sg)] = _banding(rows[m], kriteria, cfg, rng)
    alasan = []
    if semua["n"] < min_n:
        alasan.append(f"baris uji {semua['n']} < {min_n}")
    if not semua["lebih_baik"]:
        lo, hi = semua["ci95_perbaikan_mae"]
        alasan.append(f"Q tidak memperkecil galat di stasiun yang disisihkan (perbaikan {semua['perbaikan_mae']} "
                      f"µg/m³, CI95 {lo} s.d. {hi})")
    layak = not alasan
    return {"semua": semua, "per_segmen": per,
            "segmen_tanpa_uji": [s for s in segmen_semua if s not in per],
            "layak": layak, "segmen_layak": [s for s, v in per.items() if layak and v["lebih_baik"]], "alasan": alasan}


# ── Seluruh alur ─────────────────────────────────────────────────────────────

def jalankan(stasiun: list[dict], obs: dict, met: dict, hujan: dict, fitur: list[dict], par: dict,
             mulai, selesai, polutan: list[str] | None = None, log=print, paksa_maks_24j: bool = False) -> dict:
    from app.services.dispersi.jalankan import PROYEKSI, terapkan_sumber_angin

    cfg = par["inversi_jam"]
    polutan = polutan or list(par["polutan"])
    obs, dikecualikan = mutu_data.saring(obs)
    obs, pencilan = qc_pencilan(obs, cfg)
    stasiun = [dict(s) for s in stasiun if obs.get(s["uid"])]     # salinan: z_dem tidak bocor ke sumber.STASIUN
    met, sumber_angin = terapkan_sumber_angin(stasiun, obs, met, par)
    kel = sumber.susun_kelompok(fitur, PROYEKSI, par, par["ukuran_sel_inversi_m"], stasiun=stasiun)
    topo, pit_info = None, None
    d_dem = dem.muat() if cfg.get("pakai_dem") else None
    if d_dem is not None:
        topo = dem.pasang(kel, stasiun, PROYEKSI, d_dem)
        par = {**par, "pakai_dem": True}
        log(f"Topografi: {topo['sumber']}, {topo['elemen_berelevasi_persen']}% elemen berelevasi")
        if cfg.get("openpit"):
            pit_info = openpit.pasang(kel, PROYEKSI, d_dem)
            par = {**par, "openpit": True}
            log(f"Open pit: {len(pit_info)} pit, kedalaman efektif "
                + ", ".join(f"{v['dalam_efektif_m']}" for v in pit_info.values()) + " m")
    elif cfg.get("pakai_dem"):
        log("Topografi: data/dispersi/dem.npz belum ada (scripts/dispersi_impor_dem.py) → medan datar")
    log(f"Kelompok sumber: {len(kel)} | stasiun: {len(stasiun)} | pencilan dibuang: {len(pencilan)} jam-stasiun")
    hasil = {
        "versi": "inversi-per-jam-1",
        "mode": "setara_deck" if par.get("skema_stabilitas") == "deck" else "sistem",
        "metode": "inversi per jam per segmen (tenaga ahli, inversi_multisegmen_v0_9) dengan uji daya jelas",
        "dibuat": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "periode": {"mulai": str(mulai), "selesai": str(selesai)},
        "parameter": cfg, "rumus": cfg["rumus"], "sumber_angin": sumber_angin,
        "topografi": topo, "openpit": pit_info,
        "asumsi": {k: v for k, v in parameter.ASUMSI.items() if k.startswith("inversi_jam") or k.startswith("jenis")},
        "stasiun": [{k: s[k] for k in ("uid", "nama", "lat", "lon", "segmen", "site")} for s in stasiun],
        "kelompok": [{"kunci": k.kunci, "segmen": segmen_kunci(k.kunci), "jenis": k.jenis} for k in kel],
        "cek_data": {"dikecualikan": dikecualikan, "pencilan_dibuang": len(pencilan)},
        "polutan": {},
    }
    for pol in polutan:
        sis = susun_sistem_psd(pol, stasiun, obs, met, hujan, kel, PROYEKSI, par)
        if len(sis.c) < 100:
            hasil["polutan"][pol] = {"catatan": f"baris layak terlalu sedikit ({len(sis.c)})"}
            continue
        jam_u, Q, uji, status = jalankan_polutan(sis, stasiun, PROYEKSI, cfg, cfg["latar_tetap_ug_m3"][pol],
                                                 par["utc_offset_jam"])
        ujian = uji_daya_jelas(uji, stasiun, par["kriteria"], cfg)
        emisi = ringkas_q(Q, kel, cfg["trim_persen"])
        m24 = {"dihitung": False, "alasan": "dimatikan (inversi_jam.maks_24j.hitung)"}
        if cfg["maks_24j"]["hitung"]:
            segmen = ujian["segmen_layak"] or (sorted({s["segmen"] for s in stasiun}) if paksa_maks_24j else [])
            if not segmen:
                m24 = {"dihitung": False, "alasan": "belum ada segmen yang lolos uji daya jelas"}
            else:
                t0 = int(datetime(mulai.year, mulai.month, mulai.day, tzinfo=timezone.utc).timestamp())
                t1 = int(datetime(selesai.year, selesai.month, selesai.day, tzinfo=timezone.utc).timestamp()) + 86400
                q_wakil = np.array([e["q_wakil_g_s"] if e["q_wakil_g_s"] is not None else np.nan for e in emisi])
                m24 = maks_24j(pol, jam_u, Q, sis.kelompok, q_wakil, segmen, fitur, stasiun, obs, met, par,
                               PROYEKSI, t0, t1, log)
                m24["dipaksa_tanpa_uji"] = not ujian["segmen_layak"]
        hasil["polutan"][pol] = {
            "jam": int(len(jam_u)), "jam_ditolak": sis.alasan_ditolak, "status_per_segmen": status,
            "emisi": emisi, "maks_24j": m24,
            "q_per_jam": {"jam": [int(j) for j in jam_u], "kelompok": sis.kelompok,
                          "q_g_s": [[_bulat(v, 3) for v in baris] for baris in Q]},
            "uji_daya_jelas": ujian,
            "kelayakan_lapor": {"layak": ujian["layak"], "alasan": ujian["alasan"], "segmen_layak": ujian["segmen_layak"]},
        }
        s = ujian["semua"] or {}
        log(f"{pol}: {len(jam_u)} jam | uji {s.get('n')} baris, MAE model {s.get('mae_model')} vs latar saja "
            f"{s.get('mae_latar_saja')} (CI95 perbaikan {s.get('ci95_perbaikan_mae')}) → "
            f"{'LAYAK' if ujian['layak'] else 'tidak layak'}")
    return hasil


BERKAS_HASIL = "hasil_inversi_jam.json"
BERKAS_HASIL_DECK = "hasil_inversi_jam_deck.json"      # mode setara deck; pembanding, tidak dipakai peta


def muat_hasil(path=None) -> dict | None:
    import json
    p = path or parameter.DATA_DIR / BERKAS_HASIL
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def jalankan_dari_db(mulai, selesai, keluar=None, log=lambda *_: None, setara_deck: bool = False) -> dict:
    """Data sensor dari basis data, cuaca ERA5; disimpan ke `keluar` (bawaan DATA_DIR/hasil_inversi_jam.json,
    atau hasil_inversi_jam_deck.json untuk mode setara deck)."""
    from app.services.dispersi import jalankan as jl, meteo

    par = parameter.muat_parameter()
    if setara_deck:
        par = parameter.setara_deck(par)
    obs = jl.obs_dari_db(mulai, selesai, par)
    stasiun = [s for s in sumber.STASIUN if obs.get(s["uid"])]
    if not stasiun:
        raise ValueError("Tidak ada data sensor pada periode itu")
    met = {s["uid"]: meteo.ambil_era5(s["lat"], s["lon"], mulai, selesai, parameter.DATA_DIR / "cache_era5")
           for s in stasiun}
    hujan = meteo.muat_hujan_segmen(parameter.DATA_DIR / "hujan_per_jam.csv")
    fitur = sumber.muat_geojson(parameter.DATA_DIR / "sumber.geojson")
    hasil = jalankan(stasiun, obs, met, hujan, fitur, par, mulai, selesai, log=log)
    hasil["sumber_data_sensor"] = "basis data (tanpa baris estimasi)"
    jl.simpan(hasil, keluar or parameter.DATA_DIR / (BERKAS_HASIL_DECK if setara_deck else BERKAS_HASIL))
    return hasil


def ringkasan(hasil: dict, per_jam: bool = False) -> dict:
    """Hasil untuk API; Q per jam hanya bila diminta (besar)."""
    out = {k: v for k, v in hasil.items() if k != "polutan"}
    out["polutan"] = {}
    for pol, hp in hasil["polutan"].items():
        d = {k: v for k, v in hp.items() if per_jam or k != "q_per_jam"}
        m = d.get("maks_24j")
        if m and "grid" in m and (not per_jam or m.get("dipaksa_tanpa_uji")):
            d["maks_24j"] = {k: v for k, v in m.items() if k != "grid"}   # grid lewat /peta mode maks_24j
        out["polutan"][pol] = d
    return out


# ── Peta rata-rata 24 jam tertinggi (max_24h script tenaga ahli, v0.9 [1]–[4]) ─

BAKU_MUTU_24J = {"tsp": 230.0, "pm10": 75.0, "pm25": 55.0}     # PP 22/2021 Lampiran VII, µg/m³


def _q_jam_terisi(Q: np.ndarray, seg_kel: np.ndarray, q_wakil: np.ndarray) -> np.ndarray:
    """Q per jam untuk peta harian: jam tanpa Q di seluruh segmen diisi Q wakil (script: isi_q_24h
    'trimmed_mean'); sumber tak teridentifikasi pada jam yang segmennya punya Q dianggap 0."""
    out = np.nan_to_num(Q.copy(), nan=0.0)
    for sg in np.unique(seg_kel):
        kol = seg_kel == sg
        kosong = ~np.isfinite(Q[:, kol]).any(axis=1)
        out[np.ix_(kosong, kol)] = np.nan_to_num(q_wakil[kol], nan=0.0)
    return out


def maks_24j(polutan: str, jam_q: np.ndarray, Q: np.ndarray, kelompok_inv: list[str], q_wakil: np.ndarray,
             segmen: list[int], fitur: list[dict], stasiun: list[dict], obs: dict, met: dict, par: dict,
             proj: Proyeksi, t0: int, t1: int, log=print) -> dict:
    """Hari (tanggal WITA) dengan kadar rata-rata 24 jam tertinggi di peta, dari Q per jam.

    Penyaringan di grid kasar (cfg maks_24j.langkah_saring_m) untuk semua hari, lalu `kandidat` hari teratas
    dihitung ulang di grid halus; hari dengan jam cuaca < min_jam_harian dilewati. Peta = sumbangan sumber
    saja (tanpa latar). Kadar peta di titik stasiun dibandingkan dengan rata-rata harian terukur."""
    from app.services.dispersi import peta

    cfg = par["inversi_jam"]
    k24 = cfg["maks_24j"]
    p = copy.deepcopy(par)
    p["rumus"] = cfg["rumus"]
    kel = [k for k in peta.kelompok_peta(fitur, p, stasiun, proj) if segmen_kunci(k.kunci) in segmen]
    if not kel:
        return {"dihitung": False, "alasan": "tidak ada kelompok sumber di segmen yang dipetakan"}
    d_dem = dem.muat() if cfg.get("pakai_dem") else None
    if d_dem is not None:
        dem.pasang(kel, [], proj, d_dem)
        p["pakai_dem"] = True
        if cfg.get("openpit"):
            openpit.pasang(kel, proj, d_dem)
            p["openpit"] = True
    psd = [tuple(x) for x in cfg["psd"][polutan]]
    idx_kel = {k: i for i, k in enumerate(kelompok_inv)}
    seg_kel = np.array([segmen_kunci(k) for k in kelompok_inv])
    Qf = _q_jam_terisi(Q, seg_kel, q_wakil)
    baris_q = {int(j): i for i, j in enumerate(jam_q)}
    utc = par["utc_offset_jam"]

    def q_jam(j: int) -> dict:
        r = baris_q.get(j)
        q = Qf[r] if r is not None else np.nan_to_num(q_wakil, nan=0.0)
        return {k.kunci: {"q": float(q[idx_kel[k.kunci]])} for k in kel
                if k.kunci in idx_kel and q[idx_kel[k.kunci]] > 0}

    def jam_hari():
        hari: dict = {}
        for j in range(t0, t1, 3600):
            met_j = {u: c[j] for u, c in met.items() if j in c}
            if met_j:
                tgl = datetime.fromtimestamp(j + utc * 3600, timezone.utc).date().isoformat()
                hari.setdefault(tgl, []).append((j, met_j))
        return hari

    def medan_hari(jams, ge, gn, zg, per_kel=None):
        jumlah = np.zeros(len(ge))
        for j, met_j in jams:
            qp = q_jam(j)
            if qp:
                m, _ = peta.medan_psd(kel, qp, met_j, stasiun, proj, p, psd, ge, gn, per_kelompok=per_kel, zg=zg)
                jumlah += m
        return jumlah / len(jams)

    def grid(langkah):
        ge, gn = peta.grid_untuk(kel, langkah, k24["tepi_km"] * 1000.0)
        lat, lon = proj.ke_derajat(ge, gn)
        return ge, gn, lat, lon, (d_dem.elevasi(lat, lon) if d_dem is not None else None)

    hari = jam_hari()
    sah = {t: v for t, v in hari.items() if len(v) >= k24["min_jam_harian"]}
    if not sah:
        return {"dihitung": False, "alasan": f"tidak ada hari dengan ≥ {k24['min_jam_harian']} jam cuaca"}
    ge, gn, *_ , zg = grid(k24["langkah_saring_m"])
    saring = {t: float(medan_hari(v, ge, gn, zg).max()) for t, v in sorted(sah.items())}
    calon = sorted(saring, key=saring.get, reverse=True)[:k24["kandidat"]]
    log(f"  maks 24 jam {polutan}: {len(sah)} hari sah dari {len(hari)}; kandidat {calon}")

    ge, gn, lat, lon, zg = grid(k24["langkah_m"])
    xs, ys = np.array([proj.ke_meter(s["lat"], s["lon"]) for s in stasiun], dtype=float).T
    ge_all, gn_all = np.concatenate([ge, xs]), np.concatenate([gn, ys])
    zg_all = None if zg is None else np.concatenate([zg, [s.get("z_dem", np.nan) for s in stasiun]])
    terbaik = None
    for t in calon:
        per_kel: dict = {}
        f = medan_hari(sah[t], ge_all, gn_all, zg_all, per_kel)
        if terbaik is None or f[:len(ge)].max() > terbaik[1][:len(ge)].max():
            terbaik = (t, f, per_kel)
    tgl, f, per_kel = terbaik
    n = len(sah[tgl])
    medan, di_stasiun = f[:len(ge)], f[len(ge):]
    jam_tgl = [j for j, _ in sah[tgl]]
    n_isi = sum(1 for j in jam_tgl if j not in baris_q or not np.isfinite(Q[baris_q[j]]).any())
    stasiun_banding = []
    for i, s in enumerate(stasiun):
        nilai = [obs.get(s["uid"], {}).get(j, {}).get(polutan) for j in jam_tgl]
        nilai = [v for v in nilai if v is not None and np.isfinite(v)]
        stasiun_banding.append({"uid": s["uid"], "segmen": s["segmen"], "model_tambang_ug_m3": _bulat(di_stasiun[i], 1),
                                "ukur_rata_24j_ug_m3": _bulat(np.mean(nilai), 1) if len(nilai) >= k24["min_jam_harian"] else None,
                                "jam_ukur": len(nilai)})
    m = medan >= k24["ambang_ug_m3"]
    bm = BAKU_MUTU_24J.get(polutan)
    return {
        "dihitung": True, "tanggal_wita": tgl, "jam_cuaca": n, "jam_q_diisi_wakil": int(n_isi),
        "hari_sah": len(sah), "hari_total": len(hari), "segmen": segmen,
        "maks_ug_m3": _bulat(medan.max(), 1), "baku_mutu_ug_m3": bm,
        "melebihi_baku_mutu": bool(bm is not None and medan.max() > bm),
        "maks_harian_saring": {t: _bulat(v, 1) for t, v in saring.items()},
        "puncak_per_kelompok": {k: _bulat(float(v[:len(ge)].max()) / n, 1) for k, v in per_kel.items()},
        "stasiun": stasiun_banding, "langkah_m": k24["langkah_m"], "ambang_ug_m3": k24["ambang_ug_m3"],
        "grid": [[round(float(a), 5), round(float(b), 5), round(float(v), 1)] for a, b, v in zip(lat[m], lon[m], medan[m])],
    }
