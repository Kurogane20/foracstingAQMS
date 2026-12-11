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

from app.services.dispersi import inversi, mutu_data, parameter, sumber, validasi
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


def selesaikan(A: np.ndarray, y: np.ndarray, joint: bool, cfg: dict) -> dict:
    """y = A Q (+ b bila joint), Q ≥ 0, b ≥ 0; b tidak diregularisasi."""
    n, ynorm = A.shape[1], float(np.linalg.norm(y))
    mode = mode_otomatis(A, joint)
    if ynorm < 1e-12:
        return {"Q": np.zeros(n), "b": 0.0 if joint else None, "mode": mode, "alpha": 0.0}
    M = np.column_stack([A, np.ones(len(y))]) if joint else A
    if mode == "NNLS" or n < 1:
        X, alpha = _nnls(M, y), 0.0
    else:
        D = np.eye(n)
        Dm = np.column_stack([D, np.zeros(n)]) if joint else D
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
    return {"Q": X[:n], "b": float(X[n]) if joint else None, "mode": mode, "alpha": alpha}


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

def jalankan_polutan(sis: inversi.Sistem, stasiun: list[dict], proj: Proyeksi, cfg: dict, latar_tetap: float):
    """Inversi semua jam satu polutan. Hasil: (jam, Q[jam, kelompok], baris uji, hitungan status per segmen)."""
    N, G = len(stasiun), len(sis.kelompok)
    xy = np.array([proj.ke_meter(s["lat"], s["lon"]) for s in stasiun], dtype=float)
    seg_st = np.array([s["segmen"] for s in stasiun])
    seg_kel = np.array([segmen_kunci(k) for k in sis.kelompok])
    segmen = sorted(set(seg_st) & set(seg_kel))
    min_a = cfg["min_A_ug_m3_per_g_s"]
    jam_u, inv = np.unique(sis.jam, return_inverse=True)
    Q = np.full((len(jam_u), G), np.nan)
    uji, status = [], {int(s): {} for s in segmen}

    def catat(sg, alasan):
        status[int(sg)][alasan] = status[int(sg)].get(alasan, 0) + 1

    urut = np.argsort(inv, kind="stable")
    batas = np.searchsorted(inv[urut], np.arange(len(jam_u) + 1))
    for t in range(len(jam_u)):
        r = urut[batas[t]:batas[t + 1]]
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
            expo_loc = A_all.max(axis=1) >= min_a
            sist, alasan = siapkan(cfg, A_all, c_loc, expo_loc, b_all[idx], valid)
            if sist is None:
                catat(sg, alasan)
            else:
                res = selesaikan(sist["A"], sist["y"], sist["joint"], cfg)
                q = np.full(len(kol), np.nan)
                q[sist["ident"]] = res["Q"]
                Q[t, kol] = q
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
                lipat, _ = siapkan(cfg, A_all, c_loc, expo_loc, b_tanpa[idx], v)
                if lipat is None or np.any(A_all[k][~lipat["ident"]] > min_a):
                    continue
                res = selesaikan(lipat["A"], lipat["y"], lipat["joint"], cfg)
                b_k = res["b"] if lipat["joint"] else float(b_tanpa[ii])
                uji.append((int(jam_u[t]), int(sg), int(ii), float(c[ii]), b_k,
                            b_k + float(A_all[k][lipat["ident"]] @ res["Q"]), bool(expo_loc[k])))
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
             mulai, selesai, polutan: list[str] | None = None, log=print) -> dict:
    from app.services.dispersi.jalankan import PROYEKSI, terapkan_sumber_angin

    cfg = par["inversi_jam"]
    polutan = polutan or list(par["polutan"])
    obs, dikecualikan = mutu_data.saring(obs)
    obs, pencilan = qc_pencilan(obs, cfg)
    stasiun = [s for s in stasiun if obs.get(s["uid"])]
    met, sumber_angin = terapkan_sumber_angin(stasiun, obs, met, par)
    kel = sumber.susun_kelompok(fitur, PROYEKSI, par, par["ukuran_sel_inversi_m"], stasiun=stasiun)
    log(f"Kelompok sumber: {len(kel)} | stasiun: {len(stasiun)} | pencilan dibuang: {len(pencilan)} jam-stasiun")
    hasil = {
        "versi": "inversi-per-jam-1",
        "metode": "inversi per jam per segmen (tenaga ahli, inversi_multisegmen_v0_9) dengan uji daya jelas",
        "dibuat": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "periode": {"mulai": str(mulai), "selesai": str(selesai)},
        "parameter": cfg, "rumus": cfg["rumus"], "sumber_angin": sumber_angin,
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
        jam_u, Q, uji, status = jalankan_polutan(sis, stasiun, PROYEKSI, cfg, cfg["latar_tetap_ug_m3"][pol])
        ujian = uji_daya_jelas(uji, stasiun, par["kriteria"], cfg)
        hasil["polutan"][pol] = {
            "jam": int(len(jam_u)), "jam_ditolak": sis.alasan_ditolak, "status_per_segmen": status,
            "emisi": ringkas_q(Q, kel, cfg["trim_persen"]),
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


def muat_hasil(path=None) -> dict | None:
    import json
    p = path or parameter.DATA_DIR / "hasil_inversi_jam.json"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def jalankan_dari_db(mulai, selesai, keluar=None, log=lambda *_: None) -> dict:
    """Data sensor dari basis data, angin ERA5; disimpan ke `keluar` (bawaan DATA_DIR/hasil_inversi_jam.json)."""
    from app.services.dispersi import jalankan as jl, meteo

    par = parameter.muat_parameter()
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
    jl.simpan(hasil, keluar or parameter.DATA_DIR / "hasil_inversi_jam.json")
    return hasil


def ringkasan(hasil: dict, per_jam: bool = False) -> dict:
    """Hasil untuk API; Q per jam hanya bila diminta (besar)."""
    out = {k: v for k, v in hasil.items() if k != "polutan"}
    out["polutan"] = {pol: ({k: v for k, v in hp.items() if per_jam or k != "q_per_jam"})
                      for pol, hp in hasil["polutan"].items()}
    return out
