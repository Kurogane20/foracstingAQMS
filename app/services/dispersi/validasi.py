"""Ukuran kinerja model dispersi dan uji dengan data yang ditahan.

Ukuran mengikuti Chang & Hanna (2004):
    FB   = (rata_ukur − rata_model) / (0,5·(rata_ukur + rata_model))   (positif = model terlalu rendah)
    NMSE = rata((ukur − model)²) / (rata_ukur · rata_model)
    FAC2 = porsi data dengan 0,5 ≤ model/ukur ≤ 2
    R    = korelasi Pearson
"""
from __future__ import annotations

import numpy as np

from app.services.dispersi.inversi import Sistem, _efek_tetap, prediksi, selesaikan, selesaikan_regional


def metrik(ukur: np.ndarray, model: np.ndarray, kriteria: dict | None = None) -> dict:
    ukur, model = np.asarray(ukur, float), np.asarray(model, float)
    m = np.isfinite(ukur) & np.isfinite(model)
    ukur, model = ukur[m], model[m]
    if len(ukur) < 3:
        return {"n": int(len(ukur))}
    mo, mp = ukur.mean(), model.mean()
    rasio = np.divide(model, ukur, out=np.full_like(model, np.nan), where=ukur > 0)
    hasil = {
        "n": int(len(ukur)),
        "rata_ukur": round(float(mo), 2),
        "rata_model": round(float(mp), 2),
        "fb": round(float((mo - mp) / (0.5 * (mo + mp))), 3) if mo + mp > 0 else None,
        "nmse": round(float(np.mean((ukur - model) ** 2) / (mo * mp)), 3) if mo * mp > 0 else None,
        "fac2": round(float(np.mean((rasio >= 0.5) & (rasio <= 2.0))), 3),
        "r": round(float(np.corrcoef(ukur, model)[0, 1]), 3) if ukur.std() > 0 and model.std() > 0 else None,
    }
    if kriteria and None not in (hasil["fb"], hasil["nmse"]):
        hasil["lulus"] = bool(hasil["fac2"] >= kriteria["fac2_min"] and abs(hasil["fb"]) <= kriteria["fb_abs_maks"]
                              and hasil["nmse"] <= kriteria["nmse_maks"])
    return hasil


def _per_stasiun(sis: Sistem, idx: np.ndarray, pred: np.ndarray, kriteria: dict) -> dict:
    out = {}
    for i, uid in enumerate(sis.uid):
        m = sis.stasiun[idx] == i
        if m.sum() >= 24:
            out[uid] = metrik(sis.c[idx][m], pred[m], kriteria)
    return out


def tahan_waktu(sis: Sistem, porsi_latih: float, kriteria: dict) -> dict:
    """Q dan latar dihitung dari porsi awal periode, diuji pada sisa periode."""
    jam_unik = np.unique(sis.jam)
    if len(jam_unik) < 48:
        return {"catatan": "data terlalu sedikit"}
    batas = jam_unik[int(len(jam_unik) * porsi_latih)]
    latih, uji = sis.jam < batas, sis.jam >= batas
    q, b = selesaikan(sis.A[latih], sis.c[latih], sis.stasiun[latih], len(sis.uid))
    idx = np.where(uji)[0]
    pred = prediksi(sis.A[idx], sis.stasiun[idx], q, b)
    # Stasiun yang tidak punya data di periode latih tidak punya latar → tidak diuji.
    ada_b = np.isfinite(b[sis.stasiun[idx]])
    idx, pred = idx[ada_b], pred[ada_b]
    # Pembanding: rata-rata tiap stasiun di periode latih, tanpa plume sama sekali.
    # Model dispersi baru berguna bila mengalahkan pembanding ini.
    rata_latih = latar_saja(sis.c[latih], sis.stasiun[latih], len(sis.uid))
    return {"batas_latih_unix": int(batas), "keseluruhan": metrik(sis.c[idx], pred, kriteria),
            "pembanding_latar_saja": metrik(sis.c[idx], rata_latih[sis.stasiun[idx]], kriteria),
            "per_stasiun": _per_stasiun(sis, idx, pred, kriteria)}


def latar_saja(c: np.ndarray, stasiun: np.ndarray, n_stasiun: int) -> np.ndarray:
    """Rata-rata kadar tiap stasiun (NaN bila stasiun tanpa data)."""
    jumlah = np.bincount(stasiun, weights=c, minlength=n_stasiun)
    n = np.bincount(stasiun, minlength=n_stasiun)
    return np.divide(jumlah, n, out=np.full(n_stasiun, np.nan), where=n > 0)


def tahan_stasiun(sis: Sistem, q_penuh: np.ndarray, persentil_latar: float, kriteria: dict) -> dict:
    """Tiap stasiun ditahan; Q dihitung dari stasiun lain, latarnya didekati persentil bacaannya.

    Stasiun yang kadar modelnya (dari hitungan penuh) sebagian besar berasal dari
    kelompok yang hanya terlihat oleh stasiun itu sendiri tidak bisa diuji
    dengan cara ini, dan ditandai.
    """
    out = {}
    for i, uid in enumerate(sis.uid):
        tahan = sis.stasiun == i
        if tahan.sum() < 24:
            continue
        lain = ~tahan
        q, _ = selesaikan(sis.A[lain], sis.c[lain], sis.stasiun[lain], len(sis.uid))
        kontrib_penuh = sis.A[tahan] @ np.nan_to_num(q_penuh)
        hilang = ~np.isfinite(q) & (np.nan_to_num(q_penuh) > 0)
        porsi_hilang = float((sis.A[tahan][:, hilang] @ q_penuh[hilang]).sum() / kontrib_penuh.sum()) \
            if kontrib_penuh.sum() > 0 else 0.0
        b_i = float(np.percentile(sis.c[tahan], persentil_latar))
        pred = b_i + sis.A[tahan] @ np.nan_to_num(q)
        hasil = metrik(sis.c[tahan], pred, kriteria)
        hasil["latar_pendekatan"] = round(b_i, 1)
        if porsi_hilang > 0.5:
            hasil["catatan"] = "tidak teruji: sumber utamanya hanya terlihat oleh stasiun ini"
            hasil.pop("lulus", None)
        out[uid] = hasil
    return out


# ── Mode latar regional per jam ─────────────────────────────────────────────

def _r2(ukur: np.ndarray, model: np.ndarray) -> float | None:
    sst = float(((ukur - ukur.mean()) ** 2).sum())
    return None if sst <= 0 else round(1.0 - float(((ukur - model) ** 2).sum()) / sst, 3)


def tahan_stasiun_regional(sis: Sistem, kriteria: dict) -> dict:
    """Tiap stasiun ditahan; Q dan anomali regional r_t dihitung dari stasiun lain.

    Untuk stasiun yang ditahan hanya satu angka diambil dari datanya sendiri:
    latar tetap b_i (median selisih ukur − prediksi). Pembandingnya adalah model
    "regional saja" (b_i + r_t tanpa plume) dengan perlakuan yang sama, sehingga
    selisih keduanya adalah sumbangan plume yang sebenarnya.
    """
    out = {}
    for i, uid in enumerate(sis.uid):
        tahan = sis.stasiun == i
        if tahan.sum() < 24:
            continue
        lain = ~tahan
        q, _, jam_u, r = selesaikan_regional(sis.A[lain], sis.c[lain], sis.stasiun[lain], sis.jam[lain], len(sis.uid))
        pos = np.searchsorted(jam_u, sis.jam[tahan])
        pos = np.clip(pos, 0, len(jam_u) - 1)
        ada = (jam_u[pos] == sis.jam[tahan]) & np.isfinite(r[pos])
        if ada.sum() < 24:
            continue
        c = sis.c[tahan][ada]
        rt = r[pos[ada]]
        plume = sis.A[tahan][ada] @ np.nan_to_num(q)
        model = np.median(c - rt - plume) + rt + plume
        regional = np.median(c - rt) + rt
        hasil = metrik(c, model, kriteria)
        hasil["pembanding_regional_saja"] = metrik(c, regional, kriteria)
        hasil["r2_model"], hasil["r2_regional_saja"] = _r2(c, model), _r2(c, regional)
        hasil["plume_rata"] = round(float(plume.mean()), 2)
        out[uid] = hasil
    return out


def tahan_waktu_regional(sis: Sistem, porsi_latih: float) -> dict:
    """Q dari periode awal; di periode uji, apakah plume menambah daya jelas?

    Di periode uji latar stasiun dan anomali regional dipasang ulang dari data uji
    (keduanya bukan bagian yang diuji). Yang diuji hanya Q dari periode latih:
    R² model penuh dibandingkan R² latar + regional saja.
    """
    jam_unik = np.unique(sis.jam)
    if len(jam_unik) < 48:
        return {"catatan": "data terlalu sedikit"}
    batas = jam_unik[int(len(jam_unik) * porsi_latih)]
    latih, uji = sis.jam < batas, sis.jam >= batas
    q, *_ = selesaikan_regional(sis.A[latih], sis.c[latih], sis.stasiun[latih], sis.jam[latih], len(sis.uid))
    A, c, st = sis.A[uji], sis.c[uji], sis.stasiun[uji]
    _, jt = np.unique(sis.jam[uji], return_inverse=True)
    plume = A @ np.nan_to_num(q)
    b1, r1 = _efek_tetap(c - plume, st, jt, len(sis.uid), int(jt.max()) + 1)
    b0, r0 = _efek_tetap(c, st, jt, len(sis.uid), int(jt.max()) + 1)
    model, regional = b1[st] + r1[jt] + plume, b0[st] + r0[jt]
    return {"batas_latih_unix": int(batas), "n": int(len(c)),
            "r2_model": _r2(c, model), "r2_regional_saja": _r2(c, regional),
            "plume_rata": round(float(plume.mean()), 2)}


def kelayakan_lapor(hp: dict, regional: bool, ambang: float = 0.01) -> dict:
    """Apakah plume terbukti menambah daya jelas, sehingga Q boleh dipakai untuk peta/laporan.

    Mode regional: R² model harus melampaui R² "regional saja" lebih dari `ambang` pada
    uji tahan-waktu DAN di sedikitnya separuh stasiun yang diuji (minimal 3 stasiun).
    """
    alasan = []
    if regional:
        tw = hp.get("uji_tahan_waktu", {})
        tw_ok = (tw.get("r2_model") is not None and tw.get("r2_regional_saja") is not None
                 and tw["r2_model"] > tw["r2_regional_saja"] + ambang)
        if not tw_ok:
            alasan.append(f"uji tahan-waktu: R² model {tw.get('r2_model')} tidak melampaui "
                          f"R² tanpa plume {tw.get('r2_regional_saja')}")
        diuji = [m for m in hp.get("uji_tahan_stasiun", {}).values()
                 if m.get("r2_model") is not None and m.get("r2_regional_saja") is not None]
        membaik = sum(1 for m in diuji if m["r2_model"] > m["r2_regional_saja"] + ambang)
        st_ok = len(diuji) >= 3 and membaik * 2 >= len(diuji)
        if not st_ok:
            alasan.append(f"uji tahan-stasiun: plume membaik di {membaik} dari {len(diuji)} stasiun")
        return {"layak": tw_ok and st_ok, "stasiun_membaik": membaik, "stasiun_diuji": len(diuji), "alasan": alasan}
    tw = hp.get("uji_tahan_waktu", {})
    m, p = tw.get("keseluruhan", {}), tw.get("pembanding_latar_saja", {})
    ok = m.get("r") is not None and p.get("r") is not None and m["r"] > p["r"] + 2 * ambang
    if not ok:
        alasan.append(f"uji tahan-waktu: R model {m.get('r')} tidak melampaui R tanpa plume {p.get('r')}")
    return {"layak": ok, "alasan": alasan}
