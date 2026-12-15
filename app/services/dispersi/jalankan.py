"""Alur lengkap inversi v2, dipakai bersama oleh skrip luring dan endpoint API."""
from __future__ import annotations

import json
import math
import time
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from app.services.dispersi import inversi, meteo, mutu_data, parameter, sumber, validasi

PROYEKSI = sumber.Proyeksi(2.15, 117.45)   # titik acuan di tengah wilayah tambang Berau


def saring_kelengkapan(per_jam: dict[int, dict], min_lengkap: float) -> dict[int, dict]:
    """Buang jam dengan baris valid kurang dari `min_lengkap` × jumlah baris tipikal."""
    if not per_jam:
        return {}
    tipikal = float(np.median([v["n"] for v in per_jam.values()]))
    return {j: v for j, v in per_jam.items() if v["n"] >= min_lengkap * tipikal}


def cek_duplikasi_pm(obs: dict) -> dict:
    """PM10 yang hampir identik dengan PM2.5 × konstanta menandakan nilai turunan, bukan ukuran."""
    out = {}
    for uid, o in obs.items():
        a = np.array([(v["pm25"], v["pm10"]) for v in o.values() if v.get("pm25", 0) > 0 and v.get("pm10", 0) > 0])
        if len(a) < 48:
            continue
        r = float(np.corrcoef(a[:, 0], a[:, 1])[0, 1])
        rasio = a[:, 1] / a[:, 0]
        cv = float(rasio.std() / rasio.mean())
        out[uid] = {"r_pm25_pm10": round(r, 4), "cv_rasio": round(cv, 3),
                    "rasio_median": round(float(np.median(rasio)), 2), "curiga_turunan": bool(r > 0.99 and cv < 0.05)}
    return out


def bandingkan_angin(obs: dict, met: dict) -> dict:
    """Angin AQMS (bila ada di data) dibandingkan ERA5 pada jam yang sama."""
    out = {}
    for uid, o in obs.items():
        pas = [(v["angin_u"], v["angin_arah"], met[uid][j]["u10"], met[uid][j]["arah"])
               for j, v in o.items() if "angin_u" in v and j in met.get(uid, {})]
        pas = [p for p in pas if p[0] >= 0.5 and p[2] >= 0.5]
        if len(pas) < 48:
            continue
        a = np.array(pas)
        beda = (a[:, 3] - a[:, 1] + 180) % 360 - 180
        rata = np.degrees(np.arctan2(np.sin(np.radians(beda)).mean(), np.cos(np.radians(beda)).mean()))
        out[uid] = {"jam": len(pas), "u_aqms": round(float(a[:, 0].mean()), 2), "u_era5": round(float(a[:, 2].mean()), 2),
                    "beda_arah_rata_deg": round(float(rata), 1),
                    "porsi_arah_dalam_45deg": round(float(np.mean(np.abs(beda) <= 45)), 2)}
    return out


def _bulat(x, n=3):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def jalankan_inversi(stasiun: list[dict], obs: dict, met: dict, hujan: dict, fitur: list[dict], par: dict,
                     mulai: date, selesai: date, polutan: list[str] | None = None,
                     n_boot: int | None = None, log=print) -> dict:
    """Inversi semua polutan + diagnosis + validasi. Hasilnya siap disimpan sebagai JSON.

    `obs` disaring dulu dari periode yang diketahui bukan hasil ukur (mutu_data.DIKECUALIKAN);
    baris estimasi sudah dibuang pembaca data sebelum rata-rata per jam."""
    polutan = polutan or list(par["polutan"])
    obs, dikecualikan = mutu_data.saring(obs)
    stasiun = [s for s in stasiun if s["uid"] in obs]
    for d in dikecualikan:
        log(f"Dikecualikan {d['uid']} {d['polutan']}: {d['jam']} jam ({d['alasan']})")
    n_boot = par["bootstrap_ulangan"] if n_boot is None else n_boot
    regional = bool(par.get("latar_regional_per_jam"))
    cek_angin = bandingkan_angin(obs, met)
    met, sumber_angin = terapkan_sumber_angin(stasiun, obs, met, par)
    kel = sumber.susun_kelompok(fitur, PROYEKSI, par, par["ukuran_sel_inversi_m"], stasiun=stasiun)
    log(f"Kelompok sumber dalam {par['radius_sumber_km']} km: {len(kel)} ({sum(len(k.bobot) for k in kel)} elemen)")
    hasil = {
        "versi": "dispersi-v2",
        "dibuat": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "periode": {"mulai": str(mulai), "selesai": str(selesai)},
        "sumber_angin": sumber_angin,
        "sumber_hujan": "ARG klien per segmen" if hujan else "ERA5",
        "model_latar": "latar stasiun + anomali regional per jam" if regional else "latar tetap per stasiun",
        "parameter": par,
        "asumsi": parameter.ASUMSI,
        "stasiun": [{k: s[k] for k in ("uid", "nama", "lat", "lon", "segmen", "site")} for s in stasiun],
        "kelompok": [{"kunci": k.kunci, "wilayah": k.wilayah, "jenis": k.jenis, "fitur": k.fitur, "luas_ha": k.luas_ha,
                      "panjang_km": k.panjang_km, "titik": k.titik, "jarak_min_km": k.jarak_min_km,
                      "elemen": int(len(k.bobot))} for k in kel],
        "cek_data": {"duplikasi_pm": cek_duplikasi_pm(obs), "angin_aqms_vs_era5": cek_angin,
                     "baris_estimasi": "dibuang", "dikecualikan": dikecualikan},
        "polutan": {},
    }
    for pol in polutan:
        t = time.time()
        sis = inversi.susun_sistem(pol, stasiun, obs, met, hujan, kel, PROYEKSI, par)
        if len(sis.c) < 100:
            hasil["polutan"][pol] = {"catatan": f"baris layak terlalu sedikit ({len(sis.c)})", "jam_ditolak": sis.alasan_ditolak}
            continue
        _, jt = np.unique(sis.jam, return_inverse=True)
        n_jam = int(jt.max()) + 1
        if regional:
            q, b, jam_u, r = inversi.selesaikan_regional(sis.A, sis.c, sis.stasiun, sis.jam, len(stasiun))
            pred = b[sis.stasiun] + r[jt] + sis.A @ np.nan_to_num(q)
            b0, r0 = inversi._efek_tetap(sis.c, sis.stasiun, jt, len(stasiun), n_jam)
            pembanding = b0[sis.stasiun] + r0[jt]
        else:
            q, b = inversi.selesaikan(sis.A, sis.c, sis.stasiun, len(stasiun))
            pred = inversi.prediksi(sis.A, sis.stasiun, q, b)
            pembanding = validasi.latar_saja(sis.c, sis.stasiun, len(stasiun))[sis.stasiun]
        boot = inversi.bootstrap(sis, n_boot, regional=regional)
        diag = inversi.diagnosis(sis, q, boot, par, regional=regional)
        kontrib = {}
        for i, s in enumerate(stasiun):
            m = sis.stasiun == i
            if m.any():
                kc = sis.A[m] * np.nan_to_num(q)
                kontrib[s["uid"]] = {"rata_ukur": _bulat(sis.c[m].mean(), 1), "latar": _bulat(b[i], 1),
                                     "regional_rata": _bulat(r[jt[m]].mean(), 1) if regional else None,
                                     "tambang_total": _bulat(kc.sum(axis=1).mean(), 1),
                                     "tambang": {sis.kelompok[g]: _bulat(kc[:, g].mean(), 2)
                                                 for g in range(len(kel)) if kc[:, g].mean() >= 0.05}}
        hp = {
            "baris": int(len(sis.c)), "jam_unik": int(n_jam), "jam_ditolak": sis.alasan_ditolak,
            "emisi": [{"kelompok": k.kunci, "wilayah": k.wilayah, "jenis": k.jenis,
                       "q_g_s": _bulat(q[g]), "q_kg_jam": _bulat(q[g] * 3.6, 2),
                       **{kk: vv for kk, vv in diag[g].items() if kk != "kelompok"}} for g, k in enumerate(kel)],
            "latar": {s["uid"]: _bulat(b[i], 1) for i, s in enumerate(stasiun)},
            "kontribusi": kontrib,
            "kecocokan_dalam_sampel": validasi.metrik(sis.c, pred, par["kriteria"]),
            "pembanding_tanpa_plume_dalam_sampel": validasi.metrik(sis.c, pembanding, par["kriteria"]),
        }
        if regional:
            hp["anomali_regional"] = [[int(j), _bulat(v, 1)] for j, v in zip(jam_u, r)]
            hp["uji_tahan_waktu"] = validasi.tahan_waktu_regional(sis, par["porsi_latih"])
            hp["uji_tahan_stasiun"] = validasi.tahan_stasiun_regional(sis, par["kriteria"])
        else:
            hp["uji_tahan_waktu"] = validasi.tahan_waktu(sis, par["porsi_latih"], par["kriteria"])
            hp["uji_tahan_stasiun"] = validasi.tahan_stasiun(sis, q, par["persentil_latar_tahan_stasiun"], par["kriteria"])
        hp["kelayakan_lapor"] = validasi.kelayakan_lapor(hp, regional)
        hasil["polutan"][pol] = hp
        log(f"{pol}: {len(sis.c)} baris, {time.time() - t:.0f} s, ditolak {sis.alasan_ditolak}")
    return hasil


def terapkan_sumber_angin(stasiun: list[dict], obs: dict, met: dict, par: dict):
    """Pilih angin per stasiun menurut parameter. Hasil: (cuaca, keterangan per stasiun)."""
    cfg = par.get("angin", {})
    putar = float(cfg.get("putar_era5_deg", 0.0) or 0.0)
    ket = {s["uid"]: "ERA5" + (f" (arah diputar {putar:+.0f}°)" if putar else "") for s in stasiun}
    if putar:                                   # koreksi bias arah ERA5 (scripts/dispersi_diagnosis_angin.py)
        met = {u: meteo.putar_arah(m, putar) for u, m in met.items()}
    if cfg.get("per_segmen"):                   # mode setara deck (parameter.setara_deck)
        pakai = cfg.get("sumber") == "aqms"
        met, n_aqms = meteo.angin_per_segmen(stasiun, met, obs, pakai)
        return met, {u: f"rata-rata segmen; AQMS {n_aqms[u]} jam, selain itu {k}" if pakai
                     else f"rata-rata segmen, {k}" for u, k in ket.items()}
    if cfg.get("sumber") != "aqms":
        return met, ket
    met = dict(met)
    for s in stasiun:
        kor = cfg.get("koreksi_arah_deg", {}).get(s["uid"])
        if kor is None or s["uid"] not in met:
            continue
        met[s["uid"]], n = meteo.pakai_angin_aqms(met[s["uid"]], obs.get(s["uid"], {}), kor,
                                                 cfg.get("tinggi_anemometer_aqms_m", 3.0),
                                                 par.get("utc_offset_jam", 8))
        if n:
            ket[s["uid"]] = f"AQMS ({n} jam, koreksi arah {meteo.teks_koreksi(kor)}), ERA5 untuk jam lain"
    return met, ket


def simpan(hasil: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(hasil, fh, ensure_ascii=False, indent=1, default=float)


def muat_hasil(path: Path | None = None) -> dict | None:
    p = Path(path) if path else parameter.DATA_DIR / "hasil_inversi.json"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def obs_dari_db(mulai: date, selesai: date, par: dict) -> dict[str, dict[int, dict]]:
    """Rata-rata per jam tiap stasiun dari basis data sensor (tanpa baris estimasi), jam yang
    kurang lengkap dibuang. Periode simulasi BELUM disaring (itu di jalankan_inversi)."""
    from app.db import get_hourly_pm

    t0 = int(datetime(mulai.year, mulai.month, mulai.day, tzinfo=timezone.utc).timestamp())
    t1 = int(datetime(selesai.year, selesai.month, selesai.day, tzinfo=timezone.utc).timestamp()) + 86400
    obs = {}
    if par.get("agregasi_blok_10_menit"):       # mode setara deck: ≥ 4 dari 6 blok 10 menit
        from app.db import get_blok10_pm
        from app.services.dispersi.ekspor_csv import jam_dari_blok
        for s in sumber.STASIUN:
            blok = get_blok10_pm(s["uid"], t0, t1)
            if blok:
                penuh = float(np.median([max(v["n"], v["nw"]) for v in blok.values()]))
                o = jam_dari_blok(blok, max(1, math.ceil(0.5 * penuh)))
                if o:
                    obs[s["uid"]] = o
        return obs
    for s in sumber.STASIUN:
        o = saring_kelengkapan(get_hourly_pm(s["uid"], t0, t1, angin=par.get("angin", {}).get("sumber") == "aqms"),
                               par["min_kelengkapan_jam"])
        if o:
            obs[s["uid"]] = o
    return obs


def jalankan_dari_db(mulai: date, selesai: date, n_boot: int | None = None, keluar: Path | None = None,
                     log=lambda *_: None) -> dict:
    """Data PM dari basis data sensor, angin dari ERA5. Disimpan ke `keluar`
    (bawaan DATA_DIR/hasil_inversi.json, yang dibaca peta)."""
    par = parameter.muat_parameter()
    obs = obs_dari_db(mulai, selesai, par)
    stasiun = [s for s in sumber.STASIUN if s["uid"] in obs]
    if not stasiun:
        raise ValueError("Tidak ada data PM di periode ini")
    met = {s["uid"]: meteo.ambil_era5(s["lat"], s["lon"], mulai, selesai, parameter.DATA_DIR / "cache_era5")
           for s in stasiun}
    hujan = meteo.muat_hujan_segmen(parameter.DATA_DIR / "hujan_per_jam.csv")
    path_sumber = parameter.DATA_DIR / "sumber.geojson"
    if not path_sumber.exists():
        raise ValueError("Peta sumber belum diimpor (scripts/dispersi_impor_sumber.py)")
    hasil = jalankan_inversi(stasiun, obs, met, hujan, sumber.muat_geojson(path_sumber), par, mulai, selesai,
                             n_boot=n_boot, log=log)
    hasil["sumber_data_sensor"] = "basis data (tanpa baris estimasi)"
    simpan(hasil, Path(keluar) if keluar else parameter.DATA_DIR / "hasil_inversi.json")
    return hasil
