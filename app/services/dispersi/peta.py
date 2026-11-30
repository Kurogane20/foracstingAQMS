"""Peta kenaikan kadar debu akibat tambang (µg/m³) dari laju emisi hasil inversi.

Peta hanya memuat sumbangan tambang. Latar stasiun dan anomali regional tidak
ditambahkan, karena keduanya tidak punya sebaran ruang yang diketahui di luar
lokasi stasiun (gaya laporan AERMOD: kenaikan dari sumber yang dimodelkan).

Dua pilihan `sertakan`:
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
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import threading
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np

from app.services.dispersi import emisi_tipikal, fisika, meteo, parameter, sumber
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
    seg = int(k.kunci.split(":")[0].replace("segmen", ""))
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
                        par: dict, jangkauan_m: float) -> np.ndarray:
    """Kadar di titik grid untuk kelompok k yang melepas 1 g/s (µg/m³)."""
    out = np.zeros(len(ge))
    m = ((ge >= k.timur.min() - jangkauan_m) & (ge <= k.timur.max() + jangkauan_m) &
         (gn >= k.utara.min() - jangkauan_m) & (gn <= k.utara.max() + jangkauan_m))
    if not m.any():
        return out
    pe, pn = ge[m], gn[m]
    kelas = met["kelas"]
    vs = fisika.kecepatan_jatuh(diameter_um, par["jenis"][k.jenis]["densitas_kg_m3"], met["suhu_k"])
    vd = max(vs, par["vd_min_m_s"])
    u = fisika.angin_di_ketinggian(met["u10"], float(k.h[0]), kelas, par["eksponen_angin"], par["angin_min_m_s"])
    acc = np.zeros(len(pe))
    potong = max(1, MAKS_PASANGAN // max(len(pe), 1))
    for a in range(0, len(k.bobot), potong):
        b = slice(a, a + potong)
        x, y = fisika.ke_koordinat_plume(pe[:, None] - k.timur[None, b], pn[:, None] - k.utara[None, b], met["arah"])
        c = fisika.konsentrasi_per_q(x, y, par["tinggi_sensor_m"], k.h[None, b], u, kelas, vs, vd,
                                     k.sy0[None, b], k.sz0[None, b], rumus=par["rumus"])
        acc += (c * k.bobot[None, b]).sum(axis=1)
    out[m] = acc
    return out


def hitung_medan(kelompok: list[Kelompok], q_pakai: dict[str, dict], met_per_uid: dict[str, dict],
                 stasiun: list[dict], proj: sumber.Proyeksi, par: dict, diameter_um: float,
                 ge: np.ndarray, gn: np.ndarray, per_kelompok: dict | None = None) -> tuple[np.ndarray, dict]:
    """Jumlah sumbangan semua kelompok terpakai pada satu jam cuaca.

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
                                                        par.get("jangkauan_peta_km", 20.0) * 1000.0)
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
    return out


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
    pola = sertakan == "pola"
    stasiun = hasil["stasiun"] if hasil else [{k: s[k] for k in ("uid", "nama", "lat", "lon", "segmen", "site")}
                                              for s in sumber.STASIUN]
    semua_kel = kelompok_peta(fitur, par, stasiun, proj)
    q_pakai = q_pola(semua_kel, par, polutan) if pola else pilih_q(hasil, polutan, sertakan)
    kel = [k for k in semua_kel if k.kunci in q_pakai]
    dasar = {
        "versi": "dispersi-v2", "label": "pola" if pola else "indikatif", "polutan": polutan,
        "satuan": "relatif terhadap cuaca acuan" if pola else "µg/m³", "mode": mode, "sertakan": sertakan,
        "inversi": ({"dibuat": hasil.get("dibuat"), "periode": hasil["periode"], "model_latar": hasil.get("model_latar")}
                    if hasil else None),
        "kelompok": [{"kelompok": k, **v} for k, v in q_pakai.items()],
        "peringatan": _peringatan_pola(hasil, par, polutan) if pola else _peringatan(hasil, polutan, q_pakai, sertakan),
        "asumsi": (hasil or {}).get("asumsi") or parameter.ASUMSI,
    }
    if not kel:
        return {"dasar": dasar, "bingkai": []}

    diam = par["polutan"][polutan]["diameter_um"]
    if cuaca is None:
        perlu = {_stasiun_wakil(k, stasiun, proj)["uid"] for k in kel}
        cuaca = _cuaca_stasiun(stasiun, perlu, jam0, pakai_simpanan)
    ge, gn = grid_untuk(kel, langkah_m, par.get("tepi_peta_km", 12.0) * 1000.0)
    lat, lon = proj.ke_derajat(ge, gn)

    bingkai = []
    if mode == "24_jam":
        jumlah, n, per_kel = np.zeros(len(ge)), 0, {}
        for j in range(jam0 - 23 * 3600, jam0 + 3600, 3600):
            met_j = {u: c[j] for u, c in cuaca.items() if j in c}
            if not met_j:
                continue
            nilai, _ = hitung_medan(kel, q_pakai, met_j, stasiun, proj, par, diam, ge, gn, per_kelompok=per_kel)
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
            nilai, puncak = hitung_medan(kel, q_pakai, met_j, stasiun, proj, par, diam, ge, gn)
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


def _kunci_medan(polutan: str, mode: str, sertakan: str, langkah_m: float, jam_ke_depan: list[int],
                 hasil: dict | None, par: dict, jam0: int) -> tuple:
    """Kunci simpanan medan; jam (UTC) di posisi terakhir (lihat _buang_jam_lain)."""
    return (polutan, mode, sertakan, float(langkah_m), tuple(jam_ke_depan) if mode == "prakiraan" else (),
            None if sertakan == "pola" else (hasil or {}).get("dibuat"), _sidik_parameter(par), jam0)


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
    pakai_simpanan = hasil is None and fitur is None and cuaca is None and sekarang is None
    hasil = hasil or jalankan.muat_hasil()
    if pola:
        if polutan not in par["polutan"]:
            raise ValueError(f"Polutan {polutan} tidak dikenal")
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
    par = parameter.muat_parameter()
    jam_ke_depan = list(jam_ke_depan) if jam_ke_depan is not None else list(range(7))
    hasil = None if sertakan == "pola" else jalankan.muat_hasil()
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
PRAHITUNG_SERTAKAN = ("teridentifikasi", "pola")


def prahitung(langkah_m: float = 300.0) -> int:
    """Isi simpanan jam berjalan. Peta kadar untuk polutan hasil inversi; peta pola untuk semua polutan
    (tidak butuh hasil inversi). Hasil: jumlah kombinasi."""
    from app.services.dispersi import jalankan

    hasil = jalankan.muat_hasil()
    tugas = [(pol, "pola") for pol in parameter.muat_parameter()["polutan"]]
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
