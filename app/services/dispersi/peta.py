"""Peta kenaikan kadar debu akibat tambang (µg/m³) dari laju emisi hasil inversi.

Peta hanya memuat sumbangan tambang. Latar stasiun dan anomali regional tidak
ditambahkan, karena keduanya tidak punya sebaran ruang yang diketahui di luar
lokasi stasiun (gaya laporan AERMOD: kenaikan dari sumber yang dimodelkan).

Dua pilihan `sertakan`:
  - "teridentifikasi": kadar (µg/m³) dari Q hasil inversi, hanya untuk kelompok yang
    teridentifikasi DAN bila model lolos gerbang kelayakan lapor. Selama gerbang gagal,
    peta kosong dengan peringatan.
  - "pola": POLA SEBARAN RELATIF (0–1), bukan kadar. Setiap kelompok sumber diberi laju
    emisi yang sama per luas permukaan aktif (jalan angkut: panjang × lebar jalan), sehingga
    peta hanya menunjukkan ke mana debu terbawa angin prakiraan. Hasil inversi tidak dipakai,
    jadi Q yang tidak terbatasi data (pernah ratusan g/s) tidak bisa lagi menghasilkan angka
    liar. "semua" (pilihan lama) diperlakukan sama dengan "pola".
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

from app.services.dispersi import fisika, meteo, parameter, sumber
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


# Fluks emisi seragam untuk peta pola (g/s per m² permukaan aktif). Nilainya tidak berpengaruh
# karena medan dinormalkan; dipilih supaya angka mentahnya sebanding dengan kadar nyata.
FLUKS_POLA = 1e-6


def q_pola(kelompok: list[Kelompok], par: dict) -> dict[str, dict]:
    """Q seragam per luas permukaan aktif untuk peta pola sebaran relatif."""
    sel = par["ukuran_sel_inversi_m"]
    out = {}
    for k in kelompok:
        luas_m2 = k.luas_ha * 1e4 + k.panjang_km * 1000.0 * par["lebar_jalan_m"] + k.titik * sel * sel
        if luas_m2 > 0:
            out[k.kunci] = {"q": luas_m2 * FLUKS_POLA, "status": "pola", "luas_aktif_ha": round(luas_m2 / 1e4, 1)}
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
                 ge: np.ndarray, gn: np.ndarray) -> tuple[np.ndarray, dict]:
    """Jumlah sumbangan semua kelompok terpakai pada satu jam cuaca."""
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
        puncak[k.kunci] = round(float(c.max()), 1)
    return total, puncak


def _peringatan_pola(hasil: dict | None) -> list[str]:
    w = ["Peta POLA SEBARAN RELATIF, bukan kadar: setiap sumber di peta klien dianggap melepas debu dengan laju "
         "yang sama per luas permukaan aktif (jalan angkut: panjang × lebar jalan). Hasil inversi tidak dipakai.",
         "Nilai 1 = titik paling pekat dalam rangkaian peta ini. Warna menunjukkan ke mana debu terbawa angin "
         "prakiraan, bukan seberapa tinggi kadarnya; tidak bisa dibandingkan dengan baku mutu.",
         "Hanya sumber dalam radius 5 km dari stasiun AQMS yang dipetakan."]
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
_KUNCI_INDUK = threading.Lock()
logger = logging.getLogger(__name__)


def _kunci_untuk(k: tuple) -> threading.Lock:
    with _KUNCI_INDUK:
        return _KUNCI.setdefault(k, threading.Lock())


def _buang_jam_lain(jam0: int) -> None:
    with _KUNCI_INDUK:
        for d in (_MEDAN, _CUACA, _KUNCI):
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
    q_pakai = q_pola(semua_kel, par) if pola else pilih_q(hasil, polutan, sertakan)
    kel = [k for k in semua_kel if k.kunci in q_pakai]
    dasar = {
        "versi": "dispersi-v2", "label": "pola" if pola else "indikatif", "polutan": polutan,
        "satuan": "relatif (0–1)" if pola else "µg/m³", "mode": mode, "sertakan": sertakan,
        "inversi": ({"dibuat": hasil.get("dibuat"), "periode": hasil["periode"], "model_latar": hasil.get("model_latar")}
                    if hasil else None),
        "kelompok": [{"kelompok": k, **v} for k, v in q_pakai.items()],
        "peringatan": _peringatan_pola(hasil) if pola else _peringatan(hasil, polutan, q_pakai, sertakan),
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
        jumlah, n, puncak_all = np.zeros(len(ge)), 0, {}
        for j in range(jam0 - 23 * 3600, jam0 + 3600, 3600):
            met_j = {u: c[j] for u, c in cuaca.items() if j in c}
            if not met_j:
                continue
            nilai, puncak = hitung_medan(kel, q_pakai, met_j, stasiun, proj, par, diam, ge, gn)
            jumlah += nilai
            n += 1
            for kk, v in puncak.items():
                puncak_all[kk] = max(puncak_all.get(kk, 0.0), v)
        if n:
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
    if pola and bingkai:
        # Normalkan terhadap titik terpekat di SELURUH rangkaian, supaya bingkai H+0..H+6 saling sebanding.
        gmax = max(float(b[2].max()) for b in bingkai)
        if gmax > 0:
            bingkai = [(lab, {**ex, "puncak_per_kelompok": {kk: round(v / gmax, 3)
                                                           for kk, v in ex["puncak_per_kelompok"].items()}},
                        nil / gmax) for lab, ex, nil in bingkai]
    return {"dasar": dasar, "lat": lat, "lon": lon, "bingkai": bingkai}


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
        kunci = (polutan, mode, sertakan, float(langkah_m), tuple(jam_ke_depan) if mode == "prakiraan" else (),
                 None if pola else hasil.get("dibuat"), _sidik_parameter(par), jam0)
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
