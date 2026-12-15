"""Parameter model dispersi v2 beserta dasar nilainya.

Setiap angka yang dipakai model ada di sini, tidak tersebar di kode. Nilai bawaan
bisa ditimpa file JSON (lihat `muat_parameter`), misalnya saat klien mengirim
tinggi alat atau hasil uji partikel. Setiap nilai yang masih asumsi dicatat di
`ASUMSI`, dan daftarnya ikut tercetak di setiap hasil inversi.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

DATA_DIR = Path(os.getenv("DISPERSI_DATA_DIR", Path(__file__).resolve().parents[3] / "data" / "dispersi"))

JENIS_SUMBER = ("pit", "jalan_angkut", "cpp_stockpile", "disposal")

BAWAAN: dict = {
    # ── Polutan: kolom sensor dan diameter wakil (µm) ────────────────────────
    # Diameter wakil 2,5/10/30 µm: nilai usulan yang disetujui tenaga ahli
    # (2026-11-13), dipakai sampai klien mengisi distribusi ukuran.
    "polutan": {
        "tsp":  {"kolom": "tsp",   "diameter_um": 30.0},
        "pm10": {"kolom": "pm_10", "diameter_um": 10.0},
        "pm25": {"kolom": "pm_25", "diameter_um": 2.5},
    },
    # ── Per jenis sumber ─────────────────────────────────────────────────────
    # Densitas: 2.500 kg/m³ tanah penutup/debu jalan, 1.400 kg/m³ batubara
    # (disetujui tenaga ahli). Tinggi pelepasan 3 m untuk semua sumber
    # (disetujui tenaga ahli; klien belum mengisi tinggi alat).
    # sigma_z0: sebaran vertikal awal. Jalan angkut mengikuti panduan EPA Haul
    # Road Workgroup (2012): puncak plume = 1,7 × tinggi kendaraan, tinggi
    # pelepasan = 0,5 × puncak plume, σz0 = puncak plume / 2,15. Dengan tinggi
    # pelepasan 3 m → puncak 6 m → σz0 ≈ 2,8 m. Sumber area lain: σz0 = H/2,15.
    "jenis": {
        "pit":           {"densitas_kg_m3": 2500.0, "tinggi_pelepasan_m": 3.0, "sigma_z0_m": 1.4},
        "jalan_angkut":  {"densitas_kg_m3": 2500.0, "tinggi_pelepasan_m": 3.0, "sigma_z0_m": 2.8},
        "cpp_stockpile": {"densitas_kg_m3": 1400.0, "tinggi_pelepasan_m": 3.0, "sigma_z0_m": 1.4},
        "disposal":      {"densitas_kg_m3": 2500.0, "tinggi_pelepasan_m": 3.0, "sigma_z0_m": 1.4},
    },
    # Lebar jalan angkut untuk σy0 = (lebar + 6 m) / 2,15 (EPA 2012).
    "lebar_jalan_m": 30.0,
    # σy0 sumber titik (crusher), setara volume bersisi ±10 m (10/4,3).
    "sigma_y0_titik_m": 2.3,
    # ── Diskretisasi ─────────────────────────────────────────────────────────
    "ukuran_sel_inversi_m": 50.0,
    "ukuran_sel_peta_m": 200.0,
    "spasi_jalan_m": 50.0,
    "radius_sumber_km": 5.0,        # fitur yang lebih jauh dari semua stasiun tidak dihitung Q-nya
    "jangkauan_maks_km": 15.0,      # kontribusi elemen di luar jarak ini diabaikan
    # Peta: sumbangan tiap kelompok dihitung untuk titik grid dalam jangkauan_peta_km dari kotak
    # kelompoknya; grid melebar tepi_peta_km dari elemen terluar. Uji 30 Nov 2026 (TSP, semua
    # sumber, rata-rata 24 jam): 10 km / 3 km memotong ekor 1–10 µg/m³ menjadi tepi lurus (kadar di
    # tepi grid sampai 13 µg/m³); 20 km / 12 km menyisakan ≤ 2,7 µg/m³ di tepi, waktu hitung ±2,8×.
    "jangkauan_peta_km": 20.0,
    "tepi_peta_km": 12.0,
    # Peta pola sebaran relatif: titik dengan nilai di bawah ini tidak dikirim. Sepertiga
    # ambang tampil web (0,01), supaya tepi isopleth punya gradien.
    "ambang_pola": 0.003,
    # Bobot peta pola per jenis sumber (proporsi emisi, jumlah 1 per polutan). None = tabel
    # Katestone (2011) di emisi_tipikal.py; isi bila klien mengirim data aktivitas.
    "porsi_emisi_pola": None,
    # Cuaca acuan peta pola: nilai 1 = kadar puncak medan pola pada cuaca ini, sehingga peta
    # antarjam dan antarhari bisa dibandingkan (>1 = penyebaran lebih buruk dari acuan).
    # Malam mendung, angin 10 m 4 m/s → stabilitas netral D (tabel Turner di fisika.py). Arah
    # angin diambil yang memberi puncak terbesar dari empat arah mata angin.
    "cuaca_acuan_pola": {"u10": 4.0, "awan": 100.0, "radiasi": 0.0, "siang": False,
                         "suhu_k": 300.0, "hujan": 0.0},
    # ── Faktor emisi (estimasi laju emisi dari data aktivitas, emisi_ap42.py) ─
    # Jalan tanah industri, US EPA AP-42 §13.2.2 (2006) pers. 1a dan Tabel 13.2.2-2:
    #   E (lb/VMT) = k · (s/12)^a · (W/3)^b, W = berat rata-rata kendaraan (short ton).
    # Kadar lanau 8,4%: Tabel 13.2.2-1, "Western surface coal mining, haul road to/from pit".
    # Tumpahan material, AP-42 §13.2.4 (2006) pers. 1:
    #   E (kg/Mg) = k · 0,0016 · (U/2,2)^1,3 / (M/2)^1,4, berlaku U 0,6–6,7 m/s dan M 0,25–4,8%.
    # Erosi angin lahan terbuka, AP-42 §11.9 Tabel 11.9-4: 0,85 Mg/ha/tahun (TSP); pengali
    # ukuran AP-42 §13.2.5: PM10 0,5, PM2,5 0,075.
    "faktor_emisi": {
        "jalan_k_lb_vmt": {"tsp": 4.9, "pm10": 1.5, "pm25": 0.15},
        "jalan_a": {"tsp": 0.7, "pm10": 0.9, "pm25": 0.9},
        "jalan_b": 0.45,
        "kadar_lanau_jalan_persen": 8.4,
        # Penyiraman tiap 1–2 jam (jadwal butir 5.5); 75% = penyiraman tingkat 2 (>2 L/m²/jam) di
        # panduan NPI Mining v3.1 (2012), 50% untuk tingkat 1.
        "efisiensi_penyiraman": 0.75,
        "truk_batubara": {"muatan_t": 40.0, "berat_kosong_t": 20.0},
        "truk_ob": {"muatan_t": 91.0, "berat_kosong_t": 72.0},   # kelas Komatsu HD785
        "densitas_ob_t_per_bcm": 2.1,                          # RKAB (butir 3.1)
        "tumpah_k": {"tsp": 0.74, "pm10": 0.35, "pm25": 0.053},
        # Batas atas rentang berlaku persamaan; kadar air batubara Berau sebenarnya jauh lebih tinggi,
        # sehingga nilai ini memberi emisi tumpahan yang cenderung terlalu tinggi.
        "kadar_air_persen": {"ob": 4.8, "batubara": 4.8},
        "jepit_kadar_air": True,
        # Permukaan basah setelah hujan: debu jalan, tumpahan, dan erosi angin site dianggap nol
        # selama hujan ARG ≥ ambang (0,254 mm, ambang hari hujan AP-42 §13.2.2) pada jam itu atau
        # dalam sekian jam sebelumnya.
        "jam_basah_setelah_hujan": 0,
        "ambang_hujan_basah_mm": 0.254,
        # Tumpahan OB: muat di pit, tumpah di disposal. Batubara: muat di pit, tumpah di ROM,
        # penanganan di stockpile/CPP (dua kali).
        "tumpah_ob": {"pit": 1, "disposal": 1},
        "tumpah_batubara": {"pit": 1, "cpp_stockpile": 2},
        # Debu jalan angkut OB (pit → disposal) dibagi ke pit dan disposal, karena jalan OB tidak
        # ada di peta jalan angkut klien (peta hanya memuat jalan angkut batubara).
        "porsi_jalan_ob": {"pit": 0.5, "disposal": 0.5},
        "erosi_angin_t_ha_tahun": 0.85,
        "fraksi_ukuran_erosi": {"tsp": 1.0, "pm10": 0.5, "pm25": 0.075},
        "erosi_angin_jenis": ["pit", "disposal", "cpp_stockpile"],
    },
    # ── Kalibrasi plume AP-42 terhadap AQMS (scripts/dispersi_uji_emisi.py) ───
    # Skala = Σ beda kadar terukur hilir–hulu / Σ beda plume model, dalam jam lokal yang sama, 13 stasiun.
    # Latih 4 Agu–30 Sep 2026, uji 1 Okt–3 Nov 2026 (uji 11 Des 2026, ERA5, hujan ARG penakar terdekat):
    # TSP α = 0,041; pada periode uji rasio beda terukur/model terkalibrasi 0,97 (9 dari 10 stasiun
    # positif). PM10 dan PM2,5: α negatif (tidak ada sinyal tambang yang terukur) → None, tidak dipetakan
    # sebagai kadar. Kelas paling stabil dibatasi E: dengan F (bawaan inversi) skala periode latih hanya
    # memperkirakan 31% beda periode uji; dengan D 6%.
    "kalibrasi_ap42": {
        "skala": {"tsp": 0.041, "pm10": None, "pm25": None},
        "kelas_paling_stabil": "E",
        "periode_latih": ["2026-08-04", "2026-09-30"],
        "periode_uji": ["2026-10-01", "2026-11-03"],
        # Metrik periode uji TSP (Chang & Hanna), model terkalibrasi + latar regional; latar saja: FB 0,037,
        # FAC2 0,538, NMSE 2,053, r 0,463.
        "uji_tsp": {"fb": -0.018, "fac2": 0.535, "nmse": 1.974, "r": 0.464, "rasio_kontras": 0.97},
    },
    # ── Reseptor ─────────────────────────────────────────────────────────────
    "tinggi_sensor_m": 2.0,         # asumsi; tinggi pasang AQMS belum terdokumentasi
    # ── Fisika ───────────────────────────────────────────────────────────────
    "rumus": "ermak",               # "ermak" (dengan pantulan & deposisi) atau "miring_tanpa_pantulan" (rumus tenaga ahli)
    "vd_min_m_s": 0.001,            # kecepatan deposisi kering minimum untuk partikel halus
    # Eksponen profil angin ISC3, daerah terbuka (dipakai juga di deck tim).
    "eksponen_angin": {"A": 0.07, "B": 0.07, "C": 0.10, "D": 0.15, "E": 0.35, "F": 0.55},
    "angin_min_m_s": 1.0,           # batas bawah u di tinggi sumber
    # ── Latar ────────────────────────────────────────────────────────────────
    # Kadar di semua stasiun naik-turun bersama (korelasi harian PM2.5 antar
    # stasiun median 0,68 pada Agu–Nov 2026). Model memakai latar tetap per stasiun
    # ditambah anomali regional per jam yang sama untuk semua stasiun.
    "latar_regional_per_jam": True,
    # ── Sumber angin ─────────────────────────────────────────────────────────
    # "era5": ERA5 di lokasi tiap stasiun. "aqms": angin sensor AQMS untuk stasiun
    # yang tercantum di koreksi_arah_deg (nilai koreksi orientasi sensor angin,
    # 0 bila sudah diperiksa benar); stasiun lain tetap ERA5. Pada Okt 2026 arah
    # angin AQMS antar stasiun berjarak 250–650 m berbeda 70–165°, sehingga
    # orientasi (penanda utara) tiap sensor angin ultrasonik 2D wajib diperiksa sebelum dipakai.
    # Nilai koreksi_arah_deg per stasiun: satu angka, atau daftar periode bila orientasi sensor berubah, mis.
    #   "AQI03S": [{"selesai": "2026-11-21", "derajat": -130}, {"mulai": "2026-11-24", "derajat": 10}]
    # (tanggal WITA, inklusif; jam di luar semua periode memakai ERA5). Contoh itu dugaan dari data: arah
    # AQ 03 S melompat ±150° antara 22 dan 23 Nov 2026. Jangan dipakai sebelum dicek di lapangan.
    # putar_era5_deg: koreksi bias arah angin model (ERA5 historis dan prakiraan Open-Meteo), searah jarum
    # jam. Diagnosis 12 Des 2026 (scripts/dispersi_diagnosis_angin.py): uji daya jelas paling baik pada +40°
    # di dua periode terpisah (4 Agu–3 Nov lokal; 4 Nov–6 Des server). Bawaan 0 sampai dikonfirmasi data angin
    # stasiun cuaca tambang (butir 4.2).
    "angin": {"sumber": "era5", "tinggi_anemometer_aqms_m": 3.0, "koreksi_arah_deg": {}, "putar_era5_deg": 0.0},
    # ── Penyaringan jam untuk inversi ────────────────────────────────────────
    "angin_tenang_m_s": 1.0,        # jam dengan u10 di bawah ini dikeluarkan (praktik model Gaussian EPA)
    "hujan_mm_per_jam": 0.5,        # jam ini atau jam sebelumnya ≥ nilai ini → dikeluarkan
    "jam_dikecualikan_lokal": [12], # peledakan 12.00–13.00 WITA (data klien 5.4)
    "utc_offset_jam": 8,            # WITA
    "min_kelengkapan_jam": 0.5,     # porsi menit valid minimum agar rata-rata per jam dipakai
    # ── Inversi dan diagnosis ────────────────────────────────────────────────
    "bootstrap_ulangan": 100,
    "min_jam_hilir": 100,           # Q dengan jam hilir angin lebih sedikit ditandai tidak teridentifikasi
    "ambang_hilir_relatif": 0.01,   # jam dihitung "hilir" bila a ≥ 1% dari a maksimum kelompok
    "korelasi_kolom_maks": 0.95,    # kolom A yang hampir kolinear → Q tidak bisa dipisahkan
    "ci_relatif_maks": 1.0,         # lebar CI95 / Q di atas ini → tidak teridentifikasi
    # ── Validasi ─────────────────────────────────────────────────────────────
    "porsi_latih": 2.0 / 3.0,       # uji tahan-waktu: 2/3 awal untuk menghitung, 1/3 akhir untuk menguji
    "persentil_latar_tahan_stasiun": 10,
    # Kriteria kinerja model dispersi untuk eksperimen lapangan (Chang & Hanna,
    # 2004). Ambang NMSE perlu dicek ulang ke naskah asli sebelum dikutip.
    "kriteria": {"fac2_min": 0.5, "fb_abs_maks": 0.3, "nmse_maks": 1.5},
    # ── Inversi per jam per segmen (metode tenaga ahli, inversi_jam.py) ─────
    # Nilai mengikuti CONFIG inversi_multisegmen_v0_9.py. Sebaran ukuran = EPA kategori 3 (slide 23 deck
    # "Mekanisme Model Inversi"): diameter µm, fraksi massa. Rumus tanpa pantulan tanah = r 0 di script.
    "inversi_jam": {
        "rumus": "miring_tanpa_pantulan",
        # Tinggi plume mengikuti medan (dem.py) bila data/dispersi/dem.npz ada; seperti script tenaga ahli.
        "pakai_dem": True,
        # Algoritme open pit EPA ISC3/AERMOD (openpit.py) untuk sumber pit; butuh DEM yang memuat dasar pit.
        "openpit": True,
        "psd": {"tsp": [[1.44, 0.15], [4.37, 0.19], [8.08, 0.17], [12.04, 0.49]],
                "pm10": [[1.44, 0.294], [3.82, 0.294], [7.64, 0.412]],
                "pm25": [[0.58, 0.267], [1.53, 0.467], [2.25, 0.267]]},
        "min_A_ug_m3_per_g_s": 1.0,
        "latar_tetap_ug_m3": {"tsp": 18.5, "pm10": 18.5, "pm25": 18.5},
        "joint_min_dof": 1,
        "joint_maks_cond": 1000.0,
        "alpha_rentang": [0.001, 100.0],
        "alpha_langkah": 40,
        "maks_residu_relatif": 0.10,
        "pastikan_semua_aktif": True,
        "trim_persen": 5.0,
        # Q tetap dalam jendela sepanjang ini (jam): 1 = per jam (script tenaga ahli), 24 = per hari WITA,
        # 168 = per minggu. Latar tetap per jam.
        "jendela_jam": 1,
        "qc": {"batas_tsp_ug_m3": 5000.0, "k": 5.0, "min_ug_m3": 300.0},
        # Q dipetakan sebagai kadar hanya bila latar + Q lebih tepat daripada latar saja di stasiun yang
        # disisihkan: batas bawah CI95 (bootstrap per hari) perbaikan galat absolut rata-rata > 0.
        "uji": {"ulangan_bootstrap": 1000, "min_baris": 200},
        # Peta rata-rata 24 jam tertinggi selama periode inversi (max_24h script, untuk baku mutu 24 jam).
        # Hanya untuk segmen yang lolos uji, kecuali dipaksa (scripts/dispersi_inversi_jam.py --paksa-maks-24j).
        "maks_24j": {"hitung": True, "min_jam_harian": 18, "langkah_saring_m": 1000.0, "langkah_m": 300.0,
                     "kandidat": 3, "tepi_km": 5.0, "ambang_ug_m3": 1.0},
    },
}

# Nilai yang masih asumsi. Dicetak di setiap hasil supaya tidak terbaca sebagai fakta.
ASUMSI: dict = {
    "inversi_jam.psd": "EPA kategori 3 dari deck tenaga ahli, satu sebaran untuk semua jenis sumber; belum dari uji "
                       "laboratorium klien (butir 3.2 'tidak tersedia')",
    "inversi_jam.latar_tetap_ug_m3": "18,5 µg/m³ dari script tenaga ahli, sama untuk semua polutan; dipakai bila tidak "
                                     "ada sensor bersih",
    "inversi_jam.pakai_dem": "terrain-following saja (He = H + z_sumber − z_reseptor ≥ 0); bukit tidak menahan plume; "
                             "DEMNAS + Copernicus GLO-30 adalah model permukaan (pohon ikut terbaca)",
    "inversi_jam.openpit": "OPENPIT ISC3/AERMOD (α 0,029; Ae dari kedalaman relatif); pit tidak beraturan didekati "
                           "dengan L·W = luas dan sumbu dari sebaran elemen; bagian hulu seluas Ae dari elemen pit",
    "inversi_jam.rumus": "tanpa pantulan tanah (r = 0) mengikuti script tenaga ahli; masih perlu konfirmasi ahli",
    "polutan.*.diameter_um": "nilai usulan disetujui tenaga ahli; menunggu distribusi ukuran dari klien (butir 3.1)",
    "jenis.*.densitas_kg_m3": "nilai usulan disetujui tenaga ahli; menunggu isian klien (butir 3.1)",
    "jenis.*.tinggi_pelepasan_m": "nilai usulan disetujui tenaga ahli; menunggu tinggi alat dari klien (butir 2.1–2.4)",
    "lebar_jalan_m": "asumsi umum jalan angkut tambang; belum dikonfirmasi klien",
    "tinggi_sensor_m": "asumsi; tinggi pasang AQMS belum terdokumentasi",
    "porsi_emisi_pola": "bobot peta pola dari inventaris tambang batubara NSW (Katestone 2011); pemetaan "
                        "kegiatan ke jenis sumber asumsi; menunggu data aktivitas klien (butir 5.2, 5.5)",
    "faktor_emisi.kadar_lanau_jalan_persen": "nilai tipikal AP-42 tambang batubara AS bagian barat; belum diuji di jalan Berau",
    "faktor_emisi.truk_*": "muatan dan berat kosong perkiraan kelas truk; menunggu spesifikasi berat dari klien",
    "faktor_emisi.efisiensi_penyiraman": "dari jadwal penyiraman (rencana, bukan realisasi) dan tabel NPI",
    "faktor_emisi.kadar_air_persen": "batas atas rentang AP-42; kadar air sebenarnya lebih tinggi → emisi tumpahan terlalu tinggi",
    "faktor_emisi.erosi_angin_t_ha_tahun": "faktor tambang AS beriklim kering; kemungkinan terlalu tinggi untuk iklim basah Berau",
    "faktor_emisi.aktivitas": "produksi bulanan per site (butir 5.3) dibagi rata ke semua jam; ritase per jam belum ada",
    "faktor_emisi.tidak_dihitung": "bulldozer, grader, pengeboran, peledakan, dan erosi angin di jalan belum dihitung",
    "kalibrasi_ap42.skala": "dari satu periode 3 bulan (musim kemarau ke awal hujan) dan angin ERA5; perlu diuji "
                            "ulang tiap ada data baru, terutama musim hujan penuh",
}


# ── Mode setara deck ────────────────────────────────────────────────────────
# Penimpa agar inversi per jam mengikuti deck "Mekanisme Model Inversi Emisi Debu" (inversi_multisegmen_v0_9)
# pada model plume dan cuaca. Yang tetap berbeda: peta sumber klien per segmen × jenis (bukan 26 poligon KML),
# jalan = garis tengah dengan σy0 selebar jalan (bukan poligon), DEM gabungan, penyaringan periode bukan hasil
# ukur (mutu_data), dan "sensor terpapar" dari A ≥ min_A (deck: 2σy dan ≤ 3 km).
SETARA_DECK: dict = {
    "angin": {"sumber": "aqms", "per_segmen": True, "putar_era5_deg": 0.0},        # slide 13
    "angin_tenang_m_s": 0.0,                                                       # jam tenang tidak dibuang
    "angin_min_m_s": 0.5,                                                          # slide 19
    "eksponen_angin": {k: 0.0 for k in "ABCDEF"},                                  # U dipakai langsung
    "hujan_mm_per_jam": 1e9,                                                       # jam hujan tidak dibuang
    "jam_dikecualikan_lokal": [],                                                  # jam peledakan tidak dibuang
    "skema_stabilitas": "deck",                                                    # slide 20
    "sebaran_awal": False,                                                         # petak = titik
    "ukuran_sel_inversi_m": 20.0, "spasi_jalan_m": 20.0,                           # titik perlu petak lebih rapat
    "agregasi_blok_10_menit": True,                                                # slide 12: ≥ 4 dari 6 blok
    "jenis": {"pit": {"densitas_kg_m3": 2320.0}, "jalan_angkut": {"densitas_kg_m3": 1250.0},       # slide 23
              "cpp_stockpile": {"densitas_kg_m3": 1300.0}, "disposal": {"densitas_kg_m3": 1706.0}},
    "inversi_jam": {"rumus": "deck", "openpit": False, "jendela_jam": 1},
}


def setara_deck(par: dict, angin_aqms: bool = True) -> dict:
    """Parameter mode setara deck. angin_aqms=False: ERA5 saja, tetap dirata-rata per segmen."""
    p = _gabung(par, SETARA_DECK)
    if not angin_aqms:
        p["angin"]["sumber"] = "era5"
    return p


def _gabung(dasar: dict, timpa: dict) -> dict:
    hasil = copy.deepcopy(dasar)
    for k, v in timpa.items():
        if isinstance(v, dict) and isinstance(hasil.get(k), dict):
            hasil[k] = _gabung(hasil[k], v)
        else:
            hasil[k] = v
    return hasil


def muat_parameter(path: str | os.PathLike | None = None) -> dict:
    """Parameter bawaan, ditimpa isi `path` atau DATA_DIR/parameter.json bila ada.

    File penimpa cukup memuat kunci yang berubah, misalnya
    {"jenis": {"jalan_angkut": {"tinggi_pelepasan_m": 4.2}}}.
    """
    p = Path(path) if path else DATA_DIR / "parameter.json"
    if p.exists():
        with open(p, encoding="utf-8") as fh:
            return _gabung(BAWAAN, json.load(fh))
    return copy.deepcopy(BAWAAN)
