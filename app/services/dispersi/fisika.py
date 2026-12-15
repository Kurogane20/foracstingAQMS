"""Fisika model dispersi v2.

Rumus utama adalah solusi analitik Ermak (1977) untuk plume Gaussian dengan
pengendapan gravitasi dan deposisi di permukaan, seperti dipakai Hosseini &
Stockie (2016) untuk inversi emisi debu. Bila kecepatan jatuh dan deposisi nol,
rumus ini kembali ke plume Gaussian baku dengan pantulan tanah. Rumus tenaga
ahli (plume miring tanpa pantulan) tetap tersedia lewat rumus="miring_tanpa_pantulan"
sebagai pembanding.

Satuan: jarak m, kecepatan m/s, Q g/s, keluaran µg/m³ per g/s.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import erfcx

G = 9.81                      # m/s²
R_UDARA = 287.05              # J/(kg·K)

# Koefisien Briggs (1973) daerah terbuka, ditabelkan Hanna, Briggs & Hosker (1982).
#   σy = a·x·(1 + 0,0001x)^-0,5 ;  σz = az·x·(1 + bz·x)^pz
_SY = {"A": 0.22, "B": 0.16, "C": 0.11, "D": 0.08, "E": 0.06, "F": 0.04}
_SZ = {"A": (0.20, 0.0, 0.0), "B": (0.12, 0.0, 0.0), "C": (0.08, 0.0002, -0.5),
       "D": (0.06, 0.0015, -0.5), "E": (0.03, 0.0003, -1.0), "F": (0.016, 0.0003, -1.0)}


# ── Partikel ────────────────────────────────────────────────────────────────

def viskositas_udara(t_kelvin: float) -> float:
    """Viskositas dinamis udara (Pa·s), rumus Sutherland."""
    return 1.458e-6 * t_kelvin ** 1.5 / (t_kelvin + 110.4)


def kecepatan_jatuh(diameter_um: float, densitas_kg_m3: float, t_kelvin: float = 300.15,
                    tekanan_pa: float = 101325.0) -> float:
    """Kecepatan jatuh Stokes (m/s): Vt = g·d²·(ρp − ρu) / (18·μ)."""
    d = diameter_um * 1e-6
    rho_u = tekanan_pa / (R_UDARA * t_kelvin)
    return G * d * d * (densitas_kg_m3 - rho_u) / (18.0 * viskositas_udara(t_kelvin))


# ── Stabilitas dan sebaran ──────────────────────────────────────────────────

def _kelas_rata(kelas: str, nilai: dict) -> float:
    return float(np.mean([nilai[k] for k in kelas]))


def sigma_y(kelas: str, x: np.ndarray) -> np.ndarray:
    """σy Briggs; kelas gabungan seperti "AB" memakai rata-rata kedua kelas."""
    if len(kelas) > 1:
        return np.mean([sigma_y(k, x) for k in kelas], axis=0)
    return _SY[kelas] * x * (1.0 + 1e-4 * x) ** -0.5


def sigma_z(kelas: str, x: np.ndarray) -> np.ndarray:
    if len(kelas) > 1:
        return np.mean([sigma_z(k, x) for k in kelas], axis=0)
    az, bz, pz = _SZ[kelas]
    return az * x * (1.0 + bz * x) ** pz


# Siang: metode Solar Radiation/Delta-T (SRDT), EPA-454/R-99-005 (2000), Tabel 6-7,
# bagian siang. Kolom radiasi (W/m²): ≥925, 675–925, 175–675, <175.
_SRDT_SIANG = [  # (batas atas angin m/s, [kelas per kolom radiasi])
    (2.0, ["A", "A", "B", "D"]),
    (3.0, ["A", "B", "C", "D"]),
    (5.0, ["B", "B", "C", "D"]),
    (6.0, ["C", "C", "D", "D"]),
    (math.inf, ["C", "D", "D", "D"]),
]


def kelas_stabilitas(u10: float, radiasi_wm2: float, awan_persen: float, siang: bool) -> str:
    """Kelas Pasquill–Gifford dari angin 10 m, radiasi matahari, dan tutupan awan.

    Siang memakai SRDT (radiasi). Malam memakai tabel Turner (1964): awan ≥ 4/8
    dianggap mendung. Angin di bawah 2 m/s pada malam hari diberi kelas F.
    """
    if siang:
        kol = 0 if radiasi_wm2 >= 925 else 1 if radiasi_wm2 >= 675 else 2 if radiasi_wm2 >= 175 else 3
        for batas, kelas in _SRDT_SIANG:
            if u10 < batas:
                return kelas[kol]
    mendung = awan_persen >= 50.0
    if u10 < 2.0:
        return "F"
    if u10 < 3.0:
        return "E" if mendung else "F"
    if u10 < 5.0:
        return "D" if mendung else "E"
    return "D"


# Tabel deck tenaga ahli (slide 20, _DAY di inversi_multisegmen_v0_9.py). Malamnya sama dengan tabel di atas.
_DECK_SIANG = [["A", "AB", "B", "C", "C"],          # ssrd ≥ 600 W/m²
               ["AB", "B", "BC", "CD", "D"],        # 300–600
               ["B", "C", "C", "D", "D"]]           # < 300


def kelas_stabilitas_deck(u: float, radiasi_wm2: float, awan_persen: float, siang: bool) -> str:
    """Kelas Pasquill menurut deck tenaga ahli; kelas antara ("AB") memakai rata-rata σ kedua kelas."""
    if not siang:
        return kelas_stabilitas(u, radiasi_wm2, awan_persen, False)
    kol = sum(u >= b for b in (2.0, 3.0, 5.0, 6.0))
    return _DECK_SIANG[0 if radiasi_wm2 >= 600 else 1 if radiasi_wm2 >= 300 else 2][kol]


def angin_di_ketinggian(u10: float, tinggi_m: float, kelas: str, eksponen: dict, u_min: float) -> float:
    """Profil hukum pangkat: u(H) = u10·(H/10)^p, dengan batas bawah u_min."""
    p = _kelas_rata(kelas, eksponen)
    return max(u10 * (max(tinggi_m, 1.0) / 10.0) ** p, u_min)


# ── Geometri ────────────────────────────────────────────────────────────────

def ke_koordinat_plume(d_timur: np.ndarray, d_utara: np.ndarray, arah_asal_deg: float):
    """Selisih (reseptor − sumber) dalam meter → (x searah angin, y menyamping).

    arah_asal_deg: arah datang angin meteorologis (0 = dari utara). Plume bergerak
    ke arah sebaliknya.
    """
    phi = math.radians((arah_asal_deg + 180.0) % 360.0)
    s, c = math.sin(phi), math.cos(phi)
    return d_timur * s + d_utara * c, d_timur * c - d_utara * s


# ── Rumus konsentrasi ───────────────────────────────────────────────────────

def konsentrasi_per_q(x, y, z: float, h, u, kelas: str, vs, vd, sy0, sz0,
                      rumus: str = "ermak") -> np.ndarray:
    """Kadar di (x, y, z) untuk sumber 1 g/s, dalam µg/m³.

    x, y, h, u, vs, vd, sy0, sz0 boleh skalar atau array (satu nilai per elemen
    sumber). Titik di belakang sumber (x ≤ 0) bernilai nol. σy0 dan σz0 adalah
    sebaran awal sumber volume/area, digabung secara kuadratik dengan σ Briggs.
    """
    x = np.asarray(x, dtype=float)
    out = np.zeros(np.broadcast(x, y, h, u, vs, vd, sy0, sz0).shape)
    m = x > 0.0
    if out.shape != x.shape:
        m = np.broadcast_to(m, out.shape)
    if not np.any(m):
        return out

    def ambil(v):
        return np.broadcast_to(np.asarray(v, dtype=float), out.shape)[m]

    xb, yb, hb, ub, vs, vd = ambil(x), ambil(y), ambil(h), ambil(u), ambil(vs), ambil(vd)
    sy = np.sqrt(sigma_y(kelas, xb) ** 2 + ambil(sy0) ** 2)
    sz = np.sqrt(sigma_z(kelas, xb) ** 2 + ambil(sz0) ** 2)
    u = ub
    lateral = np.exp(-0.5 * (yb / sy) ** 2) / (2.0 * math.pi * u * sy * sz)

    if rumus == "deck":
        # Script tenaga ahli (hitung_gaussian_plume, r = 0): x minimum 10 m, dan He dipotong ke 0 SETELAH
        # pengendapan, jadi sumbu plume tidak turun ke bawah tanah.
        xe = np.maximum(xb, 10.0)
        sy = np.sqrt(sigma_y(kelas, xe) ** 2 + ambil(sy0) ** 2)
        sz = np.sqrt(sigma_z(kelas, xe) ** 2 + ambil(sz0) ** 2)
        he = np.maximum(hb - vs * xe / u, 0.0)
        out[m] = (1e6 / (2.0 * math.pi * u * sy * sz) * np.exp(-0.5 * (yb / sy) ** 2)
                  * np.exp(-0.5 * ((z - he) / sz) ** 2))
        return out
    if rumus == "miring_tanpa_pantulan":
        vertikal = np.exp(-0.5 * ((z - hb + vs * xb / u) / sz) ** 2)
        out[m] = 1e6 * lateral * vertikal
        return out
    if rumus != "ermak":
        raise ValueError(f"rumus tidak dikenal: {rumus}")

    # Ermak (1977): K dari σz² = 2·K·x/u.
    k = sz * sz * u / (2.0 * np.maximum(xb, 1.0))
    w0 = vd - 0.5 * vs                      # ≥ 0,5·vs > 0 karena vd ≥ vs
    tilt = np.exp(-vs * (z - hb) / (2.0 * k) - vs * vs * sz * sz / (8.0 * k * k))
    zp, zm = z + hb, z - hb
    a = w0 * sz / (math.sqrt(2.0) * k) + zp / (math.sqrt(2.0) * sz)
    # exp(w0(z+H)/K + w0²σz²/2K²)·erfc(a) = erfcx(a)·exp(−(z+H)²/2σz²), stabil secara numerik
    serap = math.sqrt(2.0 * math.pi) * w0 * sz / k * erfcx(a) * np.exp(-0.5 * (zp / sz) ** 2)
    vertikal = np.exp(-0.5 * (zm / sz) ** 2) + np.exp(-0.5 * (zp / sz) ** 2) - serap
    out[m] = 1e6 * lateral * tilt * np.maximum(vertikal, 0.0)
    return out
