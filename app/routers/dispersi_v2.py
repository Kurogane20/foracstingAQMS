"""Endpoint model dispersi v2: laju emisi hasil inversi dan peta kadar absolut.

Endpoint lama (/dispersion/*) tidak diubah. Semua keluaran v2 berlabel
"indikatif" dan menyertakan status identifikasi tiap sumber, daftar asumsi, dan
peringatan, sehingga klien tidak bisa membaca angka tanpa konteksnya.
"""
import asyncio
from datetime import date, timedelta
from typing import Literal, Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.auth import require_api_key
from app.services.dispersi import angin_grid, inversi_jam, kualitas_udara_grid, jalankan, lapisan, parameter, peta

router = APIRouter(prefix="/dispersi/v2", tags=["dispersi v2"], dependencies=[Depends(require_api_key)])

Polutan = Literal["tsp", "pm10", "pm25"]


def _hasil_atau_404() -> dict:
    hasil = jalankan.muat_hasil()
    if hasil is None:
        raise HTTPException(status_code=404, detail="Belum ada hasil inversi. Jalankan POST /dispersi/v2/inversi.")
    return hasil


def _hasil_jam_atau_404() -> dict:
    hasil = inversi_jam.muat_hasil()
    if hasil is None:
        raise HTTPException(status_code=404,
                            detail="Belum ada hasil inversi per jam. Jalankan POST /dispersi/v2/inversi-jam.")
    return hasil


@router.get("/status")
async def status():
    """Kesiapan data dan ringkasan hasil inversi terakhir."""
    d = parameter.DATA_DIR
    hasil = jalankan.muat_hasil()
    ringkas = None
    if hasil:
        ringkas = {
            "dibuat": hasil.get("dibuat"), "periode": hasil["periode"], "model_latar": hasil.get("model_latar"),
            "teridentifikasi": {
                pol: f"{sum(1 for e in hp.get('emisi', []) if e.get('status') == 'teridentifikasi')}"
                     f" dari {len(hp.get('emisi', []))}"
                for pol, hp in hasil["polutan"].items()
            },
            "layak_lapor": {pol: (hp.get("kelayakan_lapor") or {}).get("layak", False)
                            for pol, hp in hasil["polutan"].items()},
        }
    return {
        "peta_sumber": (d / "sumber.geojson").exists(),
        "hujan_arg": (d / "hujan_per_jam.csv").exists(),
        "parameter_penimpa": (d / "parameter.json").exists(),
        "hasil_inversi": ringkas,
        "hasil_inversi_jam": (lambda h: None if h is None else {
            "dibuat": h.get("dibuat"), "periode": h["periode"],
            "layak_lapor": {pol: (hp.get("kelayakan_lapor") or {}).get("layak", False)
                            for pol, hp in h["polutan"].items()}})(inversi_jam.muat_hasil()),
        "asumsi": parameter.ASUMSI,
    }


@router.get("/emisi")
async def emisi(polutan: Optional[Polutan] = None, sertakan_regional: bool = False):
    """Laju emisi tiap kelompok sumber (g/s dan kg/jam) beserta status identifikasi dan validasi."""
    hasil = _hasil_atau_404()
    pol_list = [polutan] if polutan else list(hasil["polutan"])
    keluaran = {}
    for p in pol_list:
        hp = dict(hasil["polutan"].get(p) or {})
        if not sertakan_regional:
            hp.pop("anomali_regional", None)
        keluaran[p] = hp
    return {
        "label": "indikatif",
        "periode": hasil["periode"], "dibuat": hasil.get("dibuat"),
        "model_latar": hasil.get("model_latar"), "sumber_angin": hasil.get("sumber_angin"),
        "sumber_hujan": hasil.get("sumber_hujan"), "asumsi": hasil.get("asumsi"),
        "kelompok": hasil.get("kelompok"), "stasiun": hasil.get("stasiun"),
        "cek_data": hasil.get("cek_data"), "polutan": keluaran,
    }


class PetaRequest(BaseModel):
    polutan: Polutan = "pm25"
    # "maks_24j": rata-rata 24 jam tertinggi selama periode inversi (hanya sertakan="inversi_jam[_indikatif]").
    mode: Literal["prakiraan", "24_jam", "maks_24j"] = "prakiraan"
    jam_ke_depan: list[int] = Field(default_factory=lambda: list(range(7)))
    # "pola": pola sebaran relatif 0–1 tanpa hasil inversi. "semua" = nama lama, diperlakukan sebagai "pola".
    # "estimasi": kenaikan kadar terkalibrasi dari faktor emisi AP-42 (saat ini hanya TSP).
    # "inversi_jam": kadar dari Q wakil inversi per jam per segmen (metode tenaga ahli), bila lolos uji.
    # "inversi_jam_indikatif": sama, tetapi selama belum lolos uji memetakan semua segmen, ditandai indikatif.
    sertakan: Literal["teridentifikasi", "pola", "estimasi", "inversi_jam", "inversi_jam_indikatif",
                      "semua"] = "teridentifikasi"
    langkah_m: float = Field(default=300.0, ge=100.0, le=2000.0)
    ambang_ug: float = Field(default=1.0, ge=0.0)
    # False: jawab 202 bila peta jam ini belum dihitung (hitungan dimulai di latar) daripada menunggu
    # ±60 dtk. Web memakai False dan mencoba lagi.
    tunggu: bool = True


@router.get("/sumber")
async def peta_sumber():
    """Peta sumber debu klien (GeoJSON, disederhanakan ±3 m) dengan kelompok inversi, status
    identifikasi tiap polutan (tanpa laju emisi), dan kedalaman pit dari kontur bila sudah diimpor."""
    try:
        return await asyncio.to_thread(lapisan.peta_sumber)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/kontur")
async def kontur_pit():
    """Kontur pit ringkas untuk tampilan (GeoJSON, satu MultiLineString per elevasi)."""
    try:
        return await asyncio.to_thread(lapisan.kontur)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/angin-grid")
async def grid_angin(jam_maks: int = 6):
    """Grid angin prakiraan (u, v m/s, arah bertiup) jam sekarang s.d. H+jam_maks untuk animasi peta.

    Satu permintaan multi-titik ke Open-Meteo per jam (disimpan); arah diputar angin.putar_era5_deg."""
    if jam_maks < 0 or jam_maks > 47:
        raise HTTPException(status_code=422, detail="jam_maks harus 0–47")
    try:
        return await asyncio.to_thread(angin_grid.grid_prakiraan, list(range(jam_maks + 1)))
    except (httpx.HTTPError, ValueError) as e:
        raise HTTPException(status_code=502, detail=f"Grid angin tidak bisa diambil: {e}")


@router.get("/kualitas-udara-grid")
async def grid_kualitas_udara(jam_maks: int = 6):
    """Grid PM10/PM2.5 regional model CAMS (rata-rata 24 jam ke belakang per jam bingkai) untuk peta indeks.

    Latar regional saja: model tidak memuat sumber debu tambang."""
    if jam_maks < 0 or jam_maks > 47:
        raise HTTPException(status_code=422, detail="jam_maks harus 0–47")
    try:
        return await asyncio.to_thread(kualitas_udara_grid.grid_prakiraan, list(range(jam_maks + 1)))
    except (httpx.HTTPError, ValueError) as e:
        raise HTTPException(status_code=502, detail=f"Grid kualitas udara tidak bisa diambil: {e}")


@router.post("/peta")
async def buat_peta(body: PetaRequest):
    """Peta untuk jam sekarang s.d. H+6 atau rata-rata 24 jam terakhir.

    sertakan="teridentifikasi": kenaikan kadar akibat tambang (µg/m³) dari hasil inversi.
    sertakan="pola": pola sebaran relatif 0–1 (bukan kadar), tidak memakai hasil inversi.
    sertakan="estimasi": estimasi kenaikan kadar (µg/m³) dari faktor emisi AP-42 dan data produksi,
    dikalikan faktor kalibrasi terhadap AQMS; hanya polutan yang sudah terkalibrasi (TSP), lainnya 422.
    sertakan="inversi_jam": kadar dari inversi per jam per segmen (metode tenaga ahli); hanya segmen yang
    lolos uji stasiun disisihkan, selain itu peta kosong dengan peringatan.
    sertakan="inversi_jam_indikatif": selama belum lolos uji, semua segmen yang punya Q dipetakan dan
    ditandai indikatif (label, peringatan, "indikatif": true); mode maks_24j memakai hasil paksaan.
    """
    if any(h < 0 or h > 47 for h in body.jam_ke_depan):
        raise HTTPException(status_code=422, detail="jam_ke_depan harus 0–47")
    if body.sertakan == "teridentifikasi":
        _hasil_atau_404()
    if body.sertakan in ("inversi_jam", "inversi_jam_indikatif"):
        _hasil_jam_atau_404()
    try:
        if not body.tunggu:
            hasil = await asyncio.to_thread(peta.peta_atau_hitung_latar, body.polutan, body.jam_ke_depan,
                                            body.sertakan, body.langkah_m, body.ambang_ug, body.mode)
            if hasil is None:
                return JSONResponse(status_code=202, content={
                    "status": "dihitung", "detail": "Peta sedang dihitung; coba lagi dalam ±1 menit."})
            return hasil
        return await asyncio.to_thread(
            peta.peta_prakiraan, body.polutan, body.jam_ke_depan, body.sertakan,
            body.langkah_m, body.ambang_ug, body.mode)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


class InversiRequest(BaseModel):
    mulai: Optional[date] = None
    selesai: Optional[date] = None
    bootstrap: int = Field(default=100, ge=0, le=500)


@router.post("/inversi")
async def jalankan_inversi(body: InversiRequest):
    """Hitung ulang laju emisi dari data sensor di basis data dan angin ERA5. Berat: beberapa menit.

    Bawaan periode: 92 hari yang berakhir 6 hari lalu (arsip ERA5 tertinggal ±5 hari).
    """
    selesai = body.selesai or (date.today() - timedelta(days=6))
    mulai = body.mulai or (selesai - timedelta(days=91))
    if mulai >= selesai:
        raise HTTPException(status_code=422, detail="mulai harus sebelum selesai")
    try:
        hasil = await asyncio.to_thread(jalankan.jalankan_dari_db, mulai, selesai, body.bootstrap)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return {
        "periode": hasil["periode"], "dibuat": hasil["dibuat"],
        "teridentifikasi": {
            pol: [e["kelompok"] for e in hp.get("emisi", []) if e.get("status") == "teridentifikasi"]
            for pol, hp in hasil["polutan"].items()
        },
        "kelayakan_lapor": {pol: hp.get("kelayakan_lapor") for pol, hp in hasil["polutan"].items()},
    }


@router.get("/inversi-jam")
async def hasil_inversi_jam(per_jam: bool = False, setara_deck: bool = False):
    """Hasil inversi per jam per segmen (metode tenaga ahli): Q wakil dan sebarannya per kelompok sumber,
    status tiap segmen, dan uji daya jelas (latar + Q vs latar saja di stasiun yang disisihkan).
    per_jam=true menyertakan Q tiap jam (besar). setara_deck=true: hasil mode yang mengikuti deck tenaga
    ahli (parameter.SETARA_DECK), untuk pembanding; peta tidak memakainya."""
    if setara_deck:
        hasil = inversi_jam.muat_hasil(parameter.DATA_DIR / inversi_jam.BERKAS_HASIL_DECK)
        if hasil is None:
            raise HTTPException(status_code=404, detail="Belum ada hasil mode setara deck. Jalankan "
                                                        "POST /dispersi/v2/inversi-jam?setara_deck=true.")
        return inversi_jam.ringkasan(hasil, per_jam)
    return inversi_jam.ringkasan(_hasil_jam_atau_404(), per_jam)


@router.post("/inversi-jam")
async def jalankan_inversi_jam(body: InversiRequest, setara_deck: bool = False):
    """Hitung ulang inversi per jam per segmen dari basis data sensor dan angin ERA5.

    Bawaan periode sama dengan /inversi: 92 hari yang berakhir 6 hari lalu. Parameter bootstrap diabaikan.
    """
    selesai = body.selesai or (date.today() - timedelta(days=6))
    mulai = body.mulai or (selesai - timedelta(days=91))
    if mulai >= selesai:
        raise HTTPException(status_code=422, detail="mulai harus sebelum selesai")
    try:
        hasil = await asyncio.to_thread(inversi_jam.jalankan_dari_db, mulai, selesai, setara_deck=setara_deck)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return {"periode": hasil["periode"], "dibuat": hasil["dibuat"],
            "kelayakan_lapor": {pol: hp.get("kelayakan_lapor") for pol, hp in hasil["polutan"].items()}}
