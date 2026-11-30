"""Lapisan tampilan peta web: peta sumber debu klien dan kontur pit.

Peta sumber diberi keterangan dari hasil inversi (kelompok dan status identifikasi tiap polutan,
tanpa laju emisi) dan dari topografi_pit.json (kedalaman pit, bila sudah diimpor). Kontur adalah
berkas ringkas hasil scripts/dispersi_impor_kontur.py. Keduanya disimpan di memori sampai berkas
sumbernya berubah.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

from app.services.dispersi import jalankan, parameter, sumber
from app.services.dispersi.topografi import sederhanakan

TOLERANSI_DERAJAT = 3e-5     # ±3 m: penyederhanaan geometri untuk tampilan
DESIMAL = 5                  # ±1 m

_KUNCI_TERPAKAI: dict[str, tuple] = {}
_SIMPANAN: dict[str, dict] = {}
_KUNCI = threading.Lock()


def _sidik(*berkas: Path) -> tuple:
    return tuple(p.stat().st_mtime_ns if p.exists() else None for p in berkas)


def _muat_json(p: Path) -> dict | None:
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def _ringkas(koord, jenis: str):
    if jenis == "Point":
        return [round(koord[0], DESIMAL), round(koord[1], DESIMAL)]
    if jenis in ("LineString",):
        return [[round(x, DESIMAL), round(y, DESIMAL)] for x, y in sederhanakan(np.asarray(koord, float), TOLERANSI_DERAJAT)]
    if jenis in ("Polygon", "MultiLineString"):
        return [_ringkas(c, "LineString") for c in koord]
    if jenis == "MultiPolygon":
        return [_ringkas(c, "Polygon") for c in koord]
    return koord


def _susun_sumber(berkas_sumber: Path, hasil: dict | None, topo: dict | None, par: dict) -> dict:
    fitur = sumber.muat_geojson(berkas_sumber)
    kelompok = {}
    for k in (hasil or {}).get("kelompok", []):
        for nama in k.get("fitur", []):
            kelompok[nama] = k
    emisi = {pol: {e["kelompok"]: e for e in hp.get("emisi", [])}
             for pol, hp in (hasil or {}).get("polutan", {}).items()}
    topo_pit = (topo or {}).get("pit", {})
    keluar = []
    for f in fitur:
        p = f.get("properties", {})
        g = f.get("geometry") or {}
        k = kelompok.get(str(p.get("nama") or p.get("id")))
        status = None
        if k:
            status = {pol: {"status": e[k["kunci"]].get("status"), "alasan": e[k["kunci"]].get("alasan") or []}
                      for pol, e in emisi.items() if k["kunci"] in e}
        atribut = p.get("atribut") or {}
        keluar.append({
            "type": "Feature",
            "properties": {
                "id": p.get("id"), "nama": p.get("nama"), "jenis": p.get("jenis"),
                "site": p.get("site"), "sub_site": p.get("sub_site"),
                "luas_ha": round(float(atribut["luas_ha"]), 1) if atribut.get("luas_ha") is not None else None,
                "kelompok": k["kunci"] if k else None, "wilayah": k["wilayah"] if k else None,
                "status": status, "topografi": topo_pit.get(p.get("id")),
            },
            "geometry": {"type": g.get("type"), "coordinates": _ringkas(g.get("coordinates"), g.get("type"))},
        })
    return {
        "type": "FeatureCollection",
        "features": keluar,
        "radius_sumber_km": par.get("radius_sumber_km"),
        "inversi": {"dibuat": hasil.get("dibuat"), "periode": hasil.get("periode"),
                    "layak_lapor": {pol: bool((hp.get("kelayakan_lapor") or {}).get("layak"))
                                    for pol, hp in hasil.get("polutan", {}).items()}} if hasil else None,
        "topografi": {k: v for k, v in topo.items() if k != "pit"} if topo else None,
        "kontur_tersedia": (parameter.DATA_DIR / "kontur_tampil.geojson").exists(),
    }


def peta_sumber() -> dict:
    """GeoJSON peta sumber dengan kelompok, status identifikasi, dan topografi pit."""
    d = parameter.DATA_DIR
    berkas = (d / "sumber.geojson", d / "hasil_inversi.json", d / "topografi_pit.json",
              d / "parameter.json", d / "kontur_tampil.geojson")
    if not berkas[0].exists():
        raise FileNotFoundError("Peta sumber belum diimpor (scripts/dispersi_impor_sumber.py)")
    sidik = (str(d),) + _sidik(*berkas)
    with _KUNCI:
        if _KUNCI_TERPAKAI.get("sumber") == sidik:
            return _SIMPANAN["sumber"]
    hasil = _susun_sumber(berkas[0], jalankan.muat_hasil(), _muat_json(berkas[2]), parameter.muat_parameter())
    with _KUNCI:
        _KUNCI_TERPAKAI["sumber"], _SIMPANAN["sumber"] = sidik, hasil
    return hasil


def kontur() -> dict:
    """GeoJSON kontur ringkas (sudah disederhanakan saat impor)."""
    p = parameter.DATA_DIR / "kontur_tampil.geojson"
    if not p.exists():
        raise FileNotFoundError("Kontur belum diimpor (scripts/dispersi_impor_kontur.py)")
    sidik = (str(p),) + _sidik(p)
    with _KUNCI:
        if _KUNCI_TERPAKAI.get("kontur") == sidik:
            return _SIMPANAN["kontur"]
    hasil = _muat_json(p)
    with _KUNCI:
        _KUNCI_TERPAKAI["kontur"], _SIMPANAN["kontur"] = sidik, hasil
    return hasil
