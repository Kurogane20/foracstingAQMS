"""Model dispersi debu v2: inversi laju emisi (g/s) dan peta kadar absolut (µg/m³).

Dibangun dari metode yang disarankan tenaga ahli (Gaussian sumber area, pengendapan
Stokes, inversi Q dari data sensor) dengan perbaikan yang didokumentasikan di
docs/dispersi/Dasar Metode Dispersi v2.md. Modul lama (app/services/dispersion.py)
tetap utuh dan endpoint lamanya tetap jalan.

Susunan modul:
    parameter  – nilai bawaan beserta sumbernya; dapat ditimpa file JSON
    fisika     – kecepatan jatuh, sebaran Briggs, stabilitas, rumus Ermak
    sumber     – memuat peta sumber (GeoJSON) dan memecahnya menjadi elemen
    meteo      – cuaca per jam (ERA5 via Open-Meteo, hujan ARG) dan penyaringan jam
    inversi    – menyusun dan menyelesaikan sistem C = b + A·Q
    validasi   – NMSE, FB, FAC2, R; uji tahan-waktu dan tahan-stasiun
    peta       – medan kadar absolut untuk satu jam cuaca
"""
