"""Saringan mutu data: baris estimasi dan periode simulasi logger tidak masuk inversi."""
import csv
import os
import time
from datetime import datetime, timezone
from unittest import mock

from app.services.dispersi import ekspor_csv, jalankan, mutu_data


def _jam(*a) -> int:
    return int(datetime(*a, tzinfo=timezone.utc).timestamp())


def _nilai(tsp=100.0, n_rumus=0):
    return {"pm25": tsp * 0.25, "pm10": tsp * 0.5, "tsp": tsp, "n": 60, "n_pm_rumus": n_rumus}


def test_simulasi_aqi06b_seluruh_jam_dibuang_26_okt_sampai_27_nov():
    sebelum, mulai, akhir, sesudah = (_jam(2026, 10, 25, 23), _jam(2026, 10, 26, 0), _jam(2026, 11, 27, 23),
                                      _jam(2026, 11, 28, 0))
    obs, ringkasan = mutu_data.saring({"AQI06B": {j: _nilai() for j in (sebelum, mulai, akhir, sesudah)}})

    assert sorted(obs["AQI06B"]) == [sebelum, sesudah]
    assert ringkasan[0]["uid"] == "AQI06B" and ringkasan[0]["polutan"] == "semua" and ringkasan[0]["jam"] == 2


def test_simulasi_aqi05s_berbatas_2_sampai_17_nov():
    jam = [_jam(2026, 11, 1, 23), _jam(2026, 11, 2, 0), _jam(2026, 11, 17, 23), _jam(2026, 11, 18, 0)]
    obs, _ = mutu_data.saring({"AQI05S": {j: _nilai() for j in jam}})

    assert sorted(obs["AQI05S"]) == [jam[0], jam[3]]


def test_gangguan_tsp_aqi05s_pm_tetap_dipakai():
    sebelum, kena, sesudah = _jam(2026, 12, 6, 3), _jam(2026, 12, 7), _jam(2026, 12, 8, 5)
    obs, ringkasan = mutu_data.saring({"AQI05S": {j: _nilai() for j in (sebelum, kena, sesudah)}})

    assert "tsp" not in obs["AQI05S"][kena] and obs["AQI05S"][kena]["pm10"] == 50.0
    assert obs["AQI05S"][sebelum]["tsp"] == obs["AQI05S"][sesudah]["tsp"] == 100.0
    assert [(r["polutan"], r["jam"]) for r in ringkasan] == [(["tsp"], 1)]


def test_pm_cocok_rumus_logger_dibuang_tsp_tetap():
    j = _jam(2026, 9, 1, 3)
    obs, ringkasan = mutu_data.saring({"AQI02B": {j: _nilai(80.0, n_rumus=12), j + 3600: _nilai(80.0, n_rumus=11)},
                                       "AQI01B": {j: _nilai(80.0, n_rumus=1)}})

    assert obs["AQI02B"][j] == {"tsp": 80.0, "n": 60, "n_pm_rumus": 12}      # 12/60 = 20 % → PM dibuang
    assert obs["AQI02B"][j + 3600]["pm25"] == 20.0                          # 11/60 < 20 % → tetap
    assert obs["AQI01B"][j] == _nilai(80.0, n_rumus=1)
    assert len(ringkasan) == 1
    assert ringkasan[0]["uid"] == "AQI02B" and ringkasan[0]["polutan"] == ["pm25", "pm10"]
    assert ringkasan[0]["jam"] == 1 and ringkasan[0]["otomatis"]


def test_cocok_rumus_pm():
    assert mutu_data.cocok_rumus_pm(15.0, 35.0, 100.0)
    assert mutu_data.cocok_rumus_pm(10.0, 30.0, 100.0) and mutu_data.cocok_rumus_pm(20.0, 40.0, 100.0)
    assert not mutu_data.cocok_rumus_pm(25.0, 35.0, 100.0)      # PM2.5 di luar 0,1–0,2 × TSP
    assert not mutu_data.cocok_rumus_pm(15.0, 50.0, 100.0)      # PM10 di luar 0,3–0,4 × TSP
    assert not mutu_data.cocok_rumus_pm(0.0, 0.0, 0.0)


def test_stasiun_tanpa_sisa_jam_hilang_dan_masukan_tidak_diubah():
    asli = {"AQI06B": {_jam(2026, 11, 1): _nilai()}}
    obs, _ = mutu_data.saring(asli)

    assert "AQI06B" not in obs
    assert len(asli["AQI06B"]) == 1


def test_cek_duplikasi_pm_tahan_kunci_pm_yang_dibuang():
    obs, _ = mutu_data.saring({"AQI02B": {_jam(2026, 9, 1) + 3600 * h: _nilai(50.0 + h, 60) for h in range(60)}})

    assert jalankan.cek_duplikasi_pm(obs) == {}


def _tulis_csv(path, baris):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["uid", "datetime_unix", "pm_25", "pm_10", "tsp", "wind_speed", "wind_dir",
                                           "sumber_data"])
        w.writeheader()
        w.writerows(baris)


def test_csv_baris_estimasi_tidak_ikut_rata_rata(tmp_path):
    j = _jam(2026, 9, 1, 3)
    baris = [{"uid": "X", "datetime_unix": j + 60 * i, "pm_25": 10, "pm_10": 20, "tsp": 40, "wind_speed": "",
              "wind_dir": "", "sumber_data": "asli"} for i in range(20)]
    baris += [{"uid": "X", "datetime_unix": j + 60 * i, "pm_25": 6, "pm_10": 14, "tsp": 40, "wind_speed": "",
               "wind_dir": "", "sumber_data": "asli"} for i in range(20, 30)]     # cocok rumus logger
    baris += [{"uid": "X", "datetime_unix": j + 60 * i, "pm_25": 90, "pm_10": 90, "tsp": 900, "wind_speed": "",
               "wind_dir": "", "sumber_data": "estimasi"} for i in range(30, 60)]
    p = tmp_path / "X.csv"
    _tulis_csv(p, baris)

    hasil = ekspor_csv.per_jam_dari_csv(p, tmp_path / "cache" / "X.json", 0.5)

    assert hasil[j]["tsp"] == 40 and hasil[j]["n"] == 30 and hasil[j]["n_pm_rumus"] == 10
    assert round(hasil[j]["pm25"], 3) == round((20 * 10 + 10 * 6) / 30, 3)


def test_csv_cache_format_lama_dihitung_ulang(tmp_path):
    j = _jam(2026, 9, 1, 3)
    p = tmp_path / "X.csv"
    _tulis_csv(p, [{"uid": "X", "datetime_unix": j, "pm_25": 10, "pm_10": 20, "tsp": 40, "wind_speed": "",
                    "wind_dir": "", "sumber_data": "asli"}])
    cache = tmp_path / "X.json"
    cache.write_text('{"%d": {"pm25": 1, "pm10": 1, "tsp": 999}}' % j)   # cache lama: masih berisi estimasi
    baru = time.time() + 10
    os.utime(cache, (baru, baru))

    assert ekspor_csv.per_jam_dari_csv(p, cache, 0.5)[j]["tsp"] == 40
    assert ekspor_csv.per_jam_dari_csv(p, cache, 0.5)[j]["tsp"] == 40   # cache baru terbaca


def test_kueri_db_membuang_estimasi():
    kursor = mock.MagicMock()
    kursor.fetchall.return_value = []
    koneksi = mock.MagicMock()
    koneksi.cursor.return_value = kursor
    with mock.patch("app.db.mysql.connector.connect", return_value=koneksi):
        from app.db import get_hourly_pm
        get_hourly_pm("AQI01B", 0, 3600)

    sql = kursor.execute.call_args[0][0]
    assert "sumber_data <> 'estimasi'" in sql and "sumber_data IS NULL" in sql
    assert "tsp * 0.299" in sql and "tsp * 0.201" in sql
