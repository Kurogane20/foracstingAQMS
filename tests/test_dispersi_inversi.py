"""Inversi v2 pada data sintetis: Q yang diketahui harus ditemukan kembali."""
import numpy as np
import pytest

from app.services.dispersi import inversi, parameter, sumber, validasi


def _kelompok(proj, kunci, lat, lon, jenis="pit", n=9, sisi=100.0):
    e0, n0 = proj.ke_meter(lat, lon)
    off = (np.arange(3) - 1) * sisi
    gx, gy = np.meshgrid(off, off)
    return sumber.Kelompok(kunci=kunci, wilayah="uji", jenis=jenis, fitur=[kunci],
                           timur=e0 + gx.ravel()[:n], utara=n0 + gy.ravel()[:n],
                           bobot=np.full(n, 1.0 / n), sy0=np.full(n, sisi / 4.3), sz0=np.full(n, 1.4),
                           h=np.full(n, 3.0))


@pytest.fixture
def dunia():
    par = parameter.muat_parameter("/nonexistent.json")
    par["jam_dikecualikan_lokal"] = []
    proj = sumber.Proyeksi(2.15, 117.45)
    stasiun = [
        {"uid": "S1", "lat": 2.150, "lon": 117.450, "segmen": 1},
        {"uid": "S2", "lat": 2.160, "lon": 117.465, "segmen": 1},
        {"uid": "S3", "lat": 2.140, "lon": 117.470, "segmen": 1},
        {"uid": "S4", "lat": 2.165, "lon": 117.440, "segmen": 1},
        {"uid": "S5", "lat": 2.135, "lon": 117.445, "segmen": 1},
    ]
    kel = [_kelompok(proj, "A", 2.155, 117.455), _kelompok(proj, "B", 2.145, 117.460, jenis="disposal"),
           _kelompok(proj, "C", 2.150, 117.440, jenis="jalan_angkut")]
    rng = np.random.default_rng(1)
    met, jam0 = {}, 1_780_000_000 // 3600 * 3600
    for j in range(24 * 40):
        jam = jam0 + 3600 * j
        m = {"u10": float(rng.uniform(1.5, 6.0)), "arah": float(rng.uniform(0, 360)), "awan": 50.0,
             "radiasi": float(rng.choice([0.0, 400.0, 800.0])), "hujan": 0.0, "suhu_k": 300.0}
        m["siang"] = m["radiasi"] > 0
        met[jam] = m
    return par, proj, stasiun, kel, met


def test_inversi_menemukan_q_yang_diketahui(dunia):
    par, proj, stasiun, kel, met = dunia
    q_benar = np.array([5.0, 2.0, 8.0])
    b_benar = np.array([20.0, 25.0, 15.0, 30.0, 18.0])
    rng = np.random.default_rng(2)
    obs, metd = {}, {}
    for i, st in enumerate(stasiun):
        geo = inversi._kernel_stasiun(st, kel, proj, par)
        obs[st["uid"]], metd[st["uid"]] = {}, met
        for jam, m in met.items():
            a = inversi.baris_kernel(geo, inversi.meteo.lengkapi(m, par), kel, 10.0, par)
            obs[st["uid"]][jam] = {"pm10": float((b_benar[i] + a @ q_benar) * rng.lognormal(0, 0.05))}
    sis = inversi.susun_sistem("pm10", stasiun, obs, metd, {}, kel, proj, par)
    q, b = inversi.selesaikan(sis.A, sis.c, sis.stasiun, len(stasiun))
    np.testing.assert_allclose(q, q_benar, rtol=0.1)
    np.testing.assert_allclose(b, b_benar, rtol=0.1)

    boot = inversi.bootstrap(sis, 20)
    diag = inversi.diagnosis(sis, q, boot, par)
    assert all(d["status"] == "teridentifikasi" for d in diag)
    for g, d in enumerate(diag):
        assert d["ci95_g_s"][0] <= q[g] <= d["ci95_g_s"][1]

    uji = validasi.tahan_waktu(sis, 2 / 3, par["kriteria"])
    assert uji["keseluruhan"]["fac2"] > 0.95 and abs(uji["keseluruhan"]["fb"]) < 0.05


def test_jam_tenang_dan_hujan_ditolak(dunia):
    par, proj, stasiun, kel, met = dunia
    jam = next(iter(met))
    m = dict(met[jam], u10=0.5)
    assert inversi.meteo.jam_layak(jam, m, None, par) == "angin_tenang"
    m = dict(met[jam], u10=3.0)
    assert inversi.meteo.jam_layak(jam, m, {jam: 2.0}, par) == "hujan"
    assert inversi.meteo.jam_layak(jam, m, {jam: 0.0}, par) is None


def test_metrik_chang_hanna():
    ukur = np.array([10.0, 20.0, 30.0, 40.0])
    hasil = validasi.metrik(ukur, ukur * 0.5)
    assert hasil["fb"] == pytest.approx(2 / 3, abs=1e-3)
    assert hasil["fac2"] == 1.0
    sempurna = validasi.metrik(ukur, ukur)
    assert sempurna["nmse"] == 0 and sempurna["fb"] == 0 and sempurna["r"] == pytest.approx(1.0)


def test_inversi_regional_menemukan_q_meski_ada_kabut_regional(dunia):
    # Anomali regional per jam yang besar (mis. kabut asap) sama untuk semua stasiun.
    par, proj, stasiun, kel, met = dunia
    q_benar = np.array([5.0, 2.0, 8.0])
    b_benar = np.array([20.0, 25.0, 15.0, 30.0, 18.0])
    rng = np.random.default_rng(3)
    kabut = {jam: float(rng.gamma(2.0, 40.0)) for jam in met}
    obs, metd = {}, {}
    for i, st in enumerate(stasiun):
        geo = inversi._kernel_stasiun(st, kel, proj, par)
        obs[st["uid"]], metd[st["uid"]] = {}, met
        for jam, m in met.items():
            a = inversi.baris_kernel(geo, inversi.meteo.lengkapi(m, par), kel, 10.0, par)
            obs[st["uid"]][jam] = {"pm10": b_benar[i] + kabut[jam] + float(a @ q_benar) + rng.normal(0, 1.0)}
    sis = inversi.susun_sistem("pm10", stasiun, obs, metd, {}, kel, proj, par)

    # Latar tetap saja tidak bisa memisahkan kabut dari sumber; latar regional bisa.
    q_reg, b_reg, jam_u, r = inversi.selesaikan_regional(sis.A, sis.c, sis.stasiun, sis.jam, len(stasiun))
    np.testing.assert_allclose(q_reg, q_benar, rtol=0.1)
    kabut_arr = np.array([kabut[j] for j in jam_u])
    assert np.corrcoef(r, kabut_arr)[0, 1] > 0.99

    boot = inversi.bootstrap(sis, 10, regional=True)
    for g in range(3):
        lo, hi = np.percentile(boot[:, g], [2.5, 97.5])
        assert lo <= q_benar[g] * 1.1 and hi >= q_benar[g] * 0.9

    uji = validasi.tahan_stasiun_regional(sis, par["kriteria"])
    for uid, m in uji.items():
        assert m["r2_model"] > m["r2_regional_saja"]       # plume benar-benar menambah daya jelas
    tw = validasi.tahan_waktu_regional(sis, 2 / 3)
    assert tw["r2_model"] > tw["r2_regional_saja"] + 0.05
