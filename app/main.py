import logging
import os
import threading
import time as _time
from datetime import datetime, timezone
from dotenv import load_dotenv
load_dotenv()
if os.getenv("LOKY_MAX_CPU_COUNT"):
    os.environ["LOKY_MAX_CPU_COUNT"] = os.getenv("LOKY_MAX_CPU_COUNT")

from fastapi import FastAPI
from app.db import get_model_status
from app.routers.prediction import router as prediction_router
from app.routers.training import router as training_router
from app.routers.accuracy import router as accuracy_router
from app.routers.dispersion import router as dispersion_router
from app.routers.dispersi_v2 import router as dispersi_v2_router
from app.config import LOGS_DIR
from app.scheduler import detik_hingga_menit, menit_jadwal, menit_prahitung, prahitung_aktif, scheduler_aktif

os.makedirs(LOGS_DIR, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(LOGS_DIR, "app.log"),
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)

app = FastAPI(title="Air Quality Forecast API", version="1.0.0")
app.include_router(prediction_router)
app.include_router(training_router)
app.include_router(accuracy_router)
app.include_router(dispersion_router)
app.include_router(dispersi_v2_router)


def _hourly_predict_worker() -> None:
    """Background thread: prediksi semua sensor tiap jam pada menit tetap (lihat app/scheduler.py)."""
    logger = logging.getLogger(__name__)
    menit = menit_jadwal()
    while True:
        tunggu = detik_hingga_menit(datetime.now(timezone.utc), menit)
        logger.info(f"[scheduler] Prediksi berikutnya dalam {tunggu / 60:.1f} menit (menit :{menit:02d} tiap jam)")
        _time.sleep(tunggu)
        try:
            from app.db import get_all_uids
            from app.services.predict import predict_sensor
            from app.services.accuracy import resolve_prediction_actuals, check_and_auto_retrain
            uids = get_all_uids()

            # predict loop
            for uid in uids:
                try:
                    predict_sensor(uid)
                except Exception as e:
                    logger.error(f"[scheduler] predict failed for {uid}: {e}")
            logger.info(f"[scheduler] Hourly predict complete for {len(uids)} sensors")

            # accuracy loop
            for uid in uids:
                try:
                    resolve_prediction_actuals(uid)
                    check_and_auto_retrain(uid)
                except Exception as e:
                    logger.error(f"[scheduler] accuracy check failed for {uid}: {e}")
            logger.info(f"[scheduler] Accuracy check complete for {len(uids)} sensors")

            # model TSP gabungan (bawaan mati): latih ulang berkala, dipakai mulai siklus berikutnya
            from app.models.gabungan import gabungan_aktif
            if gabungan_aktif():
                from app.services.tsp_gabungan import latih_bila_perlu
                latih_bila_perlu(uids)

            # peluang melewati ambang, mode bayangan (bawaan mati); paling akhir agar tidak menunda prakiraan
            from app.models.peluang import bayangan_aktif
            if bayangan_aktif():
                from app.services.peluang_bayangan import jalankan
                jalankan(uids)

        except Exception as e:
            logger.error(f"[scheduler] Worker cycle failed: {e}")


def _prahitung_peta_worker() -> None:
    """Background thread: hitung awal peta dispersi v2 tiap jam (rata-rata 24 jam ±47 dtk per polutan)."""
    logger = logging.getLogger(__name__)
    menit = menit_prahitung()
    while True:
        _time.sleep(detik_hingga_menit(datetime.now(timezone.utc), menit))
        try:
            from app.services.dispersi import peta
            mulai = _time.time()
            n = peta.prahitung()
            logger.info(f"[peta] Hitung awal {n} kombinasi peta dispersi v2 selesai dalam {_time.time() - mulai:.0f} dtk")
        except Exception as e:
            logger.error(f"[peta] Hitung awal peta dispersi v2 gagal: {e}")


if scheduler_aktif():
    threading.Thread(target=_hourly_predict_worker, daemon=True).start()
else:
    logging.getLogger(__name__).info("[scheduler] Penjadwal internal dimatikan (INTERNAL_SCHEDULER)")

if scheduler_aktif() and prahitung_aktif():
    threading.Thread(target=_prahitung_peta_worker, daemon=True).start()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/status")
def status():
    return {"sensors": get_model_status()}
