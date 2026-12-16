"""Siklus per jam model peluang dalam mode bayangan: latih bila perlu, prakirakan, catat."""
import logging
from datetime import datetime, timezone

from app.db import save_exceedance_shadow
from app.models import peluang

logger = logging.getLogger(__name__)


def jalankan(uids: list[str], sekarang: datetime | None = None) -> int:
    """Catat peluang semua stasiun; kembalikan jumlah stasiun yang tercatat.

    Galat satu stasiun tidak menghentikan yang lain. Bila pelatihan ulang gagal, model
    lama tetap dipakai.
    """
    sekarang = sekarang or datetime.now(timezone.utc).replace(tzinfo=None)
    bundel = peluang.muat_model()
    if peluang.perlu_latih(bundel, sekarang):
        try:
            bundel = peluang.latih(uids)
        except Exception as e:
            logger.error(f"[peluang] pelatihan gagal: {e}")
            if bundel is None:
                return 0
    tercatat = 0
    for uid in uids:
        try:
            baris = peluang.prakirakan(bundel, uid)
            if baris:
                save_exceedance_shadow(uid, peluang.PARAM, peluang.AMBANG, sekarang, bundel["dilatih"], baris)
                tercatat += 1
        except Exception as e:
            logger.error(f"[peluang] {uid} gagal: {e}")
    logger.info(f"[peluang] bayangan tercatat untuk {tercatat}/{len(uids)} stasiun")
    return tercatat
