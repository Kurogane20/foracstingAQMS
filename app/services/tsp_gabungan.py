"""Pelatihan berkala model TSP gabungan, dipanggil di akhir siklus per jam."""
import logging
from datetime import datetime, timezone

from app.models import gabungan

logger = logging.getLogger(__name__)


def latih_bila_perlu(uids: list[str], sekarang: datetime | None = None) -> bool:
    """Latih bila model belum ada atau sudah LATIH_ULANG_HARI. Bila gagal, model lama tetap dipakai."""
    sekarang = sekarang or datetime.now(timezone.utc).replace(tzinfo=None)
    if not gabungan.perlu_latih(gabungan.muat_model(), sekarang):
        return False
    try:
        gabungan.latih(uids)
        return True
    except Exception as e:
        logger.error(f"[gabungan] pelatihan gagal: {e}")
        return False
