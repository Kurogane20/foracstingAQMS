"""Migrasi: tabel exceedance_shadow untuk model peluang mode bayangan.

Hanya menambah satu tabel baru; tabel lain tidak disentuh. Aman dijalankan berulang.
Batalkan: DROP TABLE exceedance_shadow (setelah PELUANG_BAYANGAN=0).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mysql.connector  # noqa: E402
from app.config import RESULT_DB_CONFIG  # noqa: E402

DDL = """
    CREATE TABLE IF NOT EXISTS exceedance_shadow (
        id               BIGINT AUTO_INCREMENT PRIMARY KEY,
        uid              VARCHAR(100) NOT NULL,
        param            VARCHAR(30) NOT NULL,
        threshold        DOUBLE NOT NULL,
        predicted_at     DATETIME NOT NULL,
        target_time      DATETIME NOT NULL,
        step             TINYINT NOT NULL,
        probability      DOUBLE NOT NULL,
        anchor_value     DOUBLE NULL,
        model_trained_at DATETIME NOT NULL,
        created_at       DATETIME DEFAULT CURRENT_TIMESTAMP,
        UNIQUE KEY uq_shadow (uid, param, target_time, step, predicted_at),
        INDEX idx_shadow_predicted_at (predicted_at)
    )
"""


def run():
    conn = mysql.connector.connect(**RESULT_DB_CONFIG)
    try:
        cursor = conn.cursor()
        cursor.execute(DDL)
        conn.commit()
        print("Tabel exceedance_shadow siap")
    finally:
        conn.close()


if __name__ == "__main__":
    run()
