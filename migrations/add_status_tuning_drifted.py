"""Migrasi: nilai status model_metadata 'tuning' dan 'drifted'.

retrain.py menulis status 'tuning' dan accuracy.py menulis 'drifted', tetapi ENUM lama hanya
('untrained','ready','training','error'). Dengan sql_mode STRICT, MySQL menolak penulisan itu
("1265 Data truncated for column 'status'"): auto-retrain karena drift tidak pernah jalan, dan
tuning pertama untuk sensor tanpa parameter tersimpan gagal. Nilai baru ditambahkan di belakang
daftar, jadi perubahan cukup di metadata tabel (tanpa menyalin tabel). Aman dijalankan berulang.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mysql.connector  # noqa: E402
from app.config import RESULT_DB_CONFIG  # noqa: E402

NILAI = ("untrained", "ready", "training", "error", "tuning", "drifted")


def run():
    conn = mysql.connector.connect(**RESULT_DB_CONFIG)
    try:
        cursor = conn.cursor()
        cursor.execute("SHOW COLUMNS FROM model_metadata LIKE 'status'")
        tipe = cursor.fetchone()[1]
        if all(f"'{v}'" in tipe for v in NILAI):
            print(f"Sudah lengkap: {tipe}")
            return
        daftar = ",".join(f"'{v}'" for v in NILAI)
        cursor.execute(f"ALTER TABLE model_metadata MODIFY COLUMN status ENUM({daftar}) DEFAULT 'untrained'")
        conn.commit()
        cursor.execute("SHOW COLUMNS FROM model_metadata LIKE 'status'")
        print(f"Diubah: {tipe} -> {cursor.fetchone()[1]}")
    finally:
        conn.close()


if __name__ == "__main__":
    run()
