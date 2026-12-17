from contextlib import closing
import json
import os
import sqlite3
from datetime import datetime


DEFAULT_DB = "patients.db"


def init_db(db_path=DEFAULT_DB):
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id TEXT NOT NULL,
                    scan_date TEXT NOT NULL,
                    image_name TEXT NOT NULL,
                    top_pathology TEXT NOT NULL,
                    top_probability REAL NOT NULL,
                    scores_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )


def save_scan(patient_id, scan_date, image_name, probabilities, top_pathology, top_probability, db_path=DEFAULT_DB):
    init_db(db_path)
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO scans (patient_id, scan_date, image_name, top_pathology, top_probability, scores_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(patient_id).strip(),
                    str(scan_date).strip(),
                    str(image_name).strip(),
                    str(top_pathology),
                    float(top_probability),
                    json.dumps(probabilities),
                    created_at,
                ),
            )
            return cursor.lastrowid


def get_patient_scans(patient_id, db_path=DEFAULT_DB):
    init_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, patient_id, scan_date, image_name, top_pathology, top_probability, scores_json, created_at
            FROM scans
            WHERE patient_id = ?
            ORDER BY scan_date ASC, id ASC
            """,
            (str(patient_id).strip(),),
        ).fetchall()

    results = []
    for row in rows:
        item = dict(row)
        item["probabilities"] = json.loads(item.pop("scores_json"))
        results.append(item)
    return results


def get_all_patients(db_path=DEFAULT_DB):
    init_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        rows = conn.execute("SELECT DISTINCT patient_id FROM scans ORDER BY patient_id ASC").fetchall()
    return [row[0] for row in rows]


def delete_scan(scan_id, db_path=DEFAULT_DB):
    init_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute("DELETE FROM scans WHERE id = ?", (int(scan_id),))


if __name__ == "__main__":
    test_db = "test_patients.db"
    if os.path.exists(test_db):
        os.remove(test_db)

    save_scan("P001", "2026-10-01", "00000001_000.png", {"Cardiomegaly": 68.4, "Effusion": 42.1}, "Cardiomegaly", 68.4, test_db)
    save_scan("P001", "2026-11-01", "00000001_001.png", {"Cardiomegaly": 52.0, "Effusion": 28.5}, "Cardiomegaly", 52.0, test_db)
    scans = get_patient_scans("P001", test_db)
    print(f"Database OK | Saved patients: {get_all_patients(test_db)} | Scans for P001: {len(scans)}")
    os.remove(test_db)