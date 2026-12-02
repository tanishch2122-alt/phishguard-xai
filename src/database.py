"""
PhishGuard - SQLite Scan History Database
-----------------------------------------
Stores URL scan results locally using Python's built-in sqlite3 module.
No external database server or credentials required.
"""

import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "data", "scan_history.db")


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """
    Creates the SQLite database file and `scans` table if they do not exist.
    """
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT NOT NULL,
                ml_prediction TEXT NOT NULL,
                ml_risk_score REAL NOT NULL,
                threat_intel_status TEXT NOT NULL,
                threat_intel_source TEXT NOT NULL,
                final_verdict TEXT NOT NULL,
                verdict_reason TEXT NOT NULL,
                top_shap_summary TEXT NOT NULL,
                scanned_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_scan(
    url: str,
    ml_prediction: str,
    ml_risk_score: float,
    threat_intel_status: str,
    threat_intel_source: str,
    final_verdict: str,
    verdict_reason: str,
    top_features: List[Dict[str, Any]],
    db_path: str = DEFAULT_DB_PATH,
) -> int:
    """
    Saves a completed URL scan record into SQLite and returns the new row ID.
    """
    init_db(db_path)
    scanned_at = datetime.now(timezone.utc).isoformat()
    shap_json = json.dumps(top_features)

    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO scans (
                url,
                ml_prediction,
                ml_risk_score,
                threat_intel_status,
                threat_intel_source,
                final_verdict,
                verdict_reason,
                top_shap_summary,
                scanned_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                url,
                ml_prediction,
                ml_risk_score,
                threat_intel_status,
                threat_intel_source,
                final_verdict,
                verdict_reason,
                shap_json,
                scanned_at,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_recent_scans(limit: int = 10, db_path: str = DEFAULT_DB_PATH) -> List[Dict[str, Any]]:
    """
    Retrieves the most recent scan records from SQLite, newest first.
    """
    init_db(db_path)
    safe_limit = max(1, min(int(limit), 50))

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT
                id,
                url,
                ml_prediction,
                ml_risk_score,
                threat_intel_status,
                threat_intel_source,
                final_verdict,
                verdict_reason,
                top_shap_summary,
                scanned_at
            FROM scans
            ORDER BY id DESC
            LIMIT ?
            """,
            (safe_limit,),
        ).fetchall()

    results: List[Dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        try:
            item["top_shap_summary"] = json.loads(item["top_shap_summary"])
        except Exception:
            item["top_shap_summary"] = []
        results.append(item)

    return results
