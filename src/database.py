"""
PhishGuard - SQLite Scan History Database
-----------------------------------------
Stores URL scan results locally using Python's built-in sqlite3 module.
No external database server or credentials required.
"""

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from typing import Any, Dict, List

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "data", "scan_history.db")


def _resolve_db_path(db_path: str) -> str:
    """Allows overriding the SQLite path via PHISHGUARD_DB_PATH for isolated tests."""
    if db_path == DEFAULT_DB_PATH:
        env_path = os.environ.get("PHISHGUARD_DB_PATH", "").strip()
        if env_path:
            return env_path
    return db_path


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """
    Creates the SQLite database file and `scans` table if they do not exist.
    """
    resolved = _resolve_db_path(db_path)
    os.makedirs(os.path.dirname(resolved), exist_ok=True)
    with closing(sqlite3.connect(resolved)) as conn, conn:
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
    resolved = _resolve_db_path(db_path)
    init_db(resolved)
    scanned_at = datetime.now(timezone.utc).isoformat()
    shap_json = json.dumps(top_features)

    with closing(sqlite3.connect(resolved)) as conn, conn:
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
        return int(cursor.lastrowid)


def get_recent_scans(limit: int = 10, db_path: str = DEFAULT_DB_PATH) -> List[Dict[str, Any]]:
    """
    Retrieves the most recent scan records from SQLite, newest first.
    """
    resolved = _resolve_db_path(db_path)
    init_db(resolved)
    safe_limit = max(1, min(int(limit), 50))

    with closing(sqlite3.connect(resolved)) as conn:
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


def clear_history(db_path: str = DEFAULT_DB_PATH) -> int:
    """
    Deletes all scan records from the `scans` table in SQLite without touching
    the ML model, dataset, or any other project files.
    Returns the number of deleted rows.
    """
    resolved = _resolve_db_path(db_path)
    init_db(resolved)
    with closing(sqlite3.connect(resolved)) as conn, conn:
        cursor = conn.execute("DELETE FROM scans")
        return int(cursor.rowcount if cursor.rowcount is not None else 0)
