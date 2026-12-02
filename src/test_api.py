"""
PhishGuard - Backend Verification Test Suite
--------------------------------------------
Verifies all FastAPI backend logic offline without starting a network server
or hanging on Starlette/httpx TestClient:
1. Confirms /api/health handler reports HEALTHY with 16 features & SQLite ready.
2. Tests /api/scan on a legitimate modern HTTPS URL (e.g., https://www.google.com/).
3. Tests /api/scan on a spoofed brand phishing URL.
4. Tests /api/history retrieves saved SQLite records and cleans up test rows.
5. Verifies ScanRequest Pydantic validation rejects blank, malformed, and ftp:// URLs.

Zero open network ports, zero external network calls.
"""

import os
import sqlite3
import sys
from pydantic import ValidationError

# Ensure project root is in python path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from src.app import ScanRequest, health_check, scan_history, scan_url
from src.database import DEFAULT_DB_PATH


def _cleanup_test_rows(scan_ids: list[int]) -> None:
    """Removes only the temporary test rows inserted by this verification script."""
    if not scan_ids or not os.path.exists(DEFAULT_DB_PATH):
        return
    placeholders = ",".join("?" for _ in scan_ids)
    with sqlite3.connect(DEFAULT_DB_PATH) as conn:
        conn.execute(f"DELETE FROM scans WHERE id IN ({placeholders})", scan_ids)
        conn.commit()


def run_tests() -> None:
    print("=" * 70)
    print("PHISHGUARD BACKEND VERIFICATION SUITE")
    print("=" * 70)
    created_ids: list[int] = []

    try:
        # 1. Health Check
        print("\n[Test 1] Checking health_check()...")
        health = health_check()
        print(f" -> {health}")
        assert health.status == "HEALTHY"
        assert health.model_loaded is True
        assert health.features_count == 16
        assert health.database_ready is True
        print(" [PASS] Health check verified.")

        # 2. Legitimate Modern HTTPS URL
        legit_url = "https://www.google.com/?zx=test"
        print(f"\n[Test 2] Scanning legitimate URL:\n         {legit_url}")
        legit_res = scan_url(ScanRequest(url=legit_url))
        created_ids.append(legit_res.scan_id)
        print(
            f" -> ML: {legit_res.prediction} ({legit_res.risk_score}%) | "
            f"Final: {legit_res.final_verdict} | TI: {legit_res.threat_intel.status}"
        )
        assert legit_res.success is True
        assert legit_res.final_verdict == "LEGITIMATE"
        assert len(legit_res.top_features) == 5
        print(" [PASS] Legitimate scan verified.")

        # 3. Spoofed Phishing URL
        phish_url = "http://appleid.apple.com-verification-secure.com/login"
        print(f"\n[Test 3] Scanning phishing URL:\n         {phish_url}")
        phish_res = scan_url(ScanRequest(url=phish_url))
        created_ids.append(phish_res.scan_id)
        print(
            f" -> ML: {phish_res.prediction} ({phish_res.risk_score}%) | "
            f"Final: {phish_res.final_verdict} | TI: {phish_res.threat_intel.status}"
        )
        assert phish_res.success is True
        assert phish_res.final_verdict == "PHISHING"
        assert phish_res.final_is_phishing is True
        assert len(phish_res.top_features) == 5
        print(" [PASS] Phishing scan verified.")

        # 4. SQLite Scan History
        print("\n[Test 4] Checking scan_history(limit=5)...")
        hist = scan_history(limit=5)
        print(f" -> Retrieved {hist.count} recent scan(s) from SQLite.")
        assert hist.success is True
        assert any(row["id"] == phish_res.scan_id for row in hist.scans)
        print(" [PASS] SQLite scan history verified.")

        # 5. Input Validation Rejections
        print("\n[Test 5] Testing ScanRequest offline URL validation...")
        bad_inputs = ["   ", "not-a-valid-url", "ftp://example.com"]
        for bad in bad_inputs:
            try:
                ScanRequest(url=bad)
                raise AssertionError(f"Expected ValidationError for '{bad}'")
            except ValidationError as exc:
                print(f" -> Rejected '{bad}': {exc.errors()[0]['msg']}")
        print(" [PASS] Invalid URL inputs correctly rejected.")

    finally:
        _cleanup_test_rows(created_ids)

    print("\n" + "=" * 70)
    print("ALL 5 PHISHGUARD BACKEND VERIFICATION CHECKS PASSED!")
    print("=" * 70)


if __name__ == "__main__":
    run_tests()
