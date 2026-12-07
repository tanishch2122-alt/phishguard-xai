"""
PhishGuard - Complete Backend, SHAP, SQLite & Live HTTP Verification Suite
------------------------------------------------------------------------
Tests every backend requirement offline using an isolated temporary SQLite
database (leaving production `data/scan_history.db` untouched):
1. SHAP explanation & mathematical additivity verification.
2. SQLite save, read, and clear operations (verifies ML model & dataset stay intact).
3. Direct handler checks: /api/health, /api/scan (normal, suspicious trusted,
   untrusted phishing, local PhishTank), /api/history, DELETE /api/history,
   and ScanRequest input validation.
4. Database write-failure resilience (scan result is still returned).
5. Live local HTTP round-trip against an actual Uvicorn server on 127.0.0.1:8011
   (GET /api/health, GET /, POST /api/scan, 422 invalid input, GET /api/history,
   DELETE /api/history).

Zero external internet calls; VT_API_KEY is cleared during tests.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from unittest.mock import patch

from pydantic import ValidationError

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from src.app import (
    ScanRequest,
    delete_scan_history,
    get_explainer,
    get_threat_intel,
    health_check,
    scan_history,
    scan_url,
)
from src.database import clear_history, get_recent_scans, init_db, save_scan


def _http_json(method: str, url: str, payload: dict = None) -> tuple[int, dict]:
    data_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data_bytes, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def run_tests() -> None:
    print("=" * 72)
    print("PHISHGUARD COMPLETE BACKEND & HTTP ROUND-TRIP VERIFICATION SUITE")
    print("=" * 72)

    with tempfile.TemporaryDirectory() as tmpdir:
        temp_db = os.path.join(tmpdir, "test_scan_history.db")
        with patch.dict(os.environ, {"PHISHGUARD_DB_PATH": temp_db, "VT_API_KEY": ""}):
            # 1. SHAP Additivity Check
            print("\n[Test 1] Verifying SHAP TreeExplainer additivity on current model...")
            explainer = get_explainer()
            for sample_u in (
                "https://www.netflix.com/in/",
                "http://appleid.apple.com-verification-secure.com/login",
            ):
                exp_out = explainer.explain_url(sample_u, top_k=5)
                assert exp_out["additivity_verified"] is True, f"Additivity failed for {sample_u}"
                assert len(exp_out["top_features"]) == 5
                print(
                    f" -> {sample_u}: pred={exp_out['prediction']} "
                    f"base={exp_out['base_value']} sum={exp_out['shap_sum']} "
                    f"reconstructed={exp_out['reconstructed_prob']} [VERIFIED]"
                )
            print(" [PASS] SHAP additivity verified.")

            # 2. SQLite Save, Read, Clear & Project File Safety
            print("\n[Test 2] Testing SQLite save, read, and clear operations...")
            init_db()
            row_id = save_scan(
                url="https://example.org/test",
                ml_prediction="LEGITIMATE",
                ml_risk_score=12.5,
                threat_intel_status="UNKNOWN",
                threat_intel_source="Local Threat Intel",
                final_verdict="LEGITIMATE",
                verdict_reason="Unit test row",
                top_features=[{"feature": "url_length", "value": 24, "impact_percentage": "-5.00%"}],
            )
            assert row_id >= 1
            rows = get_recent_scans(limit=5)
            assert len(rows) == 1 and rows[0]["url"] == "https://example.org/test"
            deleted = clear_history()
            assert deleted == 1
            assert get_recent_scans(limit=5) == []
            assert os.path.exists(os.path.join(BASE_DIR, "models", "best_model.joblib"))
            assert os.path.exists(os.path.join(BASE_DIR, "data", "raw_urls.csv"))
            print(" [PASS] SQLite save/read/clear verified without touching model or dataset.")

            # 3. Direct Handler Consistency Checks
            print("\n[Test 3] Checking health, scan variants, and clear history handlers...")
            health = health_check()
            assert health.status == "HEALTHY" and health.features_count == 16 and health.database_ready

            r_google = scan_url(ScanRequest(url="https://www.google.com/"))
            assert r_google.ml_prediction == r_google.prediction
            assert r_google.ml_risk_score == r_google.risk_score
            assert r_google.threat_intel_status == "TRUSTED_DOMAIN"
            assert r_google.final_verdict == "LEGITIMATE"
            assert r_google.risk_level == "LOW"
            assert r_google.final_is_phishing is False

            r_github_login = scan_url(ScanRequest(url="https://github.com/login"))
            assert r_github_login.final_verdict == "LEGITIMATE"
            assert r_github_login.risk_level == "LOW"

            r_susp = scan_url(
                ScanRequest(url="https://docs.google.com/forms/d/e/verify-account-login-update/viewform")
            )
            assert r_susp.threat_intel_status == "TRUSTED_DOMAIN"
            assert r_susp.final_verdict == "SUSPICIOUS"
            assert r_susp.risk_level == "MEDIUM"
            assert r_susp.final_is_phishing is True

            r_phish = scan_url(ScanRequest(url="http://appleid.apple.com-verification-secure.com/login"))
            assert r_phish.threat_intel_status == "UNKNOWN"
            assert r_phish.final_verdict == "PHISHING"
            assert r_phish.risk_level == "HIGH"
            assert r_phish.final_is_phishing is True

            known_phish_url = next(iter(get_threat_intel().known_phishing_urls))
            r_known = scan_url(ScanRequest(url=known_phish_url))
            assert r_known.threat_intel_status == "KNOWN_PHISHING"
            assert r_known.final_verdict == "PHISHING"
            assert r_known.risk_level == "HIGH"

            hist = scan_history(limit=10)
            assert hist.count == 5
            cleared = delete_scan_history()
            assert cleared.deleted_count == 5
            assert scan_history(limit=10).count == 0
            print(" [PASS] Direct API handlers & response consistency verified.")

            # 4. Graceful Database Failure Handling
            print("\n[Test 4] Testing graceful scan response when SQLite write fails...")
            with patch("src.app.save_scan", side_effect=RuntimeError("Simulated SQLite write error")):
                r_db_fail = scan_url(ScanRequest(url="https://www.netflix.com/in/"))
            assert r_db_fail.success is True
            assert r_db_fail.history_saved is False
            assert r_db_fail.history_warning is not None
            assert r_db_fail.final_verdict == "LEGITIMATE"
            print(f" -> Scan survived DB error cleanly: warning='{r_db_fail.history_warning}'")
            print(" [PASS] Database write failure handled gracefully.")

            # 5. Input Validation Rejections
            print("\n[Test 5] Testing ScanRequest validation...")
            for bad in ("   ", "not-a-valid-url", "ftp://example.com"):
                try:
                    ScanRequest(url=bad)
                    raise AssertionError(f"Expected ValidationError for '{bad}'")
                except ValidationError as exc:
                    print(f" -> Rejected '{bad}': {exc.errors()[0]['msg']}")
            print(" [PASS] Invalid URL inputs rejected.")

            # 6. Live Local HTTP Round-Trip Test (Uvicorn on 127.0.0.1:8011)
            print("\n[Test 6] Running live HTTP round-trip against Uvicorn (127.0.0.1:8011)...")
            env_copy = os.environ.copy()
            env_copy["PHISHGUARD_DB_PATH"] = temp_db
            env_copy["VT_API_KEY"] = ""
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "src.app:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8011",
                ],
                cwd=BASE_DIR,
                env=env_copy,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            try:
                base_http = "http://127.0.0.1:8011"
                ready = False
                for _ in range(30):
                    try:
                        code, body = _http_json("GET", f"{base_http}/api/health")
                        if code == 200 and body.get("status") == "HEALTHY":
                            ready = True
                            break
                    except Exception:
                        time.sleep(0.5)
                assert ready, "Temporary Uvicorn test server did not become ready on port 8011"

                # Probe static root page
                with urllib.request.urlopen(f"{base_http}/", timeout=5) as root_resp:
                    assert root_resp.status == 200
                    html_text = root_resp.read().decode("utf-8")
                    assert "PhishGuard" in html_text

                # Probe POST /api/scan (valid)
                code, scan_json = _http_json("POST", f"{base_http}/api/scan", {"url": "https://www.netflix.com/in/"})
                assert code == 200
                assert scan_json["final_verdict"] == "LEGITIMATE"
                assert scan_json["ml_prediction"] == "LEGITIMATE"
                assert scan_json["risk_level"] == "LOW"
                assert len(scan_json["top_features"]) == 5

                # Probe POST /api/scan (invalid -> 422)
                code_bad, _ = _http_json("POST", f"{base_http}/api/scan", {"url": "ftp://bad.example"})
                assert code_bad == 422

                # Probe GET /api/history
                code_hist, hist_json = _http_json("GET", f"{base_http}/api/history?limit=5")
                assert code_hist == 200 and hist_json["count"] == 1

                # Probe DELETE /api/history
                code_del, del_json = _http_json("DELETE", f"{base_http}/api/history")
                assert code_del == 200 and del_json["deleted_count"] == 1

                code_hist2, hist_json2 = _http_json("GET", f"{base_http}/api/history?limit=5")
                assert code_hist2 == 200 and hist_json2["count"] == 0
                print(" [PASS] Live HTTP round-trip (/api/health, /, /api/scan, 422, GET/DELETE /api/history) verified.")
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()

    print("\n" + "=" * 72)
    print("ALL 6 COMPREHENSIVE BACKEND & HTTP ROUND-TRIP TESTS PASSED!")
    print("=" * 72)


if __name__ == "__main__":
    run_tests()
