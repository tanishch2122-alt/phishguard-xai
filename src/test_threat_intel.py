"""
PhishGuard - Threat Intelligence & Risk Decision Test Suite
-----------------------------------------------------------
Tests all threat-intelligence and combined verdict rules strictly offline.
External VirusTotal HTTP calls are mocked via unittest.mock.patch—zero real
network requests are made.
"""

import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from unittest.mock import patch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from src.feature_extraction import extract_features_from_url
from src.threat_intel import ThreatIntelChecker, compute_final_verdict


class _MockHTTPResponse:
    def __init__(self, payload: dict):
        self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self):
        return self._buf.read()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class TestThreatIntelAndRiskEngine(unittest.TestCase):
    def setUp(self):
        self.env_patcher = patch.dict(os.environ, {"VT_API_KEY": ""}, clear=False)
        self.env_patcher.start()
        self.checker = ThreatIntelChecker(dotenv_path=os.path.join(BASE_DIR, ".nonexistent_env"))

    def tearDown(self):
        self.env_patcher.stop()

    def test_1_normal_url_on_trusted_domain(self):
        url = "https://www.google.com/?zx=test"
        ti = self.checker.check_url(url)
        feats = extract_features_from_url(url)
        verdict, reason = compute_final_verdict("PHISHING", 56.71, ti, url=url, features=feats)

        self.assertEqual(ti["status"], "TRUSTED_DOMAIN")
        self.assertEqual(ti["external_api"], "not_configured")
        self.assertEqual(verdict, "LEGITIMATE")
        self.assertIn("Local Reputable Domain List", reason)

    def test_2_single_common_keyword_on_trusted_domain_not_false_positive(self):
        url = "https://github.com/login"
        ti = self.checker.check_url(url)
        feats = extract_features_from_url(url)
        verdict, reason = compute_final_verdict("PHISHING", 58.58, ti, url=url, features=feats)

        self.assertEqual(ti["status"], "TRUSTED_DOMAIN")
        self.assertEqual(verdict, "LEGITIMATE")
        self.assertIn("no combined suspicious", reason)

    def test_3_suspicious_url_on_trusted_domain_returns_suspicious(self):
        url = "https://docs.google.com/forms/d/e/verify-account-login-update/viewform"
        ti = self.checker.check_url(url)
        feats = extract_features_from_url(url)
        verdict, reason = compute_final_verdict("PHISHING", 91.9, ti, url=url, features=feats)

        self.assertEqual(ti["status"], "TRUSTED_DOMAIN")
        self.assertEqual(verdict, "SUSPICIOUS")
        self.assertIn("combined suspicious signals", reason)

    def test_4a_known_phishing_on_trusted_domain_local_feed_never_overridden(self):
        url = "https://docs.google.com/forms/d/e/known-phish-demo"
        self.checker.known_phishing_urls.add(url)
        ti = self.checker.check_url(url)
        feats = extract_features_from_url(url)
        verdict, reason = compute_final_verdict("LEGITIMATE", 35.0, ti, url=url, features=feats)

        self.assertEqual(ti["status"], "KNOWN_PHISHING")
        self.assertEqual(ti["source"], "Local PhishTank Feed")
        self.assertEqual(verdict, "PHISHING")
        self.assertIn("Confirmed malicious", reason)

    def test_4b_known_phishing_on_trusted_domain_mocked_virustotal(self):
        url = "https://github.com/phishing-payload/verify-login"
        vt_payload = {
            "data": {"attributes": {"last_analysis_stats": {"malicious": 4, "suspicious": 1, "harmless": 60}}}
        }
        with patch.dict(os.environ, {"VT_API_KEY": "secret-vt-test-key"}):
            with patch("src.threat_intel.urllib.request.urlopen", return_value=_MockHTTPResponse(vt_payload)) as mock_open:
                ti = self.checker.check_url(url)
                self.assertEqual(mock_open.call_count, 1)

        feats = extract_features_from_url(url)
        verdict, reason = compute_final_verdict("PHISHING", 95.0, ti, url=url, features=feats)
        self.assertEqual(ti["status"], "KNOWN_PHISHING")
        self.assertEqual(ti["external_api"], "virustotal_matched")
        self.assertEqual(verdict, "PHISHING")
        self.assertNotIn("secret-vt-test-key", ti["details"])
        self.assertNotIn("secret-vt-test-key", reason)

    def test_4c_virustotal_suspicious_reputation(self):
        url = "https://unseen-portal.example/auth"
        vt_payload = {
            "data": {"attributes": {"last_analysis_stats": {"malicious": 0, "suspicious": 2, "harmless": 40}}}
        }
        with patch.dict(os.environ, {"VT_API_KEY": "secret-vt-test-key"}):
            with patch("src.threat_intel.urllib.request.urlopen", return_value=_MockHTTPResponse(vt_payload)):
                ti = self.checker.check_url(url)

        self.assertEqual(ti["status"], "SUSPICIOUS_REPUTATION")
        self.assertEqual(ti["external_api"], "virustotal_suspicious")
        verdict_low_ml, _ = compute_final_verdict("LEGITIMATE", 30.0, ti, url=url)
        verdict_high_ml, _ = compute_final_verdict("PHISHING", 85.0, ti, url=url)
        self.assertEqual(verdict_low_ml, "SUSPICIOUS")
        self.assertEqual(verdict_high_ml, "PHISHING")

    def test_5_untrusted_domain_with_high_phishing_prediction(self):
        url = "http://appleid.apple.com-verification-secure.com/login"
        ti = self.checker.check_url(url)
        feats = extract_features_from_url(url)
        verdict, reason = compute_final_verdict("PHISHING", 93.17, ti, url=url, features=feats)

        self.assertEqual(ti["status"], "UNKNOWN")
        self.assertEqual(verdict, "PHISHING")
        self.assertIn("Random Forest ML model", reason)

    def test_6a_unavailable_reputation_network_error(self):
        url = "https://unseen-example-domain.org/portal"
        with patch.dict(os.environ, {"VT_API_KEY": "secret-vt-test-key"}):
            with patch(
                "src.threat_intel.urllib.request.urlopen",
                side_effect=urllib.error.URLError("Simulated DNS/network timeout"),
            ) as mock_open:
                ti = self.checker.check_url(url)
                self.assertEqual(mock_open.call_count, 1)

        feats = extract_features_from_url(url)
        verdict, reason = compute_final_verdict("PHISHING", 82.0, ti, url=url, features=feats)

        self.assertEqual(ti["status"], "UNAVAILABLE")
        self.assertEqual(ti["external_api"], "virustotal_unavailable")
        self.assertEqual(verdict, "PHISHING")
        self.assertIn("unavailable", reason.lower())
        self.assertNotIn("secret-vt-test-key", ti["details"])

    def test_6b_unavailable_reputation_http_401_and_429(self):
        url = "https://unseen-example-domain.org/portal"
        for code in (401, 429):
            err = urllib.error.HTTPError(url, code, "Error", {}, None)
            with patch.dict(os.environ, {"VT_API_KEY": "secret-vt-test-key"}):
                with patch("src.threat_intel.urllib.request.urlopen", side_effect=err):
                    ti = self.checker.check_url(url)
            self.assertEqual(ti["status"], "UNAVAILABLE")
            self.assertEqual(ti["external_api"], "virustotal_unavailable")
            self.assertNotIn("secret-vt-test-key", ti["details"])

    def test_6c_virustotal_404_not_found_is_unknown_not_clean(self):
        url = "https://brand-new-unknown-site.example/page"
        err_404 = urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        with patch.dict(os.environ, {"VT_API_KEY": "secret-vt-test-key"}):
            with patch("src.threat_intel.urllib.request.urlopen", side_effect=err_404):
                ti = self.checker.check_url(url)

        self.assertEqual(ti["status"], "UNKNOWN")
        self.assertEqual(ti["external_api"], "virustotal_not_found")
        self.assertNotEqual(ti["status"], "CLEAN")

    def test_7_virustotal_clean_preserves_ml_conflict_as_suspicious(self):
        url = "https://newly-registered-shop.example/checkout"
        vt_clean_payload = {
            "data": {"attributes": {"last_analysis_stats": {"malicious": 0, "suspicious": 0, "harmless": 72}}}
        }
        with patch.dict(os.environ, {"VT_API_KEY": "secret-vt-test-key"}):
            with patch(
                "src.threat_intel.urllib.request.urlopen",
                return_value=_MockHTTPResponse(vt_clean_payload),
            ) as mock_open:
                ti = self.checker.check_url(url)
                self.assertEqual(mock_open.call_count, 1)

        self.assertEqual(ti["status"], "CLEAN")
        self.assertEqual(ti["external_api"], "virustotal_clean")

        feats = extract_features_from_url(url)
        verdict_conflict, reason_conflict = compute_final_verdict(
            "PHISHING", 91.0, ti, url=url, features=feats
        )
        self.assertEqual(verdict_conflict, "SUSPICIOUS")
        self.assertIn("Conflict", reason_conflict)

        verdict_agree, _ = compute_final_verdict(
            "LEGITIMATE", 6.0, ti, url=url, features=feats
        )
        self.assertEqual(verdict_agree, "LEGITIMATE")

    def test_8_dotenv_loads_key_securely_when_present(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = os.path.join(tmpdir, ".env")
            with open(env_path, "w", encoding="utf-8") as f:
                f.write("VT_API_KEY=from_dotenv_secret\n")
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("VT_API_KEY", None)
                ThreatIntelChecker(dotenv_path=env_path)
                self.assertEqual(os.environ.get("VT_API_KEY"), "from_dotenv_secret")


if __name__ == "__main__":
    unittest.main(verbosity=2)
