"""
PhishGuard - Safe Threat Intelligence Module
--------------------------------------------
Provides threat-intelligence lookups without ever visiting or fetching the
target URL itself:
1. Local PhishTank Feed Match: Checks if the URL matches known verified phishing
   entries in `data/raw_urls.csv` (label == 1).
2. Strict Trusted Domain Check: Checks the parsed hostname against major
   reputable root domains using exact or subdomain boundary matching.
3. Optional External Lookup (VirusTotal v3): Only runs if the user explicitly
   sets a `VT_API_KEY` environment variable locally. Queries VirusTotal's API
   using the URL identifier—never contacts the suspicious URL.
"""

import base64
import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict, Optional, Set, Tuple
from urllib.parse import urlparse

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_URLS_PATH = os.path.join(BASE_DIR, "data", "raw_urls.csv")

# Major well-known legitimate root domains (strictly matched by domain boundary)
TRUSTED_ROOT_DOMAINS: Set[str] = {
    "google.com",
    "youtube.com",
    "github.com",
    "githubusercontent.com",
    "wikipedia.org",
    "wikimedia.org",
    "microsoft.com",
    "live.com",
    "apple.com",
    "amazon.com",
    "linkedin.com",
    "stackoverflow.com",
    "python.org",
    "mozilla.org",
    "cloudflare.com",
    "openai.com",
    "fastapi.tiangolo.com",
    "127.0.0.1",
    "localhost",
}


def _matches_domain_boundary(hostname: str, root_domain: str) -> bool:
    """
    Returns True only if hostname equals root_domain or is a proper subdomain
    (e.g., 'www.google.com' matches 'google.com', while 'google.com-verify.net' does NOT).
    """
    host = hostname.lower().strip(".")
    root = root_domain.lower().strip(".")
    return host == root or host.endswith("." + root)


class ThreatIntelChecker:
    """
    Combines local offline threat-intel checks with an optional VirusTotal lookup.
    """

    def __init__(self, raw_urls_path: str = RAW_URLS_PATH):
        self.known_phishing_urls: Set[str] = set()
        self._load_local_phishing_feed(raw_urls_path)

    def _load_local_phishing_feed(self, raw_urls_path: str) -> None:
        if not os.path.exists(raw_urls_path):
            print(f"[!] ThreatIntel: {raw_urls_path} not found; local phishing feed empty.")
            return

        try:
            df = pd.read_csv(raw_urls_path)
            phish_series = df[df["label"] == 1]["url"].dropna().astype(str).str.strip()
            self.known_phishing_urls = set(phish_series.tolist())
            print(f"[OK] ThreatIntel loaded {len(self.known_phishing_urls)} local PhishTank URLs.")
        except Exception as exc:
            print(f"[!] ThreatIntel failed to load local feed: {exc}")

    def _query_virustotal(self, url: str) -> Optional[Dict[str, Any]]:
        """
        Queries VirusTotal URL v3 API only if VT_API_KEY is set in environment.
        Never visits the submitted URL.
        """
        api_key = os.environ.get("VT_API_KEY", "").strip()
        if not api_key:
            return None

        url_id = base64.urlsafe_b64encode(url.encode("utf-8")).decode("ascii").rstrip("=")
        endpoint = f"https://www.virustotal.com/api/v3/urls/{url_id}"
        req = urllib.request.Request(
            endpoint,
            headers={
                "x-apikey": api_key,
                "Accept": "application/json",
                "User-Agent": "PhishGuard-Academic-Demo/1.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                stats = payload.get("data", {}).get("attributes", {}).get("last_analysis_stats", {})
                return {
                    "configured": True,
                    "malicious": int(stats.get("malicious", 0)),
                    "suspicious": int(stats.get("suspicious", 0)),
                    "harmless": int(stats.get("harmless", 0)),
                }
        except urllib.error.HTTPError as err:
            return {"configured": True, "error": f"HTTP {err.code}"}
        except Exception as exc:
            return {"configured": True, "error": str(exc)}

    def check_url(self, url: str) -> Dict[str, Any]:
        """
        Evaluates a URL against local threat feeds, trusted root domains,
        and (if configured) VirusTotal API.
        """
        trimmed = url.strip()
        parsed = urlparse(trimmed)
        hostname = (parsed.hostname or "").lower()

        # Guard against '@' userinfo obfuscation (e.g., http://google.com@attacker.com)
        has_userinfo = bool(parsed.username or parsed.password or "@" in parsed.netloc)

        # 1. Optional external VirusTotal API check (only if VT_API_KEY env var exists)
        vt_result = self._query_virustotal(trimmed)
        if vt_result and vt_result.get("malicious", 0) > 0:
            mal_count = vt_result["malicious"]
            return {
                "status": "KNOWN_PHISHING",
                "source": "VirusTotal API v3",
                "details": f"Flagged malicious by {mal_count} security engine(s) on VirusTotal.",
                "external_api": "virustotal_matched",
            }

        # 2. Local PhishTank verified dataset check
        if trimmed in self.known_phishing_urls:
            return {
                "status": "KNOWN_PHISHING",
                "source": "Local PhishTank Feed",
                "details": "Exact match found in PhishGuard's local verified PhishTank phishing dataset.",
                "external_api": "virustotal_checked" if vt_result else "not_configured",
            }

        # 3. Strict reputable domain check (only when no '@' userinfo trick is present)
        if hostname and not has_userinfo:
            for trusted in TRUSTED_ROOT_DOMAINS:
                if _matches_domain_boundary(hostname, trusted):
                    return {
                        "status": "TRUSTED_DOMAIN",
                        "source": "Local Reputable Domain List",
                        "details": f"Hostname '{hostname}' matches verified domain '{trusted}'.",
                        "external_api": "virustotal_checked" if vt_result else "not_configured",
                    }

        return {
            "status": "UNKNOWN",
            "source": "Local Threat Intel",
            "details": "No match in local PhishTank phishing feed or trusted domain list; relying on ML + SHAP.",
            "external_api": "virustotal_checked" if vt_result else "not_configured",
        }


def compute_final_verdict(
    ml_prediction: str,
    ml_risk_score: float,
    threat_intel: Dict[str, Any],
) -> Tuple[str, str]:
    """
    Combines Random Forest ML output with Threat Intelligence into a clear verdict.
    Returns (final_verdict, verdict_reason).
    """
    ti_status = threat_intel.get("status", "UNKNOWN")
    ti_source = threat_intel.get("source", "Threat Intel")

    if ti_status == "KNOWN_PHISHING":
        return (
            "PHISHING",
            f"Confirmed malicious by {ti_source} (ML model risk: {ml_risk_score:.1f}%).",
        )

    if ti_status == "TRUSTED_DOMAIN":
        if ml_prediction == "PHISHING":
            return (
                "LEGITIMATE",
                f"Verified by {ti_source}. Note: ML lexical model gave {ml_risk_score:.1f}% risk due to URL structure/length.",
            )
        return (
            "LEGITIMATE",
            f"Verified by {ti_source} and confirmed legitimate by ML model ({ml_risk_score:.1f}% risk).",
        )

    return (
        ml_prediction,
        f"Determined by Random Forest ML model ({ml_risk_score:.1f}% phishing risk); no threat-intel override.",
    )
