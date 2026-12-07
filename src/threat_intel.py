"""
PhishGuard - Safe Threat Intelligence & Risk Decision Module
------------------------------------------------------------
Provides threat-intelligence lookups without ever visiting or fetching the
target URL itself:
1. Confirmed Phishing Checks (Highest Priority):
   - Optional VirusTotal v3 GET /api/v3/urls/{url_id} lookup (only if VT_API_KEY
     is configured in environment or local `.env`; never submits/uploads URLs).
   - Local PhishTank Feed Match (`data/raw_urls.csv`, label == 1).
2. Strict Trusted Domain Check:
   - Checks parsed hostname against reputable root domains by exact/subdomain
     boundary (never overrides a confirmed phishing match).
3. Combined ML + Reputation Risk Assessment (`compute_final_verdict`):
   - Preserves ML prediction, threat-intel status, and final verdict separately.
   - Requires a combination of suspicious lexical/structural signals and ML risk
     before flagging a trusted domain as SUSPICIOUS (avoiding false positives on
     ordinary URLs like `https://github.com/login`).
   - Preserves conflicts when VirusTotal reports CLEAN but ML flags PHISHING.
   - Clearly separates UNAVAILABLE reputation checks from CLEAN or UNKNOWN.
"""

import base64
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_URLS_PATH = os.path.join(BASE_DIR, "data", "raw_urls.csv")
DOTENV_PATH = os.path.join(BASE_DIR, ".env")

sys.path.append(BASE_DIR)
from src.feature_extraction import SUSPICIOUS_KEYWORDS, extract_features_from_url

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
    "chatgpt.com",
    "netflix.com",
    "instagram.com",
    "x.com",
    "twitter.com",
    "fastapi.tiangolo.com",
    "127.0.0.1",
    "localhost",
}

# Paths commonly abused for credential harvesting or third-party phishing forms
HOSTED_ABUSE_PATH_FRAGMENTS = (
    "/forms/",
    "/webscr",
    "/ebayisapi",
    ".php",
)


def _load_dotenv_if_present(dotenv_path: str = DOTENV_PATH) -> None:
    """
    Loads key=value pairs from a local `.env` file into os.environ only if
    not already present in the environment. Never logs or exposes values.
    """
    if not os.path.exists(dotenv_path):
        return
    try:
        with open(dotenv_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val
    except Exception:
        # Silently ignore malformed .env to keep offline mode resilient
        pass


def _matches_domain_boundary(hostname: str, root_domain: str) -> bool:
    """
    Returns True only if hostname equals root_domain or is a proper subdomain
    (e.g., 'www.google.com' matches 'google.com', while 'google.com-verify.net' does NOT).
    """
    host = hostname.lower().strip(".")
    root = root_domain.lower().strip(".")
    return host == root or host.endswith("." + root)


def _inspect_url_suspicious_signals(
    url: Optional[str],
    features: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Inspects lexical and structural phishing indicators from a URL without
    relying on any single common keyword (like '/login') in isolation.
    """
    if features is None and url:
        features = extract_features_from_url(url)

    if not features or not url:
        return {
            "keyword_hits": [],
            "structural_flags": [],
            "abuse_path_flags": [],
            "signal_count": 0,
            "has_strong_combination": False,
        }

    lower_url = url.strip().lower()
    parsed = urlparse(lower_url)
    path_and_query = f"{parsed.path}?{parsed.query}" if parsed.query else parsed.path

    keyword_hits: List[str] = [kw for kw in SUSPICIOUS_KEYWORDS if kw in lower_url]
    structural_flags: List[str] = []
    abuse_path_flags: List[str] = []

    if features.get("has_ip", 0) == 1:
        structural_flags.append("raw IP address used as host")
    if features.get("count_at", 0) > 0:
        structural_flags.append("contains '@' userinfo obfuscation")
    if features.get("count_subdomains", 0) >= 3:
        structural_flags.append(f"excessive subdomains ({int(features['count_subdomains'])})")
    if features.get("count_hyphens", 0) >= 3:
        structural_flags.append(f"excessive hyphens ({int(features['count_hyphens'])})")
    if features.get("count_percent", 0) >= 3:
        structural_flags.append(f"heavy URL encoding ({int(features['count_percent'])} '%')")
    if features.get("count_equal", 0) >= 3:
        structural_flags.append(f"complex query parameters ({int(features['count_equal'])} '=')")
    if features.get("digit_ratio", 0) >= 0.25:
        structural_flags.append(f"high digit ratio ({features['digit_ratio']})")
    if features.get("url_length", 0) >= 95:
        structural_flags.append(f"abnormally long URL ({int(features['url_length'])} chars)")

    for fragment in HOSTED_ABUSE_PATH_FRAGMENTS:
        if fragment in path_and_query:
            abuse_path_flags.append(f"contains '{fragment}' path pattern")

    has_deceptive_obfuscation = (
        features.get("has_ip", 0) == 1 or features.get("count_at", 0) > 0
    )
    has_multi_keywords = len(keyword_hits) >= 2
    has_keyword_plus_structure = len(keyword_hits) >= 1 and (
        len(structural_flags) >= 1 or len(abuse_path_flags) >= 1
    )
    has_multi_structure = len(structural_flags) >= 2

    has_strong_combination = (
        has_deceptive_obfuscation
        or has_multi_keywords
        or has_keyword_plus_structure
        or has_multi_structure
    )

    signal_count = (
        (1 if keyword_hits else 0)
        + len(structural_flags)
        + len(abuse_path_flags)
    )

    return {
        "keyword_hits": keyword_hits,
        "structural_flags": structural_flags,
        "abuse_path_flags": abuse_path_flags,
        "signal_count": signal_count,
        "has_strong_combination": has_strong_combination,
    }


class ThreatIntelChecker:
    """
    Combines local offline threat-intel checks with an optional VirusTotal lookup.
    """

    def __init__(self, raw_urls_path: str = RAW_URLS_PATH, dotenv_path: str = DOTENV_PATH):
        _load_dotenv_if_present(dotenv_path)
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
        Queries VirusTotal URL v3 GET endpoint only if VT_API_KEY is set.
        Never submits/uploads URLs and never visits the submitted URL.
        Never echoes or logs the API key.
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
                    "available": True,
                    "malicious": int(stats.get("malicious", 0)),
                    "suspicious": int(stats.get("suspicious", 0)),
                    "harmless": int(stats.get("harmless", 0)),
                }
        except urllib.error.HTTPError as err:
            if err.code == 404:
                # 404 in VirusTotal v3 GET /urls/{id} means no prior report exists (not an outage)
                return {"configured": True, "available": True, "not_found": True}
            if err.code in (401, 403):
                return {"configured": True, "available": False, "error": "API key unauthorized or invalid (HTTP 401/403)"}
            if err.code == 429:
                return {"configured": True, "available": False, "error": "VirusTotal rate limit exceeded (HTTP 429)"}
            return {"configured": True, "available": False, "error": f"HTTP {err.code}"}
        except urllib.error.URLError as err:
            return {"configured": True, "available": False, "error": f"Network error: {err.reason}"}
        except TimeoutError:
            return {"configured": True, "available": False, "error": "Request timed out"}
        except Exception as exc:
            return {"configured": True, "available": False, "error": f"Lookup error: {type(exc).__name__}"}

    def _classify_external_api(self, vt_result: Optional[Dict[str, Any]]) -> str:
        if vt_result is None:
            return "not_configured"
        if not vt_result.get("available", False):
            return "virustotal_unavailable"
        if vt_result.get("not_found", False):
            return "virustotal_not_found"
        if vt_result.get("malicious", 0) > 0:
            return "virustotal_matched"
        if vt_result.get("suspicious", 0) > 0:
            return "virustotal_suspicious"
        if vt_result.get("harmless", 0) > 0:
            return "virustotal_clean"
        return "virustotal_not_found"

    def check_url(self, url: str) -> Dict[str, Any]:
        """
        Evaluates a URL against VirusTotal (if configured), local PhishTank feed,
        and strict trusted root domains. Confirmed phishing always takes priority.
        Returns one of: KNOWN_PHISHING, SUSPICIOUS_REPUTATION, TRUSTED_DOMAIN,
        CLEAN, UNAVAILABLE, or UNKNOWN.
        """
        trimmed = url.strip()
        parsed = urlparse(trimmed)
        hostname = (parsed.hostname or "").lower()
        has_userinfo = bool(parsed.username or parsed.password or "@" in parsed.netloc)

        vt_result = self._query_virustotal(trimmed)
        external_api_status = self._classify_external_api(vt_result)

        # 1. Confirmed Malicious (External VirusTotal OR Local PhishTank) ALWAYS wins
        if external_api_status == "virustotal_matched":
            mal_count = vt_result["malicious"]
            return {
                "status": "KNOWN_PHISHING",
                "source": "VirusTotal API v3",
                "details": f"Flagged malicious by {mal_count} security engine(s) on VirusTotal.",
                "external_api": external_api_status,
            }

        if trimmed in self.known_phishing_urls:
            return {
                "status": "KNOWN_PHISHING",
                "source": "Local PhishTank Feed",
                "details": "Exact match found in PhishGuard's local verified PhishTank phishing dataset.",
                "external_api": external_api_status,
            }

        # 2. External VirusTotal Suspicious Flag
        if external_api_status == "virustotal_suspicious":
            susp_count = vt_result["suspicious"]
            return {
                "status": "SUSPICIOUS_REPUTATION",
                "source": "VirusTotal API v3",
                "details": f"Flagged suspicious by {susp_count} security engine(s) on VirusTotal.",
                "external_api": external_api_status,
            }

        # 3. Strict Reputable Domain Check (only after confirmed phishing checks pass)
        if hostname and not has_userinfo:
            for trusted in TRUSTED_ROOT_DOMAINS:
                if _matches_domain_boundary(hostname, trusted):
                    extra = ""
                    if external_api_status == "virustotal_unavailable":
                        extra = f" External VirusTotal unavailable ({vt_result.get('error', 'error')})."
                    elif external_api_status == "virustotal_clean":
                        extra = f" VirusTotal reported {vt_result.get('harmless', 0)} harmless detections."
                    return {
                        "status": "TRUSTED_DOMAIN",
                        "source": "Local Reputable Domain List",
                        "details": f"Hostname '{hostname}' matches verified domain '{trusted}'.{extra}",
                        "external_api": external_api_status,
                    }

        # 4. External VirusTotal Clean vs Unavailable vs Not-Found/Unconfigured
        if external_api_status == "virustotal_clean":
            harmless_count = vt_result.get("harmless", 0)
            return {
                "status": "CLEAN",
                "source": "VirusTotal API v3",
                "details": f"VirusTotal reported {harmless_count} harmless and 0 malicious/suspicious detections.",
                "external_api": external_api_status,
            }

        if external_api_status == "virustotal_unavailable":
            err_detail = vt_result.get("error", "service unreachable")
            return {
                "status": "UNAVAILABLE",
                "source": "VirusTotal API v3",
                "details": f"External reputation service unavailable ({err_detail}); falling back to ML + SHAP.",
                "external_api": external_api_status,
            }

        if external_api_status == "virustotal_not_found":
            return {
                "status": "UNKNOWN",
                "source": "VirusTotal API v3 & Local Threat Intel",
                "details": "No prior VirusTotal report and no local threat-feed match; relying on ML + SHAP.",
                "external_api": external_api_status,
            }

        return {
            "status": "UNKNOWN",
            "source": "Local Threat Intel",
            "details": "VirusTotal not configured and no local threat-feed match; relying on ML + SHAP.",
            "external_api": external_api_status,
        }


def compute_final_verdict(
    ml_prediction: str,
    ml_risk_score: float,
    threat_intel: Dict[str, Any],
    url: Optional[str] = None,
    features: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """
    Combines Random Forest ML output, URL structural signals, and Threat Intelligence
    into one of: 'PHISHING', 'SUSPICIOUS', or 'LEGITIMATE'.

    Returns:
        (final_verdict, verdict_reason)
    """
    ti_status = threat_intel.get("status", "UNKNOWN")
    ti_source = threat_intel.get("source", "Threat Intel")
    ext_api = threat_intel.get("external_api", "not_configured")

    # Rule 1: Confirmed phishing from threat intel ALWAYS takes precedence
    if ti_status == "KNOWN_PHISHING":
        return (
            "PHISHING",
            f"Confirmed malicious by {ti_source} (ML model risk: {ml_risk_score:.1f}%).",
        )

    # Rule 2: VirusTotal flagged suspicious
    if ti_status == "SUSPICIOUS_REPUTATION":
        if ml_prediction == "PHISHING":
            return (
                "PHISHING",
                f"Suspicious reputation reported by {ti_source} and flagged by ML model ({ml_risk_score:.1f}% risk).",
            )
        return (
            "SUSPICIOUS",
            f"Suspicious reputation reported by {ti_source} (ML model risk: {ml_risk_score:.1f}%).",
        )

    # Rule 3: Trusted root domain — NEVER auto-mark suspicious combinations as LEGITIMATE
    if ti_status == "TRUSTED_DOMAIN":
        signals = _inspect_url_suspicious_signals(url=url, features=features)
        if signals["has_strong_combination"] and (
            ml_prediction == "PHISHING" or ml_risk_score >= 50.0
        ):
            reasons: List[str] = []
            if signals["keyword_hits"]:
                reasons.append(f"keywords={','.join(signals['keyword_hits'][:3])}")
            if signals["structural_flags"]:
                reasons.extend(signals["structural_flags"][:2])
            if signals["abuse_path_flags"]:
                reasons.extend(signals["abuse_path_flags"][:2])
            signal_summary = "; ".join(reasons) if reasons else "suspicious lexical structure"
            return (
                "SUSPICIOUS",
                f"Domain matches {ti_source}, but URL shows combined suspicious signals ({signal_summary}) "
                f"and ML flagged {ml_risk_score:.1f}% risk. Treat with caution.",
            )

        if ml_prediction == "PHISHING":
            return (
                "LEGITIMATE",
                f"Verified by {ti_source} with no combined suspicious URL patterns "
                f"(ML lexical score: {ml_risk_score:.1f}%).",
            )
        return (
            "LEGITIMATE",
            f"Verified by {ti_source} and confirmed legitimate by ML model ({ml_risk_score:.1f}% risk).",
        )

    # Rule 4: External VirusTotal CLEAN — preserve conflict if ML flags phishing
    if ti_status == "CLEAN":
        if ml_prediction == "PHISHING":
            return (
                "SUSPICIOUS",
                f"Conflict: {ti_source} reported no known threats, but ML model flagged phishing risk "
                f"({ml_risk_score:.1f}%). Preserving caution.",
            )
        return (
            "LEGITIMATE",
            f"Reported clean by {ti_source} and confirmed legitimate by ML model ({ml_risk_score:.1f}% risk).",
        )

    # Rule 5: External reputation service UNAVAILABLE — clearly distinguish from CLEAN
    if ti_status == "UNAVAILABLE":
        return (
            ml_prediction,
            f"External reputation check unavailable ({ext_api}); decision based on Random Forest ML model "
            f"({ml_risk_score:.1f}% phishing risk).",
        )

    # Rule 6: UNKNOWN (no local match, VT not configured or not found)
    return (
        ml_prediction,
        f"Determined by Random Forest ML model ({ml_risk_score:.1f}% phishing risk); no threat-intel match.",
    )
