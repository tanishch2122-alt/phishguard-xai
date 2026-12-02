"""
PhishGuard - Safe Lexical URL Feature Extraction
------------------------------------------------
Extracts structural and lexical features from URL strings without ever visiting,
pinging, or sending network requests to the target URL.

This ensures 100% safe analysis of untrusted and malicious URLs.
"""

import re
from urllib.parse import urlparse
import pandas as pd


# Commonly abused phishing keywords
SUSPICIOUS_KEYWORDS = [
    "login", "verify", "verification", "update", "banking", "secure",
    "account", "signin", "sign-in", "password", "credential", "confirm",
    "wallet", "authenticate", "auth", "support", "service", "billing",
    "ebayisapi", "webscr", "appleid", "paypal"
]

# IPv4 regex pattern
IPV4_PATTERN = re.compile(
    r"^(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}"
    r"(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)$"
)


def extract_features_from_url(url: str) -> dict:
    """
    Extracts 16 lexical and structural features from a single URL string.
    
    Parameters:
        url (str): The raw URL string to inspect.
        
    Returns:
        dict: Feature name -> numeric feature value.
    """
    url_str = str(url).strip()
    
    # Prepend scheme if missing so urlparse functions properly
    if not url_str.startswith(("http://", "https://")):
        parsed = urlparse("http://" + url_str)
        is_https = 0
    else:
        parsed = urlparse(url_str)
        is_https = 1 if parsed.scheme.lower() == "https" else 0

    netloc = parsed.netloc.lower()
    path = parsed.path
    query = parsed.query
    
    # Remove port if present for domain inspection
    domain = netloc.split(":")[0] if ":" in netloc else netloc

    # Check for IP address in host
    has_ip = 1 if IPV4_PATTERN.match(domain) else 0

    # Subdomain count
    domain_parts = [p for p in domain.split(".") if p]
    count_subdomains = max(0, len(domain_parts) - 2) if len(domain_parts) > 2 else 0

    # Digits count & ratio
    digit_count = sum(c.isdigit() for c in url_str)
    url_len = max(len(url_str), 1)
    digit_ratio = round(digit_count / url_len, 4)

    # Check for suspicious keywords
    lower_url = url_str.lower()
    has_suspicious_keyword = 1 if any(kw in lower_url for kw in SUSPICIOUS_KEYWORDS) else 0

    # Feature dictionary with descriptive names
    features = {
        "url_length": len(url_str),
        "domain_length": len(domain),
        "path_length": len(path),
        "count_dots": url_str.count("."),
        "count_hyphens": url_str.count("-"),
        "count_at": url_str.count("@"),
        "count_question": url_str.count("?"),
        "count_equal": url_str.count("="),
        "count_percent": url_str.count("%"),
        "count_slash": url_str.count("/"),
        "count_digits": digit_count,
        "digit_ratio": digit_ratio,
        "count_subdomains": count_subdomains,
        "has_ip": has_ip,
        "is_https": is_https,
        "has_suspicious_keyword": has_suspicious_keyword,
    }

    return features


def extract_features_from_dataframe(df: pd.DataFrame, url_column: str = "url") -> pd.DataFrame:
    """
    Extracts features for all URLs in a DataFrame.
    
    Parameters:
        df (pd.DataFrame): DataFrame containing raw URLs.
        url_column (str): Name of the column containing URL strings.
        
    Returns:
        pd.DataFrame: New DataFrame containing the extracted features.
    """
    feature_records = [extract_features_from_url(u) for u in df[url_column]]
    features_df = pd.DataFrame(feature_records)
    return features_df


if __name__ == "__main__":
    # Quick self-test with sample benign and phishing-like URLs
    test_urls = [
        "https://www.google.com",
        "https://en.wikipedia.org/wiki/Phishing",
        "http://192.168.1.1/paypal/verify-account/login.php?ref=update&user=test",
        "http://appleid.apple.com-verify-account.update-now.ru/auth"
    ]
    
    print("Testing safe feature extraction on sample URLs:")
    for u in test_urls:
        feats = extract_features_from_url(u)
        print(f"\nURL: {u}")
        print(f"  - Length: {feats['url_length']}, Dots: {feats['count_dots']}, Hyphens: {feats['count_hyphens']}")
        print(f"  - Has IP: {feats['has_ip']}, HTTPS: {feats['is_https']}, Suspicious Keyword: {feats['has_suspicious_keyword']}")
