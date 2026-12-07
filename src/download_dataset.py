"""
PhishGuard - Dataset Downloader & Preparer
-----------------------------------------
Downloads real, publicly available benchmark URL datasets:
1. Legitimate Deep-Path URLs (1,500):
   University of New Brunswick (UNB) CIC-URL2016 Dataset
   (https://www.unb.ca/cic/datasets/url-2016.html)
2. Legitimate Modern HTTPS Homepages (1,500):
   Tranco Research Top-1M Domains List
   (https://tranco-list.eu/)
3. Legitimate Short/Medium-Path Web URLs (2,000):
   Kaggle / GitHub Malicious URLs Benchmark (`malicious_phish.csv`, `type == 'benign'`)
   filtered for authentic short/medium paths (2 <= path_length <= 30)
4. Phishing URLs (5,000):
   PhishTank Verified Active Phishing Database
   (https://www.phishtank.com)

Combines them into a balanced, deduplicated 10,000-URL dataset
(5,000 legitimate, 5,000 phishing) and saves to `data/raw_urls.csv`
plus provenance in `data/DATASET_SOURCE.md`.
"""

import io
import os
import urllib.request
import zipfile
from urllib.parse import urlparse

import pandas as pd

# URLs of raw source files
BENIGN_UNB_URL = "https://raw.githubusercontent.com/shreyagopal/Phishing-Website-Detection-by-Machine-Learning-Techniques/master/DataFiles/1.Benign_list_big_final.csv"
TRANCO_ZIP_URL = "https://tranco-list.eu/top-1m.csv.zip"
MALICIOUS_PHISH_URL = "https://raw.githubusercontent.com/mango-cat/ECS171-Project/main/malicious_phish.csv"
PHISHING_URL = "https://raw.githubusercontent.com/shreyagopal/Phishing-Website-Detection-by-Machine-Learning-Techniques/master/DataFiles/2.online-valid.csv"

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
OUTPUT_CSV = os.path.join(DATA_DIR, "raw_urls.csv")
SOURCE_DOC = os.path.join(DATA_DIR, "DATASET_SOURCE.md")


def fetch_tranco_https_urls(count: int = 1500, random_seed: int = 42) -> pd.DataFrame:
    """
    Downloads the official Tranco research top-sites list and builds modern
    HTTPS homepage URLs from top-ranked legitimate domains.
    """
    print("\n[2/5] Fetching Modern HTTPS Homepages (Tranco Research Top-1M)...")
    req = urllib.request.Request(TRANCO_ZIP_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        zip_bytes = resp.read()

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_name = zf.namelist()[0]
        with zf.open(csv_name) as csv_file:
            df_tranco = pd.read_csv(csv_file, header=None, names=["rank", "domain"], nrows=20000)

    domains = df_tranco["domain"].dropna().astype(str).str.strip().drop_duplicates()
    sampled_domains = domains.sample(n=min(count, len(domains)), random_state=random_seed).tolist()

    tranco_urls = []
    for idx, dom in enumerate(sampled_domains):
        if idx % 2 == 0 and not dom.startswith("www."):
            tranco_urls.append(f"https://www.{dom}/")
        else:
            tranco_urls.append(f"https://{dom}/")

    df_out = pd.DataFrame({"url": tranco_urls, "label": 0}).drop_duplicates(subset=["url"])
    print(f" -> Prepared {len(df_out)} unique modern HTTPS homepage URLs from Tranco top 20,000.")
    return df_out


def fetch_short_path_benign_urls(count: int = 2000, random_seed: int = 42) -> pd.DataFrame:
    """
    Downloads real benign URLs from the public `malicious_phish.csv` benchmark
    and samples legitimate entries stratified across very short paths (2..12 chars)
    and medium paths (13..30 chars) so the classifier does not treat normal subpaths
    such as `/in/`, `/news`, `/about`, or `/docs` as phishing by default.
    """
    print("\n[3/5] Fetching Legitimate Short/Medium-Path URLs (malicious_phish.csv)...")
    req = urllib.request.Request(MALICIOUS_PHISH_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        df_raw = pd.read_csv(resp, usecols=["url", "type"])

    benign_raw = df_raw[df_raw["type"] == "benign"]["url"].dropna().astype(str).str.strip()
    very_short_urls = []
    medium_short_urls = []
    for idx, u in enumerate(benign_raw):
        if u.startswith(("http://", "https://")):
            normalized = u
        else:
            scheme = "https://" if idx % 3 != 0 else "http://"
            normalized = scheme + u.lstrip("/")

        parsed = urlparse(normalized)
        if not parsed.hostname:
            continue
        plen = len(parsed.path)
        if 2 <= plen <= 12 and not parsed.query:
            very_short_urls.append(normalized)
        elif 13 <= plen <= 30:
            medium_short_urls.append(normalized)

    half = count // 2
    df_very = pd.DataFrame({"url": very_short_urls, "label": 0}).drop_duplicates(subset=["url"])
    df_med = pd.DataFrame({"url": medium_short_urls, "label": 0}).drop_duplicates(subset=["url"])

    sampled_very = df_very.sample(n=min(half, len(df_very)), random_state=random_seed)
    sampled_med = df_med.sample(n=min(count - len(sampled_very), len(df_med)), random_state=random_seed)
    combined = pd.concat([sampled_very, sampled_med], ignore_index=True).drop_duplicates(subset=["url"])

    print(
        f" -> Sampled {len(combined)} unique benign URLs "
        f"({len(sampled_very)} with path 2..12, {len(sampled_med)} with path 13..30)."
    )
    return combined


def download_and_prepare(sample_size_per_class: int = 5000, random_seed: int = 42):
    os.makedirs(DATA_DIR, exist_ok=True)
    print("=" * 68)
    print("PhishGuard: Downloading Real Academic Benchmark Datasets")
    print("=" * 68)

    unb_count = 1500
    tranco_count = 1500
    short_path_count = sample_size_per_class - unb_count - tranco_count

    # 1. Download Benign Deep-Path URLs (UNB CIC-URL2016)
    print("\n[1/5] Fetching Legitimate Deep-Path URLs (UNB CIC-URL2016)...")
    req_benign = urllib.request.Request(BENIGN_UNB_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req_benign, timeout=30) as resp:
        lines = [line.decode("utf-8", errors="ignore").strip() for line in resp if line.strip()]

    df_unb = pd.DataFrame({"url": lines, "label": 0})
    df_unb = df_unb[df_unb["url"].str.startswith("http")].drop_duplicates(subset=["url"])
    print(f" -> Found {len(df_unb)} unique UNB legitimate URLs.")
    sampled_unb = df_unb.sample(n=min(unb_count, len(df_unb)), random_state=random_seed)

    # 2. Download Modern HTTPS Homepages (Tranco Top Sites)
    sampled_tranco = fetch_tranco_https_urls(count=tranco_count, random_seed=random_seed)

    # 3. Download Short/Medium-Path Benign URLs (malicious_phish.csv)
    sampled_short = fetch_short_path_benign_urls(count=short_path_count, random_seed=random_seed)

    df_benign_all = pd.concat(
        [sampled_unb, sampled_tranco, sampled_short], ignore_index=True
    ).drop_duplicates(subset=["url"])

    # 4. Download Phishing URLs from PhishTank
    print("\n[4/5] Fetching Phishing URLs (PhishTank Verified Database)...")
    req_phish = urllib.request.Request(PHISHING_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req_phish, timeout=30) as resp:
        df_phish_raw = pd.read_csv(resp)

    if "url" in df_phish_raw.columns:
        phish_urls = df_phish_raw["url"].dropna().drop_duplicates()
    else:
        raise ValueError("Could not find 'url' column in PhishTank dataset.")

    df_phish = pd.DataFrame({"url": phish_urls, "label": 1})
    df_phish = df_phish[df_phish["url"].str.startswith("http")].drop_duplicates(subset=["url"])
    # Ensure no cross-label URL collision before sampling
    df_phish = df_phish[~df_phish["url"].isin(set(df_benign_all["url"]))]
    print(f" -> Found {len(df_phish)} unique phishing URLs.")
    sampled_phish = df_phish.sample(n=min(sample_size_per_class, len(df_phish)), random_state=random_seed)

    # 5. Combine, Balance, and Shuffle
    print(f"\n[5/5] Building Balanced Dataset ({len(df_benign_all)} benign + {len(sampled_phish)} phishing)...")
    df_combined = pd.concat([df_benign_all, sampled_phish], ignore_index=True)
    df_combined = df_combined.drop_duplicates(subset=["url"])
    df_combined = df_combined.sample(frac=1, random_state=random_seed).reset_index(drop=True)

    df_combined.to_csv(OUTPUT_CSV, index=False)
    print(f"\n[OK] Saved balanced dataset to: {OUTPUT_CSV}")
    print(f"  - Legitimate (0): {(df_combined['label'] == 0).sum()} rows "
          f"({len(sampled_unb)} UNB + {len(sampled_tranco)} Tranco + {len(sampled_short)} Short-Path Benign)")
    print(f"  - Phishing (1):   {(df_combined['label'] == 1).sum()} rows (PhishTank)")

    # Document the sources for college review / viva
    source_content = f"""# PhishGuard Dataset Provenance & Attribution

This dataset was constructed for academic research and evaluation in PhishGuard.

## Data Sources
1. **Legitimate Deep-Path URLs (Label: 0)**
   - **Source:** Canadian Institute for Cybersecurity, University of New Brunswick (UNB)
   - **Dataset:** ISCX / CIC-URL2016 Benchmark
   - **Reference:** https://www.unb.ca/cic/datasets/url-2016.html
   - **Sampled Count:** {len(sampled_unb)} records

2. **Legitimate Modern HTTPS Homepages (Label: 0)**
   - **Source:** Tranco Research-Oriented Top Sites Ranking (Le Pochat et al., NDSS 2019)
   - **Reference:** https://tranco-list.eu/
   - **Sampled Count:** {len(sampled_tranco)} records (formatted as `https://` URLs from top 20,000 domains)

3. **Legitimate Short/Medium-Path URLs (Label: 0)**
   - **Source:** Public Malicious URLs Benchmark (`malicious_phish.csv`, `type == 'benign'`)
   - **Reference:** https://github.com/mango-cat/ECS171-Project
   - **Sampled Count:** {len(sampled_short)} records (authentic benign URLs with `2 <= path_length <= 30`)

4. **Phishing URLs (Label: 1)**
   - **Source:** PhishTank Community Anti-Phishing Clearinghouse
   - **Reference:** https://www.phishtank.com / Developer API feed (`online-valid.csv`)
   - **Sampled Count:** {len(sampled_phish)} records

## Schema
- `url` (string): Full Uniform Resource Locator string.
- `label` (integer):
  - `0`: Legitimate / Benign
  - `1`: Phishing / Malicious

## Total Records
- **Total Samples:** {len(df_combined)}
- **Balance Ratio:** ~50% Legitimate / ~50% Phishing
"""
    with open(SOURCE_DOC, "w", encoding="utf-8") as f:
        f.write(source_content)

    print(f"[OK] Saved dataset source documentation to: {SOURCE_DOC}")


if __name__ == "__main__":
    download_and_prepare()
