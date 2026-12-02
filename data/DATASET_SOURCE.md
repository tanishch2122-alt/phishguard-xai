# PhishGuard Dataset Provenance & Attribution

This dataset was constructed for academic research and evaluation in PhishGuard.

## Data Sources
1. **Legitimate Deep-Path URLs (Label: 0)**
   - **Source:** Canadian Institute for Cybersecurity, University of New Brunswick (UNB)
   - **Dataset:** ISCX / CIC-URL2016 Benchmark
   - **Reference:** https://www.unb.ca/cic/datasets/url-2016.html
   - **Sampled Count:** 2500 records

2. **Legitimate Modern HTTPS Homepages (Label: 0)**
   - **Source:** Tranco Research-Oriented Top Sites Ranking (Le Pochat et al., NDSS 2019)
   - **Reference:** https://tranco-list.eu/
   - **Sampled Count:** 2500 records (formatted as `https://` URLs from top 20,000 domains)

3. **Phishing URLs (Label: 1)**
   - **Source:** PhishTank Community Anti-Phishing Clearinghouse
   - **Reference:** https://www.phishtank.com / Developer API feed (`online-valid.csv`)
   - **Sampled Count:** 5000 records

## Schema
- `url` (string): Full Uniform Resource Locator string.
- `label` (integer):
  - `0`: Legitimate / Benign
  - `1`: Phishing / Malicious

## Total Records
- **Total Samples:** 10000
- **Balance Ratio:** ~50% Legitimate / ~50% Phishing
