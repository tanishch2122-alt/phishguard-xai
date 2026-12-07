# PhishGuard: An Explainable Multi-Layer Phishing Detection & Risk Assessment System

## 1. Problem Statement
Phishing attacks use deceptive URLs that impersonate trusted brands or hide malicious destinations behind misleading paths, raw IP addresses, and special characters. Standard machine learning classifiers act as opaque "black boxes" without explaining *why* a URL was flagged, while static blocklists miss newly created phishing links. Moreover, naively visiting suspicious URLs to inspect webpage HTML exposes users and scanners to malware or drive-by exploits.

## 2. Objectives
- Analyze URLs safely by processing only **URL text strings** in memory without ever opening, fetching, or visiting suspicious websites.
- Compare Logistic Regression, Decision Tree, and Random Forest models on a balanced, real-world URL dataset.
- Provide transparent local feature explanations using **SHAP** (`TreeExplainer`).
- Combine ML classification with multi-source Threat Intelligence (local PhishTank feed, strict domain-boundary reputation checks, and optional VirusTotal v3 API lookup).
- Deliver a user-triggered **Google Chrome Extension (Manifest V3)** backed by **FastAPI** and **SQLite** scan history.

---

## 3. System Architecture

```text
+-----------------------------------+       POST /api/scan        +------------------------------------+
|  Google Chrome Extension (MV3)    | --------------------------> |         FastAPI Backend            |
|  - activeTab permission           |                             |  - Pydantic URL Validation         |
|  - User clicks "Scan This Page"   | <-------------------------- |  - 16-Feature Lexical Extractor    |
|  - Renders PHISHING / SUSPICIOUS  |    JSON (Verdict + SHAP +   |  - Random Forest + SHAP Explainer  |
|    / LEGITIMATE + Risk Level      |     Threat Intel + History) |  - Threat Intel + Verdict Engine   |
+-----------------------------------+                             |  - SQLite (`data/scan_history.db`) |
                                                                  +------------------------------------+
                                                                                    |
                                                                    (Optional, if VT_API_KEY is set)
                                                                                    v
                                                                   VirusTotal API v3 GET /urls/{id}
                                                                   (Never visits target URL)
```

---

## 4. Technology Stack
- **Language:** Python 3.14
- **Machine Learning & Explainability:** `scikit-learn`, `shap`, `pandas`, `numpy`, `joblib`
- **Backend API:** `FastAPI`, `Uvicorn`, `Pydantic`
- **Persistence:** `sqlite3` (Python standard library)
- **Browser Extension:** Chrome Manifest V3 (`HTML5`, `CSS3`, Vanilla `JavaScript`, `activeTab` API)
- **Standalone Web UI (Preserved):** HTML / CSS / JavaScript served by FastAPI at `/`

---

## 5. Dataset Sources & Limitations (`data/DATASET_SOURCE.md`)
The benchmark dataset (`data/raw_urls.csv`) contains **9,999** unique, deduplicated URLs:
1. **Legitimate Deep-Path URLs (1,500):** University of New Brunswick (UNB) ISCX / CIC-URL2016.
2. **Legitimate Modern HTTPS Homepages (1,500):** Tranco Research Top-1M (`https://tranco-list.eu/`).
3. **Legitimate Short/Medium-Path URLs (2,000):** Public Malicious URLs Benchmark (`malicious_phish.csv`, `type == 'benign'`, stratified across `2..12` and `13..30` path lengths).
4. **Phishing URLs (5,000):** PhishTank Verified Active Phishing Feed (`online-valid.csv`).

**Limitations:**
- Lexical datasets capture URL text patterns, not live page DOM content or TLS certificate age.
- Earlier model iterations exhibited **99.20%** (2016 UNB-only benign vs. 2020 PhishTank) and **97.25%** (adding `/` Tranco homepages only) holdout accuracies due to length and path-length bias, which caused false positives on modern URLs like `https://www.netflix.com/in/`. Adding authentic short/medium-path benign URLs resolved that bias and yielded a realistic **88.95%** ML accuracy.

---

## 6. URL Feature Extraction (`src/feature_extraction.py`)
`extract_features_from_url(url)` parses URL strings offline using `urllib.parse` and regex to produce **16 numeric features**:
`url_length`, `domain_length`, `path_length`, `count_dots`, `count_hyphens`, `count_at`, `count_question`, `count_equal`, `count_percent`, `count_slash`, `count_digits`, `digit_ratio`, `count_subdomains`, `has_ip`, `is_https`, `has_suspicious_keyword`.

---

## 7. Random Forest Model & Evaluation (`src/train.py`)
Models were trained on an 80/20 stratified split (`7,999` train / `2,000` holdout test, `random_state=42` with `StandardScaler` fit inside a `Pipeline` for Logistic Regression to prevent leakage).

| Model | Accuracy | Precision (Phish) | Recall (Phish) | F1-Score | Confusion Matrix (`[TN, FP] / [FN, TP]`) |
|---|---:|---:|---:|---:|---|
| Logistic Regression | 78.85% | 81.81% | 74.20% | 77.82% | `[835, 165] / [258, 742]` |
| Decision Tree | 84.65% | 86.82% | 81.70% | 84.18% | `[876, 124] / [183, 817]` |
| **Random Forest (Saved)** | **88.95%** | **88.45%** | **89.60%** | **89.02%** | **`[883, 117] / [104, 896]`** |

Saved artifact: `models/best_model.joblib`.

---

## 8. SHAP Explainability (`src/explain.py`)
`PhishGuardExplainer` attaches `shap.TreeExplainer` to the saved Random Forest classifier, computes exact class-1 (phishing) Shapley values for all 16 features, verifies mathematical additivity (`Base Value + Sum(SHAP) == Predicted Probability`), and returns the Top 5 contributing features.

---

## 9. Threat-Intelligence Integration (`src/threat_intel.py`)
`ThreatIntelChecker` supports five explicit reputation statuses:
- `KNOWN_PHISHING`: Confirmed malicious via VirusTotal (`malicious > 0`) or local PhishTank feed (highest priority).
- `SUSPICIOUS_REPUTATION`: VirusTotal reports `suspicious > 0`.
- `TRUSTED_DOMAIN`: Exact or proper-subdomain boundary match against reputable root domains (never overrides `KNOWN_PHISHING`).
- `CLEAN`: VirusTotal reports positive `harmless` detections with `0` malicious/suspicious.
- `UNAVAILABLE`: VirusTotal API key invalid (`401/403`), rate-limited (`429`), `5xx`, timeout, or network error (never treated as `CLEAN`).
- `UNKNOWN`: VirusTotal not configured / `404` not found and no local match.

**Privacy Guarantee:** PhishGuard only calls VirusTotal's read-only `GET /api/v3/urls/{url_id}` endpoint when `VT_API_KEY` is configured. It **never** uploads/submits unseen private URLs and **never** opens or visits scanned URLs.

---

## 10. Final Risk-Decision Logic (`compute_final_verdict`)
`ml_prediction`, `ml_risk_score`, `threat_intel_status`, `final_verdict`, `risk_level`, and `verdict_reason` are kept separate in every response:
1. `KNOWN_PHISHING` $\rightarrow$ **`PHISHING`** (`HIGH`)
2. `SUSPICIOUS_REPUTATION` $\rightarrow$ **`PHISHING`** (`HIGH`) if ML flags phishing, else **`SUSPICIOUS`** (`MEDIUM`)
3. `TRUSTED_DOMAIN` $\rightarrow$ **`SUSPICIOUS`** (`MEDIUM`) if combined suspicious signals (`keywords`, structural flags, `/forms/` abuse paths) **and** ML flags phishing (`>= 50%`); otherwise **`LEGITIMATE`** (`LOW`)—avoiding false positives on single words like `/login`
4. `CLEAN` + ML `PHISHING` $\rightarrow$ **`SUSPICIOUS`** (`MEDIUM`, conflict preserved); `CLEAN` + ML `LEGITIMATE` $\rightarrow$ **`LEGITIMATE`** (`LOW`)
5. `UNAVAILABLE` or `UNKNOWN` $\rightarrow$ falls back to `ml_prediction` with an explicit explanation.

---

## 11. Backend Setup Instructions
1. Install dependencies from `phishguard/`:
   ```powershell
   pip install -r requirements.txt
   ```
2. Start the FastAPI server from `MINI_P/`:
   ```powershell
   python -m uvicorn phishguard.src.app:app --host 127.0.0.1 --port 8000
   ```
   Endpoints:
   - `GET /api/health`
   - `POST /api/scan`
   - `GET /api/history`
   - `DELETE /api/history`
   - `GET /` (standalone web demo UI) and `GET /docs` (Swagger UI)

---

## 12. Chrome Extension Installation Instructions
1. Open Google Chrome and navigate to `chrome://extensions/`.
2. Enable **Developer mode** (top-right toggle).
3. Click **Load unpacked** and select `phishguard/extension`.
4. Open any `http://` or `https://` tab, click the **PhishGuard** toolbar icon, and click **Scan This Page**.

---

## 13. Configuring VirusTotal API Key (Optional)
PhishGuard works 100% offline without an API key. To enable optional VirusTotal v3 reputation lookups:
- Option A (PowerShell session): `$env:VT_API_KEY = "your_api_key_here"`
- Option B (local `.env` inside `phishguard/`):
  ```env
  VT_API_KEY=your_api_key_here
  ```
  `.gitignore` ignores `.env` and `*.db` files—never commit API keys or `.env` files to GitHub.

---

## 14. Running Tests
All automated tests run strictly offline (mocking VirusTotal HTTP calls):
```powershell
python phishguard/src/test_threat_intel.py
python phishguard/src/test_api.py
python phishguard/src/explain.py
```

---

## 15. Sample Outputs (`POST /api/scan`)
- **`https://www.netflix.com/in/`:** `ml_prediction: "LEGITIMATE"` (`48.37%`), `threat_intel_status: "TRUSTED_DOMAIN"`, `final_verdict: "LEGITIMATE"`, `risk_level: "LOW"`
- **`https://docs.google.com/forms/d/e/verify-account-login-update/viewform`:** `ml_prediction: "PHISHING"` (`91.9%`), `threat_intel_status: "TRUSTED_DOMAIN"`, `final_verdict: "SUSPICIOUS"`, `risk_level: "MEDIUM"`
- **`http://appleid.apple.com-verification-secure.com/login`:** `ml_prediction: "PHISHING"` (`93.17%`), `threat_intel_status: "UNKNOWN"`, `final_verdict: "PHISHING"`, `risk_level: "HIGH"`

---

## 16. Limitations & Future Enhancements
- **Lexical Scope:** Inspects only URL strings; cannot detect phishing hosted on clean shorteners or compromised domains with zero URL-level anomalies without external threat intel or HTML inspection.
- **No Active Page Crawling:** Intentionally avoids fetching pages for user safety.
- **Future Enhancements:** Add WHOIS domain-age features (server-side), support additional threat feeds (URLhaus / OpenPhish), and expand multi-class URL categorization (malware / defacement).
