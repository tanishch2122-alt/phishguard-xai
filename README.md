# PhishGuard — Explainable AI Phishing URL Detector

PhishGuard is a 3rd-year CSE academic mini-project that detects phishing URLs **100% offline** using lexical URL analysis, Machine Learning (Random Forest), **SHAP** (Explainable AI), local Threat Intelligence, SQLite scan logging, a **FastAPI** backend, and a **Chrome Extension (Manifest V3)**.

> **Safety Notice:** PhishGuard inspects only the URL text string in memory. It **never** fetches, pings, or visits suspicious target URLs. Statistical risk scores are not proof of real-world safety or maliciousness.

---

## Features
- **Offline Lexical Feature Extraction (`src/feature_extraction.py`):** Extracts 16 structural and syntactic URL features (URL/domain/path lengths, dot/hyphen/digit counts, `@`/`%`/`?`/`=` indicators, subdomain count, raw IP detection, HTTPS flag, and suspicious keyword checks).
- **Model Training & Comparison (`src/train.py`):** Trains and compares Logistic Regression, Decision Tree, and Random Forest on a balanced 10,000-URL dataset (80/20 stratified split) and saves the winning model (`models/best_model.joblib`).
- **Explainable AI (`src/explain.py`):** Uses `shap.TreeExplainer` to compute exact per-feature Shapley contributions and highlight the Top 5 reasons behind each prediction.
- **Threat Intelligence (`src/threat_intel.py`):** Cross-checks URLs offline against the local PhishTank feed and a strict domain-boundary trusted-domain list (plus optional VirusTotal v3 lookup if `VT_API_KEY` is configured in the environment).
- **SQLite Scan History (`src/database.py`):** Persists scan results locally in `data/scan_history.db`.
- **FastAPI Backend (`src/app.py`):** Exposes `POST /api/scan`, `GET /api/history`, and `GET /api/health`, and serves the static web interface (`frontend/`).
- **Chrome Extension MV3 (`extension/`):** Reads the active tab's URL via `activeTab` permission on click and displays the combined verdict, ML risk score, Threat Intelligence status, Top 5 SHAP explanations, and recent SQLite scan history.

---

## Dataset Sources (`data/DATASET_SOURCE.md`)
Balanced **10,000-URL** dataset (5,000 Legitimate, 5,000 Phishing):
1. **Legitimate Deep-Path URLs (2,500):** University of New Brunswick (UNB) ISCX / CIC-URL2016 Benchmark.
2. **Legitimate Modern HTTPS Homepages (2,500):** Tranco Research-Oriented Top Sites List (`https://tranco-list.eu/`).
3. **Phishing URLs (5,000):** PhishTank Verified Active Phishing Feed (`online-valid.csv`).

---

## Model Evaluation Results (2,000-URL Holdout Test Set)

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 84.35% | 86.20% | 81.80% | 83.94% |
| Decision Tree | 96.25% | 97.63% | 94.80% | 96.19% |
| **Random Forest (Selected)** | **97.25%** | **98.66%** | **95.80%** | **97.21%** |

---

## Project Structure

```text
phishguard/
├── data/
│   ├── DATASET_SOURCE.md      # Academic dataset citations
│   ├── raw_urls.csv           # 10,000 balanced URLs
│   └── processed_features.csv # Extracted 16-feature dataset
├── extension/                 # Chrome Extension (Manifest V3)
│   ├── manifest.json
│   ├── popup.html
│   ├── popup.css
│   ├── popup.js
│   └── icons/
├── frontend/                  # Standalone web demo UI
│   ├── index.html
│   ├── style.css
│   └── app.js
├── models/
│   └── best_model.joblib      # Trained Random Forest model & metadata
├── src/
│   ├── app.py                 # FastAPI backend & static mount
│   ├── database.py            # SQLite scan history persistence
│   ├── download_dataset.py    # Benchmark dataset downloader
│   ├── explain.py             # SHAP TreeExplainer engine
│   ├── feature_extraction.py  # 16-feature offline URL parser
│   ├── test_api.py            # Automated backend verification tests
│   ├── threat_intel.py        # Offline threat feeds + optional VT lookup
│   └── train.py               # Model training & evaluation
├── .gitignore
├── README.md
└── requirements.txt
```

---

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the FastAPI Backend
From the parent folder (`MINI_P/`):
```bash
python -m uvicorn phishguard.src.app:app --host 127.0.0.1 --port 8000
```
*(Or from inside `phishguard/`: `python -m uvicorn src.app:app --host 127.0.0.1 --port 8000`)*

### 3. Load the Chrome Extension (Manifest V3)
1. Open Chrome and go to `chrome://extensions/`.
2. Enable **Developer mode** (top right).
3. Click **Load unpacked** and select the `phishguard/extension` folder.
4. Visit any `http://` or `https://` webpage, click the **PhishGuard** toolbar icon, and click **Scan This Page**.

You can also view the standalone web UI at `http://127.0.0.1:8000/` and Swagger API docs at `http://127.0.0.1:8000/docs`.
