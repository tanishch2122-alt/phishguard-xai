"""
PhishGuard - FastAPI Backend
----------------------------
Serves the machine learning inference, SHAP explainability, Threat Intelligence,
and SQLite scan history API:
- POST /api/scan    : Accepts a URL string, runs offline lexical extraction,
                      Random Forest + SHAP, and safe threat-intel checks, then
                      saves history to local SQLite (`data/scan_history.db`).
- GET /api/history  : Retrieves recent scan records from SQLite.
- DELETE /api/history : Clears stored scan records from SQLite.
- GET /api/health   : Returns system health, model, and database readiness.
- Serves static frontend assets from `frontend/` directory.

Safety Assurance:
PhishGuard analyzes URL text locally and NEVER visits, fetches, or opens
submitted suspicious URLs. Optional VirusTotal lookups query only VirusTotal's
API using the URL identifier when `VT_API_KEY` is configured.
"""

import os
import sys
from contextlib import asynccontextmanager
from typing import List, Dict, Any, Optional
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

# Setup paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "best_model.joblib")

sys.path.append(BASE_DIR)
from src.database import clear_history, get_recent_scans, init_db, save_scan
from src.explain import PhishGuardExplainer
from src.threat_intel import ThreatIntelChecker, compute_final_verdict

# Global singletons (loaded ONCE during application startup)
explainer: Optional[PhishGuardExplainer] = None
threat_intel_checker: Optional[ThreatIntelChecker] = None


def get_explainer() -> PhishGuardExplainer:
    """
    Returns the singleton PhishGuardExplainer instance, initializing it if necessary.
    Ensures model and TreeExplainer are loaded once and reused across all requests.
    """
    global explainer
    if explainer is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Trained model not found at {MODEL_PATH}. "
                "Please run src/train.py first."
            )
        print("[+] Loading Random Forest model and initializing SHAP TreeExplainer...")
        explainer = PhishGuardExplainer(model_path=MODEL_PATH)
        print(f"[OK] Explainer loaded successfully for model: {explainer.model_name}")
    return explainer


def get_threat_intel() -> ThreatIntelChecker:
    """
    Returns the singleton ThreatIntelChecker instance, initializing it if necessary.
    """
    global threat_intel_checker
    if threat_intel_checker is None:
        print("[+] Initializing Threat Intelligence checker...")
        threat_intel_checker = ThreatIntelChecker()
    return threat_intel_checker


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager:
    Loads the trained Random Forest model, SHAP TreeExplainer, Threat Intel feed,
    and SQLite scan database ONCE when the server boots.
    """
    print("=" * 60)
    print("PhishGuard Backend: Initializing Startup Services...")
    print("=" * 60)
    get_explainer()
    get_threat_intel()
    init_db()
    print("[OK] SQLite scan history database ready.")
    print("[OK] PhishGuard API is ready to accept scan requests.")
    print("=" * 60)

    yield

    # Clean shutdown
    print("\n[-] PhishGuard Backend: Shutting down services.")


# Initialize FastAPI App
app = FastAPI(
    title="PhishGuard URL Phishing Detection API",
    description="Machine Learning & SHAP Explainable URL Phishing Detection",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for local development, web frontend, and Chrome extension
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -----------------------------------------------------------------------------
# Pydantic Schemas for Request & Response
# -----------------------------------------------------------------------------
class ScanRequest(BaseModel):
    """
    Schema for incoming URL scan requests.
    """
    url: str = Field(
        ...,
        description="The raw URL string to analyze for phishing characteristics.",
        example="http://appleid.apple.com-verification-secure.com/login",
    )

    @field_validator("url")
    @classmethod
    def validate_url(cls, v: str) -> str:
        trimmed = v.strip()
        if not trimmed:
            raise ValueError("URL cannot be empty or contain only whitespace.")
        if len(trimmed) > 2048:
            raise ValueError("URL exceeds maximum permitted length of 2048 characters.")

        # Offline syntax validation using standard library urllib.parse
        # Zero network requests or DNS lookups are performed
        try:
            parsed = urlparse(trimmed)
        except Exception:
            raise ValueError("Invalid URL syntax.")

        # Require an explicit http or https scheme
        if parsed.scheme.lower() not in ("http", "https"):
            raise ValueError("URL must start with a valid scheme ('http://' or 'https://').")

        # Require a valid non-empty hostname (accepts standard domain names and IP addresses)
        host = parsed.hostname
        if not host:
            raise ValueError("URL must contain a valid hostname or IP address.")

        return trimmed


class FeatureContribution(BaseModel):
    """
    Schema for an individual feature's SHAP contribution.
    """
    feature: str
    value: Any
    shap_value: float
    direction: str
    impact_percentage: str


class ThreatIntelResult(BaseModel):
    """
    Schema for Threat Intelligence check outcome.
    """
    status: str
    source: str
    details: str
    external_api: str


class ScanResponse(BaseModel):
    """
    Schema for the complete URL scan response.
    Keeps ML prediction, threat-intel status, and combined verdict clearly separated.
    """
    success: bool
    scan_id: Optional[int] = None
    history_saved: bool = True
    history_warning: Optional[str] = None
    url: str
    prediction: str                      # Backward-compatible alias of ml_prediction
    ml_prediction: str                   # Random Forest prediction: "PHISHING" or "LEGITIMATE"
    ml_risk_score: float                 # Random Forest phishing probability (0.0% to 100.0%)
    is_phishing: bool                    # Random Forest flag
    threat_intel_status: str             # KNOWN_PHISHING, SUSPICIOUS_REPUTATION, TRUSTED_DOMAIN, CLEAN, UNAVAILABLE, UNKNOWN
    final_verdict: str                   # Combined verdict: "PHISHING", "SUSPICIOUS", or "LEGITIMATE"
    final_is_phishing: bool              # True for PHISHING or SUSPICIOUS (backward compatibility)
    risk_level: str                      # "HIGH" (PHISHING), "MEDIUM" (SUSPICIOUS), or "LOW" (LEGITIMATE)
    verdict_reason: str
    threat_intel: ThreatIntelResult
    risk_score: float                    # Backward-compatible alias of ml_risk_score
    confidence: Dict[str, float]         # {"phishing": %, "legitimate": %}
    base_value: float                    # Average dataset prior (~50.01%)
    top_features: List[FeatureContribution]
    all_features: Dict[str, Any]


class HistoryResponse(BaseModel):
    """
    Schema for recent scan history records from SQLite.
    """
    success: bool
    count: int
    scans: List[Dict[str, Any]]


class ClearHistoryResponse(BaseModel):
    """
    Schema for clearing SQLite scan history.
    """
    success: bool
    deleted_count: int
    message: str


class HealthResponse(BaseModel):
    """
    Schema for system health check.
    """
    status: str
    model_loaded: bool
    model_name: Optional[str] = None
    features_count: Optional[int] = None
    database_ready: bool = True


# -----------------------------------------------------------------------------
# API Endpoints
# -----------------------------------------------------------------------------
@app.get("/api/health", response_model=HealthResponse, tags=["Health"])
def health_check():
    """
    Returns the backend service status and model readiness.
    """
    exp = get_explainer()
    get_threat_intel()
    init_db()
    return HealthResponse(
        status="HEALTHY",
        model_loaded=True,
        model_name=exp.model_name,
        features_count=len(exp.feature_names),
        database_ready=True,
    )


@app.get("/api/history", response_model=HistoryResponse, tags=["History"])
def scan_history(limit: int = Query(default=10, ge=1, le=50)):
    """
    Returns the most recent URL scans stored in the local SQLite database.
    """
    try:
        scans = get_recent_scans(limit=limit)
        return HistoryResponse(success=True, count=len(scans), scans=scans)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error reading scan history: {str(e)}",
        )


@app.delete("/api/history", response_model=ClearHistoryResponse, tags=["History"])
def delete_scan_history():
    """
    Clears all saved scan history records from the local SQLite database.
    Does not affect the ML model or benchmark datasets.
    """
    try:
        deleted = clear_history()
        return ClearHistoryResponse(
            success=True,
            deleted_count=deleted,
            message=f"Cleared {deleted} scan record(s) from SQLite history.",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error clearing scan history: {str(e)}",
        )


@app.post("/api/scan", response_model=ScanResponse, tags=["Scanner"])
def scan_url(request: ScanRequest):
    """
    Analyzes a URL string using lexical features, SHAP explainability,
    and safe threat-intelligence lookups, then persists the result in SQLite.
    
    Safety Guarantee:
    This endpoint parses the URL structure only. It NEVER connects to or visits
    the submitted URL.
    """
    exp = get_explainer()
    ti_checker = get_threat_intel()

    try:
        # 1. ML + SHAP single-pass evaluation
        explanation = exp.explain_url(request.url, top_k=5)

        phish_pct = round(explanation["probabilities"]["phishing"] * 100, 2)
        legit_pct = round(explanation["probabilities"]["legitimate"] * 100, 2)
        is_phishing = bool(explanation["prediction_label"] == 1)

        # 2. Threat Intelligence check (offline feeds + optional VirusTotal API)
        ti_result = ti_checker.check_url(request.url)
        final_verdict, verdict_reason = compute_final_verdict(
            ml_prediction=explanation["prediction"],
            ml_risk_score=phish_pct,
            threat_intel=ti_result,
            url=request.url,
            features=explanation["all_features"],
        )
        final_is_phishing = final_verdict in ("PHISHING", "SUSPICIOUS")
        risk_level_map = {"PHISHING": "HIGH", "SUSPICIOUS": "MEDIUM", "LEGITIMATE": "LOW"}
        risk_level = risk_level_map.get(final_verdict, "MEDIUM")

        # 3. Format top-5 features with readable impact percentages
        formatted_top_features = []
        top_features_for_db = []
        for item in explanation["top_features"]:
            s_val = item["shap_value"]
            impact_pct = f"{s_val * 100:+.2f}%"
            readable_dir = (
                "Increases Phishing Risk" if s_val > 0 else "Decreases Phishing Risk"
            )
            formatted_top_features.append(
                FeatureContribution(
                    feature=item["feature"],
                    value=item["value"],
                    shap_value=s_val,
                    direction=readable_dir,
                    impact_percentage=impact_pct,
                )
            )
            top_features_for_db.append(
                {
                    "feature": item["feature"],
                    "value": item["value"],
                    "impact_percentage": impact_pct,
                    "direction": readable_dir,
                }
            )

        # 4. Persist scan record in SQLite gracefully (never lose scan result on DB error)
        scan_id: Optional[int] = None
        history_saved = True
        history_warning: Optional[str] = None
        try:
            scan_id = save_scan(
                url=request.url,
                ml_prediction=explanation["prediction"],
                ml_risk_score=phish_pct,
                threat_intel_status=ti_result["status"],
                threat_intel_source=ti_result["source"],
                final_verdict=final_verdict,
                verdict_reason=verdict_reason,
                top_features=top_features_for_db,
            )
        except Exception as db_exc:
            history_saved = False
            history_warning = f"Scan completed, but failed to save to SQLite history: {db_exc}"
            print(f"[!] {history_warning}")

        return ScanResponse(
            success=True,
            scan_id=scan_id,
            history_saved=history_saved,
            history_warning=history_warning,
            url=request.url,
            prediction=explanation["prediction"],
            ml_prediction=explanation["prediction"],
            ml_risk_score=phish_pct,
            is_phishing=is_phishing,
            threat_intel_status=ti_result["status"],
            final_verdict=final_verdict,
            final_is_phishing=final_is_phishing,
            risk_level=risk_level,
            verdict_reason=verdict_reason,
            threat_intel=ThreatIntelResult(**ti_result),
            risk_score=phish_pct,
            confidence={
                "phishing": phish_pct,
                "legitimate": legit_pct,
            },
            base_value=round(explanation["base_value"] * 100, 2),
            top_features=formatted_top_features,
            all_features=explanation["all_features"],
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error analyzing URL: {str(e)}",
        )


# -----------------------------------------------------------------------------
# Static Files Mounting for Frontend (Phase 5)
# -----------------------------------------------------------------------------
# Ensure the directory exists so StaticFiles does not raise an exception
os.makedirs(FRONTEND_DIR, exist_ok=True)

# Mount frontend static directory AFTER API routes so API routes take precedence
app.mount(
    "/",
    StaticFiles(directory=FRONTEND_DIR, html=True),
    name="frontend",
)
