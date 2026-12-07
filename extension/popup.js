/**
 * PhishGuard - Chrome Extension Popup Script (Manifest V3)
 * ---------------------------------------------------------
 * Connects to the local FastAPI backend (`POST /api/scan`, `GET /api/history`,
 * and `DELETE /api/history`) to display the ML + SHAP + Threat Intelligence
 * verdict, risk level, and SQLite scan history.
 * Never visits, fetches, or opens scanned URLs.
 */

const API_BASE_URL = "http://127.0.0.1:8000";
const API_SCAN_URL = `${API_BASE_URL}/api/scan`;
const API_HISTORY_URL = `${API_BASE_URL}/api/history?limit=5`;
const API_CLEAR_HISTORY_URL = `${API_BASE_URL}/api/history`;

// Human-friendly descriptions for the 16 extracted lexical features
const FEATURE_DESCRIPTIONS = {
  url_length: "Total URL Length",
  domain_length: "Domain Character Count",
  path_length: "URL Path Length",
  count_dots: "Count of Dots (.)",
  count_hyphens: "Count of Hyphens (-)",
  count_at: "Presence of @ Symbol",
  count_question: "Count of Question Marks (?)",
  count_equal: "Count of Equal Signs (=)",
  count_percent: "URL Encoded Chars (%)",
  count_slash: "Directory Slash Depth (/)",
  count_digits: "Total Numeric Digits",
  digit_ratio: "Digit-to-Length Ratio",
  count_subdomains: "Nested Subdomains Count",
  has_ip: "Raw IP Address Used as Host",
  is_https: "Uses HTTPS Security Scheme",
  has_suspicious_keyword: "Suspicious Keyword Presence",
};

// DOM References
const currentUrlBox = document.getElementById("currentUrlBox");
const scanPageBtn = document.getElementById("scanPageBtn");
const loadingState = document.getElementById("loadingState");
const errorState = document.getElementById("errorState");
const errorTitle = document.getElementById("errorTitle");
const errorMessage = document.getElementById("errorMessage");
const resultsContainer = document.getElementById("resultsContainer");

const verdictBadge = document.getElementById("verdictBadge");
const riskLevelBadge = document.getElementById("riskLevelBadge");
const verdictReason = document.getElementById("verdictReason");
const riskBarFill = document.getElementById("riskBarFill");
const riskScoreText = document.getElementById("riskScoreText");
const phishConfidence = document.getElementById("phishConfidence");
const legitConfidence = document.getElementById("legitConfidence");

const tiStatusBadge = document.getElementById("tiStatusBadge");
const tiSourceText = document.getElementById("tiSourceText");
const tiDetailsText = document.getElementById("tiDetailsText");

const shapBaseValue = document.getElementById("shapBaseValue");
const shapList = document.getElementById("shapList");

const historyList = document.getElementById("historyList");
const historyWarning = document.getElementById("historyWarning");
const refreshHistoryBtn = document.getElementById("refreshHistoryBtn");
const clearHistoryBtn = document.getElementById("clearHistoryBtn");

let activeTabUrl = "";

/**
 * Checks offline whether a URL string is a scannable http/https webpage.
 */
function validateScannableUrl(rawUrl) {
  if (!rawUrl || !rawUrl.trim()) {
    return { valid: false, reason: "No URL detected in the current tab." };
  }

  const trimmed = rawUrl.trim();
  if (trimmed.length > 2048) {
    return { valid: false, reason: "URL exceeds the 2048-character scan limit." };
  }

  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return {
        valid: false,
        reason: `Browser-internal or non-web URLs (${parsed.protocol}) cannot be scanned. Open an http:// or https:// webpage.`,
      };
    }
    if (!parsed.hostname) {
      return { valid: false, reason: "URL does not contain a valid hostname." };
    }
    return { valid: true, url: trimmed };
  } catch (err) {
    return { valid: false, reason: "Current tab does not hold a valid web URL." };
  }
}

/**
 * Reads active tab URL and loads recent SQLite history on popup open.
 */
document.addEventListener("DOMContentLoaded", () => {
  loadScanHistory();

  chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
    if (chrome.runtime.lastError) {
      currentUrlBox.textContent = "Unavailable";
      showError("Tab Access Error", chrome.runtime.lastError.message);
      return;
    }

    const tab = tabs && tabs[0];
    const url = tab && tab.url ? tab.url : "";

    if (!url) {
      currentUrlBox.textContent = "Unavailable (restricted browser page)";
      showError(
        "Unsupported Page",
        "Cannot read a URL from this tab. Navigate to a regular http:// or https:// webpage and try again."
      );
      scanPageBtn.disabled = true;
      return;
    }

    currentUrlBox.textContent = url;

    const check = validateScannableUrl(url);
    if (!check.valid) {
      scanPageBtn.disabled = true;
      showError("Unsupported Page", check.reason);
      return;
    }

    activeTabUrl = check.url;
    scanPageBtn.disabled = false;
  });
});

refreshHistoryBtn.addEventListener("click", () => {
  loadScanHistory();
});

clearHistoryBtn.addEventListener("click", async () => {
  historyWarning.classList.add("hidden");
  try {
    const response = await fetch(API_CLEAR_HISTORY_URL, { method: "DELETE" });
    if (!response.ok) {
      historyWarning.textContent = `Could not clear history (HTTP ${response.status}).`;
      historyWarning.classList.remove("hidden");
      return;
    }
    loadScanHistory();
  } catch (err) {
    historyWarning.textContent = "Start local backend to clear scan history.";
    historyWarning.classList.remove("hidden");
  }
});

/**
 * Sends the active tab URL text to the local FastAPI backend.
 */
scanPageBtn.addEventListener("click", async () => {
  if (!activeTabUrl) {
    return;
  }

  hideError();
  historyWarning.classList.add("hidden");
  resultsContainer.classList.add("hidden");
  setLoading(true);

  try {
    const response = await fetch(API_SCAN_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ url: activeTabUrl }),
    });

    const data = await response.json();

    if (!response.ok) {
      let detailMsg = "The backend rejected the request.";
      if (data && data.detail) {
        if (Array.isArray(data.detail)) {
          detailMsg = data.detail.map((err) => err.msg).join("; ");
        } else {
          detailMsg = String(data.detail);
        }
      }
      showError(`API Error (${response.status})`, detailMsg);
      return;
    }

    renderResults(data);

    if (data.history_saved === false && data.history_warning) {
      historyWarning.textContent = data.history_warning;
      historyWarning.classList.remove("hidden");
    }

    loadScanHistory();
  } catch (err) {
    showError(
      "Backend Offline",
      "Could not reach http://127.0.0.1:8000/api/scan. Please make sure your local FastAPI server is running."
    );
  } finally {
    setLoading(false);
  }
});

/**
 * Loads recent scan history from GET /api/history.
 */
async function loadScanHistory() {
  try {
    const response = await fetch(API_HISTORY_URL);
    if (!response.ok) {
      historyList.innerHTML = `<p class="history-empty">History unavailable (HTTP ${response.status}).</p>`;
      return;
    }

    const data = await response.json();
    const scans = data.scans || [];

    if (scans.length === 0) {
      historyList.innerHTML = `<p class="history-empty">No scans saved yet. Click "Scan This Page" above.</p>`;
      return;
    }

    historyList.innerHTML = "";
    scans.forEach((item) => {
      const row = document.createElement("div");
      row.className = "history-item";
      const verdict = item.final_verdict || "LEGITIMATE";

      let pillClass = "impact-safe";
      let shortLabel = "SAFE";
      if (verdict === "PHISHING") {
        pillClass = "impact-phish";
        shortLabel = "PHISH";
      } else if (verdict === "SUSPICIOUS") {
        pillClass = "impact-susp";
        shortLabel = "SUSP";
      }

      row.innerHTML = `
        <span class="history-url" title="${escapeHtml(item.url)}">${escapeHtml(item.url)}</span>
        <div class="history-meta">
          <span class="history-pill ${pillClass}">${shortLabel}</span>
          <span class="shap-feature-val">${Number(item.ml_risk_score).toFixed(0)}%</span>
        </div>
      `;
      historyList.appendChild(row);
    });
  } catch (err) {
    historyList.innerHTML = `<p class="history-empty">Start local backend to view scan history.</p>`;
  }
}

/**
 * Renders combined verdict (PHISHING / SUSPICIOUS / LEGITIMATE), risk level,
 * Threat Intelligence, ML risk, and top 5 SHAP features.
 */
function renderResults(data) {
  const verdict = data.final_verdict || (data.is_phishing ? "PHISHING" : "LEGITIMATE");
  const riskLevel = data.risk_level || (verdict === "PHISHING" ? "HIGH" : verdict === "SUSPICIOUS" ? "MEDIUM" : "LOW");
  const mlScore = typeof data.ml_risk_score === "number" ? data.ml_risk_score : data.risk_score;

  // 1. Distinct display for PHISHING vs SUSPICIOUS vs LEGITIMATE
  if (verdict === "PHISHING") {
    verdictBadge.textContent = "PHISHING DETECTED";
    verdictBadge.className = "verdict-badge badge-phishing";
    riskLevelBadge.textContent = `${riskLevel} RISK`;
    riskLevelBadge.className = "risk-level-pill risk-high";
  } else if (verdict === "SUSPICIOUS") {
    verdictBadge.textContent = "SUSPICIOUS";
    verdictBadge.className = "verdict-badge badge-suspicious";
    riskLevelBadge.textContent = `${riskLevel} RISK`;
    riskLevelBadge.className = "risk-level-pill risk-medium";
  } else {
    verdictBadge.textContent = "LEGITIMATE";
    verdictBadge.className = "verdict-badge badge-legitimate";
    riskLevelBadge.textContent = `${riskLevel} RISK`;
    riskLevelBadge.className = "risk-level-pill risk-low";
  }

  verdictReason.textContent = data.verdict_reason || "";

  // 2. ML Lexical Risk & Confidence (kept separate from Final Verdict)
  riskBarFill.className = data.is_phishing ? "risk-bar-fill bar-phish" : "risk-bar-fill bar-safe";
  riskScoreText.textContent = `${mlScore.toFixed(1)}%`;
  riskBarFill.style.width = `${Math.min(100, Math.max(0, mlScore))}%`;

  phishConfidence.textContent = `${data.confidence.phishing.toFixed(1)}%`;
  legitConfidence.textContent = `${data.confidence.legitimate.toFixed(1)}%`;

  // 3. Threat Intelligence section (all 6 distinct states)
  if (data.threat_intel) {
    const ti = data.threat_intel;
    tiSourceText.textContent = ti.source || "Local Threat Intel";
    tiDetailsText.textContent = ti.details || "";

    if (ti.status === "TRUSTED_DOMAIN") {
      tiStatusBadge.textContent = "TRUSTED DOMAIN";
      tiStatusBadge.className = "ti-badge ti-trusted";
    } else if (ti.status === "CLEAN") {
      tiStatusBadge.textContent = "CLEAN";
      tiStatusBadge.className = "ti-badge ti-trusted";
    } else if (ti.status === "KNOWN_PHISHING") {
      tiStatusBadge.textContent = "KNOWN PHISHING";
      tiStatusBadge.className = "ti-badge ti-phishing";
    } else if (ti.status === "SUSPICIOUS_REPUTATION") {
      tiStatusBadge.textContent = "SUSPICIOUS REP";
      tiStatusBadge.className = "ti-badge ti-neutral";
    } else if (ti.status === "UNAVAILABLE") {
      tiStatusBadge.textContent = "UNAVAILABLE";
      tiStatusBadge.className = "ti-badge ti-neutral";
    } else {
      tiStatusBadge.textContent = "UNKNOWN";
      tiStatusBadge.className = "ti-badge ti-neutral";
    }
  }

  // 4. SHAP section
  shapBaseValue.textContent = `${data.base_value.toFixed(2)}%`;
  shapList.innerHTML = "";

  data.top_features.forEach((item) => {
    const friendlyName = FEATURE_DESCRIPTIONS[item.feature] || item.feature;
    const isRiskIncreaser = item.shap_value > 0;
    const barWidthPercent = Math.min(100, Math.max(10, Math.round(Math.abs(item.shap_value) * 200)));

    const card = document.createElement("div");
    card.className = "shap-card";

    const badgeClass = isRiskIncreaser ? "impact-phish" : "impact-safe";
    const barClass = isRiskIncreaser ? "bar-phish" : "bar-safe";
    const shortDir = isRiskIncreaser ? "Risk +" : "Risk -";

    card.innerHTML = `
      <div class="shap-top-row">
        <div>
          <span class="shap-feature-name">${escapeHtml(friendlyName)}</span>
          <span class="shap-feature-val">Value: ${escapeHtml(String(item.value))}</span>
        </div>
        <span class="shap-impact-badge ${badgeClass}">
          ${escapeHtml(item.impact_percentage)} &bull; ${shortDir}
        </span>
      </div>
      <div class="shap-bar-track">
        <div class="shap-bar-progress ${barClass}" style="width: ${barWidthPercent}%;"></div>
      </div>
    `;

    shapList.appendChild(card);
  });

  resultsContainer.classList.remove("hidden");
}

function setLoading(isLoading) {
  if (isLoading) {
    loadingState.classList.remove("hidden");
    scanPageBtn.disabled = true;
  } else {
    loadingState.classList.add("hidden");
    scanPageBtn.disabled = false;
  }
}

function showError(title, msg) {
  errorTitle.textContent = title;
  errorMessage.textContent = msg;
  errorState.classList.remove("hidden");
}

function hideError() {
  errorState.classList.add("hidden");
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}
