/**
 * PhishGuard - Frontend Logic
 * ---------------------------
 * Pure Vanilla JavaScript (Zero external libraries or frameworks).
 * Communicates strictly with the local FastAPI endpoint: POST /api/scan.
 * All URL analysis is 100% offline; the client never visits or fetches the target URL.
 */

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

// DOM Element References
const scanForm = document.getElementById("scanForm");
const urlInput = document.getElementById("urlInput");
const scanBtn = document.getElementById("scanBtn");
const samplePhishBtn = document.getElementById("samplePhishBtn");
const sampleSafeBtn = document.getElementById("sampleSafeBtn");

const loadingState = document.getElementById("loadingState");
const errorState = document.getElementById("errorState");
const errorMessage = document.getElementById("errorMessage");
const resultsContainer = document.getElementById("resultsContainer");

const verdictBadge = document.getElementById("verdictBadge");
const riskBarFill = document.getElementById("riskBarFill");
const riskScoreText = document.getElementById("riskScoreText");
const phishConfidence = document.getElementById("phishConfidence");
const legitConfidence = document.getElementById("legitConfidence");
const shapBaseValue = document.getElementById("shapBaseValue");
const shapList = document.getElementById("shapList");

// Known representative demo sample URLs
const SAMPLE_PHISHING = "http://appleid.apple.com-verification-secure.com/login";
const SAMPLE_LEGITIMATE = "http://extratorrent.cc/torrent/4189393/Ronin+%281998%29+720p+BRRip+1GB+-+MkvCage.html";


/**
 * Sets input field value and immediately triggers a scan.
 */
function loadAndScanSample(url) {
  urlInput.value = url;
  performScan(url);
}

// Event Listeners for Quick Samples
samplePhishBtn.addEventListener("click", () => loadAndScanSample(SAMPLE_PHISHING));
sampleSafeBtn.addEventListener("click", () => loadAndScanSample(SAMPLE_LEGITIMATE));

// Event Listener for Form Submission
scanForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const url = urlInput.value.trim();
  if (url) {
    performScan(url);
  }
});


/**
 * Executes the offline scan request to the local FastAPI backend.
 */
async function performScan(rawUrl) {
  // Reset UI states
  hideError();
  resultsContainer.classList.add("hidden");
  setLoading(true);

  // Client-side quick syntax guard
  if (!rawUrl.startsWith("http://") && !rawUrl.startsWith("https://")) {
    showError(
      "Invalid URL Scheme",
      "Please include 'http://' or 'https://' at the start of the URL (e.g. http://example.com)."
    );
    setLoading(false);
    return;
  }

  try {
    const response = await fetch("/api/scan", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ url: rawUrl }),
    });

    const data = await response.json();

    if (!response.ok) {
      // Handle validation errors (HTTP 422) or server errors (HTTP 500)
      let detailMsg = "The server rejected the request.";
      if (data && data.detail) {
        if (Array.isArray(data.detail)) {
          detailMsg = data.detail.map((err) => err.msg).join("; ");
        } else {
          detailMsg = String(data.detail);
        }
      }
      showError(`Validation Error (${response.status})`, detailMsg);
      return;
    }

    // Render scan results and SHAP breakdown
    renderResults(data);

  } catch (err) {
    showError(
      "Connection Error",
      "Could not reach the PhishGuard backend at /api/scan. Please ensure the server is running."
    );
  } finally {
    setLoading(false);
  }
}


/**
 * Populates all result fields, meters, and SHAP cards.
 */
function renderResults(data) {
  const isPhishing = data.is_phishing;
  const riskScore = data.risk_score;

  // 1. Verdict Badge
  if (isPhishing) {
    verdictBadge.textContent = "PHISHING DETECTED";
    verdictBadge.className = "verdict-badge badge-phishing";
    riskBarFill.className = "risk-bar-fill bar-phish";
  } else {
    verdictBadge.textContent = "LEGITIMATE URL";
    verdictBadge.className = "verdict-badge badge-legitimate";
    riskBarFill.className = "risk-bar-fill bar-safe";
  }

  // 2. Risk Score & Confidence
  riskScoreText.textContent = `${riskScore.toFixed(1)}%`;
  riskBarFill.style.width = `${Math.min(100, Math.max(0, riskScore))}%`;

  phishConfidence.textContent = `${data.confidence.phishing.toFixed(1)}%`;
  legitConfidence.textContent = `${data.confidence.legitimate.toFixed(1)}%`;

  // 3. SHAP Baseline
  shapBaseValue.textContent = `${data.base_value.toFixed(2)}%`;

  // 4. SHAP Feature Attribution Cards
  shapList.innerHTML = "";

  data.top_features.forEach((item) => {
    const friendlyName = FEATURE_DESCRIPTIONS[item.feature] || item.feature;
    const isRiskIncreaser = item.shap_value > 0;
    
    // Scale bar length relative to maximum plausible single feature impact (~40%)
    const barWidthPercent = Math.min(100, Math.max(10, Math.round(Math.abs(item.shap_value) * 200)));

    const card = document.createElement("div");
    card.className = "shap-card";

    const badgeClass = isRiskIncreaser ? "impact-phish" : "impact-safe";
    const barClass = isRiskIncreaser ? "bar-phish" : "bar-safe";

    card.innerHTML = `
      <div class="shap-top-row">
        <div>
          <span class="shap-feature-name">${escapeHtml(friendlyName)}</span>
          <span class="shap-feature-val">(Value: ${escapeHtml(String(item.value))})</span>
        </div>
        <span class="shap-impact-badge ${badgeClass}">
          ${escapeHtml(item.impact_percentage)} &bull; ${escapeHtml(item.direction)}
        </span>
      </div>
      <div class="shap-bar-track">
        <div class="shap-bar-progress ${barClass}" style="width: ${barWidthPercent}%;"></div>
      </div>
    `;

    shapList.appendChild(card);
  });

  // Make results visible
  resultsContainer.classList.remove("hidden");
}


/**
 * Toggles loading state UI.
 */
function setLoading(isLoading) {
  if (isLoading) {
    loadingState.classList.remove("hidden");
    scanBtn.disabled = true;
  } else {
    loadingState.classList.add("hidden");
    scanBtn.disabled = false;
  }
}


/**
 * Displays error card with custom title and message.
 */
function showError(title, msg) {
  document.getElementById("errorTitle").textContent = title;
  errorMessage.textContent = msg;
  errorState.classList.remove("hidden");
}


/**
 * Hides error card.
 */
function hideError() {
  errorState.classList.add("hidden");
}


/**
 * Basic HTML escaping utility for safe DOM injection.
 */
function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}
