"""
PhishGuard - SHAP Explainability Engine
---------------------------------------
Uses SHAP (SHapley Additive exPlanations) TreeExplainer to interpret predictions
made by the trained Random Forest classifier.

For any given URL, this engine:
1. Computes exact Shapley values for all 16 extracted lexical features.
2. Explains the local contribution of each feature towards the final prediction.
3. Identifies the Top 5 most influential features increasing or decreasing risk.
4. Verifies the additivity property: Base Value + Sum(SHAP values) == Model Probability.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import shap

# Project directory setup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "best_model.joblib")

sys.path.append(BASE_DIR)
from src.feature_extraction import extract_features_from_url


class PhishGuardExplainer:
    """
    SHAP explanation engine for the PhishGuard URL classifier.
    """

    def __init__(self, model_path: str = MODEL_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Trained model artifact not found at: {model_path}")

        print(f"[+] Loading trained model artifact from: {model_path}")
        artifact = joblib.load(model_path)
        self.model = artifact["model"]
        self.model_name = artifact["model_name"]
        self.feature_names = artifact["feature_names"]

        # Initialize TreeExplainer on the Random Forest model
        print(f"[+] Initializing SHAP TreeExplainer for: {self.model_name}...")
        self.explainer = shap.TreeExplainer(self.model)

        # Retrieve base / expected value for class 1 (Phishing)
        expected_val = self.explainer.expected_value
        if isinstance(expected_val, (list, np.ndarray)):
            # Binary classification: [base_for_class_0, base_for_class_1]
            self.base_value_phishing = float(expected_val[1])
        else:
            self.base_value_phishing = float(expected_val)

        print(f"[OK] TreeExplainer ready. Base (expected) phishing probability: {self.base_value_phishing * 100:.2f}%")

    def explain_url(self, url: str, features: dict = None, top_k: int = 5) -> dict:
        """
        Generates a local SHAP explanation for an individual URL.

        Parameters:
            url (str): The raw URL string to explain.
            features (dict, optional): Pre-extracted feature dictionary. If None,
                                       features will be extracted from the url once.
            top_k (int): Number of top influential features to return.

        Returns:
            dict: Structured explanation with prediction, probabilities,
                  base value, and top contributing features.
        """
        # 1. Feature Extraction (avoids duplicate extraction if already computed)
        if features is None:
            feature_dict = extract_features_from_url(url)
        else:
            feature_dict = features

        input_df = pd.DataFrame([feature_dict])[self.feature_names]

        # 2. Model Prediction & Probabilities
        pred_label = int(self.model.predict(input_df)[0])
        probs = self.model.predict_proba(input_df)[0]
        legit_prob = float(probs[0])
        phish_prob = float(probs[1])

        # 3. Compute SHAP Values
        raw_shap = self.explainer.shap_values(input_df)

        # Handle SHAP dimensionalities across different SHAP versions
        # Target: class 1 (Phishing) contributions
        if isinstance(raw_shap, list):
            # List of arrays: [class_0_shap, class_1_shap]
            shap_for_phishing = np.array(raw_shap[1][0], dtype=float)
        elif isinstance(raw_shap, np.ndarray):
            if raw_shap.ndim == 3:
                # Shape (1, n_features, 2)
                shap_for_phishing = np.array(raw_shap[0, :, 1], dtype=float)
            elif raw_shap.ndim == 2:
                # Shape (1, n_features)
                shap_for_phishing = np.array(raw_shap[0], dtype=float)
            else:
                shap_for_phishing = np.array(raw_shap.flatten(), dtype=float)
        else:
            shap_for_phishing = np.array(raw_shap, dtype=float)

        # 4. Mathematical Additivity Verification (Efficiency Property)
        # Sum of SHAP values + Base Value should equal the model's predicted probability
        shap_sum = float(np.sum(shap_for_phishing))
        reconstructed_prob = float(np.clip(self.base_value_phishing + shap_sum, 0.0, 1.0))
        additivity_diff = abs(reconstructed_prob - phish_prob)

        # 5. Build Feature Contribution List
        contributions = []
        for name, value, shap_val in zip(self.feature_names, input_df.iloc[0], shap_for_phishing):
            shap_float = float(shap_val)
            # Positive SHAP value pushes towards Phishing (+), negative pushes towards Legitimate (-)
            direction = "Towards Phishing" if shap_float > 0 else "Towards Legitimate"
            contributions.append({
                "feature": name,
                "value": float(value) if isinstance(value, (int, float, np.number)) else str(value),
                "shap_value": round(shap_float, 4),
                "direction": direction,
                "abs_importance": abs(shap_float),
            })

        # Sort by absolute magnitude of contribution
        contributions_sorted = sorted(contributions, key=lambda x: x["abs_importance"], reverse=True)
        top_features = contributions_sorted[:top_k]

        result = {
            "url": url,
            "prediction": "PHISHING" if pred_label == 1 else "LEGITIMATE",
            "prediction_label": pred_label,
            "probabilities": {
                "legitimate": round(legit_prob, 4),
                "phishing": round(phish_prob, 4),
            },
            "base_value": round(self.base_value_phishing, 4),
            "shap_sum": round(shap_sum, 4),
            "reconstructed_prob": round(reconstructed_prob, 4),
            "additivity_verified": bool(additivity_diff < 0.01),
            "top_features": top_features,
            "all_features": feature_dict,
        }

        return result


def render_ascii_explanation(explanation: dict):
    """
    Renders a clear ASCII bar chart and explanation in the terminal.
    """
    print("\n" + "=" * 75)
    print(f"SHAP EXPLANATION REPORT FOR URL")
    print("=" * 75)
    print(f"URL: {explanation['url']}")
    pred_str = explanation["prediction"]
    phish_pct = explanation["probabilities"]["phishing"] * 100
    legit_pct = explanation["probabilities"]["legitimate"] * 100
    
    print(f"Outcome: {pred_str} | Phishing Risk: {phish_pct:.1f}% (Legitimate: {legit_pct:.1f}%)")
    print(f"Base Value (Average Dataset Prior): {explanation['base_value'] * 100:.2f}%")
    print(f"Sum of Feature SHAP Values:        {explanation['shap_sum'] * 100:+.2f}%")
    print(f"Reconstructed Probability:         {explanation['reconstructed_prob'] * 100:.2f}%")
    status_str = "[VERIFIED]" if explanation["additivity_verified"] else "[WARNING]"
    print(f"Additivity Check (Base + Sum == Prob): {status_str}")

    print("\n" + "-" * 75)
    print(f"{'Feature Name':<24} | {'Actual Value':<12} | {'SHAP Impact':<12} | {'Visual Contribution'}")
    print("-" * 75)

    for item in explanation["top_features"]:
        feat = item["feature"]
        val = str(item["value"])
        s_val = item["shap_value"]
        # Create a simple visual bar: 10 units wide max
        bar_len = min(15, int(abs(s_val) * 30))
        if s_val > 0:
            bar = "[+" + "#" * max(1, bar_len) + "]"
            impact = f"{s_val:+.4f} (PHISH)"
        else:
            bar = "[-" + "=" * max(1, bar_len) + "]"
            impact = f"{s_val:+.4f} (SAFE)"
            
        print(f"{feat:<24} | {val:<12} | {impact:<12} | {bar}")

    print("-" * 75)


def run_demonstration():
    """
    Demonstrates SHAP explanations on both a phishing URL and a legitimate URL.
    """
    explainer = PhishGuardExplainer()

    # Test Case 1: Phishing URL with credential harvesting patterns
    phish_url = "http://192.168.0.100/paypal/signin-update.php?account=verify"
    print("\n\n" + "#" * 75)
    print("DEMO TEST 1: SUSPICIOUS / PHISHING URL")
    print("#" * 75)
    phish_exp = explainer.explain_url(phish_url, top_k=5)
    render_ascii_explanation(phish_exp)

    # Test Case 2: Legitimate URL from the dataset
    legit_url = "http://extratorrent.cc/torrent/4189393/Ronin+%281998%29+720p+BRRip+1GB+-+MkvCage.html"
    print("\n\n" + "#" * 75)
    print("DEMO TEST 2: KNOWN LEGITIMATE URL")
    print("#" * 75)
    legit_exp = explainer.explain_url(legit_url, top_k=5)
    render_ascii_explanation(legit_exp)


if __name__ == "__main__":
    run_demonstration()
