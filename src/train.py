"""
PhishGuard - Model Training, Evaluation & Comparison
----------------------------------------------------
Trains and compares three classification models on URL lexical features:
1. Logistic Regression (Baseline linear classifier with feature scaling)
2. Decision Tree (Interpretable single tree)
3. Random Forest (Ensemble of bagged decision trees)

Evaluates each on an 80/20 stratified holdout test set using:
- Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.

Selects the best performing model (prioritizing F1-score & phishing recall)
and serializes it along with metadata to `models/best_model.joblib`.
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# Project directory paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RAW_DATA_PATH = os.path.join(DATA_DIR, "raw_urls.csv")
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, "processed_features.csv")
MODEL_SAVE_PATH = os.path.join(MODELS_DIR, "best_model.joblib")

# Import feature extractor from existing module
sys.path.append(BASE_DIR)
from src.feature_extraction import extract_features_from_dataframe, extract_features_from_url


def prepare_dataset(force_recompute: bool = False) -> pd.DataFrame:
    """
    Loads raw URLs, extracts 16 lexical features, and caches to processed_features.csv.
    Automatically recomputes if raw_urls.csv is newer than processed_features.csv.
    """
    cache_is_fresh = (
        os.path.exists(PROCESSED_DATA_PATH)
        and os.path.exists(RAW_DATA_PATH)
        and os.path.getmtime(PROCESSED_DATA_PATH) >= os.path.getmtime(RAW_DATA_PATH)
    )
    if cache_is_fresh and not force_recompute:
        print(f"[+] Loading pre-extracted features from: {PROCESSED_DATA_PATH}")
        df = pd.read_csv(PROCESSED_DATA_PATH)
        return df

    print(f"[+] Loading raw URLs from: {RAW_DATA_PATH}")
    if not os.path.exists(RAW_DATA_PATH):
        raise FileNotFoundError(f"Missing {RAW_DATA_PATH}. Run download_dataset.py first.")

    raw_df = pd.read_csv(RAW_DATA_PATH)
    print(f"    Raw records: {len(raw_df)} ({sum(raw_df['label'] == 0)} benign, {sum(raw_df['label'] == 1)} phishing)")
    
    print("[+] Extracting 16 lexical features from raw URLs...")
    features_df = extract_features_from_dataframe(raw_df, url_column="url")
    features_df["label"] = raw_df["label"].values

    os.makedirs(DATA_DIR, exist_ok=True)
    features_df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"[OK] Saved processed dataset with features to: {PROCESSED_DATA_PATH}")
    return features_df


def train_and_evaluate_all():
    """
    Trains Logistic Regression, Decision Tree, and Random Forest.
    Evaluates, compares, selects, and saves the best model.
    """
    df = prepare_dataset()
    feature_cols = [c for c in df.columns if c != "label"]
    X = df[feature_cols]
    y = df["label"]

    print(f"\n[+] Total instances: {len(df)}")
    print(f"    Features count: {len(feature_cols)}")
    print(f"    Feature list: {feature_cols}")

    # 80/20 Stratified train-test split
    # Random seed 42 ensures exact reproducibility without data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"\n[+] Train/Test Split:")
    print(f"    Training samples:   {len(X_train)} (Benign: {sum(y_train==0)}, Phishing: {sum(y_train==1)})")
    print(f"    Evaluation samples: {len(X_test)} (Benign: {sum(y_test==0)}, Phishing: {sum(y_test==1)})")

    # Define candidate models
    # Note: Logistic Regression uses a Pipeline with StandardScaler fit ONLY on training data to avoid leakage
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42))
        ]),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        ),
    }

    results = {}
    print("\n" + "=" * 70)
    print("PHASE 2: TRAINING AND EVALUATING CLASSIFICATION MODELS")
    print("=" * 70)

    for name, model in models.items():
        print(f"\n---> Training: {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, pos_label=1)
        rec = recall_score(y_test, y_pred, pos_label=1)
        f1 = f1_score(y_test, y_pred, pos_label=1)
        cm = confusion_matrix(y_test, y_pred)

        results[name] = {
            "model": model,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "confusion_matrix": cm,
            "y_pred": y_pred
        }

        print(f"     Accuracy:  {acc * 100:.2f}%")
        print(f"     Precision: {prec * 100:.2f}% (Phishing)")
        print(f"     Recall:    {rec * 100:.2f}% (Phishing)")
        print(f"     F1-Score:  {f1 * 100:.2f}%")
        print(f"     Confusion Matrix:\n{cm}")
        print(f"     [TN={cm[0,0]}  FP={cm[0,1]}]")
        print(f"     [FN={cm[1,0]}  TP={cm[1,1]}]")

    # Comparison summary table
    print("\n" + "=" * 70)
    print("MODEL PERFORMANCE COMPARISON (Holdout Test Set: 2,000 URLs)")
    print("=" * 70)
    print(f"{'Model':<22} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
    print("-" * 70)
    for name, metrics in results.items():
        print(f"{name:<22} | {metrics['accuracy']*100:>8.2f}% | {metrics['precision']*100:>8.2f}% | {metrics['recall']*100:>8.2f}% | {metrics['f1_score']*100:>8.2f}%")
    print("-" * 70)

    # Select best model (prioritize F1-score & recall)
    best_name = max(results, key=lambda k: (results[k]["f1_score"], results[k]["recall"]))
    best_info = results[best_name]

    print(f"\n[WINNER] Best Model Selected: {best_name}")
    print(f"         Highest F1-Score: {best_info['f1_score']*100:.2f}% | Phishing Recall: {best_info['recall']*100:.2f}%")

    # Save model and feature metadata
    os.makedirs(MODELS_DIR, exist_ok=True)
    saved_payload = {
        "model_name": best_name,
        "model": best_info["model"],
        "feature_names": feature_cols,
        "metrics": {
            "accuracy": round(best_info["accuracy"], 4),
            "precision": round(best_info["precision"], 4),
            "recall": round(best_info["recall"], 4),
            "f1_score": round(best_info["f1_score"], 4),
            "confusion_matrix": best_info["confusion_matrix"].tolist()
        },
        "trained_at": datetime.now().isoformat()
    }

    joblib.dump(saved_payload, MODEL_SAVE_PATH)
    print(f"[OK] Serialized best model and metadata to: {MODEL_SAVE_PATH}")

    # Step 12: Verify loading and inference on unseen test examples from holdout set
    test_saved_model(MODEL_SAVE_PATH, X_test=X_test, y_test=y_test, raw_df=pd.read_csv(RAW_DATA_PATH))


def test_saved_model(model_path: str, X_test: pd.DataFrame = None, y_test: pd.Series = None, raw_df: pd.DataFrame = None):
    """
    Loads the saved model artifact and tests inference on unseen test examples.
    """
    print("\n" + "=" * 70)
    print("TESTING SERIALIZED MODEL INFERENCE ON UNSEEN EXAMPLES")
    print("=" * 70)
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}")
        
    artifact = joblib.load(model_path)
    model = artifact["model"]
    model_name = artifact["model_name"]
    feature_names = artifact["feature_names"]

    print(f"[+] Successfully reloaded model artifact: {model_name}")
    print(f"[+] Verified feature vector dimensionality: {len(feature_names)} features")

    # 1. Test on unseen examples directly from the 20% holdout test partition
    if X_test is not None and y_test is not None and raw_df is not None:
        print("\n--- Part A: Holdout Test Set Evaluation (Unseen in Training) ---")
        raw_test = raw_df.iloc[X_test.index]
        sample_indices = []
        # Take 3 benign and 3 phishing from unseen holdout
        sample_indices.extend(raw_test[raw_test["label"] == 0].head(3).index)
        sample_indices.extend(raw_test[raw_test["label"] == 1].head(3).index)

        for idx in sample_indices:
            row_raw = raw_df.loc[idx]
            vec = X_test.loc[[idx]]
            pred = int(model.predict(vec)[0])
            prob = model.predict_proba(vec)[0][1] if hasattr(model, "predict_proba") else float(pred)
            
            true_label = int(row_raw["label"])
            true_txt = "PHISHING (1)" if true_label == 1 else "LEGITIMATE (0)"
            pred_txt = "PHISHING (1)" if pred == 1 else "LEGITIMATE (0)"
            status = "[PASS]" if pred == true_label else "[FAIL]"
            
            # Truncate long URLs cleanly for console readability
            u_display = row_raw['url'][:65] + "..." if len(row_raw['url']) > 65 else row_raw['url']
            print(f"{status} URL: {u_display}")
            print(f"       Ground Truth: {true_txt} | Predicted: {pred_txt} (Risk: {prob*100:.1f}%)")

    # 2. Test on representative phishing attack patterns
    print("\n--- Part B: Known Phishing Attack Vector Scenarios ---")
    attack_scenarios = [
        ("http://192.168.0.100/paypal/signin-update.php?account=verify", 1, "IP-based Credential Harvester"),
        ("http://appleid.apple.com-verification-secure.com/login", 1, "Brand Impersonation Phishing Domain"),
    ]

    for url, expected_label, description in attack_scenarios:
        feat_dict = extract_features_from_url(url)
        input_vector = pd.DataFrame([feat_dict])[feature_names]
        
        pred_label = int(model.predict(input_vector)[0])
        probs = model.predict_proba(input_vector)[0] if hasattr(model, "predict_proba") else [1.0 - pred_label, float(pred_label)]
        phish_prob = probs[1]

        status = "PHISHING" if pred_label == 1 else "LEGITIMATE"
        expected_status = "PHISHING" if expected_label == 1 else "LEGITIMATE"
        match = "[PASS]" if pred_label == expected_label else "[FAIL]"

        print(f"{match} Scenario: {description}")
        print(f"       URL: {url}")
        print(f"       Predicted: {status} (Phishing Risk: {phish_prob * 100:.1f}%) | Expected: {expected_status}")

    print("\n[OK] Model reload and inference test completed successfully.")


if __name__ == "__main__":
    train_and_evaluate_all()
