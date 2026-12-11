#!/usr/bin/env python3
"""
train_community_model.py — Train and persist the POTS-AI community model.

This script:
1. Loads training data from the de-identified baseline cohort (features.json + raw biosignals)
2. Loads any community-contributed data (data/community_contributions/)
3. Trains the ensemble model (RF + GBM + LR)
4. Saves the trained model + scaler + metadata to data/model/
5. Can be re-run whenever new community data is added

Output:
  data/model/ensemble.joblib       — the 3 trained classifiers + scaler
  data/model/model_meta.json       — training metadata, metrics, feature importance
  data/model/training_data.json    — all training samples (for retraining)
"""

import json
import os
import sys
import numpy as np
from pathlib import Path
from datetime import datetime

try:
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    import joblib
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("ERROR: scikit-learn and joblib required. Install with:")
    print("  pip install scikit-learn joblib")
    sys.exit(1)

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = DATA_DIR / "model"
COMMUNITY_DIR = DATA_DIR / "community_contributions"
FEATURES_PATH = DATA_DIR / "features.json"
LIVE_DEMO_PATH = PROJECT_DIR / "public" / "live_demo.json"

FEATURE_COLS = ["hr", "hrv", "eda", "hr_change_rate", "hrv_change_rate", "eda_slope"]


def load_baseline_training_data():
    """Extract training samples from the de-identified baseline cohort data."""
    training_samples = []

    # Load the live demo data (this has per-minute features with labels)
    if LIVE_DEMO_PATH.exists():
        with open(LIVE_DEMO_PATH) as f:
            demo_data = json.load(f)
        for point in demo_data:
            sample = {col: point.get(col, 0) for col in FEATURE_COLS}
            sample["label"] = 1 if point.get("is_episode", False) else 0
            sample["source"] = "baseline_cohort"
            training_samples.append(sample)

    # Also extract from features.json pre_episode_snapshots
    if FEATURES_PATH.exists():
        with open(FEATURES_PATH) as f:
            features = json.load(f)
        for pid, pdata in features.get("patients", {}).items():
            for snap in pdata.get("pre_episode_snapshots", []):
                if snap.get("features_by_minute"):
                    for i, minute_data in enumerate(snap["features_by_minute"]):
                        sample = {}
                        sample["hr"] = minute_data.get("hr", 0)
                        sample["hrv"] = minute_data.get("hrv", 0)
                        sample["eda"] = minute_data.get("eda", 0)
                        # Compute change rates from adjacent minutes
                        if i >= 2:
                            prev = snap["features_by_minute"][i - 2]
                            sample["hr_change_rate"] = sample["hr"] - prev.get("hr", sample["hr"])
                            sample["hrv_change_rate"] = sample["hrv"] - prev.get("hrv", sample["hrv"])
                            sample["eda_slope"] = sample["eda"] - prev.get("eda", sample["eda"])
                        else:
                            sample["hr_change_rate"] = 0
                            sample["hrv_change_rate"] = 0
                            sample["eda_slope"] = 0
                        # Last 2 minutes before episode are positive, rest negative
                        t = minute_data.get("t", i)
                        sample["label"] = 1 if t >= -2 else 0
                        sample["source"] = f"baseline_{pid}"
                        training_samples.append(sample)

    return training_samples


def load_community_data():
    """Load community-contributed training data."""
    community_samples = []
    if not COMMUNITY_DIR.exists():
        return community_samples

    for fpath in sorted(COMMUNITY_DIR.glob("*.json")):
        try:
            with open(fpath) as f:
                contribution = json.load(f)
            samples = contribution.get("training_samples", [])
            contributor_id = contribution.get("contributor_id", fpath.stem)
            for s in samples:
                s["source"] = f"community_{contributor_id}"
                community_samples.append(s)
        except (json.JSONDecodeError, KeyError):
            print(f"  Warning: skipping malformed contribution {fpath.name}")

    return community_samples


def train_model(training_samples):
    """Train the 3-classifier ensemble and return model artifacts."""
    X = np.array([[s[c] for c in FEATURE_COLS] for s in training_samples])
    y = np.array([s["label"] for s in training_samples])

    pos_count = int(y.sum())
    neg_count = len(y) - pos_count

    if pos_count == 0:
        print("  ERROR: No positive training samples. Cannot train.")
        return None

    weight_ratio = max(1, neg_count / max(pos_count, 1))
    print(f"  Training samples: {len(y)} ({pos_count} positive, {neg_count} negative)")
    print(f"  Class weight ratio: {weight_ratio:.1f}")

    # --- Model 1: Random Forest ---
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=5,
        class_weight={0: 1, 1: weight_ratio},
        random_state=42,
    )
    rf.fit(X, y)

    # --- Model 2: Gradient Boosting ---
    gbm = GradientBoostingClassifier(
        n_estimators=100, max_depth=3,
        learning_rate=0.1, random_state=42,
    )
    sample_weights = np.where(y == 1, weight_ratio, 1.0)
    gbm.fit(X, y, sample_weight=sample_weights)

    # --- Model 3: Logistic Regression ---
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    lr = LogisticRegression(
        class_weight={0: 1, 1: weight_ratio},
        max_iter=1000, random_state=42,
    )
    lr.fit(X_scaled, y)

    # --- Evaluate on training data ---
    rf_pred = rf.predict(X)
    gbm_pred = gbm.predict(X)
    lr_pred = lr.predict(X_scaled)

    # Ensemble prediction
    rf_prob = rf.predict_proba(X)[:, 1] if len(rf.classes_) > 1 else np.zeros(len(X))
    gbm_prob = gbm.predict_proba(X)[:, 1] if len(gbm.classes_) > 1 else np.zeros(len(X))
    lr_prob = lr.predict_proba(X_scaled)[:, 1] if len(lr.classes_) > 1 else np.zeros(len(X))
    ensemble_prob = 0.4 * rf_prob + 0.4 * gbm_prob + 0.2 * lr_prob
    ensemble_pred = (ensemble_prob >= 0.3).astype(int)

    metrics = {
        "accuracy": round(float(accuracy_score(y, ensemble_pred)), 4),
        "precision": round(float(precision_score(y, ensemble_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, ensemble_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y, ensemble_pred, zero_division=0)), 4),
    }

    feature_importance = dict(zip(FEATURE_COLS, [round(float(x), 4) for x in rf.feature_importances_]))

    # Count sources
    sources = {}
    for s in training_samples:
        src = s["source"].split("_")[0]
        sources[src] = sources.get(src, 0) + 1

    model_meta = {
        "model_type": "Ensemble (RandomForest + GradientBoosting + LogisticRegression)",
        "ensemble_weights": {"RandomForest": 0.4, "GradientBoosting": 0.4, "LogisticRegression": 0.2},
        "feature_columns": FEATURE_COLS,
        "alert_threshold": 0.3,
        "training_date": datetime.now().isoformat(),
        "training_samples": len(training_samples),
        "positive_samples": pos_count,
        "negative_samples": neg_count,
        "class_weight_ratio": round(weight_ratio, 1),
        "data_sources": sources,
        "metrics": metrics,
        "feature_importance": feature_importance,
        "version": 1,
    }

    return {
        "rf": rf,
        "gbm": gbm,
        "lr": lr,
        "scaler": scaler,
        "meta": model_meta,
    }


def save_model(model_artifacts, training_samples):
    """Persist model to disk."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Save sklearn models + scaler
    joblib.dump({
        "rf": model_artifacts["rf"],
        "gbm": model_artifacts["gbm"],
        "lr": model_artifacts["lr"],
        "scaler": model_artifacts["scaler"],
    }, MODEL_DIR / "ensemble.joblib")

    # Save metadata
    with open(MODEL_DIR / "model_meta.json", "w") as f:
        json.dump(model_artifacts["meta"], f, indent=2)

    # Save training data (for retraining when new data comes in)
    with open(MODEL_DIR / "training_data.json", "w") as f:
        json.dump(training_samples, f, indent=2)

    print(f"\n  Saved model to {MODEL_DIR}/")
    print(f"    ensemble.joblib      ({(MODEL_DIR / 'ensemble.joblib').stat().st_size / 1024:.0f} KB)")
    print(f"    model_meta.json")
    print(f"    training_data.json   ({len(training_samples)} samples)")


def main():
    print("=" * 60)
    print("POTS-AI Community Model Training")
    print("=" * 60)

    print("\n[1/4] Loading baseline cohort training data...")
    baseline_samples = load_baseline_training_data()
    print(f"       {len(baseline_samples)} samples from baseline cohort")

    print("\n[2/4] Loading community contributions...")
    community_samples = load_community_data()
    print(f"       {len(community_samples)} samples from community")

    all_samples = baseline_samples + community_samples
    print(f"\n       Total: {len(all_samples)} training samples")

    if len(all_samples) < 5:
        print("\n  ERROR: Not enough training data. Need at least 5 samples.")
        sys.exit(1)

    print("\n[3/4] Training ensemble model...")
    model_artifacts = train_model(all_samples)
    if model_artifacts is None:
        sys.exit(1)

    m = model_artifacts["meta"]["metrics"]
    print(f"\n  Performance:")
    print(f"    Accuracy:  {m['accuracy']}")
    print(f"    Precision: {m['precision']}")
    print(f"    Recall:    {m['recall']}")
    print(f"    F1 Score:  {m['f1_score']}")

    print(f"\n  Feature Importance:")
    for feat, imp in sorted(model_artifacts["meta"]["feature_importance"].items(), key=lambda x: -x[1]):
        bar = "#" * int(imp * 40)
        print(f"    {feat:20s} {imp:.4f} {bar}")

    print("\n[4/4] Saving model to disk...")
    save_model(model_artifacts, all_samples)

    print("\n" + "=" * 60)
    print("Model training complete.")
    print(f"  Version:  {model_artifacts['meta']['version']}")
    print(f"  Sources:  {model_artifacts['meta']['data_sources']}")
    print(f"  Samples:  {model_artifacts['meta']['training_samples']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
