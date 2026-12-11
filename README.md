# POTS Extraction Code

A public reference implementation of the extraction, feature engineering, and community-model portions of the POTS wearable analytics project.

## Contents

- `scripts/extract_features.py` — parses episode journals and biosignal exports, normalizes identifiers and timestamps, matches episodes to biosignals, and derives per-user and cohort features.
- `scripts/train_community_model.py` — combines de-identified training sources and trains a weighted ensemble of Random Forest, Gradient Boosting, and Logistic Regression classifiers.
- `app/api/poc/analyze/route.ts` — Next.js API route that computes baselines and personalized thresholds, invokes the trained model, and provides a threshold-based fallback.

## Privacy

This repository contains source code only. It does not include participant records, raw biosignal CSV files, generated patient artifacts, credentials, or trained model binaries. The code expects these artifacts to be supplied locally and intentionally does not commit or embed them.

Example local paths and generated output names in the source are integration points; they are not published datasets.

## Intended Use

This repository is for technical review, adaptation, and reproducibility. Clinical application requires appropriate consent, ethics oversight, validation, and security review.
