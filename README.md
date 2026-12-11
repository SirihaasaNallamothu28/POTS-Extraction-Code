# POTS Extraction Code

A public reference implementation of extraction and feature engineering for POTS wearable analytics.

## Contents

- `scripts/extract_features.py` — parses episode journals and biosignal exports, normalizes identifiers and timestamps, matches episodes to biosignals, and derives per-user and cohort features.
- `app/api/poc/analyze/route.ts` — Next.js API route that computes baselines and personalized thresholds, invokes a trained model, and provides a threshold-based fallback.

## Privacy

This repository contains source code only. It does not include participant records, raw biosignal CSV files, generated patient artifacts, credentials, or trained model binaries. The code expects these artifacts to be supplied locally and intentionally does not commit or embed them.

Example local paths and generated output names in the source are integration points; they are not published datasets.

## Intended Use

This repository is for technical review, adaptation, and reproducibility. Clinical application requires appropriate consent, ethics oversight, validation, and security review.
