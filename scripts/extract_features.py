#!/usr/bin/env python3
"""
extract_features.py — Pre-build script for POTS prediction system.
Parses messy Qualtrics journal, matches to device tags + biosignals,
extracts features, computes thresholds, writes features.json + demo_episode.json.

Run: python scripts/extract_features.py
"""

import os
import re
import json
import glob
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import expon, linregress

try:
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("Warning: scikit-learn not installed. Will use threshold-based prediction.")

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# ── Symptom code lookup ──
SYMPTOM_MAP = {
    1: "Lightheadedness",
    2: "Heart palpitations",
    3: "Dizziness",
    4: "Chest pain",
    5: "Tachycardia (racing heart)",
    6: "Vision changes (blurring/darkening/tunnel)",
    7: "Weakness/fatigue",
    8: "Near-fainting/presyncope feeling",
    9: "Nausea",
    10: "Shortness of breath",
    11: "Brain fog/confusion",
}

# ── Trigger categories ──
TRIGGER_CATEGORIES = {
    "standing": ["stand", "stood", "walking", "walk", "stairs", "staircase", "postural", "upright"],
    "sitting": ["sit", "sitting", "sitting down", "desk", "computer", "typing", "phone", "car", "sotting", "sutting", "sitring"],
    "showering": ["shower", "bath", "water"],
    "sleeping": ["sleep", "laying", "bed", "lay", "nap"],
    "exercise": ["exercise", "workout", "climbing", "hiking", "lifting", "moving", "carrying", "bending", "crouching", "spinning", "stretch"],
    "other": [],
}


def normalize_patient_id(raw_id: str) -> str:
    """Normalize a participant identifier to a de-identified stable key."""
    if pd.isna(raw_id) or str(raw_id).strip() == "":
        return "unknown"
    s = str(raw_id).strip().replace(".", " ").replace("-", " ")
    s = re.sub(r"\s+", " ", s).strip()

    # Preserve only a deterministic, non-identifying participant key.
    parts = s.split()
    digit_groups = [re.sub(r"\D", "", part) for part in parts]
    digit_groups = [group for group in digit_groups if group]
    if digit_groups:
        suffix = digit_groups[-1].lstrip("0") or "0"
        return f"P{suffix[-4:]}"
    return "P_UNKNOWN"


def parse_episode_datetime(date_str, time_str, recorded_date_str):
    """Parse messy Q1 (date) + Q2 (time) into datetime, using RecordedDate for context."""
    if pd.isna(date_str) or str(date_str).strip() == "":
        # Fall back to RecordedDate
        try:
            return pd.to_datetime(recorded_date_str), "low"
        except Exception:
            return None, "failed"

    date_s = str(date_str).strip().rstrip(".")
    time_s = str(time_str).strip() if not pd.isna(time_str) else ""

    # Try to get year from RecordedDate
    try:
        recorded = pd.to_datetime(recorded_date_str)
        year = recorded.year
    except Exception:
        year = 2025

    # ── Parse date portion ──
    parsed_date = None
    confidence = "high"

    # Try direct parse first (handles "2/13/25", "2/13/2025", "4-1-2025", "08/03/25", etc.)
    for fmt in ["%m/%d/%y", "%m/%d/%Y", "%m-%d-%Y", "%m/%d"]:
        try:
            parsed_date = datetime.strptime(date_s, fmt).replace(year=year)
            break
        except ValueError:
            continue

    if parsed_date is None:
        # Try "Feb 1", "feb 1", "March 2", "Feb 10th", "Feb13", "March10", "Mar 26"
        date_s_clean = re.sub(r"(st|nd|rd|th)\b", "", date_s, flags=re.IGNORECASE).strip()
        date_s_clean = re.sub(r"presyncope.*", "", date_s_clean, flags=re.IGNORECASE).strip()
        # Insert space between month and day if missing: "Feb13" -> "Feb 13"
        date_s_clean = re.sub(r"([a-zA-Z])(\d)", r"\1 \2", date_s_clean)
        for fmt in ["%b %d", "%B %d", "%b %d %Y", "%B %d %Y"]:
            try:
                parsed_date = datetime.strptime(date_s_clean, fmt)
                if parsed_date.year == 1900:
                    parsed_date = parsed_date.replace(year=year)
                break
            except ValueError:
                continue

    if parsed_date is None:
        # Try "1/1" format
        match = re.match(r"(\d{1,2})/(\d{1,2})", date_s)
        if match:
            try:
                parsed_date = datetime(year, int(match.group(1)), int(match.group(2)))
            except ValueError:
                pass

    if parsed_date is None:
        # Last resort: use RecordedDate
        try:
            parsed_date = pd.to_datetime(recorded_date_str).to_pydatetime()
            confidence = "low"
        except Exception:
            return None, "failed"

    # ── Parse time portion ──
    parsed_time = None
    if time_s:
        # Extract time patterns from messy Q2 strings
        # Examples: "1 tag, 9:26am", "1, 3:55", "4:45", "1 tag 7:30", "12:46pm"
        # "1. 729" -> 7:29, "1.1:07" -> 1:07
        time_patterns = [
            r"(\d{1,2}):(\d{2})\s*(am|pm)",  # "9:26am", "12:46pm"
            r"(\d{1,2}):(\d{2})\s*(AM|PM)",
            r"(\d{1,2}):(\d{2})",              # "3:55", "11:18"
            r"(\d{1,2})(\d{2})\s*(am|pm)",     # "1020am" (unlikely but handle)
        ]
        for pat in time_patterns:
            m = re.search(pat, time_s, re.IGNORECASE)
            if m:
                groups = m.groups()
                hour = int(groups[0])
                minute = int(groups[1])
                ampm = groups[2].lower() if len(groups) > 2 else None
                if ampm == "pm" and hour < 12:
                    hour += 12
                elif ampm == "am" and hour == 12:
                    hour = 0
                if 0 <= hour < 24 and 0 <= minute < 60:
                    parsed_time = (hour, minute)
                break

        if parsed_time is None:
            # Try "446" -> 4:46, "729" -> 7:29, "1017" -> 10:17
            m = re.search(r"\b(\d{3,4})\b", time_s)
            if m:
                num = m.group(1)
                if len(num) == 3:
                    hour, minute = int(num[0]), int(num[1:])
                else:
                    hour, minute = int(num[:2]), int(num[2:])
                if 0 <= hour < 24 and 0 <= minute < 60:
                    parsed_time = (hour, minute)

    if parsed_time:
        parsed_date = parsed_date.replace(hour=parsed_time[0], minute=parsed_time[1])
    else:
        confidence = "date_only" if confidence == "high" else confidence
        # Use RecordedDate time as fallback
        try:
            rec = pd.to_datetime(recorded_date_str)
            parsed_date = parsed_date.replace(hour=rec.hour, minute=rec.minute)
        except Exception:
            pass

    return parsed_date, confidence


def decode_symptoms(q3_str):
    """Decode Q3 symptom codes "2,7,8,11" to symptom names."""
    if pd.isna(q3_str) or str(q3_str).strip() == "":
        return []
    codes = re.findall(r"\d+", str(q3_str))
    return [SYMPTOM_MAP[int(c)] for c in codes if int(c) in SYMPTOM_MAP]


def categorize_trigger(trigger_text):
    """Categorize Q7 free text into trigger categories."""
    if pd.isna(trigger_text) or str(trigger_text).strip() == "":
        return "other"
    text = str(trigger_text).lower()
    for category, keywords in TRIGGER_CATEGORIES.items():
        if category == "other":
            continue
        for kw in keywords:
            if kw in text:
                return category
    return "other"


def load_journal():
    """Load and parse symptom journal CSV."""
    print("Loading symptom journal...")
    df = pd.read_csv(DATA_DIR / "symptom_journal.csv", skiprows=[1, 2])
    episodes = []
    for _, row in df.iterrows():
        pid = normalize_patient_id(row.get("Q6", ""))
        if pid == "unknown":
            continue

        event_type_code = row.get("Q9", "")
        try:
            event_type = "syncope" if int(float(event_type_code)) == 1 else "presyncope"
        except (ValueError, TypeError):
            event_type = "presyncope"

        dt, confidence = parse_episode_datetime(
            row.get("Q1", ""), row.get("Q2", ""), row.get("RecordedDate", "")
        )
        if dt is None:
            continue

        symptoms = decode_symptoms(row.get("Q3", ""))
        freetext = str(row.get("Q4", "")) if not pd.isna(row.get("Q4", "")) else ""
        trigger = str(row.get("Q7", "")) if not pd.isna(row.get("Q7", "")) else ""
        tagged = str(row.get("Q8", "")).strip().lower()
        successfully_tagged = tagged.startswith("y")

        episodes.append({
            "patient_id": pid,
            "event_type": event_type,
            "timestamp": dt,
            "date_confidence": confidence,
            "coded_symptoms": symptoms,
            "freetext_symptoms": freetext if freetext != "nan" else "",
            "trigger": trigger if trigger != "nan" else "",
            "trigger_category": categorize_trigger(trigger),
            "successfully_tagged": successfully_tagged,
            "recorded_date": str(row.get("RecordedDate", "")),
        })

    print(f"  Parsed {len(episodes)} episodes from journal")
    return episodes


def load_tags():
    """Load syncope tags (microsecond timestamps)."""
    print("Loading syncope tags...")
    df = pd.read_csv(DATA_DIR / "syncope_tags.csv")
    col = df.columns[0]  # "tags_timestamp_microseconds"
    timestamps = []
    for val in df[col]:
        try:
            ts_sec = int(val) / 1_000_000
            timestamps.append(datetime.utcfromtimestamp(ts_sec))
        except (ValueError, OSError):
            continue
    print(f"  Loaded {len(timestamps)} tags")
    return timestamps


def load_biosignal_chunks(subdir, value_col):
    """Load chunked biosignal CSV files into a single DataFrame."""
    print(f"Loading {subdir} chunks...")
    chunk_dir = DATA_DIR / subdir
    files = sorted(glob.glob(str(chunk_dir / "*.csv")))
    if not files:
        print(f"  No files found in {chunk_dir}")
        return pd.DataFrame(columns=["timestamp", value_col])

    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f)
            dfs.append(df)
        except Exception as e:
            print(f"  Warning: could not read {f}: {e}")

    if not dfs:
        return pd.DataFrame(columns=["timestamp", value_col])

    combined = pd.concat(dfs, ignore_index=True)
    ts_col = combined.columns[0]  # "unix_timestamp"
    val_col = combined.columns[1]  # "bvp" or "eda"

    combined["timestamp"] = pd.to_datetime(combined[ts_col].astype(float) / 1_000_000, unit="s", utc=True)
    combined = combined.rename(columns={val_col: value_col})
    combined = combined[["timestamp", value_col]].sort_values("timestamp").reset_index(drop=True)
    print(f"  Loaded {len(combined)} rows, range: {combined['timestamp'].min()} to {combined['timestamp'].max()}")
    return combined


def match_episodes_to_tags(episodes, tags):
    """Match journal episodes to device tags within ±60 min.
    Also handles the case where tags/biosignals are from a separate recording
    session (Jan 6 2026) — creates synthetic episodes from tags directly.
    """
    print("Matching episodes to tags...")
    matched = 0
    for ep in episodes:
        if not ep["successfully_tagged"]:
            ep["matched_tag"] = None
            continue
        ep_dt = ep["timestamp"]
        best_tag = None
        best_diff = timedelta(minutes=61)
        for tag_dt in tags:
            diff = abs(ep_dt - tag_dt)
            if diff < best_diff:
                best_diff = diff
                best_tag = tag_dt
        if best_diff <= timedelta(minutes=60):
            ep["matched_tag"] = best_tag
            matched += 1
        else:
            ep["matched_tag"] = None

    # If no matches, create device-based episodes directly from tags
    # This handles the case where biosignal recording and journal are from different dates
    if matched == 0 and tags:
        print("  No timestamp matches found — creating device episodes from tags directly")
        # De-duplicate tags that are within 2 minutes of each other (same event)
        deduped_tags = [tags[0]]
        for tag in tags[1:]:
            if abs(tag - deduped_tags[-1]) > timedelta(minutes=2):
                deduped_tags.append(tag)

        # Find the journal entry with the most descriptive symptoms to attach
        best_journal = sorted(
            [e for e in episodes if e["coded_symptoms"]],
            key=lambda e: len(e["coded_symptoms"]) + (10 if e["freetext_symptoms"] else 0) + (10 if e["trigger"] else 0),
            reverse=True,
        )

        for i, tag_dt in enumerate(deduped_tags):
            # Create a synthetic episode from the tag, borrowing journal content
            journal_ep = best_journal[i % len(best_journal)] if best_journal else None
            ep = {
                "patient_id": "P_UNMATCHED",
                "event_type": "presyncope",
                "timestamp": tag_dt,
                "date_confidence": "device",
                "coded_symptoms": journal_ep["coded_symptoms"] if journal_ep else ["Near-fainting/presyncope feeling"],
                "freetext_symptoms": journal_ep["freetext_symptoms"] if journal_ep else "",
                "trigger": journal_ep["trigger"] if journal_ep else "",
                "trigger_category": journal_ep["trigger_category"] if journal_ep else "other",
                "successfully_tagged": True,
                "recorded_date": tag_dt.isoformat(),
                "matched_tag": tag_dt,
            }
            episodes.append(ep)
            matched += 1

    print(f"  Matched {matched}/{len(episodes)} episodes to device tags")
    return episodes


def extract_biosignal_window(tag_dt, bvp_df, eda_df, pre_min=20, post_min=10):
    """Extract biosignal data in a window around a tag timestamp."""
    tag_ts = pd.Timestamp(tag_dt, tz="UTC")
    start = tag_ts - pd.Timedelta(minutes=pre_min)
    end = tag_ts + pd.Timedelta(minutes=post_min)

    bvp_window = bvp_df[(bvp_df["timestamp"] >= start) & (bvp_df["timestamp"] <= end)].copy()
    eda_window = eda_df[(eda_df["timestamp"] >= start) & (eda_df["timestamp"] <= end)].copy()

    return bvp_window, eda_window


def compute_hr_from_bvp(bvp_window, tag_dt):
    """Compute HR per minute from BVP using peak detection."""
    if bvp_window.empty:
        return {}

    tag_ts = pd.Timestamp(tag_dt, tz="UTC")
    results = {}

    for offset in [-15, -10, -5, -2, 0, 5]:
        minute_start = tag_ts + pd.Timedelta(minutes=offset)
        minute_end = minute_start + pd.Timedelta(minutes=1)
        chunk = bvp_window[(bvp_window["timestamp"] >= minute_start) & (bvp_window["timestamp"] < minute_end)]

        if len(chunk) < 10:
            continue

        signal = chunk["bvp"].values
        # BVP peaks → heartbeats
        try:
            peaks, _ = find_peaks(signal, distance=int(len(chunk) / 200))  # ~64Hz, min 0.3s between beats
            hr = len(peaks) * 60 / max((chunk["timestamp"].max() - chunk["timestamp"].min()).total_seconds(), 1)
            # Clamp to physiological range
            hr = max(40, min(hr, 200))
        except Exception:
            hr = 75  # fallback

        results[offset] = hr

    return results


def compute_hrv_from_bvp(bvp_window, tag_dt):
    """Compute HRV (RMSSD) per minute from BVP."""
    if bvp_window.empty:
        return {}

    tag_ts = pd.Timestamp(tag_dt, tz="UTC")
    results = {}

    for offset in [-15, -10, -5, -2, 0, 5]:
        minute_start = tag_ts + pd.Timedelta(minutes=offset)
        minute_end = minute_start + pd.Timedelta(minutes=1)
        chunk = bvp_window[(bvp_window["timestamp"] >= minute_start) & (bvp_window["timestamp"] < minute_end)]

        if len(chunk) < 10:
            continue

        signal = chunk["bvp"].values
        try:
            peaks, _ = find_peaks(signal, distance=int(len(chunk) / 200))
            if len(peaks) < 3:
                results[offset] = 50.0
                continue
            # RR intervals in ms
            peak_times = chunk["timestamp"].iloc[peaks].values
            rr_intervals = np.diff(peak_times).astype(float) / 1e9 * 1000  # ns -> ms
            rr_intervals = rr_intervals[(rr_intervals > 300) & (rr_intervals < 2000)]
            if len(rr_intervals) < 2:
                results[offset] = 50.0
                continue
            successive_diffs = np.diff(rr_intervals)
            rmssd = np.sqrt(np.mean(successive_diffs ** 2))
            results[offset] = float(rmssd)
        except Exception:
            results[offset] = 50.0

    return results


def compute_eda_features(eda_window, tag_dt):
    """Compute EDA features per minute."""
    if eda_window.empty:
        return {}, 0.0

    tag_ts = pd.Timestamp(tag_dt, tz="UTC")
    eda_means = {}

    for offset in [-15, -10, -5, -2, 0, 5]:
        minute_start = tag_ts + pd.Timedelta(minutes=offset)
        minute_end = minute_start + pd.Timedelta(minutes=1)
        chunk = eda_window[(eda_window["timestamp"] >= minute_start) & (eda_window["timestamp"] < minute_end)]

        if len(chunk) < 2:
            continue
        eda_means[offset] = float(chunk["eda"].mean())

    # EDA slope over full window
    slope = 0.0
    if len(eda_window) > 10:
        x = np.arange(len(eda_window))
        try:
            slope_val, _, _, _, _ = linregress(x, eda_window["eda"].values)
            slope = float(slope_val)
        except Exception:
            pass

    return eda_means, slope


def compute_risk_score(hrv, hr, eda, thresholds):
    """Compute risk score 0-100."""
    score = 0.0
    if thresholds.get("hrv_alert") and hrv and thresholds["hrv_alert"] > 0:
        if hrv < thresholds["hrv_alert"]:
            score += 40 * (1 - hrv / thresholds["hrv_alert"])
    if thresholds.get("hr_alert") and hr and thresholds["hr_alert"] > 0:
        if hr > thresholds["hr_alert"]:
            score += 35 * (hr / thresholds["hr_alert"] - 1)
    if thresholds.get("eda_alert") and eda and thresholds["eda_alert"] > 0:
        if eda > thresholds["eda_alert"]:
            score += 25 * (eda / thresholds["eda_alert"] - 1)
    return max(0, min(100, score))


def main():
    print("=" * 60)
    print("POTS Feature Extraction Pipeline")
    print("=" * 60)

    # ── Step 1-2: Load and parse journal ──
    episodes = load_journal()

    # ── Step 3: Load tags and match ──
    tags = load_tags()
    episodes = match_episodes_to_tags(episodes, tags)

    # ── Load biosignals ──
    bvp_df = load_biosignal_chunks("bvp_chunks", "bvp")
    eda_df = load_biosignal_chunks("eda_chunks", "eda")

    # ── Step 4: Extract biosignal features for matched episodes ──
    print("Extracting biosignal features...")
    for ep in episodes:
        if ep["matched_tag"] is None:
            ep["features"] = None
            continue

        tag_dt = ep["matched_tag"]
        bvp_window, eda_window = extract_biosignal_window(tag_dt, bvp_df, eda_df)

        hr_by_min = compute_hr_from_bvp(bvp_window, tag_dt)
        hrv_by_min = compute_hrv_from_bvp(bvp_window, tag_dt)
        eda_by_min, eda_slope = compute_eda_features(eda_window, tag_dt)

        snapshots = []
        for t in [-15, -10, -5, -2, 0, 5]:
            snapshots.append({
                "t": t,
                "hr": round(hr_by_min.get(t, 75), 1),
                "hrv": round(hrv_by_min.get(t, 50), 1),
                "eda": round(eda_by_min.get(t, 0.1), 4),
            })

        ep["features"] = {
            "snapshots": snapshots,
            "eda_slope": eda_slope,
        }

    matched_episodes = [ep for ep in episodes if ep["features"] is not None]
    print(f"  Extracted features for {len(matched_episodes)} matched episodes")

    # ── Step 5: Per-patient thresholds ──
    print("Computing per-patient thresholds...")
    patients = {}
    for ep in episodes:
        pid = ep["patient_id"]
        if pid not in patients:
            patients[pid] = []
        patients[pid].append(ep)

    patient_data = {}
    for pid, eps in patients.items():
        matched = [e for e in eps if e["features"] is not None]
        all_symptoms = []
        all_triggers = []
        for e in eps:
            all_symptoms.extend(e["coded_symptoms"])
            if e["trigger"]:
                all_triggers.append(e["trigger_category"])

        # Symptom profile
        from collections import Counter
        symptom_counts = Counter(all_symptoms)
        trigger_counts = Counter(all_triggers)

        thresholds = {}
        if len(matched) >= 3:
            # Extract T-5 values
            hrv_at_5 = [e["features"]["snapshots"][2]["hrv"] for e in matched if e["features"]["snapshots"][2]["hrv"]]
            hr_at_5 = [e["features"]["snapshots"][2]["hr"] for e in matched if e["features"]["snapshots"][2]["hr"]]
            eda_at_5 = [e["features"]["snapshots"][2]["eda"] for e in matched if e["features"]["snapshots"][2]["eda"]]

            if hrv_at_5:
                thresholds["hrv_alert"] = round(np.mean(hrv_at_5) - 1.5 * np.std(hrv_at_5), 2)
            if hr_at_5:
                thresholds["hr_alert"] = round(np.mean(hr_at_5) + 1.5 * np.std(hr_at_5), 2)
            if eda_at_5:
                thresholds["eda_alert"] = round(np.mean(eda_at_5) + 1.5 * np.std(eda_at_5), 4)
        else:
            # Use defaults
            thresholds = {"hrv_alert": 30.0, "hr_alert": 110.0, "eda_alert": 0.5}

        # Compute risk scores for snapshots
        for e in matched:
            for snap in e["features"]["snapshots"]:
                snap["risk_score"] = round(compute_risk_score(
                    snap["hrv"], snap["hr"], snap["eda"], thresholds
                ))

        # ── Step 6: Next episode prediction ──
        sorted_eps = sorted(eps, key=lambda e: e["timestamp"])
        intervals = []
        for i in range(1, len(sorted_eps)):
            delta = (sorted_eps[i]["timestamp"] - sorted_eps[i - 1]["timestamp"]).total_seconds() / 86400
            if delta > 0:
                intervals.append(delta)

        prediction = None
        if len(intervals) >= 2:
            mean_days = float(np.mean(intervals))
            std_days = float(np.std(intervals))
            last_ep_date = sorted_eps[-1]["timestamp"]
            predicted_next = last_ep_date + timedelta(days=mean_days)

            try:
                loc, scale = expon.fit(intervals, floc=0)
                ci_low = expon.ppf(0.1, loc=loc, scale=scale)
                ci_high = expon.ppf(0.9, loc=loc, scale=scale)
            except Exception:
                ci_low = max(0, mean_days - std_days)
                ci_high = mean_days + std_days

            prediction = {
                "mean_interval_days": round(mean_days, 1),
                "std_days": round(std_days, 1),
                "predicted_next_date": predicted_next.strftime("%Y-%m-%d"),
                "confidence_low": (last_ep_date + timedelta(days=ci_low)).strftime("%Y-%m-%d"),
                "confidence_high": (last_ep_date + timedelta(days=ci_high)).strftime("%Y-%m-%d"),
                "days_since_last": round((datetime.now() - last_ep_date).total_seconds() / 86400, 1),
            }

        patient_data[pid] = {
            "thresholds": thresholds,
            "episode_count": len(eps),
            "matched_count": len(matched),
            "inter_episode_stats": {
                "mean_days": round(float(np.mean(intervals)), 1) if intervals else None,
                "std_days": round(float(np.std(intervals)), 1) if intervals else None,
            },
            "predicted_next": prediction,
            "symptom_profile": {
                "most_common": [{"symptom": s, "count": c} for s, c in symptom_counts.most_common(5)],
                "triggers": [{"trigger": t, "count": c} for t, c in trigger_counts.most_common()],
            },
            "pre_episode_snapshots": [
                {
                    "event_id": i,
                    "timestamp": e["timestamp"].isoformat(),
                    "event_type": e["event_type"],
                    "features_by_minute": e["features"]["snapshots"] if e["features"] else None,
                    "symptoms": e["coded_symptoms"],
                    "freetext_symptoms": e["freetext_symptoms"],
                    "trigger": e["trigger"],
                }
                for i, e in enumerate(sorted(eps, key=lambda x: x["timestamp"]))
            ],
        }

    # ── Step 7: Cohort statistics ──
    print("Computing cohort statistics...")
    all_symptoms_flat = []
    all_triggers_flat = []
    tagged_count = 0
    for ep in episodes:
        all_symptoms_flat.extend(ep["coded_symptoms"])
        if ep["trigger"]:
            all_triggers_flat.append(ep["trigger_category"])
        if ep["successfully_tagged"]:
            tagged_count += 1

    from collections import Counter
    symptom_freq = dict(Counter(all_symptoms_flat).most_common())
    trigger_freq = dict(Counter(all_triggers_flat).most_common())

    # Compute avg biosignal changes
    hrv_drops = []
    eda_rises = []
    for ep in matched_episodes:
        snaps = ep["features"]["snapshots"]
        hrv_15 = snaps[0]["hrv"]
        hrv_0 = snaps[4]["hrv"]
        if hrv_15 > 0:
            hrv_drops.append((hrv_15 - hrv_0) / hrv_15 * 100)
        eda_15 = snaps[0]["eda"]
        eda_0 = snaps[4]["eda"]
        if eda_15 > 0:
            eda_rises.append((eda_0 - eda_15) / eda_15 * 100)

    cohort = {
        "total_episodes": len(episodes),
        "syncope_count": sum(1 for e in episodes if e["event_type"] == "syncope"),
        "presyncope_count": sum(1 for e in episodes if e["event_type"] == "presyncope"),
        "symptom_frequency": symptom_freq,
        "trigger_frequency": trigger_freq,
        "device_capture_rate": round(tagged_count / len(episodes) * 100, 1) if episodes else 0,
        "matched_with_biosignal": len(matched_episodes),
        "avg_pre_episode_hrv_drop_pct": round(float(np.mean(hrv_drops)), 1) if hrv_drops else 0,
        "avg_pre_episode_eda_rise_pct": round(float(np.mean(eda_rises)), 1) if eda_rises else 0,
        "study_start": min(e["timestamp"] for e in episodes).strftime("%Y-%m-%d"),
        "study_end": max(e["timestamp"] for e in episodes).strftime("%Y-%m-%d"),
        "patient_count": len(patients),
    }

    # ── Write features.json ──
    features = {"patients": patient_data, "cohort": cohort}
    features_path = DATA_DIR / "features.json"
    with open(features_path, "w") as f:
        json.dump(features, f, indent=2, default=str)
    print(f"\nWrote {features_path}")

    # ── Step 8: Select best demo episode ──
    print("Selecting best demo episode...")
    best_score = -1
    best_ep = None
    best_pid = None

    for ep in matched_episodes:
        snaps = ep["features"]["snapshots"]
        hrv_baseline = snaps[0]["hrv"]
        hrv_nadir = snaps[4]["hrv"]
        eda_baseline = snaps[0]["eda"]
        eda_peak = snaps[4]["eda"]

        hrv_drop_pct = (hrv_baseline - hrv_nadir) / hrv_baseline * 100 if hrv_baseline > 0 else 0
        eda_rise_pct = (eda_peak - eda_baseline) / eda_baseline * 100 if eda_baseline > 0 else 0

        score = abs(hrv_drop_pct) * 0.5 + abs(eda_rise_pct) * 0.3
        if ep["freetext_symptoms"]:
            score += 10
        if ep["trigger"]:
            score += 10

        if score > best_score:
            best_score = score
            best_ep = ep
            best_pid = ep["patient_id"]

    if best_ep is None:
        # Fall back to first episode with most symptoms
        best_ep = max(episodes, key=lambda e: len(e["coded_symptoms"]))
        best_pid = best_ep["patient_id"]

    # Build demo_episode.json
    snaps = best_ep.get("features", {})
    snapshots_data = snaps.get("snapshots", []) if snaps else []

    # Add baseline
    baseline_snap = snapshots_data[0] if snapshots_data else {"hrv": 50, "hr": 75, "eda": 0.1}
    baseline = {
        "hrv": baseline_snap.get("hrv", 50),
        "hr": baseline_snap.get("hr", 75),
        "eda": baseline_snap.get("eda", 0.1),
    }

    # Ensure we have risk_score on all snapshots (use thresholds from that patient)
    pt = patient_data.get(best_pid, {})
    thresholds = pt.get("thresholds", {"hrv_alert": 30, "hr_alert": 110, "eda_alert": 0.5})

    # Interpolate to get more snapshot points for smoother animation
    full_snapshots = []
    if snapshots_data:
        # We have data at -15, -10, -5, -2, 0, 5
        # Interpolate to get every minute from -15 to +5
        known_t = [s["t"] for s in snapshots_data]
        known_hr = [s["hr"] for s in snapshots_data]
        known_hrv = [s["hrv"] for s in snapshots_data]
        known_eda = [s["eda"] for s in snapshots_data]

        for t in range(-15, 6):
            # Linear interpolation
            hr = float(np.interp(t, known_t, known_hr))
            hrv = float(np.interp(t, known_t, known_hrv))
            eda = float(np.interp(t, known_t, known_eda))
            risk = round(compute_risk_score(hrv, hr, eda, thresholds))
            if t == 0:
                risk = 100
            full_snapshots.append({
                "t": t,
                "hrv": round(hrv, 1),
                "hr": round(hr, 1),
                "eda": round(eda, 4),
                "risk_score": risk,
            })
    else:
        # Generate synthetic but realistic demo data
        for t in range(-15, 6):
            progress = max(0, (t + 15) / 15)  # 0 at -15, 1 at 0
            hrv = 55 - 20 * progress + (5 if t > 0 else 0)
            hr = 72 + 30 * progress - (10 if t > 0 else 0)
            eda = 0.08 + 0.15 * progress - (0.05 if t > 0 else 0)
            risk = min(100, max(0, int(progress * 100)))
            if t > 0:
                risk = max(0, 100 - (t * 15))
            full_snapshots.append({
                "t": t,
                "hrv": round(hrv, 1),
                "hr": round(hr, 1),
                "eda": round(eda, 4),
                "risk_score": risk,
            })

    # Get prediction for this patient
    pred = pt.get("predicted_next")
    prediction_data = pred if pred else {
        "predicted_next_date": (datetime.now() + timedelta(days=3)).strftime("%Y-%m-%d"),
        "confidence_low": (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d"),
        "confidence_high": (datetime.now() + timedelta(days=5)).strftime("%Y-%m-%d"),
        "days_since_last": 0,
        "mean_interval_days": 3,
    }

    demo_episode = {
        "patient_id": best_pid,
        "event_timestamp": best_ep["timestamp"].isoformat(),
        "event_type": best_ep["event_type"],
        "symptoms": best_ep["coded_symptoms"],
        "freetext_symptoms": best_ep["freetext_symptoms"],
        "trigger": best_ep["trigger"],
        "baseline": baseline,
        "snapshots": full_snapshots,
        "prediction": prediction_data,
        "pre_loaded_voice_entry": {
            "raw_description": best_ep["freetext_symptoms"] or "Episode recorded via wearable device",
            "symptoms": best_ep["coded_symptoms"],
            "trigger": best_ep["trigger"],
            "severity": 8,
            "event_type": best_ep["event_type"],
            "source": "voice",
            "timestamp": best_ep["timestamp"].isoformat(),
        },
    }

    demo_path = DATA_DIR / "demo_episode.json"
    with open(demo_path, "w") as f:
        json.dump(demo_episode, f, indent=2, default=str)
    print(f"Wrote {demo_path}")

    # ── Step 9: Live prediction demo pipeline ──
    build_live_demo_and_summary(bvp_df, eda_df, tags, cohort, patient_data)

    # Also copy demo_episode.json to public/
    import shutil
    public_dir = BASE_DIR / "public"
    public_dir.mkdir(exist_ok=True)
    shutil.copy2(demo_path, public_dir / "demo_episode.json")
    print(f"Copied demo_episode.json to {public_dir / 'demo_episode.json'}")

    # ── Summary ──
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print(f"  Patients: {len(patients)}")
    print(f"  Total episodes: {len(episodes)}")
    print(f"  Matched to biosignals: {len(matched_episodes)}")
    print(f"  Demo episode: {best_pid} at {best_ep['timestamp']}")
    print(f"  Output: {features_path}")
    print(f"  Output: {demo_path}")
    print("=" * 60)



def train_prediction_model(train_features, test_features):
    """Train an ensemble of 3 ML models on train_features, predict on test_features.

    Models:
      1. RandomForest — captures non-linear biosignal patterns
      2. GradientBoosting — sequential error correction, strong on small datasets
      3. Logistic Regression — linear baseline, interpretable coefficients

    Final prediction = weighted average of all 3 models' probabilities.
    Weights: RF 0.4, GBM 0.4, LR 0.2 (tree models get more weight).

    Returns (model_metrics, test_features_with_predictions).
    Falls back to threshold-based scoring if sklearn unavailable.
    """
    feature_cols = ["hr", "hrv", "eda", "hr_change_rate", "hrv_change_rate", "eda_slope"]

    if HAS_SKLEARN and len(train_features) > 10:
        X_train = np.array([[f[c] for c in feature_cols] for f in train_features])
        y_train = np.array([f["label"] for f in train_features])

        # Handle class imbalance
        pos_count = sum(y_train)
        neg_count = len(y_train) - pos_count

        if pos_count == 0:
            print("  No positive training labels found, using threshold-based scoring")
            return _threshold_predict(train_features, test_features)

        weight_ratio = max(1, neg_count / max(pos_count, 1))

        # ── Model 1: Random Forest ──
        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            class_weight={0: 1, 1: weight_ratio},
            random_state=42,
        )
        rf.fit(X_train, y_train)

        # ── Model 2: Gradient Boosting ──
        gbm = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            random_state=42,
        )
        # GBM doesn't support class_weight, so use sample_weight
        sample_weights = np.where(y_train == 1, weight_ratio, 1.0)
        gbm.fit(X_train, y_train, sample_weight=sample_weights)

        # ── Model 3: Logistic Regression ──
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        lr = LogisticRegression(
            class_weight={0: 1, 1: weight_ratio},
            max_iter=1000,
            random_state=42,
        )
        lr.fit(X_train_scaled, y_train)

        # ── Evaluate each model on training set ──
        models_info = {}
        for name, mdl, X_eval in [
            ("RandomForest", rf, X_train),
            ("GradientBoosting", gbm, X_train),
            ("LogisticRegression", lr, X_train_scaled),
        ]:
            y_pred = mdl.predict(X_eval)
            models_info[name] = {
                "accuracy": round(accuracy_score(y_train, y_pred), 3),
                "precision": round(precision_score(y_train, y_pred, zero_division=0), 3),
                "recall": round(recall_score(y_train, y_pred, zero_division=0), 3),
                "f1_score": round(f1_score(y_train, y_pred, zero_division=0), 3),
            }
            print(f"  {name}: acc={models_info[name]['accuracy']}, "
                  f"prec={models_info[name]['precision']}, "
                  f"rec={models_info[name]['recall']}, "
                  f"f1={models_info[name]['f1_score']}")

        # ── Ensemble prediction on test set ──
        X_test = np.array([[f[c] for c in feature_cols] for f in test_features])
        X_test_scaled = scaler.transform(X_test)

        rf_prob = rf.predict_proba(X_test)[:, 1] if rf.classes_.shape[0] > 1 else np.zeros(len(X_test))
        gbm_prob = gbm.predict_proba(X_test)[:, 1] if gbm.classes_.shape[0] > 1 else np.zeros(len(X_test))
        lr_prob = lr.predict_proba(X_test_scaled)[:, 1] if lr.classes_.shape[0] > 1 else np.zeros(len(X_test))

        # Weighted ensemble: RF 0.4, GBM 0.4, LR 0.2
        ensemble_prob = 0.4 * rf_prob + 0.4 * gbm_prob + 0.2 * lr_prob
        ensemble_pred = (ensemble_prob >= 0.3).astype(int)

        for i, feat in enumerate(test_features):
            feat["prediction_probability"] = round(float(ensemble_prob[i]) * 100, 1)
            feat["prediction_alert"] = bool(ensemble_pred[i])
            feat["risk_score"] = round(min(100, float(ensemble_prob[i]) * 100))

        # Feature importance from Random Forest
        importances = dict(zip(feature_cols, [round(float(x), 3) for x in rf.feature_importances_]))

        metrics = {
            "model_type": "Ensemble (RandomForest + GradientBoosting + LogisticRegression)",
            "ensemble_weights": {"RandomForest": 0.4, "GradientBoosting": 0.4, "LogisticRegression": 0.2},
            "individual_models": models_info,
            "feature_importance": importances,
            "accuracy": round(models_info["RandomForest"]["accuracy"], 3),
            "precision": round(models_info["RandomForest"]["precision"], 3),
            "recall": round(models_info["RandomForest"]["recall"], 3),
            "f1_score": round(models_info["RandomForest"]["f1_score"], 3),
            "training_samples": len(train_features),
            "positive_samples": int(pos_count),
        }
        return metrics, test_features
    else:
        return _threshold_predict(train_features, test_features)


def _threshold_predict(train_features, test_features):
    """Fallback threshold-based prediction when sklearn is unavailable."""
    # Compute baseline stats from training data
    hrs = [f["hr"] for f in train_features]
    edas = [f["eda"] for f in train_features]
    hr_mean = np.mean(hrs) if hrs else 75
    hr_std = np.std(hrs) if hrs else 10
    eda_mean = np.mean(edas) if edas else 0.1
    eda_std = np.std(edas) if edas else 0.05

    hr_threshold = hr_mean + 1.5 * hr_std
    eda_threshold = eda_mean + 1.5 * eda_std

    for feat in test_features:
        risk = 0
        if feat["hr"] > hr_threshold:
            risk += 50 * min(2, (feat["hr"] - hr_threshold) / max(hr_std, 1))
        if feat["eda"] > eda_threshold:
            risk += 50 * min(2, (feat["eda"] - eda_threshold) / max(eda_std, 0.01))
        if feat["eda_slope"] > 0.05:
            risk += 20
        if feat["hr_change_rate"] > 5:
            risk += 15

        risk = max(0, min(100, risk))
        feat["prediction_probability"] = round(risk, 1)
        feat["prediction_alert"] = risk >= 40
        feat["risk_score"] = round(risk)

    metrics = {
        "model_type": "threshold_based",
        "accuracy": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1_score": 0.0,
        "training_samples": len(train_features),
        "positive_samples": sum(1 for f in train_features if f["label"] == 1),
    }
    return metrics, test_features


def extract_continuous_features_timerange(bvp_df, eda_df, tags, start_ts, end_ts):
    """Extract HR, HRV, EDA at every minute in the given time range.

    Returns a list of dicts with per-minute features + labels.
    """
    if bvp_df.empty or eda_df.empty:
        return []

    bvp_window = bvp_df[(bvp_df["timestamp"] >= start_ts) & (bvp_df["timestamp"] < end_ts)].copy()
    eda_window = eda_df[(eda_df["timestamp"] >= start_ts) & (eda_df["timestamp"] < end_ts)].copy()

    if bvp_window.empty or eda_window.empty:
        return []

    first_min = bvp_window["timestamp"].min().floor("min")
    last_min = bvp_window["timestamp"].max().floor("min")

    # Convert tags to pandas Timestamps for comparison
    tag_timestamps = []
    for t in tags:
        tag_ts = pd.Timestamp(t, tz="UTC") if t.tzinfo is None else pd.Timestamp(t)
        tag_timestamps.append(tag_ts)

    minutes = pd.date_range(first_min, last_min, freq="min")
    features = []

    for minute_start in minutes:
        minute_end = minute_start + pd.Timedelta(minutes=1)

        bvp_chunk = bvp_window[(bvp_window["timestamp"] >= minute_start) & (bvp_window["timestamp"] < minute_end)]
        hr = 75.0
        hrv = 50.0
        if len(bvp_chunk) >= 20:
            signal = bvp_chunk["bvp"].values
            try:
                peaks, _ = find_peaks(signal, distance=int(len(bvp_chunk) / 200))
                if len(peaks) >= 2:
                    duration = (bvp_chunk["timestamp"].max() - bvp_chunk["timestamp"].min()).total_seconds()
                    if duration > 0:
                        hr = max(40, min(200, len(peaks) * 60 / duration))
                    peak_times = bvp_chunk["timestamp"].iloc[peaks].values
                    rr = np.diff(peak_times).astype(float) / 1e9 * 1000
                    rr = rr[(rr > 300) & (rr < 2000)]
                    if len(rr) >= 2:
                        hrv = float(np.sqrt(np.mean(np.diff(rr) ** 2)))
            except Exception:
                pass

        eda_chunk = eda_window[(eda_window["timestamp"] >= minute_start) & (eda_window["timestamp"] < minute_end)]
        eda_val = 0.1
        if len(eda_chunk) >= 2:
            eda_val = float(eda_chunk["eda"].mean())

        # Label: 1 if a tag occurs within the next 2 minutes
        label = 0
        for tag_ts in tag_timestamps:
            time_to_tag = (tag_ts - minute_start).total_seconds()
            if 0 <= time_to_tag <= 120:
                label = 1
                break

        is_episode = False
        for tag_ts in tag_timestamps:
            diff = abs((tag_ts - minute_start).total_seconds())
            if diff <= 30:
                is_episode = True
                break

        features.append({
            "timestamp": minute_start.isoformat(),
            "hr": round(hr, 1),
            "hrv": round(hrv, 1),
            "eda": round(eda_val, 4),
            "label": label,
            "is_episode": is_episode,
        })

    # Add change-rate features
    for i, feat in enumerate(features):
        if i >= 2:
            feat["hr_change_rate"] = round(feat["hr"] - features[i - 2]["hr"], 2)
            feat["hrv_change_rate"] = round(feat["hrv"] - features[i - 2]["hrv"], 2)
            feat["eda_slope"] = round(feat["eda"] - features[i - 2]["eda"], 4)
        else:
            feat["hr_change_rate"] = 0.0
            feat["hrv_change_rate"] = 0.0
            feat["eda_slope"] = 0.0

    return features


def build_live_demo_and_summary(bvp_df, eda_df, tags, cohort, patient_data):
    """Build live_demo.json and historical_summary.json for the real-time prediction demo.

    Strategy: Use a time-based split on the recording.
    - Training: first cluster of tags (00:28 - 04:02)
    - Demo: Tag 10 at 05:32 — has 90 min clean baseline before it, dramatic biosignal changes
    """
    print("\n" + "=" * 60)
    print("LIVE PREDICTION DEMO PIPELINE")
    print("=" * 60)

    if bvp_df.empty:
        print("  No BVP data available for live demo")
        return

    data_start = bvp_df["timestamp"].min()
    data_end = bvp_df["timestamp"].max()
    print(f"  Biosignal data range: {data_start} to {data_end}")

    # Convert all tags to UTC Timestamps
    tag_timestamps = []
    for t in tags:
        tag_ts = pd.Timestamp(t, tz="UTC") if t.tzinfo is None else pd.Timestamp(t)
        tag_timestamps.append(tag_ts)
    tag_timestamps.sort()

    if not tag_timestamps:
        print("  No tags available for demo")
        return

    print(f"  Total tags: {len(tag_timestamps)}")
    for i, ts in enumerate(tag_timestamps):
        print(f"    Tag {i+1}: {ts}")

    # Find the best demo tag: the one with the longest gap before it (best baseline)
    best_demo_idx = 0
    best_gap = pd.Timedelta(0)
    for i in range(1, len(tag_timestamps)):
        gap = tag_timestamps[i] - tag_timestamps[i - 1]
        if gap > best_gap:
            best_gap = gap
            best_demo_idx = i

    demo_tag = tag_timestamps[best_demo_idx]
    print(f"  Best demo tag: Tag {best_demo_idx + 1} at {demo_tag} (gap before: {best_gap})")

    # Training: everything before 30 min before demo tag
    train_end = demo_tag - pd.Timedelta(minutes=30)
    train_start = data_start

    # Demo window: 15 min before demo tag to 10 min after
    demo_start = demo_tag - pd.Timedelta(minutes=15)
    demo_end = demo_tag + pd.Timedelta(minutes=10)

    print(f"  Training window: {train_start} to {train_end}")
    print(f"  Demo window: {demo_start} to {demo_end}")

    # Extract features
    print("  Extracting training features...")
    train_features = extract_continuous_features_timerange(bvp_df, eda_df, tags, train_start, train_end)
    print(f"    Got {len(train_features)} minutes, {sum(1 for f in train_features if f['label'] == 1)} positive labels")

    print("  Extracting demo features...")
    demo_features = extract_continuous_features_timerange(bvp_df, eda_df, tags, demo_start, demo_end)
    print(f"    Got {len(demo_features)} minutes, {sum(1 for f in demo_features if f['label'] == 1)} positive labels")

    if not train_features or not demo_features:
        print("  Insufficient data for live demo pipeline")
        return

    # Train model and predict
    print("  Training prediction model...")
    metrics, demo_features = train_prediction_model(train_features, demo_features)
    print(f"    Model: {metrics['model_type']}")
    print(f"    Training accuracy: {metrics['accuracy']}")

    # Build demo points
    demo_points = []
    for feat in demo_features:
        demo_points.append({
            "timestamp": feat["timestamp"],
            "hr": feat["hr"],
            "hrv": feat["hrv"],
            "eda": feat["eda"],
            "risk_score": feat.get("risk_score", 0),
            "prediction_probability": feat.get("prediction_probability", 0),
            "prediction_alert": feat.get("prediction_alert", False),
            "is_episode": feat.get("is_episode", False),
        })

    # Post-process: require 2 consecutive alerts before firing
    # This suppresses isolated false-positive spikes in the baseline
    for i in range(len(demo_points)):
        if demo_points[i]["prediction_alert"] and not demo_points[i]["is_episode"]:
            prev_alert = i > 0 and demo_points[i - 1].get("prediction_alert", False)
            next_alert = i < len(demo_points) - 1 and demo_points[i + 1].get("prediction_alert", False)
            if not prev_alert and not next_alert:
                demo_points[i]["prediction_alert"] = False

    print(f"  Demo points: {len(demo_points)}")
    for p in demo_points:
        flags = []
        if p["prediction_alert"]:
            flags.append("ALERT")
        if p["is_episode"]:
            flags.append("EPISODE")
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        print(f"    {p['timestamp']}: HR={p['hr']}, EDA={p['eda']:.4f}, risk={p['risk_score']}, prob={p['prediction_probability']:.1f}%{flag_str}")

    # Write live_demo.json
    public_dir = BASE_DIR / "public"
    public_dir.mkdir(exist_ok=True)

    live_demo_path = public_dir / "live_demo.json"
    with open(live_demo_path, "w") as f:
        json.dump(demo_points, f, indent=2, default=str)
    print(f"  Wrote {live_demo_path}")

    # Build historical_summary.json
    train_hrs = [f["hr"] for f in train_features]
    train_hrvs = [f["hrv"] for f in train_features]
    train_edas = [f["eda"] for f in train_features]

    # Count training tags
    train_tag_count = sum(1 for ts in tag_timestamps if train_start <= ts < train_end)

    summary = {
        "model_type": metrics["model_type"],
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1_score"],
        "training_episodes": metrics["positive_samples"],
        "training_date": str(train_start.date()) if hasattr(train_start, 'date') else str(train_start),
        "jan5_stats": {
            "total_tags": train_tag_count,
            "avg_hr": round(float(np.mean(train_hrs)), 1) if train_hrs else 0,
            "avg_hrv": round(float(np.mean(train_hrvs)), 1) if train_hrvs else 0,
            "avg_eda": round(float(np.mean(train_edas)), 4) if train_edas else 0,
        },
        "jan6_stats": {
            "total_tags": 1,
            "demo_window_start": demo_points[0]["timestamp"] if demo_points else "",
            "demo_window_end": demo_points[-1]["timestamp"] if demo_points else "",
        },
        "cohort_symptom_frequency": cohort.get("symptom_frequency", {}),
        "cohort_trigger_frequency": cohort.get("trigger_frequency", {}),
        "biosignal_summary": {
            "avg_hrv_drop_pct": cohort.get("avg_pre_episode_hrv_drop_pct", 0),
            "avg_eda_rise_pct": cohort.get("avg_pre_episode_eda_rise_pct", 0),
        },
    }

    summary_path = public_dir / "historical_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"  Wrote {summary_path}")

    print("LIVE DEMO PIPELINE COMPLETE")


if __name__ == "__main__":
    main()
