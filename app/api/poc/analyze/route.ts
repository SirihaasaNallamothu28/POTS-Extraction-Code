import { NextRequest, NextResponse } from 'next/server'
import fs from 'fs'
import path from 'path'
import { execSync } from 'child_process'

const summaryPath = path.join(process.cwd(), 'public', 'historical_summary.json')
const featuresPath = path.join(process.cwd(), 'data', 'features.json')
const modelMetaPath = path.join(process.cwd(), 'data', 'model', 'model_meta.json')
const modelPath = path.join(process.cwd(), 'data', 'model', 'ensemble.joblib')

interface DataPoint {
  timestamp: string
  hr: number
  hrv: number
  eda: number
}

interface SymptomEntry {
  time: string
  description: string
  severity: number
}

/**
 * Run prediction using the trained sklearn model via a Python subprocess.
 * Falls back to threshold-based if the model isn't available.
 */
function predictWithModel(timeseries: DataPoint[]): Array<{ timestamp: string; hr: number; hrv: number; eda: number; risk_score: number; alert: boolean; model_probability: number }> {
  // Build feature matrix
  const features = timeseries.map((point, i) => {
    const hr = point.hr
    const hrv = point.hrv >= 0 ? point.hrv : 45
    const eda = point.eda >= 0 ? point.eda : 0.3
    let hr_change_rate = 0, hrv_change_rate = 0, eda_slope = 0
    if (i >= 2) {
      const prev = timeseries[i - 2]
      hr_change_rate = hr - prev.hr
      hrv_change_rate = hrv - (prev.hrv >= 0 ? prev.hrv : 45)
      eda_slope = eda - (prev.eda >= 0 ? prev.eda : 0.3)
    }
    return { timestamp: point.timestamp, hr, hrv, eda, hr_change_rate, hrv_change_rate, eda_slope }
  })

  // Try running the model via Python
  let modelPredictions: number[] | null = null
  if (fs.existsSync(modelPath)) {
    try {
      const featureMatrix = features.map(f => [f.hr, f.hrv, f.eda, f.hr_change_rate, f.hrv_change_rate, f.eda_slope])
      const pythonScript = `
import sys, json, joblib, numpy as np
model_data = joblib.load("${modelPath.replace(/\\/g, '/')}")
rf, gbm, lr, scaler = model_data["rf"], model_data["gbm"], model_data["lr"], model_data["scaler"]
X = np.array(json.loads(sys.stdin.read()))
X_scaled = scaler.transform(X)
rf_prob = rf.predict_proba(X)[:, 1] if len(rf.classes_) > 1 else np.zeros(len(X))
gbm_prob = gbm.predict_proba(X)[:, 1] if len(gbm.classes_) > 1 else np.zeros(len(X))
lr_prob = lr.predict_proba(X_scaled)[:, 1] if len(lr.classes_) > 1 else np.zeros(len(X))
ensemble = 0.4 * rf_prob + 0.4 * gbm_prob + 0.2 * lr_prob
print(json.dumps([round(float(p), 4) for p in ensemble]))
`
      const result = execSync(`python3 -c '${pythonScript.replace(/'/g, "'\\''")}'`, {
        input: JSON.stringify(featureMatrix),
        encoding: 'utf-8',
        timeout: 30000,
      })
      modelPredictions = JSON.parse(result.trim())
    } catch (e) {
      console.error('Model prediction failed, falling back to threshold-based:', e)
    }
  }

  // Build predictions
  return features.map((f, i) => {
    let risk_score: number
    let model_probability: number

    if (modelPredictions) {
      // Real model prediction
      model_probability = modelPredictions[i]
      risk_score = Math.round(Math.min(100, model_probability * 100) * 10) / 10
    } else {
      // Threshold fallback
      model_probability = -1
      const cohortThresholds = { hr_alert: 110, hrv_alert: 30, eda_alert: 0.5 }
      const hrvRisk = Math.max(0, (cohortThresholds.hrv_alert - f.hrv) / 20) * 40
      const hrRisk = Math.max(0, (f.hr - cohortThresholds.hr_alert) / 20) * 35
      const edaRisk = Math.max(0, (f.eda - cohortThresholds.eda_alert) / 0.5) * 25
      risk_score = Math.round(Math.min(100, hrvRisk + hrRisk + edaRisk) * 10) / 10
    }

    return {
      timestamp: f.timestamp,
      hr: f.hr,
      hrv: f.hrv,
      eda: f.eda,
      risk_score,
      alert: risk_score > 30,
      model_probability: Math.round(model_probability * 10000) / 10000,
    }
  })
}


export async function POST(req: NextRequest) {
  const body = await req.json()
  const { timeseries, symptomJournal, deviceName } = body as {
    timeseries: DataPoint[]
    symptomJournal: SymptomEntry[]
    deviceName: string
  }

  // Load general model metadata
  const summary = JSON.parse(fs.readFileSync(summaryPath, 'utf-8'))
  const features = JSON.parse(fs.readFileSync(featuresPath, 'utf-8'))

  // Check if trained model exists
  const hasTrainedModel = fs.existsSync(modelMetaPath)
  const modelMeta = hasTrainedModel ? JSON.parse(fs.readFileSync(modelMetaPath, 'utf-8')) : null

  // Compute cohort thresholds (for display)
  const patients = Object.values(features.patients) as Array<{ thresholds: { hrv_alert: number; hr_alert: number; eda_alert: number } }>
  const cohortThresholds = {
    hrv_alert: patients.reduce((s, p) => s + p.thresholds.hrv_alert, 0) / patients.length,
    hr_alert: patients.reduce((s, p) => s + p.thresholds.hr_alert, 0) / patients.length,
    eda_alert: patients.reduce((s, p) => s + p.thresholds.eda_alert, 0) / patients.length,
  }

  // Compute user baselines
  const hrs = timeseries.map(p => p.hr)
  const hrvs = timeseries.filter(p => p.hrv >= 0).map(p => p.hrv)
  const edas = timeseries.filter(p => p.eda >= 0).map(p => p.eda)

  const mean = (arr: number[]) => arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0
  const std = (arr: number[]) => {
    if (!arr.length) return 0
    const m = mean(arr)
    return Math.sqrt(arr.reduce((s, v) => s + (v - m) ** 2, 0) / arr.length)
  }

  const baselines = {
    hr_mean: mean(hrs), hr_std: std(hrs),
    hrv_mean: hrvs.length ? mean(hrvs) : -1,
    hrv_std: hrvs.length ? std(hrvs) : -1,
    eda_mean: edas.length ? mean(edas) : -1,
    eda_std: edas.length ? std(edas) : -1,
  }

  // Personalization blend
  const dataHours = timeseries.length / 60
  const personalWeight = Math.min(0.8, dataHours / 48)
  const generalWeight = 1 - personalWeight

  const thresholds = {
    hr_alert: generalWeight * cohortThresholds.hr_alert + personalWeight * (baselines.hr_mean + 1.5 * baselines.hr_std),
    hrv_alert: baselines.hrv_mean >= 0
      ? generalWeight * cohortThresholds.hrv_alert + personalWeight * (baselines.hrv_mean - 1.5 * baselines.hrv_std)
      : cohortThresholds.hrv_alert,
    eda_alert: baselines.eda_mean >= 0
      ? generalWeight * cohortThresholds.eda_alert + personalWeight * (baselines.eda_mean + 1.5 * baselines.eda_std)
      : cohortThresholds.eda_alert,
  }

  // Run predictions (uses trained model if available)
  const predictions = predictWithModel(timeseries)

  // Detect episodes
  const episodes: Array<{ alert_time: string; risk_score: number; model_probability: number }> = []
  let inEpisode = false
  for (const pred of predictions) {
    if (pred.alert && !inEpisode) {
      inEpisode = true
      episodes.push({ alert_time: pred.timestamp, risk_score: pred.risk_score, model_probability: pred.model_probability })
    } else if (!pred.alert) {
      inEpisode = false
    }
  }

  return NextResponse.json({
    model: {
      name: modelMeta?.model_type || 'POTS-General-v1',
      version: modelMeta?.version || 0,
      cohort_size: Object.keys(features.patients).length,
      total_episodes: Object.values(features.patients).reduce((s: number, p: any) => s + p.episode_count, 0),
      recall: modelMeta?.metrics?.recall ?? summary.recall,
      accuracy: modelMeta?.metrics?.accuracy ?? summary.accuracy,
      precision: modelMeta?.metrics?.precision ?? summary.precision,
      f1_score: modelMeta?.metrics?.f1_score ?? summary.f1_score,
      training_samples: modelMeta?.training_samples || 0,
      positive_samples: modelMeta?.positive_samples || 0,
      feature_importance: modelMeta?.feature_importance || null,
      data_sources: modelMeta?.data_sources || {},
      training_date: modelMeta?.training_date || summary.training_date,
      uses_trained_model: hasTrainedModel && fs.existsSync(modelPath),
    },
    personalization: {
      data_hours: Math.round(dataHours * 10) / 10,
      personal_weight: Math.round(personalWeight * 100),
      general_weight: Math.round(generalWeight * 100),
      status: dataHours < 24 ? 'initial' : 'calibrated',
    },
    baselines: Object.fromEntries(Object.entries(baselines).map(([k, v]) => [k, Math.round((v as number) * 100) / 100])),
    thresholds: Object.fromEntries(Object.entries(thresholds).map(([k, v]) => [k, Math.round(v * 10) / 10])),
    predictions,
    episodes_detected: episodes,
    summary: {
      total_minutes: predictions.length,
      minutes_alert: predictions.filter(p => p.alert).length,
      max_risk: Math.max(...predictions.map(p => p.risk_score)),
    },
    cohort: {
      symptom_frequency: summary.cohort_symptom_frequency,
      trigger_frequency: summary.cohort_trigger_frequency,
      biosignal_summary: summary.biosignal_summary,
    },
  })
}
