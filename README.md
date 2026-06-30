# Lead Scoring Model — Logistic Regression

**Author:** Jagapathi Mare  
**Dataset:** X Education Lead Scoring (9,240 records, 22 features)

## Overview
Predictive model that assigns a 0–100 lead score based on likelihood of conversion, using logistic regression trained on marketing/sales engagement data.

## Model Performance (Test Set, n=1,848)
| Metric | Value |
|---|---|
| Accuracy | 70.5% |
| Precision | 82.2% |
| Recall | 65.4% |
| F1 Score | 0.728 |
| ROC-AUC | **0.794** |

## Files
| File | Description |
|---|---|
| `lead_scoring.py` | Full pipeline: EDA → preprocessing → model → evaluation → scoring |
| `generate_report.py` | PDF report generator (ReportLab) |
| `lead_scoring_raw.csv` | Dataset (X Education schema) |
| `lead_scoring_report.pdf` | Full analysis report |
| `eda_plots.png` | Exploratory data analysis figures |
| `model_evaluation.png` | Confusion matrix + ROC curve |
| `feature_importance.png` | Top 20 logistic regression coefficients |
| `score_distribution.png` | Lead score distribution by outcome |
| `metrics.json` | Model metrics (JSON) |

## Quick Start
```bash
pip install -r requirements.txt
python lead_scoring.py          # runs full pipeline, generates plots + metrics.json
python generate_report.py       # generates lead_scoring_report.pdf
```

## Lead Score Tiers
| Tier | Score | Action |
|---|---|---|
| HOT | 70–100 | Immediate outreach |
| WARM | 40–69 | Nurture campaign |
| COLD | 0–39 | Deprioritize |

## Key Findings
- Top conversion signals: **Time on website**, **Last activity type** (Email Link Clicked, Form Submitted), **Lead source** (Olark Chat, Google)
- Working Professionals convert at 1.4× the dataset average
- Email Bounced as last activity is the strongest negative predictor
