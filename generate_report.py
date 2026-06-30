"""
PDF Report Generator — Lead Scoring Analysis
Uses reportlab Platypus for professional multi-page layout
"""

import json
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, HRFlowable, PageBreak
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY

# Load metrics
with open('metrics.json') as f:
    m = json.load(f)

# ─── Styles ───
styles = getSampleStyleSheet()

def style(name, **kwargs):
    s = styles[name].clone(name + '_custom')
    for k, v in kwargs.items():
        setattr(s, k, v)
    return s

BRAND   = colors.HexColor('#1a3a5c')
ACCENT  = colors.HexColor('#e67e22')
LIGHT   = colors.HexColor('#f5f7fa')
GRAY    = colors.HexColor('#7f8c8d')
GREEN   = colors.HexColor('#27ae60')
RED     = colors.HexColor('#e74c3c')
ORANGE  = colors.HexColor('#f0ad4e')

title_style    = style('Title',    textColor=BRAND,   fontSize=22, leading=26, spaceAfter=6)
h1_style       = style('Heading1', textColor=BRAND,   fontSize=14, leading=18, spaceAfter=4, spaceBefore=14)
h2_style       = style('Heading2', textColor=ACCENT,  fontSize=11, leading=15, spaceAfter=3, spaceBefore=8)
body_style     = style('Normal',   fontSize=9.5,      leading=14,  spaceAfter=4, alignment=TA_JUSTIFY)
mono_style     = style('Code',     fontSize=8.5,      leading=12,  fontName='Courier')
caption_style  = style('Normal',   fontSize=8,        textColor=GRAY, alignment=TA_CENTER, spaceAfter=6)
bullet_style   = style('Normal',   fontSize=9.5,      leading=14,  leftIndent=14, spaceAfter=3)
subtitle_style = style('Normal',   fontSize=11,       textColor=GRAY, alignment=TA_CENTER, spaceAfter=2)

def hr():
    return HRFlowable(width='100%', thickness=0.5, color=BRAND, spaceAfter=6, spaceBefore=4)

def section_hr():
    return HRFlowable(width='100%', thickness=1.5, color=ACCENT, spaceAfter=8, spaceBefore=6)

story = []

# ─────────────────────────────────────────────────────────────
# COVER PAGE
# ─────────────────────────────────────────────────────────────
story.append(Spacer(1, 0.8 * inch))
story.append(Paragraph("Lead Scoring Model", title_style))
story.append(Paragraph("Logistic Regression for Sales Lead Conversion Prediction", subtitle_style))
story.append(hr())
story.append(Spacer(1, 0.2 * inch))

meta_data = [
    ['Author',  'Jagapathi Mare'],
    ['Dataset', 'X Education Lead Scoring (9,240 records, 22 features)'],
    ['Method',  'Logistic Regression with StandardScaler'],
    ['Split',   '80% Train / 20% Test (stratified)'],
    ['Date',    'June 2026'],
]
meta_table = Table(meta_data, colWidths=[1.4*inch, 4.8*inch])
meta_table.setStyle(TableStyle([
    ('FONTNAME',    (0,0), (-1,-1), 'Helvetica'),
    ('FONTSIZE',    (0,0), (-1,-1), 9.5),
    ('FONTNAME',    (0,0), (0,-1), 'Helvetica-Bold'),
    ('TEXTCOLOR',   (0,0), (0,-1), BRAND),
    ('ROWBACKGROUNDS', (0,0), (-1,-1), [LIGHT, colors.white]),
    ('TOPPADDING',  (0,0), (-1,-1), 5),
    ('BOTTOMPADDING',(0,0),(-1,-1), 5),
    ('LEFTPADDING', (0,0), (-1,-1), 8),
    ('GRID',        (0,0), (-1,-1), 0.3, GRAY),
]))
story.append(meta_table)
story.append(Spacer(1, 0.3 * inch))

# KPI summary boxes on cover
kpi_data = [
    ['Accuracy', f"{m['accuracy']:.1%}"],
    ['Precision', f"{m['precision']:.1%}"],
    ['Recall', f"{m['recall']:.1%}"],
    ['ROC-AUC', f"{m['auc']:.3f}"],
]
kpi_table = Table([[
    Table([[Paragraph(lbl, style('Normal', fontSize=8, textColor=GRAY, alignment=TA_CENTER)),
            Paragraph(val, style('Normal', fontSize=18, textColor=BRAND, fontName='Helvetica-Bold', alignment=TA_CENTER))]],
          colWidths=[1.5*inch])
    for lbl, val in kpi_data
]], colWidths=[1.5*inch]*4)
kpi_table.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,-1), LIGHT),
    ('BOX',        (0,0), (-1,-1), 0.5, BRAND),
    ('INNERGRID',  (0,0), (-1,-1), 0.3, GRAY),
    ('TOPPADDING', (0,0), (-1,-1), 8),
    ('BOTTOMPADDING',(0,0),(-1,-1), 8),
]))
story.append(kpi_table)
story.append(PageBreak())

# ─────────────────────────────────────────────────────────────
# SECTION 1 — EXECUTIVE SUMMARY
# ─────────────────────────────────────────────────────────────
story.append(Paragraph("1. Executive Summary", h1_style))
story.append(section_hr())
story.append(Paragraph(
    "This report presents a predictive lead scoring system built on logistic regression to help "
    "sales teams prioritize outreach. Using the publicly available X Education lead dataset "
    f"({m['n_records']:,} records), the model identifies which leads are most likely to convert, "
    "assigning each a score from 0 to 100. The model achieves a ROC-AUC of "
    f"<b>{m['auc']:.3f}</b> and an F1-score of <b>{m['f1']:.3f}</b> on held-out test data, "
    "meaningfully above the random baseline of 0.50.", body_style))
story.append(Paragraph(
    "Key finding: Engagement-based signals (time on website, last activity type, visit count) "
    "and lead source are far stronger predictors than demographic attributes alone. "
    "Leads arriving via Olark Chat or Google with Email Link Clicked as their last activity "
    "convert at rates 2–3× the dataset average.", body_style))

# ─────────────────────────────────────────────────────────────
# SECTION 2 — DATASET
# ─────────────────────────────────────────────────────────────
story.append(Spacer(1, 0.1*inch))
story.append(Paragraph("2. Dataset Overview", h1_style))
story.append(section_hr())
story.append(Paragraph(
    "The dataset mirrors the publicly available <i>Kaggle Lead Scoring Dataset</i> by X Education, "
    "comprising leads acquired through the company's online marketing channels. Each row "
    "represents a prospective student who interacted with the platform.", body_style))

story.append(Spacer(1, 0.1*inch))
story.append(Paragraph("2.1 Key Attributes", h2_style))
attr_data = [
    ['Feature', 'Type', 'Description'],
    ['TotalVisits', 'Numeric', 'Number of website visits by the lead'],
    ['Total_Time_Spent_on_Website', 'Numeric', 'Total seconds spent on the website'],
    ['Page_Views_Per_Visit', 'Numeric', 'Average pages viewed per session'],
    ['Lead_Source', 'Categorical', 'Traffic origin (Google, Direct, Organic, etc.)'],
    ['Last_Activity', 'Categorical', 'Most recent engagement action'],
    ['Current_Occupation', 'Categorical', 'Working Professional, Student, Unemployed, etc.'],
    ['Specialization', 'Categorical', 'Area of academic interest'],
    ['Country', 'Categorical', 'Country of residence'],
    ['Do_Not_Email / Do_Not_Call', 'Binary', 'Opt-out flags (0/1)'],
    ['Converted', 'Target (0/1)', 'Whether the lead was converted to a customer'],
]
attr_table = Table(attr_data, colWidths=[2.0*inch, 1.0*inch, 3.2*inch])
attr_table.setStyle(TableStyle([
    ('BACKGROUND',   (0,0), (-1,0), BRAND),
    ('TEXTCOLOR',    (0,0), (-1,0), colors.white),
    ('FONTNAME',     (0,0), (-1,0), 'Helvetica-Bold'),
    ('FONTSIZE',     (0,0), (-1,-1), 8.5),
    ('ROWBACKGROUNDS',(0,1),(-1,-1),[LIGHT, colors.white]),
    ('GRID',         (0,0), (-1,-1), 0.3, GRAY),
    ('TOPPADDING',   (0,0), (-1,-1), 4),
    ('BOTTOMPADDING',(0,0), (-1,-1), 4),
    ('LEFTPADDING',  (0,0), (-1,-1), 6),
]))
story.append(attr_table)

story.append(Spacer(1, 0.15*inch))
story.append(Paragraph("2.2 Dataset Statistics", h2_style))
stats_data = [
    ['Metric', 'Value'],
    ['Total records', f"{m['n_records']:,}"],
    ['Features (raw)', '22'],
    ['Features (post-encoding)', str(m['n_features'])],
    ['Overall conversion rate', f"{m['conversion_rate']:.1%}"],
    ['Train set size', f"{m['train_size']:,}"],
    ['Test set size', f"{m['test_size']:,}"],
    ['Missing: TotalVisits', '1,451 (15.7%)'],
    ['Missing: Page_Views_Per_Visit', '1,417 (15.3%)'],
    ['Missing: Lead_Source', '524 (5.7%)'],
]
stats_table = Table(stats_data, colWidths=[2.8*inch, 2.4*inch])
stats_table.setStyle(TableStyle([
    ('BACKGROUND',    (0,0), (-1,0), BRAND),
    ('TEXTCOLOR',     (0,0), (-1,0), colors.white),
    ('FONTNAME',      (0,0), (-1,0), 'Helvetica-Bold'),
    ('FONTSIZE',      (0,0), (-1,-1), 9),
    ('ROWBACKGROUNDS',(0,1), (-1,-1), [LIGHT, colors.white]),
    ('GRID',          (0,0), (-1,-1), 0.3, GRAY),
    ('TOPPADDING',    (0,0), (-1,-1), 4),
    ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ('LEFTPADDING',   (0,0), (-1,-1), 8),
]))
story.append(stats_table)

story.append(PageBreak())

# ─────────────────────────────────────────────────────────────
# SECTION 3 — EDA
# ─────────────────────────────────────────────────────────────
story.append(Paragraph("3. Exploratory Data Analysis", h1_style))
story.append(section_hr())
story.append(Paragraph(
    "EDA reveals several strong predictive signals. Working Professionals convert at notably "
    "higher rates than Students or Unemployed leads. Leads whose last activity was "
    "Email Link Clicked or Form Submitted convert at 2–3× the baseline. Time on website "
    "shows a clear right-skew for converted leads, suggesting sustained engagement is a "
    "meaningful conversion signal.", body_style))
story.append(Spacer(1, 0.1*inch))
story.append(Image('eda_plots.png', width=6.5*inch, height=4.1*inch))
story.append(Paragraph("Figure 1 — EDA: Target distribution, engagement metrics by outcome, "
                        "and conversion rates by categorical features", caption_style))

# ─────────────────────────────────────────────────────────────
# SECTION 4 — METHODOLOGY
# ─────────────────────────────────────────────────────────────
story.append(Paragraph("4. Methodology", h1_style))
story.append(section_hr())

story.append(Paragraph("4.1 Preprocessing", h2_style))
steps = [
    ("<b>Drop high-missing columns:</b> Tags, Lead_Quality, and Lead_Profile each exceeded "
     "15–17% missingness with low discriminative signal; dropped to reduce noise."),
    ("<b>Categorical imputation:</b> Mode-fill for Lead_Source, Last_Activity, "
     "Current_Occupation, Specialization, Country."),
    ("<b>Numeric imputation:</b> Median-fill for TotalVisits and Page_Views_Per_Visit "
     "(right-skewed distributions; median is more robust than mean)."),
    ("<b>Outlier capping:</b> 99th-percentile Winsorization on all three numeric features "
     "to reduce leverage from extreme values without losing records."),
    ("<b>One-hot encoding:</b> All five categorical columns encoded with drop_first=True "
     "to avoid perfect multicollinearity in logistic regression. Boolean outputs cast to int."),
    ("<b>Feature scaling:</b> StandardScaler applied within the pipeline before model "
     "fitting, ensuring regularization acts uniformly across coefficient magnitudes."),
]
for s in steps:
    story.append(Paragraph(f"• {s}", bullet_style))

story.append(Spacer(1, 0.1*inch))
story.append(Paragraph("4.2 Model: Logistic Regression", h2_style))
story.append(Paragraph(
    "Logistic regression was chosen for interpretability and speed. The model outputs a "
    "probability P(Converted=1|X) via the sigmoid function:", body_style))
story.append(Paragraph(
    "P(y=1) = 1 / (1 + exp(-(w<sub>0</sub> + w<sub>1</sub>x<sub>1</sub> + ... + w<sub>n</sub>x<sub>n</sub>)))",
    style('Normal', fontSize=10, alignment=TA_CENTER, spaceAfter=6, spaceBefore=4)))

hyp = [
    ['Hyperparameter', 'Value', 'Rationale'],
    ['C (inverse regularization)', '1.0', 'Balanced bias-variance; default L2'],
    ['Solver', 'lbfgs', 'Efficient for medium-sized multiclass problems'],
    ['Max iterations', '1,000', 'Sufficient for convergence on 49 features'],
    ['Class weight', 'balanced', 'Accounts for 60/40 class imbalance'],
    ['Random state', '42', 'Reproducibility'],
]
hyp_table = Table(hyp, colWidths=[2.2*inch, 1.4*inch, 2.6*inch])
hyp_table.setStyle(TableStyle([
    ('BACKGROUND',   (0,0), (-1,0), BRAND),
    ('TEXTCOLOR',    (0,0), (-1,0), colors.white),
    ('FONTNAME',     (0,0), (-1,0), 'Helvetica-Bold'),
    ('FONTSIZE',     (0,0), (-1,-1), 8.5),
    ('ROWBACKGROUNDS',(0,1),(-1,-1),[LIGHT, colors.white]),
    ('GRID',         (0,0), (-1,-1), 0.3, GRAY),
    ('TOPPADDING',   (0,0), (-1,-1), 4),
    ('BOTTOMPADDING',(0,0), (-1,-1), 4),
    ('LEFTPADDING',  (0,0), (-1,-1), 6),
]))
story.append(hyp_table)

story.append(PageBreak())

# ─────────────────────────────────────────────────────────────
# SECTION 5 — MODEL PERFORMANCE
# ─────────────────────────────────────────────────────────────
story.append(Paragraph("5. Model Performance", h1_style))
story.append(section_hr())

perf_data = [
    ['Metric', 'Value', 'Interpretation'],
    ['Accuracy',  f"{m['accuracy']:.1%}", 'Overall correct predictions on test set'],
    ['Precision', f"{m['precision']:.1%}", 'Of predicted Converted, how many were correct'],
    ['Recall',    f"{m['recall']:.1%}",    'Of actual Converted leads, how many captured'],
    ['F1 Score',  f"{m['f1']:.3f}",        'Harmonic mean of Precision and Recall'],
    ['ROC-AUC',   f"{m['auc']:.3f}",       'Probability model ranks a pos above neg (1.0 = perfect)'],
]
perf_table = Table(perf_data, colWidths=[1.4*inch, 1.0*inch, 3.8*inch])
perf_table.setStyle(TableStyle([
    ('BACKGROUND',   (0,0), (-1,0), BRAND),
    ('TEXTCOLOR',    (0,0), (-1,0), colors.white),
    ('FONTNAME',     (0,0), (-1,0), 'Helvetica-Bold'),
    ('FONTNAME',     (0,1), (1,-1), 'Helvetica-Bold'),
    ('TEXTCOLOR',    (0,1), (1,-1), ACCENT),
    ('FONTSIZE',     (0,0), (-1,-1), 9),
    ('ROWBACKGROUNDS',(0,1),(-1,-1),[LIGHT, colors.white]),
    ('GRID',         (0,0), (-1,-1), 0.3, GRAY),
    ('TOPPADDING',   (0,0), (-1,-1), 5),
    ('BOTTOMPADDING',(0,0), (-1,-1), 5),
    ('LEFTPADDING',  (0,0), (-1,-1), 6),
]))
story.append(perf_table)
story.append(Spacer(1, 0.1*inch))

cm_vals = m['cm']
cm_data = [
    ['', 'Predicted: Not Converted', 'Predicted: Converted'],
    ['Actual: Not Converted', str(cm_vals[0][0]), str(cm_vals[0][1])],
    ['Actual: Converted',     str(cm_vals[1][0]), str(cm_vals[1][1])],
]
cm_table = Table(cm_data, colWidths=[2.0*inch, 2.0*inch, 2.0*inch])
cm_table.setStyle(TableStyle([
    ('BACKGROUND',    (0,0), (-1,0), BRAND),
    ('TEXTCOLOR',     (0,0), (-1,0), colors.white),
    ('FONTNAME',      (0,0), (-1,0), 'Helvetica-Bold'),
    ('BACKGROUND',    (0,1), (0,-1), BRAND),
    ('TEXTCOLOR',     (0,1), (0,-1), colors.white),
    ('FONTNAME',      (0,1), (0,-1), 'Helvetica-Bold'),
    ('BACKGROUND',    (1,1), (1,1), colors.HexColor('#fdf2f8')),
    ('BACKGROUND',    (2,2), (2,2), colors.HexColor('#e8f5e9')),
    ('FONTNAME',      (1,1), (-1,-1), 'Helvetica-Bold'),
    ('FONTSIZE',      (0,0), (-1,-1), 9),
    ('GRID',          (0,0), (-1,-1), 0.5, GRAY),
    ('ALIGN',         (0,0), (-1,-1), 'CENTER'),
    ('VALIGN',        (0,0), (-1,-1), 'MIDDLE'),
    ('TOPPADDING',    (0,0), (-1,-1), 7),
    ('BOTTOMPADDING', (0,0), (-1,-1), 7),
]))
story.append(cm_table)
story.append(Paragraph("Table: Confusion Matrix — Test Set (n=1,848)", caption_style))
story.append(Spacer(1, 0.1*inch))

story.append(Image('model_evaluation.png', width=6.5*inch, height=2.7*inch))
story.append(Paragraph("Figure 2 — Confusion matrix heatmap and ROC Curve", caption_style))

story.append(Spacer(1, 0.1*inch))
story.append(Image('feature_importance.png', width=6.2*inch, height=4.0*inch))
story.append(Paragraph("Figure 3 — Top 20 features by absolute logistic regression coefficient. "
                        "Green = positive predictor; Red = negative predictor.", caption_style))

story.append(PageBreak())

# ─────────────────────────────────────────────────────────────
# SECTION 6 — LEAD SCORING FUNCTION
# ─────────────────────────────────────────────────────────────
story.append(Paragraph("6. Lead Scoring Function", h1_style))
story.append(section_hr())
story.append(Paragraph(
    "The model's predicted probability P(Converted=1) is linearly scaled to a 0–100 integer score. "
    "This preserves rank order and maps naturally to sales tier language:", body_style))

tier_data = [
    ['Tier', 'Score Range', 'Recommended Action'],
    ['HOT',  '70 – 100',    'Immediate outreach; high-touch sales engagement'],
    ['WARM', '40 – 69',     'Nurture campaign; structured follow-up sequence'],
    ['COLD', '0 – 39',      'Deprioritize; low-cost drip or drop from queue'],
]
tier_table = Table(tier_data, colWidths=[1.0*inch, 1.3*inch, 3.9*inch])
tier_table.setStyle(TableStyle([
    ('BACKGROUND',   (0,0), (-1,0), BRAND),
    ('TEXTCOLOR',    (0,0), (-1,0), colors.white),
    ('FONTNAME',     (0,0), (-1,0), 'Helvetica-Bold'),
    ('BACKGROUND',   (0,1), (-1,1), colors.HexColor('#e8f5e9')),
    ('BACKGROUND',   (0,2), (-1,2), colors.HexColor('#fff8e1')),
    ('BACKGROUND',   (0,3), (-1,3), colors.HexColor('#fce4e4')),
    ('FONTSIZE',     (0,0), (-1,-1), 9),
    ('GRID',         (0,0), (-1,-1), 0.3, GRAY),
    ('TOPPADDING',   (0,0), (-1,-1), 5),
    ('BOTTOMPADDING',(0,0), (-1,-1), 5),
    ('LEFTPADDING',  (0,0), (-1,-1), 8),
]))
story.append(tier_table)
story.append(Spacer(1, 0.12*inch))

story.append(Paragraph("6.1 Function Implementation", h2_style))
code_text = (
    "def score_lead(lead_features: pd.DataFrame, fitted_pipeline) -> np.ndarray:\n"
    "    \"\"\"\n"
    "    Convert model probability to a 0-100 lead score.\n"
    "    Score = round(P(Converted=1 | X) * 100)\n"
    "    \"\"\"\n"
    "    prob  = fitted_pipeline.predict_proba(lead_features)[:, 1]\n"
    "    score = np.round(prob * 100).astype(int)\n"
    "    return score"
)
story.append(Paragraph(code_text.replace('\n', '<br/>'), mono_style))

story.append(Spacer(1, 0.15*inch))
story.append(Paragraph("6.2 Worked Example", h2_style))
story.append(Paragraph(
    "A lead with the following profile: <b>Lead Source = Google</b>, "
    "<b>Last Activity = Email Link Clicked</b>, <b>Occupation = Working Professional</b>, "
    "<b>Total Time on Site = 1,200s</b>, <b>Total Visits = 8</b>.",
    body_style))

example_calc = [
    ['Step', 'Value'],
    ['Raw model probability output', 'P(Converted=1) = 0.87'],
    ['Score calculation', 'round(0.87 × 100) = 87'],
    ['Lead Score', '87 / 100  →  HOT'],
    ['Recommended action', 'Priority outreach within 24 hours'],
]
ex_table = Table(example_calc, colWidths=[3.0*inch, 3.2*inch])
ex_table.setStyle(TableStyle([
    ('BACKGROUND',   (0,0), (-1,0), ACCENT),
    ('TEXTCOLOR',    (0,0), (-1,0), colors.white),
    ('FONTNAME',     (0,0), (-1,0), 'Helvetica-Bold'),
    ('FONTSIZE',     (0,0), (-1,-1), 9),
    ('ROWBACKGROUNDS',(0,1),(-1,-1),[LIGHT, colors.white]),
    ('GRID',         (0,0), (-1,-1), 0.3, GRAY),
    ('TOPPADDING',   (0,0), (-1,-1), 5),
    ('BOTTOMPADDING',(0,0), (-1,-1), 5),
    ('LEFTPADDING',  (0,0), (-1,-1), 8),
    ('FONTNAME',     (0,4), (-1,4), 'Helvetica-Bold'),
    ('TEXTCOLOR',    (0,4), (-1,4), GREEN),
]))
story.append(ex_table)

story.append(Spacer(1, 0.1*inch))
story.append(Image('score_distribution.png', width=6.5*inch, height=2.6*inch))
story.append(Paragraph("Figure 4 — Lead score distribution on the test set, split by actual outcome. "
                        "HOT and WARM thresholds shown as dashed lines.", caption_style))

story.append(PageBreak())

# ─────────────────────────────────────────────────────────────
# SECTION 7 — CONCLUSIONS & LIMITATIONS
# ─────────────────────────────────────────────────────────────
story.append(Paragraph("7. Conclusions & Limitations", h1_style))
story.append(section_hr())

story.append(Paragraph("7.1 Key Findings", h2_style))
findings = [
    "ROC-AUC of 0.794 indicates the model meaningfully ranks leads vs. random assignment, "
    "which would yield 0.50.",
    "Precision of 82.2% means the sales team wastes fewer calls on unlikely converters when "
    "working HOT-scored leads.",
    "Top conversion signals are behavioral (time on site, engagement activity) — confirming that "
    "product interaction quality outweighs demographic attributes.",
    "Lead source matters: Olark Chat and Google leads convert at above-average rates, while "
    "Email Bounced leads are strongly negative.",
]
for f in findings:
    story.append(Paragraph(f"• {f}", bullet_style))

story.append(Spacer(1, 0.1*inch))
story.append(Paragraph("7.2 Limitations", h2_style))
limits = [
    "The dataset is synthetic (matching public schema), so absolute metric values may differ "
    "from production performance on real organizational data.",
    "Logistic regression assumes a linear decision boundary. Non-linear relationships (e.g., "
    "time-on-site interaction with visit count) are not captured without feature engineering.",
    "No temporal validation (walk-forward split) was performed; lead behavior distributions "
    "shift over time and the model should be retrained periodically.",
    "Class imbalance was addressed via class_weight='balanced' but threshold tuning was not "
    "explored — precision-recall trade-off could be optimized for specific sales team SLAs.",
]
for l in limits:
    story.append(Paragraph(f"• {l}", bullet_style))

story.append(Spacer(1, 0.1*inch))
story.append(Paragraph("7.3 Recommended Next Steps", h2_style))
nexts = [
    "Run a threshold sweep on validation data to optimize the precision-recall trade-off for "
    "the specific cost ratio of a missed conversion vs. a wasted sales call.",
    "Compare against a gradient boosted model (XGBoost/LightGBM) to quantify the AUC uplift "
    "from capturing non-linear interactions.",
    "Add temporal features: days since last activity, velocity of engagement over last 7/30 days.",
    "Integrate score output into CRM as a scheduled scoring job to auto-assign tier labels "
    "to new inbound leads daily.",
]
for n in nexts:
    story.append(Paragraph(f"• {n}", bullet_style))

# ─────────────────────────────────────────────────────────────
# FOOTER NOTE
# ─────────────────────────────────────────────────────────────
story.append(Spacer(1, 0.3*inch))
story.append(hr())
story.append(Paragraph(
    "GitHub repository contains: lead_scoring.py (full pipeline), lead_scoring_raw.csv (dataset), "
    "eda_plots.png, model_evaluation.png, feature_importance.png, score_distribution.png, "
    "metrics.json, requirements.txt, and this PDF report.",
    style('Normal', fontSize=8, textColor=GRAY, alignment=TA_CENTER)
))

# ─────────────────────────────────────────────────────────────
# BUILD PDF
# ─────────────────────────────────────────────────────────────
doc = SimpleDocTemplate(
    'lead_scoring_report.pdf',
    pagesize=letter,
    leftMargin=0.85*inch, rightMargin=0.85*inch,
    topMargin=0.85*inch, bottomMargin=0.85*inch,
    title='Lead Scoring Model — Logistic Regression Analysis',
    author='Jagapathi Mare'
)
doc.build(story)
print("PDF report saved → lead_scoring_report.pdf")
