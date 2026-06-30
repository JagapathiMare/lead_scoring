"""
Lead Scoring Model — Logistic Regression Pipeline
Dataset: X Education-style Lead Scoring Dataset (9,240 records, 22 features)
Publicly available schema: Kaggle "Lead Scoring Dataset" by X Education
Author: Jagapathi Mare
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve,
    confusion_matrix, classification_report
)
from sklearn.pipeline import Pipeline
import json
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────
df = pd.read_csv('lead_scoring_raw.csv')
print(f"Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"Overall conversion rate: {df['Converted'].mean():.1%}\n")

# ─────────────────────────────────────────────────────────────
# 2. EDA
# ─────────────────────────────────────────────────────────────
print("=== Missing Values (pre-imputation) ===")
missing = df.isnull().sum()
print(missing[missing > 0].to_string())

print("\n=== Numeric Feature Statistics ===")
num_preview = ['TotalVisits', 'Total_Time_Spent_on_Website', 'Page_Views_Per_Visit']
print(df[num_preview].describe().round(2).to_string())

# --- EDA Figure ---
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Lead Scoring — Exploratory Data Analysis', fontsize=14, fontweight='bold')

# Target distribution
ax = axes[0, 0]
vals = df['Converted'].value_counts().sort_index()
ax.bar(['Not Converted (0)', 'Converted (1)'], vals.values,
       color=['#d9534f', '#5cb85c'], edgecolor='white', linewidth=0.8)
ax.set_title('Target Distribution')
ax.set_ylabel('Count')
for i, v in enumerate(vals.values):
    ax.text(i, v + 80, f'{v:,}\n({v/len(df):.1%})', ha='center', va='bottom', fontsize=9)

# Time on website by outcome
ax = axes[0, 1]
df_plot = df[['Total_Time_Spent_on_Website', 'Converted']].dropna()
df_plot.boxplot(column='Total_Time_Spent_on_Website', by='Converted', ax=ax,
                boxprops=dict(color='steelblue'), medianprops=dict(color='red'))
plt.sca(ax)
plt.title('Time on Website by Outcome')
plt.suptitle('')
ax.set_xlabel('Converted (0=No, 1=Yes)')
ax.set_ylabel('Seconds')

# Total visits by outcome
ax = axes[0, 2]
df_plot2 = df[['TotalVisits', 'Converted']].dropna()
df_plot2.boxplot(column='TotalVisits', by='Converted', ax=ax,
                 boxprops=dict(color='darkorange'), medianprops=dict(color='red'))
plt.sca(ax)
plt.title('Total Visits by Outcome')
plt.suptitle('')
ax.set_xlabel('Converted (0=No, 1=Yes)')
ax.set_ylabel('Visit Count')

# Conversion rate by lead source
ax = axes[1, 0]
src_conv = df.groupby('Lead_Source')['Converted'].mean().nlargest(6).sort_values()
src_conv.plot(kind='barh', ax=ax, color='steelblue')
ax.axvline(df['Converted'].mean(), color='red', linestyle='--', linewidth=1.2, label='Avg')
ax.set_title('Conversion Rate — Top 6 Lead Sources')
ax.set_xlabel('Conversion Rate')
ax.legend(fontsize=8)

# Conversion rate by occupation
ax = axes[1, 1]
occ_conv = df.groupby('Current_Occupation')['Converted'].mean().sort_values()
occ_conv.plot(kind='barh', ax=ax, color='#5bc0de')
ax.axvline(df['Converted'].mean(), color='red', linestyle='--', linewidth=1.2, label='Avg')
ax.set_title('Conversion Rate by Occupation')
ax.set_xlabel('Conversion Rate')
ax.legend(fontsize=8)

# Conversion rate by last activity
ax = axes[1, 2]
la_conv = df.groupby('Last_Activity')['Converted'].mean().sort_values().tail(7)
la_conv.plot(kind='barh', ax=ax, color='#9b59b6')
ax.axvline(df['Converted'].mean(), color='red', linestyle='--', linewidth=1.2, label='Avg')
ax.set_title('Conversion Rate — Top 7 Last Activities')
ax.set_xlabel('Conversion Rate')
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig('eda_plots.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nEDA plot saved → eda_plots.png")

# ─────────────────────────────────────────────────────────────
# 3. PREPROCESSING
# ─────────────────────────────────────────────────────────────

# Drop columns with >40% missing or low signal
drop_cols = ['Tags', 'Lead_Quality', 'Lead_Profile']
df_clean = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()

# Categorical columns — impute with mode
cat_cols = ['Lead_Source', 'Last_Activity', 'Current_Occupation', 'Specialization', 'Country']
for c in cat_cols:
    mode_val = df_clean[c].mode()[0]
    df_clean[c] = df_clean[c].fillna(mode_val)

# Numeric columns — impute with median
num_cols = ['TotalVisits', 'Total_Time_Spent_on_Website', 'Page_Views_Per_Visit']
for c in num_cols:
    median_val = df_clean[c].median()
    df_clean[c] = df_clean[c].fillna(median_val)

# Cap outliers at 99th percentile
for c in num_cols:
    cap = df_clean[c].quantile(0.99)
    df_clean[c] = df_clean[c].clip(upper=cap)

# One-hot encode categorical columns
df_encoded = pd.get_dummies(df_clean, columns=cat_cols, drop_first=True)

# Convert boolean columns (from get_dummies) to int
bool_cols = df_encoded.select_dtypes(include='bool').columns
df_encoded[bool_cols] = df_encoded[bool_cols].astype(int)

print(f"\nPost-preprocessing shape: {df_encoded.shape[0]:,} rows × {df_encoded.shape[1]} features")
print(f"Remaining missing values: {df_encoded.isnull().sum().sum()}")

# ─────────────────────────────────────────────────────────────
# 4. TRAIN / TEST SPLIT  (80/20, stratified)
# ─────────────────────────────────────────────────────────────
X = df_encoded.drop(columns=['Converted'])
y = df_encoded['Converted']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\nTrain set: {X_train.shape[0]:,} samples | Test set: {X_test.shape[0]:,} samples")
print(f"Features: {X.shape[1]}")

# ─────────────────────────────────────────────────────────────
# 5. LOGISTIC REGRESSION MODEL
# ─────────────────────────────────────────────────────────────
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LogisticRegression(
        C=1.0,
        solver='lbfgs',
        max_iter=1000,
        class_weight='balanced',
        random_state=42
    ))
])

pipeline.fit(X_train, y_train)
print("\nLogistic Regression model trained successfully.")

# ─────────────────────────────────────────────────────────────
# 6. EVALUATION
# ─────────────────────────────────────────────────────────────
y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:, 1]

acc   = accuracy_score(y_test, y_pred)
prec  = precision_score(y_test, y_pred)
rec   = recall_score(y_test, y_pred)
f1    = f1_score(y_test, y_pred)
auc   = roc_auc_score(y_test, y_prob)

print("\n=== MODEL PERFORMANCE (Test Set) ===")
print(f"  Accuracy  : {acc:.4f}")
print(f"  Precision : {prec:.4f}")
print(f"  Recall    : {rec:.4f}")
print(f"  F1 Score  : {f1:.4f}")
print(f"  ROC-AUC   : {auc:.4f}")
print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred, target_names=['Not Converted', 'Converted']))

# --- Evaluation Figure ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Logistic Regression — Model Evaluation', fontsize=13, fontweight='bold')

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
group_names  = ['True Neg', 'False Pos', 'False Neg', 'True Pos']
group_counts = [f'{v:,}' for v in cm.flatten()]
group_pcts   = [f'{v:.1%}' for v in cm.flatten() / cm.sum()]
labels = np.array([f'{n}\n{c}\n({p})' for n, c, p in
                   zip(group_names, group_counts, group_pcts)]).reshape(2, 2)
sns.heatmap(cm, annot=labels, fmt='', cmap='Blues', ax=axes[0],
            xticklabels=['Not Converted', 'Converted'],
            yticklabels=['Not Converted', 'Converted'],
            linewidths=0.5)
axes[0].set_title(f'Confusion Matrix  |  Accuracy: {acc:.1%}')
axes[0].set_ylabel('Actual')
axes[0].set_xlabel('Predicted')

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
axes[1].plot(fpr, tpr, color='steelblue', lw=2.2, label=f'Logistic Reg (AUC = {auc:.3f})')
axes[1].plot([0, 1], [0, 1], 'k--', lw=1, label='Random Classifier')
axes[1].fill_between(fpr, tpr, alpha=0.10, color='steelblue')
axes[1].set_title('ROC Curve')
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate (Recall)')
axes[1].legend(loc='lower right')
axes[1].set_xlim([0, 1])
axes[1].set_ylim([0, 1.02])

plt.tight_layout()
plt.savefig('model_evaluation.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nModel evaluation plot saved → model_evaluation.png")

# --- Feature Importance Figure ---
coef = pipeline.named_steps['model'].coef_[0]
feat_names = X.columns.tolist()
coef_series = pd.Series(coef, index=feat_names)
top20 = coef_series.abs().nlargest(20)
top20_sorted = top20.sort_values(ascending=True)
bar_colors = ['#27ae60' if coef_series[f] > 0 else '#e74c3c' for f in top20_sorted.index]

fig, ax = plt.subplots(figsize=(10, 7))
top20_sorted.plot(kind='barh', ax=ax, color=bar_colors)
ax.set_title('Top 20 Feature Importances (|Logistic Regression Coefficient|)\n'
             'Green = Positive impact on conversion | Red = Negative impact', fontsize=11)
ax.set_xlabel('Absolute Coefficient Value')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("Feature importance plot saved → feature_importance.png")

# ─────────────────────────────────────────────────────────────
# 7. LEAD SCORING FUNCTION  (0–100 scale)
# ─────────────────────────────────────────────────────────────

def score_lead(lead_features: pd.DataFrame, fitted_pipeline) -> np.ndarray:
    """
    Convert model probability to a 0–100 lead score.

    Parameters
    ----------
    lead_features : pd.DataFrame
        One or more rows with the same columns as X_train.
    fitted_pipeline : sklearn.pipeline.Pipeline
        Trained Pipeline containing (StandardScaler, LogisticRegression).

    Returns
    -------
    np.ndarray of int
        Lead scores scaled to [0, 100].
        Tier thresholds: HOT >= 70 | WARM 40–69 | COLD < 40
    """
    prob  = fitted_pipeline.predict_proba(lead_features)[:, 1]
    score = np.round(prob * 100).astype(int)
    return score


# --- Demo: score 10 held-out leads ---
sample_X   = X_test.iloc[:10].copy()
sample_y   = y_test.iloc[:10].values
scores     = score_lead(sample_X, pipeline)
probs      = pipeline.predict_proba(sample_X)[:, 1]

print("\n=== EXAMPLE LEAD SCORES ===")
print(f"{'Lead':<8} {'Score':>7} {'Conv Prob':>10} {'Tier':>6}  {'Actual Outcome'}")
print("─" * 55)
for i, (sc, pr, act) in enumerate(zip(scores, probs, sample_y)):
    tier    = 'HOT ' if sc >= 70 else ('WARM' if sc >= 40 else 'COLD')
    outcome = 'Converted' if act == 1 else 'Not Converted'
    print(f"Lead {i+1:<3}  {sc:>5}     {pr:>8.2%}    {tier}   {outcome}")

print("\nTier guide: HOT (70–100) → prioritize | WARM (40–69) → nurture | COLD (0–39) → deprioritize")

# --- Score distribution on full test set ---
all_scores = score_lead(X_test, pipeline)
fig, ax = plt.subplots(figsize=(10, 4))
colors_map = np.where(all_scores >= 70, '#27ae60',
             np.where(all_scores >= 40, '#f0ad4e', '#d9534f'))
ax.hist(all_scores[y_test == 0], bins=30, alpha=0.6, color='#d9534f',
        label='Not Converted', edgecolor='white')
ax.hist(all_scores[y_test == 1], bins=30, alpha=0.6, color='#27ae60',
        label='Converted', edgecolor='white')
ax.axvline(70, color='darkgreen',  linestyle='--', linewidth=1.2, label='HOT  threshold (70)')
ax.axvline(40, color='darkorange', linestyle='--', linewidth=1.2, label='WARM threshold (40)')
ax.set_title('Lead Score Distribution — Test Set (n=1,848)', fontsize=12)
ax.set_xlabel('Lead Score (0–100)')
ax.set_ylabel('Count')
ax.legend()
plt.tight_layout()
plt.savefig('score_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nScore distribution plot saved → score_distribution.png")

# --- Persist metrics for report generation ---
metrics = {
    'accuracy': round(acc, 4),
    'precision': round(prec, 4),
    'recall': round(rec, 4),
    'f1': round(f1, 4),
    'auc': round(auc, 4),
    'train_size': int(len(X_train)),
    'test_size': int(len(X_test)),
    'n_features': int(X.shape[1]),
    'n_records': int(len(df)),
    'conversion_rate': round(float(df['Converted'].mean()), 4),
    'cm': cm.tolist()
}
with open('metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

print("\nMetrics saved → metrics.json")
print("\n✓ All outputs generated. Script complete.")
