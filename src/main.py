from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, roc_auc_score,
    average_precision_score, precision_recall_curve,
    confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from sklearn.calibration import calibration_curve
from xgboost import XGBClassifier
import shap

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = BASE_DIR / "images"
OUTPUTS_DIR = BASE_DIR / "outputs"

# ------ DATA LOADING ------
df = pd.read_csv(DATA_DIR / 'creditcard.csv')
print(df.head())
print(df.shape) #Row x Col → (284807, 31)
print(df.describe())
print(df.dtypes)
print(df.isnull().sum())
print(df['Class'].value_counts())
print(df['Class'].value_counts().sum())
print(f'Class Ratio: {df['Class'].value_counts(normalize=True)}')


# ------ DATA EXPLORING ------
legit = df[df['Class'] == 0]
fraud = df[df['Class'] == 1]

print(fraud.sum())
print(f'Legit Amount - Mean: {legit['Amount'].mean()}, \nLegit amount - Median: {legit['Amount'].median()}')
print(f'Fraud Amount - Mean: {fraud['Amount'].mean()}, \nFraud Amount - Median: {fraud["Amount"].median()}')
print(f'Amount - Skew: {df['Amount'].skew()}')


#PLOTTING HISTOGRAM
plt.figure(figsize=(8, 7))
plt.subplot(1,2,1)
plt.hist(legit['Amount'], bins=50,alpha=0.7, label='Legit', color='steelblue', log=True)
plt.hist(fraud['Amount'], bins=50, alpha=0.7, label='Fraud', color='crimson', log=True)
plt.xlabel('Amount')
plt.ylabel('Count (Log Scale)')
plt.title('transaction Amount - fraud VS legit', weight='bold')
plt.legend()
plt.tight_layout()
plt.savefig(IMAGES_DIR / 'transaction_amount_fraud_vs_legit.png',bbox_inches='tight',dpi=300)
plt.close()

# Plot 2: Time distribution
plt.subplot(1, 2, 2)
plt.hist(legit['Time'] / 3600, bins=48, alpha=0.7, label='Legit', color='steelblue')
plt.hist(fraud['Time'] / 3600, bins=48, alpha=0.7, label='Fraud', color='crimson')
plt.xlabel('Hours from start')
plt.ylabel('Count')
plt.title('Transaction3 Time — Fraud vs Legit', weight='bold')
plt.legend()
plt.tight_layout()
plt.savefig(IMAGES_DIR / 'amount_time_dist.png',dpi=300,bbox_inches='tight')
plt.close()

# Plot 3: Top discriminative V features
# Fraud and legit have very different distributions for certain V columns
# The ones with the biggest mean difference are most useful
v_cols = [f'V{i}' for i in range(1, 29)]
v_diff = abs(fraud[v_cols].mean() - legit[v_cols].mean()).sort_values(ascending=False)
print(f"Top V features by mean difference (fraud vs legit):\n{v_diff.head(10)}")
print(' ')

fig, axes = plt.subplots(2, 5, figsize=(20, 8))
for idx, col in enumerate(v_diff.head(10).index):
    ax = axes[idx // 5][idx % 5]
    ax.hist(legit[col], bins=50, alpha=0.6, label='Legit', color='steelblue', density=True)
    ax.hist(fraud[col], bins=50, alpha=0.6, label='Fraud', color='crimson', density=True)
    ax.set_title(col, weight='bold')
    ax.legend(fontsize=7)
plt.suptitle('Top 10 V Features — Fraud vs Legit Distribution', weight='bold', fontsize=14)
plt.tight_layout()
plt.savefig(IMAGES_DIR / 'v_features_dist.png',dpi=300,bbox_inches='tight')
plt.close()

# Correlation with target — shows which V features are most related to fraud
correlations = df.corr()['Class'].drop('Class').abs().sort_values(ascending=False)
print(f'Top 10 features correlated with Fraud: \n{correlations.head(10)}')


#============= FEATURE ENGINEERING =============
#Feature 1: Amount log
df['Amount_log'] = np.log1p(df['Amount'])
print(f'Amount_log skew: {df["Amount_log"].skew()}')


#Feature 2: Hour of Day
df['Hour'] = (df['Time']/3600).astype(int) % 24 # %24 is reminder which limit hour to stick within 24hrs (0-23)
print(f"Hour Distribution: {df['Hour'].value_counts().sort_index()}")

#Feature 3: Is Night transaction
df['IsNight'] = df['Hour'].apply(lambda x: 1 if x < 6 or x >= 22 else 0)

#Feature 4: Small Amount Flag
df['IsSmallAmount'] = (df['Amount'] < 10).astype(int)

#Drop Original Time & Amount Cols
df = df.drop(columns=['Time', 'Amount'])

print(f"Final Columns: \n{df.columns.tolist()}")
print(f"Final Shape:\n{df.shape}")

#save processed data
df.to_csv(DATA_DIR / 'creditcard_processed.csv', index=False)


# ============================================================
# 4. TRAIN / TEST SPLIT
# ============================================================
x = df.drop(columns=['Class'])
y = df['Class']

feature_names = x.columns.tolist()

print(f'Feature: \n{len(feature_names)}')
print(f'Total Fraud Cases: {y.sum()}')

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)

print(f'Features: {len(feature_names)}')
print(f'Fraud Cases: {y.sum()}')

#HANDLE CLASS IMBALANCE
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
print(f'scale_pos_weight: {scale_pos_weight:.2f}')

#SCALING
scaler = StandardScaler()
scaler.fit(x_train)
x_train_scaled = scaler.transform(x_train)
x_test_scaled = scaler.transform(x_test)


#HELPER FUNCTION
def best_threshold(y_true, y_prob, min_precision=0.1, min_threshold=0.3):
    """
    Find Threshold that maximizes F1 subject to two constraints:

    1. min_precision: precision must be at least this value
                      → Prevent flagging everything as Fraud

    2. min_threshold: threshold must never go below this probability floor
                      → prevents near-zero thresholds on extreme imbalance
                      0.3 is a safe floor for fraud (still aggressive enough)
    If no threshold satisfies both constraints, we relax min_precision
    and only enforce the floor.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1 = 2 * precision * recall / precision + recall + 1e-9

    precision = precision[:-1]
    recall    = recall[:-1]
    f1        = f1[:-1]

    valid = (precision >= min_precision) & (thresholds >= min_threshold)

    if valid.sum() == 0:
        # Relax precision constraint, keep floor only
        valid = thresholds >= min_threshold

    if valid.sum() == 0:
        # Nothing meets even the floor — fall back to global max F1
        return float(thresholds[np.argmax(f1)])

        # Best F1 among valid thresholds
    f1_valid = np.where(valid, f1, 0)
    return float(thresholds[np.argmax(f1_valid)])


#CV
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

# ── Model 1: Logistic Regression — GridSearchCV ───────────────────────────
print("Tuning Logistic Regression (GridSearchCV)...")

lr_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('lr', LogisticRegression(
        class_weight='balanced',
        max_iter=2000,
        random_state=42
    ))
])

lr_param_grid = {
    'lr__C': [0.01, 0.1, 1, 10],
    'lr__penalty': ['l1', 'l2'],
    'lr__solver': ['liblinear'],
}

lr_search = GridSearchCV(
    lr_pipe, lr_param_grid,
    cv=cv, scoring='average_precision',  # PR AUC — correct for imbalanced
    n_jobs=-1, verbose=1
)
lr_search.fit(x_train, y_train)

print(f"LR best params: {lr_search.best_params_}")
print(f"LR best CV PR AUC: {lr_search.best_score_:.4f}")

lr_model = lr_search.best_estimator_
y_prob_lr = lr_model.predict_proba(x_test)[:, 1]
lr_threshold = best_threshold(y_test, y_prob_lr,  min_precision=0.1, min_threshold=0.3)
y_pred_lr = (y_prob_lr >= lr_threshold).astype(int)
print(f"LR threshold: {lr_threshold:.3f}")
print(f"LR Report:\n{classification_report(y_test, y_pred_lr, target_names=['Legit', 'Fraud'])}")
print(f"ROC AUC (logistic Regression): {roc_auc_score(y_test, y_prob_lr)}")

# ── Model 2: XGBoost — RandomizedSearchCV ───────────────────────────────
print("Tuning XGBoost (RandomizedSearchCV)...")

xgb_param_dist = {
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 4, 5, 6],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.6, 0.8, 1.0],
    'colsample_bytree': [0.6, 0.8, 1.0],
    'min_child_weight': [1, 3, 5],
}

xgb_search = RandomizedSearchCV(
    XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        eval_metric='aucpr',  # PR AUC as XGBoost eval metric
        random_state=42,
        verbosity=0
    ),
    xgb_param_dist,
    n_iter=30,
    cv=cv,
    scoring='average_precision',
    n_jobs=-1,
    verbose=1,
    random_state=42
)
xgb_search.fit(x_train, y_train)

print(f"XGB best params: {xgb_search.best_params_}")
print(f"XGB best CV PR AUC: {xgb_search.best_score_:.4f}")

xgb_model = xgb_search.best_estimator_
y_prob_xgb = xgb_model.predict_proba(x_test)[:, 1]
xgb_threshold = best_threshold(y_test, y_prob_xgb,  min_precision=0.1, min_threshold=0.3)
y_pred_xgb = (y_prob_xgb >= xgb_threshold).astype(int)
print(f"XGB threshold: {xgb_threshold:.3f}")
print(f"XGB Report:\n{classification_report(y_test, y_pred_xgb, target_names=['Legit', 'Fraud'])}")
print(f"ROC AUC (XGBoost): {roc_auc_score(y_test, y_prob_xgb)}")

# ── Model 3: Random Forest — RandomizedSearchCV ───────────────────────────
print("Tuning Random Forest (RandomizedSearchCV)...")

rf_param_dist = {
    'n_estimators': [100, 200, 300],
    'max_depth': [5, 10, 15, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2'],
}

rf_search = RandomizedSearchCV(
    RandomForestClassifier(
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    ),
    rf_param_dist,
    n_iter=30,
    cv=cv,
    scoring='average_precision',
    n_jobs=-1,
    verbose=1,
    random_state=42
)
rf_search.fit(x_train, y_train)

print(f"RF best params: {rf_search.best_params_}")
print(f"RF best CV PR AUC: {rf_search.best_score_:.4f}")

rf_model = rf_search.best_estimator_
y_prob_rf = rf_model.predict_proba(x_test)[:, 1] 
rf_threshold = best_threshold(y_test, y_prob_rf,  min_precision=0.1, min_threshold=0.3)
y_pred_rf = (y_prob_rf >= rf_threshold).astype(int)
print(f"RF threshold: {rf_threshold:.3f}")
print(f"RF Report:\n{classification_report(y_test, y_pred_rf, target_names=['Legit', 'Fraud'])}")
print(f"ROC AUC (Random Forest): {roc_auc_score(y_test, y_prob_rf)}")


# ── CV summary ────────────────────────────────────────────────────────────
print('CROSS VALIDATION Summary')
def cv_std(search):
    return search.cv_results_['std_test_score'][search.best_index_]


lr_cv_mean, lr_cv_std = lr_search.best_score_, cv_std(lr_search)
xgb_cv_mean, xgb_cv_std = xgb_search.best_score_, cv_std(xgb_search)
rf_cv_mean, rf_cv_std = rf_search.best_score_, cv_std(rf_search)

print(f"LR  CV PR AUC: {lr_cv_mean:.3f}  (+/- {lr_cv_std:.3f})")
print(f"XGB CV PR AUC: {xgb_cv_mean:.3f}  (+/- {xgb_cv_std:.3f})")
print(f"RF  CV PR AUC: {rf_cv_mean:.3f}  (+/- {rf_cv_std:.3f})")

# ── Model comparison table ────────────────────────────────────────────────
def score_row(name, y_true, y_pred, y_prob, cv_mean, cv_std_val, threshold):
    return {
        'Model':          name,
        'Threshold':      round(threshold, 2),
        'Recall (Fraud)': round(recall_score(y_true, y_pred), 3),
        'Precision':      round(precision_score(y_true, y_pred), 3),
        'F1':             round(f1_score(y_true, y_pred), 3),
        'Accuracy':       round(accuracy_score(y_true, y_pred), 3),
        'ROC AUC':        round(roc_auc_score(y_true, y_prob), 3),
        'CV AUC (mean)':  round(cv_mean, 3),
        'CV AUC (std)':   round(cv_std_val, 3),
        'PR AUC'       :  round(average_precision_score(y_true, y_pred), 3)
    }
comparison = pd.DataFrame([
    score_row('Logistic Regression', y_test, y_pred_lr, y_prob_lr, lr_cv_mean, lr_cv_std, lr_threshold),
    score_row('XGBoost', y_test, y_pred_xgb, y_prob_xgb, xgb_cv_mean, xgb_cv_std, xgb_threshold),
    score_row('Random Forest', y_test, y_pred_rf, y_prob_rf, rf_cv_mean, rf_cv_std, rf_threshold),
])
print(f"\nModel comparison:\n{comparison.to_string(index=False)}")

comparison.to_csv(OUTPUTS_DIR / 'model_comparison.csv', index=False)

# ── Best model Selection ────────────────────────────────────────────────
chosen_model = rf_model
y_pred_chosen = y_pred_rf
y_prob_chosen = y_prob_rf
chosen_threshold = rf_threshold
chosen_name = 'Random Forest'
print(f"Selected Model: {chosen_name}")


# ── EVALUATION PLOTS ────────────────────────────────────────────────
#PLOT 1: Confusion matrix
cm = confusion_matrix(y_test, y_pred_chosen)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Legit', 'Fraud'])
plt.figure(figsize=(7,5))
disp.plot(cmap='viridis')
plt.title('Confusion matrix', weight='bold', fontsize=14)
plt.tight_layout()
plt.savefig(IMAGES_DIR / 'confusion_matrix.png',bbox_inches='tight',dpi=300)
plt.close()

#PLOT 2: Precision-Recall Curve
precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_prob_chosen)
ap = average_precision_score(y_test, y_prob_chosen)
baseline = y_test.mean()

plt.figure(figsize=(8, 5))
plt.plot(recall_vals, precision_vals, linewidth=2, label=f'{chosen_name}  AP = {ap:.2f}')
plt.axhline(y=baseline, linestyle='--', color='gray', label=f'Baseline = {baseline:.2f}')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve', weight='bold', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(IMAGES_DIR / 'pr_curve.png',dpi=300,bbox_inches='tight')
plt.close()


# ── Feature importance ────────────────────────────────────────────────────
feat_imp = pd.DataFrame({
    'Feature': feature_names,
    'Importance': chosen_model.feature_importances_
}).sort_values('Importance', ascending=False)
print(f"Feature Importance: \n{feat_imp.head(10).to_string(index=False)}")


# ── SHAP values ───────────────────────────────────────────────────────────
print('Computing SHAP values....')

explainer   = shap.TreeExplainer(chosen_model)
shap_values = explainer.shap_values(x_test)

shap_for_plot = shap_values[1] if isinstance(shap_values, list) else shap_values

# SHAP Plot 1: Summary — each dot = one customer
plt.figure()
shap.summary_plot(shap_for_plot, x_test, feature_names=feature_names, show=False)
plt.title(f'SHAP Summary Plot — {chosen_name}', weight='bold', fontsize=14)
plt.tight_layout()
plt.savefig(IMAGES_DIR / 'shap_summary.png',dpi=300,bbox_inches='tight')
plt.close()
print("Saved shap_summary.png")

# SHAP Plot 2: Bar — mean absolute SHAP importance per feature
plt.figure()
shap.summary_plot(shap_for_plot, x_test, feature_names=feature_names,
                  plot_type='bar', show=False)
plt.title(f'SHAP Feature Importance (mean |SHAP|) — {chosen_name}', weight='bold', fontsize=14)
plt.tight_layout()
plt.savefig(IMAGES_DIR / 'shap_bar.png',dpi=300,bbox_inches='tight')
plt.close()
print("Saved shap_bar.png")

shap_2d = np.array(shap_for_plot)
if shap_2d.ndim == 3:
    shap_2d = shap_2d[:, :, 1]   # take fraud class (index 1)
shap_df = pd.DataFrame(shap_2d, columns=feature_names)
joblib.dump(explainer, OUTPUTS_DIR / 'shap_explainer.pkl')
joblib.dump(shap_df, OUTPUTS_DIR / 'shap_values.pkl')
joblib.dump(isinstance(shap_values, list),OUTPUTS_DIR / 'shap_is_list.pkl')
print("Saved shap_explainer and shap_values")


# ── Calibration Curve ───────────────────────────────────────────────────────────
fraction_pos, mean_pred = calibration_curve(y_test, y_prob_chosen, n_bins=10)
plt.figure(figsize=(7, 5))
plt.plot(mean_pred, fraction_pos, marker='o', label=chosen_name)
plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect calibration')
plt.xlabel('Mean predicted probability')
plt.ylabel('Fraction of positives')
plt.title('Calibration Curve', weight='bold', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(IMAGES_DIR / 'calibration_curve.png',dpi=300,bbox_inches='tight')
plt.close()
print("Saved calibration_curve.png")



# ============================================================
# 10. SAVE OUTPUTS
# ============================================================
joblib.dump(chosen_model, OUTPUTS_DIR / 'Churn_Model.pkl')
joblib.dump(scaler, OUTPUTS_DIR / 'scaler.pkl')
joblib.dump(feature_names, OUTPUTS_DIR / 'features.pkl')
joblib.dump(feat_imp, OUTPUTS_DIR / 'feature_importance.pkl')

joblib.dump({
    'chosen': chosen_name,
    'lr': {
        'model': lr_model,
        'threshold': lr_threshold,
        'probs': y_prob_lr,
        'best_params': lr_search.best_params_
    },
    'xgb': {
        'model': xgb_model,
        'threshold': xgb_threshold,
        'probs': y_prob_xgb,
        'best_params': xgb_search.best_params_
    },
    'rf': {
        'model': rf_model,
        'threshold': rf_threshold,
        'probs': y_prob_rf,
        'best_params': rf_search.best_params_
    },
}, OUTPUTS_DIR / 'all_models.pkl')

print('All Outputs saved. Training completed')