from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import plotly.express as px

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = BASE_DIR / "images"
OUTPUTS_DIR = BASE_DIR / "outputs"

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.main-header { font-size: 2.6rem; text-align: center; color: #c0392b; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# LOAD OUTPUTS
# ============================================================
@st.cache_resource
def load_files():
    model      = joblib.load(OUTPUTS_DIR / "Churn_Model.pkl")
    scaler     = joblib.load(OUTPUTS_DIR / "scaler.pkl")
    features   = joblib.load(OUTPUTS_DIR / "features.pkl")
    all_models = joblib.load(OUTPUTS_DIR / "all_models.pkl")
    comparison = pd.read_csv(OUTPUTS_DIR / "model_comparison.csv")
    explainer  = joblib.load(OUTPUTS_DIR / "shap_explainer.pkl")
    shap_vals  = joblib.load(OUTPUTS_DIR / "shap_values.pkl")
    feat_imp   = joblib.load(OUTPUTS_DIR / "feature_importance.pkl")

    return (model,scaler,features,all_models,comparison,explainer,shap_vals,feat_imp
    )

model, scaler, feature_names, all_models, comparison_df, \
    shap_explainer, shap_values_df, feat_imp_df = load_files()

# ============================================================
# HEADER + NAVIGATION
# ============================================================
st.markdown(
    '<h1 class="main-header">🚨 Credit Card Fraud Detection Dashboard</h1>',
    unsafe_allow_html=True
)

st.sidebar.title("Navigation")
page = st.sidebar.selectbox(
    "Go to",
    ["📊 Overview", "🎯 Single Prediction", "🔍 High-Risk Transactions", "📈 Model Insights"]
)


# ============================================================
# 📊 OVERVIEW
# ============================================================
if page == "📊 Overview":

    st.header("📊 Model Overview")

    chosen_name = all_models['chosen']
    chosen_row  = comparison_df[comparison_df["Model"] == chosen_name].iloc[0]

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("Model",          chosen_name)
    col2.metric("Recall (Fraud)", f"{chosen_row['Recall (Fraud)']:.0%}")
    col3.metric("Precision",      f"{chosen_row['Precision']:.0%}")
    col4.metric("F1-Score",       f"{chosen_row['F1']:.0%}")
    col5.metric("PR AUC",         f"{chosen_row['PR AUC']:.3f}")
    col6.metric("CV PR AUC",      f"{chosen_row['CV AUC (mean)']:.3f} ± {chosen_row['CV AUC (std)']:.3f}")

    st.subheader("📌 Full Model Comparison")
    st.dataframe(comparison_df, use_container_width=True)

    # Explain why PR AUC matters more than accuracy here
    baseline = 0.00173
    best_ap  = chosen_row['PR AUC']
    st.info(
        f"💡 Fraud baseline (random guess PR AUC) = {baseline:.4f}. "
        f"Our best model achieves PR AUC = {best_ap:.3f} — "
        f"that is {best_ap/baseline:.0f}x better than random. "
        f"Accuracy is NEVER used here — a model predicting 'legit' every time "
        f"gets 99.83% accuracy but catches ZERO fraud."
    )

    st.subheader("📊 Visual Insights")
    col1, col2 = st.columns(2)
    with col1:
        st.image(IMAGES_DIR / "amount_time_dist.png",
                 caption="Amount & Time — Fraud vs Legit distributions")
        st.image(IMAGES_DIR / "confusion_matrix.png",
                 caption="Confusion Matrix")
    with col2:
        st.image(IMAGES_DIR / "v_features_dist.png",
                 caption="Top V features — how fraud and legit differ")
        st.image(IMAGES_DIR / "pr_curve.png",
                 caption="Precision-Recall Curve — all 3 models")

    st.image(IMAGES_DIR / "calibration_curve.png",
             caption="Calibration curve — are probabilities trustworthy?",
             use_column_width=True)


# ============================================================
# 🎯 SINGLE PREDICTION
# ============================================================
elif page == "🎯 Single Prediction":

    st.header("🎯 Predict Transaction Fraud")
    st.info(
        "Enter the transaction details. "
        "V1-V28 are PCA-transformed bank features — enter the values from your data. "
        "Amount and Time are the original unmodified values."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Transaction basics**")
        amount = st.number_input("Amount (€)", min_value=0.0, value=50.0, step=0.01)
        time   = st.number_input("Time (seconds from first transaction)", min_value=0.0, value=50000.0)

    with col2:
        st.markdown("**V1 — V14**")
        v_vals = {}
        for i in range(1, 15):
            v_vals[f'V{i}'] = st.number_input(f"V{i}", value=0.0, format="%.4f",
                                               key=f'v{i}')

    with col3:
        st.markdown("**V15 — V28**")
        for i in range(15, 29):
            v_vals[f'V{i}'] = st.number_input(f"V{i}", value=0.0, format="%.4f",
                                               key=f'v{i}')

    if st.button("🔮 Predict"):

        # Apply the same feature engineering as train.py
        amount_log   = np.log1p(amount)
        hour         = int((time / 3600) % 24)
        is_night     = 1 if hour < 6 or hour >= 22 else 0
        is_small     = 1 if amount < 10 else 0

        # Build input — order must match feature_names exactly
        data = {**v_vals,
                'Amount_log':    amount_log,
                'Hour':          hour,
                'IsNight':       is_night,
                'IsSmallAmount': is_small}

        input_df = pd.DataFrame([data]).reindex(columns=feature_names, fill_value=0)

        # Predict
        chosen_name = all_models['chosen']
        threshold   = all_models[
            'lr' if chosen_name == 'Logistic Regression' else
            'xgb' if chosen_name == 'XGBoost' else 'rf'
        ]['threshold']

        # LR uses pipeline (scaler inside) — others use raw
        prob = model.predict_proba(input_df)[:, 1][0]

        # ── Result ───────────────────────────────────────────────────────
        st.subheader("📊 Prediction Result")

        if prob >= 0.7:
            st.error(f"🚨 HIGH FRAUD RISK — Probability: {prob:.1%}")
        elif prob >= threshold:
            st.warning(f"⚠️ MEDIUM FRAUD RISK — Probability: {prob:.1%}")
        else:
            st.success(f"✅ LIKELY LEGITIMATE — Probability: {prob:.1%}")

        st.progress(float(prob))
        st.caption(f"Decision threshold: {threshold:.3f}  |  Above = predicted fraud")

        # ── SHAP individual explanation ───────────────────────────────────
        raw_shap = shap_explainer.shap_values(input_df)

        if isinstance(raw_shap, list):
            single_arr = np.array(raw_shap[1])[0]
        else:
            arr = np.array(raw_shap)
            if arr.ndim == 3:
                single_arr = arr[0, :, 1]
            else:
                single_arr = arr[0]

        shap_series = pd.Series(single_arr, index=feature_names)
        top_drivers = shap_series.reindex(
            shap_series.abs().sort_values(ascending=False).index
        ).head(10)

        def explain_feature(feature, raw_val, shap_val):
            direction = "increases fraud risk" if shap_val > 0 else "reduces fraud risk"
            if feature == 'Amount_log':
                return f"Transaction amount €{amount:.2f} — {direction}"
            if feature == 'Hour':
                return f"Hour {int(raw_val)} of day — {direction}"
            if feature == 'IsNight':
                return f"{'Night transaction' if raw_val == 1 else 'Daytime transaction'} — {direction}"
            if feature == 'IsSmallAmount':
                return f"{'Small amount (<€10)' if raw_val == 1 else 'Normal amount'} — {direction}"
            # V features — just show direction, no raw interpretation possible
            return f"PCA feature {feature} — {direction}"

        st.subheader("🔍 SHAP — Why this prediction?")
        st.caption("Positive SHAP = pushed toward fraud. Negative = pushed away from fraud.")

        for feat, sv in top_drivers.items():
            raw_val     = input_df.iloc[0][feat]
            explanation = explain_feature(feat, raw_val, sv)
            icon        = "🔴" if sv > 0 else "🟢"
            st.write(f"{icon} **{feat}** ({sv:+.4f}) → {explanation}")

        shap_vis = pd.DataFrame({
            'Feature':    top_drivers.index,
            'SHAP Value': top_drivers.values
        }).sort_values('SHAP Value')

        fig = px.bar(
            shap_vis, x='SHAP Value', y='Feature', orientation='h',
            title="SHAP values — red = fraud signal, green = legit signal",
            color='SHAP Value', color_continuous_scale='RdYlGn_r'
        )
        fig.add_vline(x=0, line_dash='dash', line_color='gray')
        fig.update_layout(yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)


# ============================================================
# 🔍 HIGH-RISK TRANSACTIONS
# ============================================================
elif page == "🔍 High-Risk Transactions":

    st.header("🔍 High-Risk Transactions")

    try:
        df_data = pd.read_csv(DATA_DIR / "creditcard_processed.csv")
    except FileNotFoundError:
        st.error("Processed dataset not found at data/creditcard_processed.csv")
        st.stop()

    X_all = df_data.drop(columns=['Class'])
    y_all = df_data['Class']
    probs = model.predict_proba(X_all)[:, 1]

    results = pd.DataFrame({
        "Transaction #":    range(len(probs)),
        "Fraud Probability": probs.round(4),
        "Actual":           y_all.values
    })

    st.subheader("⚙️ Set Risk Threshold")
    chosen_name = all_models['chosen']
    default_thresh = all_models[
        'lr' if chosen_name == 'Logistic Regression' else
        'xgb' if chosen_name == 'XGBoost' else 'rf'
    ]['threshold']

    threshold = st.slider(
        "Threshold", min_value=0.01, max_value=0.99,
        value=float(default_thresh), step=0.01
    )

    high_risk = results[results["Fraud Probability"] >= threshold].sort_values(
        "Fraud Probability", ascending=False
    )

    st.markdown(f"### 🚨 {len(high_risk):,} transactions flagged above threshold ({threshold:.3f})")

    # Color by risk level
    def risk_color(prob):
        if prob >= 0.8:   return "background-color:#ff4d4d;color:white;"
        elif prob >= 0.5: return "background-color:#ffa500;color:black;"
        else:             return "background-color:#ffff66;color:black;"

    styled = high_risk.head(500).style.map(risk_color, subset=["Fraud Probability"])
    st.dataframe(styled, use_container_width=True)
    st.caption("Showing top 500 rows. Download CSV for full list.")

    total_fraud = int(y_all.sum())
    caught      = int(high_risk["Actual"].sum())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Transactions", f"{len(results):,}")
    col2.metric("Flagged",            f"{len(high_risk):,}")
    col3.metric("Total Real Fraud",   f"{total_fraud}")
    col4.metric("Fraud Caught",       f"{caught} / {total_fraud}  ({caught/total_fraud:.0%})")

    fig = px.histogram(
        results, x="Fraud Probability", nbins=100,
        title="Distribution of fraud probabilities across all transactions",
        color_discrete_sequence=["#c0392b"]
    )
    fig.add_vline(
        x=threshold, line_dash="dash", line_color="blue",
        annotation_text=f"Threshold {threshold:.3f}"
    )
    st.plotly_chart(fig, use_container_width=True)

    csv = high_risk.to_csv(index=False)
    st.download_button(
        label="📥 Download Flagged Transactions CSV",
        data=csv,
        file_name="flagged_transactions.csv",
        mime="text/csv"
    )


# ============================================================
# 📈 MODEL INSIGHTS
# ============================================================
elif page == "📈 Model Insights":

    st.header("📈 Model Insights")

    st.subheader("All model performance — after hyperparameter tuning")
    st.dataframe(comparison_df, use_container_width=True)
    st.caption(
        "Primary metric: PR AUC (Average Precision). "
        "Baseline PR AUC = 0.0017 (fraud rate). "
        "Accuracy is meaningless here — never use it for fraud."
    )

    # ── Best parameters ───────────────────────────────────────────────────
    st.subheader("⚙️ Best parameters found by tuning")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Logistic Regression — GridSearchCV**")
        for k, v in all_models['lr'].get('best_params', {}).items():
            st.write(f"`{k.replace('lr__', '')}` = **{v}**")
    with col2:
        st.markdown("**XGBoost — RandomizedSearchCV**")
        for k, v in all_models['xgb'].get('best_params', {}).items():
            st.write(f"`{k}` = **{v}**")
    with col3:
        st.markdown("**Random Forest — RandomizedSearchCV**")
        for k, v in all_models['rf'].get('best_params', {}).items():
            st.write(f"`{k}` = **{v}**")

    st.divider()

    # ── SHAP ─────────────────────────────────────────────────────────────
    st.subheader("🔬 SHAP — Global Model Explanation")
    st.info(
        "V1-V28 are PCA features — we cannot name them. "
        "But SHAP tells you WHICH ones drive fraud most and in which direction. "
        "Red = high value pushes toward fraud. Blue = low value reduces fraud risk."
    )
    col1, col2 = st.columns(2)
    with col1:
        st.image(IMAGES_DIR / "shap_summary.png",
                 caption="Summary plot — each dot is one transaction.")
    with col2:
        st.image(IMAGES_DIR / "shap_bar.png",
                 caption="Mean |SHAP| importance per feature.")

    st.divider()

    # ── Feature importance ────────────────────────────────────────────────
    st.subheader("Feature importance")
    feat_df = (
        feat_imp_df
        .sort_values("Importance", ascending=False)
        .head(20)
        .sort_values("Importance", ascending=True)
    )
    fig = px.bar(
        feat_df, x="Importance", y="Feature", orientation='h',
        color="Importance", color_continuous_scale="Reds",
        title="Top 20 features by importance"
    )
    fig.update_layout(yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Cross-validation PR AUC")
        cv_df = comparison_df[['Model', 'CV AUC (mean)', 'CV AUC (std)']]
        st.dataframe(cv_df, use_container_width=True)
        st.caption("3-fold stratified CV. Scoring = average_precision (PR AUC).")
    with col2:
        st.subheader("Calibration curve")
        st.image(IMAGES_DIR / "calibration_curve.png",
                 caption="Closer to diagonal = more trustworthy probabilities")

    st.divider()

    st.subheader("🧠 Business interpretation")
    st.markdown("""
    - **V features** (PCA) — several V columns are extremely powerful fraud signals,
      especially V14, V10, V12, V17. Their exact meaning is confidential but
      SHAP shows their direction clearly
    - **Amount** — fraudulent transactions are often surprisingly small
      (testing a stolen card) or suspiciously large (draining the card)
    - **IsNight** — late-night transactions carry elevated fraud risk
    - **IsSmallAmount** — small test transactions precede large fraud attempts
    - **Hour** — fraud concentrates at specific hours when monitoring is lower
    """)


# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.markdown("Fraud Detection Tool")
